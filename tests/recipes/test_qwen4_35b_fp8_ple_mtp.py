# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Qwen4-35B-A3B FP8 PLE, opt-in NVFP4 MTP experts, DFlash2, and 32 GiB prep bounds."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from ignition.declaration import Checkpoint
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, SpeculationParameters
from ignition.preparation.checkpoint import CheckpointError

from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
from hyperflare_recipes.fixtures.qsa import QSABenchmarkInputs
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig, _identity
from hyperflare_recipes.recipes.qwen38.checkpoint import _validate_config, _validate_tensors
from hyperflare_recipes.recipes.qwen38.draft_config import (
    QWEN4_35B_EXPECTED,
    QWEN4_35B_REPOSITORY,
    QWEN4_35B_REVISION,
    draft_spec,
)
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.mtp_weights import MTPWeightLoader, _E2M1_BOUNDS, _quantize_bf16_matrix_nvfp4
from hyperflare_recipes.recipes.qwen38.recipe import (
    QWEN4_35B_RECIPE,
    Qwen38Parameters,
    RECIPE,
    inspect_replacement,
)


def _gpu(free_gib: int, capability=(12, 0)):
    return SimpleNamespace(free_bytes=free_gib << 30, total_bytes=free_gib << 30, capability=capability)


def test_mtp_expert_quantization_flag_validation_and_identity():
    params_dflash = Qwen38Parameters(
        speculation=SpeculationParameters(draft_tokens=5, method="dflash2", supported_methods=("mtp", "dflash2")),
        mtp_expert_quantization="nvfp4",
    )
    ctx = ParameterContext(recipe=QWEN4_35B_RECIPE, checkpoint=QWEN4_35B_RECIPE.checkpoints[0], world_size=1, gpus=(_gpu(32),))
    with pytest.raises(UsageError, match="--mtp-expert-quantization requires --speculative-method mtp"):
        params_dflash.validate(ctx)

    params_mtp = Qwen38Parameters(
        speculation=SpeculationParameters(draft_tokens=5, method="mtp", supported_methods=("mtp", "dflash2")),
        mtp_expert_quantization="nvfp4",
    )
    params_mtp.validate(ctx)

    manifest = SimpleNamespace(
        geometry=QWEN4_35B_GEOMETRY,
        checkpoint_id="test-ckpt",
        quantization={},
        config={"text_config": {}},
        tensors={},
        files=(),
        root=SimpleNamespace(name="test"),
        headers_sha256="abc",
        metadata_sha256={"config.json": "def"},
    )
    cfg_default = PreparationConfig(
        geometry=QWEN4_35B_GEOMETRY,
        parameters=Qwen38Parameters(
            max_concurrency=8,
            prefill_chunk=4096,
            speculation=SpeculationParameters(draft_tokens=5, method="mtp"),
        ),
    )
    cfg_nvfp4 = PreparationConfig(
        geometry=QWEN4_35B_GEOMETRY,
        parameters=Qwen38Parameters(
            max_concurrency=8,
            prefill_chunk=4096,
            speculation=SpeculationParameters(draft_tokens=5, method="mtp", supported_methods=("mtp", "dflash2")),
            mtp_expert_quantization="nvfp4",
        ),
    )
    assert _identity(manifest, 1, config=cfg_default) != _identity(manifest, 1, config=cfg_nvfp4)


def test_bf16_mtp_experts_require_explicit_opt_in():
    g = QWEN4_35B_GEOMETRY
    manifest = SimpleNamespace(geometry=g, quantization={}, tensors={}, files=())
    loader = MTPWeightLoader(manifest, "cpu", expert_quantization=None)
    loader._sources = {
        "mtp.layers.0.mlp.experts.gate_up_proj": object(),
        "mtp.layers.0.mlp.experts.down_proj": object(),
    }
    loader._session = object()
    with pytest.raises(CheckpointError, match="--mtp-expert-quantization nvfp4"):
        loader.load_experts()


def test_quantize_bf16_matrix_nvfp4_shapes_and_finite_scales():
    torch.manual_seed(0)
    weight = torch.randn(4, 32, 64, dtype=torch.bfloat16) * 0.05
    bounds = torch.tensor(_E2M1_BOUNDS, dtype=torch.float32)
    packed, scales, gains = _quantize_bf16_matrix_nvfp4(weight, bounds, chunk=2)
    assert packed.shape == (4, 32, 32)
    assert packed.dtype == torch.uint8
    assert scales.shape == (4, 32, 4)
    assert scales.dtype == torch.float8_e4m3fn
    assert gains.shape == (4,)
    assert gains.dtype == torch.float32
    assert bool(torch.isfinite(gains).all() and (gains > 0).all())


def test_qwen4_dflash2_spec_and_config_accepts_radixark_fields():
    repo, rev, weight_bytes, expected = draft_spec(QWEN4_35B_GEOMETRY)
    assert repo == QWEN4_35B_REPOSITORY
    assert rev == QWEN4_35B_REVISION
    assert weight_bytes > 0
    assert "dflash2" in QWEN4_35B_RECIPE.parameters.speculation.supported_methods
    assert "dflash2" in QWEN4_35B_RECIPE.speculative_methods

    text = {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "is_causal": True,
        "layer_types": ["sliding_attention"] * 5,
        **QWEN4_35B_EXPECTED,
    }
    cfg = DFlash2Config.from_dict(
        text,
        target_hidden=QWEN4_35B_GEOMETRY.hidden_size,
        target_vocabulary=QWEN4_35B_GEOMETRY.vocab_size,
        target_layers=QWEN4_35B_GEOMETRY.num_hidden_layers,
        expected=expected,
    )
    assert cfg.target_layers == (19, 23, 27, 31, 35)


def test_qwen4_32gib_headroom_and_replacement_device_bytes(tmp_path):
    params = Qwen38Parameters()
    ctx_32g = ParameterContext(recipe=QWEN4_35B_RECIPE, checkpoint=QWEN4_35B_RECIPE.checkpoints[0], world_size=1, gpus=(_gpu(32),))
    ctx_96g = ParameterContext(recipe=QWEN4_35B_RECIPE, checkpoint=QWEN4_35B_RECIPE.checkpoints[0], world_size=1, gpus=(_gpu(96),))
    ctx_qwen38 = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], world_size=1, gpus=(_gpu(32),))
    assert params.adjust_headroom_bytes(1 << 30, ctx_32g) == (384 << 20)
    assert params.adjust_headroom_bytes(1 << 30, ctx_96g) == (1 << 30)
    assert params.adjust_headroom_bytes(1 << 30, ctx_qwen38) == (1 << 30)

    cfg = {
        "architectures": [QWEN4_35B_GEOMETRY.architecture],
        "model_type": QWEN4_35B_GEOMETRY.model_type,
        "text_config": {
            "max_position_embeddings": QWEN4_35B_GEOMETRY.max_position_embeddings,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_interleaved": True, "mrope_section": [11, 11, 10]},
        },
        "quantization_config": {
            "quantized_layers": {
                "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4"},
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {"quant_algo": "FP8"},
            }
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    base = QWEN4_35B_RECIPE.checkpoints[0]
    inflated = Checkpoint(
        alias=base.alias,
        repository=str(tmp_path),
        revision="local",
        architecture=base.architecture,
        stored_bytes=45_000_000_000,
        device_bytes=45_000_000_000,
        draft_bytes=base.draft_bytes,
        expansion_bytes=base.expansion_bytes,
    )
    inspected = inspect_replacement(tmp_path, inflated)
    assert inspected is not None
    assert inspected.device_bytes == 45_000_000_000 - QWEN4_35B_GEOMETRY.ple_table_rows * QWEN4_35B_GEOMETRY.ple_embedding_width
    assert inspected.expansion_bytes == 0


def test_qsa_benchmark_history_pages_capped_for_1m_context():
    caps = SimpleNamespace(
        max_batch=1,
        max_seq_len=1_048_576,
        max_speculative_tokens=0,
        raw_ring_capacity=4,
        main_page_size=64,
        num_main_cache_pages=16_384,
        num_compressed_cache_pages=16_384,
    )
    binding = {
        "main_k_cache": torch.empty((16_384, 1, 1, 1), dtype=torch.float8_e4m3fn),
        "main_v_cache": torch.empty((16_384, 1, 1, 1), dtype=torch.float8_e4m3fn),
        "compressed_k_cache": torch.empty((16_384, 1, 1), dtype=torch.bfloat16),
        "raw_k_ring": torch.empty((1, 4, 1), dtype=torch.bfloat16),
        "main_block_table": torch.empty((1, 4097), dtype=torch.int32),
        "compressed_block_table": torch.empty((1, 4097), dtype=torch.int32),
        "raw_state_slot_ids": torch.empty((1,), dtype=torch.int32),
        "raw_logical_positions": torch.empty((1, 4), dtype=torch.int64),
        "raw_rope_positions": torch.empty((1, 4, 3), dtype=torch.int64),
        "raw_interval_start_positions": torch.empty((1, 4), dtype=torch.int64),
    }
    dynamic = {
        "query": torch.empty((1, 1, 1), dtype=torch.bfloat16),
        "index_query": torch.empty((1, 1, 1), dtype=torch.bfloat16),
        "raw_index_key": torch.empty((1, 1), dtype=torch.bfloat16),
        "request_ids": torch.empty((1,), dtype=torch.int32),
        "query_positions": torch.empty((1,), dtype=torch.int32),
        "rope_positions": torch.empty((1, 3), dtype=torch.int32),
        "query_start_loc": torch.empty((2,), dtype=torch.int32),
        "sequence_lengths": torch.empty((1,), dtype=torch.int32),
        "num_accepted_tokens": torch.empty((1,), dtype=torch.int32),
        "is_prefilling": torch.empty((1,), dtype=torch.bool),
    }
    inputs = QSABenchmarkInputs(caps, binding, dynamic)
    assert inputs.binding["main_k_cache"].shape[0] == 4097
    assert inputs.binding["compressed_k_cache"].shape[0] == 4097


def test_qwen4_dflash2_state_row_bytes_match_recipe():
    from hyperflare_recipes.recipes.qwen38.state import HybridStateLayout

    text = {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention"] * 5,
        **QWEN4_35B_EXPECTED,
    }
    draft_cfg = DFlash2Config.from_dict(
        text,
        target_hidden=QWEN4_35B_GEOMETRY.hidden_size,
        target_vocabulary=QWEN4_35B_GEOMETRY.vocab_size,
        target_layers=QWEN4_35B_GEOMETRY.num_hidden_layers,
        expected=QWEN4_35B_EXPECTED,
    )
    for world in (1, 2, 4):
        layout = HybridStateLayout.build(
            speculative_tokens=7,
            world_size=world,
            draft_config=draft_cfg,
            geometry=QWEN4_35B_GEOMETRY,
        )
        assert layout.row_bytes == QWEN4_35B_RECIPE.speculative_methods["dflash2"].ranks[world].state_row_bytes


def test_qwen4_fp8_ple_and_kv_scale_validation():
    from hyperflare_recipes.recipes.qwen38 import checkpoint_schema as qwen38
    from hyperflare_recipes.recipes.qwen38.ple import PLETable

    g = QWEN4_35B_GEOMETRY
    ple_key = f"{qwen38.PLE_PREFIX}.ngram_embedding"
    cfg = {
        "architectures": [g.architecture],
        "model_type": g.model_type,
        "text_config": {
            **g.text_geometry,
            "ple_embedding_dtype": "fp8",
            "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(g.num_hidden_layers)],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        },
        "vision_config": dict(g.vision_geometry),
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": {
                **qwen38.expected_quantization(g),
                ple_key: {"quant_algo": "FP8"},
            },
        },
    }
    assert _validate_config(cfg) is g

    bad_dtype = json.loads(json.dumps(cfg))
    bad_dtype["text_config"]["ple_embedding_dtype"] = "nvfp4"
    with pytest.raises(CheckpointError, match="ple_embedding_dtype"):
        _validate_config(bad_dtype)

    missing_ple = json.loads(json.dumps(cfg))
    del missing_ple["quantization_config"]["quantized_layers"][ple_key]
    with pytest.raises(CheckpointError, match="ngram_embedding"):
        _validate_config(missing_ple)

    geom = SimpleNamespace(orders=[2], multipliers=[1, 3], prime_sizes=[61], table_offsets=[0])
    caps = SimpleNamespace(quant_mode="fp8_e4m3_per_tensor", eos_token_id=248044, head_count=16, embedding_dim=2560, tp_size=1)
    layout = SimpleNamespace(geometry=geom, caps=caps, weight_shape=(1024, 160))
    src_obj = SimpleNamespace(path="/tmp/w.safetensors", offset=0, nbytes=1024 * 160)
    tbl = PLETable(
        config={"ngram_size": 3, "heads_per_ngram": 8, "vocab_size": g.vocab_size},
        layout=layout,
        geometry=None,
        scale=torch.tensor([0.015625], dtype=torch.bfloat16),
        weights=torch.empty((16, 160), dtype=torch.uint8),
        scales=None,
        hashes=torch.empty((1, 16), dtype=torch.int64),
        mailbox=SimpleNamespace(device_view=torch.empty((17,), dtype=torch.int64)),
        ready=SimpleNamespace(cuda_event=0),
        sources=((src_obj,),),
        global_scale=0.015625,
        timings=SimpleNamespace(buffers=lambda: {}),
    )
    bufs = tbl.buffers()
    assert "ple_weights" in bufs and "ple_scales" not in bufs
    meta = tbl.export_metadata()
    t0 = meta["tables"][0]
    assert t0["encoding"] == "FP8_E4M3_GLOBAL"
    assert t0["scale_block"] == 0
    assert t0["scale_buffer"] == ""
    assert "weights" in t0 and "scales" not in t0
    assert t0["global_scale"] == pytest.approx(0.015625)

    tinfo = lambda dtype="F32", shape=(1,): SimpleNamespace(dtype=dtype, shape=shape)
    qsa0 = g.qsa_layers[0]
    base_tensors = {
        name: tinfo(dtype[0] if isinstance(dtype, tuple) else dtype, tuple(1 if d is None else d for d in shape))
        for name, dtype, shape in qwen38.expected_tensors(
            cfg["quantization_config"]["quantized_layers"], geometry=g
        )
    }
    paired = dict(base_tensors)
    paired[f"{qwen38.TEXT_PREFIX}.layers.{qsa0}.self_attn.k_proj.k_scale"] = tinfo()
    paired[f"{qwen38.TEXT_PREFIX}.layers.{qsa0}.self_attn.v_proj.v_scale"] = tinfo()
    _validate_tensors(paired, cfg["quantization_config"]["quantized_layers"], geometry=g)

    unpaired = dict(base_tensors)
    unpaired[f"{qwen38.TEXT_PREFIX}.layers.{qsa0}.self_attn.k_proj.k_scale"] = tinfo()
    with pytest.raises(CheckpointError, match="unpaired KV cache scale"):
        _validate_tensors(unpaired, cfg["quantization_config"]["quantized_layers"], geometry=g)

    mtp_scale = dict(base_tensors)
    mtp_scale["mtp.layers.0.self_attn.k_proj.k_scale"] = tinfo()
    mtp_scale["mtp.layers.0.self_attn.v_proj.v_scale"] = tinfo()
    with pytest.raises(CheckpointError):
        _validate_tensors(mtp_scale, cfg["quantization_config"]["quantized_layers"], geometry=g)


def test_load_qsa_projections_rejects_unpaired_and_non_positive_kv_scales():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38 import checkpoint_schema as qwen38
    from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader

    g = QWEN4_35B_GEOMETRY
    qsa0 = g.qsa_layers[0]
    prefix = f"{qwen38.TEXT_PREFIX}.layers.{qsa0}.self_attn"

    class _FakeLoader(QwenWeightLoader):
        def __init__(self, tensors):
            self.geometry = g
            self.shard = TensorParallelShard(0, 1)
            self._sources = dict(tensors)

        def load_linear_group(self, names, **kwargs):
            return SimpleNamespace(names=names)

        def load_linear(self, name, **kwargs):
            return SimpleNamespace(name=name)

        def load_tensor(self, name, **kwargs):
            return self._sources[name]

    unpaired = _FakeLoader({f"{prefix}.k_proj.k_scale": torch.tensor([0.5], dtype=torch.float32)})
    with pytest.raises(CheckpointError, match="must be provided together"):
        unpaired.load_qsa_projections(prefix)

    non_pos = _FakeLoader({
        f"{prefix}.k_proj.k_scale": torch.tensor([0.0], dtype=torch.float32),
        f"{prefix}.v_proj.v_scale": torch.tensor([0.5], dtype=torch.float32),
    })
    with pytest.raises(CheckpointError, match="finite and positive"):
        non_pos.load_qsa_projections(prefix)

    nan_scale = _FakeLoader({
        f"{prefix}.k_proj.k_scale": torch.tensor([float("nan")], dtype=torch.float32),
        f"{prefix}.v_proj.v_scale": torch.tensor([0.5], dtype=torch.float32),
    })
    with pytest.raises(CheckpointError, match="finite and positive"):
        nan_scale.load_qsa_projections(prefix)

    valid = _FakeLoader({
        f"{prefix}.k_proj.k_scale": torch.tensor([0.25], dtype=torch.float32),
        f"{prefix}.v_proj.v_scale": torch.tensor([0.5], dtype=torch.float32),
    })
    proj = valid.load_qsa_projections(prefix)
    assert proj["k_scale"].item() == pytest.approx(0.25)
    assert proj["v_scale"].item() == pytest.approx(0.5)


def test_qwen4_dflash2_is_causal_and_mixed_input_context_capture():
    from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder

    assert QWEN4_35B_GEOMETRY.dflash_capture_mixed_input is True
    assert QWEN38_GEOMETRY.dflash_capture_mixed_input is False

    text = {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "is_causal": True,
        "layer_types": ["sliding_attention"] * 5,
        **QWEN4_35B_EXPECTED,
    }
    cfg = DFlash2Config.from_dict(
        text,
        target_hidden=QWEN4_35B_GEOMETRY.hidden_size,
        target_vocabulary=QWEN4_35B_GEOMETRY.vocab_size,
        target_layers=QWEN4_35B_GEOMETRY.num_hidden_layers,
        expected=QWEN4_35B_EXPECTED,
    )
    assert cfg.is_causal is True

    # Test mixed=True vs mixed=False capture helpers on contiguous and indexed captures
    h = 4
    geom = SimpleNamespace(hidden_size=h, dflash_capture_mixed_input=True)
    written = []

    class _FakeCapture:
        def __call__(self, capture, features, column):
            written.append(("full", column, features.clone()))

        def write_selected(self, capture, features, column):
            written.append(("sel", column, features.clone()))

    dec = object.__new__(PreparedDecoder)
    dec.geometry = geom
    dec.context_layers = (19, 23)
    dec.context_capture = _FakeCapture()

    # Single-stream mixed=True contiguous (split halves)
    ma = torch.arange(8, dtype=torch.bfloat16).view(2, h)
    mb = torch.arange(8, 16, dtype=torch.bfloat16).view(2, h)
    dec._capture_context_layer((None, None, None), 23, ma, mb, mixed=True)
    kind, col, feat = written.pop()
    assert kind == "full" and col == h
    assert torch.equal(feat, torch.cat((ma, mb), dim=0))

    # Single-stream mixed=True indexed
    idx = torch.tensor([3, 0], dtype=torch.int64)
    dec._capture_context_layer((None, idx, None), 19, ma, mb, mixed=True)
    kind, col, feat = written.pop()
    assert kind == "sel" and col == 0
    assert torch.equal(feat, torch.stack((mb[1], ma[0]), dim=0))

    # 4-stream mixed=False still computes mean(dim=1)
    four_stream = torch.arange(32, dtype=torch.bfloat16).view(2, 4 * h)
    dec._capture_context_layer((None, None, None), 19, four_stream, mixed=False)
    kind, col, feat = written.pop()
    assert kind == "full" and col == 0
    assert torch.equal(feat, four_stream.view(2, 4, h).mean(dim=1))

    # Sharded mixed=True writes directly without 4-stream reduction
    dec.shard_tokens = 2
    dec.half_tokens = 2
    dec.shard_rows_a = torch.tensor([0, 1], dtype=torch.int64)
    dec.shard_rows_b = torch.tensor([2, 3], dtype=torch.int64)
    slots = {}
    dec._capture_context_layer_sharded((None, None, None), slots, 19, ma, mb, mixed=True)
    assert torch.equal(slots[19], torch.cat((ma, mb), dim=0))

    # capture_context rejects a tap on the final layer when dflash_capture_mixed_input=True
    dec.layers = [None] * 40
    dec.last_layer_cache_only = False
    dec.last_layer_single_row_tail = False
    bad_draft = SimpleNamespace(target_layers=(39,), attention=SimpleNamespace(window=2048))
    with pytest.raises(ValueError, match="following decoder layer"):
        dec.capture_context(None, bad_draft)
