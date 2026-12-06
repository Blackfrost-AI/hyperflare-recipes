# SPDX-FileCopyrightText: Copyright (c) 2026 Blackfrost AI
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Cyber-Frost-35B-NVFP4 + Cyber-Frost-35B-DFlash2 Flare adapter."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters
from ignition.preparation.checkpoint import CheckpointError

from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.qwen38 import checkpoint_schema as qwen38
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig, _identity
from hyperflare_recipes.recipes.qwen38.checkpoint import _validate_tensors, frontend_asset_path
from hyperflare_recipes.recipes.qwen38.draft_config import (
    CYBER_FROST_35B_REPOSITORY,
    CYBER_FROST_35B_REVISION,
    QWEN4_35B_EXPECTED,
    QWEN4_35B_REPOSITORY,
    draft_spec,
    resolve_draft_snapshot,
)
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.ple import PLETable
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE, Qwen38Parameters


def _gpu(free_gib: int = 96, capability=(12, 1)):
    return SimpleNamespace(free_bytes=free_gib << 30, total_bytes=free_gib << 30, capability=capability)


def test_cyber_frost_alias_and_default_draft_spec():
    resolved = resolve("cyber-frost-35b-nvfp4")
    assert resolved.recipe is QWEN4_35B_RECIPE
    assert resolved.checkpoint.alias == "cyber-frost-35b-nvfp4"
    assert resolved.checkpoint.repository == "Blackfrost-AI/Cyber-Frost-35B-NVFP4"
    assert resolved.checkpoint.bf16_mtp_experts is True

    cf_spec = draft_spec(QWEN4_35B_GEOMETRY, checkpoint=resolved.checkpoint)
    assert cf_spec.repository == CYBER_FROST_35B_REPOSITORY
    assert cf_spec.revision == CYBER_FROST_35B_REVISION

    stock_spec = draft_spec(QWEN4_35B_GEOMETRY, checkpoint=QWEN4_35B_RECIPE.checkpoints[0])
    assert stock_spec.repository == QWEN4_35B_REPOSITORY


def test_dflash_model_parameter_validation_and_resolution(tmp_path):
    field_by_name = {f.name: f for f in dataclasses.fields(Qwen38Parameters)}
    meta = next(iter(field_by_name["dflash_model"].metadata.values()))
    assert meta.scope is ParameterScope.DRAFT_WEIGHT
    assert meta.manifest_key == "dflash_model"

    ctx = ParameterContext(
        recipe=QWEN4_35B_RECIPE,
        checkpoint=resolve("cyber-frost-35b-nvfp4").checkpoint,
        world_size=1,
        gpus=(_gpu(),),
    )

    # Requires --speculative-method dflash2.
    params_mtp = Qwen38Parameters(
        speculation=SpeculationParameters(draft_tokens=5, method="mtp", supported_methods=("mtp", "dflash2")),
        dflash_model="Blackfrost-AI/Cyber-Frost-35B-DFlash2",
    )
    with pytest.raises(UsageError, match="--dflash-model requires --speculative-method dflash2"):
        params_mtp.validate(ctx)

    # Rejects incomplete local directory.
    bad_dir = tmp_path / "empty_draft"
    bad_dir.mkdir()
    params_bad_dir = Qwen38Parameters(
        speculation=SpeculationParameters(draft_tokens=5, method="dflash2", supported_methods=("mtp", "dflash2")),
        dflash_model=str(bad_dir),
    )
    with pytest.raises(UsageError, match="config.json and model.safetensors"):
        params_bad_dir.validate(ctx)

    # Accepts valid local directory.
    good_dir = tmp_path / "valid_draft"
    good_dir.mkdir()
    (good_dir / "config.json").write_text("{}")
    (good_dir / "model.safetensors").write_bytes(b"stub")
    params_good_dir = Qwen38Parameters(
        speculation=SpeculationParameters(draft_tokens=5, method="dflash2", supported_methods=("mtp", "dflash2")),
        dflash_model=str(good_dir),
    )
    params_good_dir.validate(ctx)

    # Resolution priority: explicit > colocated dflash2/ > pinned spec.
    target_dir = tmp_path / "target_with_dflash2"
    colocated = target_dir / "dflash2"
    colocated.mkdir(parents=True)
    (colocated / "config.json").write_text("{}")
    (colocated / "model.safetensors").write_bytes(b"colocated")

    path, repo, rev = resolve_draft_snapshot(str(good_dir), target_snapshot=target_dir, geometry=QWEN4_35B_GEOMETRY)
    assert path == good_dir.resolve()
    assert rev == "local"

    path_co, repo_co, rev_co = resolve_draft_snapshot(None, target_snapshot=target_dir, geometry=QWEN4_35B_GEOMETRY)
    assert path_co == colocated.resolve()
    assert rev_co == "colocated"
    assert repo_co.endswith("/dflash2")


def test_dflash_identity_distinguishes_draft_checkpoints(tmp_path):
    draft_a = tmp_path / "draft_a"
    draft_b = tmp_path / "draft_b"
    draft_a.mkdir()
    draft_b.mkdir()
    (draft_a / "model.safetensors").write_bytes(b"weights-A" * 16)
    (draft_b / "model.safetensors").write_bytes(b"weights-B" * 16)

    manifest = SimpleNamespace(
        geometry=QWEN4_35B_GEOMETRY,
        headers_sha256="abc",
        metadata_sha256={"config.json": "def"},
    )
    draft_cfg = SimpleNamespace(text={"dflash_config": QWEN4_35B_EXPECTED["dflash_config"]})
    params = Qwen38Parameters(
        max_concurrency=8,
        prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=5, method="dflash2", supported_methods=("mtp", "dflash2")),
    )
    cfg_a = PreparationConfig(
        geometry=QWEN4_35B_GEOMETRY,
        parameters=params,
        draft_snapshot=draft_a,
        draft_source=("Blackfrost-AI/Cyber-Frost-35B-DFlash2", "rev-a"),
    )
    cfg_b = PreparationConfig(
        geometry=QWEN4_35B_GEOMETRY,
        parameters=params,
        draft_snapshot=draft_b,
        draft_source=("RadixArk/Qwen4-35B-A3B-Dflash2", "rev-b"),
    )
    assert _identity(manifest, 1, config=cfg_a, draft_config=draft_cfg) != _identity(
        manifest, 1, config=cfg_b, draft_config=draft_cfg
    )


def test_fp8_ple_accepts_scalar_f32_weight_scale():
    g = QWEN4_35B_GEOMETRY
    ple_key = f"{qwen38.PLE_PREFIX}.ngram_embedding"
    qlayers = {**qwen38.expected_quantization(g), ple_key: {"quant_algo": "FP8"}}

    tinfo = lambda dtype, shape: SimpleNamespace(dtype=dtype, shape=shape)
    tensors = {
        name: tinfo(dtype[0] if isinstance(dtype, tuple) else dtype, tuple(1 if d is None else d for d in shape))
        for name, dtype, shape in qwen38.expected_tensors(qlayers, geometry=g)
    }

    # ModelOpt 0.48 stores FP8 PLE weight_scale as 0-D F32 scalar ().
    scale_name = f"{ple_key}.weight_scale"
    tensors[scale_name] = tinfo("F32", ())
    _validate_tensors(tensors, qlayers, geometry=g)

    # 1-D F32 (1,) and BF16 (1,) are also valid.
    tensors[scale_name] = tinfo("F32", (1,))
    _validate_tensors(tensors, qlayers, geometry=g)
    tensors[scale_name] = tinfo("BF16", (1,))
    _validate_tensors(tensors, qlayers, geometry=g)

    # Non-scalar shapes remain rejected.
    tensors[scale_name] = tinfo("F32", (2,))
    with pytest.raises(CheckpointError, match="weight_scale"):
        _validate_tensors(tensors, qlayers, geometry=g)


def test_frontend_asset_path_qwen4_compat_fallback(tmp_path):
    snap = tmp_path / "cyber_frost"
    snap.mkdir()
    (snap / "tiktoken.model").write_bytes(b"stub")

    fallback_file = tmp_path / "cached_tokenizer.json"
    fallback_file.write_text("{}")

    # Without fallback enabled, returns missing direct path.
    assert frontend_asset_path(snap, "tokenizer.json") == snap / "tokenizer.json"

    # With fallback enabled, delegates to pinned Qwen4 tokenizer-compat asset.
    with patch("huggingface_hub.hf_hub_download", return_value=str(fallback_file)) as mock_dl:
        resolved = frontend_asset_path(snap, "tokenizer.json", allow_qwen4_compat_fallback=True)
        assert resolved == fallback_file
        mock_dl.assert_called_once_with(
            qwen38.QWEN4_TOKENIZER_COMPAT_REPO,
            "tokenizer-compat/tokenizer.json",
            revision=qwen38.QWEN4_TOKENIZER_COMPAT_REVISION,
            cache_dir=None,
        )

    # Local tokenizer-compat/ takes precedence over HF fallback.
    (snap / "tokenizer-compat").mkdir()
    local_compat = snap / "tokenizer-compat" / "tokenizer.json"
    local_compat.write_text("{}")
    with patch("huggingface_hub.hf_hub_download") as mock_dl:
        assert frontend_asset_path(snap, "tokenizer.json", allow_qwen4_compat_fallback=True) == local_compat
        mock_dl.assert_not_called()
