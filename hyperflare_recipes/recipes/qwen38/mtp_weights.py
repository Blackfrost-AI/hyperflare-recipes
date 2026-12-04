# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stored BF16 and NVFP4 W4A16 weights for the checkpoint's single MTP layer."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import _E2M1_BOUNDS, nvfp4_draft_head
from ignition.preparation.checkpoint import CheckpointError
from hyperflare_recipes.recipes.qwen38.checkpoint import CheckpointManifest
from .checkpoint_schema import require_transformers_version
from ignition.preparation.persistent import persistent_cat, allocated_tensor_bytes

from .moe import QwenMoeWeights, SharedExpertWeights
from .hyperconnection import packed_down_projection, hyperconnection_extents
from .weights import QwenWeightLoader, _expert_ids, _expert_scale_vectors
from ignition.preparation.rebuild_manifest import weight_container


@torch.no_grad()
def _quantize_bf16_matrix_nvfp4(weight: torch.Tensor, bounds: torch.Tensor, *, chunk: int = 32):
    """Quantize [E, rows, cols] BF16 experts to modelopt_nvfp4 (uint8, fp8_e4m3fn, fp32 multiplier)."""
    if weight.ndim != 3 or weight.shape[2] % 16 != 0:
        raise ValueError(f"expected [E, rows, cols] with cols divisible by 16, got {tuple(weight.shape)}")
    count, rows, cols = weight.shape
    device = weight.device
    values = torch.empty((count, rows, cols // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((count, rows, cols // 16), dtype=torch.float8_e4m3fn, device=device)
    gains = torch.empty((count,), dtype=torch.float32, device=device)
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        w = weight[start:stop].float()
        max_abs = w.abs().amax(dim=(1, 2)).clamp_min(1e-12)
        global_scale = 2688.0 / max_abs
        blocks = w.view(stop - start, rows, cols // 16, 16)
        block_max = blocks.abs().amax(dim=-1)
        scale = ((block_max / 6.0) * global_scale[:, None, None]).clamp(max=448.0).to(torch.float8_e4m3fn)
        denom = scale.float() / global_scale[:, None, None]
        scaled = torch.where(denom.unsqueeze(-1) > 0, blocks / denom.unsqueeze(-1), 0.0)
        mag = scaled.abs()
        codes = torch.bucketize(mag, bounds).to(torch.uint8)
        codes = codes | ((scaled < 0).to(torch.uint8) << 3)
        codes = codes.view(stop - start, rows, cols)
        values[start:stop] = codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)
        scales[start:stop] = scale
        gains[start:stop] = 1.0 / global_scale
    return values, scales, gains


def _quantize_bf16_experts_nvfp4(gate_up: torch.Tensor, down: torch.Tensor, *, hidden_size: int, local: int):
    """Convert fused HF BF16 MTP experts [E, 2*I, H] (gate, up) and [E, H, I] to prepared NVFP4 A16 weights."""
    from b12x.moe import fused_moe as moe
    from b12x.quantization import swizzle_block_scale
    from ignition.preparation.persistent import persistent_empty

    count = gate_up.shape[0]
    device = gate_up.device
    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size, intermediate_size=local),
    )
    retained = plan.prepared_format.packing.value == "source_native"
    alloc = persistent_empty if retained else torch.empty
    bounds = torch.tensor(_E2M1_BOUNDS, device=device)
    # Quantize in small chunks to avoid 1+ GiB BF16 copies in the transient pool.
    w13_p = alloc((count, 2 * local, hidden_size // 2), dtype=torch.uint8, device=device)
    w2_p = alloc((count, hidden_size, local // 2), dtype=torch.uint8, device=device)
    s13 = torch.empty((count, 2 * local, hidden_size // 16), dtype=torch.float8_e4m3fn, device=device)
    s2 = torch.empty((count, hidden_size, local // 16), dtype=torch.float8_e4m3fn, device=device)
    g13 = torch.empty((count,), dtype=torch.float32, device=device)
    g2 = torch.empty((count,), dtype=torch.float32, device=device)
    chunk = 16
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        # HF fused gate_up_proj stores [gate, up]; w13_layout="w13" expects [up, gate].
        w13_c = torch.cat((gate_up[start:stop, local:, :], gate_up[start:stop, :local, :]), dim=1).contiguous()
        q13, sc13, gn13 = _quantize_bf16_matrix_nvfp4(w13_c, bounds, chunk=chunk)
        w13_p[start:stop].copy_(q13)
        s13[start:stop].copy_(sc13)
        g13[start:stop].copy_(gn13)
        del w13_c, q13, sc13, gn13
        w2_c = down[start:stop].contiguous()
        q2, sc2, gn2 = _quantize_bf16_matrix_nvfp4(w2_c, bounds, chunk=chunk)
        w2_p[start:stop].copy_(q2)
        s2[start:stop].copy_(sc2)
        g2[start:stop].copy_(gn2)
        del w2_c, q2, sc2, gn2

    g13_t = alloc(g13.shape, dtype=torch.float32, device=device).copy_(g13)
    g2_t = alloc(g2.shape, dtype=torch.float32, device=device).copy_(g2)
    scale_alloc = persistent_empty if retained else None
    packed = moe.PackedWeights(
        w13=w13_p,
        w2=w2_p,
        w13_block_scales=swizzle_block_scale(s13, allocate=scale_alloc),
        w2_block_scales=swizzle_block_scale(s2, allocate=scale_alloc),
        w13_global_scales=g13_t,
        w2_global_scales=g2_t,
    )
    del s13, s2, g13, g2
    prepared = moe.prepare_weights(plan=plan, weights=packed, allocate=persistent_empty)
    if not retained:
        del packed, w13_p, w2_p, g13_t, g2_t
    torch.cuda.empty_cache()
    return prepared


def _global_scales(sources, expert_ids):
    w13, w2 = [], []
    for expert in expert_ids:
        prefix = f"mtp.layers.0.mlp.experts.{expert}"
        values = {}
        for projection in ("gate_proj", "up_proj", "down_proj"):
            name = f"{prefix}.{projection}.weight_scale_2"
            value = sources[name]
            if value.device.type != "cpu" or value.dtype != torch.float32 or value.shape != ():
                raise ValueError(f"{name} requires a CPU float32 scalar")
            if not bool(torch.isfinite(value) & (value > 0)):
                raise ValueError(f"{name} must be finite and positive")
            values[projection] = value.item()
        if values["gate_proj"] != values["up_proj"]:
            raise ValueError(f"{prefix}: gate/up global scales differ")
        w13.append(values["up_proj"])
        w2.append(values["down_proj"])
    return torch.tensor(w13, dtype=torch.float32), torch.tensor(w2, dtype=torch.float32)


class MTPWeightLoader(QwenWeightLoader):
    """Reuse b12x direct transfers while selecting only stored ``mtp.*`` tensors."""

    def __init__(self, *args, expert_quantization: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.expert_quantization = expert_quantization

    def _selected_names(self):
        return {name for name, tensor in self.manifest.tensors.items()
                if tensor.component == "mtp"
                and (self.prefixes is None or name.startswith(self.prefixes))}

    def load_experts(self, *, expert_ids=None):
        """Prepare ordinary FP4 experts using their checkpoint quantization.

        Explicit expert subsets are component-test inputs. The executable MTP
        layer requires all experts in checkpoint order.
        """
        from ignition.preparation.quantization import expert_format

        self._require_open()
        g = self.geometry
        ids = _expert_ids(0, expert_ids, geometry=g)
        prefix = "mtp.layers.0.mlp.experts"
        if f"{prefix}.gate_up_proj" in self._sources and f"{prefix}.down_proj" in self._sources:
            if self.expert_quantization != "nvfp4":
                raise CheckpointError(
                    "checkpoint stores fused BF16 MTP routed experts; pass "
                    "--mtp-expert-quantization nvfp4 to quantize them online to NVFP4 W4A16"
                )
            first, last = self.shard.partition(g.moe_intermediate_size, alignment=16)
            local = last - first
            gate_up = self.load_tensor(f"{prefix}.gate_up_proj", temporary=True)
            down = self.load_tensor(f"{prefix}.down_proj", temporary=True)
            all_experts = tuple(ids) == tuple(range(g.num_experts))
            if not (first == 0 and last == g.moe_intermediate_size and all_experts):
                if all_experts:
                    gate = gate_up[:, first:last, :]
                    up = gate_up[:, g.moe_intermediate_size + first:g.moe_intermediate_size + last, :]
                    down_sliced = down[:, :, first:last]
                else:
                    gate = gate_up[ids, first:last, :]
                    up = gate_up[ids, g.moe_intermediate_size + first:g.moe_intermediate_size + last, :]
                    down_sliced = down[ids, :, first:last]
                gate_up = torch.cat((gate, up), dim=1)
                down = down_sliced
                del gate, up, down_sliced
            result = _quantize_bf16_experts_nvfp4(gate_up, down, hidden_size=g.hidden_size, local=local)
            del gate_up, down
            torch.cuda.empty_cache()
            return result
        fmt, mode = expert_format(self.quantization, prefix)
        if fmt == "nvfp4_csf":
            raise ValueError("Qwen MTP experts require ordinary NVFP4 or MXFP4 storage")
        return self.load_fp4_experts(
            tuple(f"{prefix}.{expert}" for expert in ids),
            hidden_size=g.hidden_size, intermediate_size=g.moe_intermediate_size,
            format=fmt, activation_mode=mode,
            intermediate_range=self.shard.partition(g.moe_intermediate_size, alignment=32 if fmt == "mxfp4" else 16),
            scale_vectors=_expert_scale_vectors(self._sources, 0, ids, prefix=prefix) if mode == "a4" else None)

    def load_shared(self):
        prefix = "mtp.layers.0.mlp"
        first, last = self.shard.partition(self.geometry.shared_expert_intermediate_size, alignment=16)
        gate_up = persistent_cat(self.load_tensors(tuple(f"{prefix}.shared_expert.{p}.weight"
            for p in ("gate_proj", "up_proj")), extents=(slice(first, last),) * 2, temporary=True))
        return SharedExpertWeights(gate_up,
            self.load_tensor(f"{prefix}.shared_expert.down_proj.weight", extent=(slice(None), slice(first, last))),
            self.load_tensor(f"{prefix}.shared_expert_gate.weight"))


def create_mtp_modules(manifest: CheckpointManifest):
    """Create canonical HC/QSA parameter owners without a duplicate target model."""
    require_transformers_version("MTP preparation")
    raw = (manifest.snapshot / "config.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.metadata_sha256["config.json"]:
        raise CheckpointError("config.json changed after checkpoint inspection")
    from transformers import Qwen4ExpConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextAttention, Qwen4ExpTextGatedResidual, Qwen4ExpTextRMSNorm,
    )
    from .geometry import adapt_qwen4_config_dict

    geometry = manifest.geometry
    config = Qwen4ExpConfig.from_dict(adapt_qwen4_config_dict(json.loads(raw))).text_config
    if config.mtp_num_hidden_layers != 1 or config.hc_count != geometry.hc_count or config.hidden_size != geometry.hidden_size:
        raise ValueError(f"MTP requires one layer and {geometry.hc_count} streams of width {geometry.hidden_size}")
    hidden, residual = geometry.hidden_size, geometry.residual_width
    with torch.device("meta"):
        module = torch.nn.Module()
        module.config = config
        module.fc_embedding = torch.nn.Linear(hidden, hidden, bias=False)
        module.fc_hidden = torch.nn.Linear(hidden, hidden, bias=False)
        module.pre_fc_norm_embedding = Qwen4ExpTextRMSNorm(hidden, eps=config.rms_norm_eps)
        module.pre_fc_norm_hidden = Qwen4ExpTextRMSNorm(residual, eps=config.rms_norm_eps)
        module.hyper_connection_mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)
        layer = torch.nn.Module()
        layer.attn_hyper_connection = Qwen4ExpTextGatedResidual(config)
        layer.mlp_hyper_connection = Qwen4ExpTextGatedResidual(config)
        layer.self_attn = Qwen4ExpTextAttention(config, layer_idx=geometry.mtp_layer_idx)
        module.layers = torch.nn.ModuleList([layer])
    module.eval().requires_grad_(False)
    return module


@weight_container(('module', 'attention', 'moe', 'embedding', 'lm_head', 'draft_head'))
@dataclass(frozen=True)
class MTPWeights:
    module: torch.nn.Module
    attention: dict[str, torch.Tensor]
    moe: QwenMoeWeights
    embedding: torch.Tensor
    lm_head: torch.Tensor
    stored_bytes: int
    allocated_bytes: int
    shard: TensorParallelShard = TensorParallelShard(0, 1)
    draft_head: object | None = None

    @classmethod
    def load(cls, manifest: CheckpointManifest, device, *, embedding_weight, lm_head_weight, progress=None,
             shard: TensorParallelShard = TensorParallelShard(0, 1),
             shard_hyperconnections: bool = False,
             expert_quantization: str | None = None):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("MTP weights require a CUDA device")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        g = manifest.geometry
        for label, tensor in (("embedding", embedding_weight), ("lm_head", lm_head_weight)):
            rows = g.vocab_size if label == "embedding" else g.vocab_size // shard.world_size
            if (tensor.shape != (rows, g.hidden_size) or tensor.dtype != torch.bfloat16
                    or tensor.device != device or not tensor.is_contiguous()):
                raise ValueError(f"shared MTP {label} must be contiguous BF16 [{rows},{g.hidden_size}] on {device}")
        stored = sum(t.nbytes for t in manifest.tensors.values() if t.component == "mtp")
        module = create_mtp_modules(manifest)
        before = allocated_tensor_bytes(device)
        with MTPWeightLoader(manifest, device, progress=progress, progress_label="Load MTP weights", shard=shard,
                             expert_quantization=expert_quantization) as loader:
            names = tuple(name for name, _ in module.named_parameters())
            kv = tuple(head * g.head_dim for head in shard.replicated_partition(g.num_key_value_heads))
            extents = {
                "layers.0.self_attn.q_proj.weight": slice(*shard.partition(g.qsa_q_proj_width)),
                "layers.0.self_attn.k_proj.weight": slice(*kv),
                "layers.0.self_attn.v_proj.weight": slice(*kv),
                "layers.0.self_attn.o_proj.weight": (slice(None), slice(*shard.partition(g.qsa_o_proj_width))),
            }
            for prefix in ("layers.0.attn_hyper_connection", "layers.0.mlp_hyper_connection", "hyper_connection_mixer"):
                extents.update({f"{prefix}.{name}": extent
                                for name, extent in hyperconnection_extents(shard, shard_hyperconnections, full_lowrank=g.hc_lowrank).items()})
            temporary_names = {f"layers.0.self_attn.{name}.weight" for name in ("q_proj", "k_proj", "v_proj")}
            temporary_names.update(f"layers.0.{mixer}.{name}.weight"
                for mixer in ("attn_hyper_connection", "mlp_hyper_connection")
                for name in ("input_mix_weight_down", "block_inject_weight"))
            for temporary in (False, True):
                selected = tuple(name for name in names if (name in temporary_names) == temporary)
                if not selected:
                    continue
                values = loader.load_tensors(tuple(f"mtp.{name}" for name in selected),
                    extents=tuple(extents.get(name) for name in selected), temporary=temporary)
                for name, value in zip(selected, values, strict=True):
                    parent, _, attribute = name.rpartition(".")
                    setattr(module.get_submodule(parent), attribute, torch.nn.Parameter(value, requires_grad=False))
                del values
            for mixer in (module.layers[0].attn_hyper_connection, module.layers[0].mlp_hyper_connection):
                packed_down_projection(mixer)
            shared = loader.load_shared()
            moe = QwenMoeWeights(loader.load_tensor("mtp.layers.0.mlp.gate.weight"),
                                loader.load_experts(), shared)
        attention_module = module.layers[0].self_attn
        qkv = persistent_cat([attention_module.get_submodule(name).weight.detach()
                         for name in ("q_proj", "k_proj", "v_proj")])
        local_kv = max(1, g.num_key_value_heads // shard.world_size) * g.head_dim
        for name, value in zip(("q_proj", "k_proj", "v_proj"),
                               qkv.split((g.qsa_q_proj_width // shard.world_size, local_kv, local_kv)), strict=True):
            attention_module.get_submodule(name).weight = torch.nn.Parameter(value, requires_grad=False)
        attention_module.register_buffer("packed_qkv", qkv, persistent=False)
        attention = {"qkv_proj": qkv, **{name: attention_module.get_submodule(name).weight
                     for name in ("o_proj", "indexer.index_qk_proj")}}
        # Drafts read the vocabulary through an NVFP4 copy of the BF16 head: a proposal
        # distribution only has to be the q that generated it; verification keeps BF16.
        draft_head = nvfp4_draft_head(lm_head_weight)
        torch.cuda.synchronize(device)
        return cls(module, attention, moe, embedding_weight, lm_head_weight,
                   stored, allocated_tensor_bytes(device) - before, shard, draft_head)
