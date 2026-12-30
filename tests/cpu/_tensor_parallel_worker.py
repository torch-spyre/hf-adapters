# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Real Gloo TP loading/forward checks, launched by test_tensor_parallel_loading."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate
from transformers import (
    AutoModelForCausalLM,
    Gemma2Config,
    Gemma2ForCausalLM,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    Gemma4ForCausalLM,
    Gemma4TextConfig,
    GptOssConfig,
    GraniteConfig,
    GraniteForCausalLM,
    Lfm2Config,
    Olmo2Config,
    Olmo2ForCausalLM,
    Olmo3Config,
    Olmo3ForCausalLM,
    Phi3Config,
    Phi3ForCausalLM,
    PretrainedConfig,
    PreTrainedModel,
    Qwen3_5ForCausalLM,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen3Config,
    Qwen3ForCausalLM,
    SmolLM3Config,
)
from transformers.distributed import DistributedConfig
from transformers.distributed.tensor_parallel import apply_tensor_parallelism
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeSparseMoeBlock,
)

# Install the same CPU adapter environment as the parent pytest process.
import tests.conftest  # noqa: F401, E402
from hf_adapters import (
    auto_spyre_model,
    hf_common,
    hf_gemma2,
    hf_gemma3,
    hf_gemma4,
    hf_gemma4_moe,
    hf_gpt_oss,
    hf_granite,
    hf_lfm2,
    hf_olmo2,
    hf_olmo3,
    hf_phi3,
    hf_qwen3,
    hf_qwen3_5,
    hf_qwen3_5_moe,
    hf_smollm3,
)
from hf_adapters.spyre_tensor_parallel import (
    SPYRE_COLWISE,
    SPYRE_CPU_PACKED_COLWISE,
    SPYRE_CPU_REPLICATED,
    SPYRE_CPU_ROWWISE,
    SpyreShardOperation,
    prepare_spyre_tp_plan,
    spyre_tp_loading,
)
from tests.spyre.test_multicard_spyre import _sharded_mesh_sizes


def _eager(function: Any, **kwargs: Any) -> Any:
    return function


def _cpu_prefill(
    x: torch.Tensor,
    routing: torch.Tensor,
    ids: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    # CPU has no Spyre tile operator. Consume the production compact route map
    # and the local rank's active weight slices in the eager reference.
    active = ids[:, 0]
    return hf_common.moe_prefill_all_experts(
        x, routing[..., None], gate[active], up[active], down[active], "silu"
    )


def check_qwen_moe_routing(mesh: DeviceMesh) -> None:
    """Near-tied local scores must not mix different experts' TP shards."""
    config = Qwen3_5MoeTextConfig(
        hidden_size=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=4,
        shared_expert_intermediate_size=4,
    )
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        mlp = Qwen3_5MoeSparseMoeBlock(config).to(dtype)
        mlp.gate.weight.copy_(torch.eye(4, dtype=dtype))
        source_x = torch.tensor([[0.0, 0.001, -0.001, 1.0]], dtype=dtype)
        other_x = torch.tensor([[0.0, -0.001, 0.001, 1.125]], dtype=dtype)
        local_x = source_x if mesh.get_local_rank() == 0 else other_x
        # A model without a TP mesh remains independent even when distributed
        # has been initialized elsewhere in the application.
        _, local_weights, local_indices = mlp.gate(local_x)
        weights, indices = hf_qwen3_5_moe._route_on_cpu(local_x, mlp, 2)
        torch.testing.assert_close(weights, local_weights, rtol=0, atol=0)
        torch.testing.assert_close(indices, local_indices, rtol=0, atol=0)
        _, source_weights, source_indices = mlp.gate(source_x)
        if mesh.get_local_rank() != 0:
            assert not torch.equal(local_indices, source_indices)
            assert not torch.equal(local_weights, source_weights)

        setattr(mlp.experts, "_hf_device_mesh", mesh)
        for token_count in (1, 6):
            x = local_x.expand(token_count, -1).contiguous()
            expected_weights = source_weights.expand(token_count, -1)
            expected_indices = source_indices.expand(token_count, -1)
            weights, indices = hf_qwen3_5_moe._route_decode_on_cpu(x, mlp, 2, 64)
            torch.testing.assert_close(
                weights,
                expected_weights[..., None].expand(-1, -1, 64),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                indices,
                expected_indices,
                rtol=0,
                atol=0,
            )
            routing, packed_ids = hf_qwen3_5_moe._moe_prefill_routing(x, mlp, 2)
            active_ids, order = expected_indices[0].sort()
            torch.testing.assert_close(
                packed_ids[:, 0], torch.cat((active_ids, torch.zeros_like(active_ids)))
            )
            sorted_weights = expected_weights[:, order]
            torch.testing.assert_close(
                routing,
                torch.cat((sorted_weights, torch.zeros_like(sorted_weights)), dim=-1),
                rtol=0,
                atol=0,
            )


def check_qwen_moe_routing_groups(world_size: int, rank: int) -> None:
    mesh = dist.init_device_mesh("cpu", (world_size,), mesh_dim_names=("tp",))
    check_qwen_moe_routing(mesh)
    # Exercise a nonzero global source and a group smaller than WORLD. TP2
    # additionally checks the one-rank-mesh path; TP4 checks a real broadcast.
    ranks = list(range(1, world_size, 2))
    subgroup = dist.new_group(ranks, backend="gloo")
    if rank in ranks:
        try:
            check_qwen_moe_routing(DeviceMesh.from_group(subgroup, "cpu"))
        finally:
            dist.destroy_process_group(subgroup)
    dist.barrier()


def check_styles(root: Path, world_size: int, rank: int) -> None:
    mesh = dist.init_device_mesh("cpu", (world_size,), mesh_dim_names=("tp",))
    model = PreTrainedModel(PretrainedConfig())
    with torch.device("meta"):
        model.col = nn.Linear(8, 11)
        model.row = nn.Linear(8, 11)
        model.grouped = nn.Linear(8, 7)
        model.grouped.bound = nn.Parameter(torch.empty(()))
        model.grouped_replicated = nn.Linear(8, 7)
        model.grouped_full = nn.Linear(8, 7)
        model.grouped_experts = nn.Module()
        model.grouped_experts.weight = nn.Parameter(torch.empty(2, 7, 8))
        model.embed = nn.Embedding(11, 8, padding_idx=10)
        model.hidden_embed = nn.Embedding(11, 11)
        model.experts = nn.Module()
        model.experts.gate_up_proj = nn.Parameter(torch.empty(2, 16, 8))
        model.experts.down_proj = nn.Parameter(torch.empty(2, 8, 8))
        model.scalar = nn.Linear(8, 8, bias=False)
        model.scalar.bound = nn.Parameter(torch.empty(()))
    model.init_parallel_plans()
    full: dict[str, torch.Tensor] = {
        name: torch.arange(param.numel(), dtype=torch.float32).reshape(param.shape)
        / 100
        for name, param in model.named_parameters()
    }
    grouped_num_shards = {
        "grouped": 2,
        "grouped_replicated": 1,
        "grouped_full": world_size,
        "grouped_experts": 2,
    }
    plan = prepare_spyre_tp_plan(
        model,
        {
            "col": "colwise_gather_output",
            "row": "rowwise_split_input",
            "embed": "embedding_rowwise",
            "hidden_embed": "embedding_colwise",
            "experts.gate_up_proj": "packed_colwise",
            "experts.down_proj": "rowwise",
            "scalar": "colwise",
        },
        cpu_staged_modules=("experts.gate_up_proj", "experts.down_proj"),
        grouped_colwise_modules=grouped_num_shards,
    )
    group_count = dist.get_pg_count()
    with spyre_tp_loading():
        resolved, _, _ = model._resolve_parallel_plans(
            DistributedConfig(tp_size=world_size, tp_plan=plan)
        )
        with torch.enable_grad():
            apply_tensor_parallelism(model, mesh, resolved)
        # HF loads from detached state_dict views; grouped metadata must survive.
        loading_state: dict[str, torch.Tensor] = model.state_dict()
    assert dist.get_pg_count() == group_count
    for name, placeholder in loading_state.items():
        assert isinstance(placeholder, DTensor), name
        op = SpyreShardOperation(placeholder)
        shard = op.shard_tensor(full[name], device="cpu", dtype=torch.float32)
        assert shard is not None
        parent, _, param = name.rpartition(".")
        if parent in grouped_num_shards:
            assert placeholder.device_mesh is mesh
            assert placeholder.placements == (Replicate(),)
            num_shards = grouped_num_shards[parent]
            shard_rank = rank // (world_size // num_shards)
            expected = (
                full[name].chunk(num_shards, dim=max(0, full[name].ndim - 2))[
                    shard_rank
                ]
                if full[name].ndim
                else full[name]
            )
            assert placeholder.shape == expected.shape
            if name == "grouped_experts.weight":
                for expert in range(2):
                    torch.testing.assert_close(
                        op.shard_tensor(
                            full[name][expert], tensor_idx=expert, device="cpu"
                        ),
                        expected[expert],
                    )
            elif name == "grouped.weight":
                # A converter supplying individual rows skips rows owned elsewhere.
                owned_rows = torch.arange(7).chunk(num_shards)[shard_rank].tolist()
                for row in range(7):
                    converted = op.shard_tensor(
                        full[name][row], tensor_idx=row, device="cpu"
                    )
                    if row in owned_rows:
                        torch.testing.assert_close(converted, full[name][row])
                    else:
                        assert converted is None
                with pytest.raises(ValueError, match="checkpoint shape"):
                    op.shard_tensor(full[name][:-1], device="cpu", dtype=torch.float32)
        elif name == "experts.gate_up_proj":
            expected = torch.cat(
                [
                    part.chunk(world_size, dim=1)[rank]
                    for part in full[name].chunk(2, dim=1)
                ],
                dim=1,
            )
            # The converter also accepts one checkpoint tensor per expert.
            for expert in range(2):
                per_expert = op.shard_tensor(
                    full[name][expert], tensor_idx=expert, device="cpu"
                )
                torch.testing.assert_close(per_expert, expected[expert])
                halves = [
                    op.shard_tensor(part, tensor_idx=expert, device="cpu")
                    for part in full[name][expert].chunk(2, dim=0)
                ]
                torch.testing.assert_close(torch.cat(halves, dim=0), expected[expert])
        elif name in ("row.weight", "experts.down_proj", "hidden_embed.weight"):
            expected = full[name].chunk(world_size, dim=-1)[rank]
        elif name in ("col.weight", "col.bias", "embed.weight", "scalar.weight"):
            expected = full[name].chunk(world_size, dim=0)[rank]
        else:
            expected = full[name]
        torch.testing.assert_close(shard, expected)
        checkpoint = root / f"slice-{rank}.safetensors"
        save_file({"weight": full[name]}, checkpoint)
        with safe_open(checkpoint, framework="pt", device="cpu") as handle:
            torch.testing.assert_close(
                op.shard_tensor(handle.get_slice("weight"), device="cpu"), expected
            )
        if name in ("col.weight", "grouped.weight"):
            # Clipped-linear converters reuse a matrix operation for scalar state.
            torch.testing.assert_close(
                op.shard_tensor(torch.tensor(3.0), device="cpu"), torch.tensor(3.0)
            )
        if name == "col.weight":
            # Blocked-FP8 checkpoints feed HF's dequantizer a float8 weight and a
            # smaller scale grid; neither is the parameter's shape or layout.
            fp8_weight = full[name].to(torch.float8_e4m3fn)
            # The float8 weight is identified by its own dtype, whatever dtype HF
            # requests; and it is never copied to the device.
            for requested_dtype in (None, torch.bfloat16):
                fp8_shard = op.shard_tensor(
                    fp8_weight, device="cpu", dtype=requested_dtype
                )
                assert fp8_shard is not None
                assert fp8_shard.device.type == "cpu"
                torch.testing.assert_close(
                    fp8_shard.float(),
                    fp8_weight.chunk(world_size, dim=0)[rank].float(),
                )
            assert (
                op.shard_tensor(fp8_weight, device="cpu", dtype=None).dtype
                == torch.float8_e4m3fn
            )
            scales = torch.arange(world_size * 2, dtype=torch.float32).reshape(-1, 1)
            scale_shard = op.shard_tensor(scales, device="cpu", dtype=None)
            torch.testing.assert_close(
                scale_shard, scales.chunk(world_size, dim=0)[rank]
            )
        model.get_submodule(parent)._parameters[param] = nn.Parameter(
            shard, requires_grad=False
        )
    assert dist.get_pg_count() == group_count

    inputs = torch.randn(2, 3, 8)
    for name, num_shards in grouped_num_shards.items():
        module = model.get_submodule(name)
        if isinstance(module, nn.Linear):
            expected_output = torch.nn.functional.linear(
                inputs, full[f"{name}.weight"], full[f"{name}.bias"]
            ).chunk(num_shards, dim=-1)[rank // (world_size // num_shards)]
            assert module.out_features == expected_output.shape[-1]
            torch.testing.assert_close(module(inputs), expected_output)
    torch.testing.assert_close(
        model.col(inputs),
        torch.nn.functional.linear(inputs, full["col.weight"], full["col.bias"]),
    )
    torch.testing.assert_close(
        model.row(inputs),
        torch.nn.functional.linear(inputs, full["row.weight"], full["row.bias"]),
    )
    ids = torch.tensor([[0, 4, 8], [1, 5, 10]])
    torch.testing.assert_close(
        model.embed(ids), torch.nn.functional.embedding(ids, full["embed.weight"])
    )
    torch.testing.assert_close(
        model.hidden_embed(ids),
        torch.nn.functional.embedding(ids, full["hidden_embed.weight"]),
    )
    assert plan["experts.gate_up_proj"] == SPYRE_CPU_PACKED_COLWISE
    assert plan["experts.down_proj"] == SPYRE_CPU_ROWWISE


def check_save_rejected(model: PreTrainedModel, destination: Path) -> None:
    for distributed_checkpoint in (False, True):
        with pytest.raises(NotImplementedError, match="save_pretrained.*Spyre TP"):
            model.save_pretrained(
                destination, distributed_checkpoint=distributed_checkpoint
            )
        assert not destination.exists(), "saving must fail before creating any files"


def check_vocab_parallel_loading(root: Path, world_size: int, rank: int) -> None:
    """Exercise automatic vocabulary TP with both tied and independent heads."""
    common = dict(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    for config, adapter, staged in (
        (
            GptOssConfig(**common, num_local_experts=4, num_experts_per_tok=2),
            hf_gpt_oss,
            ("model.layers.0.mlp.experts", "lm_head"),
        ),
        (
            Lfm2Config(**common, full_attn_idxs=[1]),
            hf_lfm2,
            (
                "model.layers.0.conv.conv",
                "model.layers.1.self_attn.q_layernorm",
                "model.layers.1.self_attn.k_layernorm",
            ),
        ),
        (
            SmolLM3Config(
                **common,
                no_rope_layers=[1, 0],
                pad_token_id=255,
                bos_token_id=1,
                eos_token_id=2,
            ),
            hf_smollm3,
            (),
        ),
    ):
        reference = AutoModelForCausalLM.from_config(config).eval()
        checkpoint = root / config.model_type
        if rank == 0:
            reference.save_pretrained(checkpoint)
        dist.barrier()
        model = hf_common.load_model_common(
            str(checkpoint),
            adapter,
            torch.float32,
            AutoModelForCausalLM,
            tp_plan="auto",
        )
        for name in staged:
            assert model.get_submodule(name)._hf_tp_plan == SPYRE_CPU_REPLICATED
        hf_common.move_model_to_spyre(model, adapter, torch.float32)
        assert _sharded_mesh_sizes(model) == [world_size]
        embedding = reference.get_input_embeddings()
        torch.testing.assert_close(
            model.get_input_embeddings().weight,
            embedding.weight.chunk(world_size)[rank],
        )
        # Include both sides of each shard boundary, even with four ranks.
        ids = torch.tensor([[1, 63, 64, 127, 128, 191, 192, 255]])
        hidden = hf_common.embed_text_tokens(model, ids)
        torch.testing.assert_close(hidden, embedding(ids))
        torch.testing.assert_close(
            hf_common.run_lm_head(model, hidden), reference.lm_head(hidden)
        )


def check_tp_sampling(model: PreTrainedModel, ids: torch.Tensor, rank: int) -> None:
    # Independent RNG streams must not change the inputs to the next collective.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234 + rank)
        initial_state = torch.get_rng_state()
        output = model.generate(
            ids,
            do_sample=True,
            max_new_tokens=3,
            return_dict_in_generate=True,
            output_scores=True,
        )
        if rank != 0:
            assert torch.equal(torch.get_rng_state(), initial_state)

    # Replay rank zero's draws from the processed scores on every rank.
    generator = torch.Generator().manual_seed(1234)
    expected = torch.cat(
        [
            torch.multinomial(scores.softmax(-1), 1, generator=generator)
            for scores in output.scores
        ],
        dim=1,
    )
    torch.testing.assert_close(output.sequences[:, ids.shape[1] :], expected)


def check_models(root: Path, world_size: int, rank: int) -> None:
    for family, config_cls, model_cls, adapter, kv_heads in (
        ("qwen3", Qwen3Config, Qwen3ForCausalLM, hf_qwen3, 4),
        ("granite", GraniteConfig, GraniteForCausalLM, hf_granite, 4),
        ("gemma3", Gemma3TextConfig, Gemma3ForCausalLM, hf_gemma3, 1),
        ("gemma4", Gemma4TextConfig, Gemma4ForCausalLM, hf_gemma4, 2),
        ("gemma4_replicated", Gemma4TextConfig, Gemma4ForCausalLM, hf_gemma4, 2),
        ("gemma4_moe", Gemma4TextConfig, Gemma4ForCausalLM, hf_gemma4_moe, 2),
        ("phi3", Phi3Config, Phi3ForCausalLM, hf_phi3, 4),
        ("phi3_padded", Phi3Config, Phi3ForCausalLM, hf_phi3, 4),
        ("phi3_replicated", Phi3Config, Phi3ForCausalLM, hf_phi3, 4),
        ("phi3_padded_replicated", Phi3Config, Phi3ForCausalLM, hf_phi3, 4),
        ("qwen3_5", Qwen3_5TextConfig, Qwen3_5ForCausalLM, hf_qwen3_5, 4),
        ("qwen3_5_moe", Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM, hf_qwen3_5_moe, 4),
        ("gemma2", Gemma2Config, Gemma2ForCausalLM, hf_gemma2, 4),
        ("olmo2", Olmo2Config, Olmo2ForCausalLM, hf_olmo2, 4),
        ("olmo3", Olmo3Config, Olmo3ForCausalLM, hf_olmo3, 4),
        ("granite_gather_padded", GraniteConfig, GraniteForCausalLM, hf_granite, 4),
    ):
        replicated = family.endswith("_replicated")
        padded = family.removesuffix("_replicated").endswith("_padded")
        base_family = family.removesuffix("_replicated").removesuffix("_padded")
        hidden_size = (
            384 if padded else 512 if base_family in ("phi3", "olmo3") else 256
        )
        tp_plan: str | dict[str, str] = {} if replicated else "auto"
        if family == "granite_gather_padded":
            # Exercise OLMo2's gathered attention layout on a model whose
            # physical head width must also be padded from 96 to 128.
            tp_plan = {
                f"model.layers.*.self_attn.{name}": "colwise_gather_output"
                for name in ("q_proj", "k_proj", "v_proj")
            }
            tp_plan["model.layers.*.self_attn.o_proj"] = "rowwise_split_input"
        config = config_cls(
            vocab_size=131,
            hidden_size=hidden_size,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=8 if family == "gemma2" else 4,
            num_key_value_heads=kv_heads,
            head_dim=96 if padded else 128,
            max_position_embeddings=256,
            tie_word_embeddings=False,
            pad_token_id=0,
            eos_token_id=None,
            bos_token_id=1,
            **(
                {
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 256,
                    "shared_expert_intermediate_size": 256,
                    "layer_types": [
                        (
                            "full_attention"
                            if base_family == "phi3"
                            else "linear_attention"
                        ),
                        "full_attention",
                    ],
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "rope_parameters": {
                        "rope_type": "default",
                        "rope_theta": 10000.0,
                        "partial_rotary_factor": 0.75,
                    },
                }
                if base_family in ("phi3", "qwen3_5", "qwen3_5_moe")
                else (
                    {
                        "global_head_dim": 128,
                        "vocab_size_per_layer_input": 131,
                        "hidden_size_per_layer_input": (
                            0 if family == "gemma4_moe" else 64
                        ),
                        "layer_types": ["sliding_attention", "full_attention"],
                        "sliding_window": 128,
                        "enable_moe_block": family == "gemma4_moe",
                        "num_experts": 4,
                        "top_k_experts": 2,
                        "moe_intermediate_size": 256,
                    }
                    if base_family in ("gemma4", "gemma4_moe")
                    else {}
                )
            ),
        )
        if isinstance(config, Olmo3Config):
            config.layer_types = ["sliding_attention", "full_attention"]
        reference = model_cls(config).eval()
        checkpoint = root / family
        if rank == 0:
            reference.save_pretrained(checkpoint)
        dist.barrier()
        ids = torch.tensor([[1, 3, 5, 7], [1, 4, 6, 8]])
        expected = reference(ids, use_cache=False).logits
        loaded = hf_common.load_model_common(
            str(checkpoint),
            adapter,
            torch.float32,
            AutoModelForCausalLM,
            tp_plan=tp_plan,
        )
        assert not any(isinstance(param, DTensor) for param in loaded.parameters())
        if family == "olmo3":
            assert loaded.lm_head._hf_tp_plan == SPYRE_CPU_REPLICATED
        if base_family == "phi3":
            # The same checkpoint uses HF's row-wise rule in auto mode, but
            # an explicit empty plan must still load the full embedding.
            weight = reference.get_input_embeddings().weight
            torch.testing.assert_close(
                loaded.get_input_embeddings().weight,
                weight if replicated else weight.chunk(world_size)[rank],
            )
        if base_family in ("gemma4_moe", "qwen3_5_moe"):
            for name, experts in loaded.named_modules():
                if not name.endswith(".experts"):
                    continue
                reference_experts: nn.Module = reference.get_submodule(name)
                assert experts.gate_up_proj.device.type == "cpu"
                assert experts.down_proj.device.type == "cpu"
                assert experts.gate_up_proj.shape == (
                    config.num_experts,
                    reference_experts.gate_up_proj.shape[1] // world_size,
                    hidden_size,
                )
                assert experts.down_proj.shape == (
                    config.num_experts,
                    hidden_size,
                    reference_experts.down_proj.shape[2] // world_size,
                )
                assert experts._hf_device_mesh.size() == world_size
        if family == "qwen3":
            check_save_rejected(loaded, root / "save-before-preparation")
        torch.testing.assert_close(
            loaded(ids, use_cache=False).logits, expected, atol=2e-6, rtol=2e-5
        )
        if family == "qwen3_5":
            linear_attn: nn.Module = loaded.model.layers[0].linear_attn
            assert linear_attn.in_proj_a.weight.shape[0] == 4
            assert linear_attn.in_proj_b.weight.shape[0] == 4
            assert linear_attn.in_proj_qkv.weight.shape[0] == 1024 // world_size
        del loaded
        if family == "gemma4_moe":
            # Preparation uses Spyre-only packed-expert DMA/operators. The
            # compiled hardware suite covers generation; CPU checks the real
            # checkpoint converter, local placement, and stock TP forward.
            continue
        spyre = auto_spyre_model.AutoSpyreModelForCausalLM.from_pretrained(
            str(checkpoint), dtype=torch.float32, tp_plan=tp_plan
        )
        expected_mesh_sizes = [] if replicated else [world_size]
        assert _sharded_mesh_sizes(spyre) == expected_mesh_sizes, family
        if family == "qwen3":
            check_save_rejected(spyre, root / "save-after-preparation")
            check_tp_sampling(spyre, ids, rank)
        if family == "phi3_padded":
            projection = spyre.model.layers[0].self_attn.o_proj
            assert projection.weight.shape == (384, 512 // world_size)
            # Preparation keeps only this rank's heads, so the whole fused
            # weights are dropped and o_proj reduces inside the compiled block.
            assert spyre.model.layers[0].self_attn.qkv_proj is None
            assert spyre.model.layers[0].mlp.gate_up_proj is None
        if base_family == "phi3" and replicated:
            # An explicit empty plan leaves o_proj/down_proj replicated (yet
            # still on a mesh), so every rank must run the full model.
            layer = spyre.model.layers[0]
            assert layer.self_attn.o_proj.weight.shape == (hidden_size, 512)
            assert layer.mlp.down_proj.weight.shape == (hidden_size, 512)
            assert layer.self_attn.qkv_proj is not None
            assert not hasattr(spyre, "_spyre_kv_shapes")
        expected_generation = reference.generate(
            ids,
            max_new_tokens=3,
            do_sample=False,
            return_dict_in_generate=True,
            output_logits=True,
        )
        actual = spyre.generate(
            ids,
            max_new_tokens=3,
            do_sample=False,
            return_dict_in_generate=True,
            output_logits=True,
        )
        torch.testing.assert_close(actual.sequences, expected_generation.sequences)
        for got, want in zip(actual.logits, expected_generation.logits, strict=True):
            torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-4)
        del spyre

    # Tied vocabulary weights must follow the embedding's local shard and be
    # gathered exactly once by the adapter's prepared LM head.
    tied_config = Qwen3Config(
        vocab_size=131,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=128,
        tie_word_embeddings=True,
        eos_token_id=None,
        pad_token_id=0,
    )
    tied_reference = Qwen3ForCausalLM(tied_config).eval()
    expected_tokens = tied_reference.generate(ids, max_new_tokens=3, do_sample=False)
    for omitted in ("lm_head.weight", "model.embed_tokens.weight"):
        checkpoint = root / f"tied-{omitted}"
        if rank == 0:
            tied_reference.config.save_pretrained(checkpoint)
            state = dict(tied_reference.state_dict())
            state.pop(omitted)
            save_file(state, checkpoint / "model.safetensors")
        dist.barrier()
        tied_model = auto_spyre_model.AutoSpyreModelForCausalLM.from_pretrained(
            str(checkpoint),
            dtype=torch.float32,
            tp_plan={"model.embed_tokens": "embedding_rowwise"},
        )
        torch.testing.assert_close(
            tied_model.generate(ids, max_new_tokens=3, do_sample=False), expected_tokens
        )

    # Explicit overrides must win over a wildcard, and unspecified rules in an
    # explicit plan must not be silently merged back from the model defaults.
    probe = Qwen3ForCausalLM(
        config=Qwen3Config(
            vocab_size=131,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=128,
        )
    )
    plan = prepare_spyre_tp_plan(
        probe,
        {"model.layers.*.self_attn.k_proj": "colwise"},
        grouped_colwise_modules={"model.layers.0.self_attn.k_proj": 2},
    )
    checkpoint = root / "exact"
    if rank == 0:
        probe.save_pretrained(checkpoint)
    dist.barrier()
    with spyre_tp_loading():
        loaded = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            distributed_config=DistributedConfig(tp_size=world_size, tp_plan=plan),
        )
    assert loaded.model.layers[0].self_attn.k_proj.weight.shape[0] == 256
    assert loaded.model.layers[1].self_attn.k_proj.weight.shape[0] == 512 // world_size
    assert loaded.model.layers[0].self_attn.q_proj.weight.shape[0] == 512
    assert loaded.tp_plan["model.layers.*.self_attn.k_proj"] == SPYRE_COLWISE


def check_tied_checkpoint_aliases(world_size: int) -> None:
    from transformers import modeling_utils

    reference = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            tie_word_embeddings=True,
        )
    ).eval()
    embedding_key = "model.embed_tokens.weight"
    head_key = "lm_head.weight"
    ids = torch.tensor([[1, 3, 5]])
    expected = reference(ids).logits
    plan = prepare_spyre_tp_plan(reference, {})

    for omitted in (head_key, embedding_key):
        state = dict(reference.state_dict())
        state.pop(omitted)
        stock = Qwen3ForCausalLM.from_pretrained(
            None, config=reference.config, state_dict=state, dtype=torch.float32
        ).eval()
        torch.testing.assert_close(stock(ids).logits, expected, atol=0, rtol=0)
        with (
            spyre_tp_loading(),
            patch.object(
                modeling_utils,
                "_dtensor_from_local_like",
                side_effect=AssertionError("tied aliases must not allocate DTensors"),
            ),
        ):
            loaded = Qwen3ForCausalLM.from_pretrained(
                None,
                config=reference.config,
                state_dict=state,
                dtype=torch.float32,
                distributed_config=DistributedConfig(tp_size=world_size, tp_plan=plan),
            ).eval()
        assert loaded.model.embed_tokens.weight is loaded.lm_head.weight
        assert not any(isinstance(param, DTensor) for param in loaded.parameters())
        torch.testing.assert_close(loaded(ids).logits, expected, atol=0, rtol=0)

    for invalid in ("both_missing", embedding_key, head_key, "unrelated_missing"):
        state = dict(reference.state_dict())
        if invalid == "both_missing":
            state.pop(embedding_key)
            state.pop(head_key)
        elif invalid == "unrelated_missing":
            state.pop(embedding_key)
            state.pop("model.layers.0.self_attn.q_proj.weight")
        else:
            state.pop(head_key if invalid == embedding_key else embedding_key)
            state[invalid] = state[invalid][:-1]
        with (
            spyre_tp_loading(),
            pytest.raises(
                ValueError, match="Spyre TP requires complete checkpoint weights"
            ),
        ):
            Qwen3ForCausalLM.from_pretrained(
                None,
                config=reference.config,
                state_dict=state,
                dtype=torch.float32,
                ignore_mismatched_sizes=True,
                distributed_config=DistributedConfig(tp_size=world_size, tp_plan=plan),
            )


def check_incomplete_checkpoints(root: Path, rank: int) -> None:
    reference = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
        )
    ).eval()
    module_name = "model.layers.0.self_attn.q_proj"
    key = f"{module_name}.weight"
    for missing in (True, False):
        checkpoint = root / ("missing" if missing else "mismatched")
        if rank == 0:
            state = dict(reference.state_dict())
            if missing:
                state.pop(key)
            else:
                state[key] = state[key][:-1]
            reference.save_pretrained(checkpoint, state_dict=state)
        dist.barrier()
        for staged in (False, True):
            plan = prepare_spyre_tp_plan(
                reference,
                {module_name: "colwise"},
                cpu_replicated_modules={module_name} if staged else (),
            )
            with (
                spyre_tp_loading(),
                pytest.raises(
                    ValueError, match="Spyre TP requires complete checkpoint weights"
                ) as caught,
            ):
                AutoModelForCausalLM.from_pretrained(
                    checkpoint,
                    ignore_mismatched_sizes=True,
                    distributed_config=DistributedConfig(
                        tp_size=dist.get_world_size(), tp_plan=plan
                    ),
                )
            assert key in str(caught.value)


def main() -> None:
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(522)
    torch.compile = _eager
    dist.init_process_group("gloo")
    root = Path(sys.argv[1])
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    try:
        with (
            patch("torch._C._get_accelerator", return_value=torch.device("cpu")),
            patch.object(hf_qwen3_5_moe, "_prefill_routed_experts", _cpu_prefill),
            torch.no_grad(),
        ):
            check_styles(root, world_size, rank)
            check_vocab_parallel_loading(root, world_size, rank)
            check_models(root, world_size, rank)
            check_tied_checkpoint_aliases(world_size)
            check_incomplete_checkpoints(root, rank)
            check_qwen_moe_routing_groups(world_size, rank)
        print(
            f"TP{world_size} rank {rank}: all loading, placement and numerical checks passed",
            flush=True,
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
