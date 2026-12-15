# Copyright 2025 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Focused Spyre tests for model and adapter components.

These tests exercise hardware-specific behavior without loading a complete model.
Run them explicitly on a Spyre pod::

    pytest -s -vvv tests/spyre/test_model_components_spyre.py
"""

import copy
import tempfile
from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_spyre  # noqa: F401
from transformers import GraniteConfig, PixtralVisionConfig
from transformers.models.granite.modeling_granite import (
    GraniteAttention,
    GraniteRotaryEmbedding,
)
from transformers.models.pixtral.modeling_pixtral import (
    PixtralAttentionLayer,
    PixtralVisionRotaryEmbedding,
)

from hf_adapters import (
    _qwen_commons,
    hf_common,
    hf_qwen3_5,
    hf_qwen3_5_moe,
    hf_qwen4_moe,
)
from hf_adapters.auto_spyre_model import AutoSpyreModelForCausalLM
from hf_adapters.hf_common import (
    BLOCK_SIZE,
    _move_to_spyre_with_layout,
    apply_rope_matmul,
    pad_lm_head,
    prepare_rope_and_heads,
)
from hf_adapters.hf_pixtral_vision import (
    _build_pixtral_rope_cos_sin,
    _make_compiled_pixtral_block,
    _pixtral_position_ids,
)
from tests._qwen3_5_helpers import qwen3_5_model, run_qwen3_5_chunks
from tests._qwen4_helpers import qwen4_model, run_qwen4_chunks

pytestmark = pytest.mark.requires_spyre


class _Layer(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = GraniteAttention(config, layer_idx=0)


class _Model(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        # Granite 3.3 2B attention geometry. Keep only the modules needed by
        # prepare_rope_and_heads rather than constructing a complete causal LM.
        self.config = GraniteConfig(
            hidden_size=2048,
            intermediate_size=8192,
            num_hidden_layers=1,
            num_attention_heads=32,
            num_key_value_heads=8,
            vocab_size=49159,
            max_position_embeddings=131072,
            attention_multiplier=0.015625,
            rope_parameters={"rope_theta": 10000000.0, "rope_type": "default"},
        )
        self.config.head_dim = 64
        self.layers = torch.nn.ModuleList([_Layer(self.config)])
        self.rotary_emb = GraniteRotaryEmbedding(self.config)
        self.to(dtype)


class _AttentionRunner(torch.nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.attn = attn

    def forward(self, hidden_states, selected_freqs):
        return _attention_forward(self.attn, hidden_states, selected_freqs)


def _attention_forward(attn, hidden_states, selected_freqs):
    batch_size, seq_len, _ = hidden_states.shape
    q = (
        attn.q_proj(hidden_states)
        .view(batch_size, seq_len, -1, attn.head_dim)
        .transpose(1, 2)
    )
    k = (
        attn.k_proj(hidden_states)
        .view(batch_size, seq_len, -1, attn.head_dim)
        .transpose(1, 2)
    )
    v = (
        attn.v_proj(hidden_states)
        .view(batch_size, seq_len, -1, attn.head_dim)
        .transpose(1, 2)
    )
    q = apply_rope_matmul(q, selected_freqs)
    k = apply_rope_matmul(k, selected_freqs)
    attn_output = F.scaled_dot_product_attention(
        q,
        k,
        v,
        dropout_p=0.0,
        scale=attn.scaling,
        enable_gqa=True,
    )
    attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, -1)
    return attn.o_proj(attn_output)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_embedding_module(dtype):
    """Exercise production-sized embedding transfer and gathers on Spyre.

    Verifies that torch-spyre's patched ``Module.to`` path accepts a large
    embedding table, selects a gather-compatible layout, and preserves CPU
    lookup results for the first, middle, and last vocabulary rows in both
    supported 16-bit dtypes.
    """

    # Gemma 4 12B text embedding geometry.
    vocab_size = 262144
    hidden_size = 3840

    torch.manual_seed(42)

    input_ids = torch.tensor([[0, vocab_size // 2, vocab_size - 1]], dtype=torch.int64)
    embedding = torch.nn.Embedding(
        num_embeddings=vocab_size,
        embedding_dim=hidden_size,
        dtype=dtype,
    )
    torch.nn.init.normal_(embedding.weight, mean=0.0, std=0.02)

    # Run the CPU reference before moving the module to Spyre.
    with torch.no_grad():
        cpu_output = embedding(input_ids)

    # Module.to("spyre") routes embeddings through load_model_to_spyre(), which
    # assigns the indirect-access layout required by the gather kernel.
    assert getattr(
        torch.nn.Module.to, "_spyre_patched", False
    ), "torch-spyre did not patch torch.nn.Module.to"
    embedding.to("spyre")

    with torch.no_grad():
        spyre_output = embedding(input_ids.to("spyre")).to("cpu")

    torch.testing.assert_close(spyre_output, cpu_output, rtol=0, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_padded_lm_head(dtype):
    """Exercise smooth-stick padding of a production-sized LM head.

    Starts from an aligned 2374-stick vocabulary whose large prime factor can
    overflow Spyre's per-core EAR during bundling. Verifies that ``pad_lm_head``
    advances it to a safe stick count, that the resulting large projection
    compiles in both supported 16-bit dtypes, that original-vocabulary logits
    match the unpadded CPU projection, and that padded logits remain exactly
    zero.
    """

    vocab_size = 151936
    hidden_size = 4096

    torch.manual_seed(42)

    model = torch.nn.Module()
    model.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False, dtype=dtype)
    hidden_states = torch.randn(1, 1, hidden_size, dtype=dtype)

    with torch.no_grad():
        cpu_output = model.lm_head(hidden_states)

    pad_lm_head(model)
    padded_vocab_size = model.lm_head.weight.shape[0]
    assert padded_vocab_size % BLOCK_SIZE == 0
    assert padded_vocab_size > vocab_size

    model.lm_head.to("spyre")
    compiled_lm_head = torch.compile(model.lm_head, dynamic=False)

    with torch.no_grad():
        spyre_output = compiled_lm_head(hidden_states.to("spyre")).to("cpu")

    torch.testing.assert_close(
        spyre_output[..., :vocab_size], cpu_output, rtol=0, atol=2e-2
    )
    torch.testing.assert_close(
        spyre_output[..., vocab_size:],
        torch.zeros_like(spyre_output[..., vocab_size:]),
        rtol=0,
        atol=0,
    )


def test_pixtral_compiled_block():
    """Exercise a complete production-sized Pixtral encoder block on Spyre.

    Covers native 64-wide heads, projections, stock 2D RoPE, bidirectional SDPA,
    residual connections, and the SwiGLU MLP using Ministral-3's vision
    configuration and a representative stick-aligned image-patch sequence.
    """

    torch.manual_seed(42)

    config = PixtralVisionConfig(
        hidden_size=1024,
        intermediate_size=4096,
        num_hidden_layers=1,
        num_attention_heads=16,
        image_size=1540,
        patch_size=14,
    )
    layer = PixtralAttentionLayer(config).eval().to(torch.bfloat16)

    head_dim = config.hidden_size // config.num_attention_heads
    compiled_block = _make_compiled_pixtral_block(
        layer,
        config.num_attention_heads,
        head_dim,
        head_dim**-0.5,
    )
    _move_to_spyre_with_layout(layer, torch.bfloat16)

    h_patches, w_patches = 55, 64
    sequence_length = h_patches * w_patches  # 3520, already stick-aligned.
    hidden_states = torch.randn(
        1, sequence_length, config.hidden_size, dtype=torch.bfloat16
    )
    # Build axial cos/sin on CPU using the same helpers as prefill_vision_tower.
    # The compiled block takes [1, sequence_length, head_dim] cos/sin tensors.
    position_ids = _pixtral_position_ids(h_patches, w_patches)
    inv_freq = PixtralVisionRotaryEmbedding(config).inv_freq
    cos, sin = _build_pixtral_rope_cos_sin(inv_freq, position_ids, hidden_states.dtype)
    cos = cos.unsqueeze(0)
    sin = sin.unsqueeze(0)
    attn_mask = torch.zeros(
        1, 1, sequence_length, sequence_length, dtype=torch.bfloat16
    )

    with torch.no_grad():
        output = compiled_block(
            hidden_states.to("spyre"),
            cos.to("spyre"),
            sin.to("spyre"),
            attn_mask.to("spyre"),
        ).to("cpu")

    assert output.shape == hidden_states.shape
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_prepare_rope_and_heads_padded_attention_matches_cpu(dtype):
    """Exercise Granite head padding, RoPE preparation, and compiled attention.

    Uses Granite 3.3 2B geometry, whose 64-element heads must be padded to 128
    for Spyre's matmul-based RoPE. Verifies the projection and RoPE dimensions,
    preserved attention scaling, CPU equivalence of the padded adapter path to
    stock Hugging Face attention, production RoPE dtype propagation and cache
    prebuild during model transfer, and compiled Spyre output parity in both
    supported 16-bit dtypes.
    """

    torch.manual_seed(42)

    model = _Model(dtype).eval()
    attn = model.layers[0].self_attn
    hidden_states = torch.randn(1, BLOCK_SIZE, model.config.hidden_size, dtype=dtype)
    position_ids = torch.arange(BLOCK_SIZE).unsqueeze(0)

    with torch.no_grad():
        cos, sin = model.rotary_emb(hidden_states, position_ids)
        cpu_output, _ = attn(
            hidden_states,
            position_embeddings=(cos, sin),
        )

    freqs = torch.outer(position_ids[0].float(), model.rotary_emb.inv_freq)
    cpu_freqs = torch.stack(
        [torch.cos(freqs), -torch.sin(freqs), torch.sin(freqs), torch.cos(freqs)],
        dim=1,
    ).view(1, BLOCK_SIZE, 2, 2, model.config.head_dim // 2)
    cpu_freqs = cpu_freqs.to(dtype)

    original_scaling = attn.scaling
    prepare_rope_and_heads(model)

    padded_head_dim = 2 * BLOCK_SIZE
    assert model._spyre_head_dim == padded_head_dim
    assert attn.head_dim == padded_head_dim
    assert attn.scaling == original_scaling
    assert (
        attn.q_proj.out_features == model.config.num_attention_heads * padded_head_dim
    )
    assert (
        attn.k_proj.out_features == model.config.num_key_value_heads * padded_head_dim
    )
    assert (
        attn.v_proj.out_features == model.config.num_key_value_heads * padded_head_dim
    )
    assert attn.o_proj.in_features == model.config.num_attention_heads * padded_head_dim

    identity_padding = torch.zeros(
        1,
        BLOCK_SIZE,
        2,
        2,
        (padded_head_dim - model.config.head_dim) // 2,
        dtype=dtype,
    )
    identity_padding[:, :, 0, 0, :] = 1
    identity_padding[:, :, 1, 1, :] = 1
    padded_cpu_freqs = torch.cat([cpu_freqs, identity_padding], dim=-1)
    with torch.no_grad():
        padded_cpu_output = _attention_forward(attn, hidden_states, padded_cpu_freqs)
    torch.testing.assert_close(padded_cpu_output, cpu_output, rtol=0, atol=2e-3)

    _move_to_spyre_with_layout(model, dtype)
    spyre_freqs = model._spyre_rope(hidden_states, position_ids)
    assert spyre_freqs.shape[-1] == padded_head_dim // 2

    runner = _AttentionRunner(attn)
    compiled_runner = torch.compile(runner, dynamic=False)
    with torch.no_grad():
        spyre_output = compiled_runner(hidden_states.to("spyre"), spyre_freqs).to("cpu")

    torch.testing.assert_close(spyre_output, cpu_output, rtol=0, atol=2e-2)


def _qwen4_eager(function: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
    return function


def _qwen4_cpu_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.cpu()
    return value


def _qwen4_report_top1_mismatches(
    actual: torch.Tensor, expected: torch.Tensor, validity: torch.Tensor
) -> None:
    actual_top: torch.Tensor = actual.argmax(-1)
    expected_top: torch.Tensor = expected.argmax(-1)
    positions: list[list[int]] = (
        (validity & (actual_top != expected_top)).nonzero().tolist()
    )
    for batch, position in positions:
        observed: torch.Tensor = actual[batch, position].float()
        reference: torch.Tensor = expected[batch, position].float()
        scores: torch.Tensor = reference.topk(2).values
        print(
            f"hybrid mismatch batch={batch} position={position} "
            f"CPU={expected_top[batch, position].item()} "
            f"Spyre={actual_top[batch, position].item()} "
            f"margin={(scores[0] - scores[1]).item()} "
            f"max_error={(observed - reference).abs().max().item()} "
            f"max_logit={reference.abs().max().item()}",
            flush=True,
        )


def _qwen4_check_stage_output(
    actual: Any,
    expected: Any,
    stage: str,
    validity: torch.Tensor | None = None,
) -> None:
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        for index, (got, wanted) in enumerate(zip(actual, expected, strict=True)):
            _qwen4_check_stage_output(got, wanted, f"{stage}[{index}]", validity)
        return
    assert isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor)
    if stage.endswith(".token[2]") or (
        ".token.call" in stage and stage.endswith("[2]")
    ):
        actual = _qwen_commons.join_hilo(
            *actual.cpu().reshape(2, -1, *actual.shape[-2:])
        )
        expected = _qwen_commons.join_hilo(
            *expected.reshape(2, -1, *expected.shape[-2:])
        )
    actual = actual.cpu()
    if validity is not None:
        # Padding-only rows have no reference attention result. Check all live
        # token rows; convolution and recurrent state still compare in full.
        if expected.ndim >= 3 and expected.shape[:2] == validity.shape:
            actual, expected = actual[validity], expected[validity]
        elif expected.ndim == 2 and expected.shape[0] == validity.numel():
            active_rows: torch.Tensor = validity.flatten()
            actual, expected = actual[active_rows], expected[active_rows]
        elif (
            expected.ndim == 4
            and (expected.shape[0], expected.shape[2]) == validity.shape
        ):
            actual = actual.movedim(2, 1)[validity]
            expected = expected.movedim(2, 1)[validity]
    maximum = expected.float().abs().max().item()

    def failure_message(message: str) -> str:
        return f"Qwen4 device stage {stage}: {message}"

    torch.testing.assert_close(
        actual,
        expected,
        atol=max(1e-6, 0.02 * maximum),
        rtol=0.02,
        msg=failure_message,
    )


def _qwen4_checked_stage(
    actual: Callable[..., Any], expected: Callable[..., Any], stage: str
) -> Callable[..., Any]:
    def checked(*args: Any, **kwargs: Any) -> Any:
        got: Any = actual(*args, **kwargs)
        wanted: Any = expected(*(_qwen4_cpu_value(value) for value in args), **kwargs)
        _qwen4_check_stage_output(got, wanted, stage)
        return got

    return checked


@torch.no_grad()
def test_qwen4_device_stage_lowering_spyre(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check compiled stages with identical inputs, before drift can accumulate."""
    reference = qwen4_model(torch.float16)
    adapted = copy.deepcopy(reference)
    with monkeypatch.context() as context:
        context.setattr(hf_common, "DEVICE", "cpu")
        context.setattr(torch, "compile", _qwen4_eager)
        hf_qwen4_moe.prepare_for_spyre(reference, use_native_cpu=False)
    hf_common.move_model_to_spyre(adapted, hf_qwen4_moe, torch.float16)
    actual_blocks: list[hf_qwen4_moe.Stages] = getattr(
        adapted, "_spyre_compiled_blocks"
    )
    expected_blocks: list[hf_qwen4_moe.Stages] = getattr(
        reference, "_spyre_compiled_blocks"
    )
    for index, (actual, expected) in enumerate(
        zip(actual_blocks, expected_blocks, strict=True)
    ):
        for name, function in actual.items():
            actual[name] = _qwen4_checked_stage(
                function, expected[name], f"{index}.{name}"
            )
    for name in (
        "_spyre_expand_streams",
        "_spyre_add_ple",
        "_spyre_final_hc_norm",
        "_spyre_compiled_norm",
    ):
        setattr(
            adapted,
            name,
            _qwen4_checked_stage(
                getattr(adapted, name), getattr(reference, name), name
            ),
        )
    ids = torch.randint(3, 128, (2, 129))
    validity = torch.ones_like(ids, dtype=torch.bool)
    run_qwen4_chunks(adapted, ids, validity, [64, 64, 1], device=hf_common.DEVICE)


@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_qwen4_hybrid_chunks_and_decode_spyre(padded: bool) -> None:
    reference = qwen4_model(torch.float16)
    adapted = copy.deepcopy(reference)
    ids = torch.randint(3, 128, (2 if padded else 1, 131))
    ids[:, 63] = 2
    validity = torch.ones_like(ids, dtype=torch.bool)
    if padded:
        validity[0, :7] = False
        validity[1, :11] = False
    positions = (validity.long().cumsum(1) - 1).clamp_min(0)
    # The native reference must run before preparation changes model modules.
    expected = reference(
        input_ids=ids,
        attention_mask=validity.long(),
        position_ids=positions,
        use_cache=False,
    ).logits
    hf_common.move_model_to_spyre(adapted, hf_qwen4_moe, torch.float16)
    actual, _, _ = run_qwen4_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(
        actual.float(), expected.float(), dim=-1
    )
    print(f"hybrid minimum cosine={cosine[validity].min().item()}", flush=True)
    _qwen4_report_top1_mismatches(actual, expected, validity)
    assert cosine[validity].min().item() > 0.999
    # Equal FP16 maxima can select different token IDs across devices. Require
    # the chosen token to attain the exact native maximum, including ties.
    selected_native_scores: torch.Tensor = expected.gather(
        -1, actual.argmax(-1, keepdim=True)
    ).squeeze(-1)
    torch.testing.assert_close(
        selected_native_scores[validity], expected.amax(-1)[validity], atol=0, rtol=0
    )
    repeated, _, _ = run_qwen4_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)


@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_qwen4_dense_attention_matches_cpu_indexer_path_spyre(
    monkeypatch: pytest.MonkeyPatch, padded: bool
) -> None:
    """Skipping the indexer must preserve device logits and state bit for bit."""
    reference = qwen4_model(torch.float16, indexer_budget=1024)
    adapted = copy.deepcopy(reference)
    ids: torch.Tensor = torch.randint(3, 128, (2 if padded else 1, 131))
    ids[:, 63] = 2
    validity: torch.Tensor = torch.ones_like(ids, dtype=torch.bool)
    if padded:
        validity[0, :7] = False
        validity[1, :11] = False
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    expected: torch.Tensor = reference(
        input_ids=ids,
        attention_mask=validity.long(),
        position_ids=positions,
        use_cache=False,
    ).logits
    hf_common.move_model_to_spyre(adapted, hf_qwen4_moe, torch.float16)
    allocate = hf_qwen4_moe._allocate_caches

    def allocate_cpu_indexer_caches(
        model: Any,
        batch_size: int,
        max_cache_len: int,
        dtype: torch.dtype,
        device: str | torch.device,
    ) -> tuple[list[hf_qwen4_moe.CacheEntry], list[hf_qwen4_moe.CacheEntry]]:
        keys, values = allocate(model, batch_size, max_cache_len, dtype, device)
        auxiliary = keys[-1]
        assert isinstance(auxiliary, hf_qwen4_moe.Qwen4AuxiliaryCache)
        auxiliary.use_dense_attention = False
        return keys, values

    chunks: list[int] = [64, 64, 1, 1, 1]
    with monkeypatch.context() as context:
        context.setattr(hf_qwen4_moe, "_allocate_caches", allocate_cpu_indexer_caches)
        baseline, baseline_keys, baseline_values = run_qwen4_chunks(
            adapted, ids, validity, chunks, device=hf_common.DEVICE
        )
    actual, keys, values = run_qwen4_chunks(
        adapted, ids, validity, chunks, device=hf_common.DEVICE
    )
    auxiliary = keys[-1]
    assert isinstance(auxiliary, hf_qwen4_moe.Qwen4AuxiliaryCache)
    assert auxiliary.use_dense_attention
    assert auxiliary.cache.get_compression_tail(1) is None
    torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
    for original_caches, optimized_caches in (
        (baseline_keys[:-1], keys[:-1]),
        (baseline_values[:-1], values[:-1]),
    ):
        for original, optimized in zip(original_caches, optimized_caches, strict=True):
            assert isinstance(original, torch.Tensor)
            assert isinstance(optimized, torch.Tensor)
            torch.testing.assert_close(original.cpu(), optimized.cpu(), atol=0, rtol=0)
    assert torch.isfinite(actual).all()
    cosine: torch.Tensor = torch.nn.functional.cosine_similarity(
        actual.float(), expected.float(), dim=-1
    )
    assert cosine[validity].min().item() > 0.999


@pytest.mark.usefixtures("spyre_tp_group")
@pytest.mark.parametrize("dense_attention", [False, True])
@torch.no_grad()
def test_qwen4_tp_generation_spyre(
    monkeypatch: pytest.MonkeyPatch, dense_attention: bool
) -> None:
    reference = qwen4_model(
        torch.float16, indexer_budget=1024 if dense_attention else None
    )
    ids = torch.tensor([[4, 5, 6, 7, 8], [9, 10, 11, 12, 13]])
    kwargs: dict[str, Any] = {
        "max_new_tokens": 3,
        "do_sample": False,
        "eos_token_id": None,
        "return_dict_in_generate": True,
        "output_logits": True,
    }
    expected = reference.generate(input_ids=ids, **kwargs)
    normalized = hf_common.normalize_generation_inputs(
        input_ids=ids, pad_to_multiple=hf_common.BLOCK_SIZE
    )
    prefill_validity: torch.Tensor = normalized.normalize_token_aligned(
        torch.ones_like(ids), pad_value=0
    ).bool()
    with tempfile.TemporaryDirectory(prefix="qwen4-tp-") as local_checkpoint:
        paths = [local_checkpoint]
        dist.broadcast_object_list(paths, src=0)
        if dist.get_rank() == 0:
            reference.save_pretrained(paths[0])
        dist.barrier()
        loaded: Any = AutoSpyreModelForCausalLM.from_pretrained(
            paths[0], dtype=torch.float16, tp_plan="auto"
        )
        dist.barrier()

    for index, layer in enumerate(reference.model.layers):
        if layer.ple is not None:
            actual_ple: Any = loaded.model.layers[index].ple
            for name, expected_buffer in layer.ple.named_buffers():
                actual_buffer: torch.Tensor = actual_ple.get_buffer(name)
                torch.testing.assert_close(
                    actual_buffer.cpu(),
                    expected_buffer,
                    atol=0,
                    rtol=0,
                    msg=f"Qwen4 TP layer {index} PLE buffer {name}",
                )
    sharded = copy.deepcopy(reference)
    for layer in sharded.model.layers:
        experts: Any = layer.mlp.experts
        intermediate: int = experts.gate_up_proj.shape[1] // 2
        width: int = intermediate // dist.get_world_size()
        start: int = dist.get_rank() * width
        stop: int = start + width
        experts.gate_up_proj = torch.nn.Parameter(
            torch.cat(
                (
                    experts.gate_up_proj[:, start:stop],
                    experts.gate_up_proj[:, intermediate + start : intermediate + stop],
                ),
                dim=1,
            ),
            requires_grad=False,
        )
        experts.down_proj = torch.nn.Parameter(
            experts.down_proj[:, :, start:stop].contiguous(), requires_grad=False
        )
    with monkeypatch.context() as context:
        context.setattr(hf_common, "DEVICE", "cpu")
        context.setattr(torch, "compile", _qwen4_eager)
        hf_qwen4_moe.prepare_for_spyre(reference, use_native_cpu=False)
        hf_qwen4_moe.prepare_for_spyre(sharded, use_native_cpu=False)

    recordings: dict[str, list[Any]] = {}

    def snapshot(value: Any) -> Any:
        if isinstance(value, tuple):
            return tuple(snapshot(part) for part in value)
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        return value

    def record_stage(
        function: Callable[..., Any],
        stage: str,
        shard: Callable[..., Any] | None = None,
    ) -> Callable[..., Any]:
        def recorded(*args: Any, **kwargs: Any) -> Any:
            output: Any = function(*args, **kwargs)
            wanted: Any = shard(*args, **kwargs) if shard is not None else output
            recordings.setdefault(stage, []).append(snapshot(wanted))
            return output

        return recorded

    for index, stages in enumerate(reference._spyre_compiled_blocks):
        for name, function in stages.items():
            shard: Callable[..., Any] | None = (
                sharded._spyre_compiled_blocks[index][name]
                if name in {"prefill_experts", "decode_experts"}
                else None
            )
            stages[name] = record_stage(function, f"{index}.{name}", shard)
    for name in (
        "_spyre_expand_streams",
        "_spyre_add_ple",
        "_spyre_final_hc_norm",
        "_spyre_compiled_norm",
        "_spyre_lm_head_forward",
    ):
        if hasattr(reference, name):
            setattr(reference, name, record_stage(getattr(reference, name), name))
    with monkeypatch.context() as context:
        context.setattr(hf_common, "DEVICE", "cpu")
        cpu_result: Any = hf_common.generate(
            hf_qwen4_moe._run_forward, reference, input_ids=ids, **kwargs
        )
    torch.testing.assert_close(cpu_result.sequences, expected.sequences)

    def replay_stage(function: Callable[..., Any], stage: str) -> Callable[..., Any]:
        call: int = 0

        def replayed(*args: Any, **kwargs: Any) -> Any:
            nonlocal call
            output: Any = function(*args, **kwargs)
            wanted: Any = recordings[stage][call]
            if stage == "_spyre_lm_head_forward":
                assert isinstance(output, torch.Tensor)
                assert isinstance(wanted, torch.Tensor)
                # The public loader defers the prefill head to the last row;
                # the CPU forward recorded logits for the complete chunk.
                wanted = wanted[:, -output.shape[1] :]
            _qwen4_check_stage_output(
                output,
                wanted,
                f"TP{dist.get_rank()}.{stage}.call{call}",
                prefill_validity,
            )
            call += 1
            return output

        return replayed

    for index, actual_stages in enumerate(loaded._spyre_compiled_blocks):
        for name, function in actual_stages.items():
            actual_stages[name] = replay_stage(function, f"{index}.{name}")
    for name in (
        "_spyre_expand_streams",
        "_spyre_add_ple",
        "_spyre_final_hc_norm",
        "_spyre_compiled_norm",
        "_spyre_lm_head_forward",
    ):
        if hasattr(loaded, name):
            setattr(loaded, name, replay_stage(getattr(loaded, name), name))

    def checked_validity(attention_mask: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = hf_common.query_validity_mask(attention_mask)
        wanted: torch.Tensor = hf_common.query_validity_mask(attention_mask.cpu())
        torch.testing.assert_close(output.cpu(), wanted, atol=0, rtol=0)
        return output

    monkeypatch.setattr(hf_qwen4_moe, "query_validity_mask", checked_validity)
    actual = loaded.generate(input_ids=ids, **kwargs)
    print(f"TP native sequences={expected.sequences.tolist()}", flush=True)
    print(f"TP Spyre sequences={actual.sequences.cpu().tolist()}", flush=True)
    for step, (got, wanted) in enumerate(zip(actual.logits, expected.logits)):
        scores: torch.Tensor = wanted.float().topk(2).values
        print(
            f"TP step={step} native margin={(scores[:, 0] - scores[:, 1]).tolist()} "
            f"max_error={(got.cpu().float() - wanted.float()).abs().amax(-1).tolist()}",
            flush=True,
        )
    torch.testing.assert_close(actual.sequences.cpu(), expected.sequences)
    for got, wanted in zip(actual.logits, expected.logits):
        assert torch.isfinite(got.cpu()).all()
        cosine = torch.nn.functional.cosine_similarity(
            got.cpu().float(), wanted.float(), dim=-1
        )
        assert cosine.min().item() > 0.99


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_qwen3_5_device_deltanet_chunks_spyre(
    monkeypatch: pytest.MonkeyPatch, moe: bool, padded: bool
) -> None:
    reference: Any = qwen3_5_model(moe, torch.float16)
    adapted: Any = copy.deepcopy(reference)
    ids: torch.Tensor = torch.randint(3, 128, (2 if padded else 1, 131))
    validity: torch.Tensor = torch.ones_like(ids, dtype=torch.bool)
    if padded:
        validity[0, :7] = False
        validity[1, :11] = False
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    expected: torch.Tensor = reference(
        ids, attention_mask=validity.long(), position_ids=positions, use_cache=False
    ).logits
    adapter: Any = hf_qwen3_5_moe if moe else hf_qwen3_5
    hf_common.move_model_to_spyre(adapted, adapter, torch.float16)

    def unexpected_cpu_recurrence(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Spyre DeltaNet must not call CPU convolution/recurrence")

    monkeypatch.setattr(hf_qwen3_5, "_delta_recurrence", unexpected_cpu_recurrence)
    monkeypatch.setattr(hf_qwen3_5, "_causal_conv_decode", unexpected_cpu_recurrence)
    actual, keys, values = run_qwen3_5_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    assert torch.isfinite(actual).all()
    cosine: torch.Tensor = torch.nn.functional.cosine_similarity(
        actual.float(), expected.float(), dim=-1
    )
    print(
        f"Qwen3.5 {'MoE' if moe else 'Dense'} minimum cosine={cosine[validity].min().item()}",
        flush=True,
    )
    assert cosine[validity].min().item() > 0.999
    for index in (0, 2):
        assert keys[index].device.type == "spyre"
        assert values[index].device.type == "spyre"
        assert values[index].dtype == torch.float16
        assert keys[index].cpu().count_nonzero() > 0
        assert values[index].cpu().count_nonzero() > 0
    repeated, _, _ = run_qwen3_5_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)


@pytest.mark.usefixtures("spyre_tp_group")
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
@torch.no_grad()
def test_qwen3_5_tp_device_deltanet_generation_spyre(moe: bool) -> None:
    if not dist.is_initialized() or dist.get_world_size() != 2:
        pytest.skip("Requires two Spyre ranks")
    reference: Any = qwen3_5_model(moe, torch.float16)
    ids: torch.Tensor = torch.tensor([[4, 5, 6, 7, 8], [9, 10, 11, 12, 13]])
    kwargs: dict[str, Any] = {
        "max_new_tokens": 3,
        "do_sample": False,
        "eos_token_id": None,
        "return_dict_in_generate": True,
        "output_logits": True,
    }
    expected: Any = reference.generate(input_ids=ids, **kwargs)
    with tempfile.TemporaryDirectory(prefix="qwen35-device-tp-") as checkpoint:
        paths: list[str] = [checkpoint]
        dist.broadcast_object_list(paths, src=0)
        if dist.get_rank() == 0:
            reference.save_pretrained(paths[0])
        dist.barrier()
        model: Any = AutoSpyreModelForCausalLM.from_pretrained(
            paths[0], dtype=torch.float16, tp_plan="auto"
        )
        dist.barrier()
    actual: Any = model.generate(input_ids=ids, **kwargs)
    torch.testing.assert_close(
        actual.sequences.cpu(), expected.sequences, atol=0, rtol=0
    )
    for got, wanted in zip(actual.logits, expected.logits, strict=True):
        cosine: torch.Tensor = torch.nn.functional.cosine_similarity(
            got.cpu().float(), wanted.float(), dim=-1
        )
        assert cosine.min().item() > 0.999
    print(
        f"Qwen3.5 {'MoE' if moe else 'Dense'} rank {dist.get_rank()}: generation passed",
        flush=True,
    )
