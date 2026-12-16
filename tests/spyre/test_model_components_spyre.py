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

import pytest
import torch
import torch.nn.functional as F
from transformers import GraniteConfig, PixtralVisionConfig
from transformers.models.granite.modeling_granite import (
    GraniteAttention,
    GraniteRotaryEmbedding,
)
from transformers.models.pixtral.modeling_pixtral import (
    PixtralAttentionLayer,
    PixtralVisionRotaryEmbedding,
)

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    _move_to_spyre_with_layout,
    pad_lm_head,
    prepare_rope_and_heads,
    project_standard_gqa,
)
from hf_adapters.hf_pixtral_vision import (
    _build_pixtral_rope_cos_sin,
    _make_compiled_pixtral_block,
    _pixtral_position_ids,
)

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
        self.layers = torch.nn.ModuleList([_Layer(self.config)]).to(dtype)
        # Keep reference RoPE frequencies in FP32 while casting attention weights.
        self.rotary_emb = GraniteRotaryEmbedding(self.config)


class _AttentionRunner(torch.nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.attn = attn

    def forward(self, hidden_states, selected_freqs):
        return _attention_forward(self.attn, hidden_states, selected_freqs)


def _attention_forward(attn, hidden_states, selected_freqs):
    batch_size, seq_len, _ = hidden_states.shape
    q, k, v = project_standard_gqa(attn, hidden_states, selected_freqs)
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


@pytest.mark.parametrize("native_rope", [True, False], ids=["native", "matrix"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_prepare_rope_and_heads_padded_attention_matches_cpu(dtype, native_rope):
    """Compare native and matrix RoPE with stock HF for padded Granite heads.

    Uses Granite 3.3 2B geometry, whose 64-element heads are padded to 128.
    Checks projection dimensions, preserved attention scaling, identity-padded
    frequencies, dtype/device propagation during model transfer, and compiled
    Spyre attention parity in both supported 16-bit dtypes.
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

    original_scaling = attn.scaling
    prepare_rope_and_heads(model, native_rope=native_rope)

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

    padded_cpu_freqs: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    expected_freqs: tuple[torch.Tensor, ...]
    extra = (padded_head_dim - model.config.head_dim) // 2
    if native_rope:
        # Q/K padding inserts identity lanes after each original half-head.
        cos_padding = torch.ones(1, BLOCK_SIZE, extra, dtype=dtype)
        sin_padding = torch.zeros_like(cos_padding)
        cos_left, cos_right = cos.chunk(2, dim=-1)
        sin_left, sin_right = sin.chunk(2, dim=-1)
        padded_cpu_freqs = (
            torch.cat([cos_left, cos_padding, cos_right, cos_padding], dim=-1),
            torch.cat([sin_left, sin_padding, sin_right, sin_padding], dim=-1),
        )
        expected_freqs = padded_cpu_freqs
    else:
        freqs = torch.outer(position_ids[0].float(), model.rotary_emb.inv_freq)
        cpu_freqs = torch.stack(
            [torch.cos(freqs), -torch.sin(freqs), torch.sin(freqs), torch.cos(freqs)],
            dim=1,
        ).view(1, BLOCK_SIZE, 2, 2, model.config.head_dim // 2)
        identity_padding = torch.zeros(1, BLOCK_SIZE, 2, 2, extra, dtype=dtype)
        identity_padding[:, :, 0, 0, :] = 1
        identity_padding[:, :, 1, 1, :] = 1
        padded_cpu_freqs = torch.cat([cpu_freqs.to(dtype), identity_padding], dim=-1)
        expected_freqs = (padded_cpu_freqs,)

    with torch.no_grad():
        padded_cpu_output = _attention_forward(attn, hidden_states, padded_cpu_freqs)
    torch.testing.assert_close(padded_cpu_output, cpu_output, rtol=0, atol=2e-3)

    _move_to_spyre_with_layout(model, dtype)
    spyre_hidden_states = hidden_states.to("spyre")
    spyre_freqs = model._spyre_rope(spyre_hidden_states, position_ids)
    if native_rope:
        assert isinstance(spyre_freqs, tuple)
        assert len(spyre_freqs) == 2
        actual_freqs = spyre_freqs
    else:
        assert isinstance(spyre_freqs, torch.Tensor)
        actual_freqs = (spyre_freqs,)
    for actual, expected in zip(actual_freqs, expected_freqs, strict=True):
        assert actual.dtype == dtype
        assert actual.device == spyre_hidden_states.device
        # Apply the same device storage conversion to the reference frequencies.
        expected_on_spyre = expected.to(spyre_hidden_states.device)
        torch.testing.assert_close(
            actual.cpu(), expected_on_spyre.cpu(), rtol=0, atol=0
        )

    runner = _AttentionRunner(attn)
    compiled_runner = torch.compile(runner, dynamic=False)
    with torch.no_grad():
        spyre_output = compiled_runner(spyre_hidden_states, spyre_freqs).to("cpu")

    torch.testing.assert_close(spyre_output, cpu_output, rtol=0, atol=2e-2)
