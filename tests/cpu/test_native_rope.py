# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native HF RoPE preserves precision, padded lanes, and model generation."""

import copy

import pytest
import torch
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    LlamaConfig,
    OlmoConfig,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
)
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    LlamaRotaryEmbedding,
)
from transformers.models.olmo.modeling_olmo import (
    OlmoAttention,
    OlmoRotaryEmbedding,
)
from transformers.models.olmo.modeling_olmo import (
    apply_rotary_pos_emb as apply_olmo_rotary_pos_emb,
)
from transformers.models.pixtral.configuration_pixtral import PixtralVisionConfig
from transformers.models.pixtral.modeling_pixtral import PixtralVisionModel

from hf_adapters import hf_modernbert, hf_pixtral_vision, hf_qwen3_5_vision_mm
from hf_adapters._gemma_commons import Gemma4Attention
from hf_adapters.auto_spyre_model import AutoSpyreModelForCausalLM
from hf_adapters.hf_common import (
    PrecomputedRotaryEmbedding,
    StandardGQAAttention,
    make_cpu_rotary_embedding,
)


@pytest.mark.parametrize("rope_type", ["default", "linear", "dynamic", "yarn"])
def test_cpu_rope_preserves_hf_scaling_and_precision_after_model_cast(rope_type):
    parameters = {"rope_type": rope_type, "rope_theta": 10000.0}
    if rope_type != "default":
        parameters["factor"] = 2.0
    config = LlamaConfig(
        hidden_size=128,
        num_attention_heads=2,
        max_position_embeddings=128,
        rope_parameters=parameters,
    )
    parent = torch.nn.Module()
    parent.rotary_emb = LlamaRotaryEmbedding(config)
    reference = copy.deepcopy(parent.rotary_emb)
    parent.rope = make_cpu_rotary_embedding(parent.rotary_emb, padded_head_dim=128)
    parent.bfloat16()
    hidden = torch.empty(2, 3, 128, dtype=torch.bfloat16)

    # Exercise both extending and resetting dynamic frequencies, and positions
    # large enough to expose accidental BF16 conversion of inverse frequencies.
    for positions in ([[0, 8192, 32767], [1, 16384, 32766]], [[0, 1, 2], [3, 4, 5]]):
        ids = torch.tensor(positions)
        expected = reference(hidden, ids)
        actual = parent.rope(hidden, ids)
        for got, want, identity in zip(actual, expected, (1.0, 0.0), strict=True):
            assert got.dtype == hidden.dtype
            # Q/K padding places each original 32-wide half at offsets 0 and 64.
            torch.testing.assert_close(got[..., :32], want[..., :32], rtol=0, atol=0)
            torch.testing.assert_close(got[..., 64:96], want[..., 32:], rtol=0, atol=0)
            assert torch.all(got[..., 32:64] == identity)
            assert torch.all(got[..., 96:] == identity)


@torch.no_grad()
def test_qwen3_5_vision_native_rope_matches_hf(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            layer_types=["full_attention"],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=256,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=64,
            intermediate_size=128,
            num_heads=2,
            out_hidden_size=128,
        ),
    )
    model = Qwen3_5ForConditionalGeneration(config).eval()
    # Three distinct position axes for image prefill, then a text decode position.
    positions = (
        torch.tensor([[[1, 1, 1]], [[1, 2, 2]], [[1, 1, 2]]]),
        torch.tensor([[9]]),
    )
    hidden = torch.empty(1, 3, 128)
    expected = [model.model.language_model.rotary_emb(hidden, ids) for ids in positions]
    hf_qwen3_5_vision_mm.prepare_for_spyre(model)
    for ids, reference in zip(positions, expected, strict=True):
        cos, sin = model._spyre_rope(hidden, ids)
        # Each 32-wide rotary half is followed by 96 unrotated lanes.
        for got, want, identity in zip((cos, sin), reference, (1.0, 0.0), strict=True):
            halves = got.unflatten(-1, (2, 128))
            torch.testing.assert_close(halves[..., :32].flatten(-2), want)
            assert torch.all(halves[..., 32:] == identity)


@pytest.mark.parametrize(
    ("family", "head_dim"),
    [
        ("llama", 128),
        ("mistral", 128),
        ("ministral", 128),
        ("qwen2", 64),
        ("qwen3", 128),
        ("granite", 64),
        ("olmo", 128),
        ("olmo2", 128),
        ("olmoe", 128),
        ("granite_swa", 64),
        ("granitemoehybrid", 128),
        ("gemma2", 128),
        ("gemma3_text", 128),
        ("gemma4_text", 128),
        ("gpt_neox", 64),
        ("gpt_oss", 64),
        ("smollm3", 128),
        ("lfm2", 64),
        ("qwen3_5_moe_text", 128),
    ],
)
@torch.no_grad()
def test_native_rope_generation_matches_hf(tmp_path, monkeypatch, family, head_dim):
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    torch.manual_seed(3133)
    family_options = {
        "olmoe": {"num_experts": 4, "num_experts_per_tok": 2},
        "gpt_oss": {
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "layer_types": ["sliding_attention", "full_attention"],
        },
        "granite_swa": {"layer_types": ["sliding_attention", "full_attention"]},
        "granitemoehybrid": {
            "layer_types": ["full_attention"],
            "num_local_experts": 0,
            "shared_intermediate_size": 256,
            "position_embedding_type": "rope",
        },
        "gemma3_text": {"layer_types": ["sliding_attention", "full_attention"]},
        "smollm3": {
            "layer_types": ["full_attention", "full_attention"],
            "no_rope_layers": [1, 0],
        },
        "lfm2": {"layer_types": ["full_attention", "conv"]},
        "qwen3_5_moe_text": {
            "layer_types": ["full_attention"],
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
        },
        "gemma4_text": {
            "layer_types": ["sliding_attention", "full_attention"] * 2,
            "hidden_size_per_layer_input": 16,
            "vocab_size_per_layer_input": 131,
            "num_kv_shared_layers": 2,
            "per_layer_config": {
                i: {"head_dim": 256, "num_key_value_heads": 1} for i in (1, 3)
            },
        },
    }.get(family, {})
    config = AutoConfig.for_model(
        family,
        vocab_size=131,
        hidden_size=2 * head_dim,
        intermediate_size=256,
        num_hidden_layers=len(family_options.get("layer_types", [None])),
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=head_dim,
        max_position_embeddings=256,
        sliding_window=(
            256
            if family
            in (
                "ministral",
                "gpt_oss",
                "granite_swa",
                "gemma2",
                "gemma3_text",
                "gemma4_text",
            )
            else None
        ),
        eos_token_id=None,
        bos_token_id=1,
        pad_token_id=0,
        **family_options,
    )
    reference = AutoModelForCausalLM.from_config(config).eval()
    if family.startswith("gemma"):
        norm_cls = type(reference.model.layers[0].input_layernorm)
        monkeypatch.setattr(norm_cls, "forward", norm_cls.forward)
    if family == "granite_swa":
        # The existing adapter does not implement HF's attention sinks. Disable
        # them in this RoPE comparison; default sinks also fail on the baseline.
        for layer in reference.model.layers:
            layer.self_attn.sinks.fill_(-torch.inf)
    ids = torch.tensor([[1, 3, 5, 7], [1, 4, 6, 8]])
    generation = dict(
        max_new_tokens=3,
        do_sample=False,
        return_dict_in_generate=True,
        output_logits=True,
    )
    expected = reference.generate(ids, **generation)
    reference.save_pretrained(tmp_path)
    adapter = AutoSpyreModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32)
    actual = adapter.generate(ids, **generation)
    torch.testing.assert_close(actual.sequences, expected.sequences)
    for got, want in zip(actual.logits, expected.logits, strict=True):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-4)


@torch.no_grad()
@pytest.mark.parametrize("length", [1, 4])
@pytest.mark.parametrize("kv_equals_v", [False, True])
def test_gemma4_module_attention_matches_hf(length, kv_equals_v):
    # The MoE adapter uses this module path; dense Gemma4 uses a functional
    # executor. Exercise both K/V projection variants and the decode shape.
    config = AutoConfig.for_model(
        "gemma4_text",
        vocab_size=131,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        layer_types=["full_attention"],
        per_layer_config={0: {"head_dim": 128, "num_key_value_heads": 1}},
        attention_k_eq_v=kv_equals_v,
        hidden_size_per_layer_input=16,
        vocab_size_per_layer_input=131,
    )
    model = AutoModelForCausalLM.from_config(config).eval()
    attention = model.model.layers[0].self_attn
    hidden = torch.randn(2, length, 256)
    positions = torch.arange(17, 17 + length).expand(2, -1)
    freqs = model.model.rotary_emb(hidden, positions, layer_type="full_attention")
    mask = torch.zeros(2, 1, length, length)
    expected = attention(hidden, freqs, mask, shared_kv_states={})[0]
    adapter = Gemma4Attention(attention, 2, 1, 128, kv_equals_v)
    cache = torch.zeros(2, 1, length, 128)
    actual = adapter(
        hidden, freqs, mask, cache.clone(), cache.clone(), torch.arange(length)
    )[0]
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)


@torch.no_grad()
def test_modernbert_legacy_rope_matches_hf(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    config = AutoConfig.for_model(
        "modernbert",
        vocab_size=131,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=128,
        local_attention=16,
        pad_token_id=0,
    )
    reference = AutoModel.from_config(config).eval()
    ids = torch.tensor([[1, 3, 5, 7], [1, 4, 6, 8]])
    positions = torch.arange(4).expand(2, -1)
    expected = reference(ids, position_ids=positions).last_hidden_state
    adapter = copy.deepcopy(reference)
    hf_modernbert.prepare_for_spyre(adapter)
    actual = hf_modernbert._run_backbone_forward(
        adapter, ids, torch.zeros(2, 1, 4, 4), positions, None
    )
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_olmo_native_rope_preserves_projection_dtype(dtype):
    torch.manual_seed(837)
    config = OlmoConfig(
        hidden_size=256,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=256,
    )
    attention = OlmoAttention(config, layer_idx=0).to(dtype).eval()
    hidden = torch.randn(2, 4, config.hidden_size, dtype=dtype)
    positions = torch.tensor([[0, 17, 63, 127], [1, 31, 64, 128]])
    cos, sin = make_cpu_rotary_embedding(OlmoRotaryEmbedding(config))(hidden, positions)
    assert cos.dtype == sin.dtype == torch.float32

    # Stock OLMo rotates in FP32, then restores each projection's dtype.
    query = attention.q_proj(hidden).view(2, 4, 2, 128).transpose(1, 2)
    key = attention.k_proj(hidden).view(2, 4, 1, 128).transpose(1, 2)
    expected_q, expected_k = apply_olmo_rotary_pos_emb(query, key, cos, sin)
    q, k, v = StandardGQAAttention(attention).pre_attn(hidden, (cos, sin))

    assert q.dtype == k.dtype == v.dtype == dtype
    torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
    torch.testing.assert_close(k, expected_k, rtol=0, atol=0)
    # Cached keys/values use the model dtype; mixed RoPE dtypes reject SDPA.
    key_cache = torch.zeros_like(expected_k)
    value_cache = torch.zeros_like(v)
    key_cache.copy_(k)
    value_cache.copy_(v)
    output = torch.nn.functional.scaled_dot_product_attention(
        q, key_cache, value_cache, enable_gqa=True
    )
    assert torch.isfinite(output).all()


@torch.no_grad()
def test_standard_gqa_accepts_legacy_rotation_matrices():
    config = LlamaConfig(hidden_size=256, num_attention_heads=2, num_key_value_heads=1)
    attention = StandardGQAAttention(LlamaAttention(config, layer_idx=0))
    rope = LlamaRotaryEmbedding(config)
    matrices = PrecomputedRotaryEmbedding(rope)
    matrices.set_dtype(torch.float32)
    hidden = torch.randn(1, 4, 256)
    ids = torch.arange(4).unsqueeze(0)
    results = [
        attention.pre_attn(hidden, freqs)
        for freqs in (rope(hidden, ids), matrices(hidden, ids))
    ]
    for native, legacy in zip(*results, strict=True):
        torch.testing.assert_close(native, legacy)


@torch.no_grad()
def test_pixtral_native_heads_match_hf_on_ragged_patch_sequence(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    torch.manual_seed(3133)
    config = PixtralVisionConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=128,
        patch_size=16,
    )
    reference = PixtralVisionModel(config).eval()
    pixels = torch.randn(1, 3, 80, 112)  # 35 patches, padded to 64 by the adapter.
    sizes = torch.tensor([[80, 112]])
    expected = reference(pixel_values=pixels, image_sizes=sizes).last_hidden_state
    adapter = copy.deepcopy(reference)
    original_q_shape = adapter.transformer.layers[0].attention.q_proj.weight.shape
    hf_pixtral_vision.prepare_for_spyre(adapter)
    assert (
        adapter.transformer.layers[0].attention.q_proj.weight.shape == original_q_shape
    )
    actual = hf_pixtral_vision.prefill_vision_tower(adapter, pixels, [(80, 112)])
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
