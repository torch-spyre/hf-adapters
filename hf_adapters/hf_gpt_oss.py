# Copyright 2026 The Torch-Spyre Authors.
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

# CPU Offloading:
# - rope.rotation_lookup
# End CPU Offloading

"""Spyre adapter for OpenAI GPT-OSS causal language models.

GPT-OSS combines four features that no other adapter handles together:

- **Attention sinks.** Every head owns a learned logit that joins the softmax
  denominator but contributes no value, so attention uses an explicit
  score/softmax/value path instead of ``scaled_dot_product_attention``.
- **Alternating sliding-window / full attention** (``config.layer_types``) via
  additive band masks, as in Gemma 2.
- **MoE with biases.** Experts carry gate/up/down biases and an interleaved
  gate/up projection with a clamped "SwiGLU-OAI" activation, and the router
  softmaxes only its top-k logits. The shared MoE helpers do not cover biases
  or this activation, so the expert math lives here on the same weight layout.
- **YaRN RoPE** with ``head_dim=64``; ``prepare_rope_and_heads`` pads it to one
  Spyre stick pair, which is exact because the padded dimensions are zero.

Prefill routes tokens before evaluating every expert; decode gathers only the
selected experts. Both read the same persistent, device-resident weights.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import hf_adapters.hf_common as hf_common
from hf_adapters.hf_common import (
    BLOCK_SIZE,
    MOE_TILE,
    SpyreUnsupportedFeatureError,
    _move_moe_expert_weight,
    add_causal_sliding_window_band,
    apply_rope_matmul,
    embed_text_tokens,
    get_backbone,
    kv_cache_update,
    moe_topk,
    named_moe_prefill_inputs,
    optional_spyre_config_patch,
    prepare_lm_head_for_spyre,
    prepare_rope_and_heads,
    run_lm_head,
)


def spyre_tp_cpu_replicated_modules(model: nn.Module, tp_size: int) -> set[str]:
    """Unpack MXFP4 experts and pad the replicated output projection on CPU."""
    del tp_size
    # The automatic plan replicates these weights. Keep them on the host
    # until _prepare_experts and prepare_lm_head_for_spyre finish preparing them.
    modules = {
        name for name, _ in model.named_modules() if name.endswith(".mlp.experts")
    }
    modules.add("lm_head")
    return modules


def _compile(fn):
    """Compile ``fn`` for Spyre; run it eagerly on the CPU test lane."""
    if str(hf_common.DEVICE).startswith("spyre"):
        return torch.compile(fn, dynamic=False, fullgraph=True)
    return fn


def _swiglu_oai(gate, up, alpha, limit):
    """GPT-OSS gated activation: clamped, sigmoid-gated ``(up + 1) * glu``."""
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


def _sink_attention(q, key_cache, value_cache, attn_mask, sinks, scaling, kv_heads):
    """Attention whose softmax denominator also holds one learned sink per head.

    The sink column is folded into the softmax analytically rather than
    concatenated: ``p = exp(s - m) / (sum exp(s - m) + exp(sink - m))`` with the
    max ``m`` taken over scores and sink. This equals dropping the sink column
    after a softmax over ``[scores, sink]``, and stays finite for fully masked
    rows.

    Spyre cannot lay out ``repeat_kv``, a 5-D grouped matmul, or a reshape that
    merges the head and query-length axes, so GQA is expressed two ways:

    - **Prefill** (``S > 1``): one 4-D matmul per KV head over that head's
      query group (the Gemma 2 pattern).
    - **Decode** (``S == 1``): slicing the query-head axis is rejected (offset
      stick layout), but with a single query row the head axis splits cleanly
      into ``[kv, groups]``, so one matmul covers every head.
    """
    bsz, num_heads, seq_len, head_dim = q.shape
    groups = num_heads // kv_heads

    if seq_len == 1:
        # [B, H, 1, D] -> [B, kv, groups, D]: groups act as the query rows.
        q = q.reshape(bsz, kv_heads, groups, head_dim)
        mask = attn_mask.reshape(bsz, kv_heads, groups, -1)
        sink = sinks.reshape(1, kv_heads, groups, 1)
        out = _sink_softmax_matmul(q, key_cache, value_cache, mask, sink, scaling)
        return out.reshape(bsz, num_heads, 1, out.shape[-1])

    outputs = []
    for kv_idx in range(kv_heads):
        start, end = kv_idx * groups, (kv_idx + 1) * groups
        q_group = q[:, start:end].contiguous()
        k_group = key_cache[:, kv_idx : kv_idx + 1].contiguous()
        v_group = value_cache[:, kv_idx : kv_idx + 1].contiguous()
        sink = sinks[start:end].reshape(1, groups, 1, 1)
        outputs.append(
            _sink_softmax_matmul(q_group, k_group, v_group, attn_mask, sink, scaling)
        )
    return torch.cat(outputs, dim=1)


def _sink_softmax_matmul(q, key, value, mask, sink, scaling):
    """``softmax([q @ k^T * scale + mask, sink])[..., :-1] @ v`` without the cat."""
    scores = torch.matmul(q, key.transpose(2, 3)) * scaling + mask
    peak = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
    weights = torch.exp(scores - peak)
    denom = weights.sum(dim=-1, keepdim=True) + torch.exp(sink - peak)
    return torch.matmul(weights / denom, value)


def _router_logits(x, router):
    return F.linear(x, router.weight, router.bias)


def _moe_decode(x, router, experts, top_k, stick_size):
    """Selected-expert FFN: gather the routed experts' weights per token.

    Spyre cannot lower a flattened multi-token ``[tokens, top_k]`` gather (its
    sub-stick rows give an unsupported ``floor(row/top_k)`` stick coordinate),
    so batched decode compiles each token's routed region on its own. The router
    matmul runs once over the whole batch: feeding it a sliced row gives the
    matmul an offset input layout, which Spyre rejects.
    """
    logits = _router_logits(x, router)
    if x.shape[0] == 1:
        return _moe_decode_token(x, logits, experts, top_k, stick_size)
    return torch.cat(
        [
            _moe_decode_token(
                x[t : t + 1], logits[t : t + 1], experts, top_k, stick_size
            )
            for t in range(x.shape[0])
        ],
        dim=0,
    )


def _moe_decode_token(x, logits, experts, top_k, stick_size):
    values, expert_indices = moe_topk(logits, top_k)
    weights = torch.softmax(values, dim=-1)

    T, H = x.shape
    rows = T * top_k
    if x.device.type == "spyre":
        from torch_spyre._inductor.wsr import for_each_tile

        # Widen the indices onto a stick and take the max over its lanes, the
        # same int32 gather-index idiom as ``moe_decode_selected_experts``.
        index_stick = expert_indices[..., None].expand(T, top_k, stick_size)
        index_stick = index_stick.contiguous().to(torch.float32)
        index_address = index_stick.amax(-1, keepdim=True).to(torch.int32)
    else:
        index_address = expert_indices[..., None]

    inputs = x[:, None, :].expand(T, top_k, H).contiguous().reshape(rows, 1, H)
    indices = index_address.reshape(rows, -1)
    alpha, limit = experts.alpha, experts.limit

    def expert_body(_, tiles):
        inputs, indices, gate, up, down, gate_b, up_b, down_b = tiles
        selected = indices[:, 0]
        gate_out = torch.bmm(inputs, gate[selected]) + gate_b[selected]
        up_out = torch.bmm(inputs, up[selected]) + up_b[selected]
        activated = _swiglu_oai(gate_out, up_out, alpha, limit)
        return None, torch.bmm(activated, down[selected]) + down_b[selected]

    operands = (
        inputs,
        indices,
        experts.gate_proj,
        experts.up_proj,
        experts.down_proj,
        experts.gate_bias,
        experts.up_bias,
        experts.down_bias,
    )
    if x.device.type == "spyre":
        _, expert_out = for_each_tile(
            expert_body,
            operands,
            dims=(0, 0, None, None, None, None, None, None),
            tile_size=math.gcd(rows, MOE_TILE),
            out_dim=0,
        )
    else:
        _, expert_out = expert_body(None, operands)
    expert_out = expert_out * weights.reshape(rows, 1, 1)
    return expert_out.reshape(T, top_k, H).sum(dim=1)


def _moe_prefill_routing(x, router, top_k, stick_size, route_identity):
    """Dense ``[T, E, 1]`` routing weights: top-k softmax, zero elsewhere."""
    logits = _router_logits(x, router)
    values, selected = moe_topk(logits, top_k)
    if x.device.type == "spyre":
        # Softmax over all experts, keep the selected ones, renormalize: the
        # shared normalizer cancels, leaving the softmax over the top-k logits.
        probs = torch.softmax(logits, dim=-1)
        kept = torch.ops.spyre.keep_by_index(probs, selected, -1, 0.0)
        routing = (kept / kept.sum(-1, keepdim=True)).to(x.dtype)
    else:
        routing = x.new_zeros(logits.shape).scatter(
            -1, selected, torch.softmax(values, dim=-1)
        )
    # ReLU materializes the expansion; the identity BMM puts it on a stick.
    packed = torch.relu(routing.unsqueeze(-1).expand(-1, -1, stick_size))
    return (packed @ route_identity)[..., :1]


def _moe_prefill(x, routing_weight, experts):
    """Evaluate every expert on every token and sum the routed outputs."""
    alpha, limit = experts.alpha, experts.limit
    if x.device.type == "spyre":
        from torch_spyre._inductor.propagate_hints import spyre_hint
        from torch_spyre._inductor.wsr import for_each_tile

        route = routing_weight.permute(1, 0, 2).contiguous().clone()

        def expert_body(acc, tiles):
            x, route_tile, gate, up, down, gate_b, up_b, down_b = tiles
            gate_out = torch.matmul(x, gate) + gate_b
            up_out = torch.matmul(x, up) + up_b
            activated = _swiglu_oai(gate_out, up_out, alpha, limit)
            down_out = torch.matmul(activated, down) + down_b
            return acc + (down_out * route_tile).squeeze(0), None

        with spyre_hint(work_div={"T": 32}):
            result, _ = for_each_tile(
                expert_body,
                (
                    x,
                    route,
                    experts.gate_proj,
                    experts.up_proj,
                    experts.down_proj,
                    experts.gate_bias,
                    experts.up_bias,
                    experts.down_bias,
                ),
                dims=(None, 0, 0, 0, 0, 0, 0, 0),
                tile_size=1,
                init=torch.zeros_like(x),
            )
        return result

    gate_out = torch.matmul(x.unsqueeze(0), experts.gate_proj) + experts.gate_bias
    up_out = torch.matmul(x.unsqueeze(0), experts.up_proj) + experts.up_bias
    activated = _swiglu_oai(gate_out, up_out, alpha, limit)
    down_out = torch.matmul(activated, experts.down_proj) + experts.down_bias
    return (down_out * routing_weight.permute(1, 0, 2)).sum(dim=0)


class GptOssAttention(nn.Module):
    """GQA with biased projections, RoPE, KV-cache update and attention sinks."""

    def __init__(self, attention, num_kv_heads):
        super().__init__()
        self.q_proj = attention.q_proj
        self.k_proj = attention.k_proj
        self.v_proj = attention.v_proj
        self.o_proj = attention.o_proj
        self.sinks = attention.sinks
        self.head_dim = attention.head_dim
        self.scaling = attention.scaling
        self.num_kv_heads = num_kv_heads

    def forward(
        self,
        hidden_states,
        selected_freqs,
        attn_mask,
        key_cache,
        value_cache,
        cache_index,
    ):
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, -1, self.head_dim)
        k = self.k_proj(hidden_states).view(bsz, seq_len, -1, self.head_dim)
        v = self.v_proj(hidden_states).view(bsz, seq_len, -1, self.head_dim)
        q = apply_rope_matmul(q.transpose(1, 2), selected_freqs)
        k = apply_rope_matmul(k.transpose(1, 2), selected_freqs)
        v = v.transpose(1, 2)

        key_cache, value_cache = kv_cache_update(
            k, v, key_cache, value_cache, cache_index
        )
        attn_out = _sink_attention(
            q,
            key_cache,
            value_cache,
            attn_mask,
            self.sinks,
            self.scaling,
            self.num_kv_heads,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        return self.o_proj(attn_out), key_cache, value_cache


class GptOssMoEBlock(nn.Module):
    """One decoder layer: sink attention plus a routed, biased expert FFN."""

    def __init__(self, layer, num_kv_heads, top_k, stick_size):
        super().__init__()
        self.self_attn = GptOssAttention(layer.self_attn, num_kv_heads)
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.router = layer.mlp.router
        self.experts = layer.mlp.experts
        self._top_k = top_k
        self._stick_size = stick_size
        self._compiled_decode = _compile(self._full_decode_forward)
        self._compiled_prefill_attn = _compile(self._attn_forward)
        self._compiled_prefill_ffn = _compile(self._prefill_ffn)
        self.train(layer.training)

    def _attn_forward(
        self,
        hidden_states,
        selected_freqs,
        attn_mask,
        key_cache,
        value_cache,
        cache_index,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out, key_cache, value_cache = self.self_attn(
            hidden_states,
            selected_freqs,
            attn_mask,
            key_cache,
            value_cache,
            cache_index,
        )
        return residual + attn_out, key_cache, value_cache

    def _decode_ffn(self, residual):
        x = self.post_attention_layernorm(residual).reshape(-1, residual.shape[-1])
        moe_out = _moe_decode(
            x, self.router, self.experts, self._top_k, self._stick_size
        )
        return residual + moe_out.to(residual.dtype).reshape_as(residual)

    def _full_decode_forward(
        self,
        hidden_states,
        selected_freqs,
        attn_mask,
        key_cache,
        value_cache,
        cache_index,
    ):
        hidden_states, key_cache, value_cache = self._attn_forward(
            hidden_states,
            selected_freqs,
            attn_mask,
            key_cache,
            value_cache,
            cache_index,
        )
        return self._decode_ffn(hidden_states), key_cache, value_cache

    def _prefill_ffn(self, residual):
        x = self.post_attention_layernorm(residual).reshape(-1, residual.shape[-1])
        routing_weight = _moe_prefill_routing(
            x, self.router, self._top_k, self._stick_size, self.router.route_identity
        )
        moe_out = _moe_prefill(x, routing_weight, self.experts)
        return residual + moe_out.to(residual.dtype).reshape_as(residual)

    def forward(
        self,
        hidden_states,
        selected_freqs,
        attn_mask,
        key_cache,
        value_cache,
        cache_index,
    ):
        if hidden_states.shape[1] == 1:
            return self._compiled_decode(
                hidden_states,
                selected_freqs,
                attn_mask,
                key_cache,
                value_cache,
                cache_index,
            )
        hidden_states, key_cache, value_cache = self._compiled_prefill_attn(
            hidden_states,
            selected_freqs,
            attn_mask,
            key_cache,
            value_cache,
            cache_index,
        )
        experts = self.experts
        with named_moe_prefill_inputs(
            hidden_states, experts.gate_proj, experts.up_proj, experts.down_proj
        ):
            with optional_spyre_config_patch({"allow_all_ops_in_lx_planning": True}):
                hidden_states = self._compiled_prefill_ffn(hidden_states)
        return hidden_states, key_cache, value_cache


def _run_backbone_forward(
    model,
    input_ids,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    """Embedding, RoPE, alternating full/sliding blocks, final norm."""
    cfg = model.config
    h = embed_text_tokens(model, input_ids)
    selected_freqs = model._spyre_rope(h, position_ids)

    batch_size, seq_len = input_ids.shape
    block_base = int(cache_index[0])
    query_coords = (torch.arange(seq_len)[None, :] + block_base).expand(
        batch_size, seq_len
    )
    masks = {
        "full_attention": attn_mask,
        "sliding_attention": add_causal_sliding_window_band(
            attn_mask, query_coords, cfg.sliding_window
        ),
    }

    for i, compiled_block in enumerate(model._spyre_compiled_blocks):
        h, key_caches[i], value_caches[i] = compiled_block(
            h,
            selected_freqs,
            masks[cfg.layer_types[i]],
            key_caches[i],
            value_caches[i],
            cache_index,
        )
    return model._spyre_compiled_norm(h)


def _run_forward(
    model,
    input_ids,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    h = _run_backbone_forward(
        model,
        input_ids,
        position_ids,
        attn_mask,
        key_caches,
        value_caches,
        cache_index,
    )
    return run_lm_head(model, h)


def _prepare_experts(experts):
    """Split the interleaved gate/up weights and move the pools to the device.

    HF stores ``gate_up_proj`` as ``[E, H, 2I]`` with gate and up interleaved
    along the last dim, and ``down_proj`` as ``[E, I, H]`` -- already the
    ``[E, contract, free]`` layout the expert matmuls consume. Biases get a
    singleton row axis so they broadcast against ``[rows, 1, I]`` activations.
    """
    device = hf_common.DEVICE
    gate_up = experts.gate_up_proj.detach()
    gate_up_bias = experts.gate_up_proj_bias.detach()
    down = experts.down_proj.detach()
    down_bias = experts.down_proj_bias.detach()
    del experts.gate_up_proj, experts.gate_up_proj_bias
    del experts.down_proj, experts.down_proj_bias

    experts.gate_proj = _move_moe_expert_weight(gate_up[..., ::2].contiguous())
    experts.up_proj = _move_moe_expert_weight(gate_up[..., 1::2].contiguous())
    experts.down_proj = _move_moe_expert_weight(down.contiguous())
    experts.gate_bias = gate_up_bias[:, None, ::2].contiguous().to(device)
    experts.up_bias = gate_up_bias[:, None, 1::2].contiguous().to(device)
    experts.down_bias = down_bias[:, None, :].contiguous().to(device)


def prepare_for_spyre(model):
    """Prepare a GPT-OSS causal LM for Spyre in place."""
    backbone = get_backbone(model)
    cfg = model.config
    if cfg.hidden_act != "silu":
        raise SpyreUnsupportedFeatureError(
            f"GPT-OSS activation {cfg.hidden_act!r} is not supported; expected 'silu'"
        )
    if getattr(cfg, "sliding_window", None) is None:
        raise SpyreUnsupportedFeatureError("GPT-OSS requires a sliding_window")
    for dim_name in ("hidden_size", "intermediate_size"):
        if getattr(cfg, dim_name) % BLOCK_SIZE:
            raise SpyreUnsupportedFeatureError(
                f"GPT-OSS {dim_name}={getattr(cfg, dim_name)} must be a multiple "
                f"of {BLOCK_SIZE}"
            )

    prepare_rope_and_heads(model)
    prepare_lm_head_for_spyre(model)

    try:
        from torch_spyre._C import get_elem_in_stick

        stick_size = get_elem_in_stick(next(model.parameters()).dtype)
    except ImportError:
        stick_size = BLOCK_SIZE

    blocks = []
    for i, layer in enumerate(list(backbone.layers)):
        block = GptOssMoEBlock(
            layer,
            int(cfg.num_key_value_heads),
            int(cfg.num_experts_per_tok),
            stick_size,
        )
        route_dtype = block.router.weight.dtype
        block.router.route_identity = torch.eye(stick_size, dtype=route_dtype).to(
            hf_common.DEVICE
        )
        _prepare_experts(block.experts)
        backbone.layers[i] = block
        blocks.append(block)

    model._spyre_compiled_blocks = blocks
    model._spyre_compiled_norm = torch.compile(backbone.norm, dynamic=False)
