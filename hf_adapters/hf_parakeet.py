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

"""
HuggingFace Transformers adapter for NVIDIA Parakeet CTC speech recognition on Spyre.

Covers ``model_type`` ``parakeet_ctc`` (``ParakeetForCTC``: a FastConformer encoder
plus a CTC head), e.g. ``nvidia/parakeet-ctc-0.6b``. Load it with
``AutoSpyreModelForCTC``::

    from hf_adapters import AutoSpyreModelForCTC
    from transformers import AutoProcessor

    model = AutoSpyreModelForCTC.from_pretrained("nvidia/parakeet-ctc-0.6b")
    processor = AutoProcessor.from_pretrained("nvidia/parakeet-ctc-0.6b")
    inputs = processor(waveform_16khz, sampling_rate=16000, return_tensors="pt")
    text = processor.batch_decode(model.generate(**inputs), skip_special_tokens=True)

The encoder is compiled for one fixed window of ``WINDOW_FRAMES`` mel frames
(10.24 s), batch 1 per pass. ``encode`` cuts longer inputs into windows without
overlap, so there is no attention context across window boundaries.

Placement::

    input_features -> Conv2d subsampling (8x), x input_scale, rel-pos table   CPU fp32
                   -> N conformer layers, each:
                        stage A (Spyre graph): FFN1, rel-pos attention, pointwise conv1, GLU
                        depthwise Conv1d                                      CPU fp32
                        stage B (Spyre graph): BatchNorm, SiLU, pointwise conv2, FFN2, LN
                   -> CTC head                                                CPU fp32

Spyre workarounds (none changes the architecture or the weights):

- LayerNorm loses accuracy on Spyre at this model's residual magnitudes (row std
  ~1e4 after the input scale): inputs are pre-scaled by ``LN_PRESCALE`` with eps
  scaled to match, which leaves the output unchanged.
- Depthwise Conv1d gives wrong results on Spyre: it runs on CPU between the two
  graphs of each layer.
- ``F.glu`` gives wrong results on Spyre: written as ``a * sigmoid(b)``.
- A matmul on a permuted view does not lower: relative keys are made contiguous,
  and the 2T-1 relative positions are padded to a stick multiple.
- ``_rel_shift`` (pad + view) has no lowering: replaced by a one-hot einsum.
- Graph outputs are cloned to a standard layout before they leave a graph.
- IEEE fp16 overflows on this model, so it runs in bfloat16, which Spyre stores
  and computes in its native 16-bit format (``SPYRE_DTYPE``).
- Spyre -> host copies use ``t.cpu().float()``; ``t.float().cpu()`` returns
  corrupt data.
"""

import torch
import torch.nn.functional as F

from hf_adapters import hf_common
from hf_adapters.hf_common import BLOCK_SIZE, get_model_dtype

#: Mel frames per encoder pass (10.24 s at 100 frames/s). The subsampled length
#: (WINDOW_FRAMES / 8 = 128) must be a multiple of BLOCK_SIZE.
WINDOW_FRAMES = 1024
#: Pre-scale for every LayerNorm input; see the module docstring.
LN_PRESCALE = 1.0 / 256
#: Required weight dtype on Spyre; fp16 overflows on this model.
SPYRE_DTYPE = torch.bfloat16

_is_encoder_only = True


def subsampled_length(model, num_frames: int) -> int:
    """Encoder frames produced from ``num_frames`` mel frames (HF's own formula)."""
    return int(model._get_subsampling_output_length(torch.tensor([num_frames]))[0])


def _padded_pos_len(seq_len: int) -> int:
    """Relative positions 2T-1, rounded up to a stick multiple."""
    return -(-(2 * seq_len - 1) // BLOCK_SIZE) * BLOCK_SIZE


def _rel_shift_table(seq_len: int) -> torch.Tensor:
    """One-hot [T, T, P_pad] with ``out[i, j] = bd[i, T-1-i+j]``.

    Equivalent to HF ``ParakeetEncoderAttention._rel_shift(bd)[..., :T]``.
    """
    i = torch.arange(seq_len)[:, None]
    j = torch.arange(seq_len)[None, :]
    return F.one_hot(seq_len - 1 - i + j, _padded_pos_len(seq_len)).float()


def _patch_layernorm(ln) -> None:
    """Scale-invariant LayerNorm with its input pre-scaled to a safe magnitude."""
    eps = ln.eps * LN_PRESCALE**2

    def forward(x):
        return F.layer_norm(
            x * LN_PRESCALE, ln.normalized_shape, ln.weight, ln.bias, eps
        )

    ln.forward = forward


def _patch_attention(attn, encoder) -> None:
    """Relative-position attention without the ops Spyre cannot lower.

    Expects ``position_embeddings`` padded to ``P_pad`` rows; reads the shared
    one-hot table from ``encoder._spyre_rel_shift``.
    """
    heads, head_dim = attn.config.num_attention_heads, attn.head_dim

    def forward(hidden_states, position_embeddings, attention_mask=None, **kwargs):
        b, t, _ = hidden_states.shape
        q = attn.q_proj(hidden_states).view(b, t, heads, head_dim).transpose(1, 2)
        k = attn.k_proj(hidden_states).view(b, t, heads, head_dim).transpose(1, 2)
        v = attn.v_proj(hidden_states).view(b, t, heads, head_dim).transpose(1, 2)

        rel_k = attn.relative_k_proj(position_embeddings)
        rel_k = rel_k.view(b, -1, heads, head_dim).permute(0, 2, 3, 1).contiguous()
        bd = (q + attn.bias_v.view(1, heads, 1, head_dim)) @ rel_k  # [B, H, T, P_pad]
        bd = torch.einsum("bhip,ijp->bhij", bd, encoder._spyre_rel_shift) * attn.scaling

        out = F.scaled_dot_product_attention(
            q + attn.bias_u.view(1, heads, 1, head_dim),
            k,
            v,
            attn_mask=bd,
            scale=attn.scaling,
        )
        return attn.o_proj(out.transpose(1, 2).reshape(b, t, -1)), None

    attn.forward = forward


def _make_compiled_stages(layer):
    """Compile one ``ParakeetEncoderBlock`` as two Spyre graphs around the depthwise conv.

    Mirrors ``ParakeetEncoderBlock.forward`` with ``attention_mask=None``; the
    convolution module's depthwise step is left to the caller (CPU).
    """
    conv = layer.conv

    def stage_a(h, pos):
        h = h + 0.5 * layer.feed_forward1(layer.norm_feed_forward1(h))
        attn_out, _ = layer.self_attn(layer.norm_self_att(h), pos)
        h = h + attn_out
        x = conv.pointwise_conv1(layer.norm_conv(h).transpose(1, 2))  # [B, 2C, T]
        c = x.shape[1] // 2
        return h, x[:, :c] * torch.sigmoid(x[:, c:])  # GLU

    def stage_b(h, d):
        d = conv.activation(conv.norm(d))
        h = h + conv.pointwise_conv2(d).transpose(1, 2)
        h = h + 0.5 * layer.feed_forward2(layer.norm_feed_forward2(h))
        return layer.norm_out(h)

    return torch.compile(stage_a, dynamic=False), torch.compile(stage_b, dynamic=False)


def prepare_for_spyre(model) -> None:
    """Patch a ``ParakeetForCTC`` in place for Spyre (before it is moved)."""
    encoder = model.encoder
    seq_len = subsampled_length(model, WINDOW_FRAMES)
    if seq_len % BLOCK_SIZE:
        raise ValueError(
            f"encoder frames per window ({seq_len}) must be a multiple of {BLOCK_SIZE}"
        )
    encoder.register_buffer(
        "_spyre_rel_shift", _rel_shift_table(seq_len), persistent=False
    )

    for layer in encoder.layers:
        for name in (
            "norm_feed_forward1",
            "norm_self_att",
            "norm_conv",
            "norm_feed_forward2",
            "norm_out",
        ):
            _patch_layernorm(getattr(layer, name))
        _patch_attention(layer.self_attn, encoder)

    model._spyre_compiled_blocks = [
        _make_compiled_stages(layer) for layer in encoder.layers
    ]
    model._spyre_cpu_submodules = [
        "encoder.subsampling",
        "encoder.encode_positions",
        "ctc_head",
        *(
            f"encoder.layers.{i}.conv.depthwise_conv"
            for i in range(len(encoder.layers))
        ),
    ]
    model._spyre_dtype = get_model_dtype(model)


def finalize_after_move(model) -> None:
    """Run the CPU parts in fp32, as the stock model does on CPU.

    ``move_model_to_spyre`` returns CPU submodules in the Spyre dtype. Upcasting
    the weights is exact; the relative-position frequencies are recomputed
    because bf16 rounding of ``inv_freq`` would shift the sin/cos angles.
    """
    for path in model._spyre_cpu_submodules:
        model.get_submodule(path).float()
    pe = model.encoder.encode_positions
    pe.inv_freq = pe.compute_default_relative_positional_parameters(pe.config)


def _run_backbone_forward(model, input_features: torch.Tensor) -> torch.Tensor:
    """Encode one window: ``[1, WINDOW_FRAMES, mel]`` -> ``[1, T, hidden]`` (CPU fp32)."""
    encoder, dev, dtype = model.encoder, hf_common.DEVICE, model._spyre_dtype
    h: torch.Tensor = encoder.subsampling(input_features.float()) * encoder.input_scale
    pos = encoder.encode_positions(h)
    pos = F.pad(pos, (0, 0, 0, _padded_pos_len(h.shape[1]) - pos.shape[1]))

    h = h.to(dtype).to(dev)
    pos = pos.to(dtype).to(dev)
    for (stage_a, stage_b), layer in zip(model._spyre_compiled_blocks, encoder.layers):
        h, g = stage_a(h, pos)
        h, g = h.clone(), g.clone()  # standard layout before leaving the graph
        d = layer.conv.depthwise_conv(g.cpu().float())
        h = stage_b(h, d.to(dtype).to(dev)).clone()
    return h.cpu().float()


def encode(
    model, input_features: torch.Tensor, attention_mask: torch.Tensor | None = None
):
    """Encode a batch of any length via fixed windows -> ``[B, T, hidden]`` CPU fp32.

    ``T`` is the stock encoder's output length for the full input
    (``subsampled_length(frames)``), as ``ParakeetForCTC`` returns. Each item only
    runs the windows that contain its real frames (per ``attention_mask``); output
    rows past those windows repeat the last encoded row (greedy CTC merges
    repeats), and ``generate`` masks them like stock HF.
    """
    batch, frames, _ = input_features.shape
    target = subsampled_length(model, frames)
    valid = (
        attention_mask.sum(-1).tolist()
        if attention_mask is not None
        else [frames] * batch
    )
    hidden: torch.Tensor | None = None
    for b, n in enumerate(valid):
        parts = []
        for start in range(0, max(int(n), 1), WINDOW_FRAMES):
            piece = input_features[b : b + 1, start : start + WINDOW_FRAMES]
            present = piece.shape[1]
            piece = F.pad(piece, (0, 0, 0, WINDOW_FRAMES - present))
            out = _run_backbone_forward(model, piece)
            parts.append(out[:, : max(subsampled_length(model, present), 1)])
        item = torch.cat(parts, dim=1)[0, :target]
        if hidden is None:
            hidden = item.new_zeros(batch, target, item.shape[-1])
        hidden[b, : item.shape[0]] = item
        hidden[b, item.shape[0] :] = item[-1]
    assert hidden is not None
    return hidden


def output_mask(
    model, attention_mask: torch.Tensor, target_length: int
) -> torch.Tensor:
    """Encoder-frame validity mask ``[B, target_length]``, computed as stock HF does."""
    mask: torch.Tensor = model._get_output_attention_mask(
        attention_mask, target_length=target_length
    )
    return mask
