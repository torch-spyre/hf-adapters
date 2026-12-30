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
HuggingFace Transformers adapter for NVIDIA Parakeet speech recognition on Spyre.

Covers the three Parakeet heads on the same FastConformer encoder:

- ``parakeet_ctc`` (``ParakeetForCTC``), e.g. ``nvidia/parakeet-ctc-0.6b``, via
  ``AutoSpyreModelForCTC``;
- ``parakeet_rnnt`` (``ParakeetForRNNT``), e.g. ``nvidia/parakeet-rnnt-0.6b``, via
  ``AutoSpyreModelForRNNT``;
- ``parakeet_tdt`` (``ParakeetForTDT``), e.g. ``nvidia/parakeet-tdt-0.6b-v3``, via
  ``AutoSpyreModelForTDT``.

The encoder runs on Spyre for all three. Only ``model.encoder.forward`` is
replaced; the stock ``forward``, ``generate`` and ``get_audio_features`` call it
and run everything else unchanged on CPU (CTC head, or the transducer's projector,
prediction network and joint)::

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

    input_features -> Conv2d subsampling (8x), x input_scale, rel-pos table   CPU
                   -> N Conformer layers, two compiled graphs per layer       Spyre
                   -> CTC head, or RNN-T/TDT projector + prediction + joint   CPU

Spyre rewrites. None changes the architecture or the weights, and each equals
the stock op (checked in ``tests/cpu/test_parakeet_rewrites_cpu.py``):

- LayerNorm: inputs pre-scaled by ``LN_PRESCALE`` (eps scaled to match), which
  leaves the output unchanged; Spyre's LayerNorm loses accuracy at this model's
  large residual magnitudes.
- Depthwise Conv1d: use native padded convolution with the channel dimension
  on the device stick for activations and weights.
- ``F.glu``: written as ``a * sigmoid(b)``; Spyre gives wrong results.
- ``_rel_shift`` (pad + view): an equivalent one-hot einsum; the stock form has
  no lowering.
- Relative-position matmul: keys made contiguous and the 2T-1 positions padded
  to a stick multiple; a matmul on a permuted view does not lower.
- Graph outputs: cloned to a standard layout before they leave a graph.
- Spyre -> host copies: copy first, then convert (``t.cpu().to(dtype)``);
  converting on the device first (``t.float().cpu()``) returns corrupt data.

Padding inside a window is masked where the stock encoder masks it: the frame
mask in the subsampling, an additive key mask in attention (``KEY_MASK_VALUE``),
and zeroed frames before the depthwise conv.
"""

import weakref
from collections.abc import Callable

import torch
import torch.nn.functional as F
from transformers.models.parakeet.modeling_parakeet import (
    ParakeetEncoder,
    ParakeetEncoderBlock,
    ParakeetEncoderModelOutput,
    ParakeetForCTC,
    ParakeetForRNNT,
)

from hf_adapters import hf_common
from hf_adapters.hf_common import BLOCK_SIZE, SpyreUnsupportedFeatureError

ParakeetModel = ParakeetForCTC | ParakeetForRNNT
CompiledStages = tuple[
    Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ],
    Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
]

#: Mel frames per encoder pass (10.24 s at 100 frames/s). The subsampled length
#: (WINDOW_FRAMES / 8 = 128) must be a multiple of BLOCK_SIZE.
WINDOW_FRAMES = 1024
#: Pre-scale for every LayerNorm input; see the module docstring.
LN_PRESCALE = 1.0 / 256
#: Host dtype of the Spyre layers when the model's dtype is not 16-bit (stored as
#: DL16 on the device); bfloat16 because IEEE float16 overflows on this model.
SPYRE_DTYPE = torch.bfloat16
#: Added to attention scores for padded key frames; large enough that softmax
#: gives them zero weight, small enough to stay finite in 16-bit formats.
KEY_MASK_VALUE = -1e4

_is_encoder_only = True
#: ``move_model_to_spyre`` leaves the CPU submodules in the dtypes they were loaded
#: with (as stock HF has them on CPU) instead of casting them to the Spyre dtype.
_preserve_cpu_dtypes = True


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


def _prescaled_layernorm(ln, x):
    return F.layer_norm(
        x * LN_PRESCALE, ln.normalized_shape, ln.weight, ln.bias, ln._spyre_eps
    )


def _patch_layernorm(ln) -> None:
    """Scale-invariant LayerNorm with its input pre-scaled to a safe magnitude."""
    ln._spyre_eps = ln.eps * LN_PRESCALE**2
    hf_common.bind_method(ln, "forward", _prescaled_layernorm)


def _relative_attention(
    attn, hidden_states, position_embeddings, attention_mask=None, **kwargs
):
    heads, head_dim = attn.config.num_attention_heads, attn.head_dim
    b, t, _ = hidden_states.shape
    q = attn.q_proj(hidden_states).view(b, t, heads, head_dim).transpose(1, 2)
    k = attn.k_proj(hidden_states).view(b, t, heads, head_dim).transpose(1, 2)
    v = attn.v_proj(hidden_states).view(b, t, heads, head_dim).transpose(1, 2)

    rel_k = attn.relative_k_proj(position_embeddings)
    rel_k = rel_k.view(b, -1, heads, head_dim).permute(0, 2, 3, 1).contiguous()
    bd = (q + attn.bias_v.view(1, heads, 1, head_dim)) @ rel_k  # [B, H, T, P_pad]
    shift = attn._spyre_encoder()._spyre_rel_shift
    bd = torch.einsum("bhip,ijp->bhij", bd, shift) * attn.scaling
    if attention_mask is not None:
        bd = bd + attention_mask

    out = F.scaled_dot_product_attention(
        q + attn.bias_u.view(1, heads, 1, head_dim),
        k,
        v,
        attn_mask=bd,
        scale=attn.scaling,
    )
    return attn.o_proj(out.transpose(1, 2).reshape(b, t, -1)), None


def _patch_attention(attn, encoder) -> None:
    """Relative-position attention without the ops Spyre cannot lower.

    Expects ``position_embeddings`` padded to ``P_pad`` rows; reads the shared
    one-hot table from ``encoder._spyre_rel_shift`` (held weakly, so no reference
    cycle). ``attention_mask`` is an additive key-padding mask ``[1, 1, 1, T]``
    (0 for real frames, ``KEY_MASK_VALUE`` for padding), added to the position
    scores.
    """
    attn._spyre_encoder = weakref.ref(encoder)
    hf_common.bind_method(attn, "forward", _relative_attention)


def _make_compiled_stages(layer: ParakeetEncoderBlock) -> CompiledStages:
    """Split before depthwise Conv1d so its input can be laid out on the channel stick."""
    conv = layer.conv

    def stage_a(
        h: torch.Tensor,
        pos: torch.Tensor,
        key_mask: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = h + 0.5 * layer.feed_forward1(layer.norm_feed_forward1(h))
        attn_out, _ = layer.self_attn(layer.norm_self_att(h), pos, key_mask)
        h = h + attn_out
        projected: torch.Tensor = conv.pointwise_conv1(
            layer.norm_conv(h).transpose(1, 2)
        )
        channels = projected.shape[1] // 2
        gated = projected[:, :channels] * torch.sigmoid(projected[:, channels:])
        return h, gated.masked_fill(padding_mask, 0.0)

    def stage_b(h: torch.Tensor, gated: torch.Tensor) -> torch.Tensor:
        convolved = conv.depthwise_conv(gated)
        activated = conv.activation(conv.norm(convolved))
        h = h + conv.pointwise_conv2(activated).transpose(1, 2)
        h = h + 0.5 * layer.feed_forward2(layer.norm_feed_forward2(h))
        normalized: torch.Tensor = layer.norm_out(h)
        return normalized

    return torch.compile(stage_a, dynamic=False), torch.compile(stage_b, dynamic=False)


def _to_channel_stick(tensor: torch.Tensor, order: list[int]) -> torch.Tensor:
    from torch_spyre._C import SpyreTensorLayout  # type: ignore[import-not-found]

    layout = SpyreTensorLayout(
        list(tensor.shape), list(tensor.stride()), tensor.dtype, order
    )
    placed: torch.Tensor = tensor.to(device_layout=layout)  # type: ignore[call-overload]
    return placed


def _place_depthwise_weight(conv: torch.nn.Conv1d, dtype: torch.dtype) -> None:
    weight = conv.weight.detach().to(dtype=dtype)
    placed = _to_channel_stick(weight, [1, 2, 0])
    conv.weight = torch.nn.Parameter(placed, requires_grad=conv.weight.requires_grad)


def _head_submodules(model) -> list[str]:
    """The decoding head, kept on CPU: CTC head, or the transducer's three parts."""
    if hasattr(model, "ctc_head"):
        return ["ctc_head"]
    return ["encoder_projector", "decoder", "joint"]


def prepare_for_spyre(model: ParakeetModel) -> None:
    """Patch a Parakeet CTC / RNN-T / TDT model in place for Spyre (before it is moved)."""
    encoder: ParakeetEncoder = model.encoder
    seq_len = subsampled_length(model, WINDOW_FRAMES)
    if seq_len % BLOCK_SIZE:
        raise ValueError(
            f"encoder frames per window ({seq_len}) must be a multiple of {BLOCK_SIZE}"
        )
    encoder.register_buffer(
        "_spyre_rel_shift", _rel_shift_table(seq_len), persistent=False
    )

    dtype = _spyre_dtype(model)
    if dtype not in (torch.bfloat16, torch.float16):
        dtype = SPYRE_DTYPE
    blocks: list[CompiledStages] = []
    for layer in encoder.layers:
        assert isinstance(layer, ParakeetEncoderBlock)
        for name in (
            "norm_feed_forward1",
            "norm_self_att",
            "norm_conv",
            "norm_feed_forward2",
            "norm_out",
        ):
            _patch_layernorm(getattr(layer, name))
        _patch_attention(layer.self_attn, encoder)
        if torch.device(hf_common.DEVICE).type == "spyre":
            _place_depthwise_weight(layer.conv.depthwise_conv, dtype)
        blocks.append(_make_compiled_stages(layer))

    setattr(model, "_spyre_compiled_blocks", blocks)
    setattr(
        model,
        "_spyre_cpu_submodules",
        ["encoder.subsampling", "encoder.encode_positions", *_head_submodules(model)],
    )
    setattr(encoder, "_spyre_model", weakref.ref(model))
    hf_common.bind_method(encoder, "forward", _encoder_forward)


def _spyre_dtype(model) -> torch.dtype:
    """Dtype of the encoder layers on Spyre."""
    dtype: torch.dtype = model.encoder.layers[0].feed_forward1.linear1.weight.dtype
    return dtype


def _cpu_dtype(model) -> torch.dtype:
    """Dtype the CPU submodules were loaded in (as stock HF has them)."""
    dtype: torch.dtype = next(model.encoder.subsampling.parameters()).dtype
    return dtype


def _run_backbone_forward(
    model: ParakeetModel, input_features: torch.Tensor, valid_frames: int
) -> torch.Tensor:
    """Encode one window: ``[1, WINDOW_FRAMES, mel]`` -> ``[1, T, hidden]`` on CPU.

    Only the first ``valid_frames`` mel frames are audio; the rest is padding,
    masked in the subsampling, the attention keys and the depthwise conv input,
    as the stock encoder masks it.
    """
    encoder: ParakeetEncoder = model.encoder
    dev, dtype = hf_common.DEVICE, _spyre_dtype(model)
    cpu_dtype = _cpu_dtype(model)
    window = input_features.shape[1]
    frame_mask = (torch.arange(window) < valid_frames).long()[None]
    h: torch.Tensor = (
        encoder.subsampling(input_features.to(cpu_dtype), frame_mask)
        * encoder.input_scale
    )
    pos = encoder.encode_positions(h)
    pos = F.pad(pos, (0, 0, 0, _padded_pos_len(h.shape[1]) - pos.shape[1]))
    real = subsampled_length(model, valid_frames)
    key_mask = torch.zeros(1, 1, 1, h.shape[1])
    key_mask[..., real:] = KEY_MASK_VALUE
    padding_mask = (torch.arange(h.shape[1]) >= real)[None, None, :].to(dev)

    h = h.to(dtype).to(dev)
    pos = pos.to(dtype).to(dev)
    key_mask = key_mask.to(dtype).to(dev)
    blocks: list[CompiledStages] = getattr(model, "_spyre_compiled_blocks")
    for stage_a, stage_b in blocks:
        h, gated = stage_a(h, pos, key_mask, padding_mask)
        if gated.device.type == "spyre":
            gated = _to_channel_stick(gated, [0, 2, 1])
        h = stage_b(h.clone(), gated).clone()
    return h.cpu().to(cpu_dtype)


def encode(
    model, input_features: torch.Tensor, attention_mask: torch.Tensor | None = None
):
    """Encode a batch of any length via fixed windows -> ``[B, T, hidden]`` on CPU,
    in the model's CPU dtype (as stock HF returns it).

    ``T`` is the stock encoder's output length for the full input
    (``subsampled_length(frames)``), as ``ParakeetForCTC`` returns. Each item only
    runs the windows that contain its real frames (per ``attention_mask``), with
    padding inside a window masked as stock does; output rows past those windows
    repeat the last encoded row, and the stock heads mask them as usual.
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
            real = min(piece.shape[1], int(n) - start)
            piece = F.pad(piece, (0, 0, 0, WINDOW_FRAMES - piece.shape[1]))
            out = _run_backbone_forward(model, piece, max(real, 1))
            parts.append(out[:, : max(subsampled_length(model, real), 1)])
        item = torch.cat(parts, dim=1)[0, :target]
        if hidden is None:
            hidden = item.new_zeros(batch, target, item.shape[-1])
        hidden[b, : item.shape[0]] = item
        hidden[b, item.shape[0] :] = item[-1]
    assert hidden is not None
    return hidden


def _encoder_forward(
    encoder,
    input_features: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    output_attention_mask: bool = True,
    **kwargs,
) -> ParakeetEncoderModelOutput:
    """``ParakeetEncoder.forward`` with the encoder layers on Spyre.

    Same signature and output as stock: ``last_hidden_state`` on CPU in the
    model's CPU dtype, and the encoder-frame ``attention_mask`` when one is given
    (and ``output_attention_mask``). Per-layer hidden states and attention weights
    are not available from the windowed encoder.
    """
    unsupported = sorted(
        k for k in ("output_hidden_states", "output_attentions") if kwargs.get(k)
    )
    if unsupported:
        raise SpyreUnsupportedFeatureError(
            f"Unsupported encoder options on Spyre: {unsupported}"
        )
    model = encoder._spyre_model()
    input_features = input_features.cpu()
    if attention_mask is not None:
        attention_mask = attention_mask.cpu()
    with torch.no_grad():
        hidden = encode(model, input_features, attention_mask)
    mask = None
    if attention_mask is not None and output_attention_mask:
        mask = encoder._get_output_attention_mask(
            attention_mask, target_length=hidden.shape[1]
        ).int()
    return ParakeetEncoderModelOutput(last_hidden_state=hidden, attention_mask=mask)
