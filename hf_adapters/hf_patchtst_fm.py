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

"""Spyre transformer stack for IBM's PatchTST-FM forecasting model."""

import torch
import torch.nn.functional as F

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    SpyreUnsupportedFeatureError,
    SpyreUnsupportedModelError,
    bind_method,
)

_preserve_cpu_dtypes = True


def _make_compiled_block(layer):
    def block_forward(x, mask):
        return layer(x, mask)

    return torch.compile(block_forward, dynamic=False, fullgraph=True)


def _decode(self, x, mask, t_pad_mask=None, output_attentions=False):
    """Run the pruned patches through the transformer, then decode quantiles on CPU."""
    if output_attentions:
        raise SpyreUnsupportedFeatureError(
            "PatchTST-FM attention weights are unavailable"
        )

    batch, patches, width = x.shape
    h = self.pos_embed(self.in_layer(torch.cat([x, ~mask], dim=-1)))
    # Keep learned positions right-aligned to the original history. Only the
    # transformer sees the extra patches needed to fill the last Spyre stick.
    extra = -patches % BLOCK_SIZE
    h = F.pad(h, (0, 0, 0, extra))
    if t_pad_mask is None:
        t_pad_mask = torch.zeros(batch, patches, dtype=torch.bool)
    pad = F.pad(t_pad_mask, (0, extra), value=True)
    invalid = pad.unsqueeze(-1) | pad.unsqueeze(-2)
    attn_mask = torch.zeros_like(invalid, dtype=h.dtype).masked_fill_(
        invalid, -torch.inf
    )
    weight = self.blocks[0].norm1.weight
    h = h.to(weight)
    attn_mask = attn_mask.unsqueeze(1).to(weight)
    for block in self._spyre_compiled_blocks:
        h = block(h, attn_mask).clone()
    h = h.cpu().to(x.dtype)[:, :patches]
    if self.prehead_norm is not None:
        h = self.prehead_norm(h)
    raw = self.out_layer(h).reshape(batch, patches, -1, width).transpose(1, 2)
    increments = F.softplus(raw[:, 1:]) / self.config.num_quantile
    return raw[:, :1] + increments.cumsum(dim=1), raw, None


def prepare_for_spyre(model) -> None:
    config = model.config
    if config.block_type != "transformer":
        raise SpyreUnsupportedModelError("PatchTST-FM requires transformer blocks")
    # Stock overlap-add would multiply CPU forecasts by a window buffer on Spyre.
    if config.patch_stride is not None and config.patch_stride != config.d_patch:
        raise SpyreUnsupportedModelError(
            "PatchTST-FM on Spyre requires non-overlapping, contiguous patches. "
            "Use a checkpoint with patch_stride unset or equal to d_patch "
            f"(got patch_stride={config.patch_stride}, d_patch={config.d_patch})."
        )
    backbone = model.backbone
    model._spyre_cpu_submodules = [
        "backbone.pos_embed",
        "backbone.in_layer",
        "backbone.out_layer",
        "backbone.norm_fn",
    ]
    if backbone.prehead_norm is not None:
        model._spyre_cpu_submodules.append("backbone.prehead_norm")
    backbone._spyre_compiled_blocks = [
        _make_compiled_block(layer) for layer in backbone.blocks
    ]
    bind_method(backbone, "decode_func", _decode)
