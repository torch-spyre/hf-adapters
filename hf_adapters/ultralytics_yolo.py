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

# CPU Offloading:
# - torch.nn.functional.max_pool2d
# - torch.cat
# - ultralytics.detection_head_flatten
# - ultralytics.bounding_box_decode
# - ultralytics.distribution_focal_layer
# - ultralytics.psa_attention
# End CPU Offloading

"""
Spyre adapter for Ultralytics YOLO detection and segmentation models
(verified: yolov5nu, yolov8n-seg, yolo11n, yolo26n, yolo26n-seg).

YOLO is **not** a ``transformers`` architecture (no ``config.json`` /
``AutoModel``); it loads only via ``from ultralytics import YOLO``. That is why
this module is named ``ultralytics_yolo`` rather than ``hf_*``: the ``hf_*.py``
files are the Hugging Face adapters that ``AutoSpyreModel``,
``tests/model_registry.py`` and the weekly report enumerate, and none of that
machinery applies here. Import it directly. It follows the same shape as the
``hf_*`` adapters (``patch_*`` functions that rebind ``forward`` on module
instances, guarded on ``device.type == "spyre"`` with a CPU-equivalent fallback,
plus a ``load_model`` entry that applies them) so the split lives in the model
definition rather than in every driver.

What this adapter handles:

    image [1, 3, 640, 640]
      → CSP-Darknet backbone + PAN neck                     (Spyre, compiled)
          except: SPPF max-pools + concat                   (CPU, graph break)
          except: PSA attention cores (yolo11 / yolo26)    (CPU, graph break)
          graph break after each C3 / C2f / Concat cat      (Spyre, both sides)
      → Detect head per-scale convolutions (cv2 / cv3)      (Spyre, compiled)
      → per-scale flatten + concat, box decode, DFL         (CPU)
      → [1, 84, 8400]

Runs on stock torch-spyre ``main`` with no torch-spyre patch (yolov5nu and
yolov8n-seg verified at ``bf9a90b9``, ``0d227e17`` and ``03667ed7``; yolo11n,
yolo26n and yolo26n-seg at ``0d227e17`` and ``03667ed7``). Its conv decomposition runs fully on device, with
no CPU fallback. Max-pool, PSA attention and the head flatten are handled here
instead of as compiler fallbacks.

Spyre adaptations:
- **Channel concat feeding a conv** (``patch_cat_graph_break``): C3, C2f and
  ``Concat`` end the compiled graph right after their ``torch.cat``, so the conv
  that reads the concat starts the next graph and reads it as a graph input.
  torch-spyre's restickify padding pass fails (``assert len(syms) == 1`` in
  ``_pad_restickify_input``) when a 1x1 conv reads a ``cat`` built in the same
  graph and the width is not a multiple of 64 (YOLO's 160/80/40/20). A conv
  that reads a graph input compiles. The concat and the conv both stay on
  device, so no CPU round trip is added. C2PSA (yolo11 / yolo26) gets the same.
- **Depthwise convs** (``densify_depthwise_convs``; the yolo11 / yolo26 head
  ``cv3`` convs) are rewritten as dense convs whose weight is zero off the
  channel diagonal, so they take the regular conv path (exact, at C x the FLOPs
  of those convs). torch-spyre's direct depthwise lowering rejects non-zero
  padding; with the padding applied by an explicit pad first it compiles but
  computes wrong values, and without a pad op it finds no layout.
- **PSA attention** (``patch_cpu_fallbacks``; the ``Attention`` inside the
  C2PSA / PSA blocks of yolo11 / yolo26) runs as an fp32 CPU copy behind a graph
  break: its head split and attention matmuls still have no device layout. The
  rest of each block (FFN, residuals, convs) stays on device.
- **Nearest upsample** (``patch_upsample_nearest`` for the neck's
  ``nn.Upsample``; ``patch_proto26_upsample`` for the ``F.interpolate`` calls in
  yolo26 segmentation's ``Proto26``) runs on device, in the compiled graph, as a
  channel-last ``expand`` + ``.contiguous()`` (``_upsample_nearest``). Spyre has
  no upsample kernel, and Inductor's ``index_expr`` gather lowering cannot be
  layout-solved.
- **SPPF max-pools** (``patch_sppf_pool_on_cpu``) run on CPU behind a graph
  break: Spyre's max-pool does not support padding, and the explicitly padded
  form needs additional backend compiler support.
- The head's **per-scale flatten + concat** (``patch_detect_flatten_on_cpu``)
  runs on CPU: the merged view of a sub-stick-wide cell output has no feasible
  device layout for the dense ``cat``. The head convs still run on device.
- The **box decode** (``Detect._inference``) is moved to CPU behind a Dynamo
  graph break. The decode is a thin, irregular, non-convolutional tail whose
  anchor-grid and ``dist2bbox`` ops keep producing sub-stick layouts the backend
  cannot place (RFC walls 9-12). Moving it wholesale is cheaper than a per-op
  CPU-fallback and cleanly isolates the on-device convolutional network. The
  learned convolutions of the head (``cv2``/``cv3``) stay in ``Detect.forward``,
  on device and in the compiled graph.
- ``model.fuse()`` folds BatchNorm into the preceding conv (removes the
  channel-broadcast affine add the layout solver cannot place, RFC wall 1), and
  fuse + ``.half()`` happen on CPU *before* ``.to("spyre")`` (a fp32 eager
  multiply inside ``fuse`` would otherwise hit fp32 restickify, RFC wall 2).
  On ``0d227e17`` the unfused model compiles but gives wrong scores and masks on
  yolov8n-seg and yolo26n, so ``fuse()`` is still required.

- Segment heads (e.g. ``yolov8n-seg``) work too: the decode wrapper carries the
  ``mask_coefficient`` payload to CPU with the rest. The mask-prototype net's
  k2 s2 ``ConvTranspose2d`` (``proto.upsample``; torch-spyre does not lower
  transposed conv) is rewritten as an equivalent 1x1 conv + channel-last
  rearrangement (``patch_proto_convtranspose``), so the whole proto net and the
  ``cv4`` mask-coefficient convs run on device.
- The input image is cast to fp16 **on the host** before upload
  (``prepare_input``). ``x.to("spyre").half()`` casts on device, and the
  on-device FP32->DL16 cast stamps a staggered element arrangement that the
  compiled graph reads as a permuted stem input (0 detections). Same root cause
  as the read-side ``.cpu().float()`` rule in ``_to_cpu_f32``.

Like the hf-adapters patches, the patch is a no-op on CPU: when the head's
inputs are not Spyre tensors it calls the original ``_inference`` unchanged, so
CPU outputs stay identical to stock ultralytics.

Do not run with ``SENCORES=1``: single-core LX planning loses LX-resident
intermediates read by ``identity`` ops (every computed ``cat`` input and every
LX dump around a CPU-fallback call), which corrupts all C3 blocks. Any core count
>= 2 is correct; ``LX_PLANNING=0`` also avoids it.

Usage::

    from hf_adapters.ultralytics_yolo import load_model, prepare_input
    model = load_model("yolov5nu.pt", device="spyre")   # patched + fused + fp16
    compiled = torch.compile(model, dynamic=False)
    with torch.no_grad():
        out = compiled(prepare_input(x, "spyre"))       # (1, 84, 8400)
"""

import copy

import torch
from ultralytics import YOLO
from ultralytics.nn.modules.block import C2PSA, C3, SPPF, Attention, C2f, Proto, Proto26
from ultralytics.nn.modules.conv import Concat
from ultralytics.nn.modules.head import Detect

from hf_adapters.hf_common import SpyreUnsupportedFeatureError, bind_method


def _first_tensor(x):
    """The head's input is a dict {boxes, scores, feats:[...]} (fused output) or a
    list of per-scale feature maps. Return any leaf tensor to sniff its device."""
    if isinstance(x, dict):
        for v in x.values():
            t = _first_tensor(v)
            if t is not None:
                return t
        return None
    if isinstance(x, (list, tuple)):
        for v in x:
            t = _first_tensor(v)
            if t is not None:
                return t
        return None
    if isinstance(x, torch.Tensor):
        return x
    return None


def _to_cpu_f32(x):
    """Move the head's pre-decode payload to fp32 CPU, preserving container shape.
    Decode is numerically sensitive (anchor arithmetic, sigmoid), so fp32 on CPU
    both matches the stock reference and keeps the compiled region from having to
    place any of it."""
    if isinstance(x, dict):
        return {k: _to_cpu_f32(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cpu_f32(v) for v in x)
    if isinstance(x, torch.Tensor):
        # fp16-cast-stagger fix: transfer fp16 to host FIRST, cast on host.
        # A device-side .float() stamps a staggered EA (DL16_TO_FP32) the
        # EA-blind D2H copy-out reads back permuted; .cpu().float() is faithful.
        return x.cpu().float()
    return x


def patch_detect_decode_on_cpu(*detects):
    """Patch ``Detect`` *instances* so box decode runs on CPU on Spyre.

    Binds a new ``_inference`` that, when the head's inputs are Spyre tensors,
    moves the pre-decode payload to fp32 CPU and runs the *original* decode there
    behind ``@torch._dynamo.disable`` — a graph break that keeps decode out of
    the compiled graph. When the inputs are not Spyre tensors (a plain CPU run)
    it calls the original ``_inference`` unchanged, so CPU behaviour is identical
    to stock ultralytics.

    Patches the given **instances** (binds a new ``_inference``), not the
    ``Detect`` class, mirroring ``patch_layernorm`` — so it never perturbs a
    ``Detect`` head in another model loaded in the same process.

    Decode reads ``self.stride`` (a small device buffer); it is swapped to CPU
    transiently around the original call and restored after. The fixed ``dfl``
    conv is moved to CPU **permanently** by ``load_model`` before compile —
    NOT save/restored here. Restoring a device buffer that the traced graph
    captured injects a stray sub-stick device-to-device copy that trips the SDSC
    scheduler (``sdsc_fused_copy_from_d2d`` DtException); the working manual
    split proves only the transient ``stride`` swap is needed, and ``anchors``/
    ``strides`` need not be touched at all — ``_inference`` rebuilds anchors from
    the CPU feats it is handed.

    Args:
        *detects: ``Detect`` instances to patch (skips ``None``).
    """
    for head in detects:
        if head is None:
            continue
        assert isinstance(
            head, Detect
        ), f"patch_detect_decode_on_cpu expects Detect instances, got {type(head)}"

        orig_inference = head._inference.__func__

        @torch._dynamo.disable
        def _inference_cpu(self, x, _orig=orig_inference):
            # A Spyre head is recognised by its stride buffer: with
            # patch_detect_flatten_on_cpu the payload already arrives on CPU.
            t = _first_tensor(x)
            stride = getattr(self, "stride", None)
            on_spyre = (t is not None and t.device.type == "spyre") or (
                isinstance(stride, torch.Tensor) and stride.device.type == "spyre"
            )
            if not on_spyre:
                # CPU (or any non-Spyre) run: stock decode, bit-identical to HF.
                return _orig(self, x)

            # Move every payload key: Detect's is {boxes, scores, feats:[...]};
            # Segment adds mask_coefficient, which its _inference concatenates
            # onto the decoded predictions.
            # fp16-cast-stagger fix: .cpu().float() (host cast), not
            # .float().cpu() (device cast -> staggered EA -> scrambled copy-out).
            x_cpu = _to_cpu_f32(x)

            # Swap ONLY self.stride to CPU for the call, then restore. Do not
            # touch anchors/strides/dfl (see docstring): restoring extra device
            # buffers the graph captured trips the SDSC copy_from_d2d wall.
            saved_stride = getattr(self, "stride", None)
            if isinstance(saved_stride, torch.Tensor):
                self.stride = saved_stride.cpu()
            try:
                return _orig(self, x_cpu)
            finally:
                if isinstance(saved_stride, torch.Tensor):
                    self.stride = saved_stride

        bind_method(head, "_inference", _inference_cpu)


def _find_detect(model):
    return [m for m in model.modules() if isinstance(m, Detect)]


class _Precomputed:
    """Stands in for a head ``ModuleList``: ``[i](x)`` returns the i-th output
    already computed on device and moved to CPU, ignoring ``x``."""

    def __init__(self, outs):
        self.outs = outs

    def __getitem__(self, i):
        return lambda _x, _t=self.outs[i]: _t

    def __len__(self):
        return len(self.outs)


def patch_detect_flatten_on_cpu(*detects):
    """Run the head's per-scale flatten + concat on CPU; keep its convs on device.

    Stock ``forward_head`` does ``cat([cell[i](x[i]).view(bs, c, -1) ...], -1)``.
    Each cell output has a sub-stick innermost width (80/40/20), and the merged
    view that feeds the dense ``cat`` has no feasible device layout. The patched
    ``forward_head`` runs every head cell on device, then crosses one graph break
    to CPU and calls the *stock* ``forward_head`` with proxy heads that return
    those outputs. That reuses ultralytics' own view/cat code, which covers
    ``Segment``'s ``mask_coefficient`` too.

    Args:
        *detects: ``Detect`` (or subclass) instances to patch.
    """
    for head in detects:
        orig_forward_head = type(head).forward_head

        @torch._dynamo.disable
        def _flatten_cpu(self, x, outs, _orig=orig_forward_head):
            proxies = {
                k: None if v is None else _Precomputed(_to_cpu_f32(v))
                for k, v in outs.items()
            }
            return _orig(self, _to_cpu_f32(x), **proxies)

        # Not @torch._dynamo.disable: the head conv cells run here and must stay
        # in the compiled Spyre graph. Only _flatten_cpu (view + cat) is a graph break.
        def _forward_head(self, x, **heads):
            outs = {
                k: None if h is None else [h[i](x[i]) for i in range(self.nl)]
                for k, h in heads.items()
            }
            return _flatten_cpu(self, x, outs)

        bind_method(head, "forward_head", _forward_head)


@torch._dynamo.disable
def _sppf_pools_cpu(pool, n, y0):
    """SPPF's ``n`` chained max-pools and channel concat, on CPU in one trip."""
    y = [y0.cpu().float()]
    y.extend(pool(y[-1]) for _ in range(n))
    return torch.cat(y, 1).half().to(y0.device)


def patch_sppf_pool_on_cpu(model):
    """Run each ``SPPF`` block's max-pools on CPU; keep its two convs on device.

    Spyre has no max-pool, and Inductor's padded max-pool decomposition (border
    mask + ``where(-inf)`` + max reduction) cannot be layout-solved. The patched
    ``forward`` mirrors stock ``SPPF.forward``: ``cv1`` on device, the pools and
    concat on CPU (one transfer each way rather than one per pool), then ``cv2``
    on device.
    """
    for mod in model.modules():
        if not isinstance(mod, SPPF):
            continue

        def _forward(self, x):
            y = self.cv2(_sppf_pools_cpu(self.m, getattr(self, "n", 3), self.cv1(x)))
            return y + x if getattr(self, "add", False) else y

        bind_method(mod, "forward", _forward)


def _upsample_nearest(x, scale):
    """Nearest upsample by an integer ``scale``, written as a channel-last broadcast.

    Spyre has no ``upsample_nearest2d`` kernel, and Inductor lowers it to an
    ``index_expr`` gather the layout solver cannot place. Nearest upsample only
    repeats values, so it is an ``expand``: on a channel-last view every output
    pixel takes the whole channel run of one input pixel, and the channel (stick)
    dim stays innermost. The same broadcast in NCHW repeats along the stick dim and
    has no device layout. ``.contiguous()`` hands the consumer a plain NCHW buffer:
    left as the permuted view, the neck ``Concat`` / the Proto26 add would have to
    restickify it into a slice of their own output, which cannot be padded in
    place. Exact (copies only).
    """
    b, c, h, w = x.shape
    y = x.permute(0, 2, 3, 1)[:, :, None, :, None, :]
    y = y.expand(b, h, scale, w, scale, c).reshape(b, h * scale, w * scale, c)
    return y.permute(0, 3, 1, 2).contiguous()


def patch_upsample_nearest(model):
    """Run every nearest ``nn.Upsample`` (the PAN neck's x2) on device as
    ``_upsample_nearest``, inside the compiled graph.

    ``forward`` is rebound on the instance (rather than the module replaced) so
    the ultralytics routing attributes (``.f``, ``.i``) stay intact. Any other
    upsample (not nearest, a ``size``, or a non-integer / per-dim scale) raises
    ``SpyreUnsupportedFeatureError`` at load instead of failing later in compile;
    every YOLO checkpoint verified here uses nearest x2.
    """
    for mod in model.modules():
        if not isinstance(mod, torch.nn.Upsample):
            continue
        s = mod.scale_factor
        if (
            mod.mode != "nearest"
            or mod.size is not None
            or not isinstance(s, (int, float))
            or float(s) != int(s)
        ):
            raise SpyreUnsupportedFeatureError(
                "Only nearest nn.Upsample with an integer scale_factor runs on Spyre; "
                f"got {mod}"
            )

        def _forward(self, x, _scale=int(s)):
            return _upsample_nearest(x, _scale)

        bind_method(mod, "forward", _forward)


def _cat_then_graph_break(tensors, dim):
    """``torch.cat`` on device, then end the compiled graph.

    The conv that reads the result starts the next graph, so it reads the concat
    as a graph input instead of as a ``cat`` buffer of its own graph (see
    ``patch_cat_graph_break``).
    """
    y = torch.cat(tensors, dim)
    torch._dynamo.graph_break()
    return y


def _c3_forward(self, x):
    return self.cv3(_cat_then_graph_break((self.m(self.cv1(x)), self.cv2(x)), 1))


def _c2f_forward(self, x):
    # A chunk view of cv1's output can read wrong data on Spyre (torch-spyre issue 7008):
    # YOLO26 C3k2 (an inner C3k / PSABlock ends the graph) and YOLO11's plain-Bottleneck
    # C3k2 both hit it. A clone gives each chunk its own buffer.
    y = [t.clone() for t in self.cv1(x).chunk(2, 1)]
    y.extend(m(y[-1]) for m in self.m)
    return self.cv2(_cat_then_graph_break(y, 1))


def _c2psa_forward(self, x):
    a, b = self.cv1(x).split((self.c, self.c), dim=1)
    return self.cv2(_cat_then_graph_break((a, self.m(b)), 1))


def _concat_forward(self, x):
    return _cat_then_graph_break(x, self.d)


def patch_cat_graph_break(model):
    """Put a graph break after every channel concat that feeds a conv.

    torch-spyre's restickify padding pass asserts (``assert len(syms) == 1`` in
    ``_pad_restickify_input``) when a 1x1 conv reads a ``cat`` built in the same
    compiled graph and the width is not a multiple of 64. Every C3 / C2f / C2PSA
    block (``cv3`` / ``cv2`` read the block's own concat) and every neck ``Concat``
    (the next block's ``cv1`` / ``cv2`` read it) hits this. A conv that reads a graph
    input compiles, so each patched ``forward`` mirrors stock ultralytics and ends
    the graph right after the ``torch.cat``. Nothing moves to CPU.

    ``forward`` is rebound on the instance. Subclasses that keep the stock forward
    (``C3k2`` of ``C2f``; ``C3x`` / ``C3Ghost`` of ``C3``) are patched too; a
    subclass that overrides ``forward`` is left unchanged.
    """
    patched = (
        (C2f, _c2f_forward),
        (C3, _c3_forward),
        (C2PSA, _c2psa_forward),
        (Concat, _concat_forward),
    )
    for mod in model.modules():
        for base, forward in patched:
            if isinstance(mod, base) and type(mod).forward is base.forward:
                bind_method(mod, "forward", forward)
                break


def patch_proto26_upsample(model):
    """Run ``Proto26``'s multi-scale fusion upsamples as ``_upsample_nearest``.

    YOLO26 segmentation's ``Proto26`` adds the P4 / P5 maps into P3 with
    ``F.interpolate(mode="nearest")`` calls inside ``forward``, not ``nn.Upsample``
    modules, so ``patch_upsample_nearest`` does not reach them. The patched
    ``forward`` mirrors the stock inference path with those two calls replaced;
    everything stays on device in one graph. (``fuse()`` has already dropped the
    training-only semantic head.)
    """
    for mod in model.modules():
        if not isinstance(mod, Proto26):
            continue

        def _forward(self, x, return_semantic=True):
            feat = x[0]
            for i, f in enumerate(self.feat_refine):
                feat = feat + _upsample_nearest(f(x[i + 1]), 2 ** (i + 1))
            return Proto.forward(self, self.feat_fuse(feat))

        bind_method(mod, "forward", _forward)


def densify_depthwise_convs(model):
    """Rewrite each depthwise ``Conv2d`` (groups == C_in == C_out) as an equal dense conv.

    The dense conv's weight is zero off the channel diagonal, so it computes the
    same result through torch-spyre's regular conv path, at C x the FLOPs of those
    convs. torch-spyre's direct depthwise lowering rejects non-zero padding; with
    the padding applied by an explicit pad first it compiles but computes wrong
    values, and without a pad op it finds no layout. Must run on CPU, before the
    model moves to device.

    Convs inside an ultralytics ``Attention`` (the PSA ``pe`` conv) are skipped: the
    whole ``Attention`` runs on CPU (``_cpu_fallbacks``), where the depthwise conv is
    supported and a dense one would only add FLOPs.
    """
    in_attention = {
        id(sub)
        for att in model.modules()
        if isinstance(att, Attention)
        for sub in att.modules()
    }
    for parent in list(model.modules()):
        if id(parent) in in_attention:
            continue
        for cname, child in list(parent.named_children()):
            if not (
                isinstance(child, torch.nn.Conv2d)
                and child.groups > 1
                and child.groups == child.in_channels == child.out_channels
            ):
                continue
            dense = torch.nn.Conv2d(
                child.in_channels,
                child.out_channels,
                child.kernel_size,
                child.stride,
                child.padding,
                child.dilation,
                groups=1,
                bias=child.bias is not None,
                padding_mode=child.padding_mode,
            ).to(child.weight.dtype)
            with torch.no_grad():
                w = torch.zeros_like(dense.weight)
                idx = torch.arange(child.out_channels)
                w[idx, idx] = child.weight[:, 0]
                dense.weight.copy_(w)
                if child.bias is not None:
                    dense.bias.copy_(child.bias)
            setattr(parent, cname, dense)


class _OnCPU(torch.nn.Module):
    """Runs a module on CPU in fp32 behind a graph break; both crossings cast on the host."""

    def __init__(self, mod):
        super().__init__()
        self.mod = mod.float().cpu()

    @torch._dynamo.disable
    def forward(self, x):
        return self.mod(x.cpu().float()).half().to(x.device)


def _cpu_fallbacks(model):
    """``(parent, name, fp32 copy)`` for each ultralytics ``Attention`` (C2PSA / PSABlock).

    Its q@k bmm fails with "batchmatmul: cannot restickify any input layout" (sub-stick
    head widths, K = H*W keys). Taken before the move to device, so no device parameter
    comes back to CPU. (The padded depthwise convs that used to run on CPU are now
    dense convs on device: ``densify_depthwise_convs``.)
    """
    return [
        (parent, name, copy.deepcopy(child))
        for parent in model.modules()
        for name, child in parent.named_children()
        if isinstance(child, Attention)
    ]


def patch_cpu_fallbacks(fallbacks):
    """Swap each module from ``_cpu_fallbacks`` for its CPU copy."""
    for parent, name, cpu_mod in fallbacks:
        setattr(parent, name, _OnCPU(cpu_mod))


class _ConvTransposeAsConv1x1(torch.nn.Module):
    """A ``ConvTranspose2d`` with ``stride == kernel_size`` as one 1x1 conv plus a
    channel-last rearrangement.

    torch-spyre's conv decomposition rejects transposed convolution. With stride
    equal to the kernel the taps do not overlap: output pixel ``(h*kh + i, w*kw + j)``
    is input pixel ``(h, w)`` through kernel tap ``(i, j)``. One 1x1 conv computes all
    ``kh*kw`` taps with its output channels ordered ``(i, j, c)``; on a channel-last
    view each tap is then a whole channel run moved to its output pixel, so the
    channel (stick) dim stays innermost. (``pixel_shuffle`` needs the ``(c, i, j)``
    order, which interleaves channels at stride ``kh*kw`` and has no device layout.)
    ``.contiguous()`` hands ``Proto.cv2`` a plain NCHW buffer, as in
    ``_upsample_nearest``. Same math as the transposed conv up to summation order.
    """

    def __init__(self, convt):
        super().__init__()
        cin, cout, kh, kw = convt.weight.shape
        if (
            tuple(convt.stride) != (kh, kw)
            or tuple(convt.padding) != (0, 0)
            or tuple(convt.output_padding) != (0, 0)
            or tuple(convt.dilation) != (1, 1)
            or convt.groups != 1
        ):
            raise SpyreUnsupportedFeatureError(
                f"Only a ConvTranspose2d with stride == kernel and no padding / groups runs on Spyre; got {convt}"
            )
        self.kh, self.kw, self.cout = kh, kw, cout
        self.conv = torch.nn.Conv2d(
            cin, kh * kw * cout, 1, bias=convt.bias is not None
        ).to(convt.weight.dtype)
        with torch.no_grad():
            # output channel (i*kw + j)*cout + c  <-  weight[:, c, i, j]
            w = convt.weight.permute(2, 3, 1, 0).reshape(kh * kw * cout, cin, 1, 1)
            self.conv.weight.copy_(w)
            if convt.bias is not None:
                self.conv.bias.copy_(convt.bias.repeat(kh * kw))

    def forward(self, x):
        b, _, h, w = x.shape
        y = self.conv(x).permute(0, 2, 3, 1)
        y = y.reshape(b, h, w, self.kh, self.kw, self.cout).permute(0, 1, 3, 2, 4, 5)
        y = y.reshape(b, h * self.kh, w * self.kw, self.cout)
        return y.permute(0, 3, 1, 2).contiguous()


def patch_proto_convtranspose(*heads):
    """Rewrite each Segment head's ``proto.upsample`` (a k2 s2 ``ConvTranspose2d``)
    as ``_ConvTransposeAsConv1x1``, so it runs on device in the compiled graph.

    Call while the model is still fp32 on CPU: the new conv's weight is built from
    the transposed conv's, then cast and moved with the rest of the model.

    Args:
        *heads: the ``Detect`` / ``Segment`` heads; heads without a ``proto``
            (plain ``Detect``) are skipped.
    """
    for head in heads:
        proto = getattr(head, "proto", None)
        if isinstance(proto, torch.nn.Module) and isinstance(
            getattr(proto, "upsample", None), torch.nn.ConvTranspose2d
        ):
            proto.upsample = _ConvTransposeAsConv1x1(proto.upsample)


def _is_cpu(device):
    """True for any CPU device spelling: ``"cpu"``, ``"cpu:0"``, ``torch.device("cpu")``."""
    return torch.device(device).type == "cpu"


def prepare_input(x, device="spyre"):
    """Move a CPU image batch to ``device`` in the dtype ``load_model`` expects.

    On Spyre the cast to fp16 happens on the host, then the fp16 tensor is
    uploaded (``x.half().to(device)``). Casting after the upload
    (``x.to(device).half()``) runs an on-device FP32->DL16 cast whose staggered
    element arrangement the compiled stem conv reads permuted. On CPU the input
    stays fp32, matching the unpatched reference model.
    """
    if _is_cpu(device):
        return x.float().cpu()
    return x.half().to(device)


def load_model(weights="yolov5nu.pt", device="spyre"):
    """Load YOLOv5n as a raw ``nn.Module``, fused, with decode patched to CPU.

    Ordering matters (RFC walls 1-2): ``fuse()`` folds BatchNorm into conv and
    does an eager ``weight * bn_scale`` multiply, and ``.half()`` must precede
    ``.to(device)`` so that multiply never runs as fp32 on Spyre. The decode
    patch (and the dfl->CPU pin) are applied **after** ``.to(device)``, matching
    the proven manual split runner exactly. For a CPU device the model stays
    fp32 and is returned unpatched (stock ``_inference`` already runs on CPU),
    so ``load_model(..., device="cpu")`` gives a bit-identical stock reference.

    Args:
        weights: ultralytics weights path (e.g. ``yolov5nu.pt``).
        device: target device string (``"spyre"`` or ``"cpu"``).

    Returns:
        The fused, patched ``nn.Module`` on ``device``. Wrap in
        ``torch.compile(model, dynamic=False)`` before running on Spyre.
    """
    m = YOLO(weights).model.eval()
    m.fuse(verbose=False)
    heads = _find_detect(m)

    # CPU device: stock model, no patch. Stock _inference already runs on CPU,
    # so wrapping it is unnecessary -- and, more importantly, installing the
    # @torch._dynamo.disable wrapper on a CPU instance first would register that
    # disabled code object in Dynamo's cache before the Spyre instance is traced,
    # perturbing how the Spyre graph breaks. Keep the CPU reference pristine.
    if _is_cpu(device):
        return m.to(device)

    # While the model is still fp32 on CPU (each a no-op for models without the
    # block): rewrite the Segment heads' ConvTranspose2d as a 1x1 conv; yolo11 /
    # yolo26: densify the depthwise convs and take fp32 CPU copies of the PSA
    # attention blocks.
    patch_proto_convtranspose(*heads)
    densify_depthwise_convs(m)
    fallbacks = _cpu_fallbacks(m)

    m = m.half()
    m = m.to(device)

    # Order matches the proven manual split runner EXACTLY: move to device
    # first, THEN pin dfl to CPU fp32, THEN install the decode-on-CPU wrapper.
    # (The earlier ordering -- patch before .to(device) -- was the one remaining
    # construction delta from the working baseline; a back-to-back same-cache run
    # showed the manual seam compiling the identical copy_from_d2d kernel clean
    # while the adapter crashed it, so the difference is real and here.)
    for head in heads:
        dfl = getattr(head, "dfl", None)
        if dfl is not None:
            head.dfl = dfl.float().cpu()
    patch_detect_decode_on_cpu(*heads)
    patch_detect_flatten_on_cpu(*heads)
    patch_cpu_fallbacks(fallbacks)
    patch_sppf_pool_on_cpu(m)
    patch_upsample_nearest(m)
    patch_proto26_upsample(m)
    patch_cat_graph_break(m)

    return m
