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


import copy
import logging
import math
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

import regex as re
import torch
import torch._inductor.compile_fx
import yaml
from dotenv import load_dotenv
from torch._library.fake_class_registry import FakeScriptObject
from torch.fx.experimental.symbolic_shapes import has_free_symbols, is_concrete_int

try:
    from .spyre_dma_layout import SpyreDmaKind, spyre_dma_kinds
except ImportError:  # loaded by file path (tests), not as utils.torchop_yaml
    import importlib.util as _importlib_util

    _spec = _importlib_util.spec_from_file_location(
        "spyre_dma_layout",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "spyre_dma_layout.py"),
    )
    assert _spec is not None and _spec.loader is not None
    _spyre_dma_layout = _importlib_util.module_from_spec(_spec)
    _spec.loader.exec_module(_spyre_dma_layout)
    SpyreDmaKind = _spyre_dma_layout.SpyreDmaKind
    spyre_dma_kinds = _spyre_dma_layout.spyre_dma_kinds

USE_OLDFORMAT = os.getenv("USE_OLDFORMAT", None) is not None

# Tensor-entry key naming the torch-spyre upload a model weight goes through
# once the model is moved with ``.to("spyre")``: "indirect_access" for
# _dma_to_spyre_indirect_access, "dim_order_swapped" for
# _dma_to_spyre_dim_order_swapped. Absent for every other tensor.
DEVICE_OPTIONS_KEY = "device_options"


def _get_transformers_version():
    ver = os.getenv("TRANSFORMERS_VERSION", None)
    if ver:
        return ver
    try:
        import transformers

        return transformers.__version__
    except ImportError:
        return "main"


_TRANSFORMERS_VERSION = _get_transformers_version()
_TRANSFORMERS_PATH_RE = re.compile(r"[^\s]*site-packages/transformers/(.*?\.py):(\d+)")


def setup_logging():
    """Configure logging for TorchOpCollector.

    Reads ``TEST_GEN_LOGGING_LEVEL`` and ``LOGGING_METHOD`` from the environment
    (after loading ``.env``), attaches a single ``StreamHandler`` to the
    ``TorchOpCollector`` logger, and updates
    ``TorchOpCollector.log_function`` / ``TorchOpCollector.log_mthd`` so existing
    call sites pick up the chosen method. Idempotent: safe to call more than
    once.

    Must be called explicitly by the application entry point. Importing this
    module no longer configures any logger.
    """
    # Suppress warnings/errors from symbolic_shapes and recording
    logging.getLogger("torch.fx.experimental.symbolic_shapes").setLevel(
        logging.CRITICAL
    )
    logging.getLogger("torch.fx.experimental.recording").setLevel(logging.CRITICAL)

    load_dotenv()

    logger = logging.getLogger("TorchOpCollector")
    log_level_str = os.getenv("TEST_GEN_LOGGING_LEVEL", "DEBUG")
    log_level_int = logging.getLevelName(log_level_str)
    logger.setLevel(log_level_int)
    if not any(getattr(h, "_torchop_yaml", False) for h in logger.handlers):
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.DEBUG)
        ch._torchop_yaml = True  # type: ignore[attr-defined]
        logger.addHandler(ch)

    logger.debug(
        f"Current logging level: {logging.getLevelName(logger.getEffectiveLevel())}"
    )

    TorchOpCollector.log_function = {
        "PRINT": print,
        "LOGGER": logger.debug,
    }
    TorchOpCollector.log_mthd = os.getenv("LOGGING_METHOD", "PRINT")
    TorchOpCollector.logger = logger
    return logger


def require_cuda():
    """Abort early if no CUDA-enabled PyTorch build is available.

    The driver scripts run on an NVIDIA GPU; install a CUDA wheel of torch
    (e.g. ``pip install torch --index-url https://download.pytorch.org/whl/cu128``)
    before invoking them.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. The YAML generators require an NVIDIA GPU "
            "and a CUDA-enabled build of PyTorch. Install one with, e.g.: "
            "pip install --upgrade torch --index-url "
            "https://download.pytorch.org/whl/cu128"
        )
    if "," in os.getenv("CUDA_VISIBLE_DEVICES", ""):
        raise RuntimeError("CUDA_VISIBLE_DEVICES should specify only one card")


def _convert_transformers_path_to_url(comments):
    """Replace site-packages/transformers/path/to/file.py:LINE with a GitHub URL."""
    if "site-packages" not in comments:
        return comments

    def _replace(m):
        rel_path = m.group(1)
        lineno = m.group(2)
        url = (
            f"https://github.com/huggingface/transformers/blob/"
            f"v{_TRANSFORMERS_VERSION}/src/transformers/{rel_path}#L{lineno}"
        )
        if os.getenv("CHECK_URL_BY_REQUEST", None):
            try:
                req = urllib.request.Request(url, method="HEAD")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    if resp.status >= 400:
                        logging.getLogger("TorchOpCollector").warning(
                            f"URL returned HTTP {resp.status}: {url}"
                        )
            except urllib.error.HTTPError as e:
                logging.getLogger("TorchOpCollector").warning(
                    f"URL validation failed ({e.code}): {url}"
                )
            except Exception as e:
                logging.getLogger("TorchOpCollector").warning(
                    f"URL validation error ({e}): {url}"
                )
        return url

    return _TRANSFORMERS_PATH_RE.sub(_replace, comments)


class FlowList(list):
    pass


def repr_flow_seq(dumper, data):
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


yaml.add_representer(FlowList, repr_flow_seq)


# Upper bound for integer tensors with no index semantics. Any other limit comes
# from ``TorchOpCollector._compute_randintlimit`` and bounds an index tensor by
# the size of the indexed dim; such tensors are drawn with ``randperm`` instead of
# ``randint`` so their indices are distinct values in ``[0, limit)``. A
# permutation holds only ``limit`` distinct values, so a tensor with more
# elements than that falls back to ``randint``.
DEFAULT_RANDINT_LIMIT = 1000


def _numel(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


# Ops whose integer tensors keep ``randint`` under a non-default limit instead of
# switching to ``randperm``: histc's input models a value range, not indices, and
# scatter_add / scatter_reduce accumulate, so duplicate indices are well defined
# and worth exercising.
_RANDINT_ONLY_OPS = {"torch.histc", "torch.scatter_add", "torch.scatter_reduce"}


def _use_randperm(shape, dtype, randintlim, allow_randperm=True, randperm_dim=None):
    """Whether an integer tensor is drawn with ``randperm``.

    Without ``randperm_dim`` the whole tensor holds distinct values, so it needs
    ``numel <= randintlim``. With it, values are distinct only within each slice
    along ``randperm_dim``, so only ``shape[randperm_dim]`` must fit.
    """
    if not (
        allow_randperm and "int" in str(dtype) and randintlim != DEFAULT_RANDINT_LIMIT
    ):
        return False
    if randperm_dim is not None:
        return int(shape[randperm_dim]) <= randintlim
    return _numel(shape) <= randintlim


def sanitize_arg(
    arg,
    shape,
    dtype,
    randintlim=DEFAULT_RANDINT_LIMIT,
    stride=None,
    storage_offset=None,
    device=None,
    allow_randperm=True,
    randperm_dim=None,
):
    logging.getLogger("TorchOpCollector").debug(
        f"In sanitize_arg: {arg}, {shape}, {dtype}, {randintlim}, {stride}, {storage_offset}"
    )

    if isinstance(arg, torch.fx.node.Node):
        # Include stride and storage_offset in the representation for deduplication
        stride_str = f"_stride{stride}" if stride is not None else ""
        offset_str = f"_offset{storage_offset}" if storage_offset is not None else ""
        device_str = f", device={device}" if device is not None else ""

        if "float" in str(dtype):
            return f"torch.rand(torch.Size({shape}), dtype={dtype}{device_str}){stride_str}{offset_str}"
        elif randperm_dim is not None and _use_randperm(
            shape, dtype, randintlim, allow_randperm, randperm_dim
        ):
            # One permutation of [0, high) per slice along randperm_dim.
            perm_shape = list(shape)
            perm_shape[randperm_dim] = randintlim
            return f"torch.rand(torch.Size({perm_shape}){device_str}).argsort(dim={randperm_dim}).narrow({randperm_dim}, 0, {shape[randperm_dim]}).to({dtype}){stride_str}{offset_str}"
        elif _use_randperm(shape, dtype, randintlim, allow_randperm):
            return f"torch.randperm({randintlim}, dtype={dtype}{device_str})[:{_numel(shape)}].reshape(torch.Size({shape})){stride_str}{offset_str}"
        elif "int" in str(dtype):
            return f"torch.randint({randintlim}, torch.Size({shape}), dtype={dtype}{device_str}){stride_str}{offset_str}"
        elif "bool" in str(dtype):
            return f"torch.rand(torch.Size({shape}){device_str}) < 0.9{stride_str}{offset_str}"
        else:
            print(f"Unhandled dtype {dtype}")
            return str(arg)

    return str(arg)


# Op-name prefixes that never denote a tensor operation, so they get no test case.
# torch.cuda.* are host-side device queries (e.g. get_device_capability(), called
# from transformers' _can_use_grouped_mm) that return Python values, not tensors.
# torch.ops.spyre.*, torch_spyre._monkey_patch.* and torch._C._autograd.* come from
# torch-spyre's own device-copy / dtype plumbing, not from the model.
_SKIPPED_OP_PREFIXES = (
    "torch.cuda.",
    "torch.ops.spyre.",
    "torch_spyre._monkey_patch.",
    "torch._C._autograd.",
)

# ``_operator`` names that must not be spelled "torch." + name, because the
# trailing underscore in ``operator.and_`` / ``or_`` is only Python
# keyword-avoidance ("Same as a & b.") while in torch a trailing ``_`` means
# in-place. Emitting "torch.and_" for ``a & b`` therefore names the out-of-place
# capture like the in-place op, and torch-spyre's op registry implements it that
# way — an in-place write, which cannot express a capture whose operands
# broadcast. The real torch spellings keep ``_`` meaning in-place; the in-place
# halves exist only as Tensor methods, so they are spelled that way. See
# https://github.com/torch-spyre/hf-adapters/issues/546.
_OPERATOR_OP_NAMES = {
    "and_": "torch.bitwise_and",  # a & b
    "or_": "torch.bitwise_or",  # a | b
    "iand": "torch.Tensor.bitwise_and_",  # a &= b
    "ior": "torch.Tensor.bitwise_or_",  # a |= b
}

# Ops whose tensor inputs should use Xavier init when dtype/rank also qualify.
_XAVIER_OPS = {
    "torch.sum",
    "torch.conv2d",
    "torch.bmm",
    "torch.matmul",
    "torch._grouped_mm",
    "torch.nn.functional.linear",
    "torch.nn.functional.grouped_mm",
    "torch.nn.functional.scaled_dot_product_attention",
}
_XAVIER_DTYPES = {"torch.float16", "torch.float32", "torch.bfloat16"}


def _maybe_promote_init_to_xavier(op_name, yaml_inputs):
    """Flip ``init: rand`` to ``init: xavier`` on every tensor in ``yaml_inputs``
    when the parent ``op`` is matmul/linear, the tensor dtype is one of
    float16/float32/bfloat16, and the tensor shape has rank >= 2.
    Mutates the dicts in place."""
    if op_name not in _XAVIER_OPS:
        return

    def _maybe(t):
        if not isinstance(t, dict):
            return
        if t.get("init") != "rand":
            return
        if str(t.get("dtype")) not in _XAVIER_DTYPES:
            return
        shape = t.get("shape")
        if shape is None or len(shape) < 2:
            return
        t["init"] = "xavier"

    for inp in yaml_inputs or []:
        if not isinstance(inp, dict):
            continue
        if "tensor" in inp:
            _maybe(inp["tensor"])
        elif "tensor_list" in inp:
            for t in inp["tensor_list"] or []:
                _maybe(t)


# Grouped-GEMM group-boundary kwargs: (op, kwarg name) -> positional input whose
# leading dim gives the total row count that the offsets must end at.
_CUMSUM_OFFSETS_KWARGS = {
    ("torch._grouped_mm", "offs"): 0,
    ("torch.nn.functional.grouped_mm", "offs"): 0,
    ("torch.ops.transformers.grouped_mm_fallback", "offs"): 0,
}


def _maybe_promote_init_to_cumsum_offsets(op_name, kwarg_name, details, yaml_inputs):
    """Flip a grouped-GEMM ``offs`` tensor from the generic integer ``init: randint``
    to ``init: cumsum_offsets``.

    ``offs`` is not an arbitrary integer tensor: the kernel reads it as cumulative
    group boundaries, so it must be monotonic non-decreasing and end at the number
    of rows in ``mat_a`` (see transformers' ``grouped_mm_experts_forward``, which
    builds it as ``cumsum(histc(sort(expert_ids)))``). Random values corrupt the
    group boundaries, so record the constraint instead: ``init_args.total`` carries
    ``mat_a.size(0)``, taken from the already-formatted positional inputs.
    Mutates ``details`` in place.
    """
    arg_index = _CUMSUM_OFFSETS_KWARGS.get((op_name, kwarg_name))
    if arg_index is None or not isinstance(details, dict):
        return
    if "int" not in str(details.get("dtype")):
        return
    shape = details.get("shape")
    if shape is None or len(shape) != 1:
        return

    total = None
    if yaml_inputs and len(yaml_inputs) > arg_index:
        inp = yaml_inputs[arg_index]
        if isinstance(inp, dict) and isinstance(inp.get("tensor"), dict):
            mat_a_shape = inp["tensor"].get("shape")
            if mat_a_shape is not None and len(mat_a_shape) >= 1:
                total = int(mat_a_shape[0])
    if total is None:
        return

    details["init"] = "cumsum_offsets"
    details.pop("init_args", None)
    details["init_args"] = {"total": total}


def build_tensor_details(
    shape,
    stride,
    storage_offset,
    dtype,
    device,
    randintlim=DEFAULT_RANDINT_LIMIT,
    allow_randperm=True,
    randperm_dim=None,
):
    """Build the YAML tensor block (shape/stride/dtype/device/init) for a tensor
    described purely by its metadata."""
    tensor_details = {}
    tensor_details["shape"] = FlowList(shape)
    tensor_details["stride"] = FlowList(stride)
    tensor_details["storage_offset"] = storage_offset
    tensor_details["dtype"] = str(dtype)
    tensor_details["device"] = str(device)
    if "float" in str(dtype):
        tensor_details["init"] = "rand"
    elif _use_randperm(shape, dtype, randintlim, allow_randperm, randperm_dim):
        tensor_details["init"] = "randperm"
        # high: size of the indirectly accessed dim of the indexed tensor.
        # numel: total element count of this index tensor. The YAML reader draws
        # ``randperm(high)`` and slices/reshapes it to ``shape``.
        tensor_details["init_args"] = {"high": randintlim, "numel": _numel(shape)}
        if randperm_dim is not None:
            # dim: values are distinct per slice along this dim of the index
            # tensor (scatter). The reader draws an independent randperm(high)
            # for each slice and keeps its first shape[dim] values.
            tensor_details["init_args"]["dim"] = randperm_dim
    elif "int" in str(dtype):
        tensor_details["init"] = "randint"
        tensor_details["init_args"] = {"high": randintlim}
    elif "bool" in str(dtype):
        pass
    else:
        print(f"Unhandled dtype {dtype}")
        return {}

    return tensor_details


def format_tensor_details(
    arg,
    shape,
    stride,
    storage_offset,
    dtype,
    device,
    randintlim=DEFAULT_RANDINT_LIMIT,
    allow_randperm=True,
    randperm_dim=None,
):
    logging.getLogger("TorchOpCollector").debug(
        f"In format_tensor_details: {arg}, {shape}, {stride}, {storage_offset}, {dtype}, {device}, {randintlim}"
    )

    if isinstance(arg, torch.fx.node.Node):
        return build_tensor_details(
            shape,
            stride,
            storage_offset,
            dtype,
            device,
            randintlim,
            allow_randperm,
            randperm_dim,
        )


def add_test_case_yaml(
    node_name,
    target_name,
    inputs_list,
    kwmap,
    func_comments,
    logger=None,
    unnorm_args_script=True,
    old_format=True,
    **kwargs,
):
    """
    kwargs: a list of boolean variables round_up, to_float16_fromfp32, to_float16_frombf16_dim_redn, and const_arg whether the operator as found in the model includes arguments that need  padding to
    be a multiple of stick size, are FP32, exceed 3d, and are constants, respectively.
    """
    test_case_yaml: dict[str, Any] = {}
    if not old_format:
        op_name = "name"
        inputs = "sample_inputs_func"
        inputs_list = {"args": inputs_list}
        test_case_yaml = {
            op_name: target_name,
            inputs: inputs_list,
            "description": func_comments,
        }
    else:
        op_name = "op"
        inputs = "inputs"
        test_case_yaml = {
            "name": node_name,
            op_name: target_name,
            inputs: inputs_list,
            "description": func_comments,
        }

    if unnorm_args_script:
        markers = []
        if "round_up" in kwargs:
            if kwargs["round_up"]:
                markers.append("paddedtensor")
        if "to_float16_fromfp32" in kwargs:
            if kwargs["to_float16_fromfp32"]:
                markers.append("fp32operation")
        if "to_float16_frombf16" in kwargs:
            if kwargs["to_float16_frombf16"]:
                markers.append("bf16operation")
        if "dim_redn" in kwargs:
            if kwargs["dim_redn"]:
                markers.append("largedimtensor")
        if "const_arg" in kwargs:
            if kwargs["const_arg"]:
                markers.append("constant")
        if "tensors_cpu" in kwargs:
            if kwargs["tensors_cpu"]:
                markers.append("tensorsoncpu")
        if not old_format:
            markers.append(node_name)

        if len(markers) > 0:
            if not old_format:
                test_case_yaml["tags"] = markers
            else:
                if len(markers) == 1:
                    test_case_yaml["marks"] = markers[0]
                else:
                    test_case_yaml["marks"] = markers
    else:
        markers = []
        if "const_arg" in kwargs:
            if kwargs["const_arg"]:
                markers.append("constant")
        if "tensors_cpu" in kwargs:
            if kwargs["tensors_cpu"]:
                markers.append("tensorsoncpu")
        if not old_format:
            markers.append(node_name)

        if len(markers) > 0:
            if not old_format:
                test_case_yaml["tags"] = markers
            else:
                if len(markers) == 1:
                    test_case_yaml["marks"] = markers[0]
                else:
                    test_case_yaml["marks"] = markers

    if len(kwmap) > 0:
        if not old_format:
            test_case_yaml[inputs]["kwargs"] = kwmap
        else:
            test_case_yaml["kwmap"] = kwmap

    return test_case_yaml


def _format_parameters_header(batch=None, input_len=None, output_len=None):
    """Return the ``%%%`` comment block describing the run parameters, or ``""``.

    Written at the top of each generated YAML so a reader can tell which
    batch / sequence-length configuration the captured ops came from. Only the
    parameters that were actually supplied are listed; when all three are
    ``None`` there is nothing to describe and the block is omitted entirely.
    """
    params = [
        ("batch_size", batch),
        ("input_token_length", input_len),
        ("output_token_length", output_len),
    ]
    lines = [f"# {name} : {value}" for name, value in params if value is not None]
    if not lines:
        return ""
    return (
        "#%%% start parameters\n"
        "#parameters : {\n" + "\n".join(lines) + "\n"
        "#}\n"
        "#%%% end parameters\n"
    )


class YamlFmtDumper(yaml.Dumper):
    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, indentless=False)


BF16_RTOL_COMMENT = (
    "rtol 0.008 (> 2^-7 = 0.0078125, the max relative size of one bf16 step):\n"
    "device results, computed via DLFloat16, can differ from the CPU reference\n"
    "by one bf16 step."
)


def _insert_bf16_rtol_comment(text: str) -> str:
    """Insert ``BF16_RTOL_COMMENT`` above the ``rtol`` of each bfloat16 dtype entry.

    PyYAML cannot emit comments, so the dumped text is post-processed: for every
    ``- name: bfloat16`` list item, the ``rtol:`` key of its ``precision`` mapping
    gets the comment lines, indented to match the key.
    """
    lines = text.splitlines(keepends=True)
    out = []
    item_indent = None  # column of the "- " of the current bfloat16 item
    for line in lines:
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        if stripped.rstrip("\n") == "- name: bfloat16":
            item_indent = indent
        elif item_indent is not None:
            if stripped.strip() and (
                indent < item_indent
                or (indent == item_indent and stripped.startswith("- "))
            ):
                item_indent = None  # left the bfloat16 item
            elif stripped.startswith("rtol:"):
                pad = " " * indent
                out.extend(f"{pad}# {c}\n" for c in BF16_RTOL_COMMENT.splitlines())
                item_indent = None
        out.append(line)
    return "".join(out)


def _dump_yaml(config, f):
    """Dump *config* to stream *f* with the project's YAML style plus comments."""
    text = yaml.dump(
        config,
        Dumper=YamlFmtDumper,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
        explicit_start=False,
        indent=2,
        width=4096,
    )
    f.write(_insert_bf16_rtol_comment(text))


@dataclass
class _ArgResult:
    skip_this_node: bool = False
    tensors_cpu: bool = False
    const_arg: bool = False
    round_up: bool = False
    dim_redn: bool = False
    to_float16_fromfp32: bool = False
    to_float16_frombf16: bool = False
    arg_comments: str = ""
    san_arg: object = None
    san_arg_norm: object = None
    san_arg_comp: object = None
    yaml_input: dict[str, Any] = field(default_factory=dict)
    yaml_input_norm: dict[str, Any] = field(default_factory=dict)
    orig_shape: object = None
    shrunk_shape: object = None
    new_saved_shape: object = None


class TorchOpCollector:
    DEFAULT_YAML_DEFAULTS = {"dtype": "fp16", "seed": 123, "atol": 5e-3, "rtol": 5e-3}

    graph_id = 0
    op_seq_num = 0
    test_gen_ops: list[Any] = []
    test_gen_ops_set: set[Any] = set()
    test_case_count: dict[Any, Any] = {}
    op_param_map: dict[Any, Any] = {}
    test_cases_yaml: list[dict[str, Any]] = []
    test_cases_norm_yaml: list[dict[str, Any]] = []

    # Defaults; ``setup_logging()`` overwrites these once the application entry
    # point configures logging. The class-attribute interface is preserved so
    # that existing ``TorchOpCollector.log_function[TorchOpCollector.log_mthd]``
    # call sites keep working without modification.
    log_function = {
        "PRINT": print,
        "LOGGER": logging.getLogger("TorchOpCollector").debug,
    }
    log_mthd = "PRINT"
    logger = logging.getLogger("TorchOpCollector")

    # Set by __init__/__enter__ when a model is given: id(model tensor) -> kind,
    # for tensors that get a non-default Spyre layout.
    device_options_model: Any = None
    device_options_dtype: Any = None
    device_options_use_fp8_weights = False
    _device_options_by_tensor_id: dict[int, Any] = {}
    # Per compiled graph: placeholder node -> kind, from compile_fx's inputs.
    _device_options_by_node: dict[Any, Any] = {}

    @staticmethod
    def _device_options_value(node):
        """The ``device_options`` value for an op argument, or None for "other"."""
        kind = TorchOpCollector._device_options_by_node.get(node)
        return None if kind is None else kind.value

    @staticmethod
    def _map_graph_inputs_to_device_options(gm, example_inputs):
        """Map each placeholder holding a model weight to its upload kind.

        Dynamo lifts a module's parameters to graph inputs, and compile_fx
        receives the model's own Parameter objects as the matching example
        inputs, so a placeholder is matched to a model tensor by identity.
        """
        by_id = TorchOpCollector._device_options_by_tensor_id
        TorchOpCollector._device_options_by_node = {}
        if not by_id:
            return
        placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
        for node, value in zip(placeholders, example_inputs):
            kind = by_id.get(id(value)) if isinstance(value, torch.Tensor) else None
            if kind is not None:
                TorchOpCollector._device_options_by_node[node] = kind

    # ---- helpers for collect_torchops ----------------------------------------

    @staticmethod
    def _resolve_node_comments(comments):
        if comments is None:
            return None
        st_index = comments.find("site-packages")
        if st_index != -1:
            comments = comments[st_index:]
        return _convert_transformers_path_to_url(comments)

    _INDEX_INTLIMIT_OPS = [
        "torch.scatter",
        "torch.scatter_",
        "torch.scatter_add",
        "torch.scatter_reduce",
        "torch.index_add",
        "torch.index_add_",
        "torch.index_copy",
        "torch.index_copy_",
        "torch.index_reduce",
        "torch.index_select",
        "torch.select_scatter",
        # gather(input, dim, index): index values address input's dim ``dim``.
        "torch.gather",
    ]
    # embedding(input, weight): the index tensor comes first and addresses dim 0
    # of the table that follows it, so the table's shape is read ahead of time.
    _EMBEDDING_OPS = ["torch.nn.functional.embedding"]
    # index_put(input, indices, values): the k-th tensor of ``indices`` indexes
    # dim k of input.
    _INDEX_PUT_OPS = ["torch.index_put", "torch.index_put_"]
    # put(input, index, source): ``index`` addresses the flattened input.
    _PUT_OPS = ["torch.put", "torch.put_"]
    _SPECIAL_INTLIMIT_OPS = (
        _INDEX_INTLIMIT_OPS
        + _INDEX_PUT_OPS
        + _PUT_OPS
        + ["torch.getitem", "torch.setitem"]
    )

    # scatter(input, dim, index, src): ``index`` has input's rank, and only the
    # values within each slice along ``dim`` must be distinct. scatter_add and
    # scatter_reduce are left out: duplicate indices are well defined for them
    # (they accumulate), so their test cases keep exercising duplicates.
    _SCATTER_OPS = ["torch.scatter", "torch.scatter_"]

    @staticmethod
    def _randperm_dim(op_name, i, shape, san_args, node_kwargs=None):
        """Dim of the index tensor along which its values must be distinct, or
        None when the whole tensor is one permutation."""
        if op_name not in TorchOpCollector._SCATTER_OPS or i != 2:
            return None
        if not isinstance(shape, list) or len(shape) == 0:
            return None
        if len(san_args) > 1:
            dim = san_args[1]
        else:
            dim = (node_kwargs or {}).get("dim")
        if not isinstance(dim, int):
            return None
        return dim % len(shape)

    @staticmethod
    def _kwarg_arg_position(op_name, kwarg_name):
        """Positional index of an index-tensor kwarg, so a kwarg-passed index is
        bounded exactly like the same tensor passed positionally."""
        if kwarg_name != "index":
            return None
        if op_name in TorchOpCollector._INDEX_INTLIMIT_OPS:
            return (2 if op_name == "torch.select_scatter" else 1) + 1
        if op_name in TorchOpCollector._PUT_OPS:
            return 1
        return None

    @staticmethod
    def _compute_randintlimit(
        op_name, i, dtype, saved_shape, san_args, node_kwargs=None, tuple_index=None
    ):
        """Upper bound for integer input ``i`` of ``op_name``.

        ``tuple_index`` locates a tensor inside a tuple argument, or is None for
        a plain tensor argument. For ``index_put`` it is the position in
        ``indices``; for getitem/setitem it is the dim of the indexed tensor the
        tensor addresses (see ``_next_indexed_dim``).
        """
        # embedding(input, weight): input holds row ids of weight, whose shape
        # the caller passes as saved_shape (see _indexed_shape_ahead).
        if (
            op_name in TorchOpCollector._EMBEDDING_OPS
            and i == 0
            and "int" in str(dtype)
            and saved_shape
        ):
            limit = saved_shape[0]
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"randintlimit for {op_name}: {limit}"
            )
            return limit
        # histc(input, bins, min=0, max=M): draw the input from [0, M], the
        # histogram range (the expert ids 0..num_experts-1 for MoE routing).
        # randint's high is exclusive, hence M + 1.
        if (
            op_name == "torch.histc"
            and i == 0
            and node_kwargs
            and "min" in node_kwargs
            and "max" in node_kwargs
        ):
            assert node_kwargs["min"] == 0, (
                f"torch.histc expects min=0, got min={node_kwargs['min']}"
            )
            limit = int(node_kwargs["max"]) + 1
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"randintlimit for {op_name}: {limit}"
            )
            return limit
        if op_name not in TorchOpCollector._SPECIAL_INTLIMIT_OPS:
            return DEFAULT_RANDINT_LIMIT
        if i == 0:
            return DEFAULT_RANDINT_LIMIT
        # getitem/setitem: ``a[idx]`` / ``a[idx] = v`` index dim 0 of arg 0, so the
        # index tensor at i == 1 is bounded by saved_shape[0]. Guard on i to avoid
        # bounding setitem's value tensor (i == 2), which carries no index
        # semantics even when its dtype is integral.
        if op_name in TorchOpCollector._INDEX_PUT_OPS:
            if (
                i == 1
                and tuple_index is not None
                and "int" in str(dtype)
                and tuple_index < len(saved_shape)
            ):
                limit = saved_shape[tuple_index]
                TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                    f"randintlimit for {op_name}: {limit}"
                )
                return limit
            return DEFAULT_RANDINT_LIMIT
        if op_name in TorchOpCollector._PUT_OPS:
            if i == 1 and "int" in str(dtype) and saved_shape:
                limit = _numel(saved_shape)
                TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                    f"randintlimit for {op_name}: {limit}"
                )
                return limit
            return DEFAULT_RANDINT_LIMIT
        # A tensor inside a tuple index (``a[:, idx]``) is bounded by the dim it
        # addresses, which the caller works out from the elements before it.
        if op_name in ("torch.getitem", "torch.setitem"):
            if i == 1 and "int" in str(dtype) and saved_shape:
                dim = 0 if tuple_index is None else tuple_index
                if dim < len(saved_shape):
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"i: {i}, saved_shape: {saved_shape}, op_name: {op_name}, dtype: {dtype}, san_args: {san_args}, dim: {dim}"
                    )
                    return saved_shape[dim]
            return DEFAULT_RANDINT_LIMIT
        if op_name in TorchOpCollector._INDEX_INTLIMIT_OPS:
            dim_index = 2 if op_name == "torch.select_scatter" else 1
            # ``dim`` is positional unless it was passed as a kwarg.
            if len(san_args) > dim_index:
                dim = san_args[dim_index]
            else:
                dim = (node_kwargs or {}).get("dim")
            if (
                i == dim_index + 1
                and "int" in str(dtype)
                and dim is not None
                and saved_shape
            ):
                TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                    f"i: {i}, saved_shape: {saved_shape}, op_name: {op_name}, dtype: {dtype}, san_args: {san_args}"
                )
                limit = saved_shape[int(dim)]
                TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                    f"randintlimit for {op_name}: {limit}"
                )
                return limit
        return DEFAULT_RANDINT_LIMIT

    @staticmethod
    def _process_node_arg(
        arg, op_name, i, saved_shape, san_args, out_device, node_kwargs=None
    ):
        result = _ArgResult()
        op_name_arg, shape, stride, storage_offset, dtype, device, comments = (
            TorchOpCollector.get_node_shape(arg)
        )
        if out_device is not None and device is not None and "cpu" in device:
            result.tensors_cpu = True
        comments = TorchOpCollector._resolve_node_comments(comments)
        if comments is not None:
            result.arg_comments = "\n" + comments
        TorchOpCollector.log_function[TorchOpCollector.log_mthd](
            f"Arg COMMENTS: {comments}"
        )
        TorchOpCollector.log_function[TorchOpCollector.log_mthd](
            f"Arg #{i}: {op_name_arg}, {shape}, {stride}, {storage_offset}, {dtype}, {device}"
        )
        if op_name_arg is None:
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"Skipping arg {i} for {op_name} as the op_name of this arg is empty"
            )
            return result
        if shape is not None and isinstance(shape, str) and "symbolic" in shape:
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"Skipping {op_name} as one of its args has symbolic shape with free symbols"
            )
            result.skip_this_node = True
            return result

        # track saved_shape for scatter/index ops at i==0
        if op_name in TorchOpCollector._SPECIAL_INTLIMIT_OPS and i == 0:
            result.new_saved_shape = shape
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"Saving shape for scatter: {shape}"
            )

        randintlimit = TorchOpCollector._compute_randintlimit(
            op_name, i, dtype, saved_shape, san_args, node_kwargs
        )
        allow_randperm = op_name not in _RANDINT_ONLY_OPS
        randperm_dim = TorchOpCollector._randperm_dim(
            op_name, i, shape, san_args, node_kwargs
        )

        if dtype is not None and "scalar" in str(dtype):
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"adding {shape} for {arg} to san_args"
            )
            result.const_arg = True
            result.san_arg = shape
            result.san_arg_norm = shape
            result.san_arg_comp = shape
            result.yaml_input = {"value": shape}
            result.yaml_input_norm = {"value": shape}
        elif isinstance(shape, tuple) and isinstance(dtype, tuple):
            assert len(shape) == len(dtype)
            args_tuple = ()
            args_tuple_norm = ()
            tensor_list_input = []
            tensor_list_input_norm = []
            for idx in range(len(shape)):
                shrunk_shape, mod_dtype = TorchOpCollector.normalize_shape_type(
                    shape[idx], dtype[idx]
                )
                (
                    result.round_up,
                    result.dim_redn,
                    result.to_float16_fromfp32,
                    result.to_float16_frombf16,
                ) = TorchOpCollector.get_normalization_flags(
                    shape[idx], dtype[idx], shrunk_shape, mod_dtype
                )
                args_tuple = args_tuple + (
                    sanitize_arg(
                        arg,
                        shape[idx],
                        dtype[idx],
                        stride=stride[idx],
                        storage_offset=storage_offset[idx],
                        device=device[idx],
                    ),
                )
                args_tuple_norm = args_tuple_norm + (
                    sanitize_arg(
                        arg,
                        shrunk_shape,
                        mod_dtype,
                        stride=stride[idx],
                        storage_offset=storage_offset[idx],
                        device=device[idx],
                    ),
                )
                tensor = format_tensor_details(
                    arg,
                    shape[idx],
                    stride[idx],
                    storage_offset[idx],
                    dtype[idx],
                    device[idx],
                )
                tensor_list_input.append(tensor)
                tensor_norm = format_tensor_details(
                    arg,
                    shrunk_shape,
                    stride[idx],
                    storage_offset[idx],
                    mod_dtype,
                    device[idx],
                )
                tensor_list_input_norm.append(tensor_norm)
            result.san_arg = args_tuple
            result.san_arg_comp = args_tuple
            result.yaml_input = {"tensor_list": tensor_list_input}
            if op_name in ["torch.getitem"]:
                result.san_arg_norm = args_tuple_norm[len(args_tuple_norm) - 3 :]
                result.yaml_input_norm = {
                    "tensor_list": tensor_list_input_norm[len(args_tuple_norm) - 3 :]
                }
            else:
                result.san_arg_norm = args_tuple_norm
                result.yaml_input_norm = {"tensor_list": tensor_list_input_norm}
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"Tuple of san_args: {result.san_arg_norm}"
            )
        elif shape is None and dtype is None:
            result.skip_this_node = True
        else:
            assert isinstance(shape, list)
            this_san_arg = sanitize_arg(
                arg,
                shape,
                dtype,
                randintlimit,
                stride=stride,
                storage_offset=storage_offset,
                device=device,
                allow_randperm=allow_randperm,
                randperm_dim=randperm_dim,
            )
            tensor = format_tensor_details(
                arg,
                shape,
                stride,
                storage_offset,
                dtype,
                device,
                randintlimit,
                allow_randperm,
                randperm_dim,
            )
            shrunk_shape, mod_dtype = TorchOpCollector.normalize_shape_type(
                shape, dtype
            )
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"After normalization: {shape}, {dtype}, {shrunk_shape}, {mod_dtype}"
            )
            (
                result.round_up,
                result.dim_redn,
                result.to_float16_fromfp32,
                result.to_float16_frombf16,
            ) = TorchOpCollector.get_normalization_flags(
                shape, dtype, shrunk_shape, mod_dtype
            )
            result.san_arg = this_san_arg
            result.san_arg_comp = this_san_arg
            result.san_arg_norm = sanitize_arg(
                arg,
                shrunk_shape,
                mod_dtype,
                randintlimit,
                stride=stride,
                storage_offset=storage_offset,
                device=device,
                allow_randperm=allow_randperm,
                randperm_dim=randperm_dim,
            )
            tensor_norm = format_tensor_details(
                arg,
                shrunk_shape,
                stride,
                storage_offset,
                mod_dtype,
                device,
                randintlimit,
                allow_randperm,
                randperm_dim,
            )
            device_options = TorchOpCollector._device_options_value(arg)
            if device_options is not None:
                for details in (tensor, tensor_norm):
                    if details:
                        details[DEVICE_OPTIONS_KEY] = device_options
                # Part of the dedup key: the same shape read from a weight in
                # another layout is a different test case.
                result.san_arg = result.san_arg_comp = (
                    f"{this_san_arg}_{DEVICE_OPTIONS_KEY}{device_options}"
                )
                result.san_arg_norm = (
                    f"{result.san_arg_norm}_{DEVICE_OPTIONS_KEY}{device_options}"
                )
            result.yaml_input = {"tensor": tensor}
            result.yaml_input_norm = {"tensor": tensor_norm}
            result.orig_shape = shape
            result.shrunk_shape = shrunk_shape
        return result

    @staticmethod
    def _is_static_index_item(item):
        """An index item with no tensor or symbolic part: an int, None, ... or a
        slice whose bounds are ints or None."""
        if isinstance(item, slice):
            return all(
                bound is None or isinstance(bound, int)
                for bound in (item.start, item.stop, item.step)
            )
        return item is None or item is Ellipsis or isinstance(item, int)

    @staticmethod
    def _as_static_index(arg):
        """Return ``arg`` if it is an index that only a ``py:`` entry can carry
        (a slice, or a tuple holding a slice, None or ...), else None.

        Tuples of ints only (``(0, 1)``) are left to the generic path."""
        if isinstance(arg, slice):
            return arg if TorchOpCollector._is_static_index_item(arg) else None
        if not isinstance(arg, tuple) or len(arg) == 0:
            return None
        if all(isinstance(item, int) for item in arg):
            return None
        if all(TorchOpCollector._is_static_index_item(item) for item in arg):
            return arg
        return None

    @staticmethod
    def _next_indexed_dim(indexed_dim, item, item_shape=None, item_dtype=None):
        """Dim of the indexed tensor addressed by the subscript element after
        ``item``, given that ``item`` addresses ``indexed_dim``.

        An int, slice or integer tensor consumes one dim, a bool mask consumes
        as many dims as it has, and None (newaxis) consumes none. After an
        Ellipsis the dim depends on the elements to its right, so it is None.
        """
        if indexed_dim is None or item is Ellipsis:
            return None
        if item is None:
            return indexed_dim
        if "bool" in str(item_dtype) and isinstance(item_shape, list):
            return indexed_dim + len(item_shape)
        return indexed_dim + 1

    @staticmethod
    def _indexed_shape_ahead(op_name, node):
        """Shape of the tensor an op's leading index tensor addresses, when that
        tensor comes later in the argument list (``F.embedding(input, weight)``).

        The argument loop otherwise learns the indexed shape from arg 0, which
        for these ops is the index itself.
        """
        if op_name not in TorchOpCollector._EMBEDDING_OPS:
            return []
        weight = node.args[1] if len(node.args) > 1 else node.kwargs.get("weight")
        if not isinstance(weight, torch.fx.Node):
            return []
        shape = TorchOpCollector.get_node_shape(weight)[1]
        return shape if isinstance(shape, list) else []

    @staticmethod
    def _process_scalar_arg(arg, op_name, i=None, saved_shape=None):
        result = _ArgResult()
        result.const_arg = True
        # Record an index such as ``key[:, h]`` -> ``(slice(None, None, None), h)``
        # whole. The per-item loop below keeps only the ints, which turned it into
        # ``(h,)`` and replayed ``key[h]`` (torch-spyre#6326).
        index = TorchOpCollector._as_static_index(arg)
        if index is not None:
            result.san_arg = index
            result.san_arg_norm = index
            result.san_arg_comp = index
            result.yaml_input = {"py": str(index)}
            result.yaml_input_norm = {"py": str(index)}
            return result
        input_type_str = "value"
        str_arg = arg
        if arg is not None and (
            isinstance(arg, torch.device)
            or isinstance(arg, tuple)
            or isinstance(arg, slice)
        ):
            str_arg = str(arg)
        tensor_list_input = []
        tensor_list_input_norm = []
        arg_list = []
        tuple_input = ()
        is_subscript = op_name in ("torch.getitem", "torch.setitem")
        # Dim of the indexed tensor the current element of a subscript tuple
        # addresses, or None once it cannot be told (after an Ellipsis).
        indexed_dim = 0
        if isinstance(arg, tuple):
            for tuple_index, t_arg in enumerate(arg):
                TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                    f"Tuple member: {t_arg}, type: {type(t_arg)}"
                )
                this_dim = indexed_dim
                dtypel = shapel = None
                if isinstance(t_arg, slice):
                    input_type_str = "py"
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"Params of slice: {t_arg.start}:{type(t_arg.start)}, {t_arg.step}:{type(t_arg.step)}, {t_arg.stop}:{type(t_arg.stop)}"
                    )
                    if (
                        TorchOpCollector.is_symbolic_list(t_arg.start)
                        or TorchOpCollector.is_symbolic_list(t_arg.step)
                        or TorchOpCollector.is_symbolic_list(t_arg.stop)
                    ):
                        result.skip_this_node = True
                elif isinstance(t_arg, int):
                    tuple_input = tuple_input + (t_arg,)
                if isinstance(t_arg, torch.fx.node.Node):
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"Node opcode: {t_arg.op} Target type: {type(t_arg.target)} {t_arg.name}, {t_arg.args}"
                    )
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        "Node element of tuple"
                    )
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"Node opcode: {t_arg.op} Target type: {type(t_arg.target)} {t_arg.name}, {t_arg.args}"
                    )
                    if TorchOpCollector.is_symbolic_list(t_arg):
                        result.skip_this_node = True
                    (
                        opel,
                        shapel,
                        stridel,
                        storage_offsetl,
                        dtypel,
                        devicel,
                        comments,
                    ) = TorchOpCollector.get_node_shape(t_arg)
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"Node tuple member details: {opel}, {shapel}, {dtypel}"
                    )
                    skip_this_node2, skip_arg_and_continue, is_scalar, is_list = (
                        TorchOpCollector.preprocess_node_contents(opel, shapel, dtypel)
                    )
                    if skip_this_node2:
                        result.skip_this_node = True
                        break
                    if devicel is not None and "cpu" in devicel:
                        result.tensors_cpu = True
                    if is_scalar:
                        tuple_input = tuple_input + (shapel,)
                    elif is_list:
                        if is_subscript and this_dim is None:
                            randintlimit = DEFAULT_RANDINT_LIMIT
                        else:
                            randintlimit = TorchOpCollector._compute_randintlimit(
                                op_name,
                                i,
                                dtypel,
                                saved_shape or [],
                                [],
                                tuple_index=this_dim if is_subscript else tuple_index,
                            )
                        arg_list.append(
                            sanitize_arg(
                                t_arg,
                                shapel,
                                dtypel,
                                randintlimit,
                                stride=stridel,
                                storage_offset=storage_offsetl,
                                device=devicel,
                            )
                        )
                        tensor_details = format_tensor_details(
                            t_arg,
                            shapel,
                            stridel,
                            storage_offsetl,
                            dtypel,
                            devicel,
                            randintlimit,
                        )
                        tensor_list_input.append(tensor_details)
                        shrunk_shape, mod_dtype = TorchOpCollector.normalize_shape_type(
                            shapel, dtypel
                        )
                        tensor_details_norm = format_tensor_details(
                            t_arg,
                            shrunk_shape,
                            stridel,
                            storage_offsetl,
                            mod_dtype,
                            devicel,
                            randintlimit,
                        )
                        tensor_list_input_norm.append(tensor_details_norm)
                        TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                            f"After normalization: {shapel}, {dtypel}, {shrunk_shape}, {mod_dtype}"
                        )
                        (
                            result.round_up,
                            result.dim_redn,
                            result.to_float16_fromfp32,
                            result.to_float16_frombf16,
                        ) = TorchOpCollector.get_normalization_flags(
                            shapel, dtypel, shrunk_shape, mod_dtype
                        )
                    if comments is not None:
                        result.arg_comments += "\n" + comments
                indexed_dim = TorchOpCollector._next_indexed_dim(
                    this_dim, t_arg, shapel, dtypel
                )
        if len(tensor_list_input) > 0:
            result.san_arg = arg_list
            result.san_arg_norm = arg_list
            result.san_arg_comp = arg_list
            if len(tensor_list_input) > 1 or op_name == "torch.cat":
                result.yaml_input = {"tensor_list": tensor_list_input}
                result.yaml_input_norm = {"tensor_list": tensor_list_input_norm}
            else:
                result.yaml_input = {"tensor": tensor_list_input[0]}
                result.yaml_input_norm = {"tensor": tensor_list_input_norm[0]}
        elif len(tuple_input) > 0:
            result.san_arg = tuple_input
            result.san_arg_norm = tuple_input
            result.san_arg_comp = tuple_input
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"tuple_input: {tuple_input}"
            )
            result.yaml_input = {input_type_str: str(tuple_input)}
            result.yaml_input_norm = {input_type_str: str(tuple_input)}
        else:
            result.san_arg = str_arg
            result.san_arg_norm = str_arg
            result.san_arg_comp = type(arg)
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"str_arg: {str_arg}"
            )
            # Convert torch.dtype objects to strings for YAML serialization
            yaml_value = str(str_arg) if isinstance(arg, torch.dtype) else str_arg
            result.yaml_input = {input_type_str: yaml_value}
            result.yaml_input_norm = {input_type_str: yaml_value}
        return result

    @staticmethod
    def _process_list_arg(arg, op_name):
        result = _ArgResult()
        TorchOpCollector.log_function[TorchOpCollector.log_mthd](
            f"Immutable list arg: {arg}"
        )
        are_all_ints = True
        arg_list = []
        tensor_list_input = []
        tensor_list_input_norm = []
        for el in arg:
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"element {el} is of type {type(el)}"
            )
            if isinstance(el, (int, float)):
                arg_list.append(el)
            else:
                if isinstance(el, torch.fx.node.Node):
                    (
                        opel,
                        shapel,
                        stridel,
                        storage_offsetl,
                        dtypel,
                        devicel,
                        comments,
                    ) = TorchOpCollector.get_node_shape(el)
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"Node list member details: {opel}, {shapel}, {dtypel}, {devicel}"
                    )
                    skip_this_node2, skip_arg_and_continue, is_scalar, is_list = (
                        TorchOpCollector.preprocess_node_contents(opel, shapel, dtypel)
                    )
                    if is_scalar:
                        arg_list.append(shapel)
                        continue
                    are_all_ints = False
                    if skip_this_node2:
                        result.skip_this_node = True
                    if skip_arg_and_continue:
                        continue
                    if devicel is not None and "cpu" in devicel:
                        result.tensors_cpu = True
                    if is_list:
                        arg_list.append(
                            sanitize_arg(
                                el,
                                shapel,
                                dtypel,
                                stride=stridel,
                                storage_offset=storage_offsetl,
                                device=devicel,
                            )
                        )
                        tensor_details = format_tensor_details(
                            el, shapel, stridel, storage_offsetl, dtypel, devicel
                        )
                        tensor_list_input.append(tensor_details)
                        shrunk_shape, mod_dtype = TorchOpCollector.normalize_shape_type(
                            shapel, dtypel
                        )
                        tensor_details_norm = format_tensor_details(
                            el,
                            shrunk_shape,
                            stridel,
                            storage_offsetl,
                            mod_dtype,
                            devicel,
                        )
                        tensor_list_input_norm.append(tensor_details_norm)
                        TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                            f"After normalization: {shapel}, {dtypel}, {shrunk_shape}, {mod_dtype}, {devicel}"
                        )
                        (
                            result.round_up,
                            result.dim_redn,
                            result.to_float16_fromfp32,
                            result.to_float16_frombf16,
                        ) = TorchOpCollector.get_normalization_flags(
                            shapel, dtypel, shrunk_shape, mod_dtype
                        )
                        if comments is not None:
                            result.arg_comments += "\n" + comments
                else:
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"Elements of immutable list neither numeric nor node: type: {type(el)}"
                    )
        if are_all_ints:
            TorchOpCollector.log_function[TorchOpCollector.log_mthd]("Numeric list arg")
            result.san_arg = arg_list
            result.san_arg_norm = arg_list
            result.san_arg_comp = arg_list
            result.yaml_input = {"value": FlowList(arg_list)}
            result.yaml_input_norm = {"value": FlowList(arg_list)}
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"yaml_inputs: {result.yaml_input}, {result.yaml_input_norm}"
            )
        elif not result.skip_this_node and len(tensor_list_input) > 0:
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"List of non-numeric arguments: {arg_list}"
            )
            result.san_arg = arg_list
            result.san_arg_norm = arg_list
            result.san_arg_comp = arg_list
            keyword = "tensor"
            if len(tensor_list_input) > 1 or op_name == "torch.cat":
                keyword = "tensor_list"
            else:
                tensor_list_input = tensor_list_input[0]
            result.yaml_input = {keyword: tensor_list_input}
            result.yaml_input_norm = {keyword: tensor_list_input_norm}
        return result

    @staticmethod
    def _pack_reshape_args(
        op_name,
        san_args,
        san_args_norm,
        yaml_inputs,
        yaml_inputs_norm,
        dim_redn,
        round_up,
        orig_shape,
        shrunk_shape,
    ):
        if op_name not in ["torch.reshape", "torch.view", "torch.permute"]:
            return san_args, san_args_norm, yaml_inputs, yaml_inputs_norm
        if len(san_args) <= 1:
            return san_args, san_args_norm, yaml_inputs, yaml_inputs_norm
        TorchOpCollector.log_function[TorchOpCollector.log_mthd](
            f"Converting scalar args {san_args} to tuple for {op_name}"
        )
        # The shape/dims may arrive either as varargs -- reshape(t, 1, 24, 2816) --
        # or as a single sequence -- reshape(t, (1, 24, 2816)). Flatten both to a
        # plain list of dims before indexing.
        dims = []
        for arg in san_args[1:]:
            if isinstance(arg, (tuple, list, torch.Size)):
                dims.extend(arg)
            else:
                dims.append(arg)
        start_index_norm = 0
        if dim_redn:
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"Dim reduction: {orig_shape}, {shrunk_shape}, {start_index_norm}"
            )
            dims_removed = len(orig_shape) - len(shrunk_shape)
            start_index_norm = max(dims_removed, 0)
        val_tuple = tuple(int(ii) for ii in dims)
        val_tuple_norm = tuple(int(ii) for ii in dims[start_index_norm:])
        if op_name == "torch.reshape":
            if round_up:
                TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                    f"Round up changes: {val_tuple}, {val_tuple_norm}, {orig_shape}"
                )
            if -1 not in val_tuple_norm:
                tot_elems = math.prod(el for el in shrunk_shape)
                reshaped_elems = math.prod(el for el in val_tuple_norm)
                TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                    f"Adjusting total elem count: {tot_elems} {reshaped_elems}"
                )
                if reshaped_elems < tot_elems:
                    val_tuple_norm = tuple(
                        (
                            int(val_tuple_norm[ii])
                            if ii > 0
                            else int(val_tuple_norm[0] * tot_elems / reshaped_elems)
                        )
                        for ii in range(len(val_tuple_norm))
                    )
        elif op_name == "torch.permute":
            val_tuple_pos = tuple(
                i if i >= 0 else i + len(orig_shape) for i in val_tuple
            )
            is_val_tuple_neg = tuple(0 if i >= 0 else 1 for i in val_tuple)
            val_tuple_norm = tuple(
                (
                    val_tuple_pos[i] - len(shrunk_shape)
                    if is_val_tuple_neg[i]
                    else val_tuple_pos[i]
                )
                for i in range(len(val_tuple_pos))
                if val_tuple_pos[i] < len(shrunk_shape)
            )
        yaml_inputs = [yaml_inputs[0], {"value": str(val_tuple)}]
        yaml_inputs_norm = [yaml_inputs_norm[0], {"value": str(val_tuple_norm)}]
        san_args = [san_args[0], val_tuple]
        san_args_norm = [san_args[0], val_tuple_norm]
        return san_args, san_args_norm, yaml_inputs, yaml_inputs_norm

    @staticmethod
    def _emit_test_case(
        op_name,
        yaml_inputs,
        yaml_inputs_norm,
        kwmap,
        node_kwargs,
        node_comments,
        san_args_comp,
        round_up,
        to_float16_fromfp32,
        to_float16_frombf16,
        dim_redn,
        const_arg,
        tensors_cpu,
    ):
        if len(yaml_inputs) == 0:
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                "Skipping operator since no valid input has been detected"
            )
            return
        if (
            op_name in TorchOpCollector.op_param_map
            and san_args_comp in TorchOpCollector.op_param_map[op_name]
        ):
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"Args already handled for {op_name}"
            )
            return
        TorchOpCollector.log_function[TorchOpCollector.log_mthd](
            f"Arguments seen for first time for {op_name}. Adding a new test case"
        )
        op_name_with_seqno = (
            op_name
            + "."
            + (
                str(TorchOpCollector.test_case_count[op_name] + 1)
                if op_name in TorchOpCollector.test_case_count
                else "1"
            )
        )
        TorchOpCollector.log_function[TorchOpCollector.log_mthd](
            f"Test case name: {op_name_with_seqno}"
        )
        _maybe_promote_init_to_xavier(op_name, yaml_inputs)
        _maybe_promote_init_to_xavier(op_name, yaml_inputs_norm)
        tc_yaml = add_test_case_yaml(
            op_name_with_seqno,
            op_name,
            yaml_inputs,
            kwmap,
            node_comments,
            TorchOpCollector.logger,
            True,
            old_format=USE_OLDFORMAT,
            round_up=round_up,
            to_float16_fromfp32=to_float16_fromfp32,
            to_float16_frombf16=to_float16_frombf16,
            dim_redn=dim_redn,
            const_arg=const_arg,
            tensors_cpu=tensors_cpu,
        )
        TorchOpCollector.test_cases_yaml.append(tc_yaml)
        if node_kwargs:
            for k, v in node_kwargs.items():
                if k == "dtype":
                    if "bfloat16" in str(v):
                        to_float16_frombf16 = True
                    elif "float32" in str(v):
                        to_float16_fromfp32 = True
        if (
            round_up
            or to_float16_fromfp32
            or to_float16_frombf16
            or dim_redn
            or const_arg
            or tensors_cpu
        ):
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                "Creating round_up version of the yaml"
            )
            # Shallow copy: only scalar entries ("dtype"/"fill_value") are
            # rewritten below, and a deep copy would recurse into non-copyable
            # values such as FakeTensors reachable from fx Nodes.
            kwmap_norm = copy.copy(kwmap)
            if (
                len(kwmap_norm) > 0
                and "dtype" in kwmap_norm
                and (to_float16_fromfp32 or to_float16_frombf16)
            ):
                kwmap_norm["dtype"] = str(torch.float16)
                if "fill_value" in kwmap_norm:
                    fill_val = kwmap_norm["fill_value"]
                    if isinstance(fill_val, (int, float)):
                        FLOAT16_MAX = torch.finfo(torch.float16).max
                        FLOAT16_MIN = torch.finfo(torch.float16).min
                        if fill_val > FLOAT16_MAX:
                            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                                f"Capping fill_value from {fill_val} to {FLOAT16_MAX} for float16 compatibility"
                            )
                            kwmap_norm["fill_value"] = FLOAT16_MAX
                        elif fill_val < FLOAT16_MIN:
                            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                                f"Capping fill_value from {fill_val} to {FLOAT16_MIN} for float16 compatibility"
                            )
                            kwmap_norm["fill_value"] = FLOAT16_MIN
            tc_yaml = add_test_case_yaml(
                op_name_with_seqno + "_spyre",
                op_name,
                yaml_inputs_norm,
                kwmap_norm,
                node_comments,
                TorchOpCollector.logger,
                False,
                old_format=USE_OLDFORMAT,
                round_up=round_up,
                to_float16_fromfp32=to_float16_fromfp32,
                to_float16_frombf16=to_float16_frombf16,
                dim_redn=dim_redn,
                const_arg=const_arg,
                tensors_cpu=tensors_cpu,
            )
        TorchOpCollector.test_cases_norm_yaml.append(tc_yaml)
        if tc_yaml != {}:
            TorchOpCollector.op_seq_num += 1
            TorchOpCollector.test_gen_ops_set.add(op_name)
            if op_name in TorchOpCollector.test_case_count:
                TorchOpCollector.test_case_count[op_name] += 1
                TorchOpCollector.op_param_map[op_name].append(san_args_comp)
            else:
                TorchOpCollector.test_case_count[op_name] = 1
                TorchOpCollector.op_param_map[op_name] = [san_args_comp]

    # ---- main collector (coordinator) ----------------------------------------

    @staticmethod
    def collect_torchops(gm, ops_set, print_output):
        output_list = [""]
        TorchOpCollector.log_function[TorchOpCollector.log_mthd](
            f"New Graph: graph {TorchOpCollector.graph_id}"
        )
        TorchOpCollector.log_function[TorchOpCollector.log_mthd](
            f"New Graph: graph {TorchOpCollector.graph_id}"
        )
        for node in gm.graph.nodes:
            if str(node.op) != "call_function" and str(node.op) != "call_method":
                continue
            skip_this_node = False
            round_up = to_float16_fromfp32 = to_float16_frombf16 = dim_redn = (
                const_arg
            ) = tensors_cpu = False
            orig_shape = shrunk_shape = None
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"Start processing new node of graph {TorchOpCollector.graph_id}"
            )
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"op: {node.op} node.name: {node.name}"
            )

            (
                op_name,
                out_shape,
                out_stride,
                out_storage_offset,
                out_dtype,
                out_device,
                comments,
            ) = TorchOpCollector.get_node_shape(node)
            if out_device is not None and "cpu" in out_device:
                tensors_cpu = True
            node_comments = TorchOpCollector._resolve_node_comments(comments) or ""

            if (op_name is None) or (
                out_shape is not None
                and isinstance(out_shape, str)
                and "symbolic" in out_shape
            ):
                if op_name is not None:
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"Skipping op {op_name} as its shape contains unbound symbolic elements"
                    )
                continue
            if op_name.startswith(_SKIPPED_OP_PREFIXES):
                TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                    f"Skipping op {op_name} as it is not a tensor operation"
                )
                continue
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"MAIN OP DETAILS: {op_name}, {out_shape}, {out_stride}, {out_storage_offset}, {out_dtype}, {out_device}"
            )
            output_list.append(f"{node.op} {op_name}")
            ops_set.add(op_name)

            san_args = []
            san_args_norm = []
            san_args_comp = []
            yaml_inputs = []
            yaml_inputs_norm = []
            arg_comments = ""

            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"node.args: {node.args}"
            )
            saved_shape = TorchOpCollector._indexed_shape_ahead(op_name, node)
            for i, arg in enumerate(node.args):
                TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                    f"Arg #{i}: {node.args[i]}, {arg} arg type: {type(arg)}"
                )
                if isinstance(arg, torch.fx.Node):
                    result = TorchOpCollector._process_node_arg(
                        arg,
                        op_name,
                        i,
                        saved_shape,
                        san_args,
                        out_device,
                        node.kwargs,
                    )
                    if result.san_arg is not None and not result.skip_this_node:
                        output_list.append(
                            f"  arg[{i}] (Node: {arg.name}) -> shape: {result.san_arg} {arg.name}"
                        )
                elif not isinstance(arg, torch.fx.immutable_collections.immutable_list):
                    assert not isinstance(arg, torch.Tensor)
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"Scalar arg: {arg}, type: {type(arg)}"
                    )
                    output_list.append(f"  arg[{i}] (value) -> {arg}")
                    result = TorchOpCollector._process_scalar_arg(
                        arg, op_name, i, saved_shape
                    )
                else:
                    result = TorchOpCollector._process_list_arg(arg, op_name)

                if result.skip_this_node:
                    skip_this_node = True
                    break
                if result.tensors_cpu:
                    tensors_cpu = True
                if result.const_arg:
                    const_arg = True
                if result.round_up:
                    round_up = True
                if result.dim_redn:
                    dim_redn = True
                if result.to_float16_fromfp32:
                    to_float16_fromfp32 = True
                if result.to_float16_frombf16:
                    to_float16_frombf16 = True
                if result.arg_comments:
                    arg_comments += result.arg_comments
                if result.new_saved_shape is not None:
                    saved_shape = result.new_saved_shape
                if result.orig_shape is not None:
                    orig_shape = result.orig_shape
                if result.shrunk_shape is not None:
                    shrunk_shape = result.shrunk_shape
                if result.san_arg is not None:
                    san_args.append(result.san_arg)
                if result.san_arg_norm is not None:
                    san_args_norm.append(result.san_arg_norm)
                if result.san_arg_comp is not None:
                    san_args_comp.append(result.san_arg_comp)
                if result.yaml_input is not None:
                    yaml_inputs.append(result.yaml_input)
                if result.yaml_input_norm is not None:
                    yaml_inputs_norm.append(result.yaml_input_norm)

            if skip_this_node:
                continue

            san_args, san_args_norm, yaml_inputs, yaml_inputs_norm = (
                TorchOpCollector._pack_reshape_args(
                    op_name,
                    san_args,
                    san_args_norm,
                    yaml_inputs,
                    yaml_inputs_norm,
                    dim_redn,
                    round_up,
                    orig_shape,
                    shrunk_shape,
                )
            )

            kwmap = {}
            if node.kwargs:
                san_args_comp.append(node.kwargs)
                output_list.append("  kwargs:")
                for k, v in node.kwargs.items():
                    output_list.append(f"    {k}: {v}")
                    if "attn_mask" not in k:
                        kwmap[k] = v
                        if isinstance(v, torch.dtype) or k == "device" or v is None:
                            kwmap[k] = str(v)
                        elif isinstance(v, torch.fx.Node):
                            # e.g. torch._grouped_mm(..., offs=<Node 'offsets'>).
                            # Record the tensor's shape/dtype instead of the
                            # producing variable's name: an fx Node carries a
                            # FakeTensor in node.meta, which is neither
                            # YAML-serializable nor deep-copyable (data_ptr() raises).
                            randintlimit = DEFAULT_RANDINT_LIMIT
                            randperm_dim = None
                            position = TorchOpCollector._kwarg_arg_position(op_name, k)
                            if position is not None:
                                kw_shape, _, _, kw_dtype, _ = (
                                    TorchOpCollector._extract_meta_info(
                                        TorchOpCollector._node_meta_val(v)
                                    )
                                )
                                randintlimit = TorchOpCollector._compute_randintlimit(
                                    op_name,
                                    position,
                                    kw_dtype,
                                    saved_shape,
                                    san_args,
                                    node.kwargs,
                                )
                                randperm_dim = TorchOpCollector._randperm_dim(
                                    op_name, position, kw_shape, san_args, node.kwargs
                                )
                            details = TorchOpCollector._tensor_kwarg_details(
                                v,
                                randintlimit,
                                randperm_dim,
                                allow_randperm=op_name not in _RANDINT_ONLY_OPS,
                            )
                            _maybe_promote_init_to_cumsum_offsets(
                                op_name, k, details, yaml_inputs
                            )
                            device_options = TorchOpCollector._device_options_value(v)
                            if device_options is not None and details:
                                details[DEVICE_OPTIONS_KEY] = device_options
                            # Nest under "tensor" so a tensor-valued kwarg is
                            # described exactly like a positional tensor input.
                            kwmap[k] = (
                                {"tensor": details} if details is not None else str(v)
                            )
                        elif isinstance(v, torch.Tensor):
                            # A constant tensor baked into the graph: describe it
                            # the same way, so kwmap never holds a live tensor.
                            details = TorchOpCollector._tensor_details_from_meta(v)
                            kwmap[k] = (
                                {"tensor": details} if details is not None else str(v)
                            )

            output_list.append(
                f"  output shape: {out_shape}, {out_stride}, {out_storage_offset}, {out_dtype}, {out_device} @ {node.name}"
            )
            output_list.append("")
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"san_args: {san_args} san_args_comp: {san_args_comp}"
            )

            TorchOpCollector._emit_test_case(
                op_name,
                yaml_inputs,
                yaml_inputs_norm,
                kwmap,
                node.kwargs,
                node_comments,
                san_args_comp,
                round_up,
                to_float16_fromfp32,
                to_float16_frombf16,
                dim_redn,
                const_arg,
                tensors_cpu,
            )

        output: str = "\n".join(output_list)
        if print_output:
            print(output)
        TorchOpCollector.graph_id = TorchOpCollector.graph_id + 1
        return output

    orig_compile_fx = None
    ops_set: set[Any] = set()
    print_output = False
    print_graph_module = False
    graph_module_idx = 0

    @staticmethod
    def _extract_stacktrace_comments(node):
        stacktrace = (
            torch.fx.graph._parse_stack_trace(node.stack_trace)
            if node.stack_trace is not None
            else None
        )
        comments = ""
        if stacktrace is not None:
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"STACK TRACE: {stacktrace.file} SUMMARY STR: {stacktrace.get_summary_str()} CODE: {stacktrace.code}"
            )
            comments = stacktrace.get_summary_str()
            if comments is not None:
                comm_idx = comments.find("File: ")
                if comm_idx > 0:
                    comments = comments[comm_idx:-2]
        return comments, stacktrace

    @staticmethod
    def _node_meta_val(node):
        return node.meta.get(
            "val",
            node.meta.get("tensor_meta", node.meta.get("example_value", None)),
        )

    @staticmethod
    def _tensor_kwarg_details(
        node, randintlim=DEFAULT_RANDINT_LIMIT, randperm_dim=None, allow_randperm=True
    ):
        """Describe a tensor-valued kwarg (e.g. torch._grouped_mm's `offs`) by its
        shape/dtype rather than by the producing variable's name.

        Only metadata is available here: the collector runs at compile time, where
        the kwarg's value is a FakeTensor with no backing data (reading it raises
        DataDependentOutputException for data-dependent producers such as
        cumsum(histc(...))). Emit the same tensor block used for positional
        tensor inputs so the test harness can synthesize an input of the right
        shape and dtype.
        """
        meta_val = TorchOpCollector._node_meta_val(node)
        if meta_val is None:
            return None
        return TorchOpCollector._tensor_details_from_meta(
            meta_val, randintlim, randperm_dim, allow_randperm
        )

    @staticmethod
    def _tensor_details_from_meta(
        meta_val,
        randintlim=DEFAULT_RANDINT_LIMIT,
        randperm_dim=None,
        allow_randperm=True,
    ):
        """Build a YAML tensor block from a (fake) tensor's metadata."""
        shape, stride, storage_offset, dtype, device = (
            TorchOpCollector._extract_meta_info(meta_val)
        )
        if shape is None or dtype is None or shape == "symbolic":
            return None
        return (
            build_tensor_details(
                shape,
                stride,
                storage_offset,
                dtype,
                device,
                randintlim,
                allow_randperm,
                randperm_dim,
            )
            or None
        )

    @staticmethod
    def _extract_meta_info(meta_val):
        if (
            isinstance(meta_val, torch.Tensor)
            and meta_val.layout
            not in (
                torch.sparse_csc,
                torch.sparse_csr,
            )
            or isinstance(meta_val, torch.fx.passes.shape_prop.TensorMetadata)
        ):
            shape = meta_val.shape
            stride = (
                meta_val.stride()
                if isinstance(meta_val, torch.Tensor)
                else meta_val.stride
            )
            storage_offset = (
                meta_val.storage_offset() if isinstance(meta_val, torch.Tensor) else 0
            )
            dtype = meta_val.dtype
            device = (
                str(meta_val.device) if isinstance(meta_val, torch.Tensor) else "???"
            )
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"Case 1: {shape}, {stride}, {storage_offset}, {dtype}, {device}"
            )
            try:
                shape: list[int] = [int(s) for s in shape]
                stride: list[int] = [int(s) for s in stride]
                storage_offset = int(storage_offset)
            except (TypeError, ValueError):
                for ss in shape:
                    if not is_concrete_int(ss) and has_free_symbols(ss):
                        TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                            f"{ss} has free symbols"
                        )
                        shape = stride = "symbolic"
                        storage_offset = -1
                        device = "???"
                        break
        elif isinstance(meta_val, torch.fx.experimental.proxy_tensor.py_sym_types):
            # if not is_concrete_int(meta_val) and has_free_symbols(meta_val):
            TorchOpCollector.log_function[TorchOpCollector.log_mthd]("Case 3")
            if has_free_symbols(meta_val):
                TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                    f"{meta_val} has free symbols"
                )
                shape = stride = "symbolic"
                storage_offset = -1
                dtype = device = "???"
            else:
                # If the shape symbolic variable is bound, use the bound value instead of symbol
                if is_concrete_int(meta_val):
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd]("Case 3A")
                    shape = int(meta_val)
                    stride = [1]
                    storage_offset = 0
                    dtype = "scalar int"
                    device = "???"
                else:
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd]("Case 3B")
                    shape = stride = dtype = device = None
                    storage_offset = -1
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"shape: {shape}, dtype: {dtype}"
            )
        elif meta_val is None:
            TorchOpCollector.log_function[TorchOpCollector.log_mthd]("Case 4")
            shape = stride = storage_offset = dtype = device = None
        # if meta_val is an instance of a tuple, iterate thro' the tuple elements
        # and store them in an output tuple after resolving symbols. Unbound symbols
        # will result in skipping the main operator
        elif isinstance(meta_val, tuple):
            # workaround for torch.chunk() in Granite 4
            shape = stride = storage_offset = dtype = device = None
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"Case 5: shape - {shape} dtype - {dtype}"
            )
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                "Types of elements in tuple"
            )
            shapes_tuple = ()
            strides_tuple = ()
            storage_offsets_tuple = ()
            dtypes_tuple = ()
            devices_tuple = ()
            for vv in meta_val:
                if not isinstance(vv, torch.Tensor):
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"{vv}: {type(vv)}"
                    )
                    continue
                TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                    f"{vv}: {type(vv)} type: {vv.dtype} shape: {vv.shape}"
                )
                if not TorchOpCollector.is_symbolic_list(list(vv.shape)):
                    shapes_tuple = shapes_tuple + (vv.shape,)
                    stride = vv.stride() if isinstance(vv, torch.Tensor) else vv.stride
                    strides_tuple = strides_tuple + (stride,)
                    storage_offset = (
                        vv.storage_offset() if isinstance(vv, torch.Tensor) else 0
                    )
                    storage_offsets_tuple = storage_offsets_tuple + (storage_offset,)
                    dtypes_tuple = dtypes_tuple + (vv.dtype,)
                    devices_tuple = devices_tuple + (vv.device,)
                else:
                    break
            # Update shape and dtype only if shapes tuple and dtypes tuple are non-empty
            # Else leave shape and dtype unaltered as None
            if shapes_tuple and dtypes_tuple:
                shape = shapes_tuple
                stride = strides_tuple
                storage_offset = storage_offsets_tuple
                dtype = dtypes_tuple
                device = devices_tuple
        elif isinstance(meta_val, (int, float)):
            # workaround for Gemma3
            TorchOpCollector.log_function[TorchOpCollector.log_mthd]("Case 6")
            shape = stride = storage_offset = dtype = device = None
        elif isinstance(meta_val, (FakeScriptObject, torch.ScriptObject)):
            # Opaque graph input with no tensor metadata, e.g. the encoded layer
            # name vLLM passes to unified_attention_with_output
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                "Case 6b: opaque script object"
            )
            shape = stride = storage_offset = dtype = device = None
        else:
            TorchOpCollector.log_function[TorchOpCollector.log_mthd]("Case 7: unknown")
            raise RuntimeError(f"{type(meta_val)} : {meta_val}")
        return shape, stride, storage_offset, dtype, device

    @staticmethod
    def _extract_op_name(node):
        op = ""
        if node.op == "call_function":
            assert callable(node.target)
            if getattr(node.target, "__module__", "") == "_operator":
                TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                    f"Function type is _operator: {node.target.__name__}"
                )
                target_name = node.target.__name__
                if target_name in _OPERATOR_OP_NAMES:
                    op = _OPERATOR_OP_NAMES[target_name]
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"Operator {target_name} is spelled {op} in torch"
                    )
                    return op
                if target_name in torch.fx.graph.magic_methods:
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"Operator {target_name} is magic method"
                    )
                    return "torch." + target_name
                if target_name in torch.fx.graph.inplace_methods:
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"Operator {target_name} is an inplace method"
                    )
                    if target_name[0] == "i":
                        # op = "torch." + target_name[1:] + "_"
                        op = "torch.Tensor." + target_name[1:]
                    elif target_name == "setitem":
                        op = "torch." + target_name
                    return op
            op = torch.fx.node._get_qualified_name(node.target)
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"target name: {node.target.__name__} {node.target} Qualified Name: {op}"
            )
            if op.find("torch._C._nn") == 0:
                op = "torch.nn.functional" + op[12:]
        elif node.op == "call_method":
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"Operator Function type is _operator of type call_method, has a qualified name of {node.op} and will be invoked as {node.target}"
            )
            assert isinstance(node.target, str)
            if node.target in ["expand", "copy_", "contiguous", "view"]:
                op = "torch.Tensor." + node.target
            # elif (node.target in ['float', 'long']):
            # op = node.target
            else:
                op = "torch." + node.target
        return op

    @staticmethod
    def get_node_shape(node):
        assert isinstance(node, torch.fx.Node)
        # derived from emit_node() at torch/fx/graph/graph.py
        meta_val = node.meta.get(
            "val",
            node.meta.get("tensor_meta", node.meta.get("example_value", None)),
        )
        TorchOpCollector.log_function[TorchOpCollector.log_mthd](
            f"Node args: {node.args}"
        )
        TorchOpCollector.log_function[TorchOpCollector.log_mthd](
            f"Node kw args: {node.kwargs}"
        )

        comments, stacktrace = TorchOpCollector._extract_stacktrace_comments(node)

        # Case 2: dynamo node — skip (workaround for torch.autograd.function.FunctionCtx
        # in autograd and torch._C._log_api_usage_once in dynamo)
        if stacktrace is not None and "torch/_dynamo" in stacktrace.file:
            TorchOpCollector.log_function[TorchOpCollector.log_mthd]("Case 2")
            return None, None, None, None, None, None, None

        shape, stride, storage_offset, dtype, device = (
            TorchOpCollector._extract_meta_info(meta_val)
        )
        op = TorchOpCollector._extract_op_name(node)
        return op, shape, stride, storage_offset, dtype, device, comments

    @staticmethod
    def _is_tensor_node(node):
        """True when ``node`` carries a tensor value rather than a SymInt.

        A graph input placeholder is a symbol only when it holds a scalar; a
        tensor input (e.g. an index tensor inside ``index_put``'s tuple) is not.
        """
        meta_val = node.meta.get("val", node.meta.get("example_value", None))
        return isinstance(meta_val, torch.Tensor) or "tensor_meta" in node.meta

    @staticmethod
    def is_symbolic_list(ll):
        if isinstance(ll, list):
            for elem in ll:
                # if not is_concrete_int(elem) and has_free_symbols(elem):
                if has_free_symbols(elem):
                    TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                        f"is_symbolic_list: {elem} is symbolic"
                    )
                    return True
        else:
            if (
                isinstance(ll, torch.fx.node.Node)
                and ll.op == "placeholder"
                and isinstance(ll.target, str)
                and not TorchOpCollector._is_tensor_node(ll)
            ):
                return True
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"is_symbolic_list: type: {type(ll)}"
            )
        return False

    @staticmethod
    def normalize_shape_type(shape, dtype):
        if len(shape) == 0:
            return shape, dtype
        shrunk_shape = [s for s in shape]
        mod_dtype = dtype
        ###if (len(shape) > 3):
        ###  shrunk_shape = shape[len(shape)-3:]
        # mult_of_64 = any(s/64 == math.floor(s/64) for s in shrunk_shape)
        shrunk_shape[-1] / 64 == math.floor(shrunk_shape[-1] / 64)
        ###Do not shrink a shape
        ###if not mult_of_64:
        ###  shrunk_shape[-1] = int(math.ceil(shrunk_shape[-1]/64))*64
        if "float32" in str(mod_dtype):
            mod_dtype = torch.float16
        if "bfloat16" in str(mod_dtype):
            mod_dtype = torch.float16
        return shrunk_shape, mod_dtype

    @staticmethod
    def get_normalization_flags(shape, dtype, shrunk_shape, mod_dtype):
        round_up, dim_redn, to_float16_fromfp32, to_float16_frombf16 = (
            False,
            False,
            False,
            False,
        )
        # if shrunk_shape != shape[len(shape)-3:]:
        #    round_up = True
        # if len(shrunk_shape) < len(shape):
        #    dim_redn = True
        if str(mod_dtype) != str(dtype) and "float16" in str(mod_dtype):
            if "float32" in str(dtype):
                to_float16_fromfp32 = True
            if "bfloat16" in str(dtype):
                to_float16_frombf16 = True
        return round_up, dim_redn, to_float16_fromfp32, to_float16_frombf16

    @staticmethod
    def preprocess_node_contents(op, shape, dtype):
        skip, is_scalar, is_list, skip_arg_and_cont = False, False, False, False
        if (op is None) or (
            shape is not None and isinstance(shape, str) and "symbolic" in shape
        ):
            if op is not None:
                TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                    f"Skipping {op} as one of its args has symbolic shape with free symbols"
                )
                skip = True
        elif shape is None and dtype is None:
            TorchOpCollector.log_function[TorchOpCollector.log_mthd](
                f"Skipping argument {op} as one of it is a node but with no shape or type"
            )
            skip_arg_and_cont = True
        elif dtype is not None and "scalar" in str(dtype):
            is_scalar = True
        elif isinstance(shape, list):
            is_list = True
        return skip, skip_arg_and_cont, is_scalar, is_list

    @staticmethod
    def _compile_fx(model_, example_inputs_, *args, **kwargs):
        # Forward the caller's arguments untouched. Re-spelling them positionally
        # (and baking in an ``inner_compile`` default) collides with wrappers
        # such as torch-spyre's, which ``kwargs.setdefault("decompositions", ...)``
        # and would raise "got multiple values for argument 'decompositions'".
        model_.print_readable(print_output=TorchOpCollector.print_graph_module)
        TorchOpCollector._map_graph_inputs_to_device_options(model_, example_inputs_)
        TorchOpCollector.collect_torchops(
            model_, TorchOpCollector.ops_set, TorchOpCollector.print_output
        )
        return TorchOpCollector.orig_compile_fx(
            model_, example_inputs_, *args, **kwargs
        )

    def __init__(
        self,
        print_output=False,
        print_graph_module=False,
        *,
        model=None,
        dtype=None,
        use_fp8_weights=False,
    ):
        """Collect the torch ops of everything compiled inside the ``with``.

        model, dtype, use_fp8_weights: when ``model`` is given, a tensor input
        that is one of its weights carries a ``device_options`` sub-entry naming the
        Spyre layout ``model.to("spyre", dtype)`` would give it (see
        spyre_dma_layout). Pass the root module that is moved to the device.
        """
        TorchOpCollector.print_output = print_output
        TorchOpCollector.print_graph_module = print_graph_module
        TorchOpCollector.device_options_model = model
        TorchOpCollector.device_options_dtype = dtype
        TorchOpCollector.device_options_use_fp8_weights = use_fp8_weights

    def __enter__(self):
        TorchOpCollector.graph_module_idx = 0
        TorchOpCollector.ops_set = set()
        TorchOpCollector._device_options_by_tensor_id = {}
        TorchOpCollector._device_options_by_node = {}
        model = TorchOpCollector.device_options_model
        # torch.compile(model) returns a wrapper; the weights are its _orig_mod's.
        model = getattr(model, "_orig_mod", model)
        if model is not None:
            kinds = spyre_dma_kinds(
                model,
                dtype=TorchOpCollector.device_options_dtype,
                use_fp8_weights=TorchOpCollector.device_options_use_fp8_weights,
            )
            named = list(model.named_parameters(remove_duplicate=False))
            named += list(model.named_buffers(remove_duplicate=False))
            for name, t in named:
                kind = kinds.get(name, SpyreDmaKind.OTHER)
                if kind is not SpyreDmaKind.OTHER:
                    TorchOpCollector._device_options_by_tensor_id[id(t)] = kind

        TorchOpCollector.orig_compile_fx = torch._inductor.compile_fx.compile_fx
        torch._inductor.compile_fx.compile_fx = TorchOpCollector._compile_fx

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        torch._inductor.compile_fx.compile_fx = TorchOpCollector.orig_compile_fx
        TorchOpCollector.orig_compile_fx = None
        TorchOpCollector._device_options_by_tensor_id = {}
        TorchOpCollector._device_options_by_node = {}

        self.ops_list = list(TorchOpCollector.ops_set)
        self.ops_list.sort()
        TorchOpCollector.ops_set = set()

        self.test_gen_ops = list(TorchOpCollector.test_gen_ops_set)
        self.test_gen_ops.sort()
        TorchOpCollector.test_gen_ops_set = set()
        return False

    def write_yaml(
        self,
        model_name,
        *,
        output_dir=".",
        yaml_defaults=None,
        supress_spyre=True,
        batch=None,
        input_len=None,
        output_len=None,
    ):
        defaults = {**TorchOpCollector.DEFAULT_YAML_DEFAULTS, **(yaml_defaults or {})}

        def _filter_cases(cases: list[dict[str, Any]]):
            result = []
            for tc in cases:
                name = tc.get("name")
                if not isinstance(name, str) or not name.startswith("torch"):
                    print(f"Skipping test case with non-torch name: {name!r}")
                    continue
                try:
                    yaml.dump(tc, sort_keys=False)
                    result.append(tc)
                except (ValueError, RecursionError) as e:
                    print(f"Skipping test case due to yaml error: {e}\n  {tc}")
            return result

        config = {}
        if not USE_OLDFORMAT:
            dtypes = [
                "float16",
                "float32",
                "float64",
                "bfloat16",
                "int8",
                "int16",
                "int32",
                "int64",
                "uint8",
                "uint16",
                "uint32",
                "uint64",
                "complex32",
                "complex64",
                "complex128",
                "bool",
                "half",
            ]
            seed = 123
            config = {
                "test_suite_config": {
                    "labels": ["trunk"],
                    "global": {
                        "supported_dtypes": [
                            {
                                "name": dt,
                                "precision": (
                                    {"atol": 0.005, "rtol": 0.008}
                                    if dt == "bfloat16"
                                    else {"atol": 0.005, "rtol": 0.005}
                                ),
                            }
                            for dt in dtypes
                        ],
                        "input_config": {
                            "seed": seed,
                        },
                    },
                    "files": [
                        {
                            "path": "${TORCH_DEVICE_ROOT}/tests/models/test_model_ops_v2.py",
                            "unlisted_test_mode": "skip",
                            "tests": [
                                {
                                    "names": ["TestSpyreModelOps::test_model_ops_db"],
                                    "mode": "mandatory_success",
                                    "tags": ["model__" + model_name],
                                    "edits": {
                                        "ops": {
                                            "include": _filter_cases(
                                                self.test_cases_yaml
                                            ),
                                        }
                                    },
                                }
                            ],
                        }
                    ],
                }
            }
            test_cases_count = len(
                config["test_suite_config"]["files"][0]["tests"][0]["edits"]["ops"][
                    "include"
                ]
            )
            print(f"Total no. of test cases: {test_cases_count}")
        else:
            config = {
                "model": model_name,
                "defaults": defaults,
                "dtypes": [
                    {"name": "bfloat16", "precision": {"atol": 0.005, "rtol": 0.008}}
                ],
                "cases": _filter_cases(self.test_cases_yaml),
            }
            print(f"Total no. of test cases: {len(config['cases'])}")

        params_header = _format_parameters_header(batch, input_len, output_len)

        with open(os.path.join(output_dir, model_name + ".yaml"), "w") as f:
            f.write(params_header)
            _dump_yaml(config, f)

        if not supress_spyre:
            if not USE_OLDFORMAT:
                config["test_suite_config"]["files"][0]["tests"][0]["edits"]["ops"][
                    "include"
                ] = _filter_cases(self.test_cases_norm_yaml)
                config["test_suite_config"]["files"][0]["tests"][0]["tags"][0] = (
                    "model__" + model_name + "_spyre"
                )
            else:
                config["cases"] = _filter_cases(self.test_cases_norm_yaml)
            with open(os.path.join(output_dir, model_name + "_spyre.yaml"), "w") as f:
                f.write(params_header)
                _dump_yaml(config, f)


# for debug purpose
def main():
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForMaskedLM,
        AutoTokenizer,
        StaticCache,
    )

    prompt = "Where is the Thomas J. Watson Research Center located?"

    model_path = "openai/gpt-oss-20b"

    is_encoder = "bert" in model_path

    device = "cuda"
    if is_encoder:
        model = AutoModelForMaskedLM.from_pretrained(model_path, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    encoded_input = tokenizer(prompt, return_tensors="pt").to(device)

    past_key_values = StaticCache(config=model.config, max_cache_len=2048)

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    torch._inductor.config.trace.enabled = True
    torch._inductor.config.trace.debug_dir = None

    if is_encoder:
        model = torch.compile(model)
    else:
        model.forward = torch.compile(model.forward)

    with TorchOpCollector(print_output=True, print_graph_module=True) as ctx:
        # with TorchOpCollector() as ctx:
        with torch.no_grad():
            if is_encoder:
                model(**encoded_input)
            else:
                if "granite-4.0-h-" in model_path:
                    model.generate(**encoded_input, use_cache=True)
                else:
                    model.generate(
                        **encoded_input, past_key_values=past_key_values, use_cache=True
                    )

    for op in ctx.ops_list:
        print(op)


if __name__ == "__main__":
    main()
