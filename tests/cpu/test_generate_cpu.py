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
Multi-batch generate() test: verify that ``hf_common.generate()`` produces
correct per-sequence outputs when called with batch_size > 1.

For each registered model, ``test_multibatch[<key>]`` runs the same prompts
through stock HF ``generate(do_sample=False)`` per-prompt, then through the
adapter's batched ``generate()``, and asserts the decoded text matches.

DEVICE='cpu' patching of ``hf_common`` happens once in ``tests/conftest.py``;
this file is plain pytest.
"""

import gc
import sys
from collections.abc import Callable
from typing import Any

import pytest
import torch

from hf_adapters.hf_common import load_tokenizer_common
from tests.conftest import (
    encode_generation_inputs,
    load_ref_model,
    resolve_adapter_module_for_test,
)
from tests.cpu._generate_helpers import (
    MAX_NEW_TOKENS,
    PROMPTS,
    hf_reference_outputs,
)
from tests.cpu.conftest import _set_rope_dtype, _unwrap_compiled_blocks
from tests.model_registry import (
    CAUSAL_PATHS,
    NON_BLOCKING_CAUSAL_MODELS,
    REMOTE_CODE_PATHS,
    xfail_non_blocking,
)

pytestmark = pytest.mark.model_harness("causal")


@pytest.mark.parametrize(
    "model_path", xfail_non_blocking(CAUSAL_PATHS, table=NON_BLOCKING_CAUSAL_MODELS)
)
def test_multibatch(model_path: str, trust_remote_code: bool | None) -> None:
    from hf_adapters.auto_spyre_model import dtype_for_model_path

    hf_common_mod = sys.modules["hf_adapters.hf_common"]
    if trust_remote_code is None:
        trust_remote_code = model_path in REMOTE_CODE_PATHS
    adapter_mod = resolve_adapter_module_for_test(
        model_path, trust_remote_code=trust_remote_code
    )

    tokenizer = load_tokenizer_common(
        model_path, adapter_module=adapter_mod, trust_remote_code=trust_remote_code
    )

    # HF reference (per-prompt, BEFORE patching for cleanliness)
    model = load_ref_model(model_path, adapter_mod, trust_remote_code=trust_remote_code)
    hf_outputs = hf_reference_outputs(model, tokenizer, PROMPTS, MAX_NEW_TOKENS)
    native_layers: list[list[torch.Tensor]] = []
    native_stages: dict[tuple[int, str], list[Any]] = {}
    if adapter_mod.__name__.endswith("hf_qwen4_moe"):
        from hf_adapters.hf_common import get_backbone, normalize_generation_inputs

        native_inputs: dict[str, torch.Tensor] = encode_generation_inputs(
            tokenizer, PROMPTS
        )
        normalized = normalize_generation_inputs(**native_inputs, pad_to_multiple=64)
        native_mask: torch.Tensor = normalized.normalize_token_aligned(
            native_inputs["attention_mask"], pad_value=0
        )
        native_layers = [[] for _ in get_backbone(model).layers]

        def capture_layer(index: int) -> Callable[..., None]:
            def capture(
                module: torch.nn.Module,
                arguments: tuple[Any, ...],
                output: torch.Tensor,
            ) -> None:
                native_layers[index].append(output.detach().clone())

            return capture

        handles = [
            layer.register_forward_hook(capture_layer(index))
            for index, layer in enumerate(get_backbone(model).layers)
        ]

        def capture_stage(index: int, name: str) -> Callable[..., None]:
            def capture(
                module: torch.nn.Module,
                arguments: tuple[Any, ...],
                output: Any,
            ) -> None:
                if name == "finish_attention":
                    value: Any = arguments[0]
                elif name in {"mix_attention", "mix_mlp"}:
                    value = (output[0], output[2])
                elif name == "gdn_output":
                    value = arguments[0]
                else:
                    value = output
                native_stages.setdefault((index, name), []).append(value)

            return capture

        for index, layer in enumerate(get_backbone(model).layers[:2]):
            modules: dict[str, torch.nn.Module] = {
                "norm_attention": layer.attn_hyper_connection.hc_norm,
                "mix_attention": layer.attn_hyper_connection,
                "finish_attention": layer.mlp_hyper_connection,
                "norm_mlp": layer.mlp_hyper_connection.hc_norm,
                "mix_mlp": layer.mlp_hyper_connection,
                "finish_mlp": layer.mlp,
                "gdn_output": layer.linear_attn.out_proj,
            }
            handles.extend(
                module.register_forward_hook(capture_stage(index, name))
                for name, module in modules.items()
            )
        with torch.no_grad():
            native_batch: Any = model.generate(
                input_ids=normalized.input_ids,
                attention_mask=native_mask,
                position_ids=normalized.position_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                return_dict_in_generate=True,
                output_logits=True,
            )
        for handle in handles:
            handle.remove()
        native_texts: list[str] = tokenizer.batch_decode(
            native_batch.sequences[:, normalized.padded_len :],
            skip_special_tokens=True,
        )
        print(f"Qwen4 native individual: {hf_outputs!r}", flush=True)
        print(f"Qwen4 native normalized batch: {native_texts!r}", flush=True)
        print(f"Qwen4 native input lengths: {native_mask.sum(1).tolist()}", flush=True)
    if not native_layers:
        del model
        gc.collect()

    # Adapter batched generate
    encoded = encode_generation_inputs(tokenizer, PROMPTS)
    if not native_layers:
        model = load_ref_model(
            model_path, adapter_mod, trust_remote_code=trust_remote_code
        )
    adapter_mod.prepare_for_spyre(model)
    _unwrap_compiled_blocks(model)
    dtype = dtype_for_model_path(
        model_path,
        target_device="cpu",
        trust_remote_code=trust_remote_code,
    )
    _set_rope_dtype(model, dtype)
    if native_layers:

        def compare_layer(
            function: Callable[..., torch.Tensor], index: int
        ) -> Callable[..., torch.Tensor]:
            step: int = 0

            def compare(*args: Any, **kwargs: Any) -> torch.Tensor:
                nonlocal step
                output: torch.Tensor = function(*args, **kwargs)
                wanted: torch.Tensor = native_layers[index][step]
                error: torch.Tensor = (output.float() - wanted.float()).abs()
                cosine: torch.Tensor = torch.nn.functional.cosine_similarity(
                    output.float(), wanted.float(), dim=-1
                )
                print(
                    f"Qwen4 CPU layer={index} step={step} "
                    f"last_error={error[:, -1].amax(-1).tolist()} "
                    f"last_cosine={cosine[:, -1].tolist()}",
                    flush=True,
                )
                step += 1
                return output

            return compare

        def compare_stage(
            function: Callable[..., Any], index: int, name: str
        ) -> Callable[..., Any]:
            step: int = 0

            def report(got: torch.Tensor, wanted: torch.Tensor, label: str) -> None:
                got = got.reshape_as(wanted)
                error: torch.Tensor = (got.float() - wanted.float()).abs()
                active: torch.Tensor = (
                    native_mask.bool()
                    if step == 0
                    else torch.ones(wanted.shape[:2], dtype=torch.bool)
                )
                cosine: torch.Tensor = torch.nn.functional.cosine_similarity(
                    got.float(), wanted.float(), dim=-1
                )
                print(
                    f"Qwen4 CPU stage={index}.{label} step={step} "
                    f"error={error[active].max().item()} "
                    f"min_cosine={cosine[active].min().item()}",
                    flush=True,
                )

            def compare(*args: Any, **kwargs: Any) -> Any:
                nonlocal step
                output: Any = function(*args, **kwargs)
                if step == 0:
                    wanted: Any = native_stages[index, name][step]
                    if name in {"mix_attention", "mix_mlp"}:
                        report(output[0], wanted[0], name)
                        report(output[1][..., ::64], wanted[1], name + ".injection")
                    else:
                        report(output, wanted, name)
                    if name == "finish_attention":
                        report(
                            args[1],
                            native_stages[index, "gdn_output"][step],
                            "gdn_output",
                        )
                step += 1
                return output

            return compare

        for index, stages in enumerate(model._spyre_compiled_blocks):
            stages["inject_mlp"] = compare_layer(stages["inject_mlp"], index)
            if index < 2:
                for name in (
                    "norm_attention",
                    "mix_attention",
                    "finish_attention",
                    "norm_mlp",
                    "mix_mlp",
                    "finish_mlp",
                ):
                    stages[name] = compare_stage(stages[name], index, name)
    sequences = hf_common_mod.generate(
        adapter_mod._run_forward,
        model,
        **encoded,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
    )
    adapter_outputs = tokenizer.batch_decode(
        sequences[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True
    )
    del model
    gc.collect()

    for i, (prompt, hf_out, adapter_out) in enumerate(
        zip(PROMPTS, hf_outputs, adapter_outputs)
    ):
        assert (
            hf_out.strip() == adapter_out.strip()
        ), f"prompt[{i}] {prompt!r}: HF {hf_out!r} != adapter {adapter_out!r}"
