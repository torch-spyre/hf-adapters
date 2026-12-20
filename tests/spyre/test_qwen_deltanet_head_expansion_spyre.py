"""Exercise native head expansion inside a compiled Qwen3.5 decision layer."""

import copy

import pytest
import torch
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

from hf_adapters import _qwen_commons, hf_qwen3_5_decision
from hf_adapters.hf_common import BLOCK_SIZE, DEVICE

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize("key_heads", (1, 4), ids=("grouped", "equal"))
@torch.inference_mode()
def test_decision_deltanet_head_expansion(key_heads: int) -> None:
    torch.random.default_generator.manual_seed(428)
    dtype = torch.float16
    config = Qwen3_5TextConfig(
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_num_key_heads=key_heads,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    reference = Qwen3_5DecoderLayer(config, layer_idx=0).eval().to(dtype)
    hidden = torch.randn((1, BLOCK_SIZE + 2, config.hidden_size), dtype=dtype)
    expected = reference(hidden, position_embeddings=None, attention_mask=None)
    layer = copy.deepcopy(reference)
    block = hf_qwen3_5_decision._make_linear_attention_block(layer)
    layer.to(device=DEVICE, dtype=dtype)
    constants: _qwen_commons.GDNSpyreConstants = getattr(
        layer.linear_attn, "_spyre_gdn"
    )
    conv_state = torch.zeros(
        (1, constants.kernel_size - 1, constants.conv_dim), dtype=dtype, device=DEVICE
    )
    recurrent_state = torch.zeros(
        (2 * constants.num_v_heads, constants.head_v_dim, constants.head_k_dim),
        dtype=dtype,
        device=DEVICE,
    )
    outputs: list[torch.Tensor] = []
    for chunk in hidden.split((BLOCK_SIZE, 1, 1), dim=1):
        padding_mask = torch.ones(chunk.shape[:2], dtype=dtype, device=DEVICE)
        output, conv_state, recurrent_state = (
            hf_qwen3_5_decision._run_linear_attention_chunk(
                block,
                layer.linear_attn,
                chunk.contiguous().to(DEVICE),
                padding_mask,
                conv_state,
                recurrent_state,
            )
        )
        outputs.append(output.cpu())
    actual = torch.cat(outputs, dim=1).float()
    assert torch.isfinite(actual).all().item()
    cosine = torch.nn.functional.cosine_similarity(actual, expected.float(), dim=-1)
    assert (cosine > 0.999).all().item()
    torch.testing.assert_close(actual, expected.float(), atol=0.015, rtol=0.02)
