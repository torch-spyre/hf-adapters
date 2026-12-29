"""ALBERT encoder adapter for dense embeddings and masked-LM inference."""

from collections.abc import Callable

import torch
from torch import nn
from transformers.models.albert.modeling_albert import (
    AlbertForMaskedLM,
    AlbertLayer,
    AlbertLayerGroup,
    AlbertModel,
    AlbertPreTrainedModel,
)

from hf_adapters.execution import ExternalRuntime
from hf_adapters.hf_common import (
    BLOCK_SIZE,
    add_token_type_embedding,
    compile_block,
    get_backbone,
    make_encoder_block,
    validate_external_encoder,
)

_is_encoder_only = True
_supports_external_execution = True

EncoderBlock = Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor]


def _make_block(
    layer: AlbertLayer, runtime: ExternalRuntime | None, layer_idx: int
) -> EncoderBlock:
    attention = layer.attention
    block: EncoderBlock = make_encoder_block(
        attn_module=attention,
        q_proj=attention.query,
        k_proj=attention.key,
        v_proj=attention.value,
        o_proj=attention.dense,
        attn_ln=attention.LayerNorm,
        ffn_in=layer.ffn,
        act=layer.activation,
        ffn_out=layer.ffn_output,
        out_ln=layer.full_layer_layer_norm,
        num_heads=attention.num_attention_heads,
        head_dim=attention.attention_head_size,
        runtime=runtime,
        layer_idx=layer_idx,
    )
    return block


def _run_backbone_forward(
    model: AlbertPreTrainedModel,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    token_type_ids: torch.Tensor | None,
) -> torch.Tensor:
    backbone: AlbertModel = get_backbone(model)
    embeddings = backbone.embeddings
    hidden: torch.Tensor = embeddings.word_embeddings(
        input_ids
    ) + embeddings.position_embeddings(position_ids)
    hidden = add_token_type_embedding(hidden, embeddings, token_type_ids)
    hidden = embeddings.LayerNorm(hidden)
    if hidden.device.type == "spyre":
        hidden = hidden.clone()
    project: Callable[[torch.Tensor], torch.Tensor] = getattr(
        model, "_spyre_embedding_projection"
    )
    hidden = project(hidden)
    blocks: list[EncoderBlock] = getattr(model, "_spyre_compiled_blocks")
    for block in blocks:
        hidden = block(hidden, attn_mask)
        if hidden.device.type == "spyre":
            hidden = hidden.clone()
    return hidden


def prepare_for_spyre(
    model: AlbertPreTrainedModel, *, runtime: ExternalRuntime | None = None
) -> None:
    """Compile each weight block once, replaying HF's logical layer schedule.

    External runtimes bind attention per invocation rather than per weight block.
    """
    validate_external_encoder(model, runtime)
    backbone: AlbertModel = get_backbone(model)
    config = backbone.config
    if getattr(config, "position_embedding_type", "absolute") != "absolute":
        raise ValueError("ALBERT on Spyre requires absolute position embeddings")
    if (config.hidden_size // config.num_attention_heads) % BLOCK_SIZE:
        raise ValueError("ALBERT on Spyre requires stick-aligned attention heads")

    if isinstance(model, AlbertForMaskedLM):
        decoder = model.predictions.decoder
        if decoder.weight is backbone.embeddings.word_embeddings.weight:
            decoder.weight = nn.Parameter(
                decoder.weight.detach().clone(), requires_grad=False
            )
        setattr(model, "_spyre_cpu_submodules", ("predictions",))

    encoder = backbone.encoder
    setattr(
        model,
        "_spyre_embedding_projection",
        compile_block(encoder.embedding_hidden_mapping_in.forward, runtime),
    )
    blocks: list[EncoderBlock] = []
    shared_blocks: dict[AlbertLayer, EncoderBlock] = {}
    for layer_idx in range(config.num_hidden_layers):
        group_idx = layer_idx * config.num_hidden_groups // config.num_hidden_layers
        group = encoder.albert_layer_groups[group_idx]
        assert isinstance(group, AlbertLayerGroup)
        for layer in group.albert_layers:
            assert isinstance(layer, AlbertLayer)
            if runtime is None:
                if layer not in shared_blocks:
                    shared_blocks[layer] = _make_block(layer, None, len(blocks))
                blocks.append(shared_blocks[layer])
            else:
                blocks.append(_make_block(layer, runtime, len(blocks)))
    setattr(model, "_spyre_compiled_blocks", blocks)
