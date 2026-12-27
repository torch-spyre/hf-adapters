"""Conservative, evidence-based descriptions of a checkpoint's role and size."""

from __future__ import annotations

import html
import math
import re
from typing import Any

DENSE_MODEL_TYPES = frozenset(
    {
        "bert",
        "ben3",
        "chronos3",
        "cohere_asr_v2",
        "cohere_asr_v2_decoder",
        "coatl",
        "florence2",
        "flung",
        "gemma",
        "gemma2",
        "gemma3",
        "gemma3_text",
        "embedding_gemma2",
        "embedding_gemma2_text",
        "gigaam",
        "gpt2",
        "klm",
        "lfm3",
        "lfm3_omni",
        "llama",
        "minicpmo",
        "mistral",
        "mistral_contrastive",
        "mobilellm_r2",
        "modernbert",
        "muse_glimmer",
        "muse_glimmer_text",
        "nemotron_parse",
        "nemotron_parse_text",
        "olmicro",
        "paddleocr_vl",
        "paligemma",
        "phi3",
        "qwen2",
        "qwen2_vl",
        "qwen2_5_vl",
        "qwen3",
        "qwen3_vl",
        "qwen3_vl_text",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_tts",
        "qwen3_tts_talker",
        "roberta",
        "smollm3",
        "spark2_5",
        "yue2",
        "whisper",
        "xlm-roberta",
    }
)
DENSE_DIFFUSION_CLASSES = frozenset(
    {
        "FluxPipeline",
        "FluxTransformer2DModel",
        "Flux2Transformer2DModel",
        "KandinskyImageSRPipeline",
        "KandinskyImageSRBakedTransformer3DModel",
        "Krea2Pipeline",
        "Krea2Transformer2DModel",
        "MOSSImagePipeline",
        "MOSSImageTransformer",
        "QwenImage21Pipeline",
        "QwenImage21Transformer2DModel",
        "ZImagePipeline",
        "ZImageTransformer2DModel",
    }
)
VERIFIED_DENSE_CHECKPOINTS = {
    "facebook/dinov3-vit7b16-pretrain-lvd1689m": "https://github.com/huggingface/transformers/blob/main/src/transformers/models/dinov3_vit/modeling_dinov3_vit.py",
    "facebook/sam3": "https://github.com/huggingface/transformers/blob/main/src/transformers/models/sam3/modeling_sam3.py",
    "facebook/sam-3d-body-dinov3": "https://github.com/facebookresearch/sam-3d-body/blob/main/sam_3d_body/models/modules/transformer.py",
    "pyannote/segmentation-3.0": "https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/models/segmentation/PyanNet.py",
    "pyannote/speaker-diarization-3.1": "https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/pipelines/speaker_diarization.py",
    "pyannote/speaker-diarization-community-1": "https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/pipelines/speaker_diarization.py",
    "yl4579/StyleTTS2-LJSpeech": "https://github.com/yl4579/StyleTTS2/blob/main/Modules/diffusion/modules.py",
    "luka0x12/Lyra-326M-base": "https://huggingface.co/luka0x12/Lyra-326M-base/blob/main/model.py",
    "luka0x12/Lyra-326M-Instruct": "https://huggingface.co/luka0x12/Lyra-326M-Instruct/blob/main/model.py",
    "NoMusic/LSLM-1": "https://github.com/andrewtab4-commits/LSLM/blob/main/v1/model.py",
    "inworld/voice-isolator": "https://github.com/inworld-ai/voice-isolator/blob/main/src/inworld/voice_isolation/model.py",
    "YatharthS/VelvetVoice": "https://github.com/kyutai-labs/pocket-tts/blob/main/pocket_tts/modules/transformer.py",
    "Lightricks/LTX-2.5": "https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-core/src/ltx_core/model/transformer/transformer.py",
    "nvidia/Cosmos-Predict2-2B-Text2Image": "https://github.com/nvidia-cosmos/cosmos-predict2/blob/main/cosmos_predict2/models/text2image_dit.py",
    "black-forest-labs/flux-3-image-klein": "https://github.com/black-forest-labs/flux-3-image-klein/blob/main/src/flux3/dit.py",
    "black-forest-labs/flux-3-image-klein-base": "https://github.com/black-forest-labs/flux-3-image-klein/blob/main/src/flux3/dit.py",
}
VERIFIED_MODEL_TASKS = {"yl4579/StyleTTS2-LJSpeech": "text-to-speech"}
CONFIG_SECTIONS = (
    "text_config",
    "vision_config",
    "audio_config",
    "llm_config",
    "language_config",
    "decoder_config",
    "decoder",
    "lm",
    "depth_config",
    "talker_config",
    "code_predictor_config",
    "architecture",
    "model_index",
    "transformer_config",
    "unet_config",
)

TASK_PROFILES = {
    "conditional-generation": (
        "generative",
        "Conditional generation; supported modalities need verification",
        [],
        [],
        None,
    ),
    "text-generation": (
        "generative",
        "General-purpose text generation and conversation",
        ["text"],
        ["text"],
        False,
    ),
    "text2text-generation": (
        "generative",
        "Text-to-text generation",
        ["text"],
        ["text"],
        False,
    ),
    "image-text-to-text": (
        "generative",
        "General-purpose multimodal text and image understanding",
        ["text", "vision"],
        ["text"],
        True,
    ),
    "image-to-text": (
        "generative",
        "Image captioning and visual text generation",
        ["vision"],
        ["text"],
        True,
    ),
    "video-text-to-text": (
        "generative",
        "Video understanding and question answering",
        ["text", "video"],
        ["text"],
        True,
    ),
    "audio-text-to-text": (
        "generative",
        "Audio understanding and question answering",
        ["text", "audio"],
        ["text"],
        True,
    ),
    "any-to-any": (
        "generative",
        "Multimodal generation; supported modalities need verification",
        [],
        [],
        True,
    ),
    "text-to-image": (
        "generative",
        "Image generation from text prompts",
        ["text"],
        ["vision"],
        True,
    ),
    "image-to-image": (
        "generative",
        "Image transformation and editing",
        ["vision"],
        ["vision"],
        False,
    ),
    "image-text-to-image": (
        "generative",
        "Image generation and editing conditioned on text and images",
        ["text", "vision"],
        ["vision"],
        True,
    ),
    "unconditional-image-generation": (
        "generative",
        "Unconditional image generation",
        [],
        ["vision"],
        False,
    ),
    "text-to-video": (
        "generative",
        "Video generation from text prompts",
        ["text"],
        ["video"],
        True,
    ),
    "image-to-video": (
        "generative",
        "Video generation from images",
        ["vision"],
        ["video"],
        False,
    ),
    "image-text-to-video": (
        "generative",
        "Video generation from text and images",
        ["text", "vision"],
        ["video"],
        True,
    ),
    "video-to-video": (
        "generative",
        "Video transformation and editing",
        ["video"],
        ["video"],
        False,
    ),
    "text-to-speech": (
        "generative",
        "Speech synthesis from text",
        ["text"],
        ["audio"],
        True,
    ),
    "text-to-audio": (
        "generative",
        "Audio generation from text",
        ["text"],
        ["audio"],
        True,
    ),
    "audio-to-audio": (
        "generative",
        "Audio transformation and enhancement",
        ["audio"],
        ["audio"],
        False,
    ),
    "feature-extraction": (
        "embedding",
        "Representation extraction for retrieval and similarity",
        [],
        ["embeddings"],
        None,
    ),
    "sentence-similarity": (
        "embedding",
        "Sentence embeddings and semantic similarity",
        ["text"],
        ["embeddings/similarity scores"],
        False,
    ),
    "image-feature-extraction": (
        "embedding",
        "Image embeddings for retrieval and similarity",
        ["vision"],
        ["embeddings"],
        False,
    ),
    "image-text-to-feature-extraction": (
        "embedding",
        "Joint image/text embeddings and retrieval",
        ["text", "vision"],
        ["embeddings"],
        True,
    ),
    "text-classification": (
        "decision/discriminative",
        "Text classification and label prediction",
        ["text"],
        ["labels/scores"],
        False,
    ),
    "token-classification": (
        "decision/discriminative",
        "Token labeling and named-entity recognition",
        ["text"],
        ["token labels"],
        False,
    ),
    "image-classification": (
        "decision/discriminative",
        "Image classification and label prediction",
        ["vision"],
        ["labels/scores"],
        False,
    ),
    "audio-classification": (
        "decision/discriminative",
        "Audio classification and label prediction",
        ["audio"],
        ["labels/scores"],
        False,
    ),
    "video-classification": (
        "decision/discriminative",
        "Video classification and label prediction",
        ["video"],
        ["labels/scores"],
        False,
    ),
    "zero-shot-classification": (
        "decision/discriminative",
        "Zero-shot text classification",
        ["text"],
        ["labels/scores"],
        False,
    ),
    "zero-shot-image-classification": (
        "decision/discriminative",
        "Image classification using text labels",
        ["text", "vision"],
        ["labels/scores"],
        True,
    ),
    "text-ranking": (
        "decision/discriminative",
        "Document reranking and relevance scoring",
        ["text"],
        ["relevance scores"],
        False,
    ),
    "question-answering": (
        "decision/discriminative",
        "Extractive question answering",
        ["text"],
        ["answer spans"],
        False,
    ),
    "visual-question-answering": (
        "unknown",
        "Visual question answering",
        ["text", "vision"],
        ["answers"],
        True,
    ),
    "document-question-answering": (
        "unknown",
        "Question answering over document images",
        ["text", "vision"],
        ["answers"],
        True,
    ),
    "automatic-speech-recognition": (
        "perception",
        "Speech recognition and transcription",
        ["audio"],
        ["text"],
        False,
    ),
    "object-detection": (
        "perception",
        "Object detection and localization",
        ["vision"],
        ["boxes/labels"],
        False,
    ),
    "image-segmentation": (
        "perception",
        "Image segmentation",
        ["vision"],
        ["segmentation masks"],
        False,
    ),
    "mask-generation": (
        "perception",
        "Promptable image segmentation",
        ["vision"],
        ["segmentation masks"],
        False,
    ),
    "human-pose-estimation": (
        "perception",
        "Human pose and body geometry estimation",
        ["vision"],
        ["poses/meshes"],
        False,
    ),
    "voice-activity-detection": (
        "perception",
        "Speech activity and speaker segmentation",
        ["audio"],
        ["speech activity/speaker labels"],
        False,
    ),
    "depth-estimation": (
        "perception",
        "Depth estimation from images",
        ["vision"],
        ["depth maps"],
        False,
    ),
    "reinforcement-learning": (
        "decision/policy",
        "Action selection and reinforcement-learning policies",
        ["state/observations"],
        ["actions"],
        None,
    ),
    "robotics": (
        "decision/policy",
        "Robot control and action prediction",
        ["state/observations"],
        ["actions"],
        None,
    ),
    "time-series-forecasting": (
        "predictive",
        "Time-series forecasting",
        ["time series"],
        ["forecasts"],
        False,
    ),
    "tabular-classification": (
        "decision/discriminative",
        "Classification of structured/tabular data",
        ["tabular"],
        ["labels/scores"],
        False,
    ),
    "tabular-regression": (
        "predictive",
        "Regression over structured/tabular data",
        ["tabular"],
        ["numeric predictions"],
        False,
    ),
    "summarization": ("generative", "Text summarization", ["text"], ["text"], False),
    "translation": ("generative", "Language translation", ["text"], ["text"], False),
    "fill-mask": (
        "masked-language",
        "Masked-token prediction; not necessarily a chat model",
        ["text"],
        ["token predictions"],
        False,
    ),
}
SIZE = r"(?<![\w.])(\d+(?:\.\d+)?)\s*(trillion|billion|million|[TtBbMm])\b"
SIZE_ITEM = r"(?<![\w.])(\d+(?:\.\d+)?)(?:\s*(trillion|billion|million|[TtBbMm])\b)?"
SIZE_MULTIPLIERS: dict[str, float] = {
    "t": 1000,
    "trillion": 1000,
    "b": 1,
    "billion": 1,
    "m": 0.001,
    "million": 0.001,
}
SIZE_SEPARATOR = r"\s*(?:,\s*(?:(?:and|or)\s+)?|(?:and|or)\s+|/|&|[-–]|\bto\b)\s*"
SIZE_LIST = (
    r"(?<![\w.-])(?:"
    + SIZE_ITEM
    + r"(?:\s+(?:models?|checkpoints?|variants?))?"
    + SIZE_SEPARATOR
    + r"(?:(?:a|an|the)\s+)?"
    + r")*"
    + SIZE
)
MEDIA_PATTERNS = {
    "text": r"\b(text|texts|language|sentences?|documents?)\b",
    "vision": r"\b(images?|vision|visual|pictures?|volumes?)\b",
    "audio": r"\b(audio|speech|sound|voice)\b",
    "video": r"\b(videos?|clips?)\b",
}


def metadata_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def plain_card(card: str) -> str:
    card = card.replace("\r\n", "\n").replace("\r", "\n")
    body = re.sub(r"\A---\s*\n.*?\n---\s*\n", "", card, count=1, flags=re.S)
    body = re.sub(r"```.*?```|~~~.*?~~~", "", body, flags=re.S)
    body = re.sub(r"!\[[^\]]*\]\([^\n)]*\)", "", body)
    body = re.sub(r"\[([^\]]+)\]\([^\n)]*\)", r"\1", body)
    body = re.sub(r"<[^>]+>", "", body)
    return html.unescape(body).replace("**", "").replace("\\-", "-")


def introduction(body: str) -> str:
    boundary = re.search(
        r"^#{1,3}\s+(?:inference|usage|installation|evaluations?|training|getting started|get started|benchmarks?|performance)\b",
        body,
        re.I | re.M,
    )
    return body[: min(boundary.start() if boundary else len(body), 9000)]


def specification_table(body: str, model_id: str) -> dict[str, str]:
    variant_tokens = set(
        re.findall(r"\b[a-z]*\d+[a-z]+\b", model_id.split("/")[-1].lower())
    )
    specs: dict[str, str] = {}
    headers: list[str] = []
    chosen: int | None = None
    for line in body.splitlines():
        if not line.strip().startswith("|"):
            headers, chosen = [], None
            continue
        if re.fullmatch(r"[\s|:\-]+", line):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not headers:
            headers = cells
            if cells[0].lower() not in (
                "property",
                "attribute",
                "parameter",
                "specification",
                "category",
            ):
                continue
            if len(cells) == 2:
                chosen = 1
            else:
                scores = [
                    len(
                        variant_tokens
                        & set(re.findall(r"\b[a-z]*\d+[a-z]+\b", cell.lower()))
                    )
                    for cell in cells[1:]
                ]
                if scores and max(scores) > 0 and scores.count(max(scores)) == 1:
                    chosen = scores.index(max(scores)) + 1
            continue
        if chosen is not None and len(cells) > chosen:
            specs.setdefault(cells[0].strip().lower(), cells[chosen])
    return specs


def media_in(text: str) -> list[str]:
    return [
        name
        for name, pattern in MEDIA_PATTERNS.items()
        if re.search(pattern, text, re.I)
    ]


def declared_modalities(body: str, specs: dict[str, str], direction: str) -> list[str]:
    for key in (
        f"{direction} modalities",
        f"{direction} modality",
        f"{direction} types",
        direction,
    ):
        if key in specs:
            return media_in(specs[key])
    for line in body.splitlines():
        if "|" in line:
            continue
        match = re.match(
            rf"\s*(?:[-*>]\s*)?{direction}(?: modalities| modality| types|s)?\s*:\s*(.+)",
            line,
            re.I,
        )
        if match:
            return media_in(match[1])
    section = re.search(
        rf"^#{{1,4}}\s+{direction} modalities\s*\n+([^#|]+)", body, re.I | re.M
    )
    return media_in(section[1].split("\n\n")[0]) if section else []


def sizes(text: str) -> list[float]:
    return [
        float(match[1]) * SIZE_MULTIPLIERS[match[2].lower()]
        for match in re.finditer(SIZE, text, re.I)
    ]


def size_list_values(text: str) -> list[float]:
    """Give unitless list members the next explicitly stated unit to their right."""
    items: list[re.Match[str]] = list(re.finditer(SIZE_ITEM, text, re.I))
    unit: str | None = None
    values: list[float] = []
    for item in reversed(items):
        if explicit_unit := item[2]:
            unit = explicit_unit.lower()
        if unit is None:
            return []
        values.append(float(item[1]) * SIZE_MULTIPLIERS[unit])
    return values[::-1]


def is_total_size(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 45) : start]
    after = text[end : end + 40]
    return not (
        re.search(
            r"\b(active|activated|activates|effective)(?:\s+parameters?)?\s*[:=-]?\s*$",
            before,
            re.I,
        )
        or re.search(
            r"^[\s-]*(?:parameters?\s+)?(?:per token|active|activated|effective)\b",
            after,
            re.I,
        )
    )


def total_size_matches(text: str) -> list[re.Match[str]]:
    return [
        match
        for match in re.finditer(SIZE_LIST, text, re.I)
        if is_total_size(text, match.start(), match.end())
    ]


def parameter_paragraphs(body: str) -> list[str]:
    paragraphs = []
    lines: list[str] = []
    for raw_line in body.splitlines():
        line = re.sub(r"^(?:>\s*)+", "", raw_line.strip())
        heading = re.match(r"^#{1,6}(?:\s|$)", line)
        boundary = not line or heading or re.match(r"^(?:[-+*]|\d+[.)])\s", line)
        if boundary and lines:
            paragraphs.append(" ".join(lines))
            lines = []
        if heading:
            paragraphs.append(line)
        elif line:
            lines.append(line)
    if lines:
        paragraphs.append(" ".join(lines))
    return paragraphs


def reported_sizes(
    body: str, specs: dict[str, str], architecture: str
) -> tuple[float | None, float | None, float | None]:
    reported: float | None = None
    active: float | None = None
    effective: float | None = None
    candidates: set[float] = set()
    explicit = False
    for key in (
        "total parameters",
        "number of parameters",
        "parameters",
        "parameter count",
    ):
        if values := [
            value
            for match in total_size_matches(specs.get(key, ""))
            for value in size_list_values(match[0])
        ]:
            candidates.update(values)
            explicit = True
            break
    if not explicit:
        label_item = (
            SIZE_LIST
            + r"(?:[ \t]+(?:(?:total|active|activated|effective)(?:[ \t]+parameters?)?|parameters?))?"
        )
        label_values = label_item + r"(?:" + SIZE_SEPARATOR + label_item + r")*"
        total_matches = total_size_matches(body)
        for label in re.finditer(
            r"(?:^|\n)\s*(?:[-*>#]+\s*)?(?:number of |total )?parameters\s*[:\n]\s*"
            r"(?:[~≈]\s*|(?:about|approximately|approx\.?)\s+)?"
            r"(?P<values>" + label_values + r")",
            body,
            re.I,
        ):
            explicit = True
            candidates.update(
                value
                for match in total_matches
                if label.start("values") <= match.start() < label.end("values")
                for value in size_list_values(match[0])
            )
    if not explicit:
        for paragraph in parameter_paragraphs(body):
            for match in re.finditer(
                SIZE_LIST + r"[\s-]*(?:total\s+)?parameters?\b", paragraph, re.I
            ):
                if is_total_size(paragraph, match.start(), match.end()):
                    candidates.update(size_list_values(match[0]))
    if len(candidates) == 1:
        reported = candidates.pop()
    combined = specs.get("effective / active parameters", "")
    if values := sizes(specs.get("active parameters", "") or combined):
        if architecture == "MoE" and not re.search(r"\beffective\b", combined, re.I):
            active = values[0]
        elif re.search(r"\beffective\b", combined, re.I):
            effective = values[0]
    if active is None and architecture != "Dense":
        match = re.search(SIZE + r"\s*(?:active|activated)\b", body, re.I)
        if not match:
            match = re.search(
                r"\b(?:active|activated) parameters\s*[:=]?\s*" + SIZE, body, re.I
            )
        if match:
            active = sizes(match[0])[0]
        else:
            match = re.search(SIZE + r"\s+parameters per token\b", body, re.I)
            if match:
                active = sizes(match[0])[0]
    return reported, active, effective


def config_sections(config: dict[str, Any]) -> list[dict[str, Any]]:
    sections = [config]
    seen = {id(config)}
    for section in sections:
        for key in CONFIG_SECTIONS:
            nested = section.get(key)
            if isinstance(nested, dict) and id(nested) not in seen:
                seen.add(id(nested))
                sections.append(nested)
    return sections


def inferred_task(metadata: dict[str, Any], tags: set[str]) -> str | None:
    if "conversational" in tags:
        return "text-generation"
    tagged_tasks = tags & TASK_PROFILES.keys()
    if len(tagged_tasks) == 1:
        return next(iter(tagged_tasks))
    config = metadata.get("config")
    sections = config_sections(config) if isinstance(config, dict) else []
    if any(section.get("model_type") == "qwen3_tts" for section in sections):
        return "text-to-speech"
    if any(section.get("model_type") == "whisper" for section in sections):
        return "automatic-speech-recognition"
    architectures = [
        architecture
        for section in sections
        if isinstance(section.get("architectures"), list)
        for architecture in section["architectures"]
        if isinstance(architecture, str)
    ]
    if any(name.endswith(("ForCausalLM", "LMHeadModel")) for name in architectures):
        return "text-generation"
    if any(name.endswith("ForConditionalGeneration") for name in architectures):
        return "conditional-generation"
    return VERIFIED_MODEL_TASKS.get(metadata.get("id", ""))


def architecture_kind(
    metadata: dict[str, Any],
    body: str,
    specs: dict[str, str],
    model_type: str,
    tags: set[str],
    complete_config: bool = False,
) -> str:
    moe_pattern = r"\b(?:moe|mixture[ -]of[ -]experts)\b"
    config = metadata.get("config") or {}
    config = config if isinstance(config, dict) else {}
    expert_counts = []
    expert_pool_counts = []
    sections = config_sections(config)
    if any(section.get("enable_moe_block") is True for section in sections):
        return "MoE"
    for section in sections:
        if section.get("enable_moe_block") is False:
            continue
        expert_counts.extend(
            section[key]
            for key in (
                "num_experts",
                "num_local_experts",
                "n_routed_experts",
                "num_experts_per_tok",
                "num_experts_per_token",
                "experts_per_token",
                "top_k_experts",
                "mova_num_experts",
                "mova_num_experts_per_tok",
            )
            if type(section.get(key)) in (int, float)
        )
        expert_pool_counts.extend(
            section[key]
            for key in (
                "num_experts",
                "num_local_experts",
                "n_routed_experts",
                "mova_num_experts",
            )
            if type(section.get(key)) in (int, float)
        )
    config_names = " ".join(
        str(section.get("architectures", []))
        + " "
        + str(section.get("model_type", ""))
        + " "
        + str(section.get("_class_name", ""))
        for section in sections
        if section.get("enable_moe_block") is not False
    )
    if (
        any(count > 1 for count in expert_counts)
        or "moe" in config_names.lower()
        or "moe" in tags
    ):
        return "MoE"
    if expert_pool_counts and all(0 <= count <= 1 for count in expert_pool_counts):
        return "Dense"
    has_expert_fields = any(
        ("expert" in key.lower() or "moe" in key.lower()) and bool(value)
        for section in sections
        for key, value in section.items()
        if section.get("enable_moe_block") is not False
    )
    known_dense = any(
        section.get("model_type") in DENSE_MODEL_TYPES
        or section.get("_class_name") in DENSE_DIFFUSION_CLASSES
        or section.get("enable_moe_block") is False
        or (
            section.get("_class_name") == "WanModel"
            and section.get("model_type") == "ti2v"
        )
        or (
            isinstance(section.get("architectures"), list)
            and "LlamaForCausalLM" in section["architectures"]
        )
        for section in sections
    )
    dense_pipeline = any(
        f"diffusers:{name.lower()}" in tags for name in DENSE_DIFFUSION_CLASSES
    )
    if not has_expert_fields and (dense_pipeline or (complete_config and known_dense)):
        return "Dense"
    if not has_expert_fields and metadata.get("id") in VERIFIED_DENSE_CHECKPOINTS:
        return "Dense"
    selected = (
        specs.get("model type", "")
        or specs.get("architecture", "")
        or specs.get("model architecture", "")
    )
    if re.search(moe_pattern, selected, re.I):
        return "MoE"
    if re.search(r"\bdense\b", selected, re.I):
        return "Dense"
    has_moe = bool(re.search(moe_pattern, body, re.I))
    has_dense = bool(
        re.search(
            r"\bdense(?:[\s,-]+(?:single-stream|causal|decoder-only|autoregressive|hybrid|language|flow|diffusion|\d+(?:\.\d+)?\s*[bmt])){0,4}[\s,-]+(?:transformer|model|architecture|backbone|network)\b",
            body,
            re.I,
        )
    )
    if has_moe and has_dense:
        return "unknown"
    if has_moe:
        return "MoE"
    return (
        "Dense" if has_dense or (known_dense and not has_expert_fields) else "unknown"
    )


def describe_model(
    metadata: dict[str, Any],
    card: str = "",
    model_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if model_config is not None:
        hub_config = metadata.get("config")
        metadata = {
            **metadata,
            "config": {
                **(hub_config if isinstance(hub_config, dict) else {}),
                **(
                    model_config.get("transformer_config", {})
                    or model_config.get("unet_config", {})
                ),
                **model_config,
            },
        }
    model_id = metadata["id"]
    card_data = metadata.get("cardData") or {}
    card_data = card_data if isinstance(card_data, dict) else {}
    tags = {
        tag.lower()
        for tag in metadata_list(metadata.get("tags"))
        if isinstance(tag, str)
    }
    tags.update(
        tag.lower()
        for tag in metadata_list(card_data.get("tags"))
        if isinstance(tag, str)
    )
    task = metadata.get("pipeline_tag") or card_data.get("pipeline_tag")
    library = metadata.get("library_name") or card_data.get("library_name")
    evidence = []
    if model_config is not None:
        evidence.append(
            "Diffusion model index/component configuration inspected for architecture evidence"
            if isinstance(model_config.get("model_index"), dict)
            else "Full config.json inspected for architecture evidence"
        )
    if task not in TASK_PROFILES:
        inferred = inferred_task(metadata, tags)
        if inferred:
            task = inferred
            evidence.append(
                f"Task inferred from task tags, configuration or verified publisher source: {task}"
            )
    if task in TASK_PROFILES:
        kind, purpose, inputs, outputs, multimodal = TASK_PROFILES[task]
        evidence.append(f"Hub pipeline_tag: {task}")
    elif library in ("sentence-transformers", "sentence_transformers") or tags & {
        "sentence-transformers",
        "embeddings",
        "embedding",
        "colbert",
        "colpali",
        "colqwen",
        "multi-vector",
    }:
        kind, purpose, inputs, outputs, multimodal = (
            "embedding",
            "Embeddings for retrieval and similarity",
            [],
            ["embeddings"],
            None,
        )
        evidence.append("Embedding library/tags")
    else:
        kind, purpose, inputs, outputs, multimodal = (
            "unknown",
            "Purpose not established from available metadata",
            [],
            [],
            None,
        )
    inputs, outputs = list(inputs), list(outputs)
    body = plain_card(card)
    intro = introduction(body)
    specs = specification_table(body, model_id)
    for direction in ("input", "output"):
        declared = declared_modalities(body, specs, direction)
        if declared:
            if direction == "input":
                inputs = declared
            else:
                outputs = declared
            evidence.append(f"Model-card {direction} modality declaration")
    specialization = (
        "general-purpose"
        if task
        in (
            "text-generation",
            "image-text-to-text",
            "text2text-generation",
            "any-to-any",
        )
        else task or "unknown"
    )
    medical_claim = any(
        re.search(
            r"\b(?:trained|designed|specialized|fine-tuned|intended)\b[^\n]{0,160}\b(?:medical|healthcare|biomedical)\b",
            sentence,
            re.I,
        )
        and not re.search(r"\b(?:benchmarks?|evaluat\w*)\b", sentence, re.I)
        for sentence in re.split(r"[.!?\n]", intro)
    )
    if medical_claim or tags & {"medical", "healthcare", "biomedical"}:
        specialization = "medical/healthcare"
        purpose = (
            "Medical text and multimodal understanding"
            if kind == "generative"
            else "Medical-domain " + purpose.lower()
        )
        evidence.append("Medical-domain description in model card/tags")
    elif re.search(r"\bSVG\b", intro) and re.search(
        r"\b(generat\w*|redraw\w*|convert\w*|projection)\b", intro, re.I
    ):
        specialization, purpose = (
            "vector graphics/SVG",
            "Convert images into editable SVG vector graphics",
        )
        outputs = ["SVG/code"]
        evidence.append("SVG-generation description in model card")
    elif kind == "generative" and "video" in outputs:
        specialization = "video generation"
    elif kind == "generative" and tags & {"coding", "code-generation", "code"}:
        specialization, purpose = (
            "coding/agentic",
            "Software engineering, coding and agentic workflows",
        )
        evidence.append("Coding tags")
    elif kind == "generative" and re.search(
        r"\b(?:model for software engineering|coding model|specialized (?:in|for) coding)\b",
        intro,
        re.I,
    ):
        specialization, purpose = (
            "coding/agentic",
            "Software engineering, coding and agentic workflows",
        )
        evidence.append("Specialized coding description in model card")
    elif kind == "generative" and specialization == "general-purpose":
        capabilities = []
        if re.search(r"\b(reasoning|reasoning_effort)\b", intro, re.I):
            capabilities.append("reasoning")
        if re.search(r"\b(coding|code generation|software engineering)\b", intro, re.I):
            capabilities.append("coding")
        if (
            re.search(r"\b(agentic|tool-use|tool use|tool-calling)\b", intro, re.I)
            or "tool-calling" in tags
        ):
            capabilities.append("tool use")
        if capabilities:
            purpose += "; " + ", ".join(capabilities)
    if (
        kind == "generative"
        and "video" in outputs
        and (
            "audio-video-generation" in tags
            or "synchronized-audio-video" in tags
            or re.search(
                r"\b(?:generate video with native.*audio|generates? (?:audio and video|video and audio))\b",
                intro,
                re.I,
            )
        )
    ):
        if "audio" not in outputs:
            outputs.append("audio")
        purpose = "Video generation with synchronized audio"
        specialization = "video/audio generation"
        evidence.append("Native video/audio generation description or tags")
    if re.search(
        r"\b(?:inputs?|contexts?) (?:composed of|include|including).*text.*images?.*video.*audio",
        intro,
        re.I,
    ):
        inputs = ["text", "vision", "audio", "video"]
        evidence.append("Explicit text/image/video/audio input description")
    if (
        kind == "embedding"
        and not inputs
        and library in ("sentence-transformers", "sentence_transformers")
    ):
        inputs = ["text"]
    if (
        len(set(inputs) & set(MEDIA_PATTERNS)) > 1
        or tags & {"multimodal", "vision-language", "vision-language-model"}
        or re.search(
            r"\b(?:multimodal|multi-modal|omni-modal) (?:model|system)\b", intro, re.I
        )
    ):
        multimodal = True
    elif multimodal is None and len(set(inputs) & set(MEDIA_PATTERNS)) == 1:
        multimodal = False
    architecture = architecture_kind(
        metadata, intro, specs, kind, tags, complete_config=model_config is not None
    )
    verified_source = (
        VERIFIED_DENSE_CHECKPOINTS.get(model_id) if architecture == "Dense" else None
    )
    if verified_source:
        evidence.append("Published implementation statically verified as Dense")
    vector_type = "not_applicable"
    if kind == "embedding":
        embedding_intro = intro.lower()
        if tags & {
            "colbert",
            "colpali",
            "colqwen",
            "multi-vector",
            "multivector",
            "late-interaction",
        } or re.search(
            r"\b(?:multi[ -]?vector|multiple vectors|late[ -]interaction|token[ -]level embeddings)\b",
            embedding_intro,
        ):
            vector_type = "multi-vector"
        elif re.search(
            r"\b(?:single[ -]vector|one vector per|single embedding per|mean pooling|average pooling|cls pooling|pooled embedding|maps sentences and paragraphs to .*dense vector space)\b",
            embedding_intro,
        ):
            vector_type = "single-vector"
        else:
            vector_type = "unknown"
    narrative = "\n".join(
        line for line in intro.splitlines() if not line.strip().startswith("|")
    )
    reported, active, effective = reported_sizes(narrative, specs, architecture)
    tensors = metadata.get("safetensors") or {}
    total = tensors.get("total") if isinstance(tensors, dict) else None
    stored = (
        total / 1e9
        if isinstance(total, (int, float)) and math.isfinite(total) and total > 0
        else None
    )
    config = metadata.get("config") or {}
    quantized = isinstance(config, dict) and bool(config.get("quantization_config"))
    quantized = quantized or bool(
        tags & {"gguf", "gptq", "awq", "4-bit", "8-bit", "fp4", "nvfp4", "mxfp4"}
    )
    parameters = reported if reported is not None else stored
    parameter_source = (
        "publisher model card"
        if reported is not None
        else (
            "Hub safetensors element count (approximation)"
            if parameters is not None
            else "unknown"
        )
    )
    additional = []
    if kind == "generative":
        additional.append(f"Architecture: {architecture}")
    if kind == "embedding":
        additional.append(f"Embedding output: {vector_type}")
    if active is not None:
        additional.append(
            f"{active:g}B active parameters per token (publisher-reported)"
        )
    if effective is not None:
        additional.append(
            f"{effective:g}B effective parameters (not a total/active count)"
        )
    if multimodal is not None:
        additional.append("Multimodal" if multimodal else "Single-modality inputs")
    else:
        additional.append("Multimodality unknown")
    if (
        reported is not None
        and stored is not None
        and abs(stored - reported) / max(reported, 0.001) > 0.1
    ):
        additional.append(
            f"Stored tensors: {stored:.3f}B elements; differs from publisher count (auxiliary modules/packing/counting conventions)"
        )
    if parameters is None:
        additional.append("Parameter size unavailable")
    elif reported is None:
        additional.append("Using Hub-reported model size from stored tensor elements")
        if quantized:
            additional.append(
                "Quantized checkpoint: Hub-displayed size may differ from the logical parameter count because of packing/scales"
            )
    if not card:
        additional.append("Model card unavailable; metadata-only description")
    return {
        "model_type": kind,
        "purpose": purpose,
        "specialization": specialization,
        "modalities": list(
            dict.fromkeys(name for name in inputs + outputs if name in MEDIA_PATTERNS)
        ),
        "input_modalities": inputs,
        "output_modalities": outputs,
        "is_multimodal": multimodal,
        "parameters_b": round(parameters, 4) if parameters is not None else None,
        "active_parameters_b": round(active, 4) if active is not None else None,
        "effective_parameters_b": (
            round(effective, 4) if effective is not None else None
        ),
        "stored_tensor_elements_b": round(stored, 4) if stored is not None else None,
        "parameter_count_source": parameter_source,
        "architecture": architecture,
        "embedding_vector_type": vector_type,
        "additional_info": "; ".join(additional),
        "profile_evidence": evidence,
        "profile_sources": [f"https://huggingface.co/api/models/{model_id}"]
        + ([f"https://huggingface.co/{model_id}/blob/main/README.md"] if card else [])
        + ([verified_source] if verified_source else [])
        + (
            [
                f"https://huggingface.co/{model_id}/blob/main/{filename}"
                for filename in (
                    ["model_index.json"]
                    + [
                        f"{component}/config.json"
                        for component in ("transformer", "unet")
                        if isinstance(model_config.get(f"{component}_config"), dict)
                    ]
                    if isinstance(model_config.get("model_index"), dict)
                    else ["config.json"]
                )
            ]
            if model_config is not None
            else []
        ),
    }
