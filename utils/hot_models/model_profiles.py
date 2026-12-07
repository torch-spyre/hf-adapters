"""Conservative, evidence-based descriptions of a checkpoint's role and size."""

from __future__ import annotations

import html
import math
import re
from typing import Any

TASK_PROFILES = {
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
MEDIA_PATTERNS = {
    "text": r"\b(text|texts|language|sentences?|documents?)\b",
    "vision": r"\b(images?|vision|visual|pictures?|volumes?)\b",
    "audio": r"\b(audio|speech|sound|voice)\b",
    "video": r"\b(videos?|clips?)\b",
}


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
    multipliers = {
        "t": 1000,
        "trillion": 1000,
        "b": 1,
        "billion": 1,
        "m": 0.001,
        "million": 0.001,
    }
    return [
        float(match[1]) * multipliers[match[2].lower()]
        for match in re.finditer(SIZE, text)
    ]


def reported_sizes(
    body: str, specs: dict[str, str], architecture: str
) -> tuple[float | None, float | None, float | None]:
    reported = active = effective = None
    for key in (
        "total parameters",
        "number of parameters",
        "parameters",
        "parameter count",
    ):
        if values := sizes(specs.get(key, "")):
            reported = values[0]
            break
    if reported is None:
        label = re.search(
            r"(?:^|\n)\s*(?:[-*>#]+\s*)?(?:number of |total )?parameters\s*[:\n]\s*([^\n]+)",
            body,
            re.I,
        )
        if label and (values := sizes(label[1])):
            reported = values[0]
    if reported is None:
        for match in re.finditer(SIZE + r"[\s-]*parameters?\b", body, re.I):
            before = body[max(0, match.start() - 45) : match.start()]
            after = body[match.end() : match.end() + 30]
            if re.search(
                r"\b(active|activated|activates|effective)\b[^.!?]*$", before, re.I
            ) or re.search(r"^\s*(?:per token|active|activated)", after, re.I):
                continue
            reported = sizes(match[0])[0]
            break
    combined = specs.get("effective / active parameters", "")
    if values := sizes(specs.get("active parameters", "") or combined):
        if architecture == "MoE" and not re.search(r"\beffective\b", combined, re.I):
            active = values[0]
        elif re.search(r"\beffective\b", combined, re.I):
            effective = values[0]
    if active is None and architecture != "dense":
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


def architecture_kind(
    metadata: dict[str, Any],
    body: str,
    specs: dict[str, str],
    model_type: str,
    tags: set[str],
) -> str:
    if model_type != "generative":
        return "not_applicable"
    selected = specs.get("model type", "") or specs.get("architecture", "")
    moe_pattern = r"\b(?:moe|mixture[ -]of[ -]experts)\b"
    if re.search(moe_pattern, selected, re.I):
        return "MoE"
    if re.search(r"\bdense\b", selected, re.I):
        return "dense"
    config = metadata.get("config") or {}
    config = config if isinstance(config, dict) else {}
    expert_counts = []
    expert_pool_counts = []
    for section in (config, config.get("text_config", {})):
        if not isinstance(section, dict):
            continue
        expert_counts.extend(
            section[key]
            for key in (
                "num_experts",
                "num_local_experts",
                "n_routed_experts",
                "num_experts_per_tok",
            )
            if isinstance(section.get(key), (int, float))
        )
        expert_pool_counts.extend(
            section[key]
            for key in ("num_experts", "num_local_experts", "n_routed_experts")
            if isinstance(section.get(key), (int, float))
        )
    config_names = (
        str(config.get("architectures", [])) + " " + str(config.get("model_type", ""))
    )
    if (
        any(count > 1 for count in expert_counts)
        or "moe" in config_names.lower()
        or "moe" in tags
    ):
        return "MoE"
    if expert_pool_counts and all(count <= 1 for count in expert_pool_counts):
        return "dense"
    has_moe = bool(re.search(moe_pattern, body, re.I))
    has_dense = bool(
        re.search(
            r"\bdense[, -]+(?:single-stream[, -]+)?(?:transformer|model|architecture)\b",
            body,
            re.I,
        )
    )
    if has_moe and has_dense:
        return "unknown"
    return "MoE" if has_moe else "dense" if has_dense else "unknown"


def describe_model(metadata: dict[str, Any], card: str = "") -> dict[str, Any]:
    model_id = metadata["id"]
    card_data = metadata.get("cardData") or {}
    card_data = card_data if isinstance(card_data, dict) else {}
    tags = {tag.lower() for tag in metadata.get("tags", []) if isinstance(tag, str)}
    tags.update(
        tag.lower() for tag in card_data.get("tags", []) if isinstance(tag, str)
    )
    task = metadata.get("pipeline_tag") or card_data.get("pipeline_tag")
    library = metadata.get("library_name") or card_data.get("library_name")
    evidence = []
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
    architecture = architecture_kind(metadata, intro, specs, kind, tags)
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
        + ([f"https://huggingface.co/{model_id}/blob/main/README.md"] if card else []),
    }
