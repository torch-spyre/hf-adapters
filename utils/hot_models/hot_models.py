"""Rank Hugging Face base checkpoints, including momentum from their derivatives."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from model_profiles import describe_model, metadata_list
from wiki_publish import RANKING_PAGE, publish_wiki, render_wiki_page

API_URL = "https://huggingface.co/api/models"
FIELDS = (
    "author",
    "likes",
    "downloads",
    "trendingScore",
    "createdAt",
    "tags",
    "cardData",
    "baseModels",
    "pipeline_tag",
)
WEIGHTS = {
    "trending": 0.35,
    "downloads": 0.20,
    "likes": 0.10,
    "recency": 0.15,
    "ecosystem": 0.20,
}
RELATION_WEIGHTS = {"quantized": 0.35, "adapter": 0.8, "merge": 0.5, "finetune": 1.0}
MODEL_ID = re.compile(r"^[\w.-]+/[\w.-]+$")
GENERAL_TASKS = {
    "text-generation",
    "text2text-generation",
    "image-text-to-text",
    "any-to-any",
}
SPECIALIST_TASKS = {
    "image": {
        "text-to-image",
        "image-to-image",
        "image-text-to-image",
        "unconditional-image-generation",
        "image-segmentation",
        "mask-generation",
        "object-detection",
        "depth-estimation",
        "image-classification",
        "human-pose-estimation",
    },
    "audio": {
        "automatic-speech-recognition",
        "audio-classification",
        "audio-to-audio",
        "text-to-audio",
        "text-to-speech",
        "voice-activity-detection",
    },
    "video": {
        "text-to-video",
        "image-to-video",
        "image-text-to-video",
        "video-to-video",
        "video-classification",
    },
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_date(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
    except ValueError:
        return None


def number(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, result) if math.isfinite(result) else 0.0


@dataclass(frozen=True)
class Model:
    model_id: str
    author: str
    created_at: datetime | None
    likes: int
    downloads: int
    trending: float
    task: str | None
    bases: tuple[str, ...]
    relation: str
    missing_fields: tuple[str, ...]

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> Model:
        model_id = data["id"]
        card = data.get("cardData")
        card = card if isinstance(card, dict) else {}
        tags = metadata_list(data.get("tags"))
        bases: set[str] = set()
        card_bases = card.get("base_model", [])
        if isinstance(card_bases, str):
            card_bases = [card_bases]
        if isinstance(card_bases, list):
            bases.update(
                base
                for base in card_bases
                if isinstance(base, str) and MODEL_ID.fullmatch(base)
            )
        metadata = data.get("baseModels") or {}
        relation = card.get("base_model_relation")
        if isinstance(metadata, dict):
            relation = relation or metadata.get("relation")
            metadata = metadata.get("models")
        for base in metadata_list(metadata):
            base_id = base.get("id") if isinstance(base, dict) else base
            if isinstance(base_id, str) and MODEL_ID.fullmatch(base_id):
                bases.add(base_id)
        tag_relations: set[str] = set()
        for tag in tags:
            if not isinstance(tag, str) or not tag.startswith("base_model:"):
                continue
            pieces = tag.split(":", 2)
            base_id = pieces[-1]
            if MODEL_ID.fullmatch(base_id):
                bases.add(base_id)
                if len(pieces) == 3:
                    tag_relations.add(pieces[1])
        if not relation:
            relation = next(
                (kind for kind in RELATION_WEIGHTS if kind in tag_relations), None
            )
        if not relation and "gguf" in tags:
            relation = "quantized"
        bases.discard(model_id)
        return cls(
            model_id=model_id,
            author=data.get("author") or model_id.split("/", 1)[0],
            created_at=parse_date(data.get("createdAt")),
            likes=int(number(data.get("likes"))),
            downloads=int(number(data.get("downloads"))),
            trending=number(data.get("trendingScore")),
            task=data.get("pipeline_tag") or card.get("pipeline_tag"),
            bases=tuple(sorted(bases)),
            relation=relation if isinstance(relation, str) else "unknown",
            missing_fields=tuple(
                field
                for field in ("likes", "downloads", "trendingScore", "createdAt")
                if data.get(field) is None
            ),
        )

    def age_days(self, now: datetime) -> float | None:
        return (
            max(0.0, (now - self.created_at).total_seconds() / 86400)
            if self.created_at
            else None
        )

    def daily_download_proxy(self, now: datetime) -> float:
        age = self.age_days(now)
        return self.downloads / max(1.0, min(30.0, age if age is not None else 30.0))


class HubClient:
    def __init__(self, cache_dir: Path, refresh: bool, ttl: float, workers: int):
        self.cache_dir = cache_dir
        self.refresh = refresh
        self.ttl = ttl
        self.aliases: dict[str, str] = {}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        headers = {"User-Agent": "hot-models/0.1.0"}
        if token := os.environ.get("HF_TOKEN"):
            headers["Authorization"] = f"Bearer {token}"
        self.http = httpx.Client(
            headers=headers,
            timeout=30.0,
            limits=httpx.Limits(
                max_connections=workers, max_keepalive_connections=workers
            ),
        )

    def close(self) -> None:
        self.http.close()

    @staticmethod
    def validate_url(url: str) -> None:
        parsed = urlsplit(url)
        allowed_path = (
            parsed.path.startswith("/api/models")
            or parsed.path.startswith("/api/resolve-cache/models/")
            or re.fullmatch(
                r"/[\w.-]+/[\w.-]+/resolve/(?:main|[0-9a-f]+)/(?:README\.md|model_index\.json|(?:transformer/|unet/)?config\.json)",
                parsed.path,
            )
        )
        if (
            parsed.scheme != "https"
            or parsed.netloc != "huggingface.co"
            or not allowed_path
        ):
            raise ValueError(
                "Refusing a redirect/pagination URL outside the Hugging Face models API"
            )

    def get(
        self,
        url: str,
        params: list[tuple[str, str]] | None = None,
        *,
        text: bool = False,
    ) -> tuple[Any, str | None]:
        self.validate_url(url)
        cache_key = hashlib.sha256(
            json.dumps(
                [url, params, "text"] if text else [url, params], sort_keys=True
            ).encode()
        ).hexdigest()
        cache_path = self.cache_dir / f"{cache_key}.json"
        if not self.refresh and cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text())
                age = time.time() - cached["fetched_at"]
                if 0 <= age < self.ttl:
                    return cached["data"], cached["next"]
            except (OSError, ValueError, KeyError, TypeError):
                pass
        for attempt in range(4):
            try:
                response = self.http.get(url, params=params)
                for _ in range(5):
                    if response.status_code not in (301, 302, 303, 307, 308):
                        break
                    location = response.headers.get("Location")
                    if not location:
                        break
                    redirected_url = response.url.join(location)
                    self.validate_url(str(redirected_url))
                    redirected_params = (
                        None
                        if redirected_url.query
                        else list(response.request.url.params.multi_items())
                    )
                    response = self.http.get(redirected_url, params=redirected_params)
                if response.status_code in (301, 302, 303, 307, 308):
                    raise ValueError("Unresolvable Hugging Face redirect chain")
            except httpx.TransportError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < 3:
                    retry_after = response.headers.get("Retry-After", "")
                    try:
                        delay = float(retry_after)
                    except ValueError:
                        try:
                            delay = (
                                parsedate_to_datetime(retry_after) - utc_now()
                            ).total_seconds()
                        except (TypeError, ValueError, OverflowError):
                            delay = 2**attempt
                    time.sleep(min(60, max(1, delay)))
                    continue
            response.raise_for_status()
            data = response.text[:200000] if text else response.json()
            next_url = response.links.get("next", {}).get("url")
            cache_path.write_text(
                json.dumps({"fetched_at": time.time(), "data": data, "next": next_url})
            )
            return data, next_url
        raise RuntimeError("Hugging Face retries exhausted")

    def list_models(
        self, sort: str, limit: int, filters: tuple[str, ...] = ()
    ) -> tuple[list[Model], bool]:
        params = [("sort", sort), ("direction", "-1"), ("limit", str(min(limit, 500)))]
        params.extend(("expand[]", field) for field in FIELDS)
        params.extend(("filter", value) for value in filters)
        models: list[Model] = []
        seen: set[str] = set()
        seen_pages: set[str] = set()
        url: str | None = API_URL
        while url:
            if url in seen_pages:
                raise ValueError("Repeated pagination URL from Hugging Face")
            seen_pages.add(url)
            data, next_url = self.get(url, params)
            if not isinstance(data, list):
                raise ValueError("Expected a model list from Hugging Face")
            for position, item in enumerate(data):
                model = Model.from_api(item)
                if model.model_id in seen:
                    continue
                seen.add(model.model_id)
                models.append(model)
                if len(models) >= limit:
                    return models, next_url is not None or position + 1 < len(data)
            url, params = next_url, None
        return models, False

    def model(self, model_id: str) -> Model:
        if not MODEL_ID.fullmatch(model_id):
            raise ValueError(f"Invalid model ID: {model_id}")
        data, _ = self.get(
            f"{API_URL}/{quote(model_id, safe='/')}",
            [("expand[]", field) for field in FIELDS],
        )
        model = Model.from_api(data)
        if model.model_id != model_id:
            self.aliases[model_id] = model.model_id
        return model

    def profile_metadata(self, model_id: str) -> dict[str, Any]:
        if not MODEL_ID.fullmatch(model_id):
            raise ValueError(f"Invalid model ID: {model_id}")
        data, _ = self.get(
            f"{API_URL}/{quote(model_id, safe='/')}",
            [("expand[]", field) for field in (*FIELDS, "config", "safetensors")],
        )
        return data

    def model_card(self, model_id: str) -> str:
        if not MODEL_ID.fullmatch(model_id):
            raise ValueError(f"Invalid model ID: {model_id}")
        card, _ = self.get(
            f"https://huggingface.co/{quote(model_id, safe='/')}/resolve/main/README.md",
            text=True,
        )
        return card

    def model_config(self, model_id: str) -> dict[str, Any]:
        if not MODEL_ID.fullmatch(model_id):
            raise ValueError(f"Invalid model ID: {model_id}")
        root = f"https://huggingface.co/{quote(model_id, safe='/')}/resolve/main"
        try:
            config, _ = self.get(f"{root}/config.json")
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 404:
                raise
            index, _ = self.get(f"{root}/model_index.json")
            if not isinstance(index, dict):
                raise ValueError("Model model_index.json must contain a JSON object")
            config = {"model_index": index}
            for component in ("transformer", "unet"):
                if index.get(component):
                    try:
                        component_config, _ = self.get(
                            f"{root}/{component}/config.json"
                        )
                    except httpx.HTTPStatusError as component_error:
                        if component_error.response.status_code != 404:
                            raise
                        continue
                    if not isinstance(component_config, dict):
                        raise ValueError(
                            "Model component config must contain a JSON object"
                        )
                    config[f"{component}_config"] = component_config
                    break
        if not isinstance(config, dict):
            raise ValueError("Model config.json must contain a JSON object")
        return config


def parallel_results(
    function: Any, jobs: list[Any], workers: int
) -> list[tuple[Any, Any, Exception | None]]:
    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(function, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                results.append((job, future.result(), None))
            except (httpx.HTTPError, ValueError, KeyError, OSError) as error:
                results.append((job, None, error))
    return results


def normalize_bases(models: dict[str, Model], aliases: dict[str, str]) -> None:
    for model_id, model in list(models.items()):
        normalized = set()
        for base in model.bases:
            visited: set[str] = set()
            while base in aliases and base not in visited:
                visited.add(base)
                base = aliases[base]
            if base != model_id:
                normalized.add(base)
        bases = tuple(sorted(normalized))
        if bases != model.bases:
            models[model_id] = replace(model, bases=bases)


def fetch_ancestors(
    client: HubClient, models: dict[str, Model], workers: int, warnings: list[str]
) -> None:
    attempted: set[str] = set()
    for _ in range(8):
        normalize_bases(models, client.aliases)
        missing = sorted(
            {
                base
                for model in models.values()
                for base in model.bases
                if base not in models and base not in attempted
            }
        )
        if not missing:
            return
        attempted.update(missing)
        for model_id, model, error in parallel_results(client.model, missing, workers):
            if error:
                detail = (
                    f"HTTP {error.response.status_code}"
                    if isinstance(error, httpx.HTTPStatusError)
                    else type(error).__name__
                )
                warnings.append(f"Unresolved ancestor {model_id}: {detail}")
            else:
                models[model.model_id] = model
    normalize_bases(models, client.aliases)
    if any(
        base not in models and base not in attempted
        for model in models.values()
        for base in model.bases
    ):
        warnings.append(
            "Ancestor traversal stopped at eight generations; lineage may be incomplete."
        )


def resolve_lineage(
    models: dict[str, Model],
) -> tuple[dict[str, frozenset[str]], list[str]]:
    resolved: dict[str, frozenset[str]] = {}
    warnings: set[str] = set()

    def visit(model_id: str, stack: tuple[str, ...]) -> frozenset[str]:
        if model_id in resolved:
            return resolved[model_id]
        if model_id in stack:
            cycle = stack[stack.index(model_id) :]
            warnings.add("Cyclic base-model metadata: " + ", ".join(sorted(cycle)))
            return frozenset({min(cycle)})
        if len(stack) >= 32:
            warnings.add(f"Lineage depth limit reached for {model_id}")
            return frozenset({model_id})
        model = models[model_id]
        parents = [base for base in model.bases if base in models]
        if len(parents) != len(model.bases):
            warnings.add(
                f"Incomplete lineage for {model_id}: at least one base could not be fetched"
            )
        roots = (
            frozenset().union(*(visit(base, stack + (model_id,)) for base in parents))
            if parents
            else frozenset({model_id})
        )
        resolved[model_id] = roots
        return roots

    for model_id in sorted(models):
        visit(model_id, ())
    return resolved, sorted(warnings)


def root_rows(
    models: dict[str, Model],
    lineage: dict[str, frozenset[str]],
    now: datetime,
    window_days: int,
    root_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    members: dict[str, list[Model]] = defaultdict(list)
    for model_id, roots in lineage.items():
        for root_id in roots:
            if root_ids is None or root_id in root_ids:
                members[root_id].append(models[model_id])
    rows = []
    for root_id, family in sorted(members.items()):
        root = models[root_id]
        derivatives = [model for model in family if model.model_id != root_id]
        official = [
            model
            for model in family
            if model.author.casefold() == root.author.casefold()
        ]
        dated = [
            model.created_at
            for model in official
            if model.created_at is not None and model.created_at <= now
        ]
        first_seen = min(dated) if dated else None
        age = (
            max(0.0, (now - first_seen).total_seconds() / 86400) if first_seen else None
        )
        authors: dict[str, float] = defaultdict(float)
        recent_derivatives = []
        weighted_downloads = float(root.downloads)
        daily_downloads = root.daily_download_proxy(now)
        weighted_likes = float(root.likes)
        trending = root.trending
        for derivative in derivatives:
            share = 1 / len(lineage[derivative.model_id])
            relation_weight = RELATION_WEIGHTS.get(derivative.relation, 0.6)
            weighted_downloads += derivative.downloads * relation_weight * share
            daily_downloads += (
                derivative.daily_download_proxy(now) * relation_weight * share
            )
            weighted_likes += derivative.likes * 0.25 * share
            trending = max(trending, derivative.trending * 0.9 * share)
            derivative_age = derivative.age_days(now)
            if (
                derivative_age is None
                or derivative.created_at > now
                or derivative_age > window_days
            ):
                continue
            recent_derivatives.append(derivative)
            if derivative.author.casefold() == root.author.casefold():
                continue
            engagement = (
                1.0
                if derivative.likes or derivative.downloads or derivative.trending
                else 0.1
            )
            authors[derivative.author.casefold()] += (
                relation_weight * share * engagement * 2 ** (-derivative_age / 30)
            )
        ecosystem = sum(math.sqrt(total) for total in authors.values())
        representative = max(
            official, key=lambda model: (model.trending, model.likes, model.model_id)
        )
        rows.append(
            {
                "model_id": root_id,
                "representative_id": representative.model_id,
                "url": f"https://huggingface.co/{root_id}",
                "task": root.task,
                "created_at": root.created_at.isoformat() if root.created_at else None,
                "first_official_repo_created_at": (
                    first_seen.isoformat() if first_seen else None
                ),
                "age_days": round(age, 2) if age is not None else None,
                "base_likes": root.likes,
                "base_downloads_30d": root.downloads,
                "base_trending_score": root.trending,
                "family_trending_score": trending,
                "family_downloads_30d_observed": root.downloads
                + sum(model.downloads for model in derivatives),
                "weighted_downloads_30d": weighted_downloads,
                "download_rate_proxy": daily_downloads,
                "weighted_likes": weighted_likes,
                "derived_models_observed": len(derivatives),
                "recent_derived_models_observed": len(recent_derivatives),
                "recent_external_authors_observed": len(authors),
                "ecosystem_raw": ecosystem,
                "raw_signals": {
                    "trending": trending,
                    "downloads": daily_downloads,
                    "likes": weighted_likes,
                    "recency": 2 ** (-age / 30) if age is not None else 0.0,
                    "ecosystem": ecosystem,
                },
                "missing_base_fields": list(root.missing_fields),
                "derivative_examples": [
                    {
                        "model_id": model.model_id,
                        "relation": model.relation,
                        "created_at": (
                            model.created_at.isoformat() if model.created_at else None
                        ),
                        "likes": model.likes,
                        "downloads_30d": model.downloads,
                        "trending_score": model.trending,
                        "base_models": list(model.bases),
                    }
                    for model in sorted(
                        derivatives,
                        key=lambda model: (
                            -model.trending,
                            -model.downloads,
                            model.model_id,
                        ),
                    )[:10]
                ],
            }
        )
    return rows


def rank_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    maxima = {
        signal: max((math.log1p(row["raw_signals"][signal]) for row in rows), default=0)
        for signal in WEIGHTS
        if signal != "recency"
    }
    for row in rows:
        normalized = {
            signal: (
                row["raw_signals"][signal]
                if signal == "recency"
                else (
                    math.log1p(row["raw_signals"][signal]) / maxima[signal]
                    if maxima[signal]
                    else 0.0
                )
            )
            for signal in WEIGHTS
        }
        row["normalized_signals"] = normalized
        row["score_breakdown"] = {
            signal: round(100 * WEIGHTS[signal] * normalized[signal], 4)
            for signal in WEIGHTS
        }
        row["score"] = round(
            sum(100 * WEIGHTS[signal] * normalized[signal] for signal in WEIGHTS), 4
        )
    rows.sort(
        key=lambda row: (-row["score"], -row["family_trending_score"], row["model_id"])
    )
    for position, row in enumerate(rows, 1):
        row["rank"] = position
    return rows


def select_shortlist(rows: list[dict[str, Any]], limit: int, mode: str) -> set[str]:
    preferred = []
    if mode == "general-first":
        preferred = [
            row["model_id"] for row in rows if row.get("task") in GENERAL_TASKS
        ][: math.ceil(limit * 0.75)]
    chosen = set(preferred)
    for row in rows:
        if len(chosen) >= limit:
            break
        chosen.add(row["model_id"])
    return chosen


def preference_group(row: dict[str, Any]) -> tuple[int, str, str]:
    specialization = str(row.get("specialization", "unknown")).lower()
    task = row.get("task")
    kind = row.get("model_type")
    perception_inputs = (
        set(row.get("input_modalities", [])) if kind == "perception" else set()
    )
    outputs = set(row.get("output_modalities", []))
    media_only_generation = (
        kind == "generative"
        and bool(outputs)
        and outputs <= {"vision", "audio", "video", "SVG/code"}
    )
    if re.search(r"medical|healthcare", specialization):
        return (
            2,
            "medical",
            "Medical or healthcare model",
        )
    if (
        re.search(r"video", specialization)
        or task in SPECIALIST_TASKS["video"]
        or "video" in perception_inputs
        or (media_only_generation and "video" in outputs)
    ):
        return (
            2,
            "video",
            "Video model, including video generation with synchronized audio",
        )
    if (
        re.search(r"audio|speech|music", specialization)
        or task in SPECIALIST_TASKS["audio"]
        or "audio" in perception_inputs
        or (media_only_generation and "audio" in outputs)
    ):
        return (
            2,
            "audio",
            "Audio, speech or music model",
        )
    if (
        re.search(r"image|vision|visual|graphics|svg", specialization)
        or task in SPECIALIST_TASKS["image"]
        or "vision" in perception_inputs
        or media_only_generation
    ):
        return (
            2,
            "image",
            "Image, specialized vision or vector graphics/SVG model",
        )
    if kind == "generative" and specialization in {
        "general-purpose",
        "coding/agentic",
    }:
        return (
            0,
            "general-purpose",
            "General-purpose, coding or agentic generative model; multimodal inputs are not penalized",
        )
    return (
        1,
        "other/unknown",
        "Other specialized model, embedding model, or insufficient purpose metadata",
    )


def apply_preferences(report: dict[str, Any], mode: str) -> None:
    rows = report["all_ranked_models"]
    popularity_order = sorted(
        rows,
        key=lambda row: (-row["score"], -row["family_trending_score"], row["model_id"]),
    )
    for position, row in enumerate(popularity_order, 1):
        row["popularity_rank"] = position
        tier, group, reason = preference_group(row)
        row.update(
            {
                "preference_tier": tier,
                "preference_group": group,
                "preference_reason": reason,
            }
        )
    rows.sort(
        key=lambda row: (
            row["preference_tier"] if mode == "general-first" else 0,
            row["popularity_rank"],
        )
    )
    for position, row in enumerate(rows, 1):
        row["rank"] = position
    report["top_models"] = rows[: report["parameters"]["top"]]
    report["parameters"]["ranking_mode"] = mode
    report["ranking_applied_at"] = utc_now().isoformat()
    groups_by_priority_tier = [
        ["general-purpose"],
        ["other/unknown"],
        ["image", "audio", "video", "medical"],
    ]
    report["ranking_policy"] = {
        "mode": mode,
        "groups_in_priority_order": [
            group for groups in groups_by_priority_tier for group in groups
        ],
        "groups_by_priority_tier": groups_by_priority_tier,
        "sort_order": (
            ["preference_tier", "popularity_rank"]
            if mode == "general-first"
            else ["popularity_rank"]
        ),
        "score_meaning": "Unmodified popularity score; preference changes ordering, not the score or its components",
        "multimodality": "General-purpose text-generating assistants are not demoted merely for accepting images, audio or video",
    }
    caveat = "The default general-first ranking orders models by purpose preference before popularity. The score remains raw popularity; popularity_rank preserves its original ordering. Specialist models are demoted, not removed."
    if caveat not in report["caveats"]:
        report["caveats"].append(caveat)


def collect(
    client: HubClient, args: argparse.Namespace, now: datetime
) -> dict[str, Any]:
    models: dict[str, Model] = {}
    warnings: list[str] = []
    filters = (args.task,) if args.task else ()
    feeds: dict[str, Any] = {}
    included_ids: list[str] = []
    print(
        "Discovering trending, downloaded, liked, and newly created models...",
        file=sys.stderr,
    )
    for sort, result, error in parallel_results(
        lambda sort: client.list_models(sort, args.candidate_limit, filters),
        ["trendingScore", "downloads", "likes", "createdAt"],
        args.workers,
    ):
        if error:
            warnings.append(f"Discovery feed {sort} failed: {type(error).__name__}")
            feeds[sort] = {"error": type(error).__name__}
            continue
        found, truncated = result
        feeds[sort] = {"models_observed": len(found), "truncated": truncated}
        models.update((model.model_id, model) for model in found)
    if "trendingScore" not in feeds or "error" in feeds["trendingScore"]:
        raise RuntimeError(
            "The trending feed failed; refusing to publish a misleading current ranking."
        )
    for model_id in args.include:
        model = client.model(model_id)
        if args.task and model.task != args.task:
            raise ValueError(
                f"Included model {model_id} does not match task {args.task}"
            )
        models[model.model_id] = model
        included_ids.append(model.model_id)
    if not models:
        raise RuntimeError("No Hugging Face models found")
    seed_ids = set(models)
    print(
        f"Resolving base-model lineage for {len(models)} discovered repositories...",
        file=sys.stderr,
    )
    fetch_ancestors(client, models, args.workers, warnings)
    lineage, _ = resolve_lineage(models)
    candidate_roots = set().union(*(lineage[model_id] for model_id in seed_ids))
    preliminary = rank_rows(
        root_rows(models, lineage, now, args.window_days, candidate_roots)
    )
    shortlist = select_shortlist(
        preliminary, args.ecosystem_candidates, args.ranking_mode
    )
    for model_id in included_ids:
        shortlist.update(lineage[model_id])
    scans: dict[str, dict[str, Any]] = {root_id: {} for root_id in shortlist}
    print(
        f"Measuring derivative adoption for {len(shortlist)} shortlisted base checkpoints...",
        file=sys.stderr,
    )
    jobs = [
        (root_id, sort)
        for root_id in sorted(shortlist)
        for sort in ("downloads", "createdAt")
    ]

    def scan(job: tuple[str, str]) -> tuple[list[Model], bool]:
        root_id, sort = job
        return client.list_models(
            sort, args.derivative_limit, (f"base_model:{root_id}",)
        )

    for (root_id, sort), result, error in parallel_results(scan, jobs, args.workers):
        if error:
            warnings.append(
                f"Derivative scan {sort} for {root_id} failed: {type(error).__name__}"
            )
            scans[root_id][sort] = {"error": type(error).__name__}
            continue
        found, truncated = result
        scans[root_id][sort] = {"models_observed": len(found), "truncated": truncated}
        models.update((model.model_id, model) for model in found)
    fetch_ancestors(client, models, args.workers, warnings)
    lineage, lineage_warnings = resolve_lineage(models)
    warnings.extend(lineage_warnings)
    final_roots = set().union(*(lineage[root_id] for root_id in shortlist))
    rows = rank_rows(root_rows(models, lineage, now, args.window_days, final_roots))
    for row in rows:
        row["derivative_scan"] = scans.get(row["model_id"], {})
        row["derivative_scan_incomplete"] = not row["derivative_scan"] or any(
            scan.get("error") or scan.get("truncated")
            for scan in row["derivative_scan"].values()
        )
    return {
        "generated_at": now.isoformat(),
        "finished_at": utc_now().isoformat(),
        "source": API_URL,
        "weights": WEIGHTS,
        "parameters": {
            "top": args.top,
            "candidate_limit_per_feed": args.candidate_limit,
            "ecosystem_candidates": args.ecosystem_candidates,
            "derivative_limit_per_sort": args.derivative_limit,
            "recent_derivative_window_days": args.window_days,
            "task": args.task,
            "cache_ttl_seconds": args.cache_ttl,
            "refresh": args.refresh,
        },
        "coverage": {
            "discovery_feeds": feeds,
            "seed_repositories": len(seed_ids),
            "repositories_observed_including_lineage_and_derivatives": len(models),
            "candidate_base_checkpoints": len(candidate_roots),
            "base_checkpoints_with_targeted_scans": len(shortlist),
            "base_checkpoints_ranked": len(rows),
            "renamed_model_ids_resolved": dict(sorted(client.aliases.items())),
        },
        "caveats": [
            "This is a transparent heuristic for public Hub popularity, not model quality or a census of all models.",
            "Downloads are Hub request-based rolling-30-day counters, not unique people or weight downloads; GGUF counts can be inflated.",
            "The download-rate proxy divides each monthly counter by min(repo age, 30 days), floored at one day; it is not a measured daily time series.",
            "Likes are cumulative. Trending is the current Hub score; its value can be inherited from the strongest observed derivative.",
            "Repo creation dates (earliest same-author repo in a lineage) approximate first availability, not independently verified release dates.",
            "Lineage uses explicit base-model metadata only. Counts cover direct scans and transitive descendants encountered in the sample, and are lower bounds.",
            "Exact base checkpoints are ranked, not name-based families. Different sizes can appear separately; derivatives and quantizations are folded into roots.",
            "Merged models split credit across their known roots. Derivative publishers are a diversity proxy, not verified independent people.",
            "Only the preliminary shortlist gets targeted ecosystem scans; increasing the candidate and scan limits improves coverage.",
            "Recency is a soft decay, not an age cutoff: older checkpoints can rank when current momentum is strong.",
        ],
        "warnings": sorted(set(warnings)),
        "top_models": rows[: args.top],
        "all_ranked_models": rows,
    }


def enrich_report(report: dict[str, Any], client: HubClient, workers: int) -> None:
    rows = report["all_ranked_models"]
    metadata: dict[str, Any] = {}
    cards: dict[str, str] = {}
    configs: dict[str, dict[str, Any]] = {}
    print(
        f"Describing purpose, modalities, parameter counts and architecture for {len(rows)} checkpoints...",
        file=sys.stderr,
    )
    jobs = [
        (row["model_id"], source)
        for row in rows
        for source in ("metadata", "card", "config")
    ]
    profile_prefixes = tuple(
        f"Model profile {source} for {model_id} unavailable:"
        for model_id, source in jobs
    )
    report["warnings"] = [
        warning
        for warning in report["warnings"]
        if not warning.startswith(profile_prefixes)
    ]

    def fetch(job: tuple[str, str]) -> Any:
        model_id, source = job
        if source == "metadata":
            return client.profile_metadata(model_id)
        if source == "config":
            return client.model_config(model_id)
        return client.model_card(model_id)

    for (model_id, source), result, error in parallel_results(fetch, jobs, workers):
        if error:
            detail = (
                f"HTTP {error.response.status_code}"
                if isinstance(error, httpx.HTTPStatusError)
                else type(error).__name__
            )
            report["warnings"].append(
                f"Model profile {source} for {model_id} unavailable: {detail}"
            )
        elif source == "metadata":
            metadata[model_id] = result
        elif source == "config":
            configs[model_id] = result
        else:
            cards[model_id] = result
    for row in rows:
        data = metadata.get(
            row["model_id"], {"id": row["model_id"], "pipeline_tag": row.get("task")}
        )
        row.update(
            describe_model(
                data, cards.get(row["model_id"], ""), configs.get(row["model_id"])
            )
        )
    by_id = {row["model_id"]: row for row in rows}
    report["top_models"] = [by_id[row["model_id"]] for row in report["top_models"]]
    report["profile_enriched_at"] = utc_now().isoformat()
    report["warnings"] = sorted(set(report["warnings"]))
    caveat = "Purpose/type/architecture/vector labels are evidence-based heuristics, not benchmark claims. Unknown information stays unknown. Parameter size prefers publisher declarations; tensor-element counts are a fallback and may differ due to packing, auxiliary modules, or counting conventions. Active/effective counts are separate from total size."
    if caveat not in report["caveats"]:
        report["caveats"].append(caveat)


def write_report(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = parse_date(report["generated_at"]).strftime("%Y%m%dT%H%M%SZ")
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    (output_dir / f"hot_models_{stamp}.json").write_text(serialized)
    (output_dir / "latest.json").write_text(serialized)
    (output_dir / "Model-Radar.md").write_text(
        render_wiki_page(report), encoding="utf-8"
    )


def print_table(report: dict[str, Any]) -> None:
    table = [
        [
            "#",
            "Base checkpoint",
            "Preference",
            "Popularity",
            "HF trend*",
            "Likes",
            "DL / 30d",
            "Family DL*",
            "Age(d)",
            "Derived*",
            "New*",
            "Authors*",
        ]
    ]
    for row in report["top_models"]:
        table.append(
            [
                str(row["rank"]),
                row["model_id"],
                row.get("preference_group", "unassigned"),
                f'{row["score"]:.1f}',
                f'{row["family_trending_score"]:,.1f}',
                f'{row["base_likes"]:,}',
                f'{row["base_downloads_30d"]:,}',
                f'{row["family_downloads_30d_observed"]:,}',
                f'{row["age_days"]:.1f}' if row["age_days"] is not None else "?",
                str(row["derived_models_observed"])
                + ("+" if row["derivative_scan_incomplete"] else ""),
                str(row["recent_derived_models_observed"]),
                str(row["recent_external_authors_observed"]),
            ]
        )
    widths = [max(len(row[column]) for row in table) for column in range(len(table[0]))]
    print(f"\nHot Hugging Face models — {report['generated_at']}\n")
    for position, row in enumerate(table):
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)))
        if position == 0:
            print("  ".join("-" * width for width in widths))
    print(
        "\n* Trend includes the strongest derivative (90% credit); family downloads are an observed raw sum, not unique users."
    )
    print(
        f"* Derived/New/Authors are observed counts; New and Authors use the last {report['parameters']['recent_derivative_window_days']} days. '+' means a scan was capped/failed."
    )
    print(
        "  Likes and DL / 30d are for the base repo; age is a repo-creation proxy, not a verified release date."
    )
    if report.get("ranking_policy", {}).get("mode") == "general-first":
        print(
            "  Ordering: general-purpose (including coding/agentic) > other/unknown > image/audio/video/medical (equal priority); popularity sorts within each tier."
        )
    if report["warnings"]:
        print(
            f"  Warning: {len(report['warnings'])} coverage/metadata issues; see latest.json for details."
        )
    if "profile_enriched_at" in report:
        print("\nModel purposes and sizes (B = billion parameters):")
        for row in report["top_models"]:
            size = (
                f"{row['parameters_b']:g}B"
                if row["parameters_b"] is not None
                else "unknown size"
            )
            architecture = row["architecture"]
            if row["model_type"] == "embedding":
                architecture += f" / {row['embedding_vector_type']}"
            print(
                f"  {row['rank']}. {row['model_id']} — {row['model_type']}, {size}, {architecture}: {row['purpose']}"
            )


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--top",
        type=int,
        default=20,
        help="Number of ranked checkpoints to report, including saved reports",
    )
    parser.add_argument(
        "--candidate-limit",
        type=int,
        default=200,
        help="Repositories per discovery feed",
    )
    parser.add_argument(
        "--ecosystem-candidates",
        type=int,
        default=40,
        help="Preliminary base checkpoints to scan for derivatives",
    )
    parser.add_argument(
        "--derivative-limit",
        type=int,
        default=300,
        help="Derivatives per base, per sort (downloads and newest)",
    )
    parser.add_argument(
        "--window-days",
        type=int,
        default=30,
        help="Window for recent ecosystem adoption",
    )
    parser.add_argument(
        "--task",
        help="Optional Hub task filter, e.g. text-generation or image-text-to-text",
    )
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        metavar="ORG/MODEL",
        help="Force a model and its base lineage into the shortlist; repeatable",
    )
    parser.add_argument(
        "--workers", type=int, default=6, help="Maximum concurrent API requests"
    )
    parser.add_argument(
        "--cache-ttl",
        type=float,
        default=3600,
        help="Public API response cache lifetime in seconds",
    )
    parser.add_argument(
        "--refresh", action="store_true", help="Bypass cached responses"
    )
    parser.add_argument(
        "--ranking-mode",
        choices=("general-first", "popularity"),
        default="general-first",
        help="Prioritize your preferred purposes, or rank strictly by raw popularity",
    )
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument(
        "--enrich-existing",
        type=Path,
        metavar="REPORT.json",
        help="Add/refresh descriptions and apply preferences without recalculating popularity scores",
    )
    existing.add_argument(
        "--rerank-existing",
        type=Path,
        metavar="REPORT.json",
        help="Reorder a saved report without querying Hugging Face; use --no-publish to also skip wiki requests",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path(__file__).parent / ".cache" / "hf"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory for Model-Radar.md, latest.json and timestamped JSON reports",
    )
    parser.add_argument(
        "--no-publish",
        action="store_true",
        help="Generate the Markdown and JSON locally without updating the wiki",
    )
    args = parser.parse_args(argv)
    for name in (
        "top",
        "candidate_limit",
        "ecosystem_candidates",
        "derivative_limit",
        "window_days",
        "workers",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.ecosystem_candidates < args.top:
        parser.error("--ecosystem-candidates must be at least --top")
    if not math.isfinite(args.cache_ttl) or args.cache_ttl < 0:
        parser.error("--cache-ttl must be finite and nonnegative")
    for model_id in args.include:
        if not MODEL_ID.fullmatch(model_id):
            parser.error(f"Invalid --include model ID: {model_id}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = arguments(argv)
    client = HubClient(args.cache_dir, args.refresh, args.cache_ttl, args.workers)
    try:
        if existing_path := args.enrich_existing or args.rerank_existing:
            report = json.loads(existing_path.read_text())
        else:
            report = collect(client, args, utc_now())
        report["parameters"]["top"] = args.top
        if not args.rerank_existing:
            enrich_report(report, client, args.workers)
        apply_preferences(report, args.ranking_mode)
        report["last_executed_at"] = utc_now().isoformat()
        write_report(report, args.output_dir)
        print_table(report)
        print(
            f"\nReports: {args.output_dir / 'latest.json'} and {args.output_dir / 'Model-Radar.md'}"
        )
        if not args.no_publish:
            ranking_markdown = (
                Path(__file__)
                .with_name(f"{RANKING_PAGE}.md")
                .read_text(encoding="utf-8")
            )
            page = publish_wiki(
                render_wiki_page(report),
                report["last_executed_at"],
                ranking_markdown=ranking_markdown,
            )
            print(f"Wiki updated: {page}")
    except (httpx.HTTPError, ValueError, KeyError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
