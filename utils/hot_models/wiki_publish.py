from __future__ import annotations

import html
import math
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

WIKI_REPOSITORY = "torch-spyre/hf-adapters"
WIKI_PAGE = "Model-Radar"
WIKI_COLUMNS = (
    ("Model", "model_id"),
    ("Type", "model_type"),
    ("Specialization", "specialization"),
    ("Size (B)", "parameters_b"),
    ("Purpose", "purpose"),
    ("Architecture / vectors", "architecture_or_vectors"),
    ("Multimodal", "is_multimodal"),
    ("Additional info", "additional_info"),
    ("Likes", "base_likes"),
    ("Downloads (30d)", "base_downloads_30d"),
    ("Derived models", "derived_models_observed"),
    ("Recent derivatives", "recent_derived_models_observed"),
    ("External publishers", "recent_external_authors_observed"),
    ("Popularity score", "score"),
    ("Rank", "rank"),
    ("Popularity rank", "popularity_rank"),
    ("Preference group", "preference_group"),
    ("Preference tier", "preference_tier"),
    ("Preference reason", "preference_reason"),
)


def markdown_cell(value: Any) -> str:
    if value is None or value == "":
        return "—"
    text = html.escape(" ".join(str(value).split()), quote=False)
    text = re.sub(r"([\\`*_{}\[\]])", r"\\\1", text)
    return text.replace("|", "&#124;")


def formatted_timestamp(value: str) -> str:
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def model_cell(row: dict[str, Any], field: str) -> str:
    value = row.get(field)
    if field == "model_id":
        model_id = row["model_id"]
        return f"[{markdown_cell(model_id)}](https://huggingface.co/{quote(model_id, safe='/')})"
    if field == "parameters_b":
        value = math.floor(value + 0.5) if value is not None else None
    elif field == "architecture_or_vectors":
        value = (
            row.get("embedding_vector_type")
            if row.get("model_type") == "embedding"
            else row.get("architecture")
        )
    elif field == "is_multimodal":
        value = "Yes" if value is True else "No" if value is False else "Unknown"
    elif field == "score" and value is not None:
        value = f"{value:.1f}"
    elif field in ("base_likes", "base_downloads_30d") and value is not None:
        value = f"{value:,}"
    elif field == "derived_models_observed" and value is not None:
        value = str(value) + ("+" if row.get("derivative_scan_incomplete") else "")
    return markdown_cell(value)


def render_wiki_page(report: dict[str, Any]) -> str:
    rows = report["top_models"]
    policy = report["parameters"].get("ranking_mode", "general-first")
    ranking = (
        "General-purpose first" if policy == "general-first" else "Popularity only"
    )
    window = report["parameters"]["recent_derivative_window_days"]
    lines = [
        "# Model Radar",
        "",
        f"**Last execution:** {formatted_timestamp(report['last_executed_at'])}",
        f"**Hugging Face data collected:** {formatted_timestamp(report['generated_at'])}",
        "",
        f"Top **{len(rows)}** models from **{len(report['all_ranked_models'])}** ranked base checkpoints. "
        f"Ranking: **{ranking}**. Recent ecosystem window: **{window} days**.",
        "",
        "This is a popularity and ecosystem-adoption radar, not a model-quality or hardware-support leaderboard. "
        "A model appearing here is not a claim that hf-adapters supports it.",
        "",
        "## Models",
        "",
        "Model names link to Hugging Face. Sizes are rounded total billions of parameters; active counts and "
        "quantization/counting caveats are in Additional info. Use horizontal scrolling to view all columns.",
        "",
        "| " + " | ".join(label for label, _ in WIKI_COLUMNS) + " |",
        "| " + " | ".join("---" for _ in WIKI_COLUMNS) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(model_cell(row, field) for _, field in WIKI_COLUMNS)
            + " |"
        )
    lines.extend(
        [
            "",
            "## Ranking and interpretation",
            "",
            "- Default priority: general-purpose generative models, then coding/agentic models, then other models "
            "(including embeddings), then medical, audio, video, graphics and specialized vision models. "
            "General assistants are not demoted merely for supporting multimodal inputs.",
            "- Popularity score uses momentum (35%), download adoption (20%), likes (10%), recency (15%), "
            "and recent derivative adoption across external publishers (20%). Scores are relative to this candidate cohort, "
            "not an absolute quality measurement. Popularity rank preserves the ordering before purpose preferences.",
            "- Downloads are Hugging Face's rolling 30-day request counters, not unique users. Likes are cumulative. "
            "Repo creation dates approximate availability, not verified release dates.",
            "- Fine-tunes, adapters, quantizations and merges strengthen their explicitly declared base lineage. "
            "Derived-model counts are observed lower bounds; a `+` means a scan was capped or incomplete. "
            "External publishers are a diversity proxy, not verified independent people.",
            "- Purpose, size, architecture and modality labels are inferred from publisher cards and Hub metadata. "
            "Unknown information stays unknown. Quantized tensor counts can differ from logical parameter counts.",
            "",
            "## Refresh",
            "",
            "The Model Radar workflow is scheduled for Mondays at **06:00 UTC**. It must be merged into the "
            "default branch before scheduled or manual Actions runs are available. The data timestamp above "
            "stays unchanged when reranking saved data.",
            "",
            f"[Script and usage](https://github.com/{WIKI_REPOSITORY}/tree/main/utils/hot_models) · "
            f"[Workflow](https://github.com/{WIKI_REPOSITORY}/actions/workflows/model-radar.yml) · "
            "[Hugging Face download-counter semantics](https://huggingface.co/docs/hub/models-download-stats)",
            "",
        ]
    )
    if report.get("warnings"):
        lines.extend(
            [
                "<details>",
                f"<summary>Coverage warnings ({len(report['warnings'])})</summary>",
                "",
                *("- " + markdown_cell(warning) for warning in report["warnings"]),
                "",
                "</details>",
                "",
            ]
        )
    return "\n".join(lines)


def git_command(
    arguments: list[str], directory: Path | None = None, *, allow_failure: bool = False
) -> subprocess.CompletedProcess[str]:
    command = ["git"]
    if shutil.which("gh"):
        command.extend(
            [
                "-c",
                "credential.helper=",
                "-c",
                "credential.helper=!gh auth git-credential",
            ]
        )
    try:
        result = subprocess.run(
            command + arguments,
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(
            f"Wiki git operation failed: {type(error).__name__}"
        ) from error
    if result.returncode and not allow_failure:
        detail = (
            result.stderr.strip()
            or result.stdout.strip()
            or f"exit status {result.returncode}"
        )
        raise RuntimeError(f"Wiki git {arguments[0]} failed: {detail}")
    return result


def publish_wiki(markdown: str, execution_time: str) -> str:
    repository_url = f"https://github.com/{WIKI_REPOSITORY}.wiki.git"
    page_url = f"https://github.com/{WIKI_REPOSITORY}/wiki/{WIKI_PAGE}"
    with tempfile.TemporaryDirectory(prefix="model-radar-wiki-") as directory:
        checkout = Path(directory) / "wiki"
        git_command(["clone", "--quiet", repository_url, str(checkout)])
        (checkout / f"{WIKI_PAGE}.md").write_text(markdown, encoding="utf-8")
        git_command(["add", "--", f"{WIKI_PAGE}.md"], checkout)
        difference = git_command(
            ["diff", "--cached", "--quiet"], checkout, allow_failure=True
        )
        if difference.returncode == 0:
            return page_url
        if difference.returncode != 1:
            raise RuntimeError("Unable to inspect staged wiki changes")
        git_command(
            [
                "-c",
                "user.name=Model Radar",
                "-c",
                "user.email=41898282+github-actions[bot]@users.noreply.github.com",
                "commit",
                "--quiet",
                "-m",
                f"Update Model Radar — {formatted_timestamp(execution_time)}",
            ],
            checkout,
        )
        git_command(["push", "origin", "HEAD"], checkout)
    return page_url
