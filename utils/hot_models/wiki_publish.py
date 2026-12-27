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
RANKING_PAGE = "Model-Ranking"
WIKI_COLUMNS = (
    ("Model", "model_id"),
    ("Type", "model_type"),
    ("Size", "parameters_b"),
    ("Arch", "architecture_or_vectors"),
    ("Info", "additional_info"),
    ("Score", "ranking_score"),
)
WIKI_COLUMN_WIDTHS = {"additional_info": 110, "ranking_score": 100}
RANKING_SIGNALS = (
    ("Trending momentum", "trending"),
    ("Family download activity", "downloads"),
    ("Family likes", "likes"),
    ("Recency", "recency"),
    ("Recent derivative ecosystem", "ecosystem"),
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


def html_cell(value: Any) -> str:
    if value is None or value == "":
        return "—"
    return html.escape(" ".join(str(value).split()))


def ranking_number(value: float | None, decimals: int = 3) -> str:
    return "—" if value is None else f"{value:,.{decimals}f}"


def capitalized_label(value: Any) -> Any:
    return value[:1].upper() + value[1:] if isinstance(value, str) else value


def model_cell(row: dict[str, Any], field: str) -> str:
    value = row.get(field)
    if field == "model_id":
        model_id = row["model_id"]
        return f'<a href="https://huggingface.co/{quote(model_id, safe="/")}">{html_cell(model_id)}</a>'
    if field == "additional_info":
        purpose = row.get("purpose")
        has_base_stats = any(
            row.get(counter) is not None
            for counter in ("base_likes", "base_downloads_30d")
        )
        if purpose or value or has_base_stats:
            stats = (
                "<p><strong>Raw stats:</strong></p>"
                "<ul>"
                f"<li><strong>Likes:</strong> {model_cell(row, 'base_likes')}</li>"
                "<li><strong>Downloads (30d):</strong> "
                f"{model_cell(row, 'base_downloads_30d')}</li>"
                "</ul>"
            )
            return (
                "<details><summary>Details</summary>"
                + (
                    f"<p><strong>Purpose:</strong> {html_cell(purpose)}</p>"
                    if purpose
                    else ""
                )
                + (f"<p>{html_cell(value)}</p>" if value else "")
                + stats
                + "</details>"
            )
    if field == "model_type":
        value = capitalized_label(value)
    elif field == "parameters_b":
        if value is not None:
            if 0 < value < 1:
                millions = value * 1000
                value = (
                    f"{math.floor(millions + 0.5)}M"
                    if millions >= 1
                    else f"{millions:.3g}M"
                )
            elif value > 1000:
                trillions = math.floor(value / 100 + 0.5) / 10
                value = f"{trillions:.1f}".rstrip("0").rstrip(".") + "T"
            else:
                value = f"{math.floor(value + 0.5)}B"
    elif field == "architecture_or_vectors":
        value = capitalized_label(row.get("architecture"))
        if row.get("model_type") == "embedding":
            vectors = capitalized_label(row.get("embedding_vector_type"))
            value = f"{value} / {vectors}" if value and vectors else value or vectors
    elif field == "is_multimodal":
        value = "Yes" if value is True else "No" if value is False else "Unknown"
    elif field == "score" and value is not None:
        value = f"{value:.1f}"
    elif field in ("base_likes", "base_downloads_30d") and value is not None:
        value = f"{value:,}"
    elif field == "derived_models_observed" and value is not None:
        value = str(value) + ("+" if row.get("derivative_scan_incomplete") else "")
    return html_cell(value)


def ranking_cell(row: dict[str, Any], report: dict[str, Any]) -> str:
    score = row.get("score")
    if score is None:
        return "—"
    raw = row.get("raw_signals", {})
    normalized = row.get("normalized_signals", {})
    contributions = row.get("score_breakdown", {})
    weights = report.get("weights", {})
    cohort = report["all_ranked_models"]
    policy = report["parameters"].get("ranking_mode", "general-first")
    ordering = (
        "Priority tier first, then descending score within each tier. "
        f"Group: {html_cell(row.get('preference_group'))}."
        if policy == "general-first"
        else "Descending popularity score, without purpose-group preferences."
    )
    lines = [
        "<details>",
        f"<summary><strong>{score:.1f}</strong></summary>",
        f"<p><strong>Ordering:</strong> {ordering}</p>",
        "<p>Likes and 30-day downloads in Info are raw repository counters, "
        "not the ranking inputs below.</p>",
        "<ul>",
    ]
    for label, signal in RANKING_SIGNALS:
        weight = weights.get(signal)
        maximum_points = 100 * weight if weight is not None else None
        maximum = max(
            (
                model["raw_signals"][signal]
                for model in cohort
                if signal in model.get("raw_signals", {})
            ),
            default=None,
        )
        normalization = (
            "Age decay is used directly, without logarithmic normalization."
            if signal == "recency"
            else f"Cohort maximum input: {ranking_number(maximum)}."
        )
        lines.append(
            f"<li><strong>{label}:</strong> input {ranking_number(raw.get(signal))}; "
            f"normalized {ranking_number(normalized.get(signal), 6)}. "
            f"{ranking_number(maximum_points, 1)} maximum points × "
            f"{ranking_number(normalized.get(signal), 6)} = "
            f"<strong>{ranking_number(contributions.get(signal), 4)} points</strong>. "
            f"{normalization}</li>"
        )
    lines.extend(
        [
            "</ul>",
            f"<p><strong>Total:</strong> {score:.4f}. The total uses unrounded "
            "normalized signals; displayed values are rounded.</p>",
            f"<p>Except recency, normalization is ln(1 + input) / ln(1 + cohort maximum) "
            f"across {len(cohort)} ranked checkpoints. A zero cohort maximum "
            "produces a zero normalized signal.</p>",
            "<p><strong>Download calculation:</strong> each repository contributes "
            "its 30-day downloads / max(1, min(repository age in days, 30)). "
            "Unknown ages use 30. The base contributes fully; derivatives are "
            "weighted by relation and split equally across their resolved base roots. "
            "Each derivative uses its own age. This is an estimated activity proxy, "
            "not measured daily downloads.</p>",
            "<p>Derivative weights: quantized 0.35; adapter 0.80; fine-tune 1.00; "
            "merge 0.50; unknown 0.60.</p>",
            "<p><strong>Weighted family downloads (30d):</strong> "
            f"{ranking_number(row.get('weighted_downloads_30d'))}. "
            "<strong>Age-adjusted family download proxy:</strong> "
            f"{ranking_number(row.get('download_rate_proxy'))}.</p>",
            "<p><strong>Other inputs:</strong> family likes add 25% of derivative likes "
            "with lineage credit split across roots. Momentum is the maximum of base "
            "trending and 90% of derivative trending with the same lineage split. "
            "Recency is 2 raised to (-repository age / 30); "
            f"this family's first official repository is approximately "
            f"{ranking_number(row.get('age_days'), 2)} days old. "
            "The ecosystem input measures recent adoption across external derivative publishers.</p>",
        ]
    )
    if row.get("derivative_scan_incomplete"):
        lines.append(
            "<p>Derivative scans were capped or incomplete; family counts are observed lower bounds.</p>"
        )
    lines.append("</details>")
    return "\n".join(lines)


def render_wiki_page(report: dict[str, Any]) -> str:
    rows = report["top_models"]
    lines = [
        "<table>",
        "<thead><tr>",
        *(
            (
                f'<th width="{WIKI_COLUMN_WIDTHS[field]}">{html_cell(label)}</th>'
                if field in WIKI_COLUMN_WIDTHS
                else f"<th>{html_cell(label)}</th>"
            )
            for label, field in WIKI_COLUMNS
        ),
        "</tr></thead>",
        "<tbody>",
    ]
    for row in rows:
        lines.extend(
            [
                "<tr>",
                *(
                    "<td>"
                    + (
                        ranking_cell(row, report)
                        if field == "ranking_score"
                        else model_cell(row, field)
                    )
                    + "</td>"
                    for _, field in WIKI_COLUMNS
                ),
                "</tr>",
            ]
        )
    lines.extend(["</tbody>", "</table>"])
    lines.extend(
        [
            "",
            f"[Model Ranking: formula and worked Qwen examples](https://github.com/{WIKI_REPOSITORY}/wiki/{RANKING_PAGE})",
            "",
            "<details>",
            "<summary>Ranking and interpretation</summary>",
            "",
            "- Model names link to Hugging Face. Sizes are rounded total parameters in billions (B) or trillions (T); active counts and "
            "quantization/counting caveats are in Info. Use horizontal scrolling to view all columns.",
            "- Click a Score to inspect its normalized inputs and weighted contributions. "
            "Info starts with the model's purpose, followed by notes and raw repository likes and "
            "30-day downloads. These base counters do not directly determine the ranking. "
            "Info is also expandable and closed by default.",
            "- Default priority: general-purpose and coding/agentic generative models together, then other models "
            "(including embeddings), then Image, Audio, Video and Medical classes at equal priority. "
            "Popularity sorts within each priority tier. Image includes graphics/SVG and specialized vision; "
            "Video includes generation with synchronized audio. "
            "General assistants are not demoted merely for supporting multimodal inputs.",
            "- Popularity score uses momentum (35%), download adoption (20%), likes (10%), recency (15%), "
            "and recent derivative adoption across external publishers (20%). Scores are relative to this candidate cohort, "
            "not an absolute quality measurement. Popularity rank preserves the ordering before purpose preferences.",
            "- Downloads are Hugging Face's rolling 30-day request counters, not unique users. Likes are cumulative. "
            "Repo creation dates approximate availability, not verified release dates.",
            "- Fine-tunes, adapters, quantizations and merges strengthen their explicitly declared base lineage. "
            "Derived-model counts are observed lower bounds; a `+` means a scan was capped or incomplete. "
            "External publishers are a diversity proxy, not verified independent people.",
            "- Purpose, size, architecture and modality labels are inferred from publisher cards, config.json and Hub metadata. "
            "Unknown information stays unknown. Quantized tensor counts can differ from logical parameter counts.",
            "",
            "</details>",
            "",
            "<details>",
            "<summary>Refresh</summary>",
            "",
            "The Model Radar workflow is scheduled for Mondays at **06:00 UTC**. It must be merged into the "
            "default branch before scheduled or manual Actions runs are available.",
            "",
            f"[Script and usage](https://github.com/{WIKI_REPOSITORY}/tree/main/utils/hot_models) · "
            f"[Workflow](https://github.com/{WIKI_REPOSITORY}/actions/workflows/model-radar.yml) · "
            "[Hugging Face download-counter semantics](https://huggingface.co/docs/hub/models-download-stats)",
            "",
            "</details>",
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


def publish_wiki(
    markdown: str, execution_time: str, *, ranking_markdown: str | None = None
) -> str:
    repository_url = f"https://github.com/{WIKI_REPOSITORY}.wiki.git"
    page_url = f"https://github.com/{WIKI_REPOSITORY}/wiki/{WIKI_PAGE}"
    pages = {f"{WIKI_PAGE}.md": markdown}
    if ranking_markdown is not None:
        pages[f"{RANKING_PAGE}.md"] = ranking_markdown
    publish_wiki_pages(
        repository_url,
        pages,
        author="Model Radar",
        message=f"Update Model Radar — {formatted_timestamp(execution_time)}",
    )
    return page_url


def publish_wiki_pages(
    repository_url: str, pages: dict[str, str], *, author: str, message: str
) -> bool:
    """Publish only the supplied pages; return whether a push was needed."""
    with tempfile.TemporaryDirectory(prefix="github-wiki-") as directory:
        checkout = Path(directory) / "wiki"
        git_command(["clone", "--quiet", repository_url, str(checkout)])
        for filename, content in pages.items():
            (checkout / filename).write_text(content, encoding="utf-8")
        git_command(["add", "--", *pages], checkout)
        difference = git_command(
            ["diff", "--cached", "--quiet"], checkout, allow_failure=True
        )
        if difference.returncode == 0:
            return False
        if difference.returncode != 1:
            raise RuntimeError("Unable to inspect staged wiki changes")
        git_command(["config", "--local", "user.name", author], checkout)
        git_command(
            [
                "config",
                "--local",
                "user.email",
                "41898282+github-actions[bot]@users.noreply.github.com",
            ],
            checkout,
        )
        git_command(["commit", "--quiet", "-m", message], checkout)
        return push_wiki_commit(checkout)


def push_wiki_commit(checkout: Path) -> bool:
    """Retry when another writer advanced the wiki branch; never force-push."""
    for _ in range(2):
        push = git_command(["push", "origin", "HEAD"], checkout, allow_failure=True)
        if push.returncode == 0:
            return True
        git_command(["fetch", "origin"], checkout)
        upstream = git_command(
            ["merge-base", "--is-ancestor", "@{upstream}", "HEAD"],
            checkout,
            allow_failure=True,
        )
        if upstream.returncode != 1:
            detail = (
                push.stderr.strip()
                or push.stdout.strip()
                or f"exit status {push.returncode}"
            )
            raise RuntimeError(f"Wiki git push failed: {detail}")
        git_command(["rebase", "@{upstream}"], checkout)
        if git_command(["rev-list", "@{upstream}..HEAD"], checkout).stdout == "":
            return False
    git_command(["push", "origin", "HEAD"], checkout)
    return True
