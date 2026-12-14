"""Discover candidates without importing or executing either model repository."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.message import Message
from pathlib import Path
from types import TracebackType
from typing import Protocol

API = "https://api.github.com"
BACKEND_REPO = "torch-spyre/torch-spyre"
ENTRY_POINTS = {
    "prepare_for_spyre",
    "load_model",
    "generate",
    "forward",
    "propose_block",
    "run_draft_block",
    "_run_draft_block",
    "_run_forward",
    "_run_backbone_forward",
    "_prefill_forward",
    "prefill_embed",
}
ALIASES = {
    "embedding": ("embedding",),
    "convolution": ("conv1d", "conv2d", "convolution"),
    "layer_norm": ("layernorm", "layer_norm"),
    "masked_fill": ("masked_fill", "keep-mask", "keep factor"),
    "masked_scatter": ("masked_scatter", "image_scatter", "image scatter", "deepstack"),
    "pow": ("pow", "cube", "tanh gelu", "new_gelu"),
    "cos": ("rope", "rotary", "cos/sin"),
}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout


def dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{dotted(node.value)}.{node.attr}"
    return ""


@dataclass(frozen=True)
class Evidence:
    file: str
    line: int
    symbol: str
    excerpt: str

    def url(self, repo: str, sha: str) -> str:
        return f"https://github.com/{repo}/blob/{sha}/{self.file}#L{self.line}"


@dataclass
class Function:
    key: str
    module: str
    evidence: Evidence
    node: ast.FunctionDef | ast.AsyncFunctionDef
    bindings: dict[str, str]


@dataclass
class Sources:
    functions: dict[str, Function] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)
    roots: dict[str, list[tuple[str, Evidence]]] = field(default_factory=dict)
    callers: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))


def adapter_module(module: str) -> bool:
    name = module.rsplit(".", 1)[-1]
    return name.startswith("hf_") and name != "hf_common"


def resolve(name: str, module: str, bindings: dict[str, str]) -> str:
    first, _, suffix = name.partition(".")
    if first in bindings:
        return bindings[first] + (f".{suffix}" if suffix else "")
    return f"{module}.{name}"


def canonical(key: str, aliases: dict[str, str]) -> str:
    seen: set[str] = set()
    while key in aliases and key not in seen:
        seen.add(key)
        key = aliases[key]
    return key


def read_sources(repo: Path, ref: str) -> Sources:
    result: Sources = Sources()
    paths: list[str] = git(
        repo, "ls-tree", "-r", "--name-only", ref, "--", "hf_adapters"
    ).splitlines()
    for path in paths:
        if not path.endswith(".py"):
            continue
        source: str = git(repo, "show", f"{ref}:{path}")
        tree: ast.Module = ast.parse(source, filename=path)
        module: str = path[:-3].replace("/", ".")
        bindings: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = ".".join(
                        module.split(".")[: -node.level] + ([base] if base else [])
                    )
                for alias in node.names:
                    bindings[alias.asname or alias.name] = f"{base}.{alias.name}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    bindings[alias.asname or alias.name.split(".")[0]] = (
                        alias.name if alias.asname else alias.name.split(".")[0]
                    )
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = dotted(node.targets[0])
                value = dotted(node.value)
                if target and value:
                    key = f"{module}.{target}"
                    result.aliases[key] = resolve(value, module, bindings)
                    if adapter_module(module) and target in ENTRY_POINTS:
                        evidence = Evidence(
                            path,
                            node.lineno,
                            target,
                            ast.get_source_segment(source, node) or "",
                        )
                        result.roots.setdefault(module, []).append((key, evidence))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                key = f"{module}.{node.name}"
                evidence = Evidence(
                    path,
                    node.lineno,
                    node.name,
                    ast.get_source_segment(source, node) or "",
                )
                result.functions[key] = Function(key, module, evidence, node, bindings)
                if adapter_module(module) and node.name in ENTRY_POINTS:
                    result.roots.setdefault(module, []).append((key, evidence))
    # A factory's nested closures belong to its runtime path. Imports alone
    # contribute no roots or edges; exported public runner aliases do.
    for fn in result.functions.values():
        for call in ast.walk(fn.node):
            if isinstance(call, ast.Call):
                target = canonical(
                    resolve(dotted(call.func), fn.module, fn.bindings), result.aliases
                )
                if target in result.functions:
                    result.callers[target].add(fn.key)
    return result


def affected(sources: Sources, helpers: set[str]) -> dict[str, Evidence]:
    reachable: set[str] = set(helpers)
    pending: list[str] = list(helpers)
    while pending:
        for caller in sources.callers.get(pending.pop(), set()):
            if caller not in reachable:
                reachable.add(caller)
                pending.append(caller)
    result: dict[str, Evidence] = {}
    for module, roots in sources.roots.items():
        for key, evidence in roots:
            if canonical(key, sources.aliases) in reachable:
                result[module.rsplit(".", 1)[-1]] = evidence
                break
    return result


def cpu_value(node: ast.AST, names: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in names or node.id.endswith("_cpu")
    if isinstance(node, ast.Attribute) and node.attr.endswith("_cpu"):
        return True
    if isinstance(node, ast.Call):
        name = dotted(node.func)
        if name.endswith(".cpu"):
            return True
        if name.endswith(".to") and any(
            isinstance(arg, ast.Constant) and arg.value == "cpu" for arg in node.args
        ):
            return True
    return False


def signals(fn: Function) -> list[tuple[str, str, int]]:
    """Return operation, workaround kind and its actual source trigger line."""
    nodes: list[ast.AST] = list(ast.walk(fn.node))
    cpu_names: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Assign) and cpu_value(node.value, cpu_names):
            cpu_names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    found: list[tuple[str, str, int]] = []
    calls: set[str] = set()
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        name = resolve(dotted(node.func), fn.module, fn.bindings)
        tail = name.rsplit(".", 1)[-1]
        calls.add(tail)
        if (
            name.startswith("torch.nn.functional.")
            or name
            in {
                "torch.matmul",
                "torch.mm",
                "torch.bmm",
                "torch.conv1d",
                "torch.conv2d",
                "torch.embedding",
                "torch.layer_norm",
                "torch.rms_norm",
            }
        ) and any(cpu_value(a, cpu_names) for a in node.args):
            op: str = "convolution" if tail in {"conv1d", "conv2d"} else tail
            found.append((op, f"cpu-{tail}", node.lineno))
    name = fn.evidence.symbol.lower()
    text: str = fn.evidence.excerpt.lower()

    def first_line(match: Callable[[ast.AST], bool]) -> int | None:
        """Line of the earliest node that triggered a rewrite detector.

        Blaming this line, not the ``def`` line, keeps signature-only edits
        (e.g. type-hint sweeps) from moving the workaround's introduction date.
        """
        lines: list[int] = [
            n.lineno for n in nodes if match(n) and isinstance(n, (ast.expr, ast.stmt))
        ]
        return min(lines) if lines else None

    def call_to(*tails: str) -> Callable[[ast.AST], bool]:
        return lambda n: (
            isinstance(n, ast.Call) and dotted(n.func).rsplit(".", 1)[-1] in set(tails)
        )

    def matmul_op(n: ast.AST) -> bool:
        return (isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult)) or call_to(
            "matmul"
        )(n)

    if "masked_scatter" in text and any(
        isinstance(n, ast.Call) and cpu_value(n, cpu_names) for n in nodes
    ):
        for node in nodes:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Subscript) for target in node.targets
            ):
                found.append(("masked_scatter", "cpu-image-scatter", node.lineno))
                break
    line: int | None
    if "conv" in name and ("shift" in text or "decode_matrices" in text):
        line = first_line(matmul_op)
        if line is not None:
            found.append(("convolution", "manual-conv1d", line))
    if ("layernorm" in name or "layer_norm" in name) and {"mean", "rsqrt"} <= calls:
        line = first_line(call_to("rsqrt"))
        if line is not None:
            found.append(("layer_norm", "manual-layernorm", line))
    cube: re.Match[str] | None = (
        re.search(r"\b(\w+)\s*\*\s*\1\s*\*\s*\1\b", text) if "gelu" in name else None
    )
    if cube is not None:
        # The excerpt starts at the ``def`` line, so offset by its newlines.
        found.append(
            ("pow", "manual-cube", fn.node.lineno + text[: cube.start()].count("\n"))
        )
    if "rope" in name:
        line = first_line(call_to("matmul"))
        if line is None and "matmul" in name and "sum" in calls:
            line = first_line(call_to("sum"))
        if line is not None:
            found.append(("cos", "matrix-rope", line))
    if "masked_fill" in text:
        for node in nodes:
            if (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Mult)
                and (dotted(node.left) == "keep" or dotted(node.right) == "keep")
            ):
                found.append(("masked_fill", "keep-mask", node.lineno))
                break
    return sorted(set(found))


def native_support(repo: Path, ref: str) -> dict[str, list[Evidence]]:
    result: dict[str, list[Evidence]] = defaultdict(list)
    paths = [
        "torch_spyre/ops/eager.py",
        "torch_spyre/_inductor/decompositions.py",
        "torch_spyre/_inductor/lowering.py",
    ]
    for path in paths:
        source = git(repo, "show", f"{ref}:{path}")
        tree = ast.parse(source, filename=path)
        for node in tree.body:
            expressions: list[ast.AST] = []
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                if (
                    any(dotted(t) == "COMPILED_OPS" for t in targets)
                    and node.value is not None
                ):
                    expressions.append(node.value)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                expressions.extend(
                    d
                    for d in node.decorator_list
                    if isinstance(d, ast.Call) and "register_spyre_" in dotted(d.func)
                )
            for expression in expressions:
                for part in ast.walk(expression):
                    if not isinstance(part, ast.Attribute):
                        continue
                    match: re.Match[str] | None = re.fullmatch(
                        r"(?:torch\.ops\.)?aten\.([a-zA-Z0-9_]+)(?:\.[a-zA-Z0-9_]+)?",
                        dotted(part),
                    )
                    if match:
                        op = match.group(1)
                        evidence = Evidence(
                            path,
                            part.lineno,
                            dotted(part),
                            "\n".join(
                                source.splitlines()[
                                    max(0, node.lineno - 1) : min(
                                        getattr(node, "end_lineno", node.lineno),
                                        node.lineno + 35,
                                    )
                                ]
                            ),
                        )
                        if evidence not in result[op]:
                            result[op].append(evidence)
    return result


def introduction(
    repo: Path, ref: str, evidence: Evidence, line: int
) -> tuple[str, int]:
    sha: str = git(
        repo, "blame", "--porcelain", "-L", f"{line},{line}", ref, "--", evidence.file
    ).split()[0]
    return sha, int(git(repo, "show", "-s", "--format=%ct", sha).strip())


def support_changes(
    repo: Path, ref: str, op: str, kind: str, since: int
) -> list[dict[str, str]]:
    words: tuple[str, ...] = ALIASES.get(op, (op,))
    pattern: str = (
        "conv1d"
        if kind == "manual-conv1d" or kind == "cpu-conv1d"
        else "|".join(re.escape(w) for w in words)
    )
    lines: list[str] = git(
        repo,
        "log",
        ref,
        f"--since-as-filter=@{since}",
        "--format=%H\t%ct\t%s",
        "-G",
        pattern,
        "--",
        "torch_spyre/ops/eager.py",
        "torch_spyre/_inductor",
    ).splitlines()
    changes: list[dict[str, str]] = []
    for line in reversed(lines):
        sha, timestamp, title = line.split("\t", 2)
        if int(timestamp) > since and re.search(
            r"enable|support|fix|lower|native|decomp|eager|layout", title, re.I
        ):
            changes.append(
                {
                    "sha": sha,
                    "title": title,
                    "url": f"https://github.com/{BACKEND_REPO}/commit/{sha}",
                }
            )
    return changes[-8:]


@dataclass
class Finding:
    operation: str
    kind: str
    helpers: list[Evidence]
    callers: dict[str, Evidence]
    introductions: list[str]
    support: list[Evidence]
    changes: list[dict[str, str]]
    coverage: list[str] = field(default_factory=list)
    issue_url: str | None = None

    @property
    def adapters(self) -> list[str]:
        return sorted(self.callers)

    @property
    def key(self) -> str:
        identity = [
            self.operation,
            self.kind,
            sorted(f"{h.file}:{h.symbol}" for h in self.helpers),
        ]
        return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]

    @property
    def marker(self) -> str:
        return f"<!-- obsolete-spyre-workaround:v1:{self.key} -->"


def discover(
    adapters_repo: Path, adapters_ref: str, spyre_repo: Path, spyre_ref: str
) -> list[Finding]:
    sources: Sources = read_sources(adapters_repo, adapters_ref)
    native: dict[str, list[Evidence]] = native_support(spyre_repo, spyre_ref)
    groups: dict[tuple[str, str, str], list[tuple[Function, int]]] = defaultdict(list)
    for fn in sources.functions.values():
        for op, kind, line in signals(fn):
            if op in native:
                # Independent CPU paths remain distinct. Manual Conv1d is one
                # shared migration across LFM2 and Qwen3.5 dense/MoE.
                owner = (
                    "shared" if kind in {"manual-conv1d", "keep-mask"} else fn.module
                )
                groups[(op, kind, owner)].append((fn, line))
    findings: list[Finding] = []
    cache: dict[tuple[str, str, int], list[dict[str, str]]] = {}
    for (op, kind, _), items in groups.items():
        helpers: set[str] = {fn.key for fn, _ in items}
        callers: dict[str, Evidence] = affected(sources, helpers)
        if not callers:
            continue
        introduced: list[tuple[str, int]] = [
            introduction(adapters_repo, adapters_ref, fn.evidence, line)
            for fn, line in items
        ]
        since: int = min(stamp for _, stamp in introduced)
        cache_key: tuple[str, str, int] = (op, kind, since)
        if cache_key not in cache:
            cache[cache_key] = support_changes(spyre_repo, spyre_ref, op, kind, since)
        changes: list[dict[str, str]] = cache[cache_key]
        if not changes:
            continue
        findings.append(
            Finding(
                op,
                kind,
                [fn.evidence for fn, _ in items],
                callers,
                sorted({sha for sha, _ in introduced}),
                native[op][:3],
                changes,
            )
        )
    return sorted(findings, key=lambda f: (-len(f.adapters), f.operation, f.key))


def obj(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ValueError("Expected a JSON object")
    return value


def integer(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("Expected an integer")
    return value


@dataclass(frozen=True)
class Diff:
    file: str
    patch: str | None


@dataclass
class Record:
    number: int
    issue_id: int
    url: str
    state: str
    text: str
    is_pr: bool
    files: list[Diff] = field(default_factory=list)


class HttpResponse(Protocol):
    def __enter__(self) -> HttpResponse: ...

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

    def read(self) -> bytes: ...


class GitHub:
    def __init__(
        self,
        token: str,
        repository: str,
        opener: Callable[..., HttpResponse] = urllib.request.urlopen,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository):
            raise ValueError("Invalid repository name")
        self.repository = repository
        self.token = token
        self.opener = opener
        self.sleep = sleep
        self.clock = clock

    def rate_limit_wait(self, error: urllib.error.HTTPError) -> float | None:
        """Seconds to wait if GitHub rejected the request for rate limiting.

        Rate-limited requests are rejected before processing, so waiting and
        resending is safe even for writes. Other 403s (permissions) are final.
        """
        if error.code not in {403, 429}:
            return None
        headers: Message = error.headers
        retry_after: str | None = headers.get("retry-after")
        if retry_after is not None and retry_after.strip().isdigit():
            return float(retry_after) + 1
        if headers.get("x-ratelimit-remaining") == "0":
            reset: str | None = headers.get("x-ratelimit-reset")
            if reset is not None and reset.strip().isdigit():
                return max(1.0, float(reset) - self.clock() + 1)
            return 60.0
        return None

    def request(
        self, path: str, method: str = "GET", payload: dict[str, object] | None = None
    ) -> object:
        request = urllib.request.Request(
            f"{API}/repos/{self.repository}/{path}",
            data=json.dumps(payload).encode() if payload is not None else None,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
            },
        )
        # Never retry writes after server errors: a lost response could
        # otherwise create duplicates. Rate-limit rejections are not processed.
        attempts: int = 3 if method == "GET" else 1
        attempt: int = 0
        rate_limit_waits: int = 0
        while True:
            try:
                response = self.opener(request, timeout=60)
                with response:
                    raw: bytes = response.read()
                value: object = json.loads(raw)
                return value
            except urllib.error.HTTPError as error:
                wait: float | None = self.rate_limit_wait(error)
                if wait is not None and rate_limit_waits < 3:
                    # The hourly window resets within an hour; cap one wait.
                    rate_limit_waits += 1
                    print(f"GitHub rate limit reached; waiting {wait:.0f}s", flush=True)
                    self.sleep(min(wait, 3700.0))
                    continue
                attempt += 1
                if (
                    method == "GET"
                    and error.code in {429, 500, 502, 503, 504}
                    and attempt < attempts
                ):
                    self.sleep(min(10, 2 ** (attempt - 1)))
                    continue
                raise

    def pages(self, path: str) -> list[dict[str, object]]:
        result: list[dict[str, object]] = []
        separator = "&" if "?" in path else "?"
        page = 1
        while True:
            value: object = self.request(f"{path}{separator}per_page=100&page={page}")
            if not isinstance(value, list):
                raise ValueError("Expected a paginated JSON array")
            result.extend(obj(item) for item in value)
            if len(value) < 100:
                return result
            page += 1

    def inventory(self, since: str | None = None) -> list[Record]:
        query: str = "issues?state=all&sort=updated&direction=desc"
        if since:
            query += "&since=" + urllib.parse.quote(since)
        items: list[dict[str, object]] = self.pages(query)

        def record(item: dict[str, object]) -> Record:
            number: int = integer(item["number"])
            text: str = (
                str(item.get("title") or "") + "\n" + str(item.get("body") or "")
            )
            if integer(item.get("comments", 0)):
                text += "\n" + "\n".join(
                    str(c.get("body") or "")
                    for c in self.pages(f"issues/{number}/comments")
                )
            is_pr: bool = "pull_request" in item
            files: list[Diff] = (
                [
                    Diff(
                        str(f["filename"]),
                        str(f["patch"]) if isinstance(f.get("patch"), str) else None,
                    )
                    for f in self.pages(f"pulls/{number}/files")
                ]
                if is_pr
                else []
            )
            # GitHub caps this endpoint at 3,000 files even with pagination.
            # At the cap, completeness cannot be established from this API.
            if len(files) >= 3000:
                raise ValueError(f"PR #{number} file inventory may be truncated")
            return Record(
                number,
                integer(item["id"]),
                str(item["html_url"]),
                str(item["state"]),
                text,
                is_pr,
                files,
            )

        # Only reads are parallelized; obtain every page/comment/diff before
        # publishing. Any worker failure aborts the entire inventory.
        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(record, items))

    def attach(self, parent: int, issue_id: int) -> None:
        try:
            self.request(
                f"issues/{parent}/sub_issues", "POST", {"sub_issue_id": issue_id}
            )
        except urllib.error.HTTPError as error:
            # API deployments have used both spellings. Retry only a schema
            # rejection, which cannot have mutated the hierarchy.
            detail = error.read().decode()
            if error.code != 422 or "missing required key: issue_id" not in detail:
                raise
            self.request(f"issues/{parent}/sub_issues", "POST", {"issue_id": issue_id})


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def contains(text: str, term: str) -> bool:
    return f" {normalize(term)} " in f" {normalize(text)} "


def removal_proposal(text: str, words: tuple[str, ...], symbols: list[str]) -> bool:
    """Require migration intent near the operation, not an incidental mention."""
    for paragraph in re.split(r"\n\s*\n", text):
        if not any(contains(paragraph, term) for term in (*words, *symbols)):
            continue
        if re.search(
            r"\b(retir\w*|remov\w*|replac\w*|eliminat\w*|obsolete|supersed\w*|unpatch\w*|reassess\w*|re.?evaluat\w*)\b",
            paragraph,
            re.I,
        ):
            return True
        # Original adapter PRs commonly explain *missing* native support.
        if re.search(
            r"unsupported|not supported|missing|cannot|can't", paragraph, re.I
        ):
            continue
        normalized = normalize(paragraph)
        for word in words:
            term = re.escape(normalize(word))
            if re.search(
                rf"\b(?:native|stock)\b.{{0,60}}\b{term}\b|\b{term}\b.{{0,60}}\b(?:native|stock)\b",
                normalized,
            ):
                return True
    return False


MARKER_PREFIX = "<!-- obsolete-spyre-workaround:v1:"


def identifier(text: str, name: str) -> bool:
    """Exact Python identifier match, unlike the word-normalizing ``contains``."""
    return (
        re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text)
        is not None
    )


def code_lines(lines: list[str]) -> str:
    """Drop comment-only lines and trailing comments from diff lines."""
    kept: list[str] = []
    for line in lines:
        code: str = line.split("#", 1)[0]
        if code.strip():
            kept.append(code)
    return "\n".join(kept)


def covers(record: Record, finding: Finding, parent: int) -> bool:
    if record.number == parent:
        return False
    if finding.marker in record.text:
        return True
    if MARKER_PREFIX in record.text:
        # An audit-generated issue owns exactly its own marked finding. Its body
        # names operations/adapters shared by other, distinct findings.
        return False
    symbols: list[str] = [h.symbol for h in finding.helpers]
    # Generic entry-point names (``forward``, ``_run_forward``) normalize to
    # common words ("run forward"), so prose cannot use them as scope. Diffs
    # below still match them, but only as exact identifiers in code lines.
    specific: list[str] = [name for name in symbols if name not in ENTRY_POINTS]
    words: tuple[str, ...] = ALIASES.get(finding.operation, (finding.operation,))
    operation: bool = any(contains(record.text, word) for word in words)
    symbol: bool = any(contains(record.text, name) for name in specific)
    adapter: bool = any(contains(record.text, name) for name in finding.adapters)
    if (
        (symbol and (operation or adapter)) or (operation and adapter)
    ) and removal_proposal(record.text, words, specific):
        return True
    helper_files: set[str] = {h.file for h in finding.helpers}
    caller_files: set[str] = {e.file for e in finding.callers.values()}
    for diff in record.files:
        if diff.file not in helper_files | caller_files:
            continue
        # GitHub omits/truncates patches for some large files. A helper file
        # without a patch is conservatively covered, rather than guessed novel.
        # Caller files (e.g. hf_common.py) are touched by too many PRs for that.
        if diff.patch is None:
            if diff.file in helper_files:
                return True
            continue
        removed_lines: list[str] = [
            line[1:]
            for line in diff.patch.splitlines()
            if line.startswith("-") and not line.startswith("---")
        ]
        added_lines: list[str] = [
            line[1:]
            for line in diff.patch.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
        removed: str = code_lines(removed_lines)
        added: str = code_lines(added_lines)
        # Adding the workaround does not cover its future removal. Nor do
        # context lines or a signature/type-hint-only edit to the same helper.
        if any(
            identifier(removed, name) and not identifier(added, name)
            for name in symbols
        ):
            return True
        scoped: bool = any(identifier(diff.patch, name) for name in symbols)
        native_added: bool = any(contains(added, word) for word in words)
        if scoped and native_added:
            original_lines: set[str] = {
                line
                for helper in finding.helpers
                if helper.file == diff.file
                for line in helper.excerpt.splitlines()
            }
            executable_removed: bool = any(
                line in original_lines
                and not re.match(r"\s*(?:#|def |async def |[\"'])", line)
                and re.search(r"[(@*]|\.cpu\b|\bkeep\b|_cpu\b", line)
                for line in removed_lines
            )
            if executable_removed:
                return True
    return False


def longest_run(text: str, char: str) -> int:
    runs: list[str] = re.findall(f"{re.escape(char)}+", text)
    return max((len(run) for run in runs), default=0)


def code_fence(text: str, language: str = "") -> str:
    fence: str = "`" * max(3, longest_run(text, "`") + 1)
    return f"{fence}{language}\n{text}\n{fence}"


def code_span(text: str) -> str:
    """Inline code that cannot be closed early by backticks inside ``text``."""
    text = " ".join(text.split())
    ticks: str = "`" * (longest_run(text, "`") + 1)
    pad: str = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{ticks}{pad}{text}{pad}{ticks}"


def issue_body(
    finding: Finding,
    repository: str,
    adapters_sha: str,
    spyre_sha: str,
    parent: int,
    run_url: str,
) -> str:
    helpers: str = "\n".join(
        f"- [`{h.file}:{h.symbol}`]({h.url(repository, adapters_sha)})"
        for h in finding.helpers
    )
    callers: str = "\n".join(
        f"- [`{name}`]({e.url(repository, adapters_sha)})"
        for name, e in sorted(finding.callers.items())
    )
    support: str = "\n".join(
        f"- [{e.symbol}]({e.url(BACKEND_REPO, spyre_sha)})" for e in finding.support
    )
    # Backend titles often end in "(#123)", which would otherwise link this
    # repository's unrelated #123; code spans render @/#/* literally.
    changes: str = "\n".join(
        f"- [{c['sha'][:10]}]({c['url']}) — {code_span(c['title'])}"
        for c in finding.changes
    )
    introductions: str = ", ".join(
        f"[`{sha[:10]}`](https://github.com/{repository}/commit/{sha})"
        for sha in finding.introductions
    )
    # Evidence is quoted as data. It never becomes executable workflow content.
    # A fenced block keeps decorators (``@torch.compile``) from becoming
    # @mentions and ``#123`` comments from becoming cross-references.
    excerpt: str = "\n".join(finding.helpers[0].excerpt.splitlines()[:24])
    quote: str = code_fence(excerpt, "python")
    return f"""{finding.marker}
<!-- obsolete-spyre-parent:{parent} -->
Parent issue: #{parent}.

Potential removal of **{finding.kind}** using native **aten.{finding.operation}**.
Affected adapter modules: **{len(finding.adapters)}**. Status: **candidate; Spyre validation pending**.

The source contains an adapter-owned CPU computation or rewritten operation, and current torch-spyre registers the corresponding native operation. Relevant backend runtime changes postdate the audited workaround lines. This is a source/history lead, not a verified removal or hardware validation result.

### Workaround and runtime callers

{helpers}

{callers}

Introduction/last change of the triggering workaround lines: {introductions}.

Source excerpt:

{quote}

### Current native support and later changes

{support}

{changes}

Read the native implementation's argument/layout guards and residual fallbacks before choosing a replacement. A support-related change can be a fix or a restricted extension; its date alone does not prove this adapter's call is supported.

### Acceptance

- [ ] Confirm the original workaround reason and the exact native overload, dtypes, shapes, layouts and configuration restrictions.
- [ ] Compare independent stock/reference outputs before preparation, then validate the affected prepared model/tower/drafter paths on Spyre.
- [ ] Cover relevant edge cases and state updates; reject unexpected fallback warnings and document precise remaining host stages.
- [ ] Replace the validated obsolete code, preserve family semantics and update required documentation/checks.
- [ ] Link the implementing PR with a closing keyword; retain the working path while support or numerical correctness is blocked.

Audited hf-adapters: `{adapters_sha}`. Audited upstream torch-spyre: `{spyre_sha}`.
No backend package was installed or tested by this discovery job. No performance improvement is claimed.
Audit run: {run_url or "local preview"}.
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def publish(
    findings: list[Finding],
    records: list[Record],
    client: GitHub,
    parent: int,
    adapters_sha: str,
    spyre_sha: str,
    run_url: str,
    save: Callable[[], None],
    snapshot_started: str | None = None,
) -> None:
    parent_record = obj(client.request(f"issues/{parent}"))
    if parent_record.get("state") != "open" or "pull_request" in parent_record:
        raise ValueError("Parent must be an open issue")
    attached: set[int] = {
        integer(i["id"]) for i in client.pages(f"issues/{parent}/sub_issues")
    }
    refreshed_at: str = snapshot_started or utc_now()
    for finding in findings:
        # Recheck recently changed/new records immediately before each write.
        # Advance the window each time: re-fetching everything changed since
        # the run began (with comments and PR files) multiplies API requests.
        # The new window starts before this read, so nothing falls in a gap.
        next_refresh: str = utc_now()
        updates: list[Record] = client.inventory(refreshed_at)
        refreshed_at = next_refresh
        by_number: dict[int, Record] = {r.number: r for r in records}
        by_number.update({r.number: r for r in updates})
        records[:] = list(by_number.values())
        matches: list[Record] = [r for r in records if covers(r, finding, parent)]
        finding.coverage = sorted({r.url for r in matches})
        own: Record | None = next(
            (
                r
                for r in matches
                if finding.marker in r.text
                and f"<!-- obsolete-spyre-parent:{parent} -->" in r.text
                and not r.is_pr
                and r.state == "open"
            ),
            None,
        )
        if own is not None:
            if own.issue_id not in attached:
                client.attach(parent, own.issue_id)
                attached.add(own.issue_id)
            finding.issue_url = own.url
            save()
            continue
        if matches:
            save()
            continue
        title = f"Audit {finding.kind}: retire aten.{finding.operation} workaround ({len(finding.adapters)} adapters)"
        body = issue_body(
            finding, client.repository, adapters_sha, spyre_sha, parent, run_url
        )
        item: dict[str, object] = obj(
            client.request("issues", "POST", {"title": title, "body": body})
        )
        finding.issue_url = str(item["html_url"])
        # Persist creation before attachment; next run can repair this precise
        # marked open issue if attachment fails, without creating another issue.
        save()
        client.attach(parent, integer(item["id"]))
        attached.add(integer(item["id"]))
        records.append(
            Record(
                integer(item["number"]),
                integer(item["id"]),
                finding.issue_url,
                "open",
                title + "\n" + body,
                False,
            )
        )
        save()


def write_reports(
    output: Path,
    findings: list[Finding],
    adapters_sha: str,
    spyre_sha: str,
    inventory_count: int,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    values = [
        {
            **asdict(f),
            "finding": f"{f.kind}: aten.{f.operation}",
            "adapters": f.adapters,
            "adapter_count": len(f.adapters),
            "key": f.key,
            "status": "covered" if f.coverage else "candidate",
        }
        for f in findings
    ]
    (output / "findings.json").write_text(json.dumps(values, indent=2) + "\n")
    rows = [
        "# Weekly obsolete-workaround audit",
        "",
        f"Adapters: `{adapters_sha}`; torch-spyre: `{spyre_sha}`.",
        f"Checked {inventory_count} existing issues/PRs (all states).",
        "",
        "| Finding | Adapters | Outcome |",
        "| --- | ---: | --- |",
    ]
    for f in findings:
        outcome = f.issue_url or (
            "Covered: " + ", ".join(f.coverage)
            if f.coverage
            else "New candidate (preview)"
        )
        rows.append(f"| {f.kind}: aten.{f.operation} | {len(f.adapters)} | {outcome} |")
    if not findings:
        rows += ["", "No source/history candidates found by the supported detectors."]
    (output / "report.md").write_text("\n".join(rows) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapters-repo", type=Path, default=Path("."))
    parser.add_argument("--adapters-ref", default="HEAD")
    parser.add_argument("--spyre-repo", type=Path, required=True)
    parser.add_argument("--spyre-ref", default="HEAD")
    parser.add_argument("--repository", default="torch-spyre/hf-adapters")
    parser.add_argument("--parent-issue", type=int, default=920)
    parser.add_argument("--output-dir", type=Path, default=Path("audit-results"))
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Create/attach only uncovered candidates; default is read-only",
    )
    args: argparse.Namespace = parser.parse_args(argv)
    token = os.environ.get("GH_TOKEN", "")
    if not token:
        parser.error(
            "GH_TOKEN is required for a complete duplicate check, including previews"
        )
    adapters_sha: str = git(
        args.adapters_repo, "rev-parse", f"{args.adapters_ref}^{{commit}}"
    ).strip()
    spyre_sha: str = git(
        args.spyre_repo, "rev-parse", f"{args.spyre_ref}^{{commit}}"
    ).strip()
    print(
        f"Scanning committed adapters {adapters_sha} against torch-spyre {spyre_sha}",
        flush=True,
    )
    findings: list[Finding] = discover(
        args.adapters_repo, adapters_sha, args.spyre_repo, spyre_sha
    )
    client = GitHub(token, args.repository)
    # Complete inventory is mandatory; API/parse failures abort before writes.
    print(
        f"Checking all issue/PR history for {len(findings)} source/history candidates",
        flush=True,
    )
    snapshot_started: str = utc_now()
    # Without candidates there is nothing to deduplicate; skip the inventory's
    # roughly one request per PR/commented item.
    records: list[Record] = client.inventory() if findings else []
    for f in findings:
        f.coverage = sorted({r.url for r in records if covers(r, f, args.parent_issue)})

    def save() -> None:
        write_reports(args.output_dir, findings, adapters_sha, spyre_sha, len(records))

    save()
    run_url: str = (
        os.environ.get("GITHUB_SERVER_URL", "https://github.com")
        + f"/{args.repository}/actions/runs/"
        + os.environ.get("GITHUB_RUN_ID", "")
        if os.environ.get("GITHUB_RUN_ID")
        else ""
    )
    if args.publish:
        publish(
            findings,
            records,
            client,
            args.parent_issue,
            adapters_sha,
            spyre_sha,
            run_url,
            save,
            snapshot_started,
        )
    summary: str | None = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a") as stream:
            stream.write((args.output_dir / "report.md").read_text())
    print(
        f"{len(findings)} candidates; {sum(not f.coverage and not f.issue_url for f in findings)} uncovered; {len(records)} existing records checked"
    )
    return 0
