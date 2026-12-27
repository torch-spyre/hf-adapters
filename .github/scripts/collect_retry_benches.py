#!/usr/bin/env python3
"""Builds the pod-level-retry matrix for bench-on-demand.yml's bench legs.

A failed `bench` leg calls .github/actions/save-failed-suite-descriptor with
job_key=bench, which uploads a `failed-suite-<attempt>-bench-<idx>` artifact
naming the leg's model. This turns those into the retry jobs' strategy.matrix.

Called twice per run, as torch-spyre's collect_retry_suites.py is: the early
wave polls (--wait-for-failure) and returns at the first failed leg, so a retry
claims a pod while the matrix still runs; the final wave runs after the fan-in
and takes whatever failed since, minus what the early wave claimed.

    python3 collect_retry_benches.py --repo "$GITHUB_REPOSITORY" \
        --run-id "$GITHUB_RUN_ID" --run-attempt "$GITHUB_RUN_ATTEMPT" \
        [--wait-for-failure] [--exclude-matrix=...]
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Stdlib only: the collector jobs run bare `python3`, with no venv.

# bench-on-demand.yml's fan-in job; a rename on either side strands the poller.
FANIN_JOB_NAME = "Bench legs fan-in"

# job_key the bench legs stamp in, and the artifact name's middle segment.
JOB_KEY = "bench"

TRANSIENT_HTTP_CODES = ("429", "502", "503", "504")


def descriptor_prefix(run_attempt: str) -> str:
    """Artifact-name prefix of this attempt's bench descriptors."""
    # The artifacts API is run-scoped, so a re-run still sees attempt 1's.
    return f"failed-suite-{run_attempt}-{JOB_KEY}-"


def normalize(descriptor: dict) -> dict:
    """A failed leg's descriptor -> a retry matrix entry."""
    # `model` is the bench matrix's only knob, and "" for the one smoke leg.
    return {"model": descriptor.get("model", "")}


def entry_key(entry: dict) -> str:
    """Dedup key: the whole entry, so a name alone cannot cost a retry."""
    return json.dumps(entry, sort_keys=True)


def build_matrix(descriptors, exclude=()):
    """Normalized retry entries for these descriptors, minus `exclude`."""
    seen = set(exclude)
    entries = []
    for descriptor in descriptors:
        entry = normalize(descriptor)
        if entry_key(entry) in seen:
            continue
        seen.add(entry_key(entry))
        entries.append(entry)
    return entries


def _gh(args: list, max_attempts: int = 5, base_delay: int = 2, text: bool = False):
    """`gh api`, retrying only a transient 5xx or a rate-limit 429."""
    for attempt in range(1, max_attempts + 1):
        result = subprocess.run(["gh", "api", *args], capture_output=True, text=text)
        if result.returncode == 0:
            return result
        err = result.stderr if text else result.stderr.decode("utf-8", "replace")
        # A permanent 404 would only burn the budget a real 502 needs.
        if not any(c in err for c in TRANSIENT_HTTP_CODES) or attempt == max_attempts:
            raise RuntimeError(f"gh api {args[0]} failed: {err.strip()}")
        delay = base_delay * (2 ** (attempt - 1))
        print(f"[retry] gh api attempt {attempt}/{max_attempts}, again in {delay}s")
        time.sleep(delay)
    raise AssertionError("unreachable")


def list_artifacts(repo: str, run_id: str):
    """Every artifact name in the run, as {name: id}."""
    # --paginate: 30/page by default, and page 2+ is dropped in silence.
    listing = _gh(
        [
            "--paginate",
            f"/repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100",
            "--jq",
            ".artifacts[] | {id: .id, name: .name}",
        ],
        text=True,
    )
    # gh rejects --slurp with --jq, so this is a per-object JSON stream.
    return {
        obj["name"]: obj["id"]
        for obj in (json.loads(ln) for ln in listing.stdout.splitlines() if ln.strip())
    }


def select(artifacts: dict, prefix: str):
    """This attempt's bench descriptors, as {name: id}."""
    return {n: i for n, i in artifacts.items() if n.startswith(prefix)}


def download_descriptors(repo: str, names_to_ids: dict, out_dir: Path):
    """Each named artifact's suite.json, in sorted-by-name order."""
    descriptors = []
    for name in sorted(names_to_ids):
        result = _gh([f"/repos/{repo}/actions/artifacts/{names_to_ids[name]}/zip"])
        dest = out_dir / name
        dest.mkdir(parents=True, exist_ok=True)
        zip_path = out_dir / f"{name}.zip"
        zip_path.write_bytes(result.stdout)
        subprocess.run(
            ["unzip", "-q", "-o", str(zip_path), "-d", str(dest)], check=True
        )
        descriptors.append(json.loads((dest / "suite.json").read_text()))
    return descriptors


def fanin_complete(repo: str, run_id: str, attempt: str, job_name: str) -> bool:
    """Has the fan-in job finished, i.e. is every bench leg done?"""
    # The job's own completion, not an artifact that can fail to appear.
    jobs = _gh(
        [
            "--paginate",
            f"/repos/{repo}/actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100",
            "--jq",
            ".jobs[] | {name: .name, status: .status}",
        ],
        text=True,
    )
    return any(
        job_name in obj["name"] and obj["status"] == "completed"
        for obj in (json.loads(ln) for ln in jobs.stdout.splitlines() if ln.strip())
    )


def wait_for_failure(
    repo, run_id, attempt, prefix, fanin_job, poll_secs, deadline_secs
):
    """Poll until the first descriptor, the fan-in, or the deadline.

    A leg uploads its descriptor before it finishes, so the fan-in means no
    failure is still in flight; an upload not yet visible through the
    eventually-consistent artifacts API is the final wave's to find.
    """
    deadline = time.monotonic() + deadline_secs
    artifacts: dict = {}
    while True:
        try:
            artifacts = list_artifacts(repo, run_id)
            failed = select(artifacts, prefix)
            if failed:
                print(f"First failure(s) visible: {len(failed)} bench leg(s).")
                return artifacts
            if fanin_complete(repo, run_id, attempt, fanin_job):
                print("Bench legs fanned in with no descriptor; nothing to do.")
                return artifacts
        # This wave is a head start, so one 502 must not cost the whole of it.
        except (RuntimeError, OSError, ValueError) as err:
            print(f"::warning::Could not read the run's state, retrying: {err}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            # Safety valve: the final wave still retries every failed leg.
            print(
                f"::warning::Gave up waiting for the bench matrix after "
                f"{deadline_secs}s; leaving every retry to the final wave."
            )
            return artifacts
        time.sleep(min(poll_secs, remaining))


def build_parser() -> argparse.ArgumentParser:
    """The CLI. --exclude-matrix needs --opt=value, as argparse reads a dash."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/repo")
    parser.add_argument("--run-id", required=True, help="Workflow run ID")
    parser.add_argument("--run-attempt", required=True, help="GITHUB_RUN_ATTEMPT")
    parser.add_argument("--out-dir", default="failed_benches", help="Where to unzip")
    parser.add_argument(
        "--wait-for-failure",
        action="store_true",
        help="Early wave: poll until the first failure, the fan-in, or the deadline",
    )
    parser.add_argument(
        "--fanin-job-name",
        default=FANIN_JOB_NAME,
        help="Display name of the fan-in job that means every leg is done",
    )
    parser.add_argument(
        "--poll-secs",
        type=int,
        default=60,
        help="Seconds between listings; the REST budget is per repo per hour",
    )
    parser.add_argument(
        "--deadline-secs",
        type=int,
        default=330 * 60,
        help="Cap on polling; the final wave covers whatever is missed",
    )
    parser.add_argument(
        "--exclude-matrix",
        default="",
        help="Final wave: the early wave's `matrix` output, already claimed",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    prefix = descriptor_prefix(args.run_attempt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.wait_for_failure:
        artifacts = wait_for_failure(
            args.repo,
            args.run_id,
            args.run_attempt,
            prefix,
            args.fanin_job_name,
            args.poll_secs,
            args.deadline_secs,
        )
    else:
        artifacts = list_artifacts(args.repo, args.run_id)

    failed = select(artifacts, prefix)
    print(f"Descriptors: {len(failed)} failed bench leg(s).")

    # Empty excludes nothing: a wave that did not run costs no leg its retry.
    exclude = []
    if args.exclude_matrix.strip():
        exclude = [
            entry_key(e) for e in json.loads(args.exclude_matrix).get("include", [])
        ]
        print(f"Already claimed by the early wave: {len(exclude)} leg(s).")

    entries = build_matrix(
        download_descriptors(args.repo, failed, out_dir), exclude=exclude
    )
    for entry in entries:
        print(f"  retry: {entry['model'] or '(the single smoke leg)'}")

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a") as f:
            # {"include": [...]} keeps `matrix.model` the first attempt's name.
            f.write(f"matrix={json.dumps({'include': entries})}\n")
            f.write(f"has_failed={'true' if entries else 'false'}\n")
    else:
        print(json.dumps({"include": entries}, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
