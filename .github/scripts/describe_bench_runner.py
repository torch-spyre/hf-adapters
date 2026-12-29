"""Record the shared runner and the tested software for spyre-bench."""

import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

PROBE_TIMEOUT_S = 60


def probe_python() -> str:
    """The interpreter that has spyre_bench: the engine's venv, not this step's bare python3."""
    venv = (
        Path(os.environ.get("GITHUB_WORKSPACE", "")) / ".bench-venv" / "bin" / "python"
    )
    return str(venv) if venv.exists() else sys.executable


def probe_host() -> dict:
    """What the engine's probe reads of this host, as `{fingerprint, observations}` maps.

    An engine without the module, a failure, or non-JSON all leave the empty maps: a leg must not
    lose its numbers to a probe that could not read the host.
    """
    try:
        p = subprocess.run(
            [probe_python(), "-m", "spyre_bench.spyre.probe"],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if p.returncode != 0:
        return {}
    try:
        doc = json.loads(p.stdout)
    except ValueError:
        return {}
    return doc if isinstance(doc, dict) else {}


def _map(doc: dict, key: str) -> dict:
    got = doc.get(key)
    return got if isinstance(got, dict) else {}


def main() -> None:
    node = os.environ.get("RUNNER_NAME") or socket.gethostname()
    env_file = Path(os.environ["GITHUB_WORKSPACE"]) / "bench-env.json"
    # Was a hard-coded {}, so env_id hashed an empty map and every amd64 host shared one identity.
    probe = probe_host()
    environment = {
        "fingerprint": _map(probe, "fingerprint"),
        "observations": _map(probe, "observations"),
        "node": node,
        "qualified": False,
        "clean": {"exclusive": "none", "co_tenants": "unknown", "node": node},
    }
    env_file.write_text(json.dumps(environment, indent=2, sort_keys=True))

    # Perf passes the full identity record; quality derives the ID on each pod.
    artifact_id = os.environ.get("ARTIFACT_RECORD", "").partition("|")[0]
    subject_id = artifact_id or os.environ.get("PREBAKED_IMAGE", "")
    ref = os.environ.get("REF_IN", "")
    lineage = (
        ref
        if ref and not re.fullmatch(r"[0-9a-f]{7,40}", ref)
        else os.environ.get("BRANCH_IN", "")
    )
    attrs = {
        "subject.dep.hf-adapters": os.environ["TARGET_SHA"],
        "subject.lineage": lineage,
    }
    # The orchestrator knows the pins for every component and takes precedence.
    for pair in os.environ.get("ATTRS_IN", "").split(","):
        key, sep, value = pair.partition("=")
        if sep and key.strip().startswith("subject."):
            attrs[key.strip()] = value.strip()
    # Only include values that round-trip through the engine's KEY=VALUE,... format.
    pins = ",".join(
        f"{key}={value}"
        for key, value in sorted(attrs.items())
        if value and not re.search(r"[,=\s]", value)
    )
    with open(os.environ["GITHUB_ENV"], "a") as output:
        print(f"BENCH_ENV_FILE={env_file}", file=output)
        print(f"BENCH_SUBJECT_ID={subject_id}", file=output)
        print(f"BENCH_SUBJECT_ATTRS={pins}", file=output)
    fp = environment["fingerprint"]
    machine = " ".join(
        x for x in (fp.get("env.fp.host.vendor"), fp.get("env.fp.host.product")) if x
    )
    print(f"node={node}; subject={subject_id or '(none)'}; attrs={pins}")
    print(f"host={machine or '(not named)'}; fingerprint keys={len(fp)}")
    if not fp:
        # env_id is the fingerprint's hash: an empty map gives every host one identity.
        print(
            "::warning title=Empty bench fingerprint::the probe read no host attributes, so "
            f"this leg's env_id is the hash of an empty map ({probe_python()} ran no probe)"
        )


if __name__ == "__main__":
    main()
