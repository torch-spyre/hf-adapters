"""Record the shared runner and the tested software for spyre-bench."""

import json
import os
import re
import socket
from pathlib import Path


def main() -> None:
    node = os.environ.get("RUNNER_NAME") or socket.gethostname()
    env_file = Path(os.environ["GITHUB_WORKSPACE"]) / "bench-env.json"
    environment = {
        "fingerprint": {},
        "observations": {},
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
    print(f"node={node}; subject={subject_id or '(none)'}; attrs={pins}")


if __name__ == "__main__":
    main()
