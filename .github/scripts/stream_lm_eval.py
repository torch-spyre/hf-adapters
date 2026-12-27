"""Relay one quality case's run.log to Actions while spyre-bench captures stdout."""

import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path


def main() -> int:
    results = Path(os.environ["LM_EVAL_OUTPUT_DIR"])
    with subprocess.Popen(sys.argv[1:]) as bench, ExitStack() as files:
        log = None
        while True:
            # Poll before reading so even a fast exit gets a final drain.
            status = bench.poll()
            if log is None:
                path = next(results.glob("attachments/*/*/run.log"), None)
                if path is not None:
                    log = files.enter_context(path.open("rb"))
            if log is not None:
                while chunk := log.read(65536):
                    # Show carriage-return progress bars as lines in Actions.
                    sys.stdout.buffer.write(chunk.replace(b"\r", b"\n"))
                    sys.stdout.buffer.flush()
            if status is not None:
                return status
            time.sleep(0.5)


if __name__ == "__main__":
    sys.exit(main())
