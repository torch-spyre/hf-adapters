# Publish the reviewed wiki pages

Publication is explicit and updates only the wiki. Finish and validate both
pages first. Confirm GitHub authentication with `gh auth status`. Immediately
before publishing, use `git ls-remote` on the canonical `torch-spyre/hf-adapters`
remote and verify that `refs/heads/main` exactly matches the full audited SHA
shown in both pages. If they differ, stop and offer to audit the new revision.
Verify that both revision lines show the UTC committer date of that SHA, not
the date of the wiki update.
Do not publish a branch preview, a mismatched pair, or an incomplete artifact.

From the adapter repository root, call its shared wiki publisher with only the
two reviewed Markdown files. Substitute the preview directory in this example:

```sh
python - /path/to/reviewed-preview <<'PY'
import sys
from pathlib import Path

from utils.hot_models.wiki_publish import WIKI_REPOSITORY, publish_wiki_pages

directory = Path(sys.argv[1])
pages = {
    name: (directory / name).read_text(encoding="utf-8")
    for name in ("CPU-Offloading.md", "CPU-Offloading-by-Operation.md")
}
changed = publish_wiki_pages(
    f"https://github.com/{WIKI_REPOSITORY}.wiki.git",
    pages,
    author="CPU Offloading Source Audit",
    message="Update declared CPU offloads",
)
print("Published both pages." if changed else "Both pages are already current.")
PY
```

The helper commits both files together, preserves unrelated pages, skips an
unchanged update and handles concurrent wiki writes without force-pushing. If
it fails, report the error and keep the local previews. Do not bypass its
checks or push to another repository.
