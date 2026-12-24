"""Warm the English Punkt tables used to score IFEval on CCC."""

import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

REVISION = "4f15a3d89eefe9748ec1c05be495d91289197155"
URL = f"https://raw.githubusercontent.com/nltk/nltk_data/{REVISION}/packages/tokenizers/punkt_tab.zip"
ARCHIVE_SHA256 = "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"
ENGLISH = {
    "abbrev_types.txt": "92a3e070f43d9b4c5534758ca40ad7343b04e7e29bfe0c2eb658a39445a4f779",
    "collocations.tab": "8e2da1225e4dd2cc9dba261ee231ccb134859e21b46006e7f472c5ee269af0cf",
    "ortho_context.tab": "4bbcca25ed3d3f06c02402abf8419b9f033b8adc06e7b482eca4e45f81a5dc4c",
    "sent_starters.txt": "f3f8535483e1dba487241b764945168123bca3209a9645e59acd1225dc76edac",
}


def verified(directory: Path) -> bool:
    return all(
        (directory / name).is_file()
        and hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
        for name, digest in ENGLISH.items()
    )


def warm(cache: Path, *, force: bool = False) -> None:
    english = cache / "tokenizers/punkt_tab/english"
    if not force and verified(english):
        print(f"Verified cached IFEval tokenizer: {english}")
        return
    english.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=english.parent) as workspace:
        stage = Path(workspace)
        archive = stage / "punkt_tab.zip"
        with urllib.request.urlopen(URL, timeout=60) as response:
            with archive.open("wb") as out:
                shutil.copyfileobj(response, out)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Unexpected SHA-256 for punkt_tab.zip; cache not updated")
        tables = stage / "english"
        tables.mkdir()
        with zipfile.ZipFile(archive) as package:
            for name in ENGLISH:
                (tables / name).write_bytes(package.read(f"punkt_tab/english/{name}"))
        if not verified(tables):
            raise ValueError("English Punkt tables do not match the CCC reference")
        if english.exists():
            for name in ENGLISH:
                (tables / name).replace(english / name)
        else:
            tables.rename(english)
    print(f"Installed verified IFEval tokenizer: {english}")


if __name__ == "__main__":
    warm(Path(os.environ["NLTK_DATA"]), force=os.getenv("FORCE_DOWNLOAD") == "true")
