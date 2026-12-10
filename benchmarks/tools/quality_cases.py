# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Select catalogued LM quality cases for Make or the CI worker matrix."""

import argparse
import json
from pathlib import Path

import yaml

CATALOG = Path(__file__).resolve().parents[1] / "lm-eval/lm-eval.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matrix", action="store_true", help="Emit a GitHub Actions include matrix"
    )
    parser.add_argument(
        "models", nargs="*", help="Restrict to these Hugging Face model paths"
    )
    args = parser.parse_args()
    matrix = yaml.safe_load(CATALOG.read_text())["spec"]["matrix"]
    axes = matrix["axes"]
    tokens = {
        m["patch"]["workload"]["flags"]["eval_model"]: m["token"] for m in axes["model"]
    }
    models = list(dict.fromkeys(args.models)) or list(tokens)
    unknown = set(models) - tokens.keys()
    if unknown:
        parser.error(f"Models outside the LM evaluation catalog: {sorted(unknown)}")
    rows = [
        {
            "case": matrix["name_template"].format(
                model=tokens[model], benchmark=b["token"]
            ),
            "model": model,
            "benchmark": b["patch"]["workload"]["eval"]["task"],
        }
        for model in models
        for b in axes["benchmark"]
    ]
    if args.matrix:
        if len(rows) > 256:
            parser.error("Matrix exceeds 256 jobs; select fewer models")
        print(json.dumps({"include": rows}))
    else:
        print(",".join(row["case"] for row in rows))


if __name__ == "__main__":
    main()
