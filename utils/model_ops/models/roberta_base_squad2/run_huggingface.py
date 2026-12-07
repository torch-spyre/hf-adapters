# Copyright 2025 The Torch-Spyre Authors.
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

import os

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from utils.torchop_yaml import TorchOpCollector, require_cuda, setup_logging


def main():
    setup_logging()
    require_cuda()

    model_path = "deepset/roberta-base-squad2"
    question = "Where is the Thomas J. Watson Research Center located?"
    context = (
        "The Thomas J. Watson Research Center is the headquarters of IBM Research. "
        "It is located in Yorktown Heights, New York."
    )

    device = "cuda"
    model = AutoModelForQuestionAnswering.from_pretrained(model_path).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    encoded_input = tokenizer(
        question, context, return_tensors="pt", truncation=True
    ).to(device)

    model = torch.compile(model)

    with TorchOpCollector(model=model) as ctx:
        with torch.no_grad():
            model(**encoded_input)

    # print traced torch ops
    for op in ctx.ops_list:
        print(op)
    print(f"Total ops traced: {len(ctx.ops_list)}")

    # List of ops with generated test cases
    print("List of ops with test cases generated")
    for op in ctx.test_gen_ops:
        print(op, ctx.test_case_count[op])
    print(f"Total ops with test configs generated: {len(ctx.test_gen_ops)}")

    ctx.write_yaml(
        os.path.basename(model_path),
        supported_dtypes=[
            "float16",
            "float32",
            "float64",
            "bfloat16",
            "half",
            "int32",
            "int64",
            "bool",
        ],
    )


if __name__ == "__main__":
    main()
