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

"""Compare Lumi-Embed's EOS vectors against CPU and time Sentence Transformers.

Run once per checkpoint or local snapshot in a fresh process, with the
repository on PYTHONPATH and SPYRE_KERNEL_CACHE=1.
"""

import argparse
import gc
import json
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from torch._dynamo.utils import counters

import hf_adapters.st_backend  # noqa: F401
from scripts.bench_spyre_graphs import kernel_counts


def encode(model, texts):
    return model.encode(
        texts, output_value=None, convert_to_numpy=False, show_progress_bar=False
    )


def vectors(rows):
    return torch.stack([row["sentence_embedding"].float().cpu() for row in rows])


def measure(model, texts):
    graphs = counters["stats"]["unique_graphs"]
    before = kernel_counts()
    start = perf_counter()
    rows = encode(model, texts)
    elapsed = perf_counter() - start
    hits, misses = (b - a for a, b in zip(before, kernel_counts()))
    return rows, {
        "ms": elapsed * 1000,
        "graphs": counters["stats"]["unique_graphs"] - graphs,
        "hits": hits,
        "misses": misses,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Use a single query then a batch that crosses the 512-token KV boundary.",
    )
    args = parser.parse_args()
    kwargs = {"model_kwargs": {"dtype": torch.bfloat16}}
    cpu = SentenceTransformer(args.checkpoint, device="cpu", **kwargs)
    query = cpu.prompts["query"] + "Qual é a capital do Brasil?"
    answer = "Brasília é a capital do Brasil."
    other = "A água é formada por hidrogênio e oxigênio."
    batches = [
        [query, answer, other],
        [query, "O Brasil é um país da América do Sul. " * 8 + answer, other],
    ]
    if args.extended:
        batches = [
            [query],
            [query, "O Brasil é um país da América do Sul. " * 54 + answer, other],
        ]
    expected = [encode(cpu, texts) for texts in batches]
    del cpu
    gc.collect()
    model = SentenceTransformer(args.checkpoint, backend="spyre", **kwargs)
    for texts, ref in zip(batches, expected):
        rows, first = measure(model, texts)
        emb = vectors(rows)
        gold = vectors(ref)
        cos = F.cosine_similarity(emb, gold)
        lengths = []
        for row in rows:
            valid = row["attention_mask"].bool()
            lengths.append(int(valid.sum()))
            last = row["token_embeddings"][valid][-1].float()
            torch.testing.assert_close(
                row["sentence_embedding"].float(),
                F.normalize(last, dim=0),
                rtol=0.01,
                atol=1e-5,
            )
        print(
            "FIRST",
            json.dumps(
                dict(
                    first,
                    lengths=lengths,
                    cos=cos.tolist(),
                    norms=emb.norm(dim=1).tolist(),
                    cpu_scores=F.cosine_similarity(gold[:1], gold[1:]).tolist(),
                    spyre_scores=F.cosine_similarity(emb[:1], emb[1:]).tolist(),
                )
            ),
            flush=True,
        )
        if not (cos >= 0.99).all() or (
            len(rows) > 1
            and (emb[1:] @ emb[0]).argmax() != (gold[1:] @ gold[0]).argmax()
        ):
            raise RuntimeError("Embedding accuracy or ranking mismatch")
        warm = []
        for _ in range(3):
            repeat, stats = measure(model, texts)
            torch.testing.assert_close(vectors(repeat), emb)
            warm.append(stats)
        ms = median(run["ms"] for run in warm)
        print(
            "WARM",
            json.dumps(
                dict(
                    ms=ms,
                    texts_per_s=1000 * len(texts) / ms,
                    tokens_per_s=1000 * sum(lengths) / ms,
                    graphs=sum(r["graphs"] for r in warm),
                    misses=sum(r["misses"] for r in warm),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
