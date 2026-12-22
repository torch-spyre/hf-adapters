# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Two-card coverage for the Spyre vocab-parallel embedding data path.

Run with::

    SPYRE_DEVICES=0,1 torchrun --nproc-per-node=2 -m pytest -q -s \
        tests/spyre/test_tp_embedding_collective_spyre.py
"""

import os

import pytest
import torch
import torch.distributed as dist
import torch_spyre  # noqa: F401
from torch_spyre.model_utils import _dma_to_spyre_indirect_access
from transformers.models.gemma2.modeling_gemma2 import Gemma2TextScaledWordEmbedding

from hf_adapters.hf_common import to_default_device_layout
from hf_adapters.spyre_tensor_parallel import SpyreEmbeddingRowwiseParallel

if int(os.environ.get("WORLD_SIZE", "1")) != 2:
    pytest.skip("requires a two-rank torchrun", allow_module_level=True)


class _WorldMesh:
    @staticmethod
    def size():
        return dist.get_world_size()

    @staticmethod
    def get_group():
        return dist.group.WORLD

    @staticmethod
    def get_local_rank():
        return dist.get_rank()


@pytest.mark.usefixtures("spyre_tp_group")
@pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_vocab_parallel_embedding_on_device(
    dtype: torch.dtype, id_dtype: torch.dtype
) -> None:
    rank = dist.get_rank()
    device = torch.device("spyre", rank)
    # Straddle 2**16 with uneven shards. Neither FP16 nor BF16 can distinguish
    # the adjacent IDs, so ownership must be resolved using integer operations.
    vocab_size = 131073
    split = (vocab_size + 1) // 2
    start, end = (0, split) if rank == 0 else (split, vocab_size)
    hidden_size = 1024

    def signature(ids: torch.Tensor) -> torch.Tensor:
        # Small nonzero integers are exactly representable in either dtype.
        columns = torch.arange(hidden_size, dtype=torch.int32) % 17
        return ((ids.unsqueeze(-1) % 113) + 1 + columns).to(dtype)

    rows = torch.arange(start, end, dtype=torch.int32)
    weight = _dma_to_spyre_indirect_access(signature(rows), device=device)
    embedding = torch.nn.Embedding(vocab_size, hidden_size, device="meta")
    SpyreEmbeddingRowwiseParallel().install_forward(embedding, _WorldMesh())
    embedding.weight = torch.nn.Parameter(weight, requires_grad=False)
    # Muse installs aliases after loading. Exercise both ownership directions.
    embedding._spyre_token_id_aliases = ((131072, 0), (81, 120000))
    for batch, tokens in (
        (3, [0, 81, 65535, 65536, 65537, 65538, 120000, 131072] * 8),
        (1, [131072]),
        (1, [81]),
        (1, [65537]),
    ):
        ids = torch.tensor([tokens], dtype=id_dtype).repeat(batch, 1)
        reference_ids = ids.clone()
        reference_ids[ids == 131072] = 0
        reference_ids[ids == 81] = 120000
        actual = embedding(ids.to(device)).cpu()
        torch.testing.assert_close(actual, signature(reference_ids), rtol=0, atol=0)

    dist.barrier()


@pytest.mark.usefixtures("spyre_tp_group")
@pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scaled_embedding_decoder_layout(dtype: torch.dtype) -> None:
    # Checking just the host copy of the collective misses the layout failure
    # at the boundary between the compiled embedding and the first block.
    rank = dist.get_rank()
    device = torch.device("spyre", rank)
    with torch.device("meta"):
        embedding = Gemma2TextScaledWordEmbedding(2048, 2304, 0, embed_scale=2.0)
    embedding.embed_scale = torch.tensor(2.0, dtype=dtype, device=device)
    SpyreEmbeddingRowwiseParallel().install_forward(embedding, _WorldMesh())
    rows = torch.arange(2048)[:, None] % 113 + 1
    table = (rows + torch.arange(2304) % 17).to(dtype)
    local = _dma_to_spyre_indirect_access(table.chunk(2)[rank], device=device)
    embedding.weight = torch.nn.Parameter(local, requires_grad=False)
    ids = torch.tensor([[0, 1023, 1024, 2047]], dtype=torch.int32).repeat(1, 16)
    with torch.inference_mode():
        actual = to_default_device_layout(embedding(ids.to(device)))
    torch.testing.assert_close(actual.cpu(), table[ids.long()] * 2, rtol=0, atol=0)
    dist.barrier()
