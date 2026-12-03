# RFC 48 sparse MoE experiment

Set `SPYRE_MOE_IMPL=sparse_prefill` before preparing/loading the model to select
the experimental chunked prefill in the Gemma4 and OLMoE adapters. Set it to
`sparse` to also select whole-batch decode over the union of selected experts.
The default, `current`, selects the existing implementation.

The implementation is in `hf_adapters/sparse_moe.py`. It follows
[RFC 48](https://github.com/torch-spyre/RFCs/pull/48), using
`torch.ops.spyre.non_zero_pos_to_idx(x, dim=0, padval=-inf)` and
`torch.ops.spyre.count_non_zero_div_ceil(x, divisor=512, dim=0)` directly.
The count is the number of tiles, with zero mapped to one. This path is for
compiler bring-up and supplies no replacement device kernels.

Prefill processes one chunk supplied by the caller, padding its final tile to
512-token granularity. The prepared token-id capacity is `512 * ceil(E/K)`,
which is 8192 at E=128, K=8; larger inputs must be chunked by the caller.
There is no loop over chunks inside the MoE graph. A scan and expert-base add
produce expert-list addresses; top-k **values** select K finite addresses per
token. Only `Tq*K` replicated int32 token sticks are scattered into the
expert-major list, initialized with pad token `Tq`. Routing weights stay in
token-major `[Tq+16,E,64]` df16 sticks and are gathered inside each tile.
A zero input row and sink output row handle unused slots. Expert and
token-tile loops use `for_each_tile`; the inner loop receives the FP32 tile
count through `active_count`, with a static capacity of `Tq/512`. Output
accumulation uses functional gather/add/scatter.

Selected expert ids are passed from the router. Scan/count operate on this
membership mask, preserving K finite addresses even if a selected weight
becomes zero through underflow or an expert scale. For positive sparse weights
the scan positions match the RFC. Padding rows retain K unique selected ids
and zero weights.

The adapters retain their activation, router precision, normalization, and
expert-scale semantics. Decode selection uses score magnitude because Gemma4
scales may be signed. Token ids occupy 32-element int32 sticks; routing weights
occupy 64-element df16 sticks. Layout conversion, unstaggering, and index-to-address conversion are
left to the backend. `aten.scatter` requires logical int64 indices, which Spyre
stores as int32, so the FP32 scan positions are cast at that boundary.

TP continues to slice each expert's intermediate dimension and reduce routed
partials outside these functions. Gemma4's dense and routed branches have
separate output RMS normalizations, so their reductions cannot be replaced by
one reduction of their combined partials before those normalizations. The
existing model-specific collective placement is retained. OLMoE does not gain
a new TP implementation from this experiment.

`tests/cpu/test_sparse_moe_rfc48.py` checks packing, empty/skewed experts, tails,
caller chunk-capacity checks, 512-token granularity, both activations, signed/zero scales,
selected zero weights, FP32 address precision,
and 4-/8-way intermediate-dimension partial sums. These tests explicitly use
diagnostic CPU implementations of the proposed ops and a CPU executor for
tile semantics from `tests/_sparse_moe_reference.py`; they do not validate
Inductor or device execution. No test helpers are imported by model code.

On the development workspace, the rebuilt-stack report and device probes are
under `/mnt/devel/inductor_src/analysis/moe-rfc48-rebuilt-20261203-162937/`.
The rebuilt `sentient/deeptools` accepts current torch-spyre JSON. With scan/count
PRs #6627/#6815 and selected scatter/loop/layout fixes, independent FP32 scan and
both count ops pass at 8192 tokens; the router, device-loaded loop bounds, and an
isolated FFN tile also execute. Full sparse prefill and decode remain blocked.
An FP16-to-FP32 conversion feeding scan misplaces expert lanes at 512 tokens,
and packing rejects a broadcast stick expression. The nested expert/token loop
loses the outer accumulator's dependency on the inner loop result during
splicing, so dead-code elimination removes the FFN and the scheduler rejects
an empty token-loop body. The additional outer chunk loop has been removed.
Decode's selection carries a dummy stick in its FP16 source `[B,E,32]` through
batch reduction and FP32 conversion. Its next rejection is the packed int32
expert-id scatter source layout, before the expert loop runs. Raw FP32
selection readback also encounters a separate native stick-pair restriction.
The reports under `analysis/moe-rfc48-20261202/` and `analysis/moe-rfc48/`
record historical stacks.
