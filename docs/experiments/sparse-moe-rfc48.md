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
token. A17b uses `destination.index_put((addresses,), token_ids)`: `[Tq,K]`
row indices and `[Tq,1,32]` int32 token ids broadcast over K. Only `Tq*K`
sticks are written into the expert-major list, initialized with pad token
`Tq`; no expanded scatter index or repeated source gather is needed.
Routing weights stay in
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
left to the backend. FP32 scan positions are cast to logical int64 at PyTorch
indexing boundaries; Spyre stores these indices as int32. The broadcast
`index_put` pattern depends on torch-spyre #6830.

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

The earlier single-card development stack passed isolated routing/FFN probes for
512- and 1024-token prefill, partial chunks, and decode batches 1, 8, and 32.
Gemma4 model-dimension prefill also executes at 8192 tokens. These results
used development versions of the torch-spyre scan/count, scatter, layout,
active-count, and native-transfer fixes. They do not establish compatibility
with upstream main.

Gemma4 full-model tests and layer comparisons show a performance regression
against the existing path. Accumulator layout and allocation reuse need work.
spyre-inference's model-dimension batch-8 decode still rejects an indirect
routing-weight restickify. Multi-card execution has not been validated.

Partial-chunk padding currently contributes synthetic selected-ID membership
and can add expert tiles despite zero routing weights. Excluding these rows
from membership/counts and token-list entries remains a follow-up. The
cast-before-padding arrangement remains a workaround for compiler
environment-recovery failures.

The December 9 A17b update removes the expanded packing index and repeated
source gather. With torch-spyre #6830 applied, both helpers produce exact
lists, weight pools, and tile counts at 512 and 8192 tokens, including skewed
routing. These checks include runtime-produced FP32 scan/top-k addresses.
Integrated prefill at 512, 1024, and 8192 tokens (E=128, K=8, H=M=64) still
reports a device compute fault. On the same compiler stack, the previous
packing expression and loops supplied with independently prepared route
pools pass. Explicit clones of the packed output or broadcast source do not
clear the fault. This composition issue needs further compiler/backend work
before rerunning Gemma model-dimension or performance tests.

The December 10 compiler refresh is based on upstream main `6d195e807`,
checked at 17:30 UTC. The HF and SI branches also include their checked
upstream mains `f4cc34428` and `241d18793`, respectively.
The nonzero-count ops (#6815) and padded-upcast origin count reads (#7058)
are now upstream. The experiment includes #6627 and the checked revisions
of #6687, #6872, #6875, #7024, and #6830, plus guarded padded-pair host-copy
changes from #6848. The native extension uses the existing `sentient/`
lower-stack libraries; its stream-factory compatibility wrapper accepts
both Flex signatures and keeps strict ordering with the older API.

On that refreshed stack, 53 active-count/padding tests and 25 subtests pass,
along with 64 selected scan/layout and padded-pair host-copy tests. Both
helpers retain identical runtime ASTs. The CPU reference suites pass 39 HF
cases and 33 shared SI helper cases; the SI check excludes the six HF adapter
configuration cases. HF checks use its upstream Transformers 5.26.0 pin.
A17b and runtime-produced routing pools pass exact comparisons at 512 and
8192 tokens, and packing followed by an expert loop and gather passes at
512 tokens. Full 512-token prefill in both helpers and 8192-token skewed prefill in HF
still report `ComputeHardwareError` `0x9b01`. Batch-8 decode passes in both
helpers at H=M=64. These small-FFN probes do not establish Gemma model-dimension
decode or performance; the prefill composition fault remains unresolved.

The final upstream merge also includes #7057, which waits for staged
nonblocking device-to-host copies and removes `SPYRE_DISABLE_ASYNC_H2D`.
After rebuilding, four targeted copy, padded-input-clone, and changing-count
regressions pass with five passing subtests. A17b remains exact at 8192
tokens, and HF batch-8 decode still passes at H=M=64 with maximum absolute
error `1.706e-5`. HF 512-token prefill still fails with `0x9b01`. The broader
checks above preceded this final copy-fix merge; the representative retests
confirm that it does not clear the prefill fault. The native extension was
built with `USE_SPYRE_CCL=0`, so these runs do not test collectives.

## December 14 dependency reduction

The compiler experiment removes torch-spyre #6872's coordinate-based
page-size lookup and added scatter page-splitting rule. The other integrated
compiler fixes remain in place, including the A17b `index_put` support.

An isolated hardware check at T8192/E128/K8/G512 produces token lists and
active counts bit-exact to the CPU reference with both #6872 changes
removed. Packing then uses 32 cores instead of eight. This removes #6872
from the MoE dependency list; the full prefill and decode checks use the
physically reverted compiler source and fresh compiler caches.

Complete TP1 Gemma 4 26B-A4B layer-0 checks reuse the compiled `sentient/`
lower stack and fresh compiler caches. HF prefill at 8192 tokens and decode
at batches 1 and 8 pass the existing independent FP32 reference gate.
The balanced-routing 512-token HF control also passes. Real-router HF and
SI 512-token runs retain the existing reference discrepancy; their outputs
are bit-exact to the earlier stack containing #6872. The 8192-token HF
output is also bit-exact to that stack. These are routed-layer checks with
real weights and synthetic normalized inputs, not end-to-end or multi-card
validation. Runtime remains dominated by full-accumulator movement and
expert scheduling; removing this dependency does not fix that regression.
