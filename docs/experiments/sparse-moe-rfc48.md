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

Prefill processes one chunk supplied by the caller, padding each expert's list
to whole expert tiles (64 to 512 rows, sized to the chunk). The prepared token-id capacity is `512 * ceil(E/K)`,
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

## Explicit prefill accumulator layout

The compiler experiment replaces torch-spyre #7227 with #3873, which enables
`torch.full(..., device_layout=SpyreTensorLayout(...))`. Both helpers use this
API for the initial zero accumulator on Spyre. CPU execution retains the
ordinary zero allocation for the reference tests.

For FP16 hidden size 2816, logical `[T+1, 2816]` storage is allocated directly
as physical `[T+1, 44, 64]`, with stride map `[2816, 64, 1]`. The extra token row
is the existing sentinel for unfilled token-list slots. The layout keeps token
rows outermost for the nested loop's row gathers and scatters. No extra clone
or restickify is introduced by the source change. Logical output remains
`[T, 2816]` after dropping the sentinel row.

The unmerged compiler dependencies are #6793, #6830, #3873, and #7228.
Merged loop, scan/count, padding, and host-copy fixes come from upstream main.
PR #7202 replaces #7024, and #6875 is merged. PR #6872 remains excluded.
PR #7228 still removes the bound accumulator carry's identity self-copy.
The explicit layout API uses static allocation dimensions; the inner expert
tile count remains dynamic through `active_count`.

## December 15 validation of the explicit layout API

Both application helpers pass TP1 Gemma 4 26B-A4B layer-0 routed-MoE checks
with cached FP16 weights, E128/K8/H2816/M704, balanced T512 and real-router
T8192. All four outputs are bit-exact to the preceding #7227/#7228 stack.
Each generated schedule has one full-accumulator zero fill before the loops
and no full-accumulator traversals inside either loop.

| Application | Balanced T512 | Real-router T8192 |
| --- | --- | --- |
| hf-adapters | 153.7 ms | 269.2 ms |
| spyre-inference | 145.3 ms | 271.0 ms |

These are medians of ten synchronized samples after three warmups, with
fresh compiler caches. Timing varies between runs. An alternating HF T8192
replay of the saved old and new compiled artifacts, on identical inputs in
one process, gives 243.5 ms and 244.9 ms medians over 30 samples each
(0.6% difference). Both artifacts pass the independent FP32
FFN reference gate and return identical outputs. Their 61 operation
descriptors have the same operations, tiling, layouts and core counts;
descriptor differences are allocation start addresses. The replay verifies
all saved bundle/descriptor bytes and performs no backend recompilation.

Earlier validation also passed 33 layout-API tests, the AOTAutograd cache test,
six staggered-layout tests, 51 carry/scatter tests, 39 HF CPU reference cases and 33 SI CPU reference
cases. The three-case fake-FX reinplace probe confirms that functional
scatter and index_put on a body input remain functional, while index_put
on a private clone is reinplaced.

The previously recorded real-router T512 discrepancy and SI batch-8 decode
restickify assertion were outside this focused retest. This change affects
the prefill allocation. These checks exclude attention, the shared FFN,
end-to-end generation and multi-card execution.

The final checks include updated #3873 `bd0e814304` and #6793
`50efff1c00`, together with #6830 `a47a5000d6` and #7228 `cf6ae58565`,
on compiler main `2b604fbe14`. The application branches also merge HF main
`ea1736cd40` and SI main `58cdc29440`. All four outputs remain bit-exact
to the prior stack; each schedule retains one pre-loop fill and no full
accumulator traversals inside the loops.

The publication also merges compiler main `2b604fbe14` (#7142 package cache keys), PR #3873 `bd0e814304` (test consolidation/comments only) and SI main `58cdc29440` (test timing-budget cleanup). Those changes preserve the MoE math/layout code measured at `11d96ed2f`. The latest API and package-key tests cover the final refresh separately.

The final controlled alternating HF T8192 artifact replay, using the updated #3873/#6793 build and identical inputs in one process, gives 267.3 ms for the previous stack and 264.6 ms for the explicit-layout replacement over 30 samples each (-1.02% median change). Both artifacts pass the independent reference and return identical outputs. Saved bundle/descriptor bytes are verified; no backend recompilation is performed. Both distributions have variable tails, so this does not establish a statistically proven zero regression.

The final consolidated allocation-API and package-key suite passes 40 cases.
Compiler all-file pre-commit and full configuration checks pass again after
the final upstream refresh; configuration retains zero missing/duplicate/
unlabeled tests and the existing 151 dead-pattern warnings.

## December 16 performance changes

These changes keep one resident copy of the expert weights; every per-phase view is
a zero-copy reinterpretation of the same pools.

- **Backend-owned scratch pool for the sparse kernels.** The nested loops' programs
  are re-addressed before every launch. A frontend pool is a runtime input, so the
  host regenerated 121 MB of corrected program data per call. A backend pool has a
  compile-time address. Gemma 4 26B-A4B layer 0 (TP1, real router, 8192 tokens):
  243.8 ms to 210.5 ms, bit-exact; host correction 121 MB to 11.7 MB; compile 446 s
  to 136 s. The kernel keeps its 397 MiB pool while loaded.
- **No K-split of the expert matmuls inside the loop.** The cost model splits the
  gate/up matmuls `{mb: 16, in: 2}`, and that K-split costs about 0.45 ms per
  expert tile (torch-spyre #6671). The loop body wraps them in
  `spyre_hint(work_div={"T": sencores})`, which needs torch-spyre's fix for hints
  inside a `for_each_tile` body (#5080). Down stays with the cost model's
  `{mb: 8, out: 4}`. At 8192 tokens: 210.5 ms, then 122.3 ms with the hint.
  Validation passes and decode is unaffected. The output is not bit-identical,
  because the accumulation order changes.
- **Expert matmuls read their weight slices directly.** With torch-spyre#7339 the
  nested loop's per-expert copies of the gate, up and down slices are elided, and
  each matmul reads the expert pool. At 8192 tokens: 113.4 ms with only down's
  copy elided, 83.2 ms with all three.
- **LX relayouts inside the expert loop.** Where torch-spyre has it, the region
  also compiles with `lx_same_tile_group_relayout`. A value passed between
  differently divided ops in the token loop (the gate and up activations into
  down, down's output into the weighting) is then relayouted in LX instead of
  going through HBM. At 8192 tokens 83.2 -> 74.5 ms; compile time and decode are
  unchanged.
- **Sparse prefill from 64 tokens, with tiles sized to the chunk.** With nested
  tile-copy elision (torch-spyre#7339), sparse prefill is faster than the current
  path at every chunk size measured, so `SPYRE_MOE_SPARSE_MIN_TOKENS` defaults to
  64, the shortest chunk measured. Every expert visits at least one tile, so the
  expert tile follows the chunk: the largest power of two at most `tokens / 8`,
  from 64 to 512 rows (`SPYRE_MOE_SPARSE_GRANULARITY` overrides it). Same layer,
  torch-spyre main `7820cf6e` + #7339, LX relayouts on, ms:

  | Tokens | Current | G=64 | G=128 | G=256 | G=512 | Sparse / current |
  | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 64 | 30.9 | 28.5 | | | | 0.92 |
  | 128 | 31.3 | 28.7 | | | | 0.92 |
  | 256 | 31.4 | 28.7 | 31.0 | | | 0.91 |
  | 512 | 32.3 | 29.6 | 31.7 | 33.7 | | 0.91 |
  | 1024 | 40.6 | 41.0 | 32.2 | 34.5 | | 0.79 |
  | 1536 | 49.1 | | 33.2 | 35.4 | | 0.68 |
  | 2048 | 61.6 | | 51.0 | 35.6 | | 0.58 |
  | 2560 | 74.5 | | 60.7 | 36.2 | | 0.49 |
  | 3072 | 91.2 | | 63.9 | 38.9 | | 0.43 |
  | 4096 | 124.9 | | 83.3 | 56.8 | 50.4 | 0.40 |
  | 6144 | 267.6 | | | | 58.8 | 0.22 |
  | 8192 | 370.7 | | | | 74.8 | 0.20 |

  At 512, 1536, 2560, 3072, 4096 and 6144 tokens some rows fail the element-wise
  gate on both paths, with the same mismatch count on each: a shared routing-tie
  effect of the synthetic inputs. Every other size passes on both. Sparse decode
  runs 9.2 ms at batch 8 and 1.8 ms at batch 1 (current: 6.7 and 1.0), so
  `sparse_prefill` keeps the current decode.
- **Expert lists padded by capacity, not by rows.** Only real tokens are routed;
  each expert list is padded to whole tiles, so padding no longer joins token 0's
  experts or adds tiles, and the input/score padding copies are gone.
- **Decode reads an expert-major routing-weight table**, laid out once before the
  expert loop. This removes a restickify from every trip and fixes the batch-8
  indirect-restickify assertion.
- **spyre-inference routing matches the current path:** full softmax reduces in
  `spyre_moe_route_dtype` in its own region, and top-k softmax uses the masked
  softmax instead of a scatter, which does not lower.

- **Decode gathers each selected expert as hidden slices.** A one-expert weight
  gather has a single index, so work division cannot split it and the expert
  streams through one core. `SPYRE_MOE_IMPL=sparse` decode instead gathers the
  largest stick-aligned number of slices the cores can split (22 for hidden size
  2816), from zero-copy views of the same pools: batch 8 goes from 29.5 to 9.3 ms
  and batch 1 from 4.9 to 1.7 ms. The current path remains faster (6.9 and 1.0 ms);
  an indirect-access matmul in torch-spyre is expected to replace the gathers.
  hf-adapters enables it where the down pool is in matmul order (Gemma 4); other
  models keep the whole-expert gather.

## December 17 compiler refresh

The compiler experiment now merges upstream main `c5f3be9fb`, which includes
the merged PRs #6793, #6830 and #3873. The remaining unmerged dependencies
are PR #7228 (bound carry self-copy removal) and PR #7286 (follow-ups to
PR #3873). With these application changes on that stack, 8192-token prefill
passes at 214.9 ms (hf-adapters) and 211.8 ms (spyre-inference); batch-8
decode passes in both, including spyre-inference, which no longer hits the
indirect-restickify assertion.
