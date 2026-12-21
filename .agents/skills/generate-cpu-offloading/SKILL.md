---
name: generate-cpu-offloading
description: Audit a Spyre adapter's inference paths and generate or refresh its CPU Offloading comment block. Use for new adapters, stale declarations, or shared patches that change CPU placement.
---

# Generate CPU Offloading Declarations

Read the CPU Offloading rules in `CLAUDE.md`. Start with the adapter or shared patch named by the contributor. For a changed shared helper, follow its callers to the affected adapters; do not copy the same declaration into every importer.

1. Trace the supported Spyre paths from registration and preparation into forward, prefill, decode, and any optional task or modality handled by the adapter. Read invoked shared helpers and inherited patches. Treat existing declarations as hints, not evidence.
2. Find host boundaries: `.cpu()`, `.to("cpu")`, CPU-created tensors, saved CPU weights, and modules kept on the host (for example `_spyre_cpu_submodules`). Follow tensors and modules across each boundary to identify the actual model computation that runs there. A CPU input, output transfer, or device comparison by itself does not establish CPU computation. Conversely, a host-resident module can execute on CPU without an explicit transfer in the adapter.
3. Count intentional offloads in Spyre inference only. For example, `PrecomputedRotaryEmbedding` performs a host rotation-table lookup on its ordinary path, but its frozen path indexes on device. Weight preparation on CPU, masks and cache-index bookkeeping, CPU-only reference branches, and fallback internal to the Spyre backend are not offloads for this catalog. Use existing names for shared operations, such as `rope.rotation_lookup`.
4. Generate or replace only the top-level `# CPU Offloading:` … `# End CPU Offloading` comment block in each affected adapter. Place it after any license header and before the module docstring or any Python code. Preserve the license, module docstring, and runtime code. List one unique dotted operator or qualified operation per line as `# - name`; use `# - None` only after tracing the supported paths and finding no qualifying work. If dynamic dispatch or inaccessible code prevents a confident audit, use `# - Unknown` as the sole entry, immediately followed by `# End CPU Offloading`.
5. Run `python -m utils.generate_cpu_offloading_wiki --check` to validate the declarations. Omit `--check` to preview the page and confirm that the affected adapters are listed with the expected status and operations. Report the block and the source locations that justify it. Explain unresolved paths in the report, never inside the comment block.
