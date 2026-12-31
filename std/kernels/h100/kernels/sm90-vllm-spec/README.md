# vLLM 0.34 MTP drafter kernels for H100 (sm_90)

The sm_90 code objects of the Triton kernels vLLM 0.34.0's MTP proposer runs for Qwen3.6 with
`num_speculative_tokens = 3` (`MTPSpeculator`, a `TargetDependentARSpeculator`), adopted verbatim. They prepare the
drafter's inputs on the device, so a draft chain needs no host round trip between its steps.

Of these, Coral launches the greedy pick alone: `first_largest` (`h100-rows`, `sample.rs`) takes its two launches, and the server
`h100-qwen36-fp8-mtp` picks its draft tokens with it. The other seven entries have no contract, so no server launches them.

- `src/vllm034_tree/`: the verbatim vLLM files (provenance in `UPSTREAM.toml`) and this project's import shims, so the
  Triton AOT build imports each module without torch.
- `specs/<entry>.json`: the build recipe of each entry (vLLM's launch constants and the integer specializations its
  Triton JIT applies at Qwen3.6 TP1's values).
- `manifests/<entry>.manifest`: written by `tools/kbuild/cuda_rebuild.py --write`.
- `toolchains.json`: Triton 3.8.0 from PyPI.

Entries (9):

- `draft_prepare_prefill_v034` (`_prepare_prefill_inputs_kernel`): the first draft pass's inputs over the target
  step's tokens: ids shifted left by one per run, the run's next token at its last accepted row, that row's index.
- `draft_prepare_decode_v034` (`_prepare_decode_inputs_kernel`): the first single-token draft step's inputs.
- `draft_update_inputs_v034_h2048` (`_update_draft_inputs_kernel`): after each draft pick, the draft recorded and the
  next step's id, hidden row, position and length.
- `slot_mappings_v034_cp1` (`_compute_slot_mappings_kernel`): each draft token's KV slot from its position and the
  drafter lane's block table, whose base the kernel loads from a one-entry device pointer array.
- `greedy_argmax_partial_v034_v248320`, `greedy_argmax_finish_v034_s61` (`greedy_argmax`): the greedy pick over
  Qwen3.6's 248320-entry vocabulary.
- `draft_accept` (own, `src/own/draft_accept.cu`): the drafter's view of a verify step's acceptance from the target's
  picks, packed by run and located by `pick_starts`: each run's rejected drafts and the token after its accepted ones. It feeds only the drafter.
- `draft_slots` (own, `src/own/draft_slots.cu`): a draft copy's KV slots (copy `j >= 2` of an unrolled drafter)
  into that copy's own slot mapping field: `_compute_slot_mappings_kernel`'s arithmetic (`block_table.py:402-413`,
  CP 1), reading the drafter's block table directly where vLLM's launch loads its base from a device pointer array,
  and -1 for a position at or past the context, a page past the row's table, a token row past the runs, or a
  run whose verify-step query interval (`query_starts`) is empty: an absent request's padded row, whose position and
  table row duplicate another's, so a nonnegative slot would share its KV cell.
- `draft_rows` (own, `src/own/draft_rows.cu`): after the first draft pass's pick, each run's position becomes its
  last accepted row's and column 0 of the drafts the first draft: the row-major words the first single-token draft
  step reads (vLLM's two torch copies).

Each entry's launch facts (grid, extents, value ranges) are in its spec's `reason`; every id an entry writes is in
`[0, vocab)` when its inputs are.
