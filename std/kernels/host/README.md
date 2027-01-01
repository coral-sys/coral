# coral-kernel-host

## Role
Kernels whose device is the host. The first two are one kernel with an optional op, the third makes bytes, the fourth cuts codes
with their scales, the fifth fills a staging slot:

- the host slice: a GPU's part of a weight, cut on the host. Of each row of the array it keeps a run of each of the row's
  sections, one after another: the op coral/section-slice, as for the rows of q, k and v in one weight `[q | k | v]`. A row
  that is one section keeps one run: the op coral/slice, as for a matrix split along its stored columns.
- the host copy (no op): a copy of one range that holds one value. Its contract has no body and stores its input; its
  arguments are source, destination and the byte count (an 8-byte scalar), the one form of every copy.
- the byte kernel (`made::HostFp4Kernel`): the matrices of FP4 experts that a GPU gets, their codes laid in tiles (coral/fp4-tiles) and
  their scales in the order of the card's product, less by one number (coral/fp4-scales). Its unit is a slice's, a run of whole
  matrices, and its launch says behind the slice's words how they are made; so it has the slice's contract. It writes the operator's
  value for every byte that the weight may have, as plain bytes (coral/u8), and may write scales in their own format (coral/u8-within, 1 to 12) when the file's format holds only valid scales. It reads the weight as plain bytes too, or in a file's own format (coral/u8-within), where a byte that is no scale has no value.
- the cut of codes and scales (`scaled_unit::HostScaledKernel`): a GPU's part of an FP8 weight, whose numbers share a scale by blocks. The part is
  a run of each line's numbers or a run of whole lines, and only whole blocks; its codes are one cut and the scales after them another. Its
  launch is a slice's and says after those words the numbers of a line of the whole, the lines and the numbers of a block, and the four bytes
  of a scale. The two views have two cells a number, as the plans read it.
- the fill (`fill::FillKernel`): a copy of one block of bytes, from a record's inbox or the table update's run, into a
  staging slot. Its unit is the plan's own contract.

What is proved, and where it stands:

- `slice::slice_into`: one part (`slice::HostSlice`) of a row-major array, `rows` rows of `columns` elements of `width` bytes, into an owned
  buffer. Proved: byte `y` of the result is the same byte of the array's element that element `y / width` of the part is, and that is the
  element which the op's own `entry_of` names. Refused by name (`SliceErr`): a run past its section, an empty run, sections that do not add up
  to a row, no row or an element of no byte, a size that does not fit, a source of another length. Nothing else is refused.
- `scaled::scales_of`: for a part of codes that share scales by blocks, the part of the scales. Proved (`lemma_scale_taken`,
  `lemma_number_taken`): each number of the part reads the code and the scale that it reads in the whole. Refused: a run that
  begins or ends inside a block.
- `meets::scaled::data::scaled_contract`, `meets::scaled::lemma_host_scaled_meets`: the contract of that cut as plan data, and that a run meets
  it: each number of the slot reads the same five bytes that it reads in the whole, for all bytes of the weight.
- `slice::HostSlice::copy(n, width)`: the copy's part, all of one row.
- `contract::HOST_SLICE_DIGEST`, `contract::HOST_COPY_DIGEST`: the two host kernels' code digests, their names (a proved
  kernel has no binary to hash), which a plan target carries.
- `contract::host_slice_contract`: the unit's contract as plan data (one host launch; the whole weight in, the part out,
  contiguous; the op of the cut in the body, or none for a copy), with the kernel's code digest it is given. A slice's
  launch says, after the two pointers, rows, columns, first, count and width for a row that is one section, and else rows, columns, width and
  three words for each section. Two slices never have the same launch (`meets::launch::lemma_launch_words_differ`). A copy's says its byte count.
- `kernel::row_cuts`: which op rows of a plan are the unit's cut. A library that opens with this kernel lists both ops.
- `meets::lemma_host_slice_meets`: a run that leaves memory as `slice_into` does (`host_slice_run`) meets the contract
  as core states it (`host_slice_spec`), given that the plan's op row means the part's cut
  (`op_is_slice`), or that it is a copy of all of one row. This is the unit's `host_built_ok` duty. `meets::intro` holds
  the one lemma that unfolds core's `meets`, for any contract with one event and one item.

## Trust
Verified with Verus (`#![forbid(unsafe_code)]`). A host kernel is proved to meet its contract, not tested against
one, so a card's declarations of its kernels do not name it: its contract is the engine's duty (`host_built_ok`), not a trusted row.

## Entry points
`slice::slice_into`, `slice::HostSlice`, `contract::host_slice_contract`,
`meets::lemma_host_slice_meets`, `weights::{WeightKernels, weight_kernels}`.

## Controls
`mut-host-slice-other-part` (`src/meets.rs`): a run of one part handed in as the run of another. `mut-host-slice-run-from-its-section` (`src/slice.rs`): a run copied from its section's first element.
`mut-host-made-first-matrices` (`src/made.rs`): the first matrices of all in place of the part's. `mut-host-made-any-format` (`src/made.rs`): a weight in a number format that the host check does not recognize. `mut-host-made-fewer-scales` (`src/made.rs`): stored scales in a number format that omits the largest valid scale.
`mut-host-scaled-whole-line` (`src/meets/scaled/data.rs`): the part's scales looked up with the whole's line in place of its own. `mut-host-scales-block-before` (`src/scaled.rs`): the scales of the block before the run's first.
`mut-host-slice-row-of-another-run` (`src/kernel.rs`): an op row whose runs start elsewhere taken for the unit's. `mut-host-slice-other-format` (`src/kernel.rs`): a cut that writes in another number format than it reads.
`mut-host-slice-runs-exchanged` (`src/meets/launch.rs`): the launch of a slice with two runs exchanged, in sections as wide and as long, taken for the same.
`mut-host-run-part-longer` (`src/kernel.rs`): a slot one byte longer than the unit's part; `HostKernel::run` requires that the unit binds at the slot's range, and Verus refuses that binding at
`control_part_longer`. Its twin, a slot of the part's length, is `kernel::lemma_part_slot_binds`.
`mut-host-slice-no-numbers` (`src/meets.rs`): that a slice stores numbers, claimed without a look at what the bytes of its points say.
`mut-fill-binds-count`, `mut-fill-binds-len0`, `mut-fill-binds-overlap` (`src/fill.rs`): a fill whose stated count bound is false, a fill of 0 bytes,
and one whose source and slot share a byte.

## Changing it
A new host kernel is its own module with its exec function, its contract and the proof that a run meets it.

<!-- toolchain-pins: generated by coral/tools/publish.py --pins from the pin files; do not edit -->
## Toolchain

Built and verified with exactly these versions. The linked pin files are the single source of truth.

| Tool | Version | Pinned in |
| --- | --- | --- |
| Verus | release `0.2026.12.27.fb52791` | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`[workspace.metadata.verus] release`) |
| Rust | `1.100.1` | [rust-toolchain.toml](https://github.com/coral-sys/coral/blob/main/rust-toolchain.toml) (`channel`) |
| vstd | `=0.0.0-2026-12-27-0304`, from crates.io | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`vstd`) |
| cargo-strata | `0.16.0`, commit `1218361282d4a1f2cdd45cc665d936c66922ceb4` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`CARGO_STRATA_REV`) |
| verus-lint-ast | `0.8.119`, commit `1c38fa77a26b8a23e09db17682ca8f22cd963322` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_LINT_REV`) |
| cargo-verus-mutants | `0.20.10`, commit `879a7fc276873798407b85db65b89fa5b8cba463` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_MUTANTS_REV`) |

To prove a crate of your own on this one, set `VERUS_Z3_PATH` to the full path of the `z3` that the Verus release has beside its `verus` program. `cargo verus` works without it, but then builds `vstd` and every crate above it again at each call.

The gates (crate layering, source rules, planted controls) run these tools at these commits. Install one with `cargo install --locked --git <repository> --rev <commit> <tool>`; each repository is the `_GIT` line beside its `_REV` in lint-tools.env.
<!-- /toolchain-pins -->
