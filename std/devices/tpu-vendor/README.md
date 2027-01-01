# coral-device-tpu-vendor

## Role
What opens the chips for the checked start (`std/devices/tpu`): `TpuVendor` puts the TPU driver (`std/backends/pjrt`) under the backend for compiled programs (`std/backends/compiled`).

Where to start: `src/lib.rs`, `opener_of`, then the `impl ProgramVendor` below it. `src/wires.rs` is the table of what each program takes and gives. `make_wires.py` writes that table, the kernel library's two lists of digests and the pins from what the emitter and `tpubuild` made; nobody edits them by hand. The programs for v5e are frozen: their texts are those of an earlier emitter, which is not in this tree, nobody makes their rows anew, and `tests/plans/tests/mesh_targets.rs` holds them to their digests, questions and first lines. The forms for v6e have files of their own, a set for each model (`src/wires_v6e/`, `std/kernels/tpu/src/v6e/`, the model's `pins_v6e.rs`), and the script writes those alone: `make_wires.py TEXTS BUILT llama31-v6e`. `--check` compares the tables with those folders, `--same` with themselves (`tools/lint_tests/test_tpu_tables.py`).

## Trust
Proved, with no trusted item: Verus reads the whole crate without an error. What its sources say: the opener has the programs that it was given, each with its own data and its own file; the open device has those of the opener; and a device that says it has a text has a program of that text.

What no promise rests on is behind the trait `PlainParts`, which promises nothing: the library's file, the table, limits and words. The binding gets the library's bytes and their digest, and the loader opens those very bytes from a sealed file in memory: no file on disk is written or read for it.

The device refuses, as it opens, a program that cuts a value over the chips inside itself.
`tests/external/simulator/device/tests/compiled_programs.rs`: this vendor over a driver of the tests has the programs that it was given and no other.

Placeholders: `a_step_is_late` always says no; `CALL` is 60 seconds, not measured.

## Entry points
`TpuVendor`, `a_step_is_late`, `CompiledVendor<P>` with `OpensDriver` (the same over another driver).
