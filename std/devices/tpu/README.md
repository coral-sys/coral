# coral-device-tpu

## Role
The checked start of a TPU host. Its chips are one device, a compiled program is a kernel, and a launch names its program by the SHA-256 of the program's text.

Where to start: `src/target.rs`, `MeshTarget`. Before a chip is opened it does five things:
1. holds each group of files against its pin or its manifest: the driver library, the manifests, the texts, the compiled files;
2. asks that every manifest says that its file was compiled for eight chips of the target's kind (`line::made_for`): v5e and v6e are two targets, and one text may be compiled for both;
3. asks that every launch of the plan has its text;
4. asks that each program fits its launch's contract (`std/backends/compiled-fit`);
5. asks that the first lines of each text say just the data that the start works with (`check_head`, `plan/program-head`).

It refuses by name a program that cuts a value over the chips inside itself, and one that copies floats, since these chips turn the smallest ones into 0.

`src/vendor.rs` is what it asks of the crate that opens the chips; `src/constants.rs` has the memory of a chip of each kind (`Machine`). A manifest is one file for each compiled file. Its first line is `<SHA-256 of the text> <SHA-256 of the compiled file>` in lower-case hex, and one of the lines behind it names the chips, ` "mesh": "v5e-8",`; nothing else of it is read.

The kind of a file and the kind of the chips are two things from two sources, and each is held to the target's: the file's is the build tool's word in the pinned manifest, believed and not read out of the file (`xla-file-of-text`); the chips' is what the library says of them when it opens (`std/backends/pjrt`, `src/objects/kinds.rs`).

## Trust
Proved, with no trusted item: Verus reads the whole crate without an error.
What it asks of a vendor, `TpuVendor` answers in checked code (`std/devices/tpu-vendor`), which is proved as well. That a compiled file came from the text beside it, and was compiled for the chips that the manifest names, is the word of the manifest.

`tests/start.rs` has each refusal by its words, beside the same start without the fault.

## Entry points
`TpuKernels`, `look_first`, `MeshTarget`, `ProgramVendor`, `MeshPins`, `pins::LIBTPU`, `pins::PLACEHOLDER`, `constants_of`, `BESIDE_THE_PLANS`.
