# coral-backend-gpu-init

## Role
The startup of a SIMT GPU as checked code does it, once for every vendor. It names no device, model, operator or decode rule. A device's own crate
(`std/devices/mi210`, `std/devices/h100`) gives its `VendorOpener`, its pins and its constants.

- `GpuTarget<V>`, a `ServedTarget` (`coral-runtime-plugin`): it checks each group of files against its pin (kernel manifests, pick manifests, the vendor's
  runtime, its matrix library, for several GPUs the collective library and its tuner, and where the pins name them the tables of the kernels' struct
  fields) and each code object against its manifest, and makes the GPUs ready to open. No GPU, one named twice or an ordinal that is too large is refused by name, first of all; then a group that is
  missing, given twice, unknown, or of no use to one GPU. Several GPUs of a device for which no collective library is pinned are refused by name,
  and so is a number of GPUs that the collective library's tuner was not measured for (the device's pins name the sizes): before a GPU opens.
  So are several GPUs when no plan launches a collective over all of them (`joint.rs`): on one communicator, one launch on each.
  A vendor finds the collective library's files by their names (`collective_files`): one that is missing, is there twice or has no use is
  refused by its name.
- `VendorOpener`: the names of the runtime's and the matrix library's groups, with a proof that they differ from the other groups' names, the kind of
  code object that the GPU takes, and the three
  calls that open a GPU, the matrix library and the collective library.
- Several GPUs are the ranks of one group, rank `i` on the `i`-th GPU named. Each is opened, then the matrix library on all, then the collective
  library, once in the process. A GPU loads the collectives whose launch digests the certified plan names; no list of them is written
  here. A refusal closes each GPU that
  is open, which has no work and joined nothing, and names it: closed, or, when the wait for its streams failed, held until the process
  ends. That wait ends after 60 s for each GPU at most (`DRAIN_LIMIT`), so a refusal can be slow and is no hang. Later refusals are the generic device initialization's: after a refused join, a GPU still in the
  vendor's call is given up, and every GPU whose rank had joined is closed, its communicator first.
- Before a GPU opens, the certified plan is asked for what the kernels' builds took for granted of their arguments (`asked_of`,
  `std/backends/gpu/src/backend/marks.rs`): the kind of each, buffers reached through pointers kept in 32 bits, and multiples. The refusal names the
  manifest and the parameter.
- Then the card's generated tables are held against the opened manifests (`tables.rs`), for a vendor that gives its card (`VendorOpener::card`; the MI210's does, the H100's tables are trusted): each build whose digest
  a launch of the plan names has the name, block, arguments, constants, rows and digest that its manifest says, and is the build that the contract's text names. Each build that has a digest
  which a launch names has to be one that a contract names, so of two builds of one code neither stands for the other. A collective that no contract names may share the code of one that is named: its row is trusted and not judged. The refusal names the build and what differs.

## Trust
Verified with Verus; no trusted code of its own (`#![forbid(unsafe_code)]`). It calls trusted functions of others: the vendor
calls of assumption `simt-vendor-calls` and, through a vendor's `VendorOpener`, those that open its GPUs (assumptions `hip-open`, `cuda-open`). The contracts say
that every checked kernel and every checked pick is loaded on the GPU, and that each manifest of a kernel has its kernel there or its name
in the list of the missing. By the code, not in a contract: that a missing one was really not given (the startup refuses a launch
without its code), and that the runtime, the matrix library and the collective library, checked against their pins, are the ones handed to the
`VendorOpener`; and which GPU, rank and collectives each opener has. No statement rests on what a `VendorOpener` does with them: its calls promise nothing, and
the lint `simt-device-makers` lists the files that may make them. That the vendor opened those very bytes is trusted (assumptions `hip-open`,
`cuda-open`, `simt-launch` and `simt-picks`).

## Entry points
`GpuTarget`, `VendorOpener`, `Pins`. `target::on_fake::FakeTarget` exists under `--cfg coral_fake_driver` only: the same checks with a test's
device in the GPU's place.

## Controls
On four GPUs with the H100's vendor, `tests/fake-driver/tests/open_four_h100s.rs`: a plan for one GPU with four in its table is refused before one opens. `src/joint.rs`: what only looks like a call
over four.

The others are with the MI210's vendor. `tests/fake-driver/tests/open_mi210_refused.rs`: each wrong group of files, refused by name before a GPU opens. Beside it, on two GPUs:
`std/devices/h100/tests/refused.rs`: the H100's files, and two GPUs of a device without a collective library.
`open_two_gpus_failed.rs`, a refusal at each step after the first is open and what became of the open ones, and `open_two_gpus.rs`, a
collective that rank 1 did not load.
`matrix_library.rs`: `open_hipblaslt` itself, on a library of the test's.
`tests/fake-driver/tests/marked_pointers.rs`: a buffer one byte too long for a marked pointer, an argument that is no multiple and one of another kind, refused before a GPU opens.
