# coral-backend-pjrt

## Role
The chips of one TPU host behind the interface of `std/backends/compiled-driver`: `TpuDriver` implements `ProgramDriver` over the PJRT binding (`std/drivers/pjrt`).

Where to start: `src/objects/driver.rs` keeps the promises, `src/objects/device.rs` makes the calls of the binding, `src/told.rs` says how the driver's list of calls comes from the library's, and `src/hlo.rs` reads what a compiled program says of its inputs.

What it refuses:
- **At load**, a program whose chips, inputs, outputs or donated inputs are not those that its data say, and one of which an input or an output lies on a chip otherwise than an array that the host sends, or of which the library does not tell it. The library would take such an array without a word and read other numbers. No proof rests on the comparison.
- **Before each call**, an array of another type, length or chip. Nothing else would: the library takes a wrong array of the same size in bytes without a word (measured).
- **After the first two calls of a program**, a donated array that the library left, or a lent one that it took: the outcome counts as uncertain.

## Trust
No `unsafe`. Its sources carry the promises of `ProgramDriver` over any library that keeps its own, and `TpuDriver::theorem_told_from_the_library`: each entry of the driver's list is one call of the library, in the same order. `src/plain.rs` and `src/hlo.rs` are plain Rust behind a trait that promises nothing (`PlainHelp`); the reader can only refuse a program.

Not compared: which output takes over which input, and that the file came from its text. The bytes of a program are held against their digest by whoever read the file, and not here again. The tests put a made-up library in the binding's place, so they show the driver's decisions and nothing of a chip. What is believed of the library: `trust/assumptions/std/drivers/pjrt.md`.

## Entry points
`TpuDriver::open_on`, which takes an open library; the target's opener calls it (`std/devices/tpu-vendor`).
