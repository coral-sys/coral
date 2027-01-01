# coral-simulated-programs

## Role
A device of 1 to many pretend chips that runs compiled programs, for tests. A "compiled" program here is its StableHLO text itself, and the crate
evaluates that text on the CPU, one operation after the other, all chips in step. So a test runs what the device runs. No server links it.

## Entry points
`driver::Simulated`, a `ProgramDriver`, with `control::TestHand`, by which a test says when an execution ends, plants a fault and reads what was left over.
`calls::KernelStandIns` maps the name of a pinned kernel to a Rust function.

## What it refuses
- An array that was donated or freed, or that lies on another chip or device; a wrong element type of the same byte size; a missing argument.
- A program whose bytes have another digest, whose signature is not that of its main function, or that has an operation this crate does not know, by its name.
- A result that is read before its event is over.
- A result that has to be a copy of one value on every chip (`Opening::same_on_all` names them for each program) and is another one on some chip.
- In a store that `Opening::stores` lists, an element outside the first entry that depends on the first entry, which is nobody's there: unit 0 of recurrent states. Every element carries a mark that says so; see `value.rs`. A pool of pages is listed only where its plans keep page 0 back; the mesh's do not, so a request may have it.
- With `KernelStandIns::holding_promises`, a store that promises that no two of its places are equal and has two equal ones, those outside the array too. Without it nothing is known of what such a store gives.

## Trust
Nothing rests on it: it is a test's device, plain Rust, and no server links it. What a test shows by it is that the text means what the test expects, by this
crate's reading of StableHLO.

## What it does not show
Speed, memory in use, or that the vendor's compiler keeps the meaning of the text. Its results differ from a chip's in the last bits.
