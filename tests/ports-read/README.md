# coral-ports-read

## Role

A test crate for kernel contracts in Coral or external kernel libraries. Each contract states the bytes its kernel reads and the input bytes its operator computes from; this crate checks that no input cell falls outside the stated reads. Verified startup does not check this byte by byte, comparing most inputs and stated reads by buffer alone (see `trust/assumptions/kernel-contracts.md`, "What nobody compares").

`ports_read(kernels, declared)` runs the check and returns a `Report`. The caller says how many rows each kernel has and which of them no plan may run. `Report::rows` then says one thing of each row: inside, refused, barred, or unknown. A row that had no answer at any tested size is unknown. An answer in which a parameter has no range is counted but is no answer, as startup makes no kernel of it either. `Report::refused()` lists every fault: each unknown row, each row that answers but was not counted, and each input cell outside a stated read, naming the kernel, buffer, and input index.

An input cell passes if any of four checks covers it:

- the plan verifier's proved check for a masked cell;
- the plan verifier's proved check for an output, when the contract's facts imply the cell;
- arithmetic (`reckon`) that proposes and verifies a point inside a stated read;
- contract facts about a list (`lists`, for DeepSeek-V4 kernels that read through a list).

Any input whose buffer has no stated read is refused, even if a fact relates its values to another buffer that is read.

## Trust

Untrusted and unproved. This is a test crate; see `trust/assumptions/kernel-contracts.md` for what it does not catch. Any kernel library that has never run it is still accepted as declared.

## Entry points

- `ports_read`, `KernelAsks`, `PortsAsk`, `KernelAnswer`, `Report`, `RowSaid`: library-wide search.
- `each_point`: every byte of a view, point by point. It shares no code with `reckon`, and the tests hold each yes of `reckon` against it.
- `cells`, `kind_of`, `reads_of`, `reckon`, `lists`: internal components also used by the planted-fault tests in `tests/plans/tests/ports_read`.
