# coral-backend-compiled

The backend of a device that runs compiled programs, a TPU for example, with no vendor's name in it. The session sees ranges of bytes and launches; the device knows whole arrays and programs. This crate stands between.

## Role
[`CompiledDevice`](src/seam.rs#L126) is the device that a session drives. It implements the engine's traits for one: [`Device`](src/seam.rs#L355), [`DeviceStream`](src/seam.rs#L430), [`DeviceMemory`](src/seam/slots.rs#L359) and [`DeviceRecords`](src/seam/noted.rs#L67).
As long as it speaks for the device it keeps [`keeps_story`](../compiled-model/src/whole.rs#L37): its log says what the driver was asked and what the driver said had ended, and nothing else. From that, and from what is believed of the driver and of the programs, [`theorem_told_device`](../compiled-model/src/whole.rs#L56) derives the engine's six assumptions about a device.

**The weights, and the stores that start empty, go to the chips before the first launch.** Proved: no byte of the memory becomes wrong by it. Held by tests alone: that all is there before the first request. How it goes: [PROOF.md](PROOF.md#sent-before-the-first-launch). How far the whole is proved: [below](#how-far-the-proof-is). What is trusted: [Trust](#trust).

## What holds between two calls
- [`CompiledDevice::wf`](src/seam.rs#L368), the whole handle. Always: its records are of its own session and device. Until a fault ends it ([`speaks`](src/seam.rs#L218)): every call that ran is written down, its programs are those of the start, what lies on its ranges is the memory that the log describes, and it knows what each open ticket stands for.
- [`RangeContents::wf`](src/seam/memory/view.rs#L228), the memory. Each byte of a range is that of the newest array laid over it; what the table keeps for that array, on the host or on the chips, holds those bytes; and no array of the device stands in two places.
- [`LaidTable`](src/seam/memory/table.rs#L210), the table by the arrays' numbers, with what launches noted of them. [Always](src/seam/memory/table.rs#L230): what is noted of a number is so for as long as the number is in the table. No number is given twice and no array changes under its number, so nobody strikes a note out.

## One launch, step by step
With the reasons and the parts around it: [a walk through](../../../docs/designs/tpu-walkthrough.md).

1. The session calls [`launch`](src/seam.rs#L441). [`send`](src/seam/submits.rs#L499) refuses a launch of another handle and finds the program by the SHA-256 of its text.
2. [`RangeContents::launch`](src/seam/memory/launch.rs#L112) turns each pointer into a range, as long as [the start worked it out](src/seam/lies.rs#L56) for that argument, and refuses ranges that lie in no allocation or that a result may not share.
3. [`source`](src/seam/memory/launch/source.rs#L284) finds the newest array on each argument's range, or makes one from the host's bytes. An array that a launch only read before goes [by its note](src/seam/memory/launch/sources.rs#L373): the map is asked at every launch whose the range is, and what lies at that number is not looked up again.
4. [`DeviceOwner::submit`](src/own.rs#L612) decides whether the step may be sent. [`execute`](src/own/calls/steps.rs#L497) makes the one call of the driver.
5. [`settle`](src/seam/memory/settle/after.rs#L184) lays each result over its range.
6. [`note_launch`](../compiled-records/src/device_story.rs#L666) writes the launch into the log, before the driver can be asked anything else.

## Backends that lie, and what refuses them
Each lie was written into the code, and Verus refused it at the place named. All three are kept as planted faults: the first two in a backend of a few lines, the third in this crate.

| The lie | What refuses it |
| --- | --- |
| [Runs another program](../../../config/planted-faults/PF-coral-compiled-backends.mut-runs-another-program.toml) than the one it writes down | The driver's own list of calls names the file that ran. In this crate: the promise of [`execute`](src/own/calls/steps.rs#L497) |
| [Tells of an end](../../../config/planted-faults/PF-coral-compiled-backends.mut-ends-without-a-wait.toml) that the driver has not seen | An end is told only with the driver's word for it. In this crate: the promise of [`queried`](src/seam/ends.rs#L279) |
| [Says that a launch was not taken](../../../config/planted-faults/PF-coral-backend-compiled.mut-a-lost-launch-is-refused.toml) when it may have begun | The promise of [`not_taken`](src/seam/submits.rs#L1525): such a launch is written down as one that may run |

## How far the proof is
**This crate is proved:** one run of Verus read all of it without an error. At the same commit it builds as plain Rust, and its tests pass. The count and the parts stand in [PROOF.md](PROOF.md). It does not name the commit of that run. A later change counts once a whole run has read it.
This is about the backend alone. The claim of a whole server, Llama 3.1 8B over eight chips, is counted by itself: [its page](../../../docs/guarantee/05k-target-tpu.md). What is believed beside this proof stands in the table below and in [`pjrt.md`](../../../trust/assumptions/std/drivers/pjrt.md).

## Trust
| What | Where | Why |
| --- | --- | --- |
| **Trusted:** what the vendor's library does, under the driver | [`pjrt.md`](../../../trust/assumptions/std/drivers/pjrt.md) | The driver's promises to this crate rest on it |
| **Trusted:** that a program does what its data and its contract say | [`program_right`](../compiled-model/src/declared.rs#L64) | No start reads what a program's text computes. A proved check does, for the targets whose pages say so, and a test runs it. [Its row](../../../trust/assumptions/xla-program-contract.md) |
| **Trusted:** the functions that write the log | [`runtime/submission`](../../../runtime/submission/README.md) | They ask for no evidence; [`compiled-records`](../compiled-records/README.md) asks for it before it calls them. Two more this crate calls itself, and asks for no evidence: `record_grant`, for a range that it hands out, and `record_in_flight`, for a call that may have begun |
| **Not proved:** that all weights and empty stores are on the chips before the first request | [`seam/early.rs`](src/seam/early.rs) | Tests hold it, and they were red with the faults in them: [PROOF.md](PROOF.md#held-by-a-test-not-by-a-promise). Without it the first request waits longer, and no word is wrong |
| Plain Rust, nothing rests on it: the watch, 17 functions | [`src/own/watch.rs`](src/own/watch.rs) | It ends the process when a call hangs. That can cost answers and makes none wrong |
| Plain Rust, nothing rests on it: words for the operator, 23 functions | [`texts.rs`](src/seam/stopped/texts.rs) and each `Display` | They put into words what was decided before |

No other running function is outside Verus or hidden from it, but for the `Clone`, `Debug` and `PartialEq` that the compiler derives. There is no `assume`, no `external_body` and no `unsafe`.

## Tests
Each fault stands beside its right case, over a driver made of Rust functions: [`src/seam/tests.rs`](src/seam/tests.rs) and [`src/own/tests.rs`](src/own/tests.rs). A whole session runs on such a driver in [`compiled.rs`](../../../tests/external/session/run-compiled/tests/compiled.rs), and a whole server on simulated chips in [`tests/tpu-sim`](../../../tests/tpu-sim).

## Entry points
`seam::CompiledOpener`, `seam::EarlyWeights`, `seam::HearsSent`, `seam::CompiledDevice`, `seam::ProgramFile`, `seam::COPY_DIGEST`, `own::DeviceOwner`, `own::StepRequest`, `own::OwnerError`.
