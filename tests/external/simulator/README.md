# external-simulator

**The device here is plain Rust, and Verus proves nothing of it.** It calls Coral's record functions itself, and only its author says that it calls them when the contracts allow it.
Verus reads one package of this folder, `client/`. Its "0 errors" is about that one and never about the device.

What the device says to the ghost side is its author's word too: `Ghost::assume_new` stands for the ghost values that a contract asks for. The holders of the tokens are checked
(`client/src/tokens.rs`); that the device uses them as they ask is not.

## Role

A device of one's own, written outside Coral against its public backend traits: its memory, its queues and its order of work. Work that is handed over stays pending. It runs later, one
step at a time, and a seed picks each next step among all that the queues and the waits allow. So a missing wait shows, which a device that runs every call at once never does.

- `client/` (`external-simulator-client`, proved): all that is proved here. Two functions over any device, from the contracts of the traits alone, which the device's tests run; and what the
  device is built on: its memory (`memory`) and its wait order (`order`), which know nothing of Coral, and the holders of its tokens (`tokens`).
- `device/` (`external-simulator`, plain): the backend traits over them, two kernels on 32-bit words, and a session that is opened by Coral's own start. No proved crate uses it. The bytes
  of its memories are in the proved `Memory` and its waits in the proved `Queues`; beside them it keeps only what each step does and the order in which the steps ran.
  It has no graph capture and no collectives, and writes neither trait: Coral's `EagerBackend` makes a whole backend of it. For that it has one method more, `mark_unusable`.
- `eager/` (`external-simulator-eager`, plain): a served model on a device without graphs: the tiny RWKV-7 of `../rwkv7` in Coral's session, on Coral's simulated CPU as an `EagerBackend`.

## What is proved, what is tested, what is only simulated

Proved here:

- `Memory::alloc`: a block starts at a multiple of 256 and lies apart from every block before it. `Memory::read` and `Memory::write`: the bytes are inside one block, and a write changes no
  other byte.
- `Queues::ready`: it lists every step that may run and no other, and is empty only when all have run. `Queues::mark` asks that the step could run. So `Queues::lemma_in_order`: of a step
  that has run, all it waits for has run.
- `Token` and `Finished` lend the token that they were given and no other, and `lent` those of a list in its order.
- `one_after_other`, for every `B: DeviceStream`: after it the log holds the first launch and then the second, and the second waits for the first one's part on this device. `settle`: a ticket
  goes back only after the wait for it.

| What the traits promise | For this device |
| --- | --- |
| `alloc`: aligned, apart from all memory given before | proved of `Memory`; that the device hands on that address is tested |
| `alloc_slot`: the same for the host's memory; `fill_slot`, `slot_read`, `slot_range` | proved of `Memory`; that a slot names its own block is tested |
| Who may ask for memory, fill a slot, read a slot (the permits) | proved once in `coral-runtime-plugin`, which alone makes them |
| `pack`: the words are the plan's at this frame | Coral's `resolve` and `parts_refusal` give them, proved once in `coral-runtime-plugin`; that the kernel gets them, and each refusal, is tested |
| `launch`, `upload`, `read_into`: one entry in the log for each call taken, none for one refused | not proved: the author's word. Tested: what is refused is not handed over |
| The entry's waits are the waits of the work (`pushed`) | not proved: the author's word. Tested: the orders seen are those that the waits allow |
| A ticket, a slot and a packed launch are of one handle (`ticket_on`, `on`, `packed_on`) | tested for the device and the handle's number, which no other handle of the process has. The session has no value at run time |
| `host_wait`, `host_query`: evidence only when the work is done | not proved: the author's word. Tested by the value read back |
| `drain`, `close`: nothing runs any more | tested: work that nobody waited for has run after either. That it ends rests on `Queues::ready`, which is proved |
| `abandon`: it waits for nothing | tested: work that was pending is still pending |
| `NotEnqueued` leaves the handle as it was; a fault, an abort and a refused capture end it | tested |
| `captured`, `graph_comms`, `joins` stay empty | `EagerBackend`'s invariant, proved once in `coral-runtime-plugin` for every device that keeps the other traits |
| `mark_unusable`: the handle takes no work, nothing else changes, and nothing is waited for or freed | not proved: the author's word. Tested |
| Only a handle that joined nothing is marked so | checked code cannot misuse it; plain Rust is stopped by the assert of a device that can join |
| Memory and slots come back after a close and never after `abandon` | tested; that memory comes back is only a count here |
| What a kernel computes, a fault of the hardware, an abort while work runs | simulated: the two kernels are Rust, the machine takes a call whole or not at all, and fails only where a test tells it to stand still |

## Orders and refusals

`device/tests/orders.rs`: six steps on two queues with one wait between them, 200 seeds. The value is the one that plain Rust computes. The orders seen are compared with a list that the test makes
from the waits by itself. **Without the wait** the same program reads another value under some seed. That is a demonstration and no refusal: the device does what it is told.

`device/tests/refusals.rs`: each refusal as a whole `Fault`, beside the same call without the fault. The first two: a pointer past its buffer, and a wait on a ticket of another session.

Refused before anything runs, as planted faults of `client/`: the wait left out (Verus: a postcondition), a ticket of a handle that nobody named (Verus: a precondition), a ticket used after it
was given back (Rust: a moved value), and a device without graphs and communicators that leaves their traits out and is opened
without `EagerBackend` (Rust: a bound).

## A device without graphs

`eager/tests/session.rs`. A plan says itself whether it is to be captured as a graph (`captured`). The planner's plans say so, and on an `EagerBackend` the session does not
open: `PlansNotCaptured::Graph` with `EagerBackend`'s own words, and no launch and no copy even tried. The same plans with `captured: None` pass the plan verifier, open, and
give the tokens of the model's reference. Nobody falls back by itself.

## How it ends

`device/tests/ends.rs`. A handle that is marked unusable and given up while its work is pending: no step runs, nothing comes back, also of a slot that is dropped later. Its clean twin closes: all
ran, all comes back. A peer that stands still has both devices given up, and a drain that fails its own. No abort of the session's communicators begins here: a
session has one backend type, and none of its handles joined one.

The permit of `mark_unusable`: checked code cannot misuse it; plain Rust is stopped by the assert of a device that can join. `eager/tests/permit.rs` hands one on to a joined
handle, and gives a joined device by an opener that lies. Both stop the program.

The author's opener has one duty here: it opens a device that has joined nothing, as every opener does today, and nobody notices if plain Rust breaks that.

## What it does not show

- That a device from outside can serve a model. The session is opened for a table of devices with no plan, and that table's library is this folder's own plain Rust.
- That the device keeps the contracts of the traits. To prove that, each call of a record function would have to be a named premise of its author.
- Two sessions on one machine: a machine is one session's, and the device tells a ticket of another session by its machine.

## Trust

None: test code outside the claim.

## Entry points

`device/src/backend.rs` (`Simulator`, `Opener`), `device/src/machine.rs` (`Machine`), `device/src/session.rs` (`session`), `client/src/memory.rs` (`Memory`),
`client/src/order.rs` (`Queues`), `client/src/tokens.rs` (`Token`, `Finished`),
`client/src/lib.rs` (`one_after_other`, `settle`).
