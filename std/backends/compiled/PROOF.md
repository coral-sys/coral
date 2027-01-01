# The proof of coral-backend-compiled, by its parts

**One run of Verus reads the whole crate, with 0 errors.** No function costs more than the limit of 800,000. The crate builds as plain Rust, and its tests pass. What is trusted beside the proof stands in the [README](README.md#trust).

The table counts functions, proofs and running code alike. Verus's own count is higher. A file stands for its folder too, but for the files that another row names. A later change to a file is not in the table: it counts once a run has read the whole crate again.

| Part | Files in `src` | Functions verified | Errors |
| --- | --- | ---: | ---: |
| The device, its opening, its slots | `seam.rs`, `seam/life.rs`, `seam/slots.rs` | 73 | 0 |
| Launches and copies handed over | `seam/submits.rs`, `seam/handed.rs`, `seam/noted.rs` | 55 | 0 |
| Ends of calls | `seam/ends.rs`, `seam/asks.rs`, `seam/line.rs` | 43 | 0 |
| The programs | `seam/programs.rs`, `seam/lies.rs`, `start_check.rs` | 51 | 0 |
| Sent before the first launch: weights and empty stores | `seam/early.rs`, `seam/memory/early.rs`, `seam/memory/launch/early.rs`, `seam/memory/launch/unwritten.rs` | 68 | 0 |
| Memory: what a launch takes | `seam/memory/launch.rs` | 107 | 0 |
| Memory: uploads and read-backs | `seam/memory/copies.rs`, `seam/memory/copy_moves.rs`, `seam/spread.rs` | 46 | 0 |
| Memory: the invariant, what a launch leaves | `seam/memory.rs`, `seam/memory/settle.rs` | 167 | 0 |
| The owner of the arrays: its calls | `own.rs`, `own/calls.rs`, `own/line.rs`, `own/watch.rs` | 123 | 0 |
| The owner: what it holds, and what has come | `own/held.rs`, `own/arrived.rs`, `own/bytes.rs`, `own/view.rs` | 71 | 0 |
| The owner: a step's arrays | `own/held/steps.rs` | 33 | 0 |
| The owner: may a step be sent | `own/decide.rs` | 27 | 0 |
| Refusals and names, as data | `seam/stopped.rs`, `seam/words.rs`, `own/words.rs`, `own/ids.rs` | 167 | 0 |
| **All** | | **1,031** | **0** |

## Sent before the first launch
The start packs every launch before it uploads the weights. So the device knows by then which array each launch takes of which range.

- **An upload** does its own work first. Then it sends each weight that is whole by it ([`launch/early.rs`](src/seam/memory/launch/early.rs)). The host lets go of those of 4 MB or more that are known to be on every chip that has them. The first wait after the uploads is over only when all have come.
- **What a program takes for good and nobody has written**, such as the pages of a store, goes behind them in that wait, as the zeros that the memory has there ([`launch/unwritten.rs`](src/seam/memory/launch/unwritten.rs)).
- **If a copy fails, is late, or finds no memory on its chip**, the device ends with the array, the chip and the driver's words. The upload that saw it says yes, since its own work is done, and the next call is refused.
- **Who wants to know** gives `CompiledOpener::telling` a `HearsSent`. It is told once which weights were sent, which long copies stayed on the host and why, and then which zeros.
- **Not sent early:** a value that one program cuts over the chips inside itself. Such a value goes with the first launch that takes it. A weight that is read back before the load's wait stays on the host until a launch takes it.

What is proved of this: the memory has the same bytes before and after, and the calls ran no program ([`sent_only`](src/seam/memory/launch/early.rs#L58)); and the engine sees the same device ([`sent_early`](src/seam/early.rs#L75)). Which arrays are sent is a choice of lists and counts, on which no proof rests.

## When the host lets bytes go
Each copy to a chip has an end of its own, and only that end lets the host's bytes of it go. That a step or a read-back took the array and is over says nothing of them. Three sentences of the proof hold this, and each has a planted fault:

- **Of every copy that was not seen over, the host still has the bytes** (`host_has`, a part of the owner's invariant in [`held.rs`](src/own/held.rs)). Faults: `drops-host-bytes-early`, and `a-steps-end-is-a-copys-end`, where a step that is over lets them go.
- **Where the chips' arrays take the place of the host's bytes, each of them has arrived**, by the driver's own word (`lay_in_place_of_the_host` in [`settle.rs`](src/seam/memory/settle.rs) asks for it). Faults: `a-copy-goes-too-early`, and `one-chip-for-all`, where the first chip speaks for each.
- **An array that a refused step gives back names the same copy as before** (`give_back` in [`steps.rs`](src/own/held/steps.rs)). Fault: `a-refused-step-forgets-the-copy`.

A copy that ends with an error is no arrival: it ends the owner (fault `a-failed-copy-has-come`). The copies are seen over in their order, so the host may hold bytes a little longer than the chip needs them. That is at most what is on its way at that moment: in a step the small tables of that step, and in a load at most the bound of the early sending.

## Held by a test, not by a promise
No proof speaks of these. For each, somebody took the check out, and the test named here failed.

- **An array that a running step may use is freed only after that step.** Test: [`an_array_is_freed_only_after_the_steps_that_may_use_it`](src/own/tests.rs#L491). Without it, only the library's word would keep that memory from being given out while a program uses it.
- **A ticket of another device is refused.** Test: [`what_another_handle_made_is_refused`](src/seam/tests.rs#L1538). Checked code cannot hand one in. Without the check, a caller that is not checked could be told of the end of somebody else's work.
- **A slot that is longer or shorter than its range is refused**, for an upload and for a read-back. Test: [`a_slot_of_another_length_than_the_range_is_refused`](src/seam/tests.rs#L1587). Checked code cannot hand one in. Without the check, a caller that is not checked could write bytes beside the range that it named, or get another number of bytes back than its slot has.

Of what is sent before the first launch:

- **All weights and all empty stores are on their chips before the first request.** Tests: [`a_weight_that_one_chip_does_not_get_refuses_the_start`](src/seam/tests/early.rs#L150), [`a_store_that_nobody_has_written_is_on_its_chips_after_the_first_wait`](src/seam/tests/early.rs#L574), [`many_stores_go_a_few_at_a_time`](src/seam/tests/early.rs#L691). Without it, the first request would wait for the rest. No word would be wrong.
- **The host lets a weight go only when each chip has it, and only when every launch takes it as one and the same array.** Tests: [`a_launch_lets_no_bytes_go_that_one_chip_has_not_got`](src/seam/tests/early.rs#L513), [`a_weight_of_two_types_goes_twice_and_stays_on_the_host`](src/seam/tests/early.rs#L177). Without it, a launch could want bytes that nobody has any more. It would be refused and the server would end; no wrong byte would be used.
- **An array is freed only when no copy into it runs any more.** Tests: [`no_array_is_freed_while_its_copy_runs`](src/own/tests/arrive.rs#L83), [`an_older_copys_end_frees_no_array_whose_own_copy_runs`](src/own/tests/arrive.rs#L110), [`an_array_that_came_back_is_not_freed_while_a_copy_runs`](src/own/tests/arrive.rs#L129). Without it, only the library's word would keep that memory from being given out while a copy writes to it.
- **Zeros are sent only for what a program takes for good, and only when every launch takes it in one shape.** Tests: [`a_table_that_nobody_has_written_waits_for_its_upload`](src/seam/tests/early.rs#L601), [`a_store_that_two_launches_take_otherwise_is_not_sent_early`](src/seam/tests/early.rs#L626). Without it, zeros would be sent that nobody uses. That costs time and memory of the chips, and no word.
