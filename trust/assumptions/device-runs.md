| Name | File | Function | Premise | Tested by |
| --- | --- | --- | --- | --- |
| `device-runs` | `core/spec/src/execution/run/submit.rs` | `device_trace_logged` | A GPU runs only calls that were handed to it, and each of them at most once. A call made while a graph is captured does not run. The library joins the n-th calls that the GPUs of a communicator make. What a library does at its start and its end touches no memory that a handle gave. | The conditions of its third clause: runs that break one of them and give two operations one name, `core/theorems/src/execution/run/submit/one_op_controls.rs`. Planted control `mut-named-no-once`. No control shows a run that breaks this assumption itself. |
| `device-runs` | `core/spec/src/execution/run/submit.rs` | `device_ran_logged_calls` | A GPU runs a call with the code, words and sizes that it was handed. A copy writes only its destination, and when it has finished, exactly the bytes of its source. | `control_upload_beside_a_false_call` and `control_upload_before_a_false_call` (`tests/skeleton/src/upload_assumption_controls.rs`), `control_race_staged_upload` (`race_controls.rs`): what the assumption does not say. That the vendor call gets the words of the packed call: `tests/fake-driver/tests/received_words.rs`. |
| `device-runs` | `core/spec/src/execution/run/submit.rs` | `device_respects_waits` | On one stream each entry, a graph launch included, starts after the one before it has finished, but for the copies of one list (assumption `simt-launch`): these start behind all that was handed to the stream before the list, what is handed to it behind the list starts after the last of them has finished, and among themselves they have no order. A graph's calls keep the order of its edges. Work submitted after a wait on an event starts after what the event covers has finished and sees what that stored, also between a copy engine and a kernel, both ways. Once the session began an abort, this is said of the trace's ops alone. | `control_waited_part_still_runs` (`tests/skeleton/src/run_prefix_controls.rs`): a run that keeps our rules and breaks this assumption. On MI210s: `witness.mi210-order-probe` (16,048 runs on one GPU and two, no order broken, every control caught; in 4 of the 84 cells of the stream-wait statement on two GPUs the order held without the wait too, so there the wait is untested: a launch or a copy on stream 1, then on stream 0 a replay that reads or overwrites what it wrote) and `witness.mi210-event-probe`. Between a copy engine and a kernel, both ways, across a wait on an event, on pages side by side, two streams of one GPU, by programs that are not on main: one MI210, 200 rounds each way, no word wrong, and every round without the wait told; one H100 (driver 580.196.07), 1,600 runs, all held with the earlier work still running, and all 1,600 without the wait told. There the GPU itself waits; that work whose end the host saw first has finished is `completion_reports_truthful`'s to say. |
| `device-runs` | `core/spec/src/execution/run/submit.rs` | `completion_reports_truthful` | When the driver reports an event complete while the session's abort flag is still down, all it covers has finished, and work submitted after that sees its effects. | `control_done_was_false` (`tests/skeleton/src/vendor_assumption_controls.rs`): a run that keeps our rules and breaks this assumption, on a GPU and on the host. Planted control `mut-trace-no-known-truthful`. On MI210s: `witness.mi210-event-probe` (a query answers done only after the work it covers) and `witness.mi210-order-probe`; that half a collective stays pending while the other GPU's half is missing: `witness.mi210-abort-probe` (all-reduce) and `witness.mi210-gather-probe` (all-gather), 15 s each. |
| `device-runs` | `core/spec/src/execution/run/submit.rs` | `device_trace_wf_ok` | GPU memory changes only by the calls in the logs, each only at the bytes it stores. If no two calls race and every call's integer facts hold, the calls have the effect of running whole, one after another, in the order of the trace. Once the session began an abort, this is said of the trace's ops and memories alone. | `control_kernel_writes_outside` (`tests/skeleton/src/vendor_assumption_controls.rs`): a run that keeps our rules and breaks this assumption. `control_false_call_breaks_the_order` (`cut_assumption_controls.rs`) and `control_race_device_trace_wf` (`race_controls.rs`): what the assumption does not say. |

Each formula asks our own duties first (the submission rules, right arguments, sealed plans, and for the assumptions about bytes
`engine_duties`); the ledger's note of each names the lemmas that give them. What follows holds for all five.

**The order that our duties show.** Of two events of one record we show that the plan's order was kept only where they meet: one runs on a
device that the other touches (`events_meet`, `core/spec/src/execution/plan_verifier.rs`). For two events of one record that do not meet no order is shown
and `early_parts_apart` asks no wait, also when one names the other: they share no byte that one writes, by `plan_accesses_safe` in a sealed plan.

**How a run is written down.** The trace lists an op once every part of it was handed over and has started, in the order in which the last
parts started. An op carries the plan number of its record. Its unfinished devices are those of its parts that still run. This is a
definition, not a fact about a GPU. The copies of one list (assumption `simt-launch`) stand in the trace one after another, in the order of the log, each as
finished before the next one starts, from the moment when all of them have finished. This too is a way to write them down and no fact about a GPU. It gives
the memory that any order gives, since no copy of a batch call writes a byte that another one of it reads or writes: the list is asked that before the call.
Until the list's event is seen complete, the memory of the machine may differ from the trace's in the bytes that the list writes, and nobody reads one: no work
of the other stream touches a byte that a running copy writes (`cross_stream_conflict_free`), and the host reads and writes no place before its ticket is done. The memories that a trace holds are what its own ops leave, from the first memory on. Until the abort flag goes
up they are the memory of the machine. After it they may differ from it in the bytes that a GPU call outside the trace, or one that was still
running at the flag, may store after it, and no op that started after the flag loads one of those: a host unit reads an inbox or a weight, never a
slot, by the types, and the one call that reads a slot is refused after the flag.

**Which runs.** Logs that our wrapper wrote (assumptions `record-op`, `record-replay`, `record-saw`, `record-capture`), whole, whatever came after.
The trace leaves out the GPU work that had not started when the session's abort flag went up, a collective of which one part had not started
among it, and a host read that the flag refused. A GPU op that was running then stays unfinished, with what it had loaded and stored by then.
The host's other work stays in, whenever it ran. After a stop for a fault, what was not yet collected is not covered: no evidence of it is
given, and nothing is said of a byte of GPU memory, nor of a pinned slot that we map, after that flag. A control holds such a run
(`tests/skeleton/src/abort_controls.rs`): it is accepted so, and refused when the trace lists work queued behind the aborted collective, or when
a call held a `Done` of it.

The session's device is a private field of its handle, every call on it goes through `vendor.rs`, and in the served binary only the target's startup (`std/backends/gpu-init`, by the call of `std/devices/mi210` or `std/devices/h100`) makes a device,
which it moves into the handle (rule `simt-device-makers` holds who makes one). Two devices of a session are two GPUs: an open claims the
GPU by its address, and a second open of it is refused (assumption `std/drivers/ffi`). The server is the only program that uses its GPUs. Two
streams a GPU at the most: one for the steps, and one that carries nothing but the driver's copies between this GPU and pinned memory of a host (`at_most_two_streams`).

**Collectives.** Only an all-reduce sum or an all-gather of at least one element (assumption `simt-launch`), with one call on each GPU of the
group. Unless the session began an abort, two things hold: no part of it ends before every part has started, and once a part has ended on a GPU,
no part of that call reads or writes the call's bytes on that GPU. We found no text of the vendor that says either in words. The first has a
reason: the result on each GPU needs bytes of every other GPU. What holds after an abort: assumption `simt-launch`.

**Limits.** What the early parts of a collective stored before its last part started is in no trace. A collective that fails while its
event completes gives a `Done` for wrong bytes (assumption `observe-done`). That an ended half of a collective is left alone was seen only as the
two GPUs happened to run: no probe held one GPU's half back until the other GPU had gone on. No captured all-gather was left half done.
Nothing here was seen on more than two GPUs, on more than one node, or, in the runs of this table, on an H100.
The launches of the runs of single kernels on an H100, up to 27 December 2026, and of the comparisons of the step plans that an H100
target serves, ended there; each H100 target's page says when.
