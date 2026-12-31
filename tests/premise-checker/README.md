# coral-premise-checker

## Role

Finds false premises on real runs. A run's calls to a `Backend` are recorded, the run is rebuilt from them, and plain-Rust
copies of the core's structural premises are evaluated on it. A premise false on today's code is marked as an expected
failure by its name; an expected failure that holds is an error, so a repair flips the mark.

## Trust

Test code, never reached by a shipped build. It proves nothing, and its output never says "verified". Each mirror names
the core definition it copies (file and name) and the digest of its text; `tests/mirrors.rs` fails when a definition
changes, so its copy is looked at again. What a recording cannot show (ghost host evidence, a `Saw`'s occurrences, the
plan's happens-before) is reported as not evaluated, never as passed. Of a captured graph it shows what the capture was
given, not what the vendor's graph holds. So an edge missing from a graph is seen by no premise here and has no control:
`capture::check` (`std/backends/gpu/src/capture.rs`) compares the read-back's nodes and edges with the captured calls when the graph is
made, and `tests/hardware/graph-readback` asks a real vendor. Occurrences are as the driver named them. The
real session names none in a plain build (they are ghost): its recording is then cut into records by matching each
submission against the plans' event lists (`matching`), which gives each one its record, unit and event from the plan;
a stretch that fits no plan is a counterexample, and a record matched with a doubt is listed as ambiguous with why.
With neither, the logs are numbered by call order and the premises about that order are not evaluated.
A definition that is only in an open pull request has no digest yet (`Digest::Pull` names where): its copy may be behind.

A judged run says of how many records each premise was asked. One asked of none does not hold, and it fails the run by its name
(`Report::expect_asked`), unless its mirror names the run as one that has nothing of the kind, with why and a check of that
(`Mirror::may_ask_none`). A run without a whole record fails. On the recording of a real run every
premise of the judge has a control but `waits_named`, which no such run asks (`tests/fake-driver/tests/recorded_replays.rs`). Those about
the order of a record (`submissions_at_most_once`, `fences_forward`, `host_buffer_one_writer`) change it after it is cut into records.

## Entry points

- `recording`: what the recorder keeps of each call (stream, work, waits, tickets, faults; a graph's number and the pack calls
  it was captured from).
- `run::logs`: the device logs rebuilt from the recordings; `mirrors::PremiseRun::of` the run (logs, host rows, the memory
  the backend gave, every packed frame's bases).
- `matching::match_records_with`: occurrences from content, one device's recording against each plan's events on its
  row; `matching::named` writes them into the recording. A replay is a stretch of consecutive launches of a plan's list, with
  an occurrence for each; a graph that holds others is its record's all the same, and `replay_ok` refuses it.
- `mirrors::evaluate`: every mirror on a run; `Report::line` one line per run; `Report::expect_failing` the expected
  failures by name.
- `print::launch_print`: the print of a launch's plan data the recorder keeps and a test computes from a plan.
- `tests/support/recorder.rs`: the recorder, a `Backend` that wraps any other and records every call; it can answer one
  submission with a fault (`Inject`). `tests/fake-driver/tests/recorded_replays.rs` puts it around the GPUs of a small Llama,
  replayed and launch by launch, on one and two fake GPUs, and has the controls of a wrong replay. Test code: an impl of a trait with ghost items lives only where `cargo verus` never
  compiles (in the library, the Verus build of this crate asks for the trait's ghost items).
- `places::copies_placed`: each upload and read-back is where its buffer is, also in a record that launches nothing (a table update,
  the load): there the other records' frames show the place. Without a record's parameters (`LaidOut::params`), which row it writes is not asked.
- `judge::judge_on`: one device row's recorded run of the real session cut into records by the plans, rebuilt and
  evaluated; when the plans are given, also one home for each kept allocation and each copy at its buffer's place.
  `judge::join`
  compares the devices' runs: one plan and one frame a record, and the records seen on all of them.
- `works`: the premises about a record's work list that a plan decides (every part has an item, completions of one row, a
  host read's own row and readback), asked of what the engine's `events_of` gives for a plan. `NOT_SHOWN` names the ones
  that neither a plan nor a call shows.
- `batches`: the batches that a run wrote blocks for, as its test lists them; `records_seen` gives each record its batch, by
  the bytes it uploaded; then the premises about a record's rows. A scenario must have rows without a request and
  inputs over several records to say anything of them: `seen` counts both.
- `requests`: the premises that join a run to its requests (`run_matches_log_inputs`, `leaves_ok`, `steps_owned` and others), from
  three accounts of one run: what each client sent and got, the engine's step table, and what was handed to the device.
