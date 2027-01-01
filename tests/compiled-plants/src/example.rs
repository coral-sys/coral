//! **One run of a device that runs compiled programs, at which everything that is assumed of the
//! device is asked and true.** Two steps of one plan. A step uploads a table, runs a program and
//! reads its result back. The program takes a kept array donated and gives it back in place, and
//! gives a new result beside it.
//!
//! The six assumptions about the device each begin with "if the engine kept its duties". A history
//! without calls keeps them all and shows nothing. So `duties` proves the duties of this very run
//! (`engine_duties`), `history` proves that its history is right (`history_right`), and
//! `example_run` puts both beside the assumptions.
//!
//! `theorem_told_device` of the model goes from the driver's calls to the same six. `told` shows
//! that all it asks is true of this run together (`example_told`): `program` is the step's program
//! as a target declares it, and `story` the driver's calls and the story that is told of them.
//! `together` shows that all which is believed of the device and of the session's logs is true of
//! this run with a host's read in it (`the_believed_together`), and `copied` that its copy is one
//! of which something is believed.
//!
//! What each part is there for:
//!
//! | Part | The conjunct that would hold for nothing without it |
//! | --- | --- |
//! | an upload before each program | `uploads_stay_in_writes`, the staged half of `device_ran_logged_calls`, `uploads_staged` and `slots_kept` of the duties |
//! | the kept array, donated and given back at both steps | the first half and the `used_up` half of `handed_over`, the in-place half of `result_keeps`; at the second step the array is the first one's result |
//! | a new result at each step | the fresh half of `result_keeps`; the second lies over the first |
//! | a read of each result | `reads_keep_events` |
//! | six entries on one queue | `queue_in_order`, `device_respects_waits` with an order to respect, `device_trace_logged` |
//! | the second upload is handed over with the end of the first one seen | `ends_reported_late` and `completion_reports_truthful` with a report to speak of |
//! | nobody has seen the end of the first program or of its read when the second step is handed over | calls in flight: their order rests on the queue alone; in `driver_calls` the first program's end comes after the second one is run |
pub(crate) mod copied;
pub(crate) mod duties;
pub(crate) mod history;
pub(crate) mod plan;
pub(crate) mod program;
pub(crate) mod rules;
pub(crate) mod slots;
pub(crate) mod story;
pub(crate) mod told;
pub(crate) mod together;
