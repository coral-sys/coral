//! **The submission rules, from the session's own state**: the proofs of the parts of
//! `submission_prefix_rules` and of `invocations_args_ok`, one file each.
//!
//! What a device did is trusted only for a run that keeps these rules: `device_respects_waits`,
//! `completion_reports_truthful`, `device_ran_logged_calls`, `device_trace_wf_ok`, `device_safe`
//! and `device_ok` each begin with `submission_prefix_rules(d, r) && invocations_args_ok(d, r)
//! ==>`. A proof of a rule that used one of them would need its own conclusion first. Such a proof
//! would look harmless in its file, because the device premise stands in the `requires`. The circle
//! would show only where `lemma_runs_reachable_prefix` puts the parts together. So no file here
//! names one of the six, nor a predicate that contains them, such as `unfinished_physical` (lint
//! rule `rules-before-device-rows`).
//!
//! The lint does not see every lemma of another file that rests on one of them. If such a lemma
//! gives a premise, the header of the file that uses it names the premise and the lemma.
//!
//! A proof here may use the logs, the session's facts, the seal, the facts of the plan verifier,
//! `device_trace_logged`, and `host_thread_logged` (the order and the log of host work).
//! `host_thread_logged` itself asks for two of the rules: `submissions_at_most_once` and, through
//! `host_entries_own`, `submitted_launches_ok`. So the proofs of those two, and what they rest on,
//! use neither it nor a fact that comes from it. The last part of `device_trace_logged` asks for
//! these two, `replays_match` and `comm_ordered`, so the proofs of those four, and what they rest
//! on, do not use that part. No proof here uses what host work did to memory
//! (`host_memory_truthful`): it holds only for a run with no data race (`contracts_apart`), which
//! is proved from these rules.
pub mod copy_stream;
pub mod early_parts;
pub mod fences_forward;
pub mod first;
pub mod graphs_keep;
pub mod host_cover;
pub mod host_homes;
pub mod host_parts;
pub mod host_waits;
pub mod kept_waits;
pub mod logs_ordered;
pub mod order_meet;
pub mod parts_waited;
pub mod planned_code;
pub mod records_logged;
pub mod same_record;
pub mod replays_match;
pub mod slots_kept;
pub mod uploads_kept;
pub mod uploads_staged;
pub mod waits_named;
pub mod waits_known;
