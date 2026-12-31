//! The two rules that must be proved before the trusted statements about host work may be used:
//! `submissions_at_most_once` (no part is submitted twice) and `submitted_launches_ok` (each log
//! entry is what its record's plan says).
//!
//! `host_thread_logged` gives the order of host work, and `host_memory_truthful` its effect on
//! memory. Both ask for a log in which each occurrence stands once and an entry of a host
//! names an event of that device. The first condition is `submissions_at_most_once`; the second
//! follows from `submitted_launches_ok`. To avoid a circular argument, the proofs here use neither
//! statement and nothing derived from them. That excludes `device_trace_logged` too, since its last
//! part asks for both rules (lint rule `rules-before-host-work`). They may use the logs, the
//! session's record of what it submitted, and the facts of the plan verifier.
pub mod at_most_once;
pub mod host_entries;
