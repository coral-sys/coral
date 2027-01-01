//! The serving loop, in plain Rust: one thread owns an engine and runs its iterations
//! ([`ServedEngine::start`]), and frontends send it requests through the
//! [`coral_frontend_traits::EngineClient`] that it gives them. It serves any
//! [`coral_runtime_executor::Engine`].
//!
//! The [`standard_engine`] is coral-runtime-executor's engine around a session (an [`Executor`]),
//! with this crate's controller. A [`Scheduler`] decides there what runs next; the one that servers
//! use is the [`BatchScheduler`].
//!
//! It links no frontend: whoever serves brings one ([`coral_frontend_traits::Frontend`]).
//!
//! Nothing here is proved and no proof relies on it: the session checks what each call is given.
#![forbid(unsafe_code)]

#[cfg(test)]
#[macro_use]
mod no_batches;
mod request_notes;

mod cached;
mod clients;
mod counts;
mod session_signals;
mod drafter;
mod engine;
#[cfg(test)]
mod policies_for_tests;
#[cfg(test)]
mod fake;
mod guard;
mod session_handle;
mod labels;
mod log_lines;
mod scheduler;
mod record_log;
pub mod record_pages;
mod run;
mod serve;
mod shared;
#[cfg(test)]
mod served_tests;
mod step_loop;
mod text_drafts;
mod stop_reason;
mod batch_scheduler;
mod scheduler_events;
#[cfg(test)]
mod speculative_decode_tests;
#[cfg(test)]
mod batch_scheduler_depth_tests;
#[cfg(test)]
mod batch_scheduler_window_tests;
#[cfg(test)]
mod batch_scheduler_tests;
#[cfg(test)]
mod recorded_load_tests;
#[cfg(test)]
mod row_lists_tests;

pub use cached::CachedPromptTokens;
pub use clients::{ClientStream, Clients};
pub use drafter::{Drafter, DraftOutput, DraftBatch, DraftRequest};
pub use counts::{line, SchedulerMetrics, EngineCounts};
pub use engine::{live_for, NoLoop, ServedEngine};
pub use session_handle::SessionHandle;
pub use scheduler::{NextIteration, Scheduler};
pub use labels::{GreedyRequests, RequestReports};
pub use request_notes::RequestNotes;
pub use record_log::RecordLog;
pub use step_loop::standard_engine;
pub use stop_reason::StopReason;
pub use batch_scheduler::{
    states_each_fits, BatchScheduler, GreedyTwins, SchedulerCounts, TextDraftsPerStep,
    AuxInputPlans,
};

/// Where a frontend listens, and how a server that listened ended.
pub use coral_frontend_traits::{Listen, Stopped};

/// The traits and answers between a session and the [`standard_engine`], for targets: only whoever
/// builds an engine names them. Among them is the clients' end of an engine.
pub use coral_runtime_executor::{
    PendingAdmission, RequestQueue, PrefixReuse, Engine, NextPoll, Executor, CopiesInFlight,
    TransferCounts, PrefixLookup, HowMade, ItemStream, BatchExecutor, FollowingSubmission,
};
/// The plain data of the calls.
pub use coral_runtime_requests as wire;
