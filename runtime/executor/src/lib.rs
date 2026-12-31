//! **The interface between a server and an engine**: its traits, its plain data, and the standard
//! engine over any executor ([`runtime`]). No function has a `requires`, so plain server code may
//! call this crate. It is the only checked crate below the serving roots that plain code may call.
#![forbid(unsafe_code)]

mod seam;
mod wire_specs;

pub use seam::{
    runtime, PendingAdmission, RequestQueue, PrefixReuse, Controller, Engine, Executor,
    CopiesInFlight, TransferCounts, PrefixLookup, ItemStream, BatchExecutor, NextPoll, HowMade,
    Runtime, FollowingSubmission,
};
