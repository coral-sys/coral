//! A third party's executor under Coral's serving loop and batch scheduler, and no HTTP server.
#![forbid(unsafe_code)]

mod echo;

pub use echo::{Echo, Queue, MAX_TOKENS};

use coral_server_scheduling_policy::Knobs;
use coral_server_worker::wire::PlanLimits;
use coral_server_worker::{standard_engine, BatchScheduler, ServedEngine};

/// The most requests in a batch.
const BATCH: u16 = 4;
/// The most requests that are served at once.
const REQUESTS: usize = 8;
/// The most prompt tokens of one request in a batch.
const PIECE: u32 = 16;

/// Serves `echo` on a thread of its own, its batches chosen by Coral's scheduler. What comes back
/// is the clients' end, for a frontend of one's own.
///
/// # Errors
/// Why the scheduler or the loop did not start.
pub fn serve(mut echo: Echo) -> Result<ServedEngine<Queue>, String> {
    let sizes = PlanLimits {
        max_requests: BATCH.into(),
        max_steps: 64,
        takes_silent_steps: true,
        max_proposed_tokens: 0,
        takes_prompts: true,
        takes_answers: true,
    };
    // The executor keeps no pages, so one page is longer than any request.
    let knobs = Knobs {
        chunk: PIECE,
        page: 2 * MAX_TOKENS,
        grain: 1,
        steps_per_batch: 1,
        pages_at_once: 1,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: MAX_TOKENS,
        pages: BATCH.into(),
        window: None,
    };
    let scheduler = BatchScheduler::new(vec![Some(sizes)], knobs, BATCH)?.opened(&mut echo)?;
    ServedEngine::start(REQUESTS, |handle| standard_engine(echo, scheduler, handle))
        .map_err(|not| not.to_string())
}
