//! **The model behind Coral's own batch scheduler and serving loop**, one request a record. The
//! scheduler is told what the model's planner says of its plans, and nothing of rounds.
use crate::answers::{limits, model};
use crate::by_slots::{try_open_model, OneCpu, Session};
use crate::model::{table, CONTEXT};
use coral_server_scheduling_policy::Knobs;
use coral_server_worker::{standard_engine, BatchScheduler, RequestQueue, ServedEngine};

/// The places of an answer: two whole blocks and one that is not full.
pub const PLACES: u64 = 12;
/// The most steps of a request, its prompt's among them.
pub const LONGEST: u32 = 64;
/// The request slots of the session.
const SLOTS: u16 = 3;

/// Coral's scheduler. The model has no pages, so one is as long as the longest request.
fn scheduler(session: &mut Session) -> Result<BatchScheduler<Session>, String> {
    let knobs = Knobs {
        chunk: CONTEXT as u32,
        page: LONGEST,
        grain: 1,
        steps_per_batch: 1,
        pages_at_once: 1,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: LONGEST,
        pages: SLOTS.into(),
        window: None,
    };
    BatchScheduler::new(limits(PLACES), knobs, 1)?
        .with_request_slots(SLOTS)
        .opened(session)
}

/// The session, where a request has at most `longest` steps. A client hears of every round.
fn session(longest: u64) -> Session {
    try_open_model(OneCpu(table), model(PLACES, true), |c| {
        c.max_request_tokens = longest;
    })
    .unwrap_or_else(|why| panic!("no session: {why:?}"))
}

/// The same, served.
///
/// # Panics
/// Where the session, the scheduler or the loop does not start.
pub fn served(longest: u64) -> ServedEngine<impl RequestQueue> {
    let mut session = session(longest);
    let scheduler = scheduler(&mut session).unwrap_or_else(|why| panic!("no scheduler: {why}"));
    ServedEngine::start(4, |handle| standard_engine(session, scheduler, handle))
        .unwrap_or_else(|why| panic!("no engine: {why}"))
}
