//! **Requests with one beginning in one session**: the model that keeps pages, the kernels and the
//! device of `external-session-run`, and the start of `external-session-cached`. [`run`] says how
//! many tokens of the prompts nobody ran again.
//!
//! Plain Rust, and none of it is proved.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::panic, reason = "an example fails loudly")]

use coral::author::session::{BatchScheduler, Clients, Scheduler, StatesKept};
use coral::request::{EndWire, ReqIdWire, ServerEndReason};
use coral_std::policies::RadixConfig;
use external_session_cached::{start, Running};
use external_session_run::device::OneSmall;
use external_session_run::kernels::{Declared, Kernel, ROWS};
use external_session_run::model::LONGEST;
use external_session_run::{knobs, opens_with_pages, Ask, Client, PAGE};
use std::sync::atomic::Ordering;

/// The session that runs here.
pub type Session = Running<OneSmall, Declared>;

/// When a request is asked.
#[derive(Clone, Copy, Debug)]
pub enum When {
    /// Before the first step.
    AtOnce,
    /// As soon as the request of this place has so many tokens of its answer.
    AfterTokens(usize, usize),
    /// As soon as the request of this place has ended.
    AfterTheEndOf(usize),
}

/// What came of the requests.
#[derive(Debug, PartialEq, Eq)]
pub struct Ran {
    /// The tokens of each, in the order of the requests.
    pub answers: Vec<Vec<u32>>,
    /// How many tokens of the prompts stood in pages that an earlier request had filled, so that
    /// nobody ran them again: the scheduler's own count.
    pub reused: u64,
}

/// **Answers `asked` in one session with the prefix cache.** `looks`: the scheduler looks for equal
/// beginnings. `false` is a server that forgot to say so.
///
/// # Panics
/// Where the session does not start, or a request is refused or does not end as its rule says.
pub fn run(asked: &[(When, Ask)], looks: bool) -> Ran {
    let opens = opens_with_pages();
    let cache = RadixConfig::of_tokens(PAGE).expect("a page of tokens");
    let lookup = Kernel::Lookup.work();
    let knobs = knobs(&opens.settings);
    let session = start(OneSmall { lookup }, opens.open, opens.settings, cache);
    let mut session: Session = session.unwrap_or_else(|e| panic!("no session: {:?}", e.why));
    let mut scheduler = BatchScheduler::new(opens.sizes, knobs, ROWS as u16)
        .unwrap_or_else(|e| panic!("the scheduler: {e}"));
    if looks {
        // The model keeps pages and no recurrent state, so there is nothing to say of states.
        let no_states = StatesKept {
            tokens_between_states: 0,
            lookback: 0,
            max_pages_searched: 0,
            prompt_ends_offloaded: false,
        };
        scheduler = scheduler.with_prefix_cache(false, no_states);
    }
    let scheduler = scheduler.opened(&mut session);
    let mut scheduler = scheduler.unwrap_or_else(|e| panic!("the scheduler: {e}"));
    let queue = session.intake().expect("a session that runs");
    let nobody_sleeps = Clients::default();
    let (mut clients, mut live) = (Vec::<Client>::new(), Vec::<ReqIdWire>::new());
    for _ in 0..4 * LONGEST * asked.len() as u64 {
        let mut new = vec![];
        // In their order: one that waits holds up those behind it.
        while let Some((when, ask)) = asked.get(clients.len()) {
            let now = match *when {
                When::AtOnce => true,
                When::AfterTokens(of, n) => clients[of].tokens.len() >= n,
                When::AfterTheEndOf(of) => clients[of].end.is_some(),
            };
            if !now {
                break;
            }
            let mut answer = queue.ask(ask.request());
            new.extend(session.admit_waiting().roots());
            let stream = answer.take().expect("an answer");
            clients.push(Client::of(
                stream.unwrap_or_else(|e| panic!("refused: {e:?}")),
            ));
        }
        let (on, gone): (Vec<_>, Vec<_>) = live.into_iter().partition(|q| session.is_live(*q));
        live = on;
        let requests = new.iter().map(|root| session.request_of(*root));
        live.extend(requests.map(|q| q.expect("the root's request")));
        scheduler
            .schedule(&mut session, &nobody_sleeps, new, &gone)
            .unwrap_or_else(|e| panic!("a step: {e}"));
        clients.iter_mut().for_each(Client::read);
        if clients.len() == asked.len() && clients.iter().all(|c| c.end.is_some()) {
            break;
        }
    }
    let counts = scheduler.counts().expect("Coral's scheduler counts");
    let reused = counts.cached_prompt_tokens.load(Ordering::Relaxed);
    session.shutdown(ServerEndReason::Stopped);
    assert!(session.close().is_ok(), "the device comes to rest");
    let ends: Vec<_> = clients.iter().map(|c| c.end).collect();
    assert_eq!(
        ends,
        vec![Some(EndWire::Done); asked.len()],
        "each ends as its rule says"
    );
    Ran {
        answers: clients.into_iter().map(|c| c.tokens).collect(),
        reused,
    }
}
