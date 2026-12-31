//! The batch scheduler over a session that computes nothing ([`crate::fake::batch_session`]): what
//! it asks for, and in which order. That clients get the right tokens over the real session,
//! whoever comes and goes beside them, is tested by the random runs over the fake GPU
//! (`scheduler_random`).
use crate::policies_for_tests::ShortPass;
use crate::fake::{req, Asked, Did, Fake, AnswerSlot, PAGE};
use crate::record_log::RecordLog;
use crate::{Clients, NextIteration, Scheduler, BatchScheduler};
use coral_server_scheduling_policy::{CopyPacing, Knobs};
use coral_runtime_executor::Executor;
use coral_runtime_requests::{
    EndWire, PlanLimits, ReqIdWire, ServerEndReason, WaitingClient, CallRefusalWire,
};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::task::{Wake, Waker};
use std::time::Duration;

/// How the imaginary GPU copies pages, until a copy was timed.
pub(crate) const FIRST_COPIES: CopyPacing = CopyPacing {
    pages: 64,
    page_time: Duration::from_micros(90),
};

pub(crate) fn knobs(pages: u32) -> Knobs {
    Knobs {
        chunk: 8,
        page: PAGE,
        grain: PAGE,
        steps_per_batch: 1,
        pages_at_once: 1,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: (pages * PAGE).min(64),
        pages,
        window: None,
    }
}

/// Plans of one request, of four with a step each, and of four with 32 steps.
pub(crate) fn plans() -> Vec<Option<PlanLimits>> {
    let of = |requests, steps| {
        Some(PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: requests != steps,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    vec![None, of(1, 1), of(4, 4), of(4, 32)]
}

pub(crate) fn ask(tokens: u32, outputs: u32) -> Asked {
    Asked {
        tokens,
        outputs,
        ..Asked::default()
    }
}

/// A session with these requests, numbered 1, 3, 5 and so on, and a scheduler with four request
/// slots.
pub(crate) struct Run {
    pub(crate) s: Fake,
    pub(crate) t: BatchScheduler<Fake>,
    pub(crate) clients: Clients,
    pub(crate) served: Vec<ReqIdWire>,
}

/// The number of the `i`-th request, from 0.
pub(crate) fn nth(i: u64) -> u64 {
    1 + 2 * i
}

impl Run {
    fn new(pages: u32, asked: &[Asked]) -> Self {
        Self::with(plans(), knobs(pages), asked)
    }

    pub(crate) fn with(plans: Vec<Option<PlanLimits>>, k: Knobs, asked: &[Asked]) -> Self {
        let s = Fake::new(k.pages);
        asked.iter().for_each(|a| drop(s.put(*a)));
        let t = BatchScheduler::new(plans, k, 4).expect("the plans take input");
        Run {
            s,
            t,
            clients: Clients::default(),
            served: vec![],
        }
    }

    /// One scheduler iteration, as the loop runs it. `between` runs after the loop's check for
    /// requests that ended.
    pub(crate) fn schedule_with(
        &mut self,
        between: impl FnOnce(&Fake),
    ) -> Result<NextIteration, String> {
        let (on, gone): (Vec<_>, Vec<_>) = self.served.drain(..).partition(|q| self.s.is_live(*q));
        for q in &gone {
            let _nobody_sleeps = self.s.end_request(*q, ServerEndReason::Cancelled);
        }
        let new = self.s.admit_waiting().roots();
        self.served = on;
        self.served
            .extend(new.iter().filter_map(|r| self.s.request_of(*r)));
        between(&self.s);
        self.t.schedule(&mut self.s, &self.clients, new, &gone)
    }

    pub(crate) fn schedule(&mut self) {
        let _next = self.schedule_with(|_| ()).expect("the session goes on");
    }

    /// Runs the scheduler until no request is served, every batch is back, and every token is with
    /// its client.
    pub(crate) fn finish(&mut self) {
        for _ in 0..500 {
            self.schedule();
            if self.s.idle() && self.s.lock().is_drained() {
                return;
            }
        }
        panic!("requests, pages or tokens are left after 500 iterations");
    }

    /// The number of requests in each batch that was sent.
    fn sent(&self) -> Vec<usize> {
        self.s
            .lock()
            .did
            .iter()
            .filter_map(|d| if let Did::Sent(n) = d { Some(*n) } else { None })
            .collect()
    }

    pub(crate) fn unserved(&self) -> u64 {
        Scheduler::<Fake>::counts(&self.t)
            .expect("it counts")
            .unserved
            .load(Ordering::Relaxed)
    }

    pub(crate) fn refusals(&self) -> u32 {
        self.s.lock().refusals
    }

    pub(crate) fn batches(&self) -> u64 {
        self.s.lock().batches()
    }

    /// The free pages of each store.
    fn free(&self) -> [u32; 2] {
        self.s.lock().free
    }
}

/// All `n` tokens, and a good end.
pub(crate) fn whole(n: u32) -> (Vec<u32>, Option<EndWire>) {
    ((0..n).collect(), Some(EndWire::Done))
}

/// **A request that needs more than one request can get is ended at once**, by its number, and
/// those after it are served. One needs more pages than the pool has, one more positions than the
/// session said.
#[test]
fn who_can_never_run_ends_at_once() {
    let mut run = Run::new(6, &[ask(30, 4), ask(4, 3), ask(9, 2)]);
    run.schedule();
    assert_eq!(
        (run.s.read(nth(0)), run.unserved()),
        ((vec![], Some(EndWire::Unserved)), 1),
        "it waits for nobody"
    );
    run.finish();
    assert_eq!(
        (run.s.read(nth(1)), run.s.read(nth(2))),
        (whole(3), whole(2))
    );
    let mut run = Run::with(
        plans(),
        Knobs {
            places: 8,
            ..knobs(40)
        },
        &[ask(6, 4), ask(6, 3)],
    );
    run.finish();
    assert_eq!(
        (run.s.read(nth(0)), run.s.read(nth(1))),
        ((vec![], Some(EndWire::Unserved)), whole(3))
    );
}

/// Random numbers below a given bound, from `seed` (xorshift).
fn dice(seed: u64) -> impl FnMut(u64) -> u64 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move |n| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    }
}

/// **In a pool that is too small for all requests, every request ends, and none is ended because
/// pages are short**, though requests end after a launch, by a stop token or a fault, while others
/// ask for pages. Pages go to whoever came first, and the last to come is preempted when none is
/// free.
#[test]
fn in_a_short_pool_with_early_ends_nobody_is_left_without_a_page() {
    let mut ended = vec![];
    for seed in 0..4_000 {
        let mut any = dice(seed + 1);
        let asked: Vec<Asked> = (0..3 + any(8))
            .map(|_| {
                let outputs = 1 + any(24) as u32;
                let some = |n: u64, of: u64| (n == 0).then_some(of as u32);
                let (fault_at, stop_at) = (
                    some(any(5), any(outputs.into())),
                    some(any(2), any(outputs.into())),
                );
                Asked {
                    fault_at,
                    stop_at,
                    ..ask(1 + any(20) as u32, outputs)
                }
            })
            .collect();
        let pages = [11, 13, 16][any(3) as usize];
        let mut run = Run::new(pages, &asked);
        for iteration in 0..3_000 {
            run.schedule();
            if run.s.idle() && run.s.lock().is_drained() {
                break;
            }
            assert!(
                iteration < 2_999,
                "seed {seed}: it comes to no end: {asked:?}"
            );
        }
        if run.unserved() > 0 {
            ended.push((seed, run.unserved()));
        }
    }
    assert!(
        ended.is_empty(),
        "{} of 4,000 runs ended somebody for want of a page: {ended:?}",
        ended.len()
    );
}

/// A pool that cannot hold the longest request that the session admits is refused at the start.
#[test]
fn a_pool_smaller_than_the_longest_request_is_refused() {
    let new = |k| BatchScheduler::<Fake>::new(plans(), k, 4);
    let over = Knobs {
        places: 6 * PAGE + 1,
        ..knobs(6)
    };
    assert!(new(over).is_err_and(|e| e.contains("7 pages, and the pool has 6")));
    assert!(new(knobs(6)).is_ok());
}

/// **A request that may fill the whole pool runs to its end**, alone and beside another such
/// request. The second one is then preempted, or waits for its request slot.
#[test]
fn a_request_may_have_the_whole_pool() {
    let mut run = Run::new(8, &[ask(16, 17), ask(16, 17)]);
    run.finish();
    assert_eq!(
        (run.s.read(nth(0)), run.s.read(nth(1)), run.unserved()),
        (whole(17), whole(17), 0)
    );
}

/// Runs `run` to its end, with a budget of `tokens` for requests that hold slots side by side.
/// Returns the most request slots in use at once.
fn within(mut run: Run, tokens: Option<u64>) -> (usize, Run) {
    if let Some(tokens) = tokens {
        run.t = run.t.active_request_token_budget(tokens);
    }
    run.finish();
    (run.t.went().request_slots, run)
}

/// **A request gets a slot beside others only while all of them together stay within the budget**,
/// with two pages to spare for each. The pool has room for all four requests, which have prompts of
/// 8 pages. The budget takes nothing from a request that has a slot, and a request larger than the
/// budget runs alone, to its end. Controls: with no budget, and with one as large as the pool, all
/// four get slots.
#[test]
fn who_sits_beside_others_holds_no_more_than_the_limit() {
    let page = u64::from(PAGE);
    let asked = [ask(32, 4); 4];
    let least = [
        (40, 4),
        (39, 3),
        (30, 3),
        (29, 2),
        (20, 2),
        (19, 1),
        (1, 1),
        (0, 1),
    ];
    let least = least.map(|(pages, active)| (Some(pages * page), active));
    for (tokens, active) in [(None, 4), (Some(20 * page - 1), 1)]
        .into_iter()
        .chain(least)
    {
        let (request_slots, run) = within(Run::new(40, &asked), tokens);
        assert_eq!((request_slots, run.unserved()), (active, 0), "{tokens:?}");
        assert!((0..4).all(|i| run.s.read(nth(i)) == whole(4)), "{tokens:?}");
    }
}

/// **The budget holds when the last request with a slot leaves while a batch is in flight**:
/// between two iterations, so that the next one begins with no slot in use while that batch runs,
/// and reserves pages for the first in line; after the loop's check; during the submission; or
/// during the wait. Of the four in line, each with up to 9 pages, only one has a slot at a time,
/// though the pool has room for all. Control: without a budget all four have slots together.
#[test]
fn the_limit_holds_when_the_last_one_leaves_with_a_batch_on_its_way() {
    let mut together = 0;
    for (how, at) in (0..4).flat_map(|how| (1..7).map(move |at| (how, at))) {
        for limit in [None, Some(10 * u64::from(PAGE))] {
            let mut run = Run::new(
                40,
                &[ask(8, 24), ask(32, 4), ask(32, 4), ask(32, 4), ask(32, 4)],
            );
            if let Some(tokens) = limit {
                run.t = run.t.active_request_token_budget(tokens);
            }
            let q = nth(0);
            (0..at).for_each(|_| run.schedule());
            match how {
                0 => run.s.leave(q),
                1 => drop(
                    run.schedule_with(|s| s.leave(q))
                        .expect("the session goes on"),
                ),
                2 => run.s.lock().leaves_in_submit = Some(q),
                _ => run.s.lock().leaves_in_wait = Some(q),
            }
            run.finish();
            let request_slots = run.t.went().request_slots;
            match limit {
                Some(_) => assert_eq!(request_slots, 1, "way {how}, behind iteration {at}"),
                None => together = together.max(request_slots),
            }
            assert!(
                (1..5).all(|i| run.s.read(nth(i)) == whole(4)),
                "way {how}, behind iteration {at}, {limit:?}"
            );
            assert_eq!(
                run.unserved(),
                0,
                "way {how}, behind iteration {at}, {limit:?}"
            );
        }
    }
    assert_eq!(
        together, 4,
        "without a limit as many sit as there are request slots"
    );
}

/// **A budget that is never reached changes nothing**: over random requests in a short pool, what
/// is sent, delivered and given back, and in which order, is the same without a budget and with one
/// as large as the pool. With any budget every request ends with all its tokens. The test also
/// counts that smaller budgets do change some runs.
#[test]
fn a_limit_that_nobody_reaches_changes_no_iteration_and_any_limit_lets_all_end() {
    let mut others = 0;
    for seed in 0..1_000 {
        let mut any = dice(seed + 1);
        let asked: Vec<Asked> = (0..3 + any(8))
            .map(|_| ask(1 + any(20) as u32, 1 + any(24) as u32))
            .collect();
        let pages = [11, 13, 16][any(3) as usize];
        let did = |tokens: Option<u64>| {
            let (_, run) = within(Run::new(pages, &asked), tokens);
            assert_eq!(run.unserved(), 0, "seed {seed}, {tokens:?}");
            for (i, a) in (0..).zip(&asked) {
                assert_eq!(
                    run.s.read(nth(i)),
                    whole(a.outputs),
                    "seed {seed}, {tokens:?}, request {i}"
                );
            }
            let did = run.s.lock().did.clone();
            did
        };
        let today = did(None);
        assert_eq!(did(Some(u64::from(pages * PAGE))), today, "seed {seed}");
        others += usize::from(did(Some(u64::from(PAGE) * any(pages.into()))) != today);
    }
    assert!(others > 100, "{others} of 1,000 runs differ within a limit");
}

/// **A batch that a request slot does not accept is counted, though the engine was not asked.** A
/// batch that was made ahead is put off and picked anew: a request in it may have ended during the
/// wait, and no token is lost. For one that was picked for the current slots, the slot and the
/// scheduler disagree: the batch counts as refused, that request is ended, and the others go on.
#[test]
fn a_batch_that_a_request_slot_does_not_take_is_counted() {
    for (iterations, ended, count) in [(3, 0, "records_put_off"), (0, 1, "records_refused")] {
        let mut run = Run::new(40, &[ask(5, 12), ask(4, 12)]);
        (0..iterations).for_each(|_| run.schedule());
        run.s.lock().not_ready = 1;
        run.finish();
        let line = crate::counts::line(
            &Scheduler::<Fake>::counts(&run.t).expect("it counts").list(),
            "",
        );
        assert!(
            line.contains(&format!(" {count}[RowNotReady]=1 ")),
            "after {iterations} iterations: {line}"
        );
        assert_eq!(
            line.matches("RowNotReady").count(),
            1,
            "after {iterations} iterations: {line}"
        );
        assert_eq!(
            (run.unserved(), run.s.read(nth(1))),
            (ended, whole(12)),
            "after {iterations} iterations"
        );
        assert_eq!(
            run.s.read(nth(0)) == whole(12),
            ended == 0,
            "after {iterations} iterations"
        );
    }
}

/// **A client that leaves after the loop's check is in no further batch, and costs the others
/// nothing**: right before the iteration; while the batch is submitted, which the session then
/// refuses; and while the host waits, with the request's part in flight. The others get all their
/// tokens, and every page is freed.
#[test]
fn a_client_that_leaves_in_the_middle_of_an_iteration_costs_nobody_anything() {
    for (how, at) in (0..3).flat_map(|how| (1..7).map(move |at| (how, at))) {
        let mut run = Run::new(40, &[ask(5, 12), ask(9, 12), ask(4, 12)]);
        let q = nth(1);
        for _ in 0..at {
            run.schedule();
        }
        match how {
            0 => drop(
                run.schedule_with(|s| s.leave(q))
                    .expect("the session goes on"),
            ),
            1 => run.s.lock().leaves_in_submit = Some(q),
            _ => run.s.lock().leaves_in_wait = Some(q),
        }
        let before = run.sent().len();
        run.finish();
        let case = format!("way {how}, behind iteration {at}");
        assert_eq!(
            (run.s.read(nth(0)), run.s.read(nth(2))),
            (whole(12), whole(12)),
            "{case}"
        );
        let (tokens, end) = run.s.read(q);
        assert!(
            tokens.len() < 12 && end == Some(EndWire::Cancelled),
            "{case}: {tokens:?} {end:?}"
        );
        assert!(
            run.sent()[before..].iter().skip(2).all(|n| *n < 3),
            "{case}: it still has a part: {:?}",
            run.sent()
        );
        // The batch that is ready goes without another check for clients that left, so the session
        // refuses it, once.
        assert!(run.refusals() <= 1, "{case}: {} refused", run.refusals());
        assert_eq!((run.unserved(), run.t.went().undelivered), (0, 0), "{case}");
    }
}

/// **Clients that do not read cause no refused batch and take no more pages**, for however long:
/// each request is paused with what it has, and the client that reads gets all its tokens.
#[test]
fn clients_that_read_nothing_cost_no_batch_and_no_page() {
    let slow = Asked {
        unread: 1,
        ..ask(4, 30)
    };
    let mut run = Run::new(40, &[slow, ask(4, 6), slow, slow]);
    for _ in 0..60 {
        run.schedule();
    }
    assert_eq!(run.s.read(nth(1)), whole(6));
    let (free, batches) = (run.free(), run.batches());
    for _ in 0..60 {
        run.schedule();
    }
    assert_eq!(
        (run.free(), run.batches(), run.refusals()),
        (free, batches, 0),
        "an iteration for nothing"
    );
    assert!(free[0] >= 34, "at most two pages each: {free:?}");
    // Then they read, and go on.
    let mut heard = [0, 2, 3].map(|i| (nth(i), vec![], None));
    for _ in 0..200 {
        run.schedule();
        for (q, tokens, end) in &mut heard {
            let (w, e) = run.s.read(*q);
            tokens.extend(w);
            *end = end.or(e);
        }
    }
    assert!(heard
        .into_iter()
        .all(|(_, tokens, end)| (tokens, end) == whole(30)));
}

/// **A batch that goes without a request is counted, with the reason.** The request whose client
/// does not read is left out, and the other one gets all its tokens.
#[test]
fn a_batch_that_goes_without_a_request_is_counted() {
    let mut run = Run::new(
        40,
        &[
            Asked {
                unread: 1,
                ..ask(4, 30)
            },
            ask(4, 20),
        ],
    );
    (0..60).for_each(|_| run.schedule());
    assert_eq!(run.s.read(nth(1)), whole(20));
    let without = run.sent().iter().filter(|n| **n == 1).count() as u64;
    let counts = Scheduler::<Fake>::counts(&run.t).expect("it counts").list();
    let left_out = counts
        .iter()
        .find(|c| c.name == "records_put_off" && c.why.as_deref() == Some("ClientsFull"));
    let left_out = left_out.expect("some were counted").value;
    assert!(
        without >= 10 && left_out >= without,
        "{left_out} counted, and {without} batches went without it"
    );
}

/// When a call stops the session, the iteration ends with the name of that call.
#[test]
fn a_stop_names_the_call() {
    let mut run = Run::new(40, &[ask(9, 4)]);
    run.s.lock().stops_at = Some(3);
    let why = (0..20).find_map(|_| run.schedule_with(|_| ()).err());
    assert!(
        why.as_deref().is_some_and(|w| w.starts_with("a batch")),
        "{why:?}"
    );
    assert!(
        run.s.is_live(req(nth(0))),
        "the loop ends the streams, not the scheduler"
    );
}

/// What was sent and delivered, in order: `true` is a batch.
fn order(run: &Run) -> Vec<bool> {
    let of = |d: &Did| match d {
        Did::Sent(_) => Some(true),
        Did::Delivered => Some(false),
        _ => None,
    };
    run.s.lock().did.iter().filter_map(of).collect()
}

/// **The tokens of a batch are delivered after the next one is sent**, and those of the last
/// batch at once. So the devices never wait for a client.
#[test]
fn tokens_are_handed_out_behind_the_next_batch() {
    let mut run = Run::new(40, &[ask(4, 4)]);
    run.finish();
    assert_eq!(
        order(&run),
        [true, true, false, true, false, true, false, false]
    );
    assert_eq!(run.s.read(nth(0)), whole(4));
}

/// Notes at each wake-up how many batches had been sent.
struct Sleeper(Fake, Mutex<Vec<u64>>);

impl Wake for Sleeper {
    fn wake(self: Arc<Self>) {
        let sent = self.0.lock().batches();
        self.1.lock().expect("no panic held it").push(sent);
    }
}

/// **A client is woken once the next batch is sent.** If there is no next batch, it is still
/// woken: after its last token, and when the client beside it has no room.
#[test]
fn a_client_is_woken_behind_the_next_batch() {
    for (a, b) in [
        (ask(4, 3), ask(4, 9)),
        (ask(4, 3), ask(4, 1)),
        (
            ask(4, 3),
            Asked {
                unread: 1,
                ..ask(4, 9)
            },
        ),
    ] {
        let mut run = Run::new(40, &[a, b]);
        let sleeper = Arc::new(Sleeper(run.s.clone(), Mutex::default()));
        let (mut heard, mut wakes) = (0, 0);
        for iteration in 0..2 * a.outputs + 4 {
            run.schedule();
            let woken = std::mem::take(&mut *sleeper.1.lock().expect("no panic held it"));
            let sent = run.s.lock().batches();
            assert!(
                woken.iter().all(|at| *at == sent),
                "iteration {iteration}: woken before batch {sent} went: {woken:?}"
            );
            wakes += woken.len() as u32;
            let tokens = run.s.read(nth(0)).0.len() as u32;
            assert!(
                tokens == 0 || iteration == 0 || !woken.is_empty(),
                "iteration {iteration}: {tokens} tokens and nobody was woken"
            );
            heard += tokens;
            run.clients
                .put(WaitingClient(1), Waker::from(Arc::clone(&sleeper)));
            run.s.sleep(nth(0), WaitingClient(1));
        }
        assert!(
            heard == a.outputs && wakes >= heard - 1,
            "{heard} tokens, woken {wakes} times"
        );
    }
}

/// **While requests only decode, the next batch is sent in the same iteration that waited for the
/// one before.** A request that comes during a wait is in one of the next three batches, and every
/// client gets all its tokens.
#[test]
fn the_batch_that_is_ready_goes_at_once_and_a_newcomer_in_the_one_behind() {
    let mut run = Run::new(60, &[ask(5, 20)]);
    for _ in 0..6 {
        run.schedule();
    }
    let ready = run.t.went().ready;
    assert!(
        ready >= 3,
        "each of these iterations waits and sends: {:?}",
        run.t.went()
    );
    let told = AnswerSlot::default();
    run.s.lock().asks_in_wait = Some((ask(4, 3), Arc::clone(&told)));
    let sent = run.sent().len();
    run.schedule();
    assert!(
        told.lock().expect("no panic held it").is_none(),
        "he is in the queue"
    );
    for _ in 0..4 {
        run.schedule();
    }
    let behind = run.sent()[sent..].to_vec();
    assert!(
        behind.iter().position(|n| *n == 2).is_some_and(|i| i <= 2),
        "both are in one of the next batches: {behind:?}"
    );
    run.finish();
    let q = told
        .lock()
        .expect("no panic held it")
        .expect("an answer")
        .expect("let in");
    assert_eq!(
        (run.s.read(q), run.s.read(nth(0)), run.refusals()),
        (whole(3), whole(20), 0)
    );
    let went = run.t.went();
    assert!(
        went.batches_delayed_by_allocation * 4 <= went.batches,
        "pages are taken while a batch runs: {went:?}"
    );
}

/// **A part that ran for nothing is logged, and nothing else is.** A stop token is known only after
/// the next batch was launched, so one more part of its request runs. If a token is a fault, the
/// batch that was ready is not sent, and an end by length is known in advance.
#[test]
fn a_step_behind_a_stop_token_runs_for_nothing_and_is_written_down() {
    let lines = Arc::new(Mutex::new(vec![]));
    let to = Arc::clone(&lines);
    let log = RecordLog::new(
        |_| [0; 32],
        Box::new(move |l| to.lock().expect("no panic").push(l.to_string())),
    );
    let asked = [
        Asked {
            stop_at: Some(2),
            ..ask(5, 9)
        },
        Asked {
            fault_at: Some(3),
            ..ask(6, 9)
        },
        ask(4, 9),
    ];
    let run = Run::new(40, &asked);
    let mut run = Run {
        t: run.t.with_record_log(log),
        ..run
    };
    run.finish();
    assert_eq!(
        (run.s.read(nth(0)), run.s.read(nth(2))),
        (whole(3), whole(9))
    );
    let lines = lines.lock().expect("no panic");
    let dropped: Vec<_> = lines.iter().filter(|l| l.starts_with("DROP")).collect();
    // The batch of the prompt gives the first token, so the third one comes with batch 3.
    assert_eq!(dropped, [&format!("DROP 4 {}", nth(0))], "{lines:?}");
}

/// **A preemption is logged with the last batch that the request had a part in**, and the request
/// then begins again at its first token. Here two requests need nine pages each, in a pool of ten.
#[test]
fn who_gives_way_is_written_down() {
    let lines = Arc::new(Mutex::new(vec![]));
    let to = Arc::clone(&lines);
    let log = RecordLog::new(
        |_| [0; 32],
        Box::new(move |l| to.lock().expect("no panic").push(l.to_string())),
    );
    let run = Run::new(10, &[ask(5, 30), ask(5, 30)]);
    let mut run = Run {
        t: run.t.with_record_log(log),
        ..run
    };
    run.finish();
    assert_eq!([0, 1].map(|i| run.s.read(nth(i))), [30, 30].map(whole));
    let lines = lines.lock().expect("no panic");
    let its = |l: &&String| l.starts_with("REC ") && l.contains(&format!(" {}:", nth(1)));
    let at = lines
        .iter()
        .position(|l| l.starts_with("ASIDE "))
        .expect("one gives way");
    let last = lines[..at]
        .iter()
        .rev()
        .find(its)
        .and_then(|l| l.split(' ').nth(1))
        .expect("it had a part");
    assert_eq!(lines[at], format!("ASIDE {last} {}", nth(1)), "{lines:?}");
    let next = lines[at..].iter().find(its).expect("it comes back");
    assert!(next.contains(&format!(" {}:0:", nth(1))), "{next}");
}

/// **A request that ends by length does not delay the others**: the loop reports it an iteration
/// later, and the next batch is ready all the same. Four requests end one after the other, and
/// every batch but the first goes right after the one before.
#[test]
fn one_that_ends_leaves_the_next_batches_ready() {
    let mut run = Run::new(40, &[ask(4, 20), ask(4, 4), ask(4, 9), ask(4, 14)]);
    run.finish();
    assert_eq!(
        [0, 1, 2, 3].map(|i| run.s.read(nth(i))),
        [20, 4, 9, 14].map(whole)
    );
    let went = run.t.went();
    assert_eq!((went.batches, went.ready), (20, 19), "{went:?}");
}

/// **A waiting request gets a slot soon after another request ends**, both where the pool has room
/// and where it waits for the pages of the one that ended.
#[test]
fn a_waiting_request_is_in_the_next_batch() {
    for pages in [40, 10] {
        let mut run = Run::new(
            pages,
            &[ask(4, 2), ask(4, 9), ask(4, 9), ask(4, 9), ask(8, 9)],
        );
        run.finish();
        let sent = run.sent();
        // The first request ends with the second batch, and one of the three batches after it has
        // four requests again.
        if pages == 40 {
            assert!(sent[..2] == [4, 4] && sent[2..5].contains(&4), "{sent:?}");
        }
        assert_eq!(
            (run.s.read(nth(0)), run.s.read(nth(4)), run.unserved()),
            (whole(2), whole(9), 0),
            "{pages} pages"
        );
    }
}

/// **A token that comes after the end of its request is no loss**: a stop token and a fault each
/// end a request, no request counts as unserved, and no token counts as undelivered. The fault is
/// counted.
#[test]
fn a_request_that_ends_early_is_no_loss() {
    let asked = [
        Asked {
            stop_at: Some(2),
            ..ask(5, 9)
        },
        Asked {
            fault_at: Some(3),
            ..ask(6, 9)
        },
        ask(4, 9),
    ];
    let mut run = Run::new(40, &asked);
    run.finish();
    assert_eq!(run.s.read(nth(0)), whole(3));
    assert_eq!(run.s.read(nth(1)), ((0..3).collect(), Some(EndWire::Fault)));
    assert_eq!(
        (run.s.read(nth(2)), run.unserved(), run.t.went().undelivered),
        (whole(9), 0, 0)
    );
    // The server reports the fault, once, and no other end.
    assert_eq!(run.t.went().faulted, 1);
}

/// **If prompts go in pieces of one token, plans with one step for each request serve every
/// prompt.** Only a plan that takes silent steps takes a prompt, so without one the start is
/// refused.
#[test]
fn plans_of_one_step_a_request_take_prompts_token_by_token() {
    let of = |picks| {
        [(1, 1), (2, 2), (4, 4)]
            .map(|(requests, steps)| {
                Some(PlanLimits {
                    max_requests: requests,
                    max_steps: steps,
                    takes_silent_steps: picks,
                    max_proposed_tokens: 0,
                    takes_prompts: true,
                    takes_answers: true,
                })
            })
            .to_vec()
    };
    let token = Knobs {
        chunk: 1,
        grain: 1,
        ..knobs(40)
    };
    let why = BatchScheduler::<Fake>::new(of(false), token, 4)
        .err()
        .expect("no plan takes a prompt's first token");
    assert_eq!(
        why,
        "no class takes 1 input steps in a batch of more than 0 requests"
    );
    let asked = [
        ask(1, 3),
        ask(9, 5),
        ask(16, 1),
        ask(23, 4),
        ask(4, 7),
        ask(30, 6),
    ];
    let mut run = Run::with(of(true), token, &asked);
    run.finish();
    for (i, a) in (0..).zip(&asked) {
        assert_eq!(run.s.read(nth(i)), whole(a.outputs), "request {i}");
    }
    assert!(
        run.batches() >= 30 && run.refusals() == 0,
        "a prompt of 30 tokens takes as many batches"
    );
}

/// **When no request can run and nothing is in flight, the one that came first is ended** after
/// some iterations, and the next one is served. Here the pool loses its pages, and gets them back
/// later.
#[test]
fn with_no_page_anywhere_the_first_one_ends_and_the_server_goes_on() {
    let mut run = Run::new(40, &[]);
    // The scheduler reads the session's free pages when it starts.
    run.schedule();
    let pool = std::mem::take(&mut run.s.lock().free);
    [ask(9, 3), ask(4, 2)]
        .iter()
        .for_each(|a| drop(run.s.put(*a)));
    run.schedule();
    let mut iterations = 1;
    while run.s.is_live(req(nth(0))) {
        run.schedule();
        iterations += 1;
        assert!(iterations < 50, "it waits for ever");
    }
    assert!(iterations >= 3, "ended at once: {iterations}");
    run.s.lock().free = pool;
    run.finish();
    assert_eq!(run.s.read(nth(0)), (vec![], Some(EndWire::Unserved)));
    assert_eq!(
        run.unserved() + u64::from(run.s.read(nth(1)).1 == Some(EndWire::Done)),
        2,
        "each ended or served, and counted"
    );
}

/// **A step that does not fit its plan ends the one request that causes it, and no other.** The
/// session does not name the request: the batch is refused, each of its requests is sent alone,
/// and the one that is refused alone is ended, with the tokens that it had. The three others get
/// every token, whether the refusal comes in the prompt or later.
#[test]
fn a_step_that_does_not_meet_its_plan_ends_one_request() {
    for (from, had) in [(0, 0), (11, 3)] {
        let mut run = Run::new(40, &[ask(9, 6), ask(9, 6), ask(5, 4), ask(3, 8)]);
        run.s.lock().unmet = Some((nth(1), from));
        run.finish();
        let told = [0, 1, 2, 3].map(|i| run.s.read(nth(i)));
        assert_eq!(
            [&told[0], &told[2], &told[3]],
            [&whole(6), &whole(4), &whole(8)],
            "from {from}"
        );
        let (tokens, end) = &told[1];
        assert_eq!(
            (*end, run.unserved()),
            (Some(EndWire::Unserved), 1),
            "from {from}"
        );
        assert!(
            tokens.iter().copied().eq(0..tokens.len() as u32) && tokens.len() <= had,
            "from {from}: {tokens:?}"
        );
        assert!(
            run.s
                .lock()
                .whys
                .iter()
                .all(|w| *w == CallRefusalWire::BadBinding),
            "{:?}",
            run.s.lock().whys
        );
    }
}

/// The iteration in which each of the `n` requests got its first token. Checks that each got its
/// whole answer of `tokens` tokens.
fn first_tokens(run: &mut Run, n: usize, tokens: u32) -> Vec<u32> {
    let (mut first, mut heard) = (vec![0; n], vec![vec![]; n]);
    for iteration in 1..200 {
        run.schedule();
        for (i, (first, heard)) in (0..).zip(first.iter_mut().zip(&mut heard)) {
            heard.extend(run.s.read(nth(i)).0);
            if *first == 0 && !heard.is_empty() {
                *first = iteration;
            }
        }
        if run.s.idle() && run.s.lock().is_drained() {
            assert_eq!(heard, vec![(0..tokens).collect::<Vec<_>>(); n]);
            return first;
        }
    }
    panic!("somebody is left: {first:?}, {heard:?}");
}

/// **Where short prompts may pass, a short prompt after a long one gets its first token before that
/// one**, and the long prompts keep their order. Control: in the order of arrival it waits until
/// the long prompt is done.
#[test]
fn a_short_question_does_not_wait_for_a_long_prompt() {
    let asked = [ask(200, 3), ask(6, 3), ask(180, 3), ask(7, 3)];
    let firsts = |short_pass| {
        let mut run = Run::with(
            plans(),
            Knobs {
                chunk: 32,
                places: 240,
                ..knobs(240)
            },
            &asked,
        );
        if short_pass {
            run.t = run.t.with_policy(Box::new(ShortPass));
        }
        first_tokens(&mut run, asked.len(), 3)
    };
    let plain = firsts(false);
    assert!(
        plain.is_sorted() && plain[0] > 5,
        "the order of coming: {plain:?}"
    );
    let f = firsts(true);
    assert!(
        f[1] <= 3 && f[3] <= 3 && f[0] < f[2] && f[0] <= plain[0] + 1,
        "{f:?}, and in the order of coming {plain:?}"
    );
}

/// **Where short prompts may pass, every request still gets its whole answer**, whatever comes,
/// also in a pool that cannot give all of them slots: prompts that are begun side by side hold no
/// page that one of them waits for.
#[test]
fn everybody_ends_where_short_prompts_pass() {
    for seed in 1..400 {
        let mut roll = dice(seed);
        let asked: Vec<_> = (0..12)
            .map(|_| {
                ask(
                    1 + if roll(2) == 0 { roll(60) } else { roll(9) } as u32,
                    1 + roll(8) as u32,
                )
            })
            .collect();
        let k = Knobs {
            chunk: 32,
            places: 72,
            ..knobs(18 + roll(40) as u32)
        };
        let mut run = Run::with(plans(), k, &asked);
        run.t = run.t.with_policy(Box::new(ShortPass));
        run.finish();
        for (i, a) in (0u64..).zip(&asked) {
            assert_eq!(
                run.s.read(nth(i)),
                whole(a.outputs),
                "seed {seed}, request {i}"
            );
        }
        assert_eq!((run.unserved(), run.refusals()), (0, 0), "seed {seed}");
    }
}

/// **A model that keeps no pages is served**: the session lists no store and says honestly that a
/// request got none, and how far a request may run is this scheduler's own count.
#[test]
fn a_model_without_pages_is_served() {
    let mut run = Run::new(40, &[ask(20, 6), ask(3, 9)]);
    run.s.lock().no_stores = true;
    let free = run.free();
    run.finish();
    assert_eq!([0, 1].map(|i| run.s.read(nth(i))), [6, 9].map(whole));
    assert_eq!((run.unserved(), run.free()), (0, free));
}

/// **A session whose request slots have no pages in a store that it lists is refused at the
/// start**, before any request is served.
#[test]
fn a_session_without_pages_in_its_stores_is_refused_at_the_start() {
    let mut run = Run::new(40, &[ask(20, 6)]);
    run.s.lock().no_pages_in_stores = true;
    let why = run.schedule_with(|_| ()).expect_err("it is refused");
    assert!(why.contains("no pages in a store that it lists"), "{why}");
    assert_eq!(run.batches(), 0);
}

/// **A step is back when its batch is, and not when it brings a token.** A session whose outputs
/// are no tokens, as the blocks of a model that fills them over a few rounds, gets the very batches
/// of one whose outputs are: with prompts in one piece and in several, and with requests that wait
/// for a slot. The counters have the same numbers for both.
#[test]
fn a_step_whose_output_is_no_token_is_back_all_the_same() {
    let ran = |no_tokens: bool| {
        let asked = [
            ask(4, 4),
            ask(20, 3),
            ask(9, 6),
            ask(1, 1),
            ask(3, 5),
            ask(8, 2),
        ];
        let mut run = Run::new(40, &asked);
        run.s.lock().outputs_are_no_tokens = no_tokens;
        run.finish();
        let counts = Scheduler::<Fake>::counts(&run.t).expect("it counts");
        let sums: Vec<_> = counts
            .step_sums
            .now()
            .into_iter()
            .map(|(size, [batches, _, prompt, answers])| {
                (size.to_owned(), batches, prompt, answers)
            })
            .collect();
        let did = run.s.lock().did.clone();
        (did, sums, run.unserved())
    };
    let (tokens, blocks) = (ran(false), ran(true));
    assert_eq!(tokens.2, 0, "every request is served");
    assert!(tokens.1.iter().any(|s| s.3 > 0), "{:?}", tokens.1);
    assert_eq!(blocks, tokens);
}

/// **A model with one plan for prompts and one for what comes behind them, several requests in a
/// batch.** No batch has both kinds, every request is served, and requests share the batches behind
/// their prompts: six requests, four slots.
#[test]
fn plans_of_two_kinds_serve_several_requests_a_batch() {
    let of = |max_steps, prompts| {
        Some(PlanLimits {
            max_requests: 4,
            max_steps,
            takes_silent_steps: prompts,
            max_proposed_tokens: 0,
            takes_prompts: prompts,
            takes_answers: !prompts,
        })
    };
    let asked = [
        ask(4, 4),
        ask(20, 3),
        ask(9, 6),
        ask(1, 1),
        ask(3, 5),
        ask(8, 2),
    ];
    let mut run = Run::with(vec![None, of(4, false), of(32, true)], knobs(40), &asked);
    run.s.lock().outputs_are_no_tokens = true;
    run.finish();
    assert_eq!((run.unserved(), run.refusals()), (0, 0));
    let w = run.s.lock();
    let kinds: Vec<(bool, usize)> = w
        .sent_batches
        .iter()
        .map(|b| {
            assert!(b.iter().all(|r| r.prefill == b[0].prefill), "{b:?}");
            (b[0].prefill, b.len())
        })
        .collect();
    assert!(kinds.contains(&(false, 4)), "four share one: {kinds:?}");
    assert!(
        kinds.iter().any(|(prompts, n)| *prompts && *n > 1),
        "{kinds:?}"
    );
    drop(w);
    for (i, a) in asked.iter().enumerate() {
        assert_eq!(run.s.read(nth(i as u64)), whole(a.outputs), "request {i}");
    }
}
