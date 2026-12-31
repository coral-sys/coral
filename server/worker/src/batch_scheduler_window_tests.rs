//! Sliding-window stores in the batch scheduler, over a session that computes nothing
//! ([`crate::fake::batch_session`]) and takes a request's old pages back once no step reads them:
//! how many pages are held, who gets a request slot, and that a pool of exactly the pages that
//! admission counts on is enough.
use crate::fake::{Asked, Fake, PAGE};
use crate::batch_scheduler_tests::{ask, knobs, nth, whole, Run};
use crate::{Drafter, DraftOutput, Scheduler, DraftBatch, BatchScheduler};
use coral_server_scheduling_policy::{Knobs, WindowPoolSizing, Window};
use coral_runtime_requests::{BatchIndex, EndWire, PassWire, PlanLimits};
use std::sync::atomic::Ordering;
use std::sync::{Arc, MutexGuard};

/// The most steps of a batch of these plans.
const STEPS: u32 = 32;
/// The request slots of [`Run`].
const REQUEST_SLOTS: u32 = 4;
/// The most places of a request.
const PLACES: u32 = 240;
/// The pages of the store that keeps every page of a request: enough for all request slots.
const WHOLE: u32 = REQUEST_SLOTS * PLACES / PAGE;

/// The pool and the page list that `request_slots` request slots need with a window of `steps`
/// steps.
fn sized(steps: u32, request_slots: u32) -> Window {
    Window::sized(
        steps,
        PAGE,
        WindowPoolSizing {
            request_slots,
            places: PLACES,
            ahead: 1,
            steps: STEPS,
            kept: 0,
        },
    )
}

/// Plans of one request, of four with a step each, and of four with 32 steps.
fn plans() -> Vec<Option<PlanLimits>> {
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
    vec![None, of(1, 1), of(4, 4), of(4, STEPS.into())]
}

fn told(window: Window) -> Knobs {
    Knobs {
        places: PLACES,
        window: Some(window),
        ..knobs(WHOLE)
    }
}

/// A run whose second store has that window and exactly its pages. The first store has room for
/// all.
fn run(window: Window, asked: &[Asked]) -> Run {
    run_by(told(window), window, asked)
}

fn run_by(knobs: Knobs, window: Window, asked: &[Asked]) -> Run {
    let mut run = Run::with(plans(), knobs, asked);
    run.s = run.s.with_pools([WHOLE, window.pages]);
    let mut w = run.s.lock();
    (w.windows, w.width, w.limit) = (
        [None, Some(window.steps)],
        window.max_listed_pages,
        Some(PLACES.into()),
    );
    drop(w);
    run
}

/// Runs the scheduler until every request is served, and returns the most pages that were held in
/// the sliding-window store. `Err`: after an iteration it held more than the request slots cost
/// with this `window`, plus once the pages for the prompt tokens of a batch.
fn counted(run: &mut Run, window: Window, asked: &[Asked]) -> Result<u32, String> {
    let mut most = 0;
    for _ in 0..2_000 {
        run.schedule();
        let taken = run.s.lock().taken()[1];
        let active_requests = run
            .served
            .iter()
            .filter_map(|q| asked.get((q.number as usize - 1) / 2));
        let mut costs: Vec<u32> = active_requests
            .map(|a| window.costs(a.tokens + a.outputs - 1, 1))
            .collect();
        // Not every request that is served has a request slot: those that have one cost at most
        // this much.
        costs.sort_unstable();
        let request_slots: u32 = costs.iter().rev().take(REQUEST_SLOTS as usize).sum();
        if taken > request_slots + window.apart(STEPS) {
            return Err(format!(
                "{taken} pages are held, and the request slots cost {request_slots}"
            ));
        }
        most = most.max(taken);
        if run.s.idle() && run.s.lock().is_drained() {
            return Ok(most);
        }
    }
    Err("requests are left after 2,000 iterations".into())
}

/// Each request got its tokens and its end, and none was refused or ended unserved.
fn all_well(run: &Run, asked: &[Asked], what: &str) {
    for (i, a) in (0..).zip(asked) {
        assert_eq!(
            run.s.read(nth(i)),
            whole(a.outputs),
            "{what}: request {i}, {a:?}"
        );
    }
    assert_eq!(
        (run.refusals(), run.unserved(), run.s.lock().taken()),
        (0, 0, [0, 0]),
        "{what}"
    );
}

fn mixed() -> [Asked; 8] {
    [
        ask(50, 20),
        ask(9, 80),
        ask(100, 7),
        ask(33, 33),
        ask(1, 50),
        ask(120, 100),
        ask(64, 1),
        ask(5, 2),
    ]
}

/// **Prompts of several windows, and then many tokens, are served without a refusal**, in a pool of
/// exactly the pages that admission counts on: alone, beside others, and with more requests than
/// slots. Prompts go in by pieces across the window's edge, shorter and longer than the window.
#[test]
fn prompts_of_several_windows_are_served_without_a_refusal() {
    let sets: [&[Asked]; 3] = [
        &[ask(77, 60)],
        &[ask(77, 60), ask(3, 90), ask(40, 41), ask(61, 5)],
        &mixed(),
    ];
    for steps in [1, 3, 4, 10, 16, 21] {
        for asked in sets {
            let (window, what) = (
                sized(steps, REQUEST_SLOTS),
                format!("window {steps}, {} requests", asked.len()),
            );
            let mut run = run(window, asked);
            let most =
                counted(&mut run, window, asked).unwrap_or_else(|why| panic!("{what}: {why}"));
            all_well(&run, asked, &what);
            assert!(
                most > 0 && run.t.went().request_slots == asked.len().min(REQUEST_SLOTS as usize),
                "{what}: {:?}",
                run.t.went()
            );
        }
    }
}

/// **The same pages are enough where short prompts pass long ones**: more prompts are begun side by
/// side, each with its window, and the pieces of one batch are together no longer than before.
#[test]
fn short_prompts_that_pass_need_no_page_more() {
    for steps in [1, 4, 10, 21] {
        let (asked, window, what) = (
            mixed(),
            sized(steps, REQUEST_SLOTS),
            format!("window {steps}"),
        );
        let mut run = run_by(
            Knobs {
                chunk: STEPS,
                ..told(window)
            },
            window,
            &asked,
        );
        run.t = run
            .t
            .with_policy(Box::new(crate::policies_for_tests::ShortPass));
        let most = counted(&mut run, window, &asked).unwrap_or_else(|why| panic!("{what}: {why}"));
        all_well(&run, &asked, &what);
        assert!(
            most > 0 && run.t.went().request_slots == REQUEST_SLOTS as usize,
            "{what}: {:?}",
            run.t.went()
        );
    }
}

/// **A full page list costs a request that is alone a batch made ahead, and nobody a refusal.**
/// While a piece of a long prompt runs, the next one's pages would follow the window and that
/// piece, and the list has places for the window and one piece. So if no other request is there,
/// the next batch is made only when the last one is judged; with places for two pieces it is ready
/// before. Beside another request, the next batch goes ahead with that one's piece: as many
/// batches are ready as with places for two, and it takes no more of them.
#[test]
fn a_full_list_costs_a_batch_made_ahead_and_no_refusal() {
    let went = |pieces: u32, asked: &[Asked]| {
        let one = sized(10, REQUEST_SLOTS);
        let window = Window {
            max_listed_pages: one.listed(pieces * STEPS),
            pages: one.pages + 2 * one.apart(STEPS) + REQUEST_SLOTS,
            ..one
        };
        let mut run = run_by(
            Knobs {
                chunk: STEPS,
                ..told(window)
            },
            window,
            asked,
        );
        run.finish();
        all_well(&run, asked, &format!("places for {pieces} pieces"));
        run.t.went()
    };
    let alone = [ask(120, 4)];
    let (one, two) = (went(1, &alone), went(2, &alone));
    assert!(
        one.batches == two.batches && one.ready < two.ready,
        "alone: {one:?} and {two:?}"
    );
    let beside = [ask(120, 4), ask(110, 4)];
    let (one, two) = (went(1, &beside), went(2, &beside));
    assert_eq!(
        (one.batches, one.ready),
        (two.batches, two.ready),
        "beside another: {one:?} and {two:?}"
    );
}

/// The control: counted by a shorter window than the session has, the same run holds too many
/// pages.
#[test]
fn a_request_that_keeps_more_than_its_window_is_over_the_count() {
    let asked = [ask(77, 60)];
    let window = sized(100, REQUEST_SLOTS);
    let why = counted(
        &mut run(window, &asked),
        Window { steps: 1, ..window },
        &asked,
    )
    .expect_err("the count is red");
    assert!(why.contains("pages are held"), "{why}");
}

/// **What an operator reads about it**: the pool, the most pages that were taken, and how many
/// pages left requests that went on.
#[test]
fn the_pages_of_a_window_are_counted() {
    let (asked, window) = (mixed(), sized(10, REQUEST_SLOTS));
    let mut run = run(window, &asked);
    let most = counted(&mut run, window, &asked).expect("served");
    all_well(&run, &asked, "counted");
    // The pages that leave with a request's last batch are not counted, since the request is over
    // then.
    let went = |behind: u32| {
        asked
            .iter()
            .map(|a| (a.tokens + a.outputs).saturating_sub(behind + 10) / PAGE)
            .sum::<u32>()
    };
    let c = Scheduler::<Fake>::counts(&run.t).expect("it counts");
    let [left, held, pool] = [&c.window_pages_freed, &c.window_pages_most, &c.window_pool]
        .map(|n| n.load(Ordering::Relaxed) as u32);
    assert!(
        (went(1 + STEPS)..=went(1)).contains(&left),
        "{left} went back, not {}",
        went(1)
    );
    assert_eq!(pool, window.pages);
    assert!(
        most > 0 && held > 0 && held <= pool,
        "{held} of {pool}, and an iteration left {most}"
    );
}

/// **A longer answer holds no more pages** of the sliding-window store.
#[test]
fn a_longer_answer_holds_no_more_pages() {
    let of = |outputs| {
        let asked = [ask(30, outputs)];
        counted(
            &mut run(sized(10, REQUEST_SLOTS), &asked),
            sized(10, REQUEST_SLOTS),
            &asked,
        )
        .expect("served")
    };
    assert_eq!(of(40), of(200));
}

/// **A request gets a slot only while the pool of the sliding-window store has room for it**: with
/// pages for two request slots, two requests have one at once, however many come, and the others
/// are served after them.
#[test]
fn no_more_run_than_the_window_has_pages_for() {
    for request_slots in 1..=REQUEST_SLOTS {
        let asked = [ask(40, 60); 6];
        let mut run = run(sized(10, request_slots), &asked);
        run.finish();
        all_well(&run, &asked, "few request slots");
        assert_eq!(run.t.went().request_slots, request_slots as usize);
    }
}

/// **When a client leaves, all its pages come back**, whatever had left the window before, and the
/// other client gets its tokens.
#[test]
fn a_client_that_leaves_gives_everything_back() {
    for iterations in 1..12 {
        let mut run = run(sized(10, REQUEST_SLOTS), &[ask(100, 30), ask(20, 40)]);
        for _ in 0..iterations {
            run.schedule();
        }
        run.s.leave(nth(0));
        run.finish();
        assert_eq!(
            (run.s.read(nth(1)), run.s.lock().taken()),
            (whole(40), [0, 0]),
            "behind {iterations} iterations"
        );
        assert_eq!(
            run.s.read(nth(0)).1,
            Some(EndWire::Cancelled),
            "behind {iterations} iterations"
        );
    }
}

/// Whether the scheduler opens a session with these windows, if it was told of `window`. `drafts`:
/// with a drafter.
fn opens(windows: [Option<u32>; 2], window: Option<Window>, drafts: bool) -> Result<(), String> {
    let s = Fake::new(WHOLE);
    let pages = window.map_or(WHOLE, |w| w.pages);
    let mut s = s.with_pools([if windows[0].is_some() { pages } else { WHOLE }, pages]);
    (s.lock().windows, s.lock().width) = (windows, window.map_or(0, |w| w.max_listed_pages));
    let scheduler = BatchScheduler::<Fake>::new(
        plans(),
        Knobs {
            places: PLACES,
            window,
            steps_per_batch: 4,
            ..knobs(WHOLE)
        },
        4,
    )?;
    let scheduler = if drafts {
        scheduler.drafting(Arc::new(NoPass), false)?
    } else {
        scheduler
    };
    scheduler.opened(&mut s).map(drop)
}

/// Proposes no draft tokens.
struct NoPass;

impl Drafter for NoPass {
    fn prepare_draft_pass(
        &self,
        _: u32,
        _: &DraftBatch,
    ) -> Result<Option<MutexGuard<'_, PassWire>>, String> {
        Ok(None)
    }

    fn read_draft_outputs(
        &self,
        _: u32,
        _: &DraftBatch,
        _: &[u8],
        _: &mut dyn FnMut(BatchIndex, DraftOutput),
    ) {
    }
}

/// **What cannot be served is refused at the start**, with its reason: a pool too small for one
/// request, a list too short for a batch, a window that the scheduler was not told of or that
/// differs, no store that keeps every page, and more than one batch in flight. Speculative
/// decoding is served.
#[test]
fn what_a_window_cannot_do_is_refused_at_the_start() {
    let one = Window::sized(
        10,
        PAGE,
        WindowPoolSizing {
            request_slots: 1,
            places: PLACES,
            ahead: 4,
            steps: STEPS,
            kept: 0,
        },
    );
    let second_windowed = [None, Some(10)];
    assert_eq!(opens(second_windowed, Some(one), false), Ok(()));
    let no = |windows, window, drafts| opens(windows, window, drafts).expect_err("it is refused");
    assert!(no(
        second_windowed,
        Some(Window {
            pages: one.pages - 1,
            ..one
        }),
        false
    )
    .contains("the pool has"));
    let narrow = Window {
        max_listed_pages: one.listed(8).min(one.max_listed_pages) - 1,
        ..one
    };
    assert!(no(second_windowed, Some(narrow), false).contains("a request may list"));
    assert!(no(second_windowed, None, false).contains("this loop was told of None"));
    assert!(no([None, Some(11)], Some(one), false).contains("this loop was told of Some"));
    assert!(no([None, None], Some(one), false).contains("the session has None"));
    assert!(
        no([Some(10), Some(10)], Some(one), false).starts_with("every store is behind a window")
    );
    assert_eq!(
        opens(second_windowed, Some(one), true),
        Ok(()),
        "speculative decoding is served there"
    );
    // With room for two batches, so that nothing else refuses them.
    let roomy = Window::sized(
        10,
        PAGE,
        WindowPoolSizing {
            request_slots: 4,
            places: PLACES,
            ahead: 8,
            steps: STEPS,
            kept: 0,
        },
    );
    let two = Knobs {
        places: PLACES,
        window: Some(roomy),
        steps_per_batch: 4,
        token_from_gpu: true,
        depth: 2,
        ..knobs(WHOLE)
    };
    let why = BatchScheduler::<Fake>::new(plans(), two, 4)
        .err()
        .expect("it is refused");
    assert!(
        why.ends_with("one batch on its way beside a store behind a window"),
        "{why}"
    );
}
