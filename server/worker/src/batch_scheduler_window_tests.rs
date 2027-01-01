//! Sliding-window stores in the batch scheduler, over a session that computes nothing
//! ([`crate::fake::batch_session`]) and takes a request's old pages back once no step reads them:
//! how many pages are held, who gets a request slot, and that a pool of exactly the pages that
//! admission counts on is enough.
use crate::fake::{Asked, Fake, PAGE};
use crate::batch_scheduler_tests::{ask, knobs, nth, whole, Run};
use crate::{Drafter, DraftOutput, Scheduler, DraftBatch, BatchScheduler};
use coral_server_scheduling_policy::{Knobs, WindowPoolSizing, Window};
use coral_runtime_requests::{BatchIndex, EndWire, PassWire, PlanLimits};
use crate::RecordLog;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::record_pages::{read, RecordSizes, RecordTold};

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
    sized_for(steps, request_slots, 1)
}

/// The same with so many batches in flight.
fn sized_for(steps: u32, request_slots: u32, batches: u32) -> Window {
    Window::sized(
        steps,
        PAGE,
        WindowPoolSizing {
            request_slots,
            places: PLACES,
            ahead: batches,
            batches,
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

/// The same with so many batches in flight.
fn told_of(window: Window, batches: u32) -> Knobs {
    Knobs {
        depth: batches as usize,
        token_from_gpu: batches > 1,
        ..told(window)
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
    counted_for(run, window, asked, 1)
}

/// The same with so many batches in flight, and the pages that are set apart for them.
fn counted_for(
    run: &mut Run,
    window: Window,
    asked: &[Asked],
    batches: u32,
) -> Result<u32, String> {
    let mut most = 0;
    for _ in 0..2_000 {
        run.schedule();
        let taken = run.s.lock().taken()[1];
        let active_requests = run
            .served
            .iter()
            .filter_map(|q| asked.get((q.number as usize - 1) / 2));
        let mut costs: Vec<u32> = active_requests
            .map(|a| window.costs(a.tokens + a.outputs - 1, batches))
            .collect();
        // Not every request that is served has a request slot: those that have one cost at most
        // this much.
        costs.sort_unstable();
        let request_slots: u32 = costs.iter().rev().take(REQUEST_SLOTS as usize).sum();
        if taken > request_slots + window.apart(STEPS, batches) {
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
            pages: one.pages + 2 * one.apart(STEPS, 1) + REQUEST_SLOTS,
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

/// **With two batches in flight prompts of several windows are served as with one**, in a pool of
/// exactly the pages that admission counts on, and no page is given on while a batch in flight has
/// it in its list. Planted: a session that gives them on at once is seen.
#[test]
fn two_batches_in_flight_have_the_pages_that_admission_counts_on() {
    let mut early = 0;
    for steps in [1, 3, 4, 10, 16, 21, 32] {
        for asked in [&[ask(77, 60)][..], &mixed()] {
            for planted in [false, true] {
                let what = format!("window {steps}, {} requests, {planted}", asked.len());
                let window = sized_for(steps, REQUEST_SLOTS, 2);
                let mut run = run_by(
                    Knobs {
                        chunk: STEPS,
                        ..told_of(window, 2)
                    },
                    window,
                    asked,
                );
                run.s.lock().gives_on_early = planted;
                let most = counted_for(&mut run, window, asked, 2);
                all_well(&run, asked, &what);
                let given = run.s.lock().given_while_listed;
                if planted {
                    early += given;
                } else {
                    assert!(most.as_ref().is_ok_and(|n| *n > 0), "{what}: {most:?}");
                    assert_eq!(given, 0, "{what}");
                }
            }
        }
    }
    assert!(early > 0, "the planted fault is not seen");
}

/// How many batches of `asked` were sent and how many of them were ready before the oldest was
/// over, with two in flight, in Gemma 3's proportions: a window of 8 pages, a batch of 8 pages, and
/// a page list of `width` entries. `apart`: the pages for prompt tokens. `grain`: a prompt is cut
/// behind a multiple of so many tokens.
fn ahead(asked: &[Asked], width: u32, apart: u32, grain: u32) -> (u64, u64) {
    let count = sized_for(STEPS, REQUEST_SLOTS, 2);
    let window = Window {
        max_listed_pages: width,
        pages: count.pages - count.apart(STEPS, 2) + apart,
        ..count
    };
    let mut run = run_by(
        Knobs {
            chunk: STEPS,
            grain,
            ..told_of(window, 2)
        },
        window,
        asked,
    );
    run.finish();
    all_well(&run, asked, &format!("{width} entries, {apart} apart"));
    (run.t.went().batches, run.t.went().ready)
}

/// **The pages set apart are those that two batches and the one after them need**: with more the
/// same requests take as many batches. Planted: with those of one batch the prompts go in by
/// smaller pieces, and it takes more.
#[test]
fn the_pages_set_apart_let_every_batch_be_made_ahead() {
    let asked = [ask(120, 40), ask(110, 40), ask(100, 40), ask(90, 40)];
    let (one, count) = (
        sized(STEPS, 1).apart(STEPS, 1),
        sized(STEPS, 1).apart(STEPS, 2),
    );
    assert_eq!((one, count), (8, 24));
    let [few, enough, more] = [one, count, 4 * count].map(|n| ahead(&asked, 40, n, PAGE));
    println!("BATCHES {few:?} with {one}, {enough:?} with {count}, {more:?} with more");
    assert_eq!((enough.0, more.0), (54, 54));
    assert!(few.0 > enough.0, "{few:?} and {enough:?}");
}

/// How many batches of `asked` are made only once the oldest is over because a page list has 32
/// entries and not 40.
fn waits_for_a_list(asked: &[Asked], grain: u32) -> u64 {
    let [own, wide] = [32, 40].map(|width| ahead(asked, width, 96, grain));
    assert_eq!(own.0, wide.0, "as many batches");
    wide.1 - own.1
}

/// **A list of 32 entries is enough for a prompt that is cut at page ends**, alone or beside
/// others, with two batches in flight and a third made meanwhile: 8 pages of its window and three
/// full batches of 8 are 32.
#[test]
fn no_batch_waits_for_a_list_where_prompts_are_cut_at_page_ends() {
    let alone = [1, 2, 3, 4, 6].map(|n| waits_for_a_list(&[ask(n * STEPS, 4)], PAGE));
    assert_eq!(alone, [0; 5]);
    let writers = [ask(5, 60), ask(9, 60), ask(3, 60), ask(7, 60)];
    let short = [ask(30, 20), ask(60, 20), ask(50, 20), ask(64, 20)];
    assert_eq!(
        [&writers, &short].map(|asked| waits_for_a_list(asked, PAGE)),
        [0, 0]
    );
}

/// **Behind a cut inside a page a third full batch of one prompt lists 33 pages, and it is made
/// after the wait**; the words are those of one batch in flight.
///
/// The load makes it happen: another request takes a few rows of the first batch and is over, so
/// the long prompt ends inside its seventh page there, and then has every batch alone. Its first
/// three full batches still have less than a window before them; each later one waits. It is the
/// same wherever in the page the cut is: behind two of its four rows, and behind one or three,
/// where a prompt may be cut at every row.
#[test]
fn behind_a_cut_inside_a_page_a_full_batch_waits_for_its_list() {
    let window = sized(STEPS, 1);
    assert_eq!([1, 2, 3].map(|n| window.listed(n * STEPS)), [17, 25, 33]);
    let one = sized(STEPS, REQUEST_SLOTS);
    for (other, first, grain) in [(5, 26, 2), (7, 25, 1), (5, 27, 1)] {
        assert_eq!(first, (STEPS - other) / grain * grain);
        assert_ne!(first % PAGE, 0, "the cut is inside a page");
        let load = |full| [ask(other, 1), ask(first + full * STEPS, 4)];
        let waits = [3, 4, 5, 6].map(|full| waits_for_a_list(&load(full), grain));
        println!("MISSED behind {first} rows, by full batches 3 to 6: {waits:?}");
        assert_eq!(waits, [0, 1, 2, 3], "behind {first} rows");
        let asked = load(6);
        let mut run = run_by(
            Knobs {
                chunk: STEPS,
                grain,
                ..told(one)
            },
            one,
            &asked,
        );
        run.finish();
        all_well(&run, &asked, "one batch in flight");
    }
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
/// differs, and no store that keeps every page. Speculative decoding is served, and so are two
/// batches in flight.
#[test]
fn what_a_window_cannot_do_is_refused_at_the_start() {
    let one = Window::sized(
        10,
        PAGE,
        WindowPoolSizing {
            request_slots: 1,
            places: PLACES,
            ahead: 4,
            batches: 1,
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
    // With room for two batches.
    let roomy = Window::sized(
        10,
        PAGE,
        WindowPoolSizing {
            request_slots: 4,
            places: PLACES,
            ahead: 8,
            batches: 1,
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
    assert!(BatchScheduler::<Fake>::new(plans(), two, 4).is_ok());
}

/// The lines of the record log while `asked` are served with a window of `steps` steps and at most
/// `batches` batches in flight, and how many requests each batch had. `log`: whether there is one.
fn recorded(
    asked: &[Asked],
    (steps, batches): (u32, u32),
    log: bool,
    planted: bool,
) -> (Vec<String>, Vec<usize>) {
    let window = sized_for(steps, REQUEST_SLOTS, batches);
    let knobs = Knobs {
        chunk: STEPS,
        ..told_of(window, batches)
    };
    let run = run_by(knobs, window, asked);
    let lines = Arc::new(Mutex::new(vec![]));
    let to = Arc::clone(&lines);
    let line = Box::new(move |l: &str| to.lock().expect("no panic").push(l.to_string()));
    let t = if log {
        run.t.with_record_log(RecordLog::new(|_| [0; 32], line))
    } else {
        run.t
    };
    let mut run = Run {
        s: run.s.with_numbered_pages(),
        t,
        ..run
    };
    run.s.lock().gives_on_early = planted;
    run.finish();
    all_well(&run, asked, &format!("{batches} batches, {planted}"));
    let sent = run.s.lock().sent_batches.iter().map(Vec::len).collect();
    let lines = lines.lock().expect("no panic").clone();
    (lines, sent)
}

fn told_by(lines: &[String], steps: u32) -> RecordTold {
    let sizes = RecordSizes {
        page: PAGE,
        window: steps,
    };
    let told = read(lines.iter().map(String::as_str), sizes);
    told.unwrap_or_else(|e| panic!("{e}"))
}

/// **The record log says which pages behind the window each batch reads and writes, and in which
/// order batches ended and were sent**: by its lines alone a page goes from one request to another,
/// also while another batch is in flight, and never one that this batch reads. With one batch in
/// flight at most, no two overlap in it. Planted: a session that gives a page on one batch too
/// early is named with the page, both requests and both batches.
#[test]
fn the_record_log_says_who_has_each_page_behind_the_window() {
    let mut named = 0;
    for steps in [4, 10, 21] {
        for batches in [1, 2] {
            let (lines, _) = recorded(&mixed(), (steps, batches), true, false);
            let told = told_by(&lines, steps);
            let what = format!("window {steps}, {batches} batches: {told:?}");
            assert_eq!(told.faults, Vec::<String>::new(), "{what}");
            assert!(told.records[0] > 0, "{what}");
            assert_eq!(told.records[0], told.records[1], "{what}");
            assert_eq!(told.under_way, batches as usize, "{what}");
            assert!(told.left_a_window > 0, "{what}");
            assert_eq!(told.beside_another > 0, batches == 2, "{what}");
        }
        let (lines, _) = recorded(&mixed(), (steps, 2), true, true);
        let told = told_by(&lines, steps);
        let early = |f: &&String| f.contains(" writes page ") && f.contains(" is under way");
        assert_eq!(told.faults.iter().filter(early).count(), told.faults.len());
        named += told.faults.len();
    }
    assert!(named > 0, "the planted fault is not in the log");
}

/// **Without the log the same batches go.**
#[test]
fn the_record_log_changes_no_batch() {
    for batches in [1, 2] {
        let [(lines, with), (none, without)] =
            [true, false].map(|log| recorded(&mixed(), (10, batches), log, false));
        assert!(!lines.is_empty() && none.is_empty());
        assert_eq!(with, without, "{batches} batches in flight");
    }
}

/// **A log that hides something is refused by the reader**, each by its own sentence: a list
/// without its oldest page, a record without its pages, pages of another record, the end of a
/// record that is not the oldest, and lines that were lost.
#[test]
fn a_record_log_that_hides_a_page_is_seen() {
    let (steps, asked) = (10, mixed());
    let (lines, _) = recorded(&asked, (steps, 2), true, false);
    let sizes = RecordSizes {
        page: PAGE,
        window: steps,
    };
    let said = |lines: &[String]| match read(lines.iter().map(String::as_str), sizes) {
        Ok(told) => told.faults.join("; "),
        Err(why) => why,
    };
    assert_eq!(said(&lines), "");
    let first = |kind: &str| lines.iter().position(|l| l.starts_with(kind));
    let (win, back) = (
        first("WIN ").expect("pages"),
        first("BACK ").expect("an end"),
    );
    let changed = |at: usize, line: Option<String>| {
        let mut all = lines.clone();
        match line {
            Some(line) => all[at] = line,
            None => drop(all.remove(at)),
        }
        said(&all)
    };
    // A list may have a page more than its window sees, so not every one is too short then.
    let without_oldest = lines.iter().enumerate().filter_map(|(at, l)| {
        let (head, list) = l.strip_prefix("WIN ")?.rsplit_once(':')?;
        let (_, rest) = list.split_once(',')?;
        Some(changed(at, Some(format!("WIN {head}:{rest}"))))
    });
    let short = without_oldest.filter(|said| said.contains("which reads and writes"));
    assert!(
        short.count() > 0,
        "no list is too short without its oldest page"
    );
    let head = lines[win].rsplit_once(':').expect("a list").0;
    let none = changed(
        win,
        Some(head.rsplit_once(' ').expect("a request").0.into()),
    );
    assert!(none.contains("does not say the pages of request"), "{none}");
    let other = changed(win, Some(lines[win].replacen("WIN ", "WIN 9", 1)));
    assert!(other.contains("not behind their own"), "{other}");
    let late = changed(back, None);
    assert!(late.contains("not the oldest that is under way"), "{late}");
    let lost = changed(win, Some("LOST 1".into()));
    assert!(lost.contains("the log lost lines"), "{lost}");
}

/// **Behind draft tokens the reader does not guess where a request is in its text.** The log says
/// how many a batch took and not how many were accepted. Here pages have 16 positions. A request
/// with 62 positions takes two draft tokens, and both are rejected, so its next batch is still on
/// its fourth page. Without draft tokens the same list would be a page too short, and is refused.
#[test]
fn behind_draft_tokens_no_list_is_too_short() {
    let read = |answers: &str, list: &str| {
        let lines = [
            "REC 1 0 7:0:62",
            "WIN 1 7:9,8,7,6",
            "BACK 1",
            &format!("REC 2 0 7:w:{answers}"),
            "WIN 2 7:9,8,7,6,5",
            "BACK 2",
            "REC 3 0 7:w:1",
            &format!("WIN 3 7:{list}"),
            "BACK 3",
        ];
        let sizes = RecordSizes {
            page: 16,
            window: 1_024,
        };
        read(lines, sizes).expect("a log")
    };
    let drafts = read("3", "9,8,7,6");
    assert_eq!((drafts.unplaced, drafts.faults.len()), (1, 0), "{drafts:?}");
    // 62 and one are 63 positions, so the third batch is on the fourth page too.
    let none = read("1", "9,8,7,6");
    assert_eq!((none.unplaced, none.faults.len()), (0, 0), "{none:?}");
    let short = read("1", "9,8,7");
    assert_eq!((short.unplaced, short.faults.len()), (0, 1), "{short:?}");
    assert!(
        short.faults[0].contains("which reads and writes 4"),
        "{short:?}"
    );
}
