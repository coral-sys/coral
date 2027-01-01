//! **A window's page that is given away too early, with two steps under way, changes the words.**
//! The session never does it: planted there, one page too many let go of, it refuses the next step
//! of the request that still reads the page. So it is planted here behind all checks, in what the
//! chips get: of each request the page farthest back is one that another request has by now.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{said, EmittedPrograms, Programs};
use coral_tpu_sim::client::start_with;
use coral_tpu_sim::gemma::{GemmaTwoWindows as Model, MAX_SLOTS, SLID, WINDOW_KEPT};
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::Emitted;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Whether pages are given away by now. Before that the chips get what the server sent, so that
/// every page is written by right steps: one that nobody wrote holds no numbers, and a request that
/// reads it has no word at all.
static BEGUN: AtomicBool = AtomicBool::new(false);
/// How many page lists got another request's page.
static PLANTED: AtomicUsize = AtomicUsize::new(0);

/// The bytes of a request's row in the table of a window's store.
const ROW: usize = 4 * SLID.TABLE_ROW;

/// Whether an array is a step's table of the pages that a window's store still lists.
fn is_table(of: &ArrayType) -> bool {
    of.element == Element::I32 && of.dims == [MAX_SLOTS as u64, SLID.TABLE_ROW as u64]
}

/// Chips that get, as the first listed page of each request of a step, that of the next one which
/// has pages there. A step with one request alone stays right.
struct GivenAwayEarly;

impl Programs for GivenAwayEarly {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        EmittedPrograms::of(p)
    }

    fn sent(_: usize, of: &ArrayType, bytes: &[u8]) -> Option<Vec<u8>> {
        if !is_table(of) || !BEGUN.load(Ordering::SeqCst) {
            return None;
        }
        let mut other = bytes.to_vec();
        let has = |r: &usize| bytes[r * ROW..(r + 1) * ROW].iter().any(|b| *b != 0);
        let live: Vec<usize> = (0..MAX_SLOTS).filter(has).collect();
        for (at, r) in live.iter().enumerate() {
            let next = live[(at + 1) % live.len()] * ROW;
            other[r * ROW..r * ROW + 4].copy_from_slice(&bytes[next..next + 4]);
        }
        let changed = other.chunks(ROW).zip(bytes.chunks(ROW));
        let changed = changed.filter(|(a, b)| a != b).count();
        PLANTED.fetch_add(changed, Ordering::Relaxed);
        Some(other)
    }
}

#[test]
fn a_page_given_away_too_early_changes_the_words() {
    let two = &["--max-in-flight", "2", "--window-kept-pages", "20"];
    assert_eq!(two[3], WINDOW_KEPT[1].to_string());
    let server = start_with::<Model, GivenAwayEarly>("windows-early", two);
    let server = server.unwrap_or_else(|e| panic!("{e:#?}"));
    let all = Sure::found::<Model>(810_000, &[5, 30, 12, 50, 20, 70], 12, 9);
    // The same chips give these requests their words, and write each page of the stores.
    server.right(&all);
    server.right(&all[6..]);
    let from = said::<GivenAwayEarly>().steps().len();
    BEGUN.store(true, Ordering::SeqCst);
    let late = Sure::found::<Model>(860_000, &[30, 21, 50, 26, 40, 70], 12, 9);
    let replies = server.asked(&late);
    let (mut none, mut right) = (0, 0);
    for (one, reply) in late.iter().zip(&replies) {
        let words = reply.words();
        none += usize::from(words.is_none());
        right += usize::from(words.as_ref() == Some(&one.words));
    }
    let steps = said::<GivenAwayEarly>().steps().split_off(from);
    let two = steps.iter().filter(|s| s.fed.is_some_and(|n| n > 0));
    let (two, lists) = (two.count(), PLANTED.load(Ordering::Relaxed));
    let other = late.len() - none - right;
    println!(
        "{lists} lists with the fault, in {} steps, {two} of them sent beside another: of {} requests {other} have other words, {none} have none, {right} have their own",
        steps.len(),
        late.len()
    );
    assert!(lists > 0 && two > 0, "the fault was never reached");
    assert!(other > 0, "the fault is not seen in the words");
}
