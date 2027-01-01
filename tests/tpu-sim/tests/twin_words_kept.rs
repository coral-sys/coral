//! **The sizes of a full load beside kept pages.** 280 prompts of 1,960 rows wait at once. Each of
//! the 255 that get a place takes one page; the oldest then take what they lack, as far as free
//! pages go, and are the next step. For the others kept pages are given up, and they go a step
//! later. So the same load has a step of 2,048 rows or none, by the pages that are free when it
//! comes. Both cases are made here, and the words are right in both.
//!
//! **That a load has no step of 2,048 rows there is the server's rule and no fault**: who finds
//! free pages goes first.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{said, EmittedPrograms, Programs};
use coral_tpu_sim::client::{start_for, Running};
use coral_tpu_sim::llama::twin::{MAX_SLOTS, PAGE};
use coral_tpu_sim::model::prompt;
use coral_tpu_sim::small::TwinWhole as Model;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::Emitted;
use std::collections::BTreeSet;

/// The rows of a prompt of the load, and the pages that it takes with its first word.
const LONG: usize = 7;
const PAGES: usize = (LONG + 1) / PAGE;
/// The places of a table that are free beside the prompt that holds the chips.
const PLACES: usize = MAX_SLOTS - 1;

/// The free pages with which `first` requests of the load go before the others: one for each place,
/// the others for those, and four for the prompt that holds the chips, which has some of them
/// still. Two more or fewer change nothing, since each request lacks three.
const fn free_for(first: usize) -> usize {
    PLACES + first * (PAGES - 1) + 4
}

/// 280 prompts of one word each, of which no two begin with the same page: one that does would wait
/// for the other. `begun`: the first pages that the server has already.
fn load(begun: &mut BTreeSet<Vec<u32>>) -> Vec<Sure> {
    let mut all = Sure::found::<Model>(32_000_000, &[LONG], 340, 1);
    all.retain(|s| begun.insert(s.prompt[..PAGE].to_vec()));
    all.truncate(280);
    assert_eq!(all.len(), 280);
    all
}

/// The pages that nobody had when the last step went, by the server's own count.
fn empty(server: &Running) -> usize {
    let lines = server.counts(&["pages_empty_now"]);
    let line = lines.iter().find(|l| !l.contains("window"));
    let number = line.and_then(|l| l.rsplit(' ').next()?.parse().ok());
    number.unwrap_or_else(|| panic!("{lines:?}"))
}

/// Of a fresh server whose pool has kept pages in it but for `free`: how many of the load the first
/// step took, and the most rows that a step was made for.
fn sizes_with<P: Programs>(name: &'static str, free: usize) -> (usize, usize) {
    let server = start_for::<Model, P>(name).unwrap_or_else(|e| panic!("{name}: {e:#?}"));
    let mut begun = BTreeSet::from([vec![5, 6]]);
    // The prompt that holds the chips later: its page is kept from here on.
    let _word = server.ask(&[5, 6], 1);
    let mut seeds = 33_000_000..;
    let mut earlier = |pages: usize| {
        // Its last page has one row and is not kept.
        let mut all = seeds.by_ref().map(|s| prompt(s, pages * PAGE + 1));
        let prompt = all.find(|one| begun.insert(one[..PAGE].to_vec()));
        let prompt = prompt.expect("a prompt with a first page of its own");
        let words = vec![0];
        Sure { prompt, words }
    };
    loop {
        // One more is empty than the last step said, since the last page is not kept.
        let more = (empty(&server) + 1).saturating_sub(free);
        if more == 0 {
            break;
        }
        // Eight at once, as long as that many are wanted.
        let (n, pages) = if more >= 850 {
            (8, 100)
        } else {
            (1, more.min(100))
        };
        let some: Vec<Sure> = (0..n).map(|_| earlier(pages)).collect();
        let _words = server.asked(&some);
    }
    println!(
        "{name}: {} pages are empty by the server's count",
        empty(&server)
    );
    let all = load(&mut begun);
    let from = said::<P>().steps().len();
    Running::held_to(&all, &server.together::<P>(&all));
    let steps = said::<P>().steps().split_off(from);
    for s in &steps {
        let rows: usize = s.requests.iter().map(|r| r.0).sum();
        println!(
            "a step of {}: {rows} rows of {} requests",
            s.size,
            s.requests.len()
        );
    }
    // The first one is that of the prompt that holds the chips.
    let first = steps[1].requests.len();
    let most = steps.iter().map(|s| s.size).max().expect("steps");
    (first, most)
}

/// The emitter's programs, on chips with a log of their own for each case.
macro_rules! emitted {
    ($($name:ident),*) => {$(
        struct $name;
        impl Programs for $name {
            fn of(p: &Emitted) -> (ProgramWire, String) {
                EmittedPrograms::of(p)
            }
        }
    )*};
}
emitted!(Few, Half);

/// **Four go first: the others go in by a step of 2,048 rows.**
#[test]
fn behind_a_few_requests_a_step_has_2048_rows() {
    let (first, most) = sizes_with::<Few>("twin-kept-few", free_for(4));
    assert_eq!((first, most), (4, 2_048));
}

/// **Half of them go first: no step has more than 1,024 rows**, neither theirs nor that of the
/// other half.
#[test]
fn behind_half_of_the_load_no_step_has_2048_rows() {
    let (first, most) = sizes_with::<Half>("twin-kept-half", free_for(128));
    assert_eq!((first, most), (128, 1_024));
}
