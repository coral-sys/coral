//! **Words of the server as eight v6e chips are to have it**, in small: tables of 256 requests with
//! lists of 256 pages, two steps under way, and one program for a step of answers. More requests at
//! once than a table holds and every step size (`both/full.rs`), prompts that go in by pieces
//! beside a hundred running requests, a beginning that two prompts share, longer than 64 pages, and
//! a request that draws beside others that do not.
//!
//! What each step had the chips write down (`StepSeen`), so that a load that never got wide is told
//! from one that did.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{said, EmittedPrograms, Programs};
use coral_tpu_sim::client::{start_for, start_with, Running};
use coral_tpu_sim::llama::twin::{PAGE, SIZES};
use coral_tpu_sim::model::prompt;
use coral_tpu_sim::small::TwinWhole as Model;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::telling::StepSeen;
use coral_tpu_sim::texts::{all_of, Emitted};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{LazyLock, Mutex};

#[path = "both/full.rs"]
mod full;

/// The server. It is one for all tests of this file and serves until the process ends.
static SERVER: LazyLock<Running> = LazyLock::new(|| {
    start_for::<Model, EmittedPrograms>("twin-words")
        .unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"))
});
/// The emitter's programs, on chips with a log of their own.
struct Emptied;

impl Programs for Emptied {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        EmittedPrograms::of(p)
    }
}

/// A server that keeps no pages behind a request, for the loads that ask for the sizes of the
/// steps: so each of them has the whole pool, whatever was asked before, and no prompt waits for a
/// page that another one has as well.
static EMPTIED: LazyLock<Running> = LazyLock::new(|| {
    start_with::<Model, Emptied>("twin-words-emptied", &["--prefix-cache", "off"])
        .unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"))
});
/// The tests take turns, so that what one asks together is not mixed with another's.
static TURN: Mutex<()> = Mutex::new(());

/// `n` prompts that may be asked for `words` words, of the lengths `lengths` in turn.
fn sures(first: u64, lengths: &[usize], n: usize, words: usize) -> Vec<Sure> {
    Sure::found::<Model>(first, lengths, n, words)
}

/// What the chips ran since the first `from` steps. It says how many steps each size had, and the
/// most requests in one of them.
fn steps_since<P: Programs>(from: usize) -> Vec<StepSeen> {
    let steps = said::<P>().steps().split_off(from);
    let mut of: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    for s in &steps {
        let rows: usize = s.requests.iter().map(|r| r.0).sum();
        let pieces: Vec<_> = s.requests.iter().filter(|r| r.0 > 1).collect();
        println!(
            "a step of {}: {rows} rows of {} requests, {} pieces of prompts, the last {:?}",
            s.size,
            s.requests.len(),
            pieces.len(),
            pieces.last()
        );
        let one = of.entry(s.size).or_default();
        *one = (one.0 + 1, one.1.max(s.requests.len()));
    }
    for (size, (count, most)) in of {
        println!("{size} rows: {count} steps, of {most} requests at the most");
    }
    // Two steps are under way, so a row may take its token from the picks of the step before, which
    // the host has not read yet. Each step says in its own table which rows do.
    let fed: Vec<usize> = steps
        .iter()
        .map(|s| s.fed.expect("a step with the feed"))
        .collect();
    let rows: usize = fed.iter().sum();
    println!(
        "{rows} rows of {} steps took their token on the chips",
        fed.len()
    );
    assert_eq!(said::<P>().all(), Vec::<String>::new());
    steps
}

fn steps_so_far() -> usize {
    said::<EmittedPrograms>().steps().len()
}

/// Eight requests one after the other, each alone in its steps.
#[test]
fn eight_prompts_alone_have_their_words() {
    let _turn = TURN.lock();
    let from = steps_so_far();
    for one in Sure::found::<Model>(100_000, &[3, 5, 8, 13, 21, 30, 40, 50], 8, 8) {
        SERVER.right(&[one]);
    }
    let steps = steps_since::<EmittedPrograms>(from);
    assert!(!steps.is_empty() && steps.iter().all(|s| s.requests.len() == 1));
}

/// **Prompts go in by pieces beside a hundred running requests**, and both have their words. A
/// piece has several rows of a request that is not at the end of its prompt behind them.
///
/// Eight prompts of 200 rows come at once while 120 run, so a step of 1,024 rows has room for four
/// of them and for a part of the next. The pool has pages for all of it.
#[test]
fn prompts_go_in_by_pieces_beside_a_hundred_running_requests() {
    const LONG: usize = 200;
    let _turn = TURN.lock();
    let running = sures(300_000, &[5, 6, 7, 8, 9], 120, 8);
    let late = sures(400_000, &[LONG], 8, 2);
    let from = said::<Emptied>().steps().len();
    let [first, others] = EMPTIED.beside::<Emptied>(&running, 100, &late);
    Running::held_to(&running, &first);
    Running::held_to(&late, &others);
    // The running ones have 17 positions at the most.
    let piece = |(rows, long): &(usize, usize)| *rows > 1 && *long > 17 && *long < LONG;
    let steps = steps_since::<Emptied>(from).into_iter();
    let steps = steps.filter(|s| s.requests.iter().any(piece));
    let one_row = |s: StepSeen| s.requests.iter().filter(|(rows, _)| *rows == 1).count();
    let of: Vec<usize> = steps.map(one_row).collect();
    println!("running requests beside a piece of a prompt, step by step: {of:?}");
    assert!(of.iter().any(|n| *n >= 100), "{of:?}");
}

/// **Two prompts with one beginning of 66 pages share it**, and the second has its own words.
#[test]
fn a_shared_beginning_past_the_64th_page_changes_no_word() {
    const SAME: usize = 66 * PAGE;
    let _turn = TURN.lock();
    let first = Sure::found::<Model>(500_000, &[SAME + 9], 1, 8).remove(0);
    let own = |s: u64| [&first.prompt[..SAME], &prompt(510_000 + s, 7)[..]].concat();
    let sure = (0..300).filter_map(|s| Sure::by::<Model>(own(s), 8).ok());
    let second = sure.into_iter().find(|s| s.words != first.words);
    let second = second.expect("a second prompt with other words");
    SERVER.right(&[first]);
    let replies = SERVER.right(&[second]);
    println!(
        "{} of {SAME} positions were not computed again",
        replies[0].had()
    );
    assert_eq!(replies[0].had(), SAME as u64);
}

/// How many runs had a head so far: of those that sample, and of those that take the largest logit.
fn heads_run() -> [u64; 2] {
    let runs = said::<EmittedPrograms>().runs();
    let is = |p: &Emitted, name: &str| {
        let mut own = p.asked.iter().map(String::as_str).chain([p.name]);
        own.any(|a| a.contains(name))
    };
    ["heads_once", "heads_greedy"].map(|name| {
        let of: Vec<_> = all_of::<Model>().iter().filter(|p| is(p, name)).collect();
        assert_eq!(
            of.len(),
            SIZES.len(),
            "a program with such a head at each size: {name}"
        );
        of.iter().filter_map(|p| runs.get(p.name)).sum()
    })
}

/// The runs of each kind of head since `before`.
fn heads_since(before: [u64; 2]) -> [u64; 2] {
    let now = heads_run();
    println!("runs with the sampler, and with the largest logit alone: {before:?}, then {now:?}");
    [now[0] - before[0], now[1] - before[1]]
}

/// **Requests of which nobody draws go by the plans that take the largest logit alone**, and have
/// their words.
#[test]
fn greedy_requests_alone_go_by_the_greedy_plans() {
    let _turn = TURN.lock();
    let before = heads_run();
    SERVER.right(&Sure::found::<Model>(600_000, &[5, 9, 12, 20], 40, 6));
    let [sampled, greedy] = heads_since(before);
    assert!(sampled == 0 && greedy > 0, "{sampled} {greedy}");
}

/// **A request that draws has its own words beside 60 that do not**, those that it draws alone, and
/// each step that gives it a word goes by the plans that sample. No separate program draws, so its
/// words are held to those that it has alone; other seeds give others.
#[test]
fn a_request_that_draws_has_its_own_words_beside_greedy_ones() {
    const WORDS: usize = 8;
    let _turn = TURN.lock();
    let greedy = Sure::found::<Model>(610_000, &[5, 9, 12, 20], 60, WORDS);
    let one = Sure::found::<Model>(620_000, &[11], 1, WORDS).remove(0);
    let draws = |seed: u64| {
        let how = format!(r#""temperature":1.0,"seed":{seed}"#);
        let reply = SERVER.ask_by(&one.prompt, WORDS, &how);
        reply.words().unwrap_or_else(|| panic!("{}", reply.0))
    };
    let before = heads_run();
    let alone = [11, 12, 13].map(draws);
    let [sampled, other] = heads_since(before);
    println!("drawn {alone:?}, the likeliest {:?}", one.words);
    assert!(
        sampled >= 3 * WORDS as u64 && other == 0,
        "{sampled} {other}"
    );
    let different: BTreeSet<_> = alone.iter().chain([&one.words]).collect();
    assert_eq!(different.len(), 4, "nothing was drawn");
    let before = heads_run();
    let beside = std::thread::scope(|s| {
        let load = s.spawn(|| SERVER.right(&greedy));
        let drawn = s.spawn(|| draws(11));
        load.join().expect("the greedy ones have their words");
        drawn.join().expect("a reply")
    });
    assert_eq!(beside, alone[0], "the words that it draws alone");
    let [sampled, other] = heads_since(before);
    assert!(sampled >= WORDS as u64 && other > 0, "{sampled} {other}");
}
