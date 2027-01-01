//! **The small Gemma's server with pictures, whose steps have a plan that samples and one that
//! takes the largest logit alone**: chats of which nobody draws go by the second kind, those with a
//! picture's rows too, and a chat that draws has its own words beside them.
//!
//! No separate program draws, so drawn words are held to those that the same chat has alone.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::chips::{said, EmittedPrograms};
use coral_tpu_sim::client::{start_for, Running};
use coral_tpu_sim::gemma::pictures::{GemmaWithPictures as Model, GreedyPlansFirst};
use coral_tpu_sim::picture_chats::{head_runs, HeadRun, PictureChat, TellPictures};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

/// The words of each answer.
const WORDS: usize = 6;

/// One server for all tests of this file. It serves until the process ends.
static SERVER: LazyLock<Running> = LazyLock::new(|| {
    let server = start_for::<Model, EmittedPrograms>("gemma-pictures-greedy");
    server.unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"))
});

/// The tests take turns, so that the runs of one are not mixed with another's.
fn turn() -> (MutexGuard<'static, ()>, &'static Running) {
    static TURN: Mutex<()> = Mutex::new(());
    (
        TURN.lock().unwrap_or_else(PoisonError::into_inner),
        &*SERVER,
    )
}

/// How many steps of each kind the chips had while `what` was done.
fn steps_of<T>(what: impl FnOnce() -> T) -> (T, BTreeMap<HeadRun, usize>) {
    let from = said::<EmittedPrograms>().order().len();
    let made = what();
    let mut of = BTreeMap::new();
    for run in head_runs::<Model, EmittedPrograms>(from) {
        *of.entry(run).or_default() += 1;
    }
    println!("steps: {of:?}");
    assert_eq!(said::<EmittedPrograms>().all(), Vec::<String>::new());
    (made, of)
}

fn run(greedy: bool, picture: bool) -> HeadRun {
    HeadRun { greedy, picture }
}

/// Chats of several shapes: a picture whose rows end the prompt's step or an earlier one.
fn chats(first: u64) -> Vec<PictureChat> {
    let shapes = [&[1, 3][..], &[5, 6], &[20, 6], &[3, 4, 5]];
    let seeds = (0..4u64).map(|i| first + 400 * i);
    seeds
        .zip(shapes)
        .map(|(seed, shape)| PictureChat::found(seed, shape, WORDS))
        .collect()
}

/// **Chats of which nobody draws go by the greedy plans alone**, in steps with a picture's rows and
/// in steps without, and have the words of the separate program.
#[test]
fn greedy_chats_go_by_the_greedy_plans_alone() {
    let (_held, server) = turn();
    let (_, of) = steps_of(|| server.right_chats(&chats(10_000)));
    let kinds: Vec<HeadRun> = of.into_keys().collect();
    assert_eq!(
        kinds,
        [run(true, false), run(true, true)],
        "the kinds of steps"
    );
}

/// **A chat that draws has the words that it draws alone, beside greedy ones that keep theirs**,
/// and both kinds of plans run, with a picture's rows and without.
#[test]
fn a_chat_that_draws_has_its_words_beside_greedy_ones() {
    let (_held, server) = turn();
    let greedy = chats(20_000);
    let one = PictureChat::found(30_000, &[1, 3], WORDS);
    let how = |seed: u64| format!(r#""temperature": 1.0, "seed": {seed}"#);
    let seeds = [21u64, 22, 23, 24];
    let (alone, by) = steps_of(|| seeds.map(|s| server.chosen(&one, &how(s))));
    println!("drawn {alone:?}, the likeliest {:?}", one.words);
    assert!(
        by.contains_key(&run(false, false)) && by.contains_key(&run(false, true)),
        "a chat that draws alone goes by the plans that sample"
    );
    let different: BTreeSet<_> = alone.iter().chain([&one.words]).collect();
    assert!(different.len() > 2, "nothing was drawn");
    let (beside, by) = steps_of(|| {
        std::thread::scope(|s| {
            let load = s.spawn(|| server.right_chats(&greedy));
            let (one, how) = (&one, &how);
            let all = seeds.map(|seed| s.spawn(move || server.chosen(one, &how(seed))));
            load.join().expect("the others have their words");
            all.map(|t| t.join().expect("a reply"))
        })
    });
    assert_eq!(beside, alone, "drawn beside others and alone");
    assert!(by.len() >= 2, "one kind of plan alone ran: {by:?}");
}

/// **Planted: a chat with a picture that draws is given to a greedy plan, and gets no word**: the
/// session refuses the step. The same chat with temperature 0 has its words, so the refusal is of
/// the drawing alone, and chats that do not draw have theirs before it and behind it.
#[test]
fn a_chat_that_draws_is_refused_by_a_greedy_plan() {
    let greedy = chats(40_000);
    let server = start_for::<GreedyPlansFirst, TellPictures>("gemma-pictures-greedy-first");
    let server = server.unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"));
    server.right_chats(&greedy[..2]);
    let one = &greedy[0];
    let drawn = server.asks_drawing(one, r#""temperature": 1.0, "seed": 21"#);
    println!("REFUSED {}", drawn.0);
    assert_eq!(drawn.words(), None, "a greedy plan gave it words");
    server.right_chats(&greedy);
    assert_eq!(said::<TellPictures>().all(), Vec::<String>::new());
}
