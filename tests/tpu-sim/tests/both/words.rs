//! **Words over HTTP**, from the server's own loop: requests that come together, prompts that go in
//! by pieces, and a beginning that two prompts share give the words of a separate program
//! (`coral_tpu_sim::model::WordProgram`).
//!
//! Which prompts may be asked `coral_tpu_sim::sure` says.
use super::Model;
use coral_tpu_sim::chips::EmittedPrograms;
use coral_tpu_sim::client::{start_for, Running};
use coral_tpu_sim::model::prompt;
use coral_tpu_sim::sure::Sure;
use std::sync::{LazyLock, Mutex};

/// The words of an answer.
const WORDS: usize = 8;

/// The server. It is one for all tests of this file and serves until the process ends.
static SERVER: LazyLock<Running> = LazyLock::new(|| {
    start_for::<Model, EmittedPrograms>("words")
        .unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"))
});

fn sure(prompt: Vec<u32>) -> Sure {
    Sure::of(prompt, WORDS)
}

/// The tests take turns, so that what one asks together is not mixed with another's.
static TURN: Mutex<()> = Mutex::new(());

/// One request alone, whose prompt is in one piece.
#[test]
fn one_request_has_its_words() {
    let _turn = TURN.lock();
    SERVER.right(&[sure(prompt(1_002, 5))]);
}

/// **A prompt of more rows than a step has goes in by pieces**: 40 words, in steps of 32 rows at
/// the most.
#[test]
fn a_prompt_by_pieces_has_its_words() {
    let _turn = TURN.lock();
    SERVER.right(&[sure(prompt(9_060, 40))]);
}

/// **More requests together than a step holds**, of 3 to 40 words. Each has its own words, so no
/// row took another request's pages, tokens or place.
#[test]
fn many_requests_together_have_each_its_own() {
    let _turn = TURN.lock();
    let all = [
        (3_014, 3),
        (4_010, 8),
        (5_013, 13),
        (6_011, 17),
        (7_011, 21),
        (8_001, 30),
        (9_060, 40),
        (10_024, 5),
        (11_000, 9),
        (12_003, 33),
    ];
    let all = Sure::all(all, WORDS);
    let words: std::collections::BTreeSet<_> = all.iter().map(|s| &s.words).collect();
    assert_eq!(
        words.len(),
        all.len(),
        "a request with another's words is seen"
    );
    SERVER.right(&all);
}

/// **Two prompts with one beginning share its pages**, and the second has its own words: 12 words,
/// three pages, are the same.
#[test]
fn a_shared_beginning_changes_no_word() {
    let _turn = TURN.lock();
    let first = sure(prompt(20_044, 17));
    let shared = &first.prompt[..12];
    let second = sure([shared, &prompt(21_015, 6)[..]].concat());
    assert_ne!(first.words, second.words);
    SERVER.right(&[first]);
    let replies = SERVER.right(&[second]);
    assert_eq!(
        replies[0].had(),
        12,
        "the words of the beginning that were not computed again"
    );
}
