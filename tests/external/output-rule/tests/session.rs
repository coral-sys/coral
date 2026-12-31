//! `OneAnswer` in a session, held against the model's own table; and four faults, each caught by
//! its own name. Test runs, not verified.
#![forbid(unsafe_code)]
#![allow(
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use external_output_rule::rule::{Calls, Lie};
use external_output_rule::{expected, judge, run, Prompt, Ran, Wrong};
use external_session_run::kernels::{neighbours_lookup, Kernel, Work};

/// Four tokens and two: the second request ends early. The two answers are not the same: 13 and 7.
fn long_and_short() -> [Prompt; 2] {
    [vec![7, 1, 2, 2], vec![0, 4]]
}

/// Two requests whose outputs come in the same record.
fn equally_long() -> [Prompt; 2] {
    [vec![7, 1, 2], vec![0, 9, 4]]
}

fn due(asked: &[Prompt]) -> Vec<Vec<u32>> {
    asked.iter().map(expected).collect()
}

/// The oracle by hand: the table gives `5 * t + 3` modulo 16.
#[test]
fn the_oracle_is_what_is_said_of_it() {
    assert_eq!(due(&long_and_short()), [[13], [7]]);
    assert_eq!(due(&equally_long()), [[13], [7]]);
}

/// The rule was asked for each request on its way in and once for each answer: a run in which it
/// was not asked fails.
fn asked_of_the_rule(ran: &Ran, requests: usize) {
    assert!(
        ran.calls.admits >= requests,
        "the rule admitted nobody: {:?}",
        ran.calls
    );
    assert_eq!(
        ran.calls.cuts, requests,
        "one cut an answer: {:?}",
        ran.calls
    );
}

#[test]
fn two_requests_at_once_are_given_the_tables_token_and_the_short_one_ends_early() {
    let asked = long_and_short();
    let ran = run(&asked, Kernel::Lookup.work(), Lie::None);
    println!(
        "{:?}, ended at turns {:?}, {:?}",
        ran.read, ran.ended_at, ran.calls
    );
    assert_eq!(judge(&ran.read, &due(&asked)), Ok(()));
    assert!(
        ran.ended_at[1] < ran.ended_at[0],
        "the short one ends first: {:?}",
        ran.ended_at
    );
    asked_of_the_rule(&ran, 2);
}

/// The count is zero where the rule is never asked, and the check above refuses that.
#[test]
fn a_run_without_requests_does_not_pass_for_one_that_asked_the_rule() {
    let ran = run(&[], Kernel::Lookup.work(), Lie::None);
    assert_eq!(ran.calls, Calls { admits: 0, cuts: 0 });
}

fn caught(asked: &[Prompt], kernel: Work, lie: Lie) -> Wrong {
    let ran = run(asked, kernel, lie);
    println!("{:?}", ran.read);
    asked_of_the_rule(&ran, asked.len());
    match judge(&ran.read, &due(asked)) {
        Ok(()) => panic!("the planted fault is not caught"),
        Err(wrong) => wrong,
    }
}

/// Coral takes the plain-Rust rule at its word: only the client's words show it.
#[test]
fn planted_a_rule_that_sends_another_word() {
    assert_eq!(
        caught(&long_and_short(), Kernel::Lookup.work(), Lie::OtherWord),
        Wrong::OtherWord { due: 13, read: 12 }
    );
}

#[test]
fn planted_two_requests_answers_swapped() {
    let asked = equally_long();
    assert_eq!(
        judge(
            &run(&asked, Kernel::Lookup.work(), Lie::None).read,
            &due(&asked)
        ),
        Ok(()),
        "without the fault it is right"
    );
    assert_eq!(
        caught(&equally_long(), neighbours_lookup, Lie::None),
        Wrong::OthersAnswer { client: 0, of: 1 }
    );
}

#[test]
fn planted_a_word_given_twice() {
    assert_eq!(
        caught(&long_and_short(), Kernel::Lookup.work(), Lie::Twice),
        Wrong::Twice(13)
    );
}

#[test]
fn planted_a_word_left_out() {
    assert_eq!(
        caught(&long_and_short(), Kernel::Lookup.work(), Lie::LeftOut),
        Wrong::LeftOut(13)
    );
}
