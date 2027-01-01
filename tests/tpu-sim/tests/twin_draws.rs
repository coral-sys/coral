//! **Requests that draw among others that do not**, in the server for eight v6e chips: each step
//! size has a plan that samples and one that takes the largest logit alone.
//!
//! No separate program draws, so drawn words are held to those that the same request has alone.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::chips::{said, EmittedPrograms};
use coral_tpu_sim::client::{start_for, Running};
use coral_tpu_sim::small::TwinWhole;
use coral_tpu_sim::sure::Sure;
use std::collections::BTreeSet;

/// The words of each answer.
const WORDS: usize = 6;

/// The settings of the request that draws number `n`.
fn settings(n: usize) -> String {
    let how = [
        r#""temperature":1.0"#,
        r#""temperature":0.7,"top_p":0.6"#,
        r#""temperature":1.3,"top_k":4"#,
        r#""temperature":1.0,"min_p":0.2"#,
    ];
    format!(r#"{},"seed":{}"#, how[n % how.len()], 100 + n)
}

/// The words that request `n` draws behind its prompt.
fn drawn(server: &Running, n: usize, one: &Sure) -> Vec<u32> {
    let reply = server.ask_by(&one.prompt, WORDS, &settings(n));
    reply.words().unwrap_or_else(|| panic!("{}", reply.0))
}

/// **Forty requests that draw, by four kinds of settings, among eighty that do not**, all at once:
/// each has the words that it has alone, and the others have theirs.
#[test]
fn forty_that_draw_among_eighty_that_do_not_have_their_words() {
    let greedy = Sure::found::<TwinWhole>(2_500_000, &[5, 9, 12, 20], 80, WORDS);
    let draw = Sure::found::<TwinWhole>(2_600_000, &[4, 7, 11, 18], 40, WORDS);
    let server =
        start_for::<TwinWhole, EmittedPrograms>("twin-draws").unwrap_or_else(|e| panic!("{e:#?}"));
    let alone: Vec<Vec<u32>> = (0..)
        .zip(&draw)
        .map(|(n, one)| drawn(&server, n, one))
        .collect();
    let n = greedy.len() + draw.len();
    let all_at_once = || -> Vec<Vec<u32>> {
        std::thread::scope(|s| {
            let load = s.spawn(|| server.right(&greedy));
            let (server, all) = (&server, (0..).zip(&draw));
            let all: Vec<_> = all
                .map(|(n, one)| s.spawn(move || drawn(server, n, one)))
                .collect();
            load.join().expect("the others have their words");
            all.into_iter()
                .map(|t| t.join().expect("a reply"))
                .collect()
        })
    };
    let beside = server.together_by::<EmittedPrograms, _>(n, all_at_once);
    let same = alone.iter().zip(&beside).filter(|(a, b)| a == b).count();
    let other = alone.iter().zip(&draw).filter(|(a, one)| **a != one.words);
    let other = other.count();
    println!(
        "{same} of {} that draw have the words that they have alone",
        draw.len()
    );
    println!("{other} of them are not the likeliest words");
    assert_eq!(beside, alone);
    assert!(other > draw.len() / 2, "nothing was drawn");
    let most = said::<EmittedPrograms>()
        .steps()
        .iter()
        .map(|s| s.requests.len())
        .max();
    println!("{most:?} requests in a step at the most");
    assert!(most >= Some(n), "they never ran together");
    let different: BTreeSet<_> = alone.iter().collect();
    assert!(
        different.len() > draw.len() / 2,
        "{} different answers",
        different.len()
    );
}
