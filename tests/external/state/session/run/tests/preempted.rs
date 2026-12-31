//! **A request that is preempted and comes back goes on as if nothing had been**, by a scheduler of
//! this crate's own over Coral's session. A test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use external_state_session::preempting::run;
use external_state_session::{begun, reference};
use serde_json::Value;

/// A prompt and how many tokens it asks for.
type Asked = (Vec<u32>, u32);

/// The reference's six prompts, each with how many tokens it wants, and those tokens.
fn cases() -> (Vec<Asked>, Vec<Vec<u32>>) {
    let ids = |v: &Value| -> Vec<u32> {
        v.as_array()
            .expect("ids")
            .iter()
            .map(|x| x.as_u64().expect("an id") as u32)
            .collect()
    };
    let all = reference();
    let of = |c: &Value| (ids(&c["prompt"]), ids(&c["tokens"]));
    let cases = all["cases"].as_array().expect("cases").iter().map(of);
    cases
        .map(|(prompt, tokens)| ((prompt, tokens.len() as u32), tokens))
        .unzip()
}

/// Nobody is preempted: the tokens are the reference's, and each request begins once without a
/// state. So the scheduler itself changes nothing.
#[test]
fn without_giving_way_each_begins_once() {
    let (asked, tokens) = cases();
    begun();
    assert_eq!(run(3, &asked, 3, usize::MAX), (tokens, 0));
    assert_eq!(begun(), 6);
}

/// With one request slot each request is preempted after some tokens, the others run at its place,
/// and it comes back when they have been preempted too. After one token a prompt of one token comes
/// back with fewer values behind it than the three steps that it reads. Each hears the reference's
/// tokens, and each began twice without a state: it took over neither what was at its place nor
/// what it had before.
#[test]
fn a_request_that_comes_back_begins_anew_and_says_the_same() {
    let (asked, tokens) = cases();
    for after in [1, 2, 5] {
        begun();
        assert_eq!(
            run(3, &asked, 1, after),
            (tokens.clone(), 6),
            "after {after} tokens"
        );
        assert_eq!(begun(), 12, "after {after} tokens");
    }
}

/// The same with three at once, some of whom are in the middle of theirs when another comes back.
#[test]
fn it_comes_back_beside_others_that_go_on() {
    let (asked, tokens) = cases();
    begun();
    assert_eq!(run(3, &asked, 3, 4), (tokens, 6));
    assert_eq!(begun(), 12);
}
