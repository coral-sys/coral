//! **A round that begins again**: the loop names the root where the round before should stand. The
//! session sends it, and **it never counts: of two rounds behind the root the one that was sent
//! first does**, whichever is handed on first. The session marks a request's first round as it is
//! SENT (`first`, held-session submit/notes.rs), and one sent again behind the root has no such
//! mark. Its delivery is refused, before the first one's (engine control/deliver.rs, `deliver`) and
//! after it (deliver/candidates.rs). But its block is written over the first one's, so the right
//! next round is refused as it is sent (control/request_buffers.rs, `place_of`): the request does
//! not go on. Each case prints what it saw before anything is compared. A test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use external_restarted_round::{with_session, Client, Heard, Live};

const PROMPT: [i64; 3] = [7, 1, 4];
/// The request that gets the slot afterwards.
const NEXT: [i64; 1] = [3];
const ROUNDS: usize = 3;

/// What became of a request with a round that began again, and of the next one in its slot.
#[derive(Debug, PartialEq, Eq)]
struct Seen {
    /// Each call in turn, and what it answered: `ok`, or the refusal.
    calls: Vec<(&'static str, String)>,
    /// What its client's stream gave, to the last look before the client left.
    heard: Heard,
    /// The slot was given back.
    freed: bool,
    /// What the client of the next request heard.
    next: Heard,
    /// The devices came to rest.
    closed: bool,
}

fn said<T, E: std::fmt::Debug>(r: &Result<T, E>) -> String {
    r.as_ref()
        .map_or_else(|e| format!("{e:?}"), |_| "ok".into())
}

/// Runs `prompt` as it should be, and gives what its client heard.
fn undisturbed(live: &mut Live<'_>, prompt: &[i64]) -> Heard {
    let mut c = live.begin(prompt);
    let (mut heard, mut before) = (Heard::default(), c.root);
    for round in 0..ROUNDS {
        let back = live
            .round(&mut c, before)
            .unwrap_or_else(|e| panic!("round {round}: {e:?}"));
        live.deliver(&mut c, &back)
            .unwrap_or_else(|e| panic!("round {round}: {e:?}"));
        before = back.step;
        c.hear(&mut heard);
    }
    live.leave(&c);
    heard
}

/// The four orders in which a first round and one that begins again can be sent and handed on.
#[derive(Clone, Copy, Debug)]
enum Case {
    /// The first is handed on before the other is sent. Then the right second round is tried.
    Delivered,
    /// The same, and then a round behind the one that began again is tried.
    DeliveredThenBehind,
    /// Both come back before either is handed on, and the first is handed on first.
    BothFirstFirst,
    /// The same, and the one that began again is handed on first.
    BothAgainFirst,
}

/// The same of a round, whose refusal is in words already.
fn sent<T>(r: &Result<T, String>) -> String {
    r.as_ref().map_or_else(Clone::clone, |_| "ok".into())
}

fn play(live: &mut Live<'_>, c: &mut Client, case: Case) -> (Vec<(&'static str, String)>, Heard) {
    let (mut calls, mut heard) = (vec![], Heard::default());
    let root = c.root;
    let first = live
        .round(c, root)
        .unwrap_or_else(|e| panic!("the first round: {e:?}"));
    if matches!(case, Case::Delivered | Case::DeliveredThenBehind) {
        calls.push(("hand on the first", said(&live.deliver(c, &first))));
        c.hear(&mut heard);
    }
    let again = live.round(c, root);
    calls.push(("send again behind the root", sent(&again)));
    let Ok(again) = again else {
        return (calls, heard);
    };
    println!(
        "the first block {:?}, and again {:?}",
        first.block, again.block
    );
    let order = match case {
        Case::Delivered | Case::DeliveredThenBehind => vec![("hand on the one again", &again)],
        Case::BothFirstFirst => vec![
            ("hand on the first", &first),
            ("hand on the one again", &again),
        ],
        Case::BothAgainFirst => vec![
            ("hand on the one again", &again),
            ("hand on the first", &first),
        ],
    };
    for (what, back) in order {
        calls.push((what, said(&live.deliver(c, back))));
        c.hear(&mut heard);
    }
    let behind_again = matches!(case, Case::DeliveredThenBehind | Case::BothAgainFirst);
    let mut before = if behind_again { again.step } else { first.step };
    for _ in 1..ROUNDS {
        let next = live.round(c, before);
        calls.push(("send the next round", sent(&next)));
        let Ok(back) = next else { break };
        let handed = live.deliver(c, &back);
        calls.push(("hand on the next round", said(&handed)));
        c.hear(&mut heard);
        if handed.is_err() {
            break;
        }
        before = back.step;
    }
    (calls, heard)
}

/// Runs `case`, and compares it with `calls` and with how many of the undisturbed request's blocks
/// its client should have heard: `rounds` of them, and its end if they are all.
fn check(case: Case, calls: &[(&'static str, &str)], rounds: usize) {
    for every in [false, true] {
        with_session(every, |mut live| {
            let (right, next) = (
                undisturbed(&mut live, &PROMPT),
                undisturbed(&mut live, &NEXT),
            );
            let mut c = live.begin(&PROMPT);
            let (got, heard) = play(&mut live, &mut c, case);
            println!(
                "{case:?}, every block given: {every}\n  undisturbed: {right:?}\n  calls: {got:?}\n  heard: {heard:?}"
            );
            let freed = live.leave(&c);
            println!("  the slot was given back: {freed}");
            let mut late = Heard::default();
            c.hear(&mut late);
            let next_heard = undisturbed(&mut live, &NEXT);
            let seen = Seen {
                calls: got,
                heard,
                freed,
                next: next_heard,
                closed: live.close(),
            };
            println!(
                "  as the client left: {late:?}\n  the next request: {:?}, undisturbed {next:?}, closed: {}",
                seen.next, seen.closed
            );
            let whole = rounds == ROUNDS;
            // A rule that gives the last block alone gives none before it.
            let blocks = if every {
                right.blocks[..rounds].to_vec()
            } else if whole {
                right.blocks.clone()
            } else {
                vec![]
            };
            let ends = if whole { right.ends.clone() } else { vec![] };
            let calls = calls
                .iter()
                .map(|(what, said)| (*what, (*said).to_string()))
                .collect();
            assert_eq!(
                seen,
                Seen {
                    calls,
                    heard: Heard { blocks, ends },
                    freed: true,
                    next,
                    closed: true
                }
            );
            assert_eq!(late.blocks, vec![], "nothing more as the client leaves");
        });
    }
}

const NOT_COMPLETED: &str = "Refused(NotCompleted)";
const NOT_STORED: &str = "Refused(NotStored)";

#[test]
fn behind_a_delivered_round_the_request_does_not_go_on() {
    let calls = [
        ("hand on the first", "ok"),
        ("send again behind the root", "ok"),
        ("hand on the one again", NOT_COMPLETED),
        ("send the next round", NOT_STORED),
    ];
    check(Case::Delivered, &calls, 1);
}

#[test]
fn a_round_behind_the_one_again_is_not_handed_on() {
    let calls = [
        ("hand on the first", "ok"),
        ("send again behind the root", "ok"),
        ("hand on the one again", NOT_COMPLETED),
        ("send the next round", "ok"),
        ("hand on the next round", NOT_COMPLETED),
    ];
    check(Case::DeliveredThenBehind, &calls, 1);
}

#[test]
fn the_one_sent_first_counts_if_it_is_handed_on_first() {
    let calls = [
        ("send again behind the root", "ok"),
        ("hand on the first", "ok"),
        ("hand on the one again", NOT_COMPLETED),
        ("send the next round", NOT_STORED),
    ];
    check(Case::BothFirstFirst, &calls, 1);
}

/// The one again is refused though the client had no round yet, and the first is handed on after
/// it. A round behind the one again goes, for that one's block is what lies there, and is refused
/// as the one again was.
#[test]
fn the_one_sent_first_counts_if_it_is_handed_on_last() {
    let calls = [
        ("send again behind the root", "ok"),
        ("hand on the one again", NOT_COMPLETED),
        ("hand on the first", "ok"),
        ("send the next round", "ok"),
        ("hand on the next round", NOT_COMPLETED),
    ];
    check(Case::BothAgainFirst, &calls, 1);
}
