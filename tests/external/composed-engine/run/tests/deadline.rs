//! **A controller from outside, by deadline**, over Coral's session on the simulated CPU: Coral's
//! standard engine drives it, and none of Coral's scheduler or server. A test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_executor::{runtime, Engine, NextPoll};
use coral_server_worker::wire::tensor::words;
use coral_server_worker::wire::{EndWire, RequestWire, ServerEndReason, StreamItemWire};
use coral_runtime_serving::RequestStream;
use external_composed_engine::claims::vouch_behind;
use external_composed_engine::parts::Rule;
use external_composed_engine::NoPrefixes;
use external_composed_engine_run::deadline::{ByDeadline, Deadlines, Looks};
use external_composed_engine_run::tiny::{Case, RWKV7};
use external_composed_engine_run::{config, open, request, Parts};
use std::time::{Duration, Instant};

/// More tokens than any request of the session has.
fn too_long(c: &Case) -> RequestWire {
    let long = Case {
        prompt: c.prompt.clone(),
        tokens: vec![0; 100_000],
    };
    request(&long)
}

/// Reads what is there. Whether the answer is finished.
fn read(stream: &mut RequestStream, got: &mut Vec<u32>) -> bool {
    while let Some(item) = stream.try_next() {
        match item {
            StreamItemWire::Chunk(c) => got.extend(
                words(&c.data)
                    .expect("words")
                    .map(|w| u32::try_from(w).expect("a word")),
            ),
            StreamItemWire::End(e) => {
                assert_eq!(e, EndWire::Done);
                return true;
            }
        }
    }
    false
}

/// The deadlines, in seconds, of four that ask in this order. The second asks for too much and is
/// refused; it has the nearest one.
const SECONDS: [u64; 4] = [30, 1, 40, 20];

/// With one slot they end by deadline: the fourth, the first, the third. By arrival it would be the
/// first, the third, the fourth. With each deadline taken from the ask before, as where a
/// controller goes by the order of the asks, the first would be told 30, the third 1 and the fourth
/// 40, and they would end in the order third, first, fourth.
fn by_deadline(sees: bool) -> Looks {
    let opens = config::opens(&RWKV7, 1);
    let plans = opens.plans.clone();
    let session = open::<Parts, Rule, NoPrefixes, _, _>(opens, Some(()));
    let session = session.unwrap_or_else(|e| panic!("no start: {:?}", e.why));
    let deadlines = Deadlines::default();
    let mut controller = ByDeadline::new(plans, 1, deadlines.clone(), |_| ());
    if !sees {
        controller = controller.looking_by(|_, _| Ok(false), 3);
    }
    let looks = controller.looks();
    let mut engine = runtime(session, controller);
    let queue = engine.client().expect("a queue");
    let cases = RWKV7.cases();
    let now = Instant::now();
    let mut answers = vec![];
    for (at, seconds) in SECONDS.into_iter().enumerate() {
        let label = 7 + at as u64;
        let deadline = now + Duration::from_secs(seconds);
        deadlines.lock().expect("a lock").insert(label, deadline);
        let r = if at == 1 {
            too_long(&cases[1])
        } else {
            request(&cases[at])
        };
        answers.push(queue.ask(RequestWire { label, ..r }));
    }
    let (mut streams, mut ended) = (vec![], vec![]);
    let mut got = vec![vec![]; SECONDS.len()];
    for _ in 0..10_000 {
        let next = engine.poll().expect("an iteration");
        if streams.is_empty() {
            streams = answers
                .iter_mut()
                .map(|a| a.take().expect("an answer").ok())
                .collect();
        }
        for (at, s) in streams.iter_mut().enumerate() {
            if s.as_mut().is_some_and(|s| read(s, &mut got[at])) {
                // Whatever the controller did, the session stands behind what this client read.
                assert!(vouch_behind(&engine, s.as_ref().expect("a stream")).is_some());
                *s = None;
                ended.push(at);
            }
        }
        // The iteration that finds nothing left to do may have given out the last tokens, so it
        // ends the loop only here.
        match next {
            NextPoll::Idle => break,
            NextPoll::After(us) => std::thread::sleep(Duration::from_micros(us)),
            NextPoll::Now => {}
        }
    }
    let of = |at: usize| {
        if at == 1 {
            vec![]
        } else {
            cases[at].tokens.clone()
        }
    };
    assert_eq!(got, [0, 1, 2, 3].map(of), "the reference's tokens");
    assert_eq!(ended, [3, 0, 2], "by deadline");
    let looks = *looks.lock().expect("a lock");
    assert!(engine.close(ServerEndReason::Stopped).is_ok());
    looks
}

#[test]
fn the_nearest_deadline_runs_first_behind_a_refused_ask() {
    let looks = by_deadline(true);
    assert!(
        looks.sent > 0 && looks.over == looks.sent && looks.waited == 0,
        "each record was found over by a look, and none was waited for: {looks:?}"
    );
}

/// An executor may never see an end by a look. Then each record is waited for in the end, and all
/// else is the same.
#[test]
fn a_controller_whose_looks_see_nothing_waits_in_the_end() {
    let looks = by_deadline(false);
    assert!(
        looks.sent > 0 && looks.over == 0 && looks.waited == looks.sent,
        "{looks:?}"
    );
}
