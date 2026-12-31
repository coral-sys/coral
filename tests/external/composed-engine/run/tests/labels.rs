//! **A session says which ask each request came from.** Coral's session gives each label back
//! beside the root of the request that was asked with it.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_server_worker::wire::{RequestWire, SubmitErrorWire};
use external_composed_engine::parts::Rule;
use external_composed_engine::NoPrefixes;
use external_composed_engine_run::tiny::{Case, RWKV7};
use external_composed_engine_run::{config, open, request, Parts};

/// More tokens than any request of the session has.
fn too_long(c: &Case) -> RequestWire {
    let long = Case {
        prompt: c.prompt.clone(),
        tokens: vec![0; 100_000],
    };
    request(&long)
}

/// Five ask, two of them with one text. The second asks for too much, and the client of the fourth
/// leaves before anybody is let in. The labels rise and fall, so none is a place in the queue.
#[test]
fn each_root_has_the_label_of_its_own_ask() {
    let session = open::<Parts, Rule, NoPrefixes, _, _>(config::opens(&RWKV7, 3), Some(()));
    let mut session = session.unwrap_or_else(|e| panic!("no start: {:?}", e.why));
    let cases = RWKV7.cases();
    let queue = session.intake().expect("a queue");
    let asks = [
        (30, request(&cases[0])),
        (10, too_long(&cases[0])),
        (20, request(&cases[0])),
        (40, request(&cases[1])),
        (5, request(&cases[1])),
    ];
    let mut answers = asks.map(|(label, r)| Some(queue.ask(RequestWire { label, ..r })));
    answers[3].take().expect("it was asked").give_up();
    let admitted = session.admit_waiting();
    let labels: Vec<u64> = admitted.requests.iter().map(|r| r.label).collect();
    assert_eq!(labels, [30, 20, 5]);
    let mut requests: Vec<u64> = admitted
        .requests
        .iter()
        .map(|r| session.request_of(r.root).expect("a request").number)
        .collect();
    requests.dedup();
    assert_eq!(requests.len(), 3, "two asks became one request");
    let refused = answers.each_mut().map(|a| {
        let answer = a.as_mut()?;
        answer.take().expect("an answer").err()
    });
    assert!(
        matches!(
            refused,
            [
                None,
                Some(SubmitErrorWire::TooLarge { .. }),
                None,
                None,
                None
            ]
        ),
        "{refused:?}"
    );
    // Nobody is let in twice.
    assert!(session.admit_waiting().requests.is_empty());
    assert!(session.close().is_ok());
}
