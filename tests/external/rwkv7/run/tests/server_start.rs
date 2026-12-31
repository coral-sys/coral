//! **A server's start with no store of pages** (`rwkv7_run::served`): the tiny model goes through
//! coral-runtime-serving's own start, whose config has no store and says the longest request
//! itself, and the server's scheduler serves the reference's prompts. A test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::open::OpenRefusedWire;
use coral_server_worker::wire::SubmitErrorWire;
use rwkv7_model::Rwkv7;
use rwkv7_run::served::{start, Client};
use rwkv7_run::{model, reference};
use serde_json::Value;
use std::sync::atomic::Ordering;

/// Each prompt with the tokens that the reference says after it.
fn cases() -> Vec<(Vec<u32>, Vec<u32>)> {
    let ids = |v: &Value| {
        v.as_array()
            .expect("ids")
            .iter()
            .map(|x| x.as_u64().expect("an id") as u32)
            .collect()
    };
    let all = reference();
    all["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|c| (ids(&c["prompt"]), ids(&c["tokens"])))
        .collect()
}

/// Six requests at once with room for three, so three wait for a request slot and get those of
/// others. Each hears the reference's tokens, and nobody holds a page.
#[test]
fn a_session_without_a_store_starts_and_each_prompt_hears_the_references_tokens() {
    let all = cases();
    assert_eq!(all.len(), 6);
    let mut server = start::<Rwkv7, _, _>(3, |c| assert!(c.stores.is_empty()))
        .unwrap_or_else(|n| panic!("no start: {:?}", n.why));
    assert_eq!(
        server.longest(),
        model().expect("a model").max_context_tokens
    );
    let mut asked: Vec<_> = all
        .iter()
        .map(|(prompt, tokens)| {
            server
                .ask(prompt, tokens.len() as u32)
                .expect("it is not refused")
        })
        .collect();
    let waits: Vec<bool> = asked.iter().map(Client::waits).collect();
    assert_eq!(
        waits, [false; 6],
        "the session lets all six in, and the loop has the queue for a request slot"
    );
    server.whole(&mut asked);
    for (c, (prompt, tokens)) in asked.iter().zip(all) {
        assert_eq!(c.heard(), (tokens, true), "{prompt:?}");
    }
    let counts = server.counts();
    assert_eq!(
        counts.held_most.load(Ordering::Relaxed),
        0,
        "no request held a page"
    );
    assert!(counts.sent.load(Ordering::Relaxed) > 0);
    server.close();
}

/// The longest request is what the config says: one of so many rows is let in and gets its tokens,
/// and one of a row more is refused when it asks, with both numbers. A request has a row for each
/// token of its prompt and for each token but the last.
#[test]
fn a_request_longer_than_the_config_says_is_refused_when_it_asks() {
    let (prompt, tokens) = cases().swap_remove(0);
    let rows = (prompt.len() + tokens.len() - 1) as u64;
    let mut server = start::<Rwkv7, _, _>(2, |c| c.max_request_tokens = rows)
        .unwrap_or_else(|n| panic!("no start: {:?}", n.why));
    let most = tokens.len() as u32;
    let refused = server.ask(&prompt, most + 1).err();
    assert_eq!(
        refused,
        Some(SubmitErrorWire::TooLarge {
            asked: rows + 1,
            limit: rows
        })
    );
    let mut fits = [server.ask(&prompt, most).expect("it fits")];
    server.whole(&mut fits);
    assert_eq!(fits[0].heard(), (tokens, true));
    server.close();
}

/// Each request that runs holds a request slot, so a session with no slot is refused by name,
/// before any device is asked for anything.
#[test]
fn a_session_without_a_request_slot_is_refused_by_name() {
    let Err(refused) = start::<Rwkv7, _, _>(2, |c| c.request_slots = 0) else {
        panic!("it started")
    };
    let named = matches!(&refused.why, OpenRefusedWire::Startup { why, numbers } if why.contains("the request slots") && numbers[..] == [0]);
    assert!(named, "{:?}", refused.why);
}

/// Without a store no pages limit the longest request, but it must still have a row. The device
/// that was open is closed.
#[test]
fn a_longest_request_without_a_row_is_refused_by_name() {
    let Err(refused) = start::<Rwkv7, _, _>(2, |c| c.max_request_tokens = 0) else {
        panic!("it started")
    };
    let named = matches!(&refused.why, OpenRefusedWire::Startup { why, numbers } if why.contains("the longest request has no row") && numbers[..] == [0]);
    assert!(named, "{:?}", refused.why);
    assert!(refused.closed.is_ok(), "the close ended well");
}
