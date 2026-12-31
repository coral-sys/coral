//! **The session asks this very store**, through the start that a server uses
//! (`coral_runtime_serving::ServingSession::open`), by the counts of a wrapper around it. The
//! tokens that a client reads depend on what it says. A test run, not verified.
#![allow(
    clippy::panic,
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_server_worker::wire::StatesKept;
use coral_server_worker::BatchExecutor;
use external_unit_state_run::watched::{counted, Fault};
use external_unit_state_run::{reference_cases, WatchedUnits};
use rwkv7_run::served::{session_of, start, Client};

/// Whether each of the prompts `of` heard its own tokens, two at once in a store with places for
/// three.
fn right(of: &[usize]) -> Vec<bool> {
    let (asked, tokens) = reference_cases();
    let mut server = start::<WatchedUnits, _, _>(3, |c| {
        c.max_live_requests = 2;
    })
    .unwrap_or_else(|n| panic!("{:?}", n.why));
    let mut clients: Vec<Client> = of
        .iter()
        .map(|i| server.ask_until_let_in(&asked[*i].0, asked[*i].1))
        .collect();
    server.whole(&mut clients);
    server.close();
    clients
        .iter()
        .zip(of)
        .map(|(c, i)| c.heard() == (tokens[*i].clone(), true))
        .collect()
}

/// Two requests in one record and others after them, in the units of ended ones. Every row that ran
/// came from this store, and the request slots gave it nothing: a session that fell back to them is
/// red here.
#[test]
fn every_row_is_of_the_stores_own_units() {
    let of = [0, 3, 1, 2, 4, 5];
    counted(Fault::None);
    assert_eq!(right(&of), [true; 6]);
    let c = counted(Fault::None);
    println!("{c:?}");
    assert_eq!(
        c.by_request_slots, 0,
        "the session fell back to the request slots"
    );
    assert_eq!(c.refused, 0);
    assert_eq!((c.entered, c.left, c.most), (6, 6, 2));
    // A row for each token of a prompt and for each token given but the last.
    let (asked, _) = reference_cases();
    let rows: usize = asked.iter().map(|(p, n)| p.len() + *n as usize - 1).sum();
    assert_eq!(c.rows, rows);
    assert_eq!(c.begun.len(), 6, "each began once without a state");
    assert_ne!(c.begun[0], c.begun[1], "two at once, each in its own unit");
    let mut units = c.begun.clone();
    units.sort_unstable();
    units.dedup();
    assert!(
        units.len() <= 3 && units[0] > 0,
        "six requests in the three units: {units:?}"
    );
}

/// The session says itself that the store has its units: it refuses a prefix cache for that reason,
/// which it does of no session at the request slots.
#[test]
fn the_session_says_that_the_store_has_its_units() {
    let (mut session, _) = session_of::<WatchedUnits, _, _>(3, |c| {
        c.max_live_requests = 2;
    })
    .unwrap_or_else(|n| panic!("{:?}", n.why));
    let mut active = session
        .new_active_requests(1, 2, 2, 1 << 15)
        .expect("request slots");
    let how = StatesKept {
        tokens_between_states: 0,
        lookback: 1,
        max_pages_searched: 1,
        prompt_ends_offloaded: false,
    };
    let why = session
        .enable_prefix_reuse(&mut active, how)
        .expect_err("refused");
    assert!(why.contains("hands out its own units"), "{why}");
}

/// Planted: two rows of one record are told each other's units, once. Both requests hear other
/// tokens.
///
/// Their prompts have one and two tokens, so both states count for the next token when it strikes.
/// A value fades with each step: exchanged at the second of 12 tokens of a prompt, it changes no
/// token after it any more, by the reference's own numbers as in the session.
#[test]
fn two_requests_that_change_units_hear_other_tokens() {
    assert_eq!(right(&[4, 1]), [true; 2]);
    counted(Fault::Exchanged);
    let with = right(&[4, 1]);
    assert_eq!(counted(Fault::None).struck, 1, "it struck");
    assert_eq!(with, [false; 2]);
}

/// Planted: one request asks for the state after another one's step, or after an older one of its
/// own. The store refuses the record in the session, that request does not hear its tokens, and the
/// other one does.
#[test]
fn a_state_of_another_request_or_an_old_one_is_refused_in_the_session() {
    for fault in [Fault::OtherStep, Fault::OldStep] {
        counted(fault);
        let with = right(&[0, 3]);
        let c = counted(Fault::None);
        println!("{fault:?}: {with:?} {c:?}");
        assert!(c.struck > 0, "{fault:?} struck");
        assert!(c.refused > 0, "{fault:?}: the store took it");
        assert_eq!(
            with.iter().filter(|ok| !**ok).count(),
            1,
            "{fault:?}: {with:?}"
        );
    }
}
