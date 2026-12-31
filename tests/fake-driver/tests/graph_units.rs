//! **Which units a step reads and writes, tested by itself** (tests/graph_order/units.rs): states
//! that stay in place, states that go into another unit, and states left on a prompt's way. Each
//! fault is refused for its own reason.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/units.rs"]
mod units;

use std::collections::BTreeSet;
use units::{
    apart, changed, changed_graph, goes_on, graph_of, of_tables, on_the_way, one_behind_the_other,
    planted, touched, written, Moves, Step, Tables,
};

/// A class of four places, pages of 64 rows. Three requests: 70 rows of one that has 64 and whose
/// old state stays, 10 of one that begins, and 130 of one that has 128 and goes on in place.
const STEP: Step<'static> = Step {
    places: 4,
    rows: &[(64, 70), (0, 10), (128, 130)],
    page: 64,
};

/// Its words: the first and the last leave a state on the way, after 64 and 128 rows of their
/// piece.
fn kept() -> Tables {
    Tables {
        from: vec![11, 12, 13, 0],
        to: vec![31, 0, 33, 0, 21, 12, 13, 0],
        has: vec![1, 0, 1, 0],
        cut: Some(vec![0, 64, 70, 208, 210]),
        each: 1,
    }
}

/// What the words of `kept` say: each request's unit to read, unit on the way and unit to leave.
fn right() -> Vec<Moves> {
    let one = |reads, named, keeps, leaves| Moves {
        reads,
        named,
        keeps,
        tried: vec![],
        leaves,
    };
    vec![
        one(Some(11), 11, Some(31), 21),
        one(None, 12, None, 12),
        one(Some(13), 13, Some(33), 13),
    ]
}

const LEFT: [Option<u64>; 3] = [Some(11), None, Some(13)];

fn refused<T: std::fmt::Debug>(r: Result<T, String>, by: &str) {
    let why = r.expect_err(by);
    assert!(why.contains(by), "{by}: {why}");
}

#[test]
fn the_two_halves_of_a_table_are_told_apart() {
    let all = of_tables(&kept(), &STEP).unwrap();
    assert_eq!(all, right());
    assert_eq!(
        (written(&all), touched(&all)),
        (vec![12, 13, 21, 31, 33], vec![11, 12, 13, 21, 31, 33])
    );
    assert_eq!(
        all.iter().map(Moves::in_place).collect::<Vec<_>>(),
        [false, false, true]
    );
    goes_on(&all, &LEFT).unwrap();
    assert!(planted(&kept(), &STEP, (&all, &LEFT)).unwrap() > 10);
}

/// A plan without states on the way has one word a request in `to`, and with states in place they
/// are those of `from`.
#[test]
fn a_state_in_place_is_read_and_written_in_one_unit() {
    let t = Tables {
        from: vec![5, 6, 7, 0],
        to: vec![5, 6, 7, 0],
        has: vec![1, 0, 1, 0],
        cut: None,
        each: 1,
    };
    let all = of_tables(&t, &STEP).unwrap();
    assert_eq!(
        (written(&all), touched(&all)),
        (vec![5, 6, 7], vec![5, 6, 7])
    );
    assert!(all.iter().all(|m| m.keeps.is_none() && m.named == m.leaves));
    planted(&t, &STEP, (&all, &[Some(5), None, Some(7)])).unwrap();
    // The word of the other half, taken for the last state, is what a reader of one word a request
    // would see.
    refused(
        of_tables(
            &Tables {
                cut: None,
                ..kept()
            },
            &STEP,
        ),
        "request 1 is given unit 0",
    );
}

#[test]
fn a_new_state_in_the_wrong_unit_is_seen() {
    let set = |units: &[u64]| -> BTreeSet<(usize, u64)> {
        (0..2)
            .flat_map(|r| units.iter().map(move |u| (r, *u)))
            .collect()
    };
    changed(&right(), 2, &set(&[12, 13, 21, 31, 33])).unwrap();
    refused(
        changed(&right(), 2, &set(&[12, 13, 22, 31, 33])),
        "Some((0, 22)): no unit of the step",
    );
    refused(
        changed(&right(), 2, &set(&[12, 13, 21, 31])),
        "2 states of 10 stay as they were, the first Some((0, 33))",
    );
    refused(
        changed(&right(), 2, &set(&[0, 12, 13, 21, 31, 33])),
        "Some((0, 0)): nobody's",
    );
    let mut one = set(&[12, 13, 21, 31, 33]);
    one.remove(&(1, 21));
    refused(
        changed(&right(), 2, &one),
        "1 states of 10 stay as they were, the first Some((1, 21))",
    );
}

#[test]
fn an_old_state_that_was_to_stay_and_changed_is_seen() {
    let got = [11, 12, 13, 21, 31, 33]
        .map(|u| (0, u))
        .into_iter()
        .collect();
    refused(
        changed(&right(), 1, &got),
        "Some((0, 11)): an old state that stays",
    );
}

#[test]
fn a_step_that_goes_on_from_the_old_unit_is_seen() {
    // The first request's step before went from unit 11 into 21.
    let mut next = right();
    next[0].reads = Some(11);
    refused(
        goes_on(&next, &[Some(21), None, Some(13)]),
        "request 0 goes on from unit Some(11), its step before left its state in Some(21)",
    );
    refused(
        goes_on(&right(), &[Some(11), Some(12), Some(13)]),
        "request 1 goes on from unit None",
    );
    refused(
        goes_on(&right(), &[Some(11)]),
        "3 requests, and what 1 left",
    );
}

#[test]
fn a_state_on_the_way_in_a_unit_that_is_used_is_refused() {
    let with = |unit: u32| Tables {
        to: vec![unit, 0, 33, 0, 21, 12, 13, 0],
        ..kept()
    };
    refused(
        of_tables(&with(13), &STEP),
        "request 0 writes its state on the way into unit 13, from which request 2 goes on",
    );
    refused(
        of_tables(&with(33), &STEP),
        "request 0 writes its state on the way into unit 33, and request 2 its state on the way",
    );
    refused(
        of_tables(&with(11), &STEP),
        "request 0 writes its state on the way into unit 11, from which request 0 goes on",
    );
    refused(
        of_tables(&with(21), &STEP),
        "request 0 writes its last state into unit 21, and request 0 its state on the way",
    );
    refused(
        of_tables(&with(0), &STEP),
        "request 0: its state on the way stands behind 64 of its rows, and its unit is 0",
    );
}

/// Over up to three draft tokens a request: one with a state and all four steps, one with a state
/// and two, one that begins, and one whose piece has more steps than places.
const TRIED: Step<'static> = Step {
    places: 4,
    rows: &[(64, 4), (70, 2), (0, 3), (128, 30)],
    page: 64,
};

fn tried() -> Tables {
    Tables {
        from: vec![11, 12, 13, 14],
        to: vec![21, 22, 23, 24, 31, 32, 0, 0, 0, 0, 0, 43, 0, 0, 0, 54],
        has: vec![1, 1, 0, 1],
        cut: None,
        each: 4,
    }
}

/// **A plan over draft tokens keeps the state after each step of a short row behind a state**, and
/// of any other request the last one alone, in its last place.
#[test]
fn a_state_after_each_draft_token_has_a_unit() {
    let all = of_tables(&tried(), &TRIED).unwrap();
    let units = |m: &Moves| (m.reads, m.tried.clone(), m.leaves);
    assert_eq!(
        all.iter().map(units).collect::<Vec<_>>(),
        [
            (Some(11), vec![21, 22, 23], 24),
            (Some(12), vec![31], 32),
            (None, vec![], 43),
            (Some(14), vec![], 54),
        ]
    );
    assert_eq!(written(&all), [21, 22, 23, 24, 31, 32, 43, 54]);
    // One draft token was accepted: the request goes on from the state after two of its four steps.
    // A piece kept no such state.
    assert_eq!(
        (all[0].after(2, 4), all[0].after(4, 4), all[3].after(2, 30)),
        (Some(22), Some(24), None)
    );
    let left = [Some(11), Some(12), None, Some(14)];
    assert!(planted(&tried(), &TRIED, (&all, &left)).unwrap() > 16);
    let with = |at: usize, unit: u32| {
        let mut t = tried();
        t.to[at] = unit;
        of_tables(&t, &TRIED)
    };
    refused(with(1, 0), "request 0 is given unit 0");
    refused(
        with(1, 23),
        "request 0 writes a state before its last one into unit 23, and request 0 a state before its last one",
    );
    refused(
        with(1, 24),
        "request 0 writes its last state into unit 24, and request 0 a state before its last one",
    );
    refused(
        with(1, 12),
        "request 0 writes a state before its last one into unit 12, from which request 1 goes on",
    );
    refused(with(11, 0), "request 2 is given unit 0");
    refused(
        of_tables(
            &Tables {
                to: tried().to[..12].to_vec(),
                ..tried()
            },
            &TRIED,
        ),
        "the table to has 12 words",
    );
    refused(
        of_tables(&Tables { each: 4, ..kept() }, &STEP),
        "4 units for each request's steps",
    );
}

/// As the FP8 server's first step over draft tokens had them: set 0 went from unit 178 over 240,
/// 239 and 238 to 237, and kept 240, for all three draft tokens were rejected. Set 1 got two of
/// those units and the one that set 0 had left. Planted: its step in the unit in which set 0 stays,
/// and set 0's in the one from which set 1 goes on.
#[test]
fn units_of_rejected_draft_tokens_go_to_the_next_set() {
    let one = |reads, tried: &[u64], leaves| Moves {
        reads: Some(reads),
        named: reads,
        keeps: None,
        tried: tried.to_vec(),
        leaves,
    };
    let (zero, two) = (
        [one(178, &[240, 239, 238], 237)],
        [one(146, &[178, 239], 238)],
    );
    assert_eq!(one_behind_the_other(&zero, &[240], &two), Ok(()));
    assert!(apart(&[&zero[..], &two].concat()).is_err());
    refused(
        one_behind_the_other(&zero, &[239], &two),
        "set 1 uses unit 239, in which a request of set 0 stays",
    );
    refused(
        one_behind_the_other(&zero, &[240], &[one(239, &[178], 238)]),
        "set 0 writes unit 239, from which a request of set 1",
    );
}

/// A last state in a unit that another request goes on from, or that another one writes.
#[test]
fn two_requests_have_no_unit_between_them() {
    let mut all = right();
    all[0].leaves = 13;
    refused(
        apart(&all),
        "request 0 writes its last state into unit 13, from which request 2 goes on",
    );
    let mut all = right();
    all[0].leaves = 12;
    refused(
        apart(&all),
        "request 0 writes its last state into unit 12, from which request 1 goes on",
    );
}

#[test]
fn a_word_that_is_not_the_steps_is_refused() {
    let cut = |c: [u32; 5]| Tables {
        cut: Some(c.to_vec()),
        ..kept()
    };
    refused(
        of_tables(&cut([0, 70, 70, 208, 210]), &STEP),
        "request 0: a state in front of row 70 of the record",
    );
    refused(
        of_tables(&cut([0, 63, 70, 208, 210]), &STEP),
        "behind 127 of its rows, which is no page's end",
    );
    refused(
        of_tables(&cut([0, 64, 69, 208, 210]), &STEP),
        "request 1: a state in front of row 69 of the record",
    );
    refused(
        of_tables(&cut([1, 64, 70, 208, 210]), &STEP),
        "the places of the states on the way",
    );
    refused(
        of_tables(
            &Tables {
                has: vec![1, 1, 1, 0],
                ..kept()
            },
            &STEP,
        ),
        "request 1 has 0 rows",
    );
    refused(
        of_tables(
            &Tables {
                from: vec![0, 12, 13, 0],
                ..kept()
            },
            &STEP,
        ),
        "request 0 is given unit 0",
    );
    refused(
        of_tables(
            &Tables {
                to: vec![31, 0, 33, 0, 21, 12],
                ..kept()
            },
            &STEP,
        ),
        "the table to has 6 words",
    );
}

/// **A fault stays inside the graph that it is made in**, where a step has several: in the first
/// one, in the second and at the border between them, with a call less, as many, and one more.
#[test]
fn a_fault_changes_one_graph() {
    let calls = [5, 3];
    assert_eq!(
        [0, 4, 5, 7, 8].map(|i| graph_of(&calls, i)),
        [
            Some((0, 0, 5)),
            Some((0, 0, 5)),
            Some((1, 5, 8)),
            Some((1, 5, 8)),
            None
        ]
    );
    for (now, first, second) in [(7, 0..4, 5..7), (8, 0..5, 5..8), (9, 0..6, 5..9)] {
        for i in [0, 4] {
            assert_eq!(
                changed_graph(&calls, i, now),
                Some((0, first.clone())),
                "call {i} of {now}"
            );
        }
        for i in [5, 7] {
            assert_eq!(
                changed_graph(&calls, i, now),
                Some((1, second.clone())),
                "call {i} of {now}"
            );
        }
    }
    // The only call of the second graph left out: no graph is left to launch.
    assert_eq!(changed_graph(&[5, 1], 5, 5), None);
    assert_eq!(changed_graph(&calls, 8, 8), None);
}

/// **The tables of the states on the way go by their store's whole number**, and are there only
/// where that store has a table of cuts: a store of pages with a sliding window has a table
/// `listed` too.
#[test]
fn the_list_of_a_window_is_no_list_of_states() {
    let of = |names: &[&str]| on_the_way(names.iter().copied());
    let window = [
        "Shared(\"starts\")",
        "Shared(\"lens\")",
        "Shared(\"starts.1\")",
        "Shared(\"listed.1\")",
    ];
    assert_eq!(of(&window).unwrap(), [""; 0]);
    let states = [
        "Shared(\"cut.2\")",
        "Shared(\"listed.2\")",
        "Shared(\"entry.2\")",
        "Shared(\"to.2\")",
    ];
    assert_eq!(of(&[&window[..], &states].concat()).unwrap(), states[..3]);
    // A plan whose kernels take fewer of them.
    assert_eq!(
        of(&["Shared(\"cut.1\")", "Shared(\"listed.1\")"])
            .unwrap()
            .len(),
        2
    );
    refused(
        of(&["Shared(\"cut.10\")"]),
        "a store that this program does not know",
    );
}
