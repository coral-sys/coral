//! The host's list of the rows that close a block: the facts that make it one are found in the form
//! in which the contracts write them, and where one is missing, or says another thing, the check
//! says what nobody promises.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, LIVE, REQUESTS};
use crate::checked::attended::step::TablesSeen;
use crate::checked::bytes::named::Lies;
use crate::checked::closed::ClosedSeen;
use crate::checked::closing::{asks_closing, ClosingSeen};
use crate::ir::Element;
use coral_plan_schema::data::{AffineWire, AssertWire, LinearWire, WordKindWire, WordWire};
use coral_plan_schema::ids::BufferIxWire;

/// The buffers of the tables.
const LENS: u64 = 0;
const STARTS: u64 = 1;
const CLOSED: u64 = 2;
const WHICH: u64 = 3;
const NTH: u64 = 4;
/// The positions of a block, the rows of a step and the entries of the list.
const BLOCK: i64 = 4;
const ROWS: i64 = 32;
const ENTRIES: i64 = 16;

fn lies(buffer: u64) -> Lies {
    Lies {
        buffer: BufferIxWire(buffer),
        first: 0,
        element: Element::I32,
    }
}

/// Number `further` places behind coordinate `d` of a table.
fn at(buffer: u64, further: i64, d: u64) -> WordWire {
    word(
        BufferIxWire(buffer),
        WordKindWire::I32,
        further,
        &[(1, dim(d))],
    )
}

fn fact(bounds: Vec<LinearWire>, guards: Vec<AffineWire>, conclusion: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    }
}

/// The nine facts for blocks of `k`, in the order of the contracts' part, but the one that a listed
/// row closes a block, which the check does not ask.
fn facts(k: i64) -> Vec<AssertWire> {
    let (rows, entries) = (linear(ROWS, &[]), linear(ENTRIES, &[]));
    let live = linear(0, &[(1, LIVE)]);
    let own = [
        sum(0, &[(1, dim(0))], &[(-1, at(STARTS, 0, 1))]),
        sum(-1, &[(-1, dim(0))], &[(1, at(STARTS, 1, 1))]),
    ];
    // As V4's contract has it: the closed blocks stand first.
    let closes = [
        (k, at(CLOSED, 0, 0)),
        (-1, at(LENS, 0, 1)),
        (1, at(STARTS, 1, 1)),
    ];
    let closes = sum(-1, &[(-1, dim(0))], &closes);
    // The number of row `t` less `k`, and the row of entry `k` less `t`; and both the other way.
    let number = |sign: i64| sum(0, &[(-sign, dim(1))], &[(sign, at(NTH, 0, 0))]);
    let row = |sign: i64| sum(0, &[(-sign, dim(0))], &[(sign, at(WHICH, 0, 1))]);
    let pair = |guards: [AffineWire; 2], conclusion| {
        fact(
            vec![live.clone(), entries.clone()],
            guards.to_vec(),
            conclusion,
        )
    };
    let (numbered, listed) = ([number(1), number(-1)], [row(1), row(-1)]);
    vec![
        fact(
            vec![entries.clone()],
            vec![],
            sum(1, &[], &[(1, at(WHICH, 0, 0))]),
        ),
        fact(
            vec![entries.clone()],
            vec![],
            sum(-1, &[(1, LIVE)], &[(-1, at(WHICH, 0, 0))]),
        ),
        fact(
            vec![rows.clone()],
            vec![],
            sum(1, &[], &[(1, at(NTH, 0, 0))]),
        ),
        fact(
            vec![rows],
            vec![],
            sum(ENTRIES - 1, &[], &[(-1, at(NTH, 0, 0))]),
        ),
        fact(
            vec![live.clone(), linear(0, &[(1, REQUESTS)])],
            [&own[..], &[closes]].concat(),
            sum(0, &[], &[(1, at(NTH, 0, 0))]),
        ),
        pair(numbered.clone(), row(-1)),
        pair(numbered, row(1)),
        pair(listed.clone(), number(1)),
        pair(listed, number(-1)),
    ]
}

fn asked(all: &Vec<AssertWire>, block: u64, many: u64) -> Result<(), &'static str> {
    let t = TablesSeen {
        lens: lies(LENS),
        starts: lies(STARTS),
        table: lies(STARTS),
        slots: lies(STARTS),
        rows: 0,
        served: 1,
        pages: 1,
        requests: 8,
        listed: 1,
        page: 1,
    };
    let c = ClosedSeen {
        up_to: lies(CLOSED),
        before: lies(CLOSED),
        block,
        rows: ROWS as u64,
    };
    let l = ClosingSeen {
        which: lies(WHICH),
        nth: lies(NTH),
        many,
        rows: ROWS as u64,
    };
    asks_closing(all, (&t, &c), &l)
}

const LIVE_ROWS: &str = "a list of closing rows that may name a row that is not live";
const BEHIND: &str = "a closing row whose number may be behind the list";
const NO_NUMBER: &str = "a row that closes a block may have no number";
const ELSEWHERE: &str = "a closing row that may not stand at its number in the list";
const TWICE: &str = "a row that may stand in the list twice";

#[test]
fn the_facts_of_both_lists_are_found() {
    assert_eq!(asked(&facts(BLOCK), 4, 16), Ok(()));
    // The list for blocks of 128 stands beside that for blocks of 4, in the same tables here.
    let both = [facts(128), facts(BLOCK)].concat();
    assert_eq!(
        (asked(&both, 4, 16), asked(&both, 128, 16)),
        (Ok(()), Ok(()))
    );
}

#[test]
fn a_fact_of_the_list_that_is_left_out_is_named() {
    let why = [
        LIVE_ROWS, LIVE_ROWS, BEHIND, BEHIND, NO_NUMBER, ELSEWHERE, ELSEWHERE, TWICE, TWICE,
    ];
    for (left_out, why) in why.iter().enumerate() {
        let mut all = facts(BLOCK);
        all.remove(left_out);
        assert_eq!(asked(&all, 4, 16), Err(*why), "fact {left_out}");
    }
}

#[test]
fn a_list_for_other_blocks_or_of_another_length_is_refused() {
    assert_eq!(asked(&facts(128), 4, 16), Err(NO_NUMBER));
    assert_eq!(asked(&facts(BLOCK), 4, 15), Err(LIVE_ROWS));
    let none = "blocks of no position, or of more than an i32 counts";
    assert_eq!(asked(&facts(BLOCK), 0, 16), Err(none));
    // The facts of the list exchanged: an entry's row for a row's number.
    let mut all = facts(BLOCK);
    all.truncate(7);
    let again = all[5].clone();
    all.extend([again.clone(), again]);
    assert_eq!(asked(&all, 4, 16), Err(TWICE));
}
