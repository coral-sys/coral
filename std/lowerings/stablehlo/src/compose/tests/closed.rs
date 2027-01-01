//! The host's two tables of closed blocks: the facts that make each number the quotient are found
//! in the form in which the contracts write them, and where one is missing, one too wide or of
//! blocks of another length, the check says which side of which number nobody promises.
use super::super::view::{linear, sum, word};
use super::attention::C;
use super::by_hand::{dim, plain, LIVE, REQUESTS};
use super::paged_window::{By, BY};
use crate::checked::attended::step::TablesSeen;
use crate::checked::bytes::named::Lies;
use crate::checked::closed::{asks_closed, ClosedSeen};
use crate::checked::entries::asked::{check_entries_asked, AskedBeside};
use crate::checked::entries::EntriesSeen;
use crate::ir::Element;
use coral_plan_schema::data::{AffineWire, AssertWire, WordKindWire, WordWire};
use coral_plan_schema::ids::BufferIxWire;

/// The buffers of the tables.
pub(super) const LENS: u64 = 0;
pub(super) const STARTS: u64 = 1;
pub(super) const UP_TO: u64 = 2;
pub(super) const BEFORE: u64 = 3;
/// The positions of a block.
const BLOCK: i64 = 4;
/// The rows of a step.
pub(super) const ROWS: i64 = 32;

fn lies(buffer: u64) -> Lies {
    Lies {
        buffer: BufferIxWire(buffer),
        first: 0,
        element: Element::I32,
    }
}

fn tables() -> TablesSeen {
    TablesSeen {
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

/// Of each live row of its request, which the guards name: this sum is not below 0.
fn of_rows(conclusion: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: 2,
        bounds: vec![linear(0, &[(1, LIVE)]), linear(0, &[(1, REQUESTS)])],
        guards: vec![
            sum(0, &[(1, dim(0))], &[(-1, at(STARTS, 0, 1))]),
            sum(-1, &[(-1, dim(0))], &[(1, at(STARTS, 1, 1))]),
        ],
        conclusion,
    }
}

/// Of each live request.
fn of_requests(conclusion: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(0, &[(1, REQUESTS)])],
        guards: vec![],
        conclusion,
    }
}

/// Of each row past the live ones: no block is closed there.
fn past() -> AssertWire {
    let row = [(1, dim(0)), (1, LIVE)];
    let word = word(BufferIxWire(UP_TO), WordKindWire::I32, 0, &row);
    AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(ROWS, &[(-1, LIVE)])],
        guards: vec![],
        conclusion: sum(0, &[], &[(-1, word)]),
    }
}

/// The five facts for blocks of `k`; `wide` makes both upper sides that much wider.
fn facts(k: i64, wide: i64) -> Vec<AssertWire> {
    let row = |sign: i64, constant| {
        let words = [
            (sign, at(LENS, 0, 1)),
            (-sign, at(STARTS, 1, 1)),
            (-sign * k, at(UP_TO, 0, 0)),
        ];
        of_rows(sum(constant, &[(sign, dim(0))], &words))
    };
    let request = |sign: i64, constant| {
        let mut words = [
            (sign, at(LENS, 0, 0)),
            (-sign, at(STARTS, 1, 0)),
            (sign, at(STARTS, 0, 0)),
            (-sign * k, at(BEFORE, 0, 0)),
        ];
        // `len - next + start < k * before + k`: the contracts have the larger side's word first.
        if sign < 0 {
            words.rotate_right(1);
        }
        of_requests(sum(constant, &[], &words))
    };
    vec![
        row(1, 1),
        row(-1, k - 2 + wide),
        request(1, 0),
        request(-1, k - 1 + wide),
        past(),
    ]
}

fn asked(all: &Vec<AssertWire>, block: u64) -> Result<(), &'static str> {
    let c = ClosedSeen {
        up_to: lies(UP_TO),
        before: lies(BEFORE),
        block,
        rows: ROWS as u64,
    };
    asks_closed(all, &tables(), &c)
}

const SIDES: [&str; 5] = [
    "closed blocks that may be more than the positions of a row fill",
    "closed blocks of which one that a row has closed may be missing",
    "closed blocks that may be more than a request had positions for",
    "closed blocks of which one that a request had may be missing",
    "closed blocks of a row that is not live",
];

#[test]
fn the_facts_of_both_lengths_are_found() {
    assert_eq!(asked(&facts(BLOCK, 0), 4), Ok(()));
    let both = [facts(BLOCK, 0), facts(128, 0)].concat();
    assert_eq!((asked(&both, 4), asked(&both, 128)), (Ok(()), Ok(())));
}

#[test]
fn a_side_that_no_fact_says_is_named() {
    for (left_out, why) in SIDES.iter().enumerate() {
        let mut all = facts(BLOCK, 0);
        all.remove(left_out);
        assert_eq!(asked(&all, 4), Err(*why));
    }
}

#[test]
fn facts_that_say_another_number_are_refused() {
    // One position more, so that a closed block may be missing; and blocks of another length.
    assert_eq!(asked(&facts(BLOCK, 1), 4), Err(SIDES[1]));
    assert_eq!(asked(&facts(128, 0), 4), Err(SIDES[0]));
    // The blocks closed before the row, for those with it: the sum lacks the row's own position.
    let mut all = facts(BLOCK, 0);
    if let AssertWire::AllHold { conclusion, .. } = &mut all[0] {
        conclusion.linear = plain(0, &[(1, dim(0))]).linear;
    }
    assert_eq!(asked(&all, 4), Err(SIDES[0]));
    let none = "blocks of no position, or of more than an i32 counts";
    assert_eq!(asked(&facts(BLOCK, 0), 0), Err(none));
}

/// The requests that the tables of a small step have, and pages of entries that each lists.
pub(super) const TABLED: u64 = 2;
const LISTED: usize = 3;
/// The pages of each request's entries.
pub(super) const TABLE: u64 = 9;

/// The tables of entries, two a page, of blocks of two positions.
fn entries() -> EntriesSeen {
    EntriesSeen {
        table: lies(TABLE),
        starts: lies(STARTS),
        closed: lies(UP_TO),
        rows: 0,
        served: 1,
        requests: TABLED,
        listed: LISTED as u64,
        pages: 6,
        page: C as u64 / 2,
    }
}

const BESIDE: AskedBeside = AskedBeside {
    lens: Lies {
        buffer: BufferIxWire(LENS),
        first: 0,
        element: Element::I32,
    },
    pages: 2,
    before: Lies {
        buffer: BufferIxWire(BEFORE),
        first: 0,
        element: Element::I32,
    },
    block: 2,
    rows: ROWS as u64,
};

/// What a contract that reads entries asks of its launch, whose requests list so many pages: the
/// tables' own facts, that no live request is shorter than its rows here, and the closed blocks.
pub(super) fn of_entries(lists: usize) -> Vec<AssertWire> {
    let by = By {
        table: BufferIxWire(TABLE),
        listed: BufferIxWire(LENS),
        starts: BufferIxWire(STARTS),
        lists,
        ..BY
    };
    let had = [
        (1, at(LENS, 0, 0)),
        (-1, at(STARTS, 1, 0)),
        (1, at(STARTS, 0, 0)),
    ];
    let some = of_requests(sum(0, &[], &had));
    [by.of_requests(), vec![some], facts(2, 0)].concat()
}

#[test]
fn the_facts_make_the_tables_of_entries_right() {
    let (all, t) = (of_entries(LISTED), entries());
    assert_eq!(check_entries_asked(&all, &t, &BESIDE), Ok(()));
    // Without any one of them it is not said.
    for left_out in 0..all.len() {
        let mut all = all.clone();
        all.remove(left_out);
        let said = check_entries_asked(&all, &t, &BESIDE);
        assert!(said.is_err(), "{left_out}");
    }
    let pages = "a contract that does not say that the entries' pages are the pool's";
    let other = EntriesSeen {
        table: lies(UP_TO),
        ..t
    };
    assert_eq!(check_entries_asked(&all, &other, &BESIDE), Err(pages));
    // A page of more entries than the lengths have room for, and blocks of another length.
    let long = "a contract that does not say how long the requests are";
    let wider = EntriesSeen { page: 3, ..t };
    assert_eq!(check_entries_asked(&all, &wider, &BESIDE), Err(long));
    let longer = AskedBeside { block: 4, ..BESIDE };
    let halves = EntriesSeen { page: 1, ..t };
    assert_eq!(check_entries_asked(&all, &halves, &longer), Err(SIDES[0]));
}
