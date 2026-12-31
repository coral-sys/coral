//! **The cache write for tables whose old pages have left**: what it asks of a step, on a step
//! where a page that one request gave back is another's now. `catalog/h5376.rs` and
//! `catalog/picture.rs` serve it.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::paged::{PAGES, REQUESTS, ROWS, SLOTS};
use common::step::Step;
use coral_kernel_mi210::contracts::paged::kv_write::kv_write;
use coral_kernel_mi210::contracts::paged::kv_write_slid::kv_write_slid;
use coral_kernel_mi210::pools::MOST_PAGES;
use coral_plan_schema::data::*;
use std::collections::BTreeMap;

/// The entries of a request's row of the table.
const WIDTH: usize = 8192;

/// The facts of a contract, and the numbers of its buffers by their names.
type Asked = (Vec<AssertWire>, Vec<(u64, &'static str)>);

/// What the contract asks at 4 rows and 4 requests. Each contract has a row type of its own.
macro_rules! asked {
    ($contract:ident, $row:expr) => {{
        let row = $contract::variant($row, ROWS, 4, REQUESTS, 4, PAGES, MOST_PAGES, SLOTS)
            .expect("a row");
        let names = row
            .buffers()
            .expect("its buffers")
            .iter()
            .map(|b| (b.0 .0, b.1))
            .collect();
        (
            row.contract().expect("a contract").events.remove(0).int_pre,
            names,
        )
    }};
}

/// Request 0 has 33 positions and writes the last of them; its first page has left, so its row of
/// the table lists pages 5 and 6 for positions 16 to 32. The page that left is page 3, and request
/// 1 has it now: it writes its second position there. `slots` are the pool rows of the two token
/// rows, `first` the first page that each request lists.
fn step(names: &[(u64, &'static str)], slots: [i64; 2], first: [i64; 2]) -> Step {
    let mut table = vec![0; 4 * WIDTH];
    (table[0], table[1], table[WIDTH]) = (5, 6, 3);
    let words = |name: &str| match name {
        "slots" => vec![slots[0], slots[1], -1, -1],
        "table" => table.clone(),
        "lens" => vec![33, 2, 0, 0],
        "starts" => vec![0, 1, 2, 2, 2],
        "first" => vec![first[0], first[1], 0, 0],
        _ => vec![],
    };
    Step {
        params: BTreeMap::from([(ROWS.0, 2), (REQUESTS.0, 2), (PAGES.0, 8), (SLOTS.0, 4)]),
        words: names.iter().map(|(b, name)| (*b, words(name))).collect(),
    }
}

/// How many facts of each kind are false of the step: that rows are apart from the older ones, and
/// the others.
fn wrong((facts, names): &Asked, slots: [i64; 2], first: [i64; 2]) -> [usize; 2] {
    let step = step(names, slots, first);
    let of = |apart: bool| {
        let kind = facts
            .iter()
            .filter(|f| matches!(f, AssertWire::Apart { .. }) == apart);
        kind.filter(|f| !step.holds(f)).count()
    };
    [of(true), of(false)]
}

/// The rows of pool where the two requests' positions belong: row 0 of page 6, row 1 of page 3.
const RIGHT: [i64; 2] = [6 * 16, 3 * 16 + 1];

#[test]
fn a_step_after_a_page_has_left_holds_every_fact() {
    assert_eq!(wrong(&asked!(kv_write_slid, 0), RIGHT, [1, 0]), [0, 0]);
}

/// Planted: request 0's row stored at the start of the page that it gave back, where request 1 has
/// its first position.
#[test]
fn a_row_written_to_a_page_that_has_left_is_refused() {
    let [apart, others] = wrong(&asked!(kv_write_slid, 0), [3 * 16, RIGHT[1]], [1, 0]);
    assert_eq!(apart, 1, "the row of another request is written over");
    assert!(
        others > 0,
        "the slot is not the cell of the row's own position"
    );
}

/// Planted: the page that has left is not counted, so the table's second entry stands for the wrong
/// page; and more pages gone than the request had.
#[test]
fn a_wrong_first_page_is_refused() {
    let slid = asked!(kv_write_slid, 0);
    assert!(wrong(&slid, RIGHT, [0, 0])[1] > 0);
    assert!(wrong(&slid, RIGHT, [3, 0])[1] > 0);
    assert!(wrong(&slid, RIGHT, [-1, 0])[1] > 0);
}

/// The write of the tables that keep every page refuses the same step: to it the second entry is
/// the second page.
#[test]
fn the_write_without_a_first_page_refuses_the_step() {
    assert!(wrong(&asked!(kv_write, 2), RIGHT, [1, 0])[1] > 0);
}

/// With no page gone the two writes ask the same of a step.
#[test]
fn with_every_page_listed_the_two_writes_agree() {
    let (all, slid) = (asked!(kv_write, 2), asked!(kv_write_slid, 0));
    // Request 0's last position is on its third page, which the table does not list: page 0 of the
    // pool stands there.
    for slots in [[0, RIGHT[1]], RIGHT, [5 * 16, RIGHT[1]], [3 * 16, RIGHT[1]]] {
        assert_eq!(
            wrong(&all, slots, [0, 0]),
            wrong(&slid, slots, [0, 0]),
            "{slots:?}"
        );
    }
}
