//! **One card's part of a look-up in a table that two cards share** (`embed_rows`) and the scale
//! behind their sum (`scale_rows`), held against the numbers worked out by hand: card `r` holds the
//! rows from `r * 131,104` on, 5,376 numbers of two bytes each.
//!
//! A contract that names one run of rows in its operator and another in its launch is a true
//! contract of no kernel, and no proof sees it (trust assumption `kernel-declarations`). So each
//! such mistake is planted here and has to be named.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_kernel_mi210::contracts::rows::embed::embed_rows;
use coral_kernel_mi210::contracts::rows::embed_scaled::scale_rows;
use coral_plan_schema::data::{ArgWire, ContractWire, OperandWire};
use coral_plan_schema::ids::ParamIxWire;

/// The rows of a step that is asked, the rows of the table on one card, the numbers of a row.
const ROWS: i64 = 8;
const HALF: i64 = 131_104;
const WIDTH: i64 = 5376;

/// A contract with its one operator and the operator's words.
struct Said {
    contract: ContractWire,
    op: (&'static str, Vec<Option<i64>>),
}

macro_rules! said {
    ($row:expr) => {{
        let row = $row.expect("a row");
        let mut ops: Vec<_> = row.ops().expect("operators").into_iter().collect();
        assert_eq!(ops.len(), 1, "one operator");
        let (_, id, words, _) = ops.remove(0);
        Said {
            contract: row.contract().expect("a contract"),
            op: (id, words.into_iter().map(|w| w.map(|w| w as i64)).collect()),
        }
    }};
}

fn part(card: usize) -> Said {
    said!(embed_rows::variant(card, ParamIxWire(0), ROWS as usize))
}

fn some(w: &[i64]) -> Vec<Option<i64>> {
    w.iter().map(|w| Some(*w)).collect()
}

/// The words of the launch that are numbers, in their order.
fn numbers(c: &mut ContractWire) -> Vec<&mut i64> {
    let args = c
        .events
        .iter_mut()
        .flat_map(|e| &mut e.launches)
        .flat_map(|l| &mut l.args);
    args.filter_map(|a| match a {
        ArgWire::Scalar { value, .. } if value.linear.terms.is_empty() => {
            Some(&mut value.linear.constant)
        }
        _ => None,
    })
    .collect()
}

/// What is wrong with `s` for `card`.
fn wrong(s: &mut Said, card: i64) -> Vec<&'static str> {
    let mut out = vec![];
    if s.op != ("coral/lookup-rows", some(&[1, HALF, WIDTH, card * HALF])) {
        out.push("the rows of its operator");
    }
    let given: Vec<i64> = numbers(&mut s.contract).into_iter().map(|n| *n).collect();
    if given != [ROWS, WIDTH, card * HALF, HALF] {
        out.push("the rows that its launch is given");
    }
    let OperandWire::Input(table) = s.contract.body[0].args[1] else {
        panic!("the table is an input")
    };
    let view = &s.contract.inputs[table as usize].view;
    if view.bounds[2].constant != HALF * WIDTH || view.cells[0].width != 2 {
        out.push("the numbers that the card holds");
    }
    out
}

#[test]
fn each_card_looks_up_in_its_own_rows() {
    for card in [0, 1] {
        assert_eq!(
            wrong(&mut part(card), card as i64),
            Vec::<&str>::new(),
            "card {card}"
        );
    }
}

/// Planted, one at a time: the other card's first row, one row further, and as many rows as the
/// whole table has.
#[test]
fn another_run_of_rows_is_named() {
    for card in [0i64, 1] {
        for first in [(1 - card) * HALF, card * HALF + 1] {
            let mut s = part(card as usize);
            *numbers(&mut s.contract)[2] = first;
            assert_eq!(
                wrong(&mut s, card),
                ["the rows that its launch is given"],
                "card {card}, from {first}"
            );
            let mut s = part(card as usize);
            s.op.1[3] = Some(first);
            assert_eq!(
                wrong(&mut s, card),
                ["the rows of its operator"],
                "card {card}, from {first}"
            );
        }
        let mut s = part(card as usize);
        *numbers(&mut s.contract)[3] = 2 * HALF;
        assert_eq!(
            wrong(&mut s, card),
            ["the rows that its launch is given"],
            "card {card}, the whole table"
        );
    }
}

/// The scale is 147 / 2, the number that the build has: 73.5 is the root of the width as a bf16. It
/// is stored where it was read.
#[test]
fn the_scale_behind_the_sum_is_that_of_the_model() {
    let mut s = said!(scale_rows::variant(0, ParamIxWire(0), ROWS as usize));
    assert_eq!(s.op, ("coral/scale", some(&[WIDTH, 147, 2, 0])));
    assert_eq!(
        numbers(&mut s.contract)
            .into_iter()
            .map(|n| *n)
            .collect::<Vec<_>>(),
        [ROWS, WIDTH]
    );
    let (read, written) = (
        &s.contract.inputs[0].view.cells[0],
        &s.contract.outputs[0].view.cells[0],
    );
    assert_eq!(
        (read.buffer, &read.offset, read.width),
        (written.buffer, &written.offset, written.width)
    );
}
