//! **The first operator of a step with a picture states the read of its input `word`.** The kernel
//! is given `at`, which a fact ties to `word`, but the operator computes from `word`. So each byte
//! of `word` that the input shows has to lie in a stated read, for the MI210's contract and the
//! CPU's. Of other contracts this says nothing.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_plan_ir::data::{LinearData, VarData, ViewData};
use coral_plan_kernel_declarations::kernel_of;
use coral_test_contract_answers::{contracts, name_of};
use std::collections::BTreeSet;

/// `l` at the coordinates `d` and the parameters `p`.
fn number(l: &LinearData, d: &[i64], p: &[i64]) -> i64 {
    assert!(l.stride_terms.is_empty(), "a stride");
    let term = |(n, v): &(i64, VarData)| match v {
        VarData::Dim(i) => n * d[usize::try_from(*i).expect("a coordinate")],
        VarData::Param(i) => n * p[usize::try_from(i.0).expect("a parameter")],
        VarData::ItemDiv(_) | VarData::ItemMod(_) => panic!("a place by the item"),
    };
    l.constant + l.terms.iter().map(term).sum::<i64>()
}

/// Every byte of buffer `b` that `v` names, point by point.
fn bytes(v: &ViewData, b: u64, p: &[i64]) -> BTreeSet<i64> {
    let cells: Vec<_> = v.cells.iter().filter(|c| c.buffer.0 == b).collect();
    if cells.is_empty() {
        return BTreeSet::new();
    }
    assert!(v.guards.is_empty(), "a condition");
    let mut points = vec![vec![]];
    for bound in &v.bounds {
        let longer = |d: &Vec<i64>| {
            let d = d.clone();
            (0..number(bound, &d, p)).map(move |x| [&d[..], &[x]].concat())
        };
        points = points.iter().flat_map(longer).collect();
    }
    let mut all = BTreeSet::new();
    for c in cells {
        assert!(c.offset.words.is_empty(), "a place by a word of memory");
        for d in &points {
            let from = number(&c.offset.linear, d, p);
            all.extend(from..from + i64::try_from(c.width).expect("a width"));
        }
    }
    all
}

#[test]
fn each_byte_of_word_that_the_input_shows_is_in_a_stated_read() {
    let of = contracts::ALL.iter().filter(|t| t.1 == "embed_auxiliary");
    let (mut asked, mut missing) = (vec![], vec![]);
    for text in of {
        for row in 0..text.3 {
            for rows in [1, 2, 32] {
                let said = (text.2)(row, &[rows]).expect("the row at this size");
                let word = said.buffers.iter().position(|b| b.name == "word");
                let word = word.expect("a buffer `word`") as u64;
                let x = kernel_of(said).expect("a kernel");
                let live: Vec<i64> = x.params.iter().map(|(_, most)| *most).collect();
                let shown = x.contract.inputs.iter().map(|i| &i.view);
                let shown: BTreeSet<i64> = shown.flat_map(|v| bytes(v, word, &live)).collect();
                let reads = x.contract.events.iter().flat_map(|e| &e.reads);
                let read: BTreeSet<i64> = reads.flat_map(|v| bytes(v, word, &live)).collect();
                assert_eq!(shown.len() as i64, 4 * rows, "a word a row");
                let left = shown.difference(&read).count();
                if left > 0 {
                    missing.push(format!(
                        "{} row {row} at {rows}: the input shows {} bytes of `word`, and {left} of them are in no stated read",
                        name_of(text),
                        shown.len()
                    ));
                }
                asked.push((text.0, row, rows));
            }
        }
    }
    println!("asked: {asked:?}");
    assert!(missing.is_empty(), "{}", missing.join("\n"));
    // One row of the MI210's contract and two of the CPU's, each at three sizes.
    assert_eq!(asked.len(), 9);
}
