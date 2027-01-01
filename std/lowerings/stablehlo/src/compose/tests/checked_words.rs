//! V4's table of the experts that its first layers name for a token: 64-bit numbers between two
//! bounds, which lie in an array of i32 as pairs of words, the low one first. What the check says
//! of its own text, and of contracts that the text is not right for.
use super::super::view::linear;
use super::by_hand::Hand;
use super::case;
use super::rows::each_row;
use crate::cases::shown;
use crate::ir::Element::{I32, I64};

/// The words of V4, and the experts that the table names for each.
const WORDS: usize = 129_280;
const NAMED: usize = 6;

/// A look-up of `rows` tokens in the table, its numbers by the format with the bounds of 256
/// experts.
fn named(rows: usize) -> Hand {
    let mut h = Hand::new(rows as i64, 0);
    let (rows, count) = (rows as u64, (WORDS * NAMED) as i64);
    let (tokens, table) = (
        h.array(I32, &[rows]),
        h.array(I32, &[WORDS as u64, 2 * NAMED as u64]),
    );
    let out = h.array(I32, &[rows, NAMED as u64]);
    let token = h.row(tokens, I32, 1);
    let of = h.shared(table, I64, 0, count);
    h.read_last_as(BOUNDED);
    let words = [1, WORDS as u64, NAMED as u64];
    let found = h.node("coral/lookup", &words, &[token, of], NAMED as i64);
    h.store(out, I32, NAMED as i64, found);
    h
}

const BOUNDED: &str = "coral/i64-within";

/// At V4's own size and both steps the text has no number of 64 bits, takes whole rows of pairs and
/// then the low words, and nothing is refused of it.
#[test]
fn the_named_experts_of_v4_are_right() {
    let name = |word: usize, at: usize| (word * 7 + at * 41) % 256;
    let table: Vec<f64> = (0..WORDS * NAMED)
        .flat_map(|i| [name(i / NAMED, i % NAMED) as f64, 0.0])
        .collect();
    for rows in [32, 1_024] {
        let h = named(rows);
        assert_eq!(format!("{:?}", h.checked(&h, 1)), "[]");
        let module = h.module().expect("a look-up");
        let text = shown(&module);
        assert!(!text.contains("xi64>"), "a number of 64 bits:\n{text}");
        let of: Vec<usize> = (0..rows).map(|t| (t * 50_021 + 11) % WORDS).collect();
        let found = each_row(rows, |t| {
            (0..NAMED).map(|at| name(of[t], at) as f64).collect()
        });
        let of = of.iter().map(|t| *t as f64).collect();
        let case_of = format!("unit-lookup-in-words-{rows}");
        case(&case_of, &module, &[of, table.clone()], &[found], 0.0);
    }
}

/// The same text for another contract is refused, by the name of what is wrong: a greatest number
/// of 2^31, whose low word is negative; numbers without bounds, whose high words may be anything,
/// and a row with one word; a port that leaves a row out, or begins at the second number; one of
/// 32-bit numbers, for which the array has twice as many; and another buffer.
#[test]
fn other_ports_than_pairs_of_words_are_refused() {
    let h = named(32);
    let said = |change: &dyn Fn(&mut Hand)| {
        let mut asked = h.clone();
        change(&mut asked);
        format!("{:?}", h.checked(&asked, 1))
    };
    let refused = |why: &str, change: &dyn Fn(&mut Hand)| {
        let said = said(change);
        assert!(said.contains(why), "{why}: {said}");
    };
    refused("numbers of 2^31 or more", &|h| {
        // The row behind it is of numbers up to 2^31.
        h.contract.inputs[1].view.codec += 1;
    });
    let unbounded = "gives its numbers no bounds";
    refused(unbounded, &|h| h.read_last_as("coral/i64"));
    // The row behind that one has one word.
    refused(unbounded, &|h| h.contract.inputs[1].view.codec += 2);
    let whole = "not the port's whole array, two words a number";
    let count = (WORDS * NAMED) as i64;
    refused(whole, &|h| {
        let view = &mut h.contract.inputs[1].view;
        view.bounds[2] = linear(count - NAMED as i64, &[]);
    });
    refused(whole, &|h| {
        let view = &mut h.contract.inputs[1].view;
        view.cells[0].offset.linear.constant += 8;
        view.bounds[2] = linear(count - 1, &[]);
    });
    refused("other numbers than those of 64 bits", &|h| {
        h.contract.inputs[1].view.cells[0].width = 4;
    });
    refused("another buffer than the port's", &|h| {
        let other = h.contract.inputs[0].view.cells[0].buffer;
        h.contract.inputs[1].view.cells[0].buffer = other;
    });
}
