//! **Programs that read each value twice, forty times over.** There are 2^40 ways through them, so
//! a walk that goes back along each does not come to its end. The bounds are on what the walk
//! wrote, and not on a time.
use super::{nothing_seen, Seen};
use crate::known_numbers::WalkEnds;
use crate::lines::{BinaryOp, Comparison, Line, Number, ProgramText, ProgramValue, Reduction};
use crate::places::{constant, digit, DigitNeed, KnownRanges};
use crate::walk::EntryTable;
use crate::written_out::write_once;
use coral_tpu_words::shapes::Element;

/// How often each program doubles.
const DEEP: usize = 40;
const LONG: u64 = 4;

fn whole(size: u64) -> Line {
    Line::Constant(Number::Whole { minus: false, size })
}

/// A program of one argument of `LONG` whole numbers; `add` puts lines behind it.
struct Lines(Vec<ProgramValue>);

impl Lines {
    fn new() -> Lines {
        let mut all = Lines(vec![]);
        all.add(Element::I32, &[LONG], Line::Argument(0));
        all
    }

    fn add(&mut self, element: Element, shape: &[u64], line: Line) -> usize {
        let shape = shape.to_vec();
        self.0.push(ProgramValue {
            element,
            shape,
            line,
        });
        self.0.len() - 1
    }

    fn two(&mut self, op: BinaryOp, x: usize, y: usize) -> usize {
        let shape = self.0[x].shape.clone();
        self.add(Element::I32, &shape, Line::Binary(op, x, y))
    }

    /// The sum over `n` copies of value `x`, each at a place of its own.
    fn summed(&mut self, x: usize, n: u64) -> usize {
        let wide = self.add(Element::I32, &[LONG, n], Line::Broadcast { x, to: vec![0] });
        let (by, dims) = (Reduction::Add, vec![1]);
        self.add(Element::I32, &[LONG], Line::Reduce { x: wide, by, dims })
    }

    /// The walk of value `v` at each of its places: its answer, the entries, and what it remembers.
    fn walk(self, v: usize) -> (Result<usize, DigitNeed>, EntryTable, Seen) {
        let t = ProgramText {
            chips: 2,
            into: vec![None],
            values: self.0,
            results: vec![],
            kernels: vec![],
        };
        let ends = WalkEnds {
            stops: vec![false; t.values.len()],
            known: vec![],
        };
        let mut table = EntryTable {
            entries: vec![],
            named: vec![],
        };
        let mut ranges = KnownRanges {
            digits: vec![LONG],
            words: vec![],
        };
        let mut seen = nothing_seen();
        let (chip, place) = (constant(0), vec![digit(0)]);
        let at = (&chip, place.as_slice());
        let n = write_once(&t, &ends, &mut table, &mut ranges, v, at, &mut seen);
        (n, table, seen)
    }
}

/// Guard: the look-up of an element before its line.
#[test]
fn a_value_that_is_read_twice_is_written_once() {
    let mut t = Lines::new();
    let mut v = 0;
    for _ in 0..DEEP {
        v = t.two(BinaryOp::Add, v, v);
    }
    let (n, table, seen) = t.walk(v);
    assert!(n.is_ok());
    assert_eq!(
        (table.entries.len(), seen.entries.len()),
        (DEEP + 1, DEEP + 1)
    );
}

/// The same through lines that move, compare and choose.
#[test]
fn so_it_is_through_moves_and_choices() {
    let mut t = Lines::new();
    let zero = t.add(Element::I32, &[LONG], whole(0));
    let mut v = 0;
    for _ in 0..DEEP {
        let below = t.add(
            Element::Bool,
            &[LONG],
            Line::Compare(Comparison::Lt, v, zero),
        );
        let moved = t.add(Element::I32, &[LONG], Line::Reshape(v));
        v = t.add(Element::I32, &[LONG], Line::Select(below, moved, v));
    }
    let (n, table, seen) = t.walk(v);
    assert!(n.is_ok());
    assert!(
        table.entries.len() <= 2 * DEEP + 2,
        "{}",
        table.entries.len()
    );
    assert!(seen.entries.len() <= 3 * DEEP + 2, "{}", seen.entries.len());
}

/// Guard: the look-up of a number that is a place. Each number is read three times: `(v + v) - v`.
#[test]
fn a_number_that_names_a_row_is_told_once() {
    let mut t = Lines::new();
    // Of a row's own number it is known that it is one of the rows.
    let mut v = t.add(Element::I32, &[LONG], Line::Iota { dim: 0 });
    for _ in 0..DEEP {
        let twice = t.two(BinaryOp::Add, v, v);
        v = t.two(BinaryOp::Subtract, twice, v);
    }
    let list = t.add(Element::I32, &[LONG, 1], Line::Reshape(v));
    let rows = t.add(Element::I32, &[LONG, 1], Line::Iota { dim: 0 });
    let taken = t.add(
        Element::I32,
        &[LONG, 1],
        Line::TakeRows { x: rows, at: list },
    );
    let last = t.add(Element::I32, &[LONG], Line::Reshape(taken));
    let (n, _, seen) = t.walk(last);
    assert!(n.is_ok());
    assert!(seen.told.len() >= DEEP, "the walk came to the numbers");
    assert!(seen.told.len() <= 2 * DEEP + 4, "{}", seen.told.len());
}

/// **A sum is refused, and by its value**: here forty of them inside each other, of two lengths
/// each, and the walk comes to the last one first.
#[test]
fn a_sum_is_refused_by_its_value() {
    let mut t = Lines::new();
    let mut v = 0;
    for _ in 0..DEEP {
        let (a, b) = (t.summed(v, 2), t.summed(v, 3));
        v = t.two(BinaryOp::Add, a, b);
    }
    // The first operand of the last line: behind it stand the second one and its broadcast.
    let first = v - 3;
    let (n, table, _) = t.walk(v);
    assert!(matches!(n, Err(DigitNeed::Sum(at)) if at == first));
    assert!(table.entries.is_empty());
}

/// Guard: each entry of a choice is asked once whether it is a truth value.
#[test]
fn a_truth_that_is_chosen_from_itself_is_asked_once() {
    let mut t = Lines::new();
    let below = t.add(Element::Bool, &[LONG], Line::Compare(Comparison::Lt, 0, 0));
    let mut v = below;
    for _ in 0..DEEP {
        v = t.add(Element::Bool, &[LONG], Line::Select(below, v, v));
    }
    let last = t.add(Element::I32, &[LONG], Line::Select(v, 0, 0));
    assert!(t.walk(last).0.is_ok());
}
