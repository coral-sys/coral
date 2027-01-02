//! **One step back through a line that moves elements, and what an entry depends on**, on small
//! programs whose answers are written out here.
use coral_tpu_program::leaves::leaves_of;
use coral_tpu_program::lines::{BinaryOp, Line, ProgramText, ProgramValue};
use coral_tpu_program::places::{digit, DigitNeed, IndexForm, KnownRanges};
use coral_tpu_program::walk::{step_back, EntryTable};
use coral_tpu_program::written::{EntryOp, TableEntry};
use coral_tpu_words::shapes::Element;

fn value(shape: &[u64], line: Line) -> ProgramValue {
    ProgramValue {
        element: Element::F32,
        shape: shape.to_vec(),
        line,
    }
}

/// An argument of 4 by 6 numbers, and the line `line` of it.
fn program(shape: &[u64], line: Line) -> ProgramText {
    ProgramText {
        chips: 8,
        into: vec![None],
        values: vec![value(&[4, 6], Line::Argument(0)), value(shape, line)],
        results: vec![1],
        kernels: vec![],
    }
}

/// A form without words: its constant and its factors.
type Form = (i64, Vec<i64>);

/// Each number of the index.
fn forms(place: &[IndexForm]) -> Vec<Form> {
    let one = |p: &IndexForm| {
        assert!(p.words.is_empty());
        let mut steps = p.steps.clone();
        while steps.last() == Some(&0) {
            steps.pop();
        }
        (p.constant, steps)
    };
    place.iter().map(one).collect()
}

/// Where element (digit 0, digit 1) of the line comes from; digit 2 is the chip.
fn back(t: &ProgramText, digits: &[u64]) -> Result<(Form, Vec<Form>), String> {
    let ranges = KnownRanges {
        digits: digits.to_vec(),
        words: vec![],
    };
    match step_back(t, 1, &digit(2), &[digit(0), digit(1)], &ranges) {
        Ok(Some(from)) => {
            assert_eq!(from.x, 0);
            Ok((forms(&[from.chip]).remove(0), forms(&from.place)))
        }
        Ok(None) => Err("no move".into()),
        Err(DigitNeed::Split { digit, inner }) => Err(format!("digit {digit} in two by {inner}")),
        Err(DigitNeed::Cut { digit, at }) => Err(format!("digit {digit} cut at {at}")),
        Err(DigitNeed::Refused) => Err("refused".into()),
    }
}

#[test]
fn a_move_names_the_operands_element() {
    let chip = (0, vec![0, 0, 1]);
    let turned = program(
        &[6, 4],
        Line::Transpose {
            x: 0,
            from: vec![1, 0],
        },
    );
    let there = vec![(0, vec![0, 1]), (0, vec![1])];
    assert_eq!(back(&turned, &[6, 4, 8]), Ok((chip.clone(), there)));
    let cut = program(
        &[2, 3],
        Line::Slice {
            x: 0,
            starts: vec![1, 3],
        },
    );
    let there = vec![(1, vec![1]), (3, vec![0, 1])];
    assert_eq!(back(&cut, &[2, 3, 8]), Ok((chip, there)));
    // Each chip's 4 rows stand one behind the other: row 4 c + i is row i of chip c.
    let all = program(&[32, 6], Line::AllGather { x: 0, dim: 0 });
    assert_eq!(back(&all, &[32, 6, 8]), Err("digit 0 in two by 4".into()));
}

#[test]
fn a_line_that_works_is_no_move() {
    let sum = program(&[4, 6], Line::Binary(BinaryOp::Add, 0, 0));
    assert_eq!(back(&sum, &[4, 6, 8]), Err("no move".into()));
}

#[test]
fn an_entry_depends_on_its_parts() {
    let entry = |what| TableEntry {
        value: 1,
        element: Element::F32,
        works: false,
        chip: digit(1),
        place: vec![digit(0)],
        what,
    };
    let sum = EntryOp::Product {
        sizes: vec![3],
        x: 0,
        y: 1,
    };
    let table = EntryTable {
        entries: vec![entry(EntryOp::Held), entry(EntryOp::Held), entry(sum)],
        named: vec![],
    };
    let t = program(&[4, 6], Line::Barrier(0));
    let list = leaves_of(&t, &table, &[4, 8], 2, &digit(1), &[digit(0)]);
    let list = list.unwrap_or_else(|_| panic!("a list"));
    let listed: Vec<_> = list.iter().map(|l| (l.entry, l.digits.clone())).collect();
    // The two factors are read at each of the 3 places of the sum.
    assert_eq!(
        listed,
        [(0, vec![4, 8, 3]), (1, vec![4, 8, 3]), (2, vec![4, 8])]
    );
}
