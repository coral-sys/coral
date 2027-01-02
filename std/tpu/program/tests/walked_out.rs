//! **The walk over a small program**, whose table is written out here: a product of a row that is
//! taken by its number with a turned array.
use coral_tpu_program::known_numbers::{KnownNumbers, WalkEnds};
use coral_tpu_program::lines::{BinaryOp, Line, ProgramText, ProgramValue, Reduction};
use coral_tpu_program::order::is_ordered;
use coral_tpu_program::places::{digit, DigitNeed, KnownRanges};
use coral_tpu_program::walk::EntryTable;
use coral_tpu_program::written::EntryOp;
use coral_tpu_program::written_out::write_out;
use coral_tpu_words::shapes::Element;

fn value(element: Element, shape: &[u64], line: Line) -> ProgramValue {
    ProgramValue {
        element,
        shape: shape.to_vec(),
        line,
    }
}

/// Row `v1[i]` of `v0`, times the turned `v0`, and the largest of each row of that.
fn program() -> ProgramText {
    use Element::{F32, I32};
    let take = Line::TakeRows { x: 0, at: 1 };
    let turned = Line::Transpose {
        x: 0,
        from: vec![1, 0],
    };
    let dot = Line::Dot {
        x: 2,
        y: 3,
        batch_x: vec![],
        batch_y: vec![],
        sum_x: vec![1],
        sum_y: vec![0],
    };
    let largest = Line::Reduce {
        x: 4,
        by: Reduction::Maximum,
        dims: vec![1],
    };
    ProgramText {
        chips: 8,
        into: vec![None, None],
        values: vec![
            value(F32, &[4, 6], Line::Argument(0)),
            value(I32, &[2, 1], Line::Argument(1)),
            value(F32, &[2, 6], take),
            value(F32, &[6, 4], turned),
            value(F32, &[2, 4], dot),
            value(F32, &[2], largest),
            value(F32, &[2], Line::Binary(BinaryOp::Add, 5, 5)),
        ],
        results: vec![6],
        kernels: vec![],
    }
}

/// The ends of the walk, with what is known of the numbers of `v1`: they are in `0 .. rows`.
fn ends(rows: i64) -> WalkEnds {
    let known = KnownNumbers {
        value: 1,
        from: vec![0, 0],
        step: vec![1, 1],
        count: vec![2, 1],
        low: 0,
        high: rows - 1,
    };
    WalkEnds {
        stops: vec![false; 7],
        known: vec![known],
    }
}

/// The table for element (digit 0) of the last value, on the chip that digit 1 names.
fn walked(t: &ProgramText, ends: &WalkEnds) -> Result<(usize, EntryTable), DigitNeed> {
    assert!(is_ordered(t));
    let mut table = EntryTable {
        entries: vec![],
        named: vec![],
    };
    let mut ranges = KnownRanges {
        digits: vec![2, 8],
        words: vec![],
    };
    let v = t.values.len() - 1;
    let n = write_out(t, ends, &mut table, &mut ranges, v, &digit(1), &[digit(0)])?;
    Ok((n, table))
}

#[test]
fn each_line_that_works_is_one_entry() {
    let (n, table) = walked(&program(), &ends(4)).unwrap_or_else(|_| panic!("a table"));
    // The row's number, the two factors, the product, the largest and the sum. The take and the
    // turn leave none, and the largest stands once though the sum has it twice.
    let of: Vec<usize> = table.entries.iter().map(|e| e.value).collect();
    assert_eq!(of, [1, 0, 0, 4, 5, 6]);
    assert_eq!(n, 5);
    assert!(
        matches!(table.entries[3].what, EntryOp::Product { ref sizes, x: 1, y: 2 } if *sizes == [6])
    );
    assert!(matches!(
        table.entries[5].what,
        EntryOp::Binary(BinaryOp::Add, 4, 4)
    ));
    // The first factor is read at the row that the word names, and at the product's own digit.
    let row = &table.entries[1].place;
    assert_eq!((row[0].words.clone(), row[1].words.len()), (vec![1], 0));
    assert_eq!(row[1].steps, [0, 0, 0, 1]);
    let word = &table.named[0];
    assert_eq!((word.entry, word.range), (0, Some((0, 3))));
}

#[test]
fn a_row_that_may_be_outside_is_refused() {
    assert!(matches!(
        walked(&program(), &ends(5)),
        Err(DigitNeed::Refused)
    ));
    let nothing = WalkEnds {
        known: vec![],
        ..ends(4)
    };
    assert!(matches!(
        walked(&program(), &nothing),
        Err(DigitNeed::Refused)
    ));
}

#[test]
fn a_line_that_reads_a_later_value_is_out_of_order() {
    let mut t = program();
    t.values[4].line = Line::Binary(BinaryOp::Add, 2, 5);
    assert!(!is_ordered(&t));
}
