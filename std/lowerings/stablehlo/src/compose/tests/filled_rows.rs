//! What the check says of rows whose line the launch writes to its end: DeepSeek-V4's line of an
//! eighth, in which values and gates lie side by side and zeros that no output reads stand behind
//! them. The run of zeros is in `writes` alone, and there it is asked like any other.
use super::by_hand::Hand;
use super::kept_rows::{ask, numbers_at, store};
use crate::checked::unit::Unchecked;
use crate::ir::Element::{F32, I64, U32};
use coral_plan_schema::ids::BufferIxWire;

const ROWS: i64 = 5;
/// Pages, and positions a page.
const PLACES: [u64; 2] = [4, 4];
/// What a chip keeps of the values and gates of two kinds of block: where each begins, and how
/// many.
const EIGHTH: [(i64, i64); 4] = [(0, 128), (128, 128), (256, 32), (288, 32)];
const WIDE: i64 = 384;
const FILLED: (i64, i64) = (320, 64);
/// The other store of an eighth, which has no filling.
const HALVES: [(i64, i64); 2] = [(0, 64), (64, 64)];

/// A step that stores a node's row for each of `pieces`, in lines of `wide` numbers, and says that
/// it writes `filled` too.
struct Line {
    h: Hand,
    wide: i64,
    pool: BufferIxWire,
    slots: BufferIxWire,
}

fn line(pieces: &[(i64, i64)], wide: i64, filled: Option<(i64, i64)>) -> Line {
    let mut h = Hand::new(ROWS, 0);
    let from: Vec<_> = pieces
        .iter()
        .map(|p| h.array(U32, &[ROWS as u64, p.1 as u64]))
        .collect();
    let pool = h.array(U32, &[PLACES[0], PLACES[1], wide as u64]);
    let slots = h.array(I64, &[ROWS as u64]);
    for (at, from) in pieces.iter().zip(from) {
        let row = h.row(from, F32, at.1);
        let whole = [1, at.1 as u64, 0, at.1 as u64];
        let made = h.node("coral/slice", &whole, &[row], at.1);
        store(
            &mut h,
            numbers_at(pool, slots, (wide, F32), *at),
            slots,
            made,
        );
    }
    let mut line = Line {
        h,
        wide,
        pool,
        slots,
    };
    if let Some(at) = filled {
        line.writes_too(at);
    }
    ask(&mut line.h, slots, PLACES[1] as i64);
    line
}

impl Line {
    fn at(&self, at: (i64, i64)) -> coral_plan_schema::data::ViewWire {
        numbers_at(self.pool, self.slots, (self.wide, F32), at)
    }

    fn writes_too(&mut self, at: (i64, i64)) {
        let view = self.at(at);
        self.h.event().writes.push(view);
    }

    /// The text of this step held against `asked`.
    fn against(&self, asked: &Line) -> Vec<Unchecked> {
        self.h.checked(&asked.h, 1)
    }
}

fn refused(said: &[Unchecked], of: &str, why: &str) {
    let named = |x: &Unchecked| {
        let x = format!("{x:?}");
        x.starts_with(of) && x.contains(why)
    };
    assert!(said.iter().any(named), "{of}, {why}: {said:?}");
}

#[test]
fn the_lines_of_an_eighth_are_taken() {
    let filled = line(&EIGHTH, WIDE, Some(FILLED));
    assert_eq!(filled.against(&filled), []);
    let whole = line(&HALVES, 128, None);
    assert_eq!(whole.against(&whole), []);
    // Zeros that the launch may write and the text does not: the store keeps what was there.
    assert_eq!(line(&EIGHTH, WIDE, None).against(&filled), []);
}

/// The text stores zeros up to the line's end, and the launch does not say all of it.
#[test]
fn a_filling_that_the_launch_does_not_name_is_refused() {
    let made = line(&EIGHTH, WIDE, Some(FILLED));
    let unnamed = "numbers of a stored row that the launch does not say that it writes";
    let (first, many) = FILLED;
    for named in [None, Some((first, many - 1)), Some((first + 1, many - 1))] {
        let asked = line(&EIGHTH, WIDE, named);
        refused(&made.against(&asked), "Rest(0", unnamed);
    }
}

/// An output asked for where the zeros are, or where its neighbour is.
#[test]
fn an_output_of_other_numbers_of_the_line_is_refused() {
    let pieces = [(0, 64), (64, 64)];
    let made = line(&pieces, 192, Some((128, 64)));
    assert_eq!(made.against(&made), []);
    for elsewhere in [(128, 64), (0, 64)] {
        let mut asked = line(&pieces, 192, Some((128, 64)));
        asked.h.contract.outputs[1].view = asked.at(elsewhere);
        refused(
            &made.against(&asked),
            "Output(1",
            "another value than that of the node",
        );
    }
    let mut asked = line(&pieces, 192, Some((128, 64)));
    asked.h.contract.outputs[1].view = asked.at((96, 64));
    let none = "no value of its own in the output's columns of a stored row";
    refused(&made.against(&asked), "Output(1", none);
}
