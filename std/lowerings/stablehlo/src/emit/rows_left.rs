//! **The one door to a store of rows** ([`rows_left`]): what a step leaves in a pool of
//! DeepSeek-V4's raw rows, coded rows, marks or entries. Whoever writes a step says what each row
//! brings and where it goes; by which calls it gets there is chosen here and nowhere above.
//!
//! Each row is stored by itself; where a line of the pool has two positions, with its whole line
//! (`in_pairs`). A pool whose page is one line is stored into as it lies, for any places
//! ([`super::lying_rows`]).
use super::lying_rows::keep_as_it_lies;
use super::row_lines::keep_in_lines;
use super::rows::keep_rows;
use crate::builder::ModuleBuilder;
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Val};
use crate::why::EmitError;

/// Some numbers of a row, `[rows, n]`, and where on its position they begin.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Piece {
    /// The first of the position's numbers that these are.
    pub first: u64,
    /// The numbers, in the pool's own whole numbers.
    pub numbers: Val,
}

/// Rows for a pool.
#[derive(Clone, Copy, Debug)]
pub struct Rows<'a> {
    /// The pool as it was, of any shape: positions of `wide` numbers, one behind the other.
    pub pool: Val,
    /// How many numbers a position has room for.
    pub wide: u64,
    /// `[rows]`: the position of each row, below 0 for one that is not stored. No two are alike.
    pub places: Val,
    /// What each row brings: at least one piece, side by side, in the order of their places.
    pub pieces: &'a [Piece],
}

/// **The pool with the rows in it**: each at its place, the numbers that it brings, and every other
/// number as it was, those of its own position that it does not bring too.
///
/// # Errors
/// No piece, pieces with a gap between them or over each other, or what [`keep_rows`] refuses.
pub fn rows_left(b: &mut ModuleBuilder, to: Rows<'_>) -> Result<Val, EmitError> {
    let no = |why| {
        Err(EmitError::Shape {
            at: "rows-left",
            why,
        })
    };
    let Some(first) = to.pieces.first().map(|p| p.first) else {
        return no("rows that bring nothing");
    };
    let mut next = first;
    for p in to.pieces {
        if !b.knows(p.numbers) {
            return no("a value that the module does not have");
        }
        let [_, n] = b.shape(p.numbers)[..] else {
            return no("a piece that is not so many numbers a row");
        };
        if p.first != next {
            return no("pieces of a row that do not lie side by side");
        }
        next = next.checked_add(n).ok_or(EmitError::Shape {
            at: "rows-left",
            why: "more numbers than 64 bits count",
        })?;
    }
    let numbers: Vec<Val> = to.pieces.iter().map(|p| p.numbers).collect();
    let new = match numbers[..] {
        [one] => one,
        _ => b.concatenate(&numbers, 1)?,
    };
    if b.shape(to.pool).len() == 2 {
        return keep_as_it_lies(b, (to.pool, to.places), new, (to.wide, first));
    }
    let line = b.shape(to.pool).last().copied().unwrap_or(0);
    if Some(line) == to.wide.checked_mul(2) {
        // The same calls, proved, where a row fills its position.
        if first == 0 && b.shape(new).last() == Some(&to.wide) {
            return keep_in_lines(b, to.pool, to.places, new);
        }
        return in_pairs(b, to, new, (line, first));
    }
    keep_rows(b, to.pool, to.places, new, (to.wide, first))
}

/// [`rows_left`] where a line of the pool has two positions one behind the other: **one fetch and
/// one store of a line for each row**.
///
/// The pool is never laid anew as lines of one position. DeepSeek-V4's turned numbers are 64 a
/// position and 128 a line, and a chip fills every line up to 128: a pool of lines of 64 takes
/// twice the room, and the compiler writes the whole store out and back for it.
///
/// A row puts its whole line back: its own position, and the other one as the step's row that is
/// stored there brings it, or as it was. Where two rows share a line, the one of its front half
/// puts it back for both, and the other puts nothing. So no two rows have one line.
fn in_pairs(
    b: &mut ModuleBuilder,
    to: Rows<'_>,
    new: Val,
    (line, first): (u64, u64),
) -> Result<Val, EmitError> {
    let [rows, many] = b.shape(new)[..] else {
        return Err(EmitError::Shape {
            at: "rows-left",
            why: "rows that are no list",
        });
    };
    let wide = to.wide;
    let number = |b: &mut ModuleBuilder, n: i64| b.constant(Number::Int(n), Element::I32, &[rows]);
    // Every place below 0 is -1 before it is cut to 32 bits.
    let none = b.constant(Number::Int(-1), b.element(to.places), &[rows])?;
    let at = b.binary(BinaryOperation::Maximum, to.places, none)?;
    let at = b.convert(at, Element::I32)?;
    let (zero, one, two) = (number(b, 0)?, number(b, 1)?, number(b, 2)?);
    let nowhere = number(b, -1)?;
    let lines = b.binary(BinaryOperation::Divide, at, two)?;
    let front = b.binary(BinaryOperation::Multiply, lines, two)?;
    let half = b.binary(BinaryOperation::Subtract, at, front)?;
    let is_back = b.compare(Order::Eq, half, one)?;

    // The row that stores the other position of a row's line, or -1.
    let beside = b.binary(BinaryOperation::Subtract, one, half)?;
    let beside = b.binary(BinaryOperation::Add, front, beside)?;
    let beside = b.broadcast(beside, &[rows, rows], &[0])?;
    let all = b.broadcast(at, &[rows, rows], &[1])?;
    let is_other = b.compare(Order::Eq, all, beside)?;
    let row = b.iota(Element::I32, &[rows, rows], 1)?;
    let nobody = b.constant(Number::Int(-1), Element::I32, &[rows, rows])?;
    let whose = b.select(is_other, row, nobody)?;
    let other = b.reduce(Fold::Maximum, whose, &[1])?;
    let has_other = b.compare(Order::Ge, other, zero)?;

    let shape = b.shape(to.pool).to_vec();
    let count: u64 = shape.iter().product();
    let flat = b.reshape(to.pool, &[count / line, line])?;
    let had = b.take_rows(flat, lines)?;
    let (had_front, had_back) = (b.slice(had, 1, 0, wide)?, b.slice(had, 1, wide, line)?);
    let of_row = |b: &mut ModuleBuilder, x: Val| b.broadcast(x, &[rows, wide], &[0]);
    let back = of_row(b, is_back)?;
    let own = if many == wide {
        new
    } else {
        let was = b.select(back, had_back, had_front)?;
        let mut parts = vec![];
        if first > 0 {
            parts.push(b.slice(was, 1, 0, first)?);
        }
        parts.push(new);
        if first + many < wide {
            parts.push(b.slice(was, 1, first + many, wide)?);
        }
        b.concatenate(&parts, 1)?
    };
    let brought = b.take_rows(own, other)?;
    let stands = b.select(back, had_front, had_back)?;
    let is_new = of_row(b, has_other)?;
    let others = b.select(is_new, brought, stands)?;
    let halves = [b.select(back, others, own)?, b.select(back, own, others)?];
    let both = b.concatenate(&halves, 1)?;

    let yields = b.binary(BinaryOperation::And, is_back, has_other)?;
    let stored = b.compare(Order::Ge, at, zero)?;
    let places = b.select(stored, lines, nowhere)?;
    let places = b.select(yields, nowhere, places)?;
    keep_rows(b, to.pool, places, both, (line, 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cases::write_case;
    use crate::emit::pages::tests::{array, module};

    const ROWS: u64 = 4;
    /// Codes, scales and a mark on a position of eight bytes, of which the last one is nobody's.
    const PIECES: [(u64, u64); 3] = [(0, 4), (4, 2), (6, 1)];

    fn left(pieces: &[(u64, u64)]) -> Result<crate::ir::Module, EmitError> {
        let mut given = vec![array(Element::U8, &[2, 4, 8]), array(Element::I64, &[ROWS])];
        given.extend(pieces.iter().map(|p| array(Element::U8, &[ROWS, p.1])));
        module(&given, true, |b| {
            let of = |(i, p): (usize, &(u64, u64))| Piece {
                first: p.0,
                numbers: Val(i as u32 + 2),
            };
            let pieces: Vec<Piece> = pieces.iter().enumerate().map(of).collect();
            let to = Rows {
                pool: Val(0),
                wide: 8,
                places: Val(1),
                pieces: &pieces,
            };
            Ok(vec![rows_left(b, to)?])
        })
    }

    /// A coded row in three pieces stands where its place says; the eighth byte of its position,
    /// the row without a place and all other positions stay.
    #[test]
    fn a_row_in_pieces_is_stored_as_one() {
        let before: Vec<f64> = (0..64).map(|i| f64::from((i * 37 + 11) % 256)).collect();
        let places = [6_i64, -1, 0, 3];
        let new = |k: usize, n: u64| -> Vec<f64> {
            (0..ROWS * n)
                .map(|i| ((i * 53 + 100 * k as u64 + 7) % 256) as f64)
                .collect()
        };
        let mut after = before.clone();
        let mut given = vec![before, places.iter().map(|p| *p as f64).collect()];
        for (k, (first, n)) in PIECES.into_iter().enumerate() {
            let x = new(k, n);
            for (r, place) in places.iter().enumerate().filter(|(_, p)| **p >= 0) {
                let at = *place as usize * 8 + first as usize;
                let own = r * n as usize..(r + 1) * n as usize;
                after[at..at + n as usize].copy_from_slice(&x[own]);
            }
            given.push(x);
        }
        let m = left(&PIECES).expect("fits");
        let given: Vec<_> = given.into_iter().map(|one_chip| vec![one_chip]).collect();
        write_case("rows-left-in-pieces", &m, &given, &[vec![after]], 0.0);
    }

    #[test]
    fn pieces_that_are_no_row_are_refused() {
        let why = |pieces: &[(u64, u64)]| match left(pieces) {
            Err(EmitError::Shape { why, .. }) => why,
            other => panic!("a refusal: {other:?}"),
        };
        let apart = "pieces of a row that do not lie side by side";
        assert_eq!(why(&[(0, 4), (5, 2)]), apart, "a gap");
        assert_eq!(why(&[(0, 4), (3, 2)]), apart, "one over the other");
        assert_eq!(why(&[(4, 2), (0, 4)]), apart, "the wrong way round");
        assert_eq!(why(&[]), "rows that bring nothing");
        assert!(why(&[(0, 4), (4, 5)]).contains("no room"), "past the end");
    }

    /// A store's pool, its element, the numbers of a place and those that a row brings, the rows,
    /// and whether the rows are entries of blocks.
    type Sizes = (&'static str, [u64; 3], Element, (u64, u64), u64);

    /// DeepSeek-V4's stores at the model's sizes, each by every form that there is, as texts for a
    /// chip's clock: no number is asked of them.
    #[test]
    fn the_stores_have_texts_at_the_models_sizes() {
        let window = ([164, 128, 512], [164, 64, 128]);
        let entries = ([6_400, 32, 512], [6_400, 16, 128]);
        let all: [Sizes; 6] = [
            ("window-codes", window.0, Element::U8, (512, 456), 1_024),
            ("window-turned", window.1, Element::U16, (64, 64), 1_024),
            ("window-codes", window.0, Element::U8, (512, 456), 32),
            ("window-turned", window.1, Element::U16, (64, 64), 32),
            ("entry-codes", entries.0, Element::U8, (512, 456), 288),
            ("entry-turned", entries.1, Element::U16, (64, 64), 288),
        ];
        for (what, shape, element, (wide, many), rows) in all {
            for form in ["rows", "filled", "line"] {
                let codes = element == Element::U8;
                if codes && form == "line" || !codes && form.ends_with("filled") {
                    continue;
                }
                let many = if form.ends_with("filled") { wide } else { many };
                let given = [
                    array(element, &shape),
                    array(Element::I64, &[rows]),
                    array(element, &[rows, many]),
                ];
                let made = module(&given, true, |b| {
                    let (pool, places, new) = (Val(0), Val(1), Val(2));
                    let made = match form {
                        "line" => {
                            let pieces = [Piece {
                                first: 0,
                                numbers: new,
                            }];
                            let to = Rows {
                                pool,
                                wide,
                                places,
                                pieces: &pieces,
                            };
                            in_pairs(b, to, new, (2 * wide, 0))?
                        }
                        _ => keep_rows(b, pool, places, new, (wide, 0))?,
                    };
                    Ok(vec![made])
                });
                let name = format!("store-{what}-{rows}-{form}");
                crate::cases::write_text(&name, &made.expect("a store"));
            }
        }
    }
}
