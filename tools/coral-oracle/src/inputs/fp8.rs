//! **Inputs of FP8 numbers**: of the rounding of a row to codes with a scale for each group
//! (`coral/quant-fp8-e4m3`, `coral/quant-mx`), and of a product whose row and weight are such
//! numbers (`coral/matmul` over a port of codes, [`Unit::group`]).
//!
//! **Each group has a number of size `448 * 2^k`.** Its scale is the largest number over 448, so
//! exactly `2^k`, and every other number here is a code's times `2^k`: a port of codes holds each
//! as it was written, whoever writes it. Groups side by side are at least 16 times apart, so that
//! one's scale for the other's shows. Where the scale itself is asked, the largest number is
//! another one.
//!
//! No number is near the middle of two codes: the operator allows either there.
use super::{size, PortNumbers, InputCase, Set, Unit};
use crate::judge::stored::e4m3_val;
use crate::oracle::quant::Quant;

/// How many codes are numbers of size 0 to 448, one after the other.
const CODES: usize = 127;
/// The mistakes that a row of all codes shows in any product: another row, another weight, other
/// bytes, another scale.
const CODED: &[&str] = &[
    "next-row-read",
    "weight-by-its-other-axis",
    "twice-the-result",
    "operands-exchanged",
    "rows-codes-read-as-signed",
    "weights-codes-read-as-signed",
    "rows-scale-of-the-next-group",
];
const BLOCKS: &[&str] = &[
    "weights-scale-of-the-next-block",
    "weights-scale-of-the-block-below",
];

/// The number of code `c`, 0 to 126.
fn number(c: usize) -> f64 {
    f64::from(e4m3_val((c % CODES) as u8))
}

/// The power of two of group `g` in row `row`.
fn power(row: usize, g: usize) -> f64 {
    let k = if g.is_multiple_of(2) {
        (g / 2 + row) % 3
    } else {
        6 + (g / 2 + row) % 3
    };
    2f64.powi(2 - k as i32)
}

/// Element `j` of group `g` in row `row`, as a code and whether it is negative. The codes of a
/// group are all different as long as there are enough, one of them the largest; a code has the
/// other sign in the next group and in the next row.
fn code(row: usize, g: usize, j: usize) -> (usize, bool) {
    let c = (CODES - 1 + 37 * (j + 5 * g + 11 * row)) % CODES;
    // The largest stands in another place of each group, and in each group.
    let c = if j == (7 * g + 3 * row) % CODES {
        CODES - 1
    } else {
        c
    };
    (c, (c + g + row) % 2 == 1)
}

/// The `n` numbers of row `row` in groups of `group`: every code times its group's power of two,
/// and `by`.
pub(super) fn codes(row: usize, n: usize, group: usize, by: f64) -> Vec<f64> {
    let one = |i: usize| {
        let (g, (c, negative)) = (i / group, code(row, i / group, i % group));
        let x = number(c) * power(row, g) * by;
        if negative {
            -x
        } else {
            x
        }
    };
    let mut x: Vec<f64> = (0..n).map(one).collect();
    // A short group may miss the largest code.
    for (g, x) in x.chunks_mut(group).enumerate() {
        x[(7 * g + 3 * row) % CODES % group] = 448.0 * power(row, g) * by;
    }
    x
}

/// **The rows of a product over codes**, whose row has groups of `group`.
///
/// # Errors
/// Words that are not a product's.
pub fn product(words: &[u64], group: usize) -> Result<Vec<Set>, String> {
    let n = size(words, 0)? * size(words, 2)?;
    let inner = size(words, 2)?;
    if group == 0 || !inner.is_multiple_of(group) {
        return Err(format!(
            "rows of {inner} numbers have no whole groups of {group}"
        ));
    }
    let case = |name, shows, x: Vec<f64>| {
        InputCase::one(name, shows, vec![PortNumbers::Of(x), PortNumbers::Held])
    };
    let some = |at: usize, keep: &dyn Fn(usize) -> bool| -> Vec<f64> {
        codes(at, n, group, 1.0)
            .into_iter()
            .enumerate()
            .map(|(i, x)| if keep(i % inner) { x } else { 0.0 })
            .collect()
    };
    let alone = |place: usize| {
        (0..n)
            .map(|i| if i % inner == place { 448.0 } else { 0.0 })
            .collect()
    };
    let last: &[&str] = &[
        "last-term-left-out",
        "last-sixteen-terms-left-out",
        "last-eighth-left-out",
    ];
    let first_group: &[&str] = &[
        "rows-scale-of-the-next-group",
        "weights-scale-of-the-next-block",
        "weights-scale-of-the-block-below",
    ];
    let last_group: &[&str] = &[
        "last-group-left-out",
        "rows-scale-of-the-next-group",
        "weights-scale-of-the-next-block",
        "weights-scale-of-the-block-below",
    ];
    let cases = vec![
        case("every-code", CODED, codes(0, n, group, 1.0)),
        case("every-code-again", CODED, codes(1, n, group, 1.0)),
        case("large", CODED, codes(2, n, group, 2f64.powi(33))),
        case("first-group-alone", first_group, some(3, &|i| i < group)),
        case(
            "last-group-alone",
            last_group,
            some(4, &|i| i + group >= inner),
        ),
        case("first-number-alone", &["first-term-left-out"], alone(0)),
        case("last-number-alone", last, alone(inner - 1)),
        case(
            "the-second-group-alone",
            BLOCKS,
            some(5, &|i| i / group == 1),
        ),
    ];
    Ok(vec![Set::of(cases)])
}

/// **The rows of a rounding**: `places` rows of `width` numbers in groups of `group`.
///
/// # Errors
/// Words that are not a rounding's.
pub fn rounding(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let q = Quant::from_attributes(words)?;
    let least = &["no-least-scale", "another-least-magnitude"];
    rows_of_a_rounding(&q, least)
}

/// The rows of `coral/quant-mx`: one row of `length` numbers in groups.
///
/// # Errors
/// Words that are not a rounding's.
pub fn mx(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    rows_of_a_rounding(&Quant::of_mx(words)?, &["least-scale-2048-times-larger"])
}

/// The rows of either; `shows_least` is what the one shows whose second group is far below the
/// least scale. A row of one group alone, as an entry of DeepSeek-V4's index is, has in rows of
/// their own what others have side by side in their groups: the zeros, the numbers below the least
/// scale, and the largest number in each place.
fn rows_of_a_rounding(q: &Quant, shows_least: &'static [&'static str]) -> Result<Vec<Set>, String> {
    let (n, group) = (q.places * q.width, q.group);
    if n < group {
        return Err(format!("{q:?} has no whole group"));
    }
    let alone = n < 2 * group;
    let case = |name, shows, x| InputCase::one(name, shows, vec![PortNumbers::Of(x)]);
    let of = |x: &dyn Fn(usize, usize) -> f64| {
        (0..n)
            .map(|i| x(i / group, i % group))
            .collect::<Vec<f64>>()
    };
    // Three quarters of the way from a code to the next one, and one quarter in every fourth place.
    let between = |g: usize, j: usize| {
        let (c, negative) = code(3, g, j);
        let (low, high) = (number(c), number((c + 1).min(CODES - 1)));
        let x = low + (high - low) * if j % 4 == 3 { 0.25 } else { 0.75 };
        (if j == 0 { 448.0 } else { x }) * power(3, g) * if negative { -1.0 } else { 1.0 }
    };
    // Group 0 is all zeros, and the largest number of group 1 is far below the least that a scale
    // is made from.
    let least = |g: usize, j: usize| match g {
        0 => 0.0,
        // From the largest one down: a group of 64 has them too.
        1 => number(CODES - 1 - j % CODES) * 2f64.powi(-q.least - 16),
        _ => codes(4, (g + 1) * group, group, 1.0)[g * group + j],
    };
    // The largest number at the front, at the end and in the middle, of either sign.
    let places_of = |g: usize, j: usize| {
        let at = [0, group - 1, group / 2][g % 3];
        let sign = if (g / 3 + g).is_multiple_of(2) {
            -1.0
        } else {
            1.0
        };
        power(5, g)
            * if j == at {
                sign * 448.0
            } else {
                number(8 + (j + g) % 100)
            }
    };
    let every: &[&str] = if alone {
        &["sign-left-out", "last-group-left-out"]
    } else {
        &[
            "scale-of-the-next-group",
            "scale-of-the-whole-row",
            "sign-left-out",
            "last-group-left-out",
        ]
    };
    let apart: &[&str] = if alone {
        &["other-form-of-the-scale"]
    } else {
        &[
            "other-form-of-the-scale",
            "scale-of-the-next-group",
            "scale-of-the-whole-row",
        ]
    };
    let largest: &[&str] = &["largest-as-nans-code", "sign-left-out"];
    let own = if alone {
        vec![
            case("zeros", &[], vec![0.0; n]),
            // All of it lies above 0, so its signs say nothing.
            case(
                "largest-at-the-end",
                &largest[..1],
                of(&|_, j| places_of(1, j)),
            ),
            case(
                "largest-in-the-middle",
                largest,
                of(&|_, j| places_of(2, j)),
            ),
        ]
    } else {
        vec![]
    };
    let mut cases = vec![
        case("every-code", every, codes(0, n, group, 1.0)),
        case("every-code-again", every, codes(1, n, group, 1.0)),
        case("large", every, codes(2, n, group, 2f64.powi(33))),
        case("between-codes", &["rounded-toward-zero"], of(&between)),
        // Five quarters of a power of two are none.
        case("sizes-apart", apart, codes(4, n, group, 1.25)),
        case(
            "least",
            shows_least,
            of(&|g, j| least(g + usize::from(alone), j)),
        ),
        case("largest-in-each-place", largest, of(&places_of)),
    ];
    cases.extend(own);
    Ok(vec![Set::of(cases)])
}

#[cfg(test)]
#[path = "fp8_tests.rs"]
mod tests;
