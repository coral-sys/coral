//! **Rows of the two mixings of a hidden row's copies** ([`crate::oracle::hyper`]) that were
//! written by hand, for 2 to 8 copies; V4 has four. They stand beside the rows found by the formula
//! (`places`), which do not have each two of their properties together. Which faults show in them
//! is not written down: each fault shows in a found row.
use super::{large, plain, size, InputCase, PortNumbers, Set, Unit};
use crate::judge::stored::Elem;

/// What the largest weight of a way in is near to: V4 makes it by a sigmoid, so it lies below 1.
const LARGEST_IN_WEIGHT: f64 = 0.875;

/// And of a way out, which is doubled: some lie above 1, where a kernel may cut them.
const OUT: f64 = 1.75;

/// The one large number of a copy: what stands beside it is at most 1.
const LARGE_ONE: f64 = 4096.0;

/// The copies and the numbers of each. A mixing of one copy mixes nothing, and no row here would
/// show that a kernel reads the right one; behind eight the weights of the rows come again, so one
/// copy in the place of another would pass.
fn sizes(words: &[u64]) -> Result<(usize, usize), String> {
    match (size(words, 0)?, size(words, 1)?) {
        (copies, width) if (2..=8).contains(&copies) && width >= 2 => Ok((copies, width)),
        (copies, width) => {
            Err(format!("{copies} copies of {width} numbers: the rows are for 2 to 8 copies of two numbers or more"))
        }
    }
}

/// `v`, a number of 8 digits, with all digits of 32 bits: it lies four tenths of a unit of bf16
/// above it, or below for an odd `at`. So a kernel that cuts it to 16 bits reads another number.
fn full(v: f64, at: usize) -> f64 {
    let off = 0.4 * Elem::Bf16.ulp(v);
    if at.is_multiple_of(2) {
        v + off
    } else {
        v - off
    }
}

/// A weight for each of `copies` copies, up to `most`, no two side by side alike, none 0 and none
/// 1, and others in the next row. In row 1 every other one is negative.
fn a_weight_each(row: usize, copies: usize, most: f64) -> Vec<f64> {
    let one = |c: usize| {
        let v = full(most * (1 + (3 * c + 5 * row) % 8) as f64 / 8.0, c);
        if row == 1 && !c.is_multiple_of(2) {
            -v
        } else {
            v
        }
    };
    (0..copies).map(one).collect()
}

/// A matrix for `copies` copies, not the one that its rows give for its columns, none of its
/// numbers 0, and another one in the next row.
fn a_matrix(row: usize, copies: usize) -> Vec<f64> {
    let one = |at: usize| {
        let (i, c) = (at / copies, at % copies);
        full((1 + (11 * i + 5 * c + 7 * row) % 31) as f64 / 32.0, i + c)
    };
    (0..copies * copies).map(one).collect()
}

/// `x` with its first number of each `width` as the large one.
fn one_large(x: Vec<f64>, width: usize) -> Vec<f64> {
    x.into_iter()
        .enumerate()
        .map(|(i, x)| if i % width == 0 { LARGE_ONE } else { x })
        .collect()
}

/// The copies `x` with the last one such that each sum of `before`, what is added ahead of it, and
/// `by` times the last copy is a sixty-fourth of `before`.
fn that_cancel(
    mut x: Vec<f64>,
    width: usize,
    by: f64,
    before: &dyn Fn(&[f64], usize) -> f64,
) -> Vec<f64> {
    let last = x.len() - width;
    for e in 0..width {
        x[last + e] = -before(&x, e) / by * (63.0 / 64.0);
    }
    x
}

/// The rows of the copies mixed into one row.
///
/// # Errors
/// Words that are not the operator's, or a number of copies that the rows do not serve.
pub fn mixed_in(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let (copies, width) = sizes(words)?;
    let case = |at, name: &str, f: &dyn Fn(Vec<f64>) -> PortNumbers| {
        let x = f(plain(at, 0, copies * width));
        InputCase::one(
            format!("by-hand-{name}"),
            &[],
            vec![
                x,
                PortNumbers::Of(a_weight_each(at, copies, LARGEST_IN_WEIGHT)),
            ],
        )
    };
    let last = |x: Vec<f64>| {
        let from = (copies - 1) * width;
        PortNumbers::Of(
            x.into_iter()
                .enumerate()
                .map(|(i, x)| if i < from { 0.0 } else { x })
                .collect(),
        )
    };
    let cancelled = |x: Vec<f64>| {
        let by = a_weight_each(5, copies, LARGEST_IN_WEIGHT);
        let before = |x: &[f64], e: usize| {
            (0..copies - 1)
                .map(|c| by[c] * x[c * width + e])
                .sum::<f64>()
        };
        PortNumbers::Of(that_cancel(x, width, by[copies - 1], &before))
    };
    let cases = vec![
        case(0, "plain", &PortNumbers::Of),
        case(1, "plain-again", &PortNumbers::Of),
        case(2, "large", &large),
        case(3, "last-copy-alone", &last),
        case(4, "one-large-number", &|x| {
            PortNumbers::Of(one_large(x, width))
        }),
        case(5, "terms-that-cancel", &cancelled),
    ];
    Ok(vec![Set::of(cases)])
}

/// The rows of the new copies.
///
/// # Errors
/// Words that are not the operator's, or a number of copies that the rows do not serve.
pub fn mixed_out(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let (copies, width) = sizes(words)?;
    // A row's half and old copies, and their weights.
    let case = |at, name: &str, f: &dyn Fn(Vec<f64>, Vec<f64>) -> [Vec<f64>; 2]| {
        let mut ports = f(plain(at, 0, width), plain(at, 1, copies * width)).to_vec();
        ports.extend([a_weight_each(at, copies, OUT), a_matrix(at, copies)]);
        InputCase::one(
            format!("by-hand-{name}"),
            &[],
            ports.into_iter().map(PortNumbers::Of).collect(),
        )
    };
    // The first of the new copies alone is one of small sums: the last old copy goes into each by a
    // weight of its own.
    let cancelled = |x: Vec<f64>, old: Vec<f64>| {
        let (by, m) = (a_weight_each(6, copies, OUT)[0], a_matrix(6, copies));
        let into = |i: usize| m[i * copies];
        let before = |old: &[f64], e: usize| {
            by * x[e]
                + (0..copies - 1)
                    .map(|i| into(i) * old[i * width + e])
                    .sum::<f64>()
        };
        let old = that_cancel(old, width, into(copies - 1), &before);
        [x, old]
    };
    let by = |x: Vec<f64>, by: f64| x.into_iter().map(|x| x * by).collect::<Vec<f64>>();
    let one = |x, old| [one_large(x, width), one_large(old, width)];
    let cases = vec![
        case(0, "plain", &|x, old| [x, old]),
        case(1, "plain-again", &|x, old| [x, old]),
        case(2, "large", &|x, old| {
            [by(x, super::LARGE), by(old, super::LARGE)]
        }),
        case(3, "old-copies-alone", &|x, old| [by(x, 0.0), old]),
        case(4, "result-alone", &|x, old| [x, by(old, 0.0)]),
        case(5, "one-large-number", &one),
        case(6, "terms-that-cancel", &cancelled),
    ];
    Ok(vec![Set::of(cases)])
}
