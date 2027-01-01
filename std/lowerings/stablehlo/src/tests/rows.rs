//! Taking and putting entries by their numbers, folds, and the order.
use super::numbers::{distinct, half_step, indices, least, most, named, place, some, ALL};
use crate::cases::{given, on_one_chip};
use crate::ir::{is_float, BinaryOperation, Element, Fold, Number, Order, Val};
use std::cmp::Ordering;

const FAR: f64 = 2147483647.0;

/// The nearest index of `0 .. n`.
fn inside(i: f64, n: usize) -> usize {
    i.clamp(0.0, n as f64 - 1.0) as usize
}

#[test]
fn entries_are_taken_by_their_numbers() {
    for element in ALL {
        let x = some(element, 24);
        let (at, one) = ([3.0, -1.0, 0.0, 7.0, 1.0, -FAR - 1.0], [2.0]);
        let along = [3.0, 0.0, -2.0, 1.0, 1.0, FAR, 2.0, 2.0, 0.0, 3.0, 1.0, 4.0];
        let row = |i: f64| x[inside(i, 4) * 6..][..6].to_vec();
        let wanted = [
            at.iter().flat_map(|i| row(*i)).collect(),
            row(2.0),
            // `[2, 3, 4]` by `[2, 3, 2]`.
            (along.iter().enumerate())
                .map(|(k, i)| x[k / 2 * 4 + inside(*i, 4)])
                .collect(),
            along.iter().map(|i| x[inside(*i, 24)]).collect(),
            along.iter().map(|i| x[inside(*i, 24)]).collect(),
        ];
        let inputs = [
            given(element, &[4, 2, 3], x.clone()),
            given(Element::I32, &[3, 2], at),
            given(Element::I32, &[], one),
            given(element, &[2, 3, 4], x.clone()),
            given(Element::I32, &[2, 3, 2], along),
            given(element, &[24], x.clone()),
            given(Element::I32, &[12], along),
        ];
        on_one_chip(&named("take", element), &inputs, &wanted, 0.0, |b, v| {
            Ok(vec![
                b.take_rows(v[0], v[1])?,
                b.take_rows(v[0], v[2])?,
                b.take_along(v[3], v[4])?,
                b.take_rows(v[5], v[6])?,
                b.take_along(v[5], v[6])?,
            ])
        });
    }
}

/// An index below 0 and one past the end write nothing. Where two are equal either entry may stand,
/// so those are not compared.
#[test]
fn entries_are_put_by_their_numbers() {
    for element in ALL {
        let x = some(element, 24);
        let at = [2.0, -1.0, 0.0, 4.0, -FAR - 1.0, FAR];
        let new = |k: usize| distinct(element, (k * 5 + 1) % 28);
        let rows: Vec<f64> = (0..36).map(new).collect();
        let mut wanted = x.clone();
        for (r, to) in [(0, 2), (2, 0)] {
            wanted[to * 6..][..6].copy_from_slice(&rows[r * 6..][..6]);
        }
        let mut short = x[..5].to_vec();
        (short[1], short[3]) = (f64::NAN, new(2));
        let inputs = [
            given(element, &[4, 3, 2], x.clone()),
            given(Element::I32, &[6], at),
            given(element, &[6, 3, 2], rows.clone()),
            given(element, &[5], &x[..5]),
            given(Element::I32, &[4], [1.0, 1.0, 3.0, 5.0]),
            given(element, &[4], &rows[..4]),
        ];
        let name = named("put", element);
        on_one_chip(&name, &inputs, &[wanted, short], 0.0, |b, v| {
            Ok(vec![
                b.put_rows(v[0], v[1], v[2])?,
                b.put_rows(v[3], v[4], v[5])?,
            ])
        });
    }
}

#[test]
fn a_fold_over_each_choice_of_dimensions() {
    let shape = [2, 3, 4];
    let choices: [&[usize]; 5] = [&[], &[1], &[0, 2], &[2], &[0, 1, 2]];
    for element in ALL {
        let folds: &[Fold] = if element == Element::Bool {
            &[Fold::Maximum, Fold::Minimum]
        } else {
            &[Fold::Add, Fold::Maximum, Fold::Minimum]
        };
        // Sums up to 24, which bf16 and i8 have. The 8-bit float has four binary places and rounds
        // each sum on the way.
        let x: Vec<f64> = (0..24)
            .map(|k| (k * k + k / 5) as f64 % 3.0 % 2.0)
            .collect();
        let mut wanted = vec![];
        for fold in folds {
            for dims in choices {
                let left: Vec<usize> = (0..3).filter(|d| !dims.contains(d)).collect();
                let to: Vec<u64> = left.iter().map(|d| shape[*d]).collect();
                let mut all: Vec<Vec<f64>> = vec![vec![]; to.iter().product::<u64>() as usize];
                for (k, at) in indices(&shape).iter().enumerate() {
                    let at: Vec<usize> = left.iter().map(|d| at[*d]).collect();
                    all[place(&to, &at)].push(x[k]);
                }
                let of = |v: &Vec<f64>| match fold {
                    Fold::Add => v.iter().sum(),
                    Fold::Maximum => v.iter().copied().fold(f64::MIN, f64::max),
                    Fold::Minimum => v.iter().copied().fold(f64::MAX, f64::min),
                };
                wanted.push(all.iter().map(of).collect::<Vec<f64>>());
            }
        }
        let inputs = [given(element, &shape, x)];
        on_one_chip(&named("reduce", element), &inputs, &wanted, 0.0, |b, v| {
            let mut made = vec![];
            for fold in folds {
                for dims in choices {
                    made.push(b.reduce(*fold, v[0], dims)?);
                }
            }
            Ok(made)
        });
        assert!(half_step(element) < 0.1);
    }
}

/// The largest of the least numbers is the least, and a fold over nothing is the number that a fold
/// starts from.
#[test]
fn a_fold_starts_from_its_neutral_number() {
    for element in ALL {
        let of_bits = element == Element::Bool;
        let (low, high) = (least(element), most(element));
        // The largest i64 is no f64, so it is compared inside the module.
        let whole = element == Element::I64;
        let mut wanted = vec![vec![low], vec![low]];
        if whole {
            wanted.push(vec![1.0]);
        } else {
            wanted.extend([vec![high], vec![high]]);
        }
        if !of_bits {
            wanted.push(vec![0.0]);
        }
        let high = if whole { 0.0 } else { high };
        let inputs = [
            given(element, &[1, 2], [low, low]),
            given(element, &[1, 2], [high, high]),
        ];
        on_one_chip(&named("neutral", element), &inputs, &wanted, 0.0, |b, v| {
            let none = b.slice(v[0], 1, 0, 0)?;
            let mut made = vec![
                b.reduce(Fold::Maximum, v[0], &[1])?,
                b.reduce(Fold::Maximum, none, &[1])?,
            ];
            let start = b.reduce(Fold::Minimum, none, &[1])?;
            if whole {
                let most = b.constant(Number::Int(i64::MAX), element, &[1])?;
                made.push(b.compare(Order::Eq, start, most)?);
            } else {
                made.extend([b.reduce(Fold::Minimum, v[1], &[1])?, start]);
            }
            if !of_bits {
                made.push(b.reduce(Fold::Add, none, &[1])?);
            }
            Ok(made)
        });
    }
}

/// Descending along the last dimension; equal keys keep their order, and 0 and minus 0 are equal.
#[test]
fn a_sort_is_descending_and_stable() {
    for element in ALL {
        let ties = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0];
        let mut keys = ties.to_vec();
        if element == Element::Bool {
            keys.extend([1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        } else {
            keys.extend([3.0, most_of(element), 2.0, 3.0, least(element), 3.0]);
        }
        if is_float(element) {
            keys[3] = -0.0;
        }
        let places: Vec<f64> = (0..12).map(f64::from).collect();
        let other: Vec<f64> = (0..12).map(|k| distinct(Element::Bf16, k)).collect();
        let mut order: Vec<usize> = (0..12).collect();
        for row in order.chunks_mut(6) {
            row.sort_by(|i, j| keys[*j].partial_cmp(&keys[*i]).unwrap_or(Ordering::Equal));
        }
        let by = |x: &[f64]| -> Vec<f64> { order.iter().map(|i| x[*i]).collect() };
        let wanted = [by(&keys), by(&places), by(&other), by(&keys)];
        let inputs = [
            given(element, &[2, 6], keys),
            given(Element::I32, &[2, 6], places),
            given(Element::Bf16, &[2, 6], other),
        ];
        on_one_chip(&named("sort", element), &inputs, &wanted, 0.0, |b, v| {
            let mut made = b.sort_descending(v[0], &v[1..])?;
            made.extend(b.sort_descending(v[0], &[])?);
            Ok(made)
        });
    }
}

/// The largest number that a type has and an f64 too.
fn most_of(e: Element) -> f64 {
    if e == Element::I64 {
        2f64.powi(62)
    } else {
        most(e)
    }
}

/// A value and the same one again: each output is an array of its own.
#[test]
fn an_output_may_be_given_twice_and_an_input_may_be_one() {
    let x = given(Element::I32, &[3], [4.0, -5.0, 6.0]);
    let twice = vec![8.0, -10.0, 12.0];
    let wanted = [twice.clone(), x.numbers.clone(), twice, x.numbers.clone()];
    on_one_chip("output-twice", &[x], &wanted, 0.0, |b, v| {
        let sum = b.binary(BinaryOperation::Add, v[0], v[0])?;
        Ok(vec![sum, v[0], sum, Val(0)])
    });
}
