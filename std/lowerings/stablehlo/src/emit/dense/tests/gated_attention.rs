//! What the gated attention of Qwen 3.6 has beside a Llama's: the norm by `1 + w`, and the sigmoid
//! gate. Each number is worked out with how far the program's may be from it ([`NearNumber`]).
use super::super::super::OperatorInput;
use super::{check, flat, rows, In};
use crate::cases::{given, on_one_chip};
use crate::ir::{Element, Order};
use crate::tests::near::{exact, is_seen, limit, numbers_of, sum, NearNumber, BF16, F32_, FUNCTION};
use Element::{Bf16, F32, U16};

/// The format words with their elements and one rounding of each.
const FORMATS: [(&str, u64, Element, f64); 2] = [("bf16", 0, Bf16, BF16), ("f32", 1, F32, F32_)];

/// `n` numbers that a bf16 has exactly: sixteenths, from 1/16 to 63/16 on both sides, no two
/// neighbours the same and none of them 0.
pub fn uneven(n: usize, seed: usize) -> Vec<f64> {
    let one = |i: usize| (((i * i * 7 + i * 13 + seed * 11) % 63) as f64 + 1.0) / 16.0;
    let sign = |i: usize| {
        if (i + seed).is_multiple_of(3) {
            -1.0
        } else {
            1.0
        }
    };
    (0..n).map(|i| sign(i) * one(i)).collect()
}

/// Each line of `x`, as long as `weight`, times the weight over the root of its mean square and
/// `epsilon`, a number that f32 has. Rounded in f32: each square and the additions of the sum, the
/// mean, the addition of epsilon, the root as a function, two products; then once by `unit`.
fn normed(x: &[f64], weight: &[NearNumber], epsilon: f64, unit: f64) -> Vec<NearNumber> {
    let width = weight.len();
    let line = |x: &[f64]| {
        let x = exact(x);
        let squares: Vec<NearNumber> = x.iter().map(|v| v.times(*v)).collect();
        let all = sum(&squares, &[(width, F32_)]);
        let mean = NearNumber {
            v: all.v / width as f64,
            off: all.off / width as f64,
        };
        let under = sum(&[mean.rounded(F32_), exact(&[epsilon])[0]], &[(1, F32_)]);
        let v = 1.0 / under.v.sqrt();
        let off = 1.0 / (under.v - under.off).sqrt() - v;
        let factor = NearNumber { v, off }.rounded(FUNCTION);
        let one = |(v, w): (&NearNumber, &NearNumber)| {
            let normed = v.times(factor).rounded(F32_);
            normed.times(*w).rounded(F32_).rounded(unit)
        };
        x.iter().zip(weight).map(one).collect::<Vec<_>>()
    };
    x.chunks(width).flat_map(line).collect()
}

/// [`normed`] by `1 + w`, an addition in f32.
pub fn normed_plus_one(x: &[f64], w: &[f64], epsilon: f64, unit: f64) -> Vec<NearNumber> {
    let one = |w: &f64| exact(&[1.0 + w])[0].rounded(F32_);
    normed(x, &w.iter().map(one).collect::<Vec<_>>(), epsilon, unit)
}

/// Planted: the stored weight as if it were the applied one.
pub fn normed_by_stored(x: &[f64], w: &[f64], epsilon: f64, unit: f64) -> Vec<NearNumber> {
    normed(x, &exact(w), epsilon, unit)
}

/// `x[i] / (1 + exp(-gate[i / each]))`: the logistic, a product in f32, then once by `unit`.
pub fn gated(gate: &[f64], x: &[f64], unit: f64) -> Vec<NearNumber> {
    let each = x.len() / gate.len();
    let gate = exact(gate);
    let one = |(i, v): (usize, NearNumber)| {
        let open = gate[i / each].logistic();
        open.times(v).rounded(F32_).rounded(unit)
    };
    exact(x).into_iter().enumerate().map(one).collect()
}

/// Planted: the gate itself, without its sigmoid.
pub fn gated_without_sigmoid(gate: &[f64], x: &[f64]) -> Vec<NearNumber> {
    let each = x.len() / gate.len();
    let one = |(i, v): (usize, &f64)| v * gate[i / each];
    exact(&x.iter().enumerate().map(one).collect::<Vec<_>>())
}

#[test]
fn a_norm_by_one_plus_the_weight() {
    // Two items of three places of width 6. An epsilon of 3/2 is large enough to be seen, and the
    // second place is all but zero, so that it counts most there.
    let (mut x, w) = (uneven(6 * 6, 1), uneven(6, 2));
    for small in &mut x[6..12] {
        *small /= 256.0;
    }
    for (bits, format, element, unit) in FORMATS {
        let wanted = normed_plus_one(&x, &w, 1.5, unit);
        let name = format!("rms-norm-plus-one-{bits}");
        is_seen(&name, &wanted, &normed_by_stored(&x, &w, 1.5, unit));
        check(
            &name,
            "coral/rms-norm-plus-one",
            &[3, 6, 3, 2, format],
            2,
            &[rows(element, 2, &x), flat(element, &[6], &w)],
            numbers_of(&wanted),
            limit(&wanted),
        );
    }
}

#[test]
fn a_sigmoid_opens_each_gate_for_its_values() {
    let x = uneven(2 * 6, 3);
    // A gate a value, two gates of three values, and one gate for all.
    for (gates, each) in [(6, 1), (2, 3), (1, 6)] {
        let gate = uneven(2 * gates, 4);
        for (bits, format, element, unit) in FORMATS {
            let wanted = gated(&gate, &x, unit);
            let name = format!("gated-sigmoid-{gates}-{bits}");
            is_seen(&name, &wanted, &gated_without_sigmoid(&gate, &x));
            check(
                &name,
                "coral/gated-sigmoid",
                &[gates as u64, each, format],
                2,
                &[rows(element, 2, &gate), rows(element, 2, &x)],
                numbers_of(&wanted),
                limit(&wanted),
            );
        }
    }
}

/// Case `name`: the operator for two rows of numbers alone and with one of them made sick, as bits,
/// and where the bits of the two results are equal: everywhere but in `sick` places.
fn healthy_places_keep_their_bits(
    name: &str,
    id: &str,
    words: &[u64],
    other: &In,
    (x, made_sick): (&[f64], &[f64]),
    sick: impl Fn(usize) -> bool,
) {
    let equal: Vec<f64> = (0..x.len())
        .map(|i| f64::from(u8::from(!sick(i))))
        .collect();
    let shape = [2, x.len() as u64 / 2];
    let (In::Rows(element, other_shape, numbers) | In::Flat(element, other_shape, numbers)) = other;
    let inputs = [
        given(U16, &shape, x),
        given(U16, &shape, made_sick),
        given(*element, other_shape, numbers.clone()),
    ];
    on_one_chip(name, &inputs, &[equal], 0.0, |b, v| {
        let mut run = |x| {
            let x = OperatorInput::Rows(b.bits_as(x, Bf16)?);
            let inputs = match other {
                In::Flat(..) => [x, OperatorInput::Flat(v[2])],
                In::Rows(..) => [OperatorInput::Rows(v[2]), x],
            };
            let made = crate::emit::operator(b, id, words, 2, &inputs)?.expect("an operator");
            b.bits_as(made, U16)
        };
        let (alone, beside) = (run(v[0])?, run(v[1])?);
        Ok(vec![b.compare(Order::Eq, alone, beside)?])
    });
}

/// A number that is none, and one whose square is past the largest f32, change the place that they
/// stand in and no bit of another: not of the item's other places, nor of the other item.
#[test]
fn a_sick_number_changes_its_own_place_alone() {
    let bits = |v: &f64| f64::from((*v as f32).to_bits() >> 16);
    let x: Vec<f64> = uneven(2 * 12, 5).iter().map(bits).collect();
    for (sort, number) in [
        ("none", f64::from(0x7fc0)),
        ("large", bits(&2f64.powi(100))),
    ] {
        // Number 2 of the second of three places of item 0.
        let mut sick = x.clone();
        sick[6] = number;
        let weight = flat(Bf16, &[4], &uneven(4, 6));
        healthy_places_keep_their_bits(
            &format!("sick-norm-plus-one-{sort}"),
            "coral/rms-norm-plus-one",
            &[3, 4, 1, 1_000_000, 0],
            &weight,
            (&x, &sick),
            |i| i / 4 == 1,
        );
        let gate = rows(Bf16, 2, &uneven(2 * 12, 7));
        healthy_places_keep_their_bits(
            &format!("sick-gated-sigmoid-{sort}"),
            "coral/gated-sigmoid",
            &[12, 1, 0],
            &gate,
            (&x, &sick),
            |i| i == 6,
        );
        healthy_places_keep_their_bits(
            &format!("sick-gated-gelu-tanh-{sort}"),
            "coral/gated-gelu-tanh",
            &[12, 0],
            &gate,
            (&x, &sick),
            |i| i == 6,
        );
    }
}
