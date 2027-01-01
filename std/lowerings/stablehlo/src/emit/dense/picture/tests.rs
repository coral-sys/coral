//! The operators of a picture's encoder, each number by its meaning with how far the program's may
//! be from it.
//!
//! **The limits**, with `u = 2^-24`. A byte times 2 less 255 is a whole number that f32 has, so its
//! quotient is rounded once. Axes exchanged compute nothing: 0. The mean of `n` rows of sixteenths
//! has an exact sum and one quotient. The norm: the sum of a line and its quotient, the distance
//! from the mean, its square, the sum and the quotient again, the epsilon, one addition, the root
//! as a function, two products and the bias. The GELU is the gate's formula with 1 behind it, and
//! has the gate's limit. Then the format's one rounding.
use super::super::super::OperatorInput;
use super::super::tests::by_meaning::{at_the_ends, gated};
use super::super::tests::gated_attention::uneven;
use super::super::tests::gemma::{gates, gelu_gated};
use super::super::tests::{check, flat, result_of, rows, Shape};
use crate::cases::{given, on_one_chip};
use crate::ir::{BinaryOperation, Element, Order};
use crate::tests::near::{exact, is_seen, limit, numbers_of, sum, NearNumber, BF16, F32_, FUNCTION};
use Element::{Bf16, F32, U32, U8};

/// The format words with their elements and one rounding of each.
const FORMATS: [(&str, u64, Element, f64); 2] = [("bf16", 0, Bf16, BF16), ("f32", 1, F32, F32_)];

/// `x / n`, rounded once.
fn over(x: NearNumber, n: usize) -> NearNumber {
    let part = |v: f64| v / n as f64;
    let (v, off) = (part(x.v), part(x.off));
    NearNumber { v, off }.rounded(F32_)
}

#[test]
fn every_byte_becomes_its_number() {
    // Two pictures of 256 bytes, the second the other way round.
    let bytes: Vec<f64> = (0..256).chain((0..256).rev()).map(f64::from).collect();
    let moved = |[factor, less, over]: [f64; 3], unit: f64| -> Vec<NearNumber> {
        let one = |x: &f64| exact(&[(factor * x - less) / over])[0];
        let once = |x: NearNumber| x.rounded(F32_).rounded(unit);
        bytes.iter().map(one).map(once).collect()
    };
    for (bits, format, element, unit) in FORMATS {
        let wanted = moved([2.0, 255.0, 255.0], unit);
        let name = format!("affine-{bits}");
        // The difference left out, and the picture from 0 to 1.
        is_seen(&name, &wanted, &moved([2.0, 0.0, 255.0], unit));
        is_seen(&name, &wanted, &moved([1.0, 0.0, 255.0], unit));
        let words = [256, 2, 255, 255, format];
        let made = result_of("coral/affine", &words, 2, &[(U8, Ok(&[2, 256]))]);
        let made = made.expect("it fits").expect("an operator");
        assert_eq!((made.element, &made.shape[..]), (element, &[2, 256][..]));
        let given = [rows(U8, 2, &bytes)];
        check(
            &name,
            "coral/affine",
            &words,
            2,
            &given,
            numbers_of(&wanted),
            limit(&wanted),
        );
    }
}

/// `items` tensors of `a` x `b` x `c` runs of `d`, number by number: that of `(p, k, j)` in the
/// result is that of `(p, j, k)`.
fn swapped(x: &[f64], [a, b, c, d]: [usize; 4]) -> Vec<f64> {
    let mut out = vec![];
    for item in x.chunks(a * b * c * d) {
        for (p, k, j) in (0..a * b * c).map(|r| (r / (b * c), r / b % c, r % b)) {
            let run = (p * b + j) * c + k;
            out.extend(&item[run * d..(run + 1) * d]);
        }
    }
    out
}

#[test]
fn the_middle_two_axes_change_places() {
    // As the encoder has them: with one block outside, with four sizes, and a weight's transpose.
    for words in [[1, 3, 4, 5], [2, 3, 4, 5], [1, 4, 6, 1]] {
        let [a, b, c, d] = words;
        let x = uneven(2 * a * b * c * d, 1);
        let wanted = swapped(&x, words);
        // Planted: nothing done, the axes of the other order, and the outer two in their place.
        assert_ne!(wanted, x);
        if b != c {
            assert_ne!(wanted, swapped(&x, [a, c, b, d]));
        }
        if a > 1 {
            assert_ne!(wanted, swapped(&x, [1, a, b, c * d]));
        }
        for (bits, _, element, _) in FORMATS {
            let name = format!("swap-axes-{a}-{b}-{c}-{d}-{bits}");
            let given = [rows(element, 2, &x)];
            let words = words.map(|n| n as u64);
            check(
                &name,
                "coral/swap-axes",
                &words,
                2,
                &given,
                wanted.clone(),
                0.0,
            );
        }
    }
}

/// How a norm is done wrong.
#[derive(Clone, Copy, PartialEq)]
enum Wrong {
    Nothing,
    BiasLeftOut,
    MeanLeftIn,
    OneLessInTheVariance,
}

/// Each line of `x`, as long as the weight, less its mean, over the root of its variance and
/// `epsilon`, times the weight, plus the bias.
fn normed(
    x: &[f64],
    [w, c]: [&[f64]; 2],
    epsilon: f64,
    unit: f64,
    wrong: Wrong,
) -> Vec<NearNumber> {
    let width = w.len();
    let line = |x: &[f64]| {
        let x = exact(x);
        let mut mean = over(sum(&x, &[(width, F32_)]), width);
        if wrong == Wrong::MeanLeftIn {
            mean = exact(&[0.0])[0];
        }
        mean.v = -mean.v;
        let centred: Vec<_> = x.iter().map(|v| sum(&[*v, mean], &[(1, F32_)])).collect();
        let squares: Vec<_> = centred.iter().map(|v| v.times(*v)).collect();
        let of = width - usize::from(wrong == Wrong::OneLessInTheVariance);
        let variance = over(sum(&squares, &[(width, F32_)]), of);
        let epsilon = exact(&[epsilon])[0].rounded(F32_);
        let under = sum(&[variance, epsilon], &[(1, F32_)]);
        let factor = at_the_ends(under, FUNCTION, |m| 1.0 / m.sqrt());
        let mut out = vec![];
        for (v, (w, c)) in centred.iter().zip(w.iter().zip(c)) {
            let weighed = v.times(factor).rounded(F32_).times(exact(&[*w])[0]);
            let c = if wrong == Wrong::BiasLeftOut { 0.0 } else { *c };
            let all = sum(&[weighed.rounded(F32_), exact(&[c])[0]], &[(1, F32_)]);
            out.push(all.rounded(unit));
        }
        out
    };
    x.chunks(width).flat_map(line).collect()
}

#[test]
fn a_norm_takes_the_mean_away_and_adds_a_bias() {
    let (w, c) = (uneven(6, 2), uneven(6, 3));
    // Two items of three places. The second place is so small that the epsilon counts most there.
    let mut x = uneven(6 * 6, 1);
    for small in &mut x[6..12] {
        *small /= 4096.0;
    }
    let by = [&w[..], &c];
    for (bits, format, element, unit) in FORMATS {
        // The encoder's epsilon, and one that is seen in every place.
        for (over, under) in [(1, 1_000_000), (3, 2)] {
            let epsilon = over as f64 / under as f64;
            let wanted = normed(&x, by, epsilon, unit, Wrong::Nothing);
            let name = format!("layer-norm-{over}-{under}-{bits}");
            for wrong in [
                Wrong::BiasLeftOut,
                Wrong::MeanLeftIn,
                Wrong::OneLessInTheVariance,
            ] {
                is_seen(&name, &wanted, &normed(&x, by, epsilon, unit, wrong));
            }
            // Another epsilon, as this one of torch's own.
            is_seen(&name, &wanted, &normed(&x, by, 1e-5, unit, Wrong::Nothing));
            check(
                &name,
                "coral/layer-norm",
                &[3, 6, over, under, format],
                2,
                &[
                    rows(element, 2, &x),
                    flat(element, &[6], &w),
                    flat(element, &[6], &c),
                ],
                numbers_of(&wanted),
                limit(&wanted),
            );
        }
    }
}

/// The small numbers that a GELU gives far below 0 are compared as parts of themselves: each is
/// multiplied by a large number behind the operator, as the gate's test has them.
#[test]
fn a_gelu_without_a_gate_is_right_where_it_is_nearly_closed() {
    let (x, up) = gates();
    for (bits, format, element, unit) in FORMATS {
        let wanted = gelu_gated(&x, &up, unit);
        let name = format!("dense-gelu-tanh-{bits}");
        is_seen(&name, &wanted, &gated(&exact(&x), &exact(&up)));
        is_seen(&name, &wanted, &exact(&x));
        let shape = [2, 16];
        let inputs = [
            given(element, &shape, x.clone()),
            given(F32, &shape, up.clone()),
        ];
        on_one_chip(
            &name,
            &inputs,
            &[numbers_of(&wanted)],
            limit(&wanted),
            |b, v| {
                let words = [16, format];
                let made = super::operator(
                    b,
                    "coral/gelu-tanh",
                    &words,
                    2,
                    &[OperatorInput::Rows(v[0])],
                )?;
                let made = b.convert(made.expect("an operator"), F32)?;
                Ok(vec![b.binary(BinaryOperation::Multiply, made, v[1])?])
            },
        );
    }
}

#[test]
fn a_mean_is_of_the_rows_of_one_group() {
    let (groups, width) = (2, 3);
    // 16 rows a group, as a block of the encoder has, and a number that no quotient is exact by.
    for count in [16, 3] {
        let x = uneven(2 * groups * count * width, 4);
        // Row `k` of group `g` is row `first(g, k)` of the item.
        let mean = |first: &dyn Fn(usize, usize) -> usize, unit: f64| -> Vec<NearNumber> {
            let mut out = vec![];
            for item in x.chunks(groups * count * width) {
                for (g, e) in (0..groups * width).map(|i| (i / width, i % width)) {
                    let of = (0..count)
                        .map(|k| item[first(g, k) * width + e])
                        .sum::<f64>();
                    out.push(over(exact(&[of])[0], count).rounded(unit));
                }
            }
            out
        };
        for (bits, format, element, unit) in FORMATS {
            let wanted = mean(&|g, k| g * count + k, unit);
            let name = format!("mean-rows-{count}-{bits}");
            // Planted: every so-and-so-manieth row, as where the blocks were not gathered.
            is_seen(&name, &wanted, &mean(&|g, k| k * groups + g, unit));
            check(
                &name,
                "coral/mean-rows",
                &[groups as u64, count as u64, width as u64, format],
                2,
                &[rows(element, 2, &x)],
                numbers_of(&wanted),
                limit(&wanted),
            );
        }
    }
}

/// A number that is none makes its own line sick and no bit of another, of the item or of the
/// other one.
#[test]
fn a_sick_patch_stays_in_its_place() {
    /// An operator, its words, and which numbers are sick.
    type Case = (&'static str, &'static [u64], fn(usize) -> bool);
    let x = uneven(2 * 12, 5);
    let mut sick = x.clone();
    sick[6] = f64::NAN;
    let (weight, bias) = (uneven(4, 6), uneven(4, 7));
    // Line 1 of three lines of 4; number 6 alone; and element 2 of the mean of lines 0 to 2.
    let cases: [Case; 3] = [
        ("coral/layer-norm", &[3, 4, 1, 1_000_000, 1], |i| i / 4 == 1),
        ("coral/gelu-tanh", &[12, 1], |i| i == 6),
        ("coral/mean-rows", &[1, 3, 4, 1], |i| i == 2),
    ];
    for (id, words, at) in cases {
        let long = if id == "coral/mean-rows" { 8 } else { 24 };
        let equal: Vec<f64> = (0..long).map(|i| f64::from(u8::from(!at(i)))).collect();
        let inputs = [
            given(F32, &[2, 12], x.clone()),
            given(F32, &[2, 12], sick.clone()),
            given(F32, &[4], weight.clone()),
            given(F32, &[4], bias.clone()),
        ];
        let name = format!("dense-sick-{}", id.trim_start_matches("coral/"));
        on_one_chip(&name, &inputs, &[equal], 0.0, |b, v| {
            let mut run = |x| {
                let mut of = vec![OperatorInput::Rows(x)];
                if id == "coral/layer-norm" {
                    of.extend([OperatorInput::Flat(v[2]), OperatorInput::Flat(v[3])]);
                }
                let made = super::operator(b, id, words, 2, &of)?.expect("an operator");
                b.bits_as(made, U32)
            };
            let (alone, beside) = (run(v[0])?, run(v[1])?);
            Ok(vec![b.compare(Order::Eq, alone, beside)?])
        });
    }
}

/// The sizes of Gemma 3 27B, one picture.
#[test]
fn each_operator_has_a_text_at_the_encoders_sizes() {
    let (pixels, patches) = (2_408_448, 4096 * 1152);
    let row: Shape = (Bf16, Ok(&[1, 4096 * 1152]));
    let one: Shape = (Bf16, Err(&[1152]));
    let cases: [(&str, &[u64], &[Shape], u64); 5] = [
        (
            "coral/affine",
            &[pixels, 2, 255, 255, 0],
            &[(U8, Ok(&[1, 2_408_448]))],
            pixels,
        ),
        (
            "coral/swap-axes",
            &[64, 42, 64, 14],
            &[(Bf16, Ok(&[1, 2_408_448]))],
            pixels,
        ),
        (
            "coral/layer-norm",
            &[4096, 1152, 1, 1_000_000, 0],
            &[row, one, one],
            patches,
        ),
        (
            "coral/gelu-tanh",
            &[4096 * 4304, 0],
            &[(Bf16, Ok(&[1, 4096 * 4304]))],
            4096 * 4304,
        ),
        ("coral/mean-rows", &[256, 16, 1152, 0], &[row], 256 * 1152),
    ];
    for (id, words, inputs, length) in cases {
        let made = result_of(id, words, 1, inputs);
        let made = made.expect("it fits").expect("an operator");
        assert_eq!(
            (made.element, &made.shape[..]),
            (Bf16, &[1, length][..]),
            "{id}"
        );
    }
}

#[test]
fn what_does_not_fit_the_words_is_refused() {
    let refused = |id: &str, words: &[u64], inputs: &[Shape]| {
        assert!(result_of(id, words, 2, inputs).is_err(), "{id} {words:?}");
    };
    let row: Shape = (Bf16, Ok(&[2, 12]));
    let shared: Shape = (Bf16, Err(&[4]));
    for words in [
        &[12, 2, 255, 0, 0][..],
        &[12, 2, 0, 255, 0],
        &[12, 2, 255, 1 << 25, 0],
    ] {
        refused("coral/affine", words, &[row]);
    }
    refused("coral/affine", &[11, 2, 255, 255, 0], &[row]);
    refused("coral/swap-axes", &[1, 3, 5, 1], &[row]);
    refused("coral/swap-axes", &[1, 3, 4], &[row]);
    refused("coral/layer-norm", &[3, 4, 0, 1, 0], &[row, shared, shared]);
    refused("coral/layer-norm", &[3, 4, 1, 0, 0], &[row, shared, shared]);
    refused("coral/layer-norm", &[3, 4, 1, 1, 0], &[row, shared]);
    refused(
        "coral/layer-norm",
        &[3, 4, 1, 1, 0],
        &[row, shared, (Bf16, Err(&[3]))],
    );
    refused("coral/gelu-tanh", &[12, 2], &[row]);
    refused("coral/gelu-tanh", &[12, 0], &[row, row]);
    refused("coral/mean-rows", &[3, 0, 4, 0], &[row]);
    refused("coral/mean-rows", &[3, 2, 4, 0], &[row]);
}
