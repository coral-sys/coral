//! Rotary position by pairs of neighbours.
use super::{check, numbers, result_of, rows, BF16};
use crate::ir::Element::{Bf16, F32};
use crate::why::EmitError;

const DIM: usize = 6;
const HALF: usize = DIM / 2;

/// Each head of `x` with its pairs turned: `partner` gives for number `i` of a head the place in
/// the head of what the sine is times, and its sign.
fn turned(x: &[f64], cos: &[f64], sin: &[f64], partner: fn(usize) -> (usize, f64)) -> Vec<f64> {
    let heads = x.len() / DIM / (cos.len() / HALF);
    let one = |at: usize| {
        let (head, i) = (at / DIM, at % DIM);
        let angle = head / heads * HALF + i / 2;
        let (other, sign) = partner(i);
        x[at] * cos[angle] + sign * x[head * DIM + other] * sin[angle]
    };
    (0..x.len()).map(one).collect()
}

/// The operator's: the second of the pair, negated, for the first, and the first for the second.
fn neighbour(i: usize) -> (usize, f64) {
    (i ^ 1, if i.is_multiple_of(2) { -1.0 } else { 1.0 })
}

#[test]
fn rotary_position_turns_neighbours_in_their_places() {
    // Two items of two places; two heads, and one head as the key is. The cosines and sines are any
    // numbers, other ones for each pair.
    for (heads, seed) in [(2, 30), (1, 33)] {
        let x = numbers(2 * 2 * heads * DIM, seed);
        let (cos, sin) = (
            numbers(2 * 2 * HALF, seed + 1),
            numbers(2 * 2 * HALF, seed + 2),
        );
        let want = turned(&x, &cos, &sin, neighbour);
        // Two products of sixteenths: exact in f32.
        for (name, format, e, tolerance) in [("bf16", 0, Bf16, BF16), ("f32", 1, F32, 0.0)] {
            let given = [rows(e, 2, &x), rows(e, 2, &cos), rows(e, 2, &sin)];
            let words = [2, heads as u64, DIM as u64, format];
            let name = format!("rotate-pairs-{heads}-{name}");
            let want = want.clone();
            check(
                &name,
                "coral/rotate-pairs",
                &words,
                2,
                &given,
                want,
                tolerance,
            );
        }
        // The other sign, and pairs of a number with the one half a head on, are seen by the case.
        let other_sign = |i: usize| (i ^ 1, -neighbour(i).1);
        let halves = |i: usize| {
            if i < HALF {
                (i + HALF, -1.0)
            } else {
                (i - HALF, 1.0)
            }
        };
        for (what, partner) in [
            ("sign", other_sign as fn(usize) -> _),
            ("halves", halves as fn(usize) -> _),
        ] {
            let wrong = turned(&x, &cos, &sin, partner);
            let far = |(a, b): (&f64, &f64)| (a - b).abs() / a.abs().max(1.0);
            let most = want.iter().zip(&wrong).map(far).fold(0.0, f64::max);
            assert!(most > 10.0 * BF16, "{what}: {most}");
        }
    }
}

#[test]
fn pairs_that_do_not_fit_are_refused() {
    let row = (Bf16, Ok(&[2, 6][..]));
    let angles = (F32, Ok(&[2, 3][..]));
    let made = |words: &[u64], inputs: &[_]| result_of("coral/rotate-pairs", words, 2, inputs);
    assert!(made(&[1, 1, 6, 0], &[row, angles, angles]).is_ok());
    let odd = (Bf16, Ok(&[2, 5][..]));
    for (what, words, inputs) in [
        ("a head of five", [1, 1, 5, 0], [odd, angles, angles]),
        // As the half-split form has them: each angle twice.
        ("as many cosines as numbers", [1, 1, 6, 0], [row, row, row]),
        ("two heads for one", [1, 2, 6, 0], [row, angles, angles]),
        ("a format that is none", [1, 1, 6, 2], [row, angles, angles]),
    ] {
        let made = made(&words, &inputs);
        assert!(
            matches!(made, Err(EmitError::Shape { .. })),
            "{what}: {made:?}"
        );
    }
}
