use super::*;
use crate::inputs::plain;
use crate::judge::ops::relation;
use crate::oracle::{judge_node_by, one_tensor, Op};
use coral_operator_values::math::{hyper_last, hyper_weights};

const WEIGHTS: &[u64] = &[4, 64, 20, 1, 1_000_000, 1, 1_000_000, 1];
const LAST: &[u64] = &[4, 64, 1, 1_000_000, 1, 1_000_000, 1];

fn op(id: &str, w: &[u64]) -> MixingOp {
    MixingOp::of_words(id, w)
        .expect("the family's")
        .expect("words")
        .0
}

/// The copies, the projection of `rows` rows, the scales and the offsets.
fn operands(rows: usize) -> [Vec<f64>; 4] {
    let of = |port: usize, n: usize, by: f64| -> Vec<f64> {
        let x = plain(5, port, n).into_iter().zip(plain(6, port, n));
        x.map(|(a, b)| f64::from((by * (a + b / 1031.0)) as f32))
            .collect()
    };
    [
        plain(4, 0, 256).iter().map(|x| 3.0 * x).collect(),
        of(1, rows * 256, 0.1),
        vec![0.75, 1.5, -1.0][..if rows == 4 { 1 } else { 3 }].to_vec(),
        of(3, rows, 1.0),
    ]
}

/// **Both are worked out as `coral-operator-values` has them**, by which the walk of the model's
/// graph is held.
#[test]
fn the_mixing_weights_are_the_models() {
    let near = |got: &[f64], want: &[f64]| {
        assert_eq!(got.len(), want.len());
        assert!(got
            .iter()
            .zip(want)
            .all(|(a, b)| (a - b).abs() < 1e-13 * b.abs()));
    };
    let of = operands(24);
    let args = of.each_ref().map(|x| one_tensor(x));
    let got = op("coral/hyper-weights", WEIGHTS)
        .value(&args)
        .expect("a value");
    near(
        &got.values,
        &hyper_weights(of.each_ref().map(|x| &x[..]), 4, 20, 1e-6, 1e-6),
    );
    let of = operands(4);
    let args = of.each_ref().map(|x| one_tensor(x));
    let got = op("coral/hyper-last", LAST).value(&args).expect("a value");
    near(
        &got.values,
        &hyper_last(of.each_ref().map(|x| &x[..]), 1e-6, 1e-6),
    );
}

/// **At V4's width the weights are known far closer than a norm asks of what they are mixed into**,
/// whose numbers may be off by a 2^30th: beside levels of a thousand terms' size each weight is
/// within a 2^36th. They are those of the sums as `fsum` has them. Control: that of plain sums, a
/// rounding for each of the 16,384 terms, is not.
#[test]
fn many_terms_leave_the_weights_exact() {
    let words: &[u64] = &[4, 4096, 20, 1, 1_000_000, 1, 1_000_000, 1];
    let mixing = op("coral/hyper-weights", words);
    let n = 4 * 4096;
    let of = [
        plain(4, 0, n),
        plain(5, 1, 24 * n).iter().map(|x| x / 4.0).collect(),
        vec![1.0; 3],
        plain(6, 3, 24),
    ];
    let args = of.each_ref().map(|x| one_tensor(x));
    let parts = mixing.parts(&args).expect("operands");
    let levels = mixing.levels(&parts, parts.f);
    let root = mixing.root(&of[0]);
    for (i, row) in of[1].chunks(n).enumerate() {
        let want = dot(row, &of[0]).0 / root + of[3][i];
        assert!((levels.z[i] - want).abs() <= levels.bounds[i], "row {i}");
        assert!(levels.sizes[i] > 1000.0, "row {i}: {}", levels.sizes[i]);
        let plain = crate::oracle::sum::gamma(n) * levels.sizes[i];
        assert!(plain > 2f64.powi(-30), "row {i}: {plain}");
    }
    let got = mixing.value(&args).expect("a value");
    for (x, bound) in got.values.iter().zip(&got.bounds) {
        assert!(*bound < 2f64.powi(-36) * x, "{x}: {bound}");
    }
}

/// **A weight of a way in lies above 0 and at most its epsilon above 1**, however far its level: a
/// sigmoid's. What is said of the mistakes at these weights rests on it
/// ([`crate::fused::not_shown_here`]).
#[test]
fn a_weight_of_a_way_in_is_a_part_of_one() {
    for far in [0.0, 1.0, 30.0, 700.0, 1e30] {
        for (id, words, rows) in [
            ("coral/hyper-weights", WEIGHTS, 24),
            ("coral/hyper-last", LAST, 4),
        ] {
            let mut of = operands(rows);
            of[3] = (0..rows)
                .map(|i| if i % 2 == 0 { far } else { -far })
                .collect();
            let args = of.each_ref().map(|x| one_tensor(x));
            let got = op(id, words).value(&args).expect("a value").values;
            let within = |x: &f64| *x > 0.0 && *x <= 1.0 + 1.1e-6;
            assert!(got[..4].iter().all(within), "{id} {far}: {got:?}");
        }
    }
}

/// **A number of 32 bits read with 11 significant ones**, against numbers worked out by hand: a tie
/// goes to the even one.
#[test]
fn a_card_reads_a_weight_with_11_bits() {
    for (x, want) in [
        (0.0, 0.0),
        (1.0, 1.0),
        (1.0 + 2f64.powi(-11), 1.0),
        (1.0 + 3.0 * 2f64.powi(-11), 1.0 + 2f64.powi(-9)),
        (-1.0 - 2f64.powi(-10), -1.0 - 2f64.powi(-10)),
        (2.0 - 2f64.powi(-20), 2.0),
    ] {
        assert_eq!(of_11_bits(x), want, "{x}");
    }
    let x = 0.3f32;
    assert!((of_11_bits(f64::from(x)) / f64::from(x) - 1.0).abs() <= 2f64.powi(-11));
}

/// **Both readings of the weight are right, and what lies as far away on the other side of them is
/// not**: the results by the whole weight and by the one of 11 bits pass; that of a weight of 8
/// bits is refused.
#[test]
fn both_readings_of_the_weight_are_right() {
    let of = operands(24);
    let args = of.each_ref().map(|x| one_tensor(x));
    let (node, _) = Op::from_attributes("coral/hyper-weights", WEIGHTS).expect("words");
    let own = op("coral/hyper-weights", WEIGHTS);
    let right = own.value(&args).expect("a value");
    let by = |round: &dyn Fn(f64) -> f64| {
        let f: Vec<f64> = of[1].iter().map(|x| round(*x)).collect();
        let args = [
            one_tensor(&of[0]),
            one_tensor(&f),
            one_tensor(&of[2]),
            one_tensor(&of[3]),
        ];
        own.value(&args).expect("a value").values
    };
    let rel = relation(&node, Elem::F32).expect("a rule");
    let refused = |got: &[f64]| {
        let bytes: Vec<u8> = got.iter().flat_map(|x| Elem::F32.encode(*x)).collect();
        judge_node_by(rel, &node, Elem::F32, &bytes, &right, &[], None).refusal
    };
    assert_eq!(refused(&by(&|x| x)), None);
    assert_eq!(refused(&by(&of_11_bits)), None);
    assert!(refused(&by(&|x| Elem::Bf16.round(x))).is_some());
}

/// **How far the result moves with copies that are not stored** covers what it does when they are
/// rounded to 16 bits, and no operand but the copies may move.
#[test]
fn the_weights_move_with_the_copies() {
    let of = operands(24);
    let copies: Vec<f64> = of[0].iter().map(|x| x * 1.0009).collect();
    let args = [
        one_tensor(&copies),
        one_tensor(&of[1]),
        one_tensor(&of[2]),
        one_tensor(&of[3]),
    ];
    let own = op("coral/hyper-weights", WEIGHTS);
    let right = own.value(&args).expect("a value");
    let stored: Vec<f64> = copies.iter().map(|x| Elem::Bf16.round(*x)).collect();
    let off: Vec<f64> = copies
        .iter()
        .zip(&stored)
        .map(|(a, b)| (a - b).abs())
        .collect();
    let far = own
        .carried(&args, &right, &[Some(&off), None, None, None])
        .expect("known");
    let args = [
        one_tensor(&stored),
        one_tensor(&of[1]),
        one_tensor(&of[2]),
        one_tensor(&of[3]),
    ];
    let other = own.value(&args).expect("a value").values;
    for (i, far) in far.iter().enumerate() {
        assert!((other[i] - right.values[i]).abs() <= 1.01 * far, "{i}");
    }
    assert!(own
        .carried(&args, &right, &[None, Some(&off), None, None])
        .is_err());
}
