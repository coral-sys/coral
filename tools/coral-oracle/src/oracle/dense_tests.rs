//! The dense ops on hand-checked small cases, each with one wrong-oracle control through the judge
//! (a plausible wrong definition whose value the op's relation refuses against the right oracle's
//! output).
use super::super::tests::wrong_oracle_refused;
use super::super::sum::U;
use crate::judge::stored::Elem;
use super::*;

fn exact(v: &[f64]) -> Term<'_> {
    Term {
        values: v,
        bounds: &[],
    }
}

#[test]
fn add_hand_cases() {
    let v = add(&[exact(&[1.5, -2.0]), exact(&[0.25, 2.0])]).expect("same lengths");
    assert_eq!(v, Value::exact(vec![1.75, 0.0]));
    let v = add(&[exact(&[1.0]), exact(&[2f64.powi(-60)])]).expect("same lengths");
    assert_eq!(
        (v.values[0], v.bounds[0]),
        (1.0, U),
        "an inexact add carries one rounding"
    );
    let v = add(&[exact(&[1.0]), exact(&[2f64.powi(-60)]), exact(&[-1.0])]).expect("three tensors");
    assert_eq!(
        v,
        Value::exact(vec![2f64.powi(-60)]),
        "three tensors: one correctly rounded sum, exact here"
    );
    assert!(add(&[exact(&[1.0]), exact(&[1.0, 2.0])]).is_err());
    assert!(add(&[]).is_err());
    // Control: the last tensor dropped.
    let right = add(&[exact(&[1.5, -2.0]), exact(&[0.25, 2.0]), exact(&[4.0, 4.0])]).expect("ok");
    let wrong = add(&[exact(&[1.5, -2.0]), exact(&[0.25, 2.0])]).expect("ok");
    wrong_oracle_refused("coral/add", &right, &wrong);
}

/// **An element that nearly cancelled has its own error, not one of the whole row**: with
/// `x = [1, d]` known to `b` each, `y_1` is off by what `d + b` in the place of `d` changes, and
/// the bound holds it and is no more than four times that. An error of the whole row is refused
/// above 2^-30, whichever element has it.
#[test]
fn a_norm_carries_the_error_of_each_element() {
    let (d, b) = (1e-7, 1e-15);
    let of = |x: [f64; 2], bounds: &[f64]| {
        rms_norm(
            &Term { values: &x, bounds },
            &[1.0, 1.0],
            2,
            1,
            1_000_000,
            0,
        )
    };
    let v = of([1.0, d], &[b, b]).expect("one small element");
    let off = of([1.0, d + b], &[]).expect("exact").values[1] - v.values[1];
    assert!(
        off > 0.0 && off <= v.bounds[1] && v.bounds[1] <= 4.0 * off,
        "{off} {:?}",
        v.bounds
    );
    let v = of([1.0, 0.0], &[0.0, b]).expect("a sum of 0");
    assert!(v.values[1] == 0.0 && v.bounds[1] >= b, "{:?}", v.bounds);
    for bounds in [[1e-8, 0.0], [0.0, 1e-8]] {
        assert!(of([1.0, d], &bounds)
            .expect_err("refused")
            .contains("above 2^-30"));
    }
}

/// `x = [3, 4]`, `w = [1, 2]`, `eps = 7/2`: `mean(x^2) + eps = 12.5 + 3.5 = 16`, so
/// `y = [3, 8] / 4 = [0.75, 2]`.
#[test]
fn rms_norm_hand_case() {
    let v = rms_norm(&exact(&[3.0, 4.0]), &[1.0, 2.0], 2, 7, 2, 0).expect("one row");
    assert_eq!(v.values, vec![0.75, 2.0]);
    // x = [1, 1], eps = 3: 1 / sqrt(4) = 0.5.
    let v = rms_norm(&exact(&[1.0, 1.0]), &[1.0, 1.0], 2, 3, 1, 0).expect("one row");
    assert_eq!(v.values, vec![0.5, 0.5]);
    assert!(
        rms_norm(&exact(&[1.0, 2.0, 3.0]), &[1.0, 1.0], 2, 1, 1, 0).is_err(),
        "3 elements are not rows of 2"
    );
    assert!(
        rms_norm(&exact(&[1.0, 2.0]), &[1.0, 1.0], 2, 0, 1, 0).is_err(),
        "an epsilon numerator of 0"
    );
    // The weight form `1 + w` (Gemma's), and each form refused for the other. A weight of -1 gives
    // 0 exactly.
    let of = |offset| rms_norm(&exact(&[3.0, 4.0]), &[1.0, 2.0], 2, 7, 2, offset).expect("ok");
    assert_eq!(of(1).values, [1.5, 3.0]);
    wrong_oracle_refused("coral/rms-norm", &of(0), &of(1));
    wrong_oracle_refused("coral/rms-norm-plus-one", &of(1), &of(0));
    let none = rms_norm(&exact(&[3.0, 4.0]), &[-1.0, -1.0], 2, 7, 2, 1).expect("ok");
    assert_eq!(none, Value::exact(vec![0.0, 0.0]));
}

/// Head width 4, `x = [1, 2, 3, 4]` (so `rot(x) = [-3, -4, 1, 2]`), and a row whose two halves of
/// `cos` and `sin` are filled separately: `cos = [0.5, 1, 0.25, 2]`, `sin = [0.25, 0, 1, 0.5]` give
/// `[1 * 0.5 - 3 * 0.25, 2 * 1 - 4 * 0, 3 * 0.25 + 1 * 1, 4 * 2 + 2 * 0.5] = [-0.25, 2, 1.75, 9]`.
#[test]
fn rot_hand_case() {
    let (x, cos, sin) = (
        [1.0, 2.0, 3.0, 4.0],
        [0.5, 1.0, 0.25, 2.0],
        [0.25, 0.0, 1.0, 0.5],
    );
    let v = rotate(&exact(&x), &cos, &sin, 4).expect("one row, one head");
    assert_eq!(v, Value::exact(vec![-0.25, 2.0, 1.75, 9.0]));
    // Two heads share the row's cos and sin; two rows read their own.
    let v = rotate(
        &exact(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        &[0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0],
        &[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        4,
    )
    .expect("two rows of one head");
    assert_eq!(v.values, vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    assert!(
        rotate(&exact(&[1.0, 2.0, 3.0]), &[1.0; 3], &[0.0; 3], 3).is_err(),
        "an odd head width"
    );
    assert!(
        rotate(&exact(&x), &[1.0, 1.0], &[0.0, 0.0], 4).is_err(),
        "half-width cos and sin rows"
    );
    // Control 1: the half table, `cos[d mod h]` (both halves read the first half's values).
    let right = rotate(&exact(&x), &cos, &sin, 4).expect("ok");
    let wrong = Value::exact(vec![-0.25, 2.0, 3.0 * 0.5 + 1.0 * 0.25, 4.0]);
    wrong_oracle_refused("coral/rotate", &right, &wrong);
    // Control 2: interleaved pairs (0-1, 2-3), the other RoPE convention.
    let wrong = Value::exact(vec![
        1.0 * 0.5 - 2.0 * 0.25,
        2.0 * 1.0 + 1.0 * 0.0,
        3.0 * 0.25 - 4.0 * 1.0,
        4.0 * 2.0 + 3.0 * 0.5,
    ]);
    wrong_oracle_refused("coral/rotate", &right, &wrong);
}

/// `silu(0) = 0`, `silu(1) = 1 / (1 + e^-1)`, `silu(-1) = -1 / (1 + e)`; a very negative gate gives
/// a tiny finite value (no `e^800` overflow).
#[test]
fn silu_mul_hand_case() {
    let v = silu_mul(&[0.0, 1.0, -1.0, -800.0], &[2.0, 3.0, 4.0, 1.0]).expect("same lengths");
    let want = [
        0.0,
        3.0 * 0.731_058_578_630_004_9,
        -4.0 * 0.268_941_421_369_995_1,
    ];
    for (got, w) in v.values.iter().zip(want) {
        assert!((got - w).abs() <= 1e-15, "{got} vs {w}");
    }
    assert!(
        v.values[3] <= 0.0 && v.values[3] > -1e-300,
        "{}",
        v.values[3]
    );
    assert!(v.bounds.iter().all(|b| b.is_finite()));
    // Control: the operands swapped, silu(up) * gate.
    let right = silu_mul(&[0.5, 1.0, -1.0], &[2.0, 3.0, 4.0]).expect("ok");
    let wrong = silu_mul(&[2.0, 3.0, 4.0], &[0.5, 1.0, -1.0]).expect("ok");
    wrong_oracle_refused("coral/gated-silu", &right, &wrong);
}

/// GELU's tanh form at five gates (the numbers are the definition's, worked out in Python), and far
/// below 0, where `1 + tanh z` is 0 in `f64` and the result is `g e^2z`. Controls: the erf form,
/// SiLU, and the operands swapped.
#[test]
fn gelu_mul_hand_case() {
    let (gates, ups) = ([-3.0, -1.0, 0.0, 1.0, 2.5], [2.0; 5]);
    let twice = |x: [f64; 5]| Value::exact(x.map(|v| 2.0 * v).to_vec());
    let v = gelu_mul(&gates, &ups).expect("same lengths");
    let want = [
        -0.003_637_392_081_772_994,
        -0.158_808_009_391_723_24,
        0.0,
        0.841_191_990_608_276_8,
        2.484_915_733_910_001,
    ];
    for (got, w) in v.values.iter().zip(want) {
        assert!((got - 2.0 * w).abs() <= 1e-15, "{got} vs {w}");
    }
    let erf = [
        -0.004_049_694_094_89,
        -0.158_655_253_931_457,
        0.0,
        0.841_344_746_068_543,
        2.484_475_836_685_56,
    ];
    wrong_oracle_refused("coral/gated-gelu-tanh", &v, &twice(erf));
    wrong_oracle_refused(
        "coral/gated-gelu-tanh",
        &v,
        &silu_mul(&gates, &ups).expect("ok"),
    );
    wrong_oracle_refused(
        "coral/gated-gelu-tanh",
        &v,
        &gelu_mul(&ups, &gates).expect("ok"),
    );
    let far = gelu_mul(&[-8.0, -1e30, 1e30], &[1.0, 1.0, 1.0]).expect("ok");
    let z = std::f64::consts::FRAC_2_PI.sqrt() * (-8.0 - 0.044_715 * 512.0);
    let first = -8.0 * (2.0 * z).exp();
    assert!(
        (far.values[0] - first).abs() <= far.bounds[0] + first.abs() * 1e-15,
        "{} vs {first}",
        far.values[0]
    );
    assert_eq!(far.values[1..], [0.0, 1e30]);
    assert!(far.bounds.iter().all(|b| b.is_finite()));
}

/// Times 147 / 2, exactly. Controls: no scale, the scale twice, another model's; and that the root
/// of 5376, which 147 / 2 is in bf16, passes: the two differ by less than the elementwise rule
/// sees.
#[test]
fn scale_hand_case() {
    let x = [1.0, -2.0, 3.0, 0.0];
    let v = scale(&x, 147, 2).expect("a scale");
    assert_eq!(v, Value::exact(vec![73.5, -147.0, 220.5, 0.0]));
    for wrong in [1.0, 73.5 * 73.5, 50.5] {
        wrong_oracle_refused(
            "coral/scale",
            &v,
            &Value::exact(x.map(|x| x * wrong).to_vec()),
        );
    }
    let third = scale(&x, 1, 3).expect("a scale");
    assert!(
        third
            .bounds
            .iter()
            .zip(&x)
            .all(|(&b, &x)| (b > 0.0) == (x != 0.0)),
        "a third is rounded"
    );
    assert!(scale(&x, 0, 2).is_err() && scale(&x, 1, 0).is_err());
}

/// A rotation of a value that carries an error: each term's error comes through its cosine or sine.
#[test]
fn a_rotation_carries_its_operands_error() {
    let x = Term {
        values: &[1.0, 2.0],
        bounds: &[1e-9, 1e-8],
    };
    let v = rotate(&x, &[0.5, 0.25], &[2.0, -4.0], 2).expect("one head");
    assert_eq!(v.values, [0.5 - 4.0, 0.5 - 4.0]);
    for (b, want) in v.bounds.iter().zip([0.5e-9 + 2e-8, 0.25e-8 + 4e-9]) {
        assert!(*b >= want && *b <= want * 1.001, "{b} vs {want}");
    }
}

/// `x = [[1, 2], [3, 4]]`, `w = [[5, 6], [7, 8]]` (rows of k): `y = [[17, 23], [39, 53]]`; a
/// cancelling dot product falls back to the correctly rounded sum and is exact; a long one's plain
/// bound holds against the exact sum.
#[test]
fn gemm_hand_case() {
    let v = gemm(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0], 2, false).expect("2 by 2");
    assert_eq!(v.values, vec![17.0, 23.0, 39.0, 53.0]);
    assert!(
        v.bounds.iter().all(|&b| b > 0.0 && b < 1e-12),
        "the plain path's bound: {:?}",
        v.bounds
    );
    let big = 2f64.powi(30);
    let v = gemm(&[big, 1.0, -big], &[1.0, 1.0, 1.0], 3, false).expect("one cell");
    assert_eq!(
        v,
        Value::exact(vec![1.0]),
        "the plain bound (about 1e-6) is too loose for 1: recomputed exactly"
    );
    let n = 14336;
    let x: Vec<f64> = (0..n)
        .map(|i| f64::from((i * 37 % 255) as u8) / 64.0 - 2.0)
        .collect();
    let w: Vec<f64> = (0..n)
        .map(|i| f64::from((i * 91 % 251) as u8) / 32.0 - 4.0)
        .collect();
    let v = gemm(&x, &w, n, false).expect("one cell");
    let (exact, _) = super::super::sum::dot(&x, &w);
    let mags: f64 = x.iter().zip(&w).map(|(a, b)| (a * b).abs()).sum();
    assert!(
        (v.values[0] - exact).abs() <= v.bounds[0],
        "the bound holds: {} vs {exact}, {}",
        v.values[0],
        v.bounds[0]
    );
    assert!(
        v.bounds[0] <= super::super::sum::gamma(n + 3) * mags * 1.01
            || v.bounds[0] <= U * exact.abs()
    );
    assert!(gemm(&[1.0, 2.0, 3.0], &[1.0, 2.0], 2, false).is_err());
    // Control: the weight read as [k][n] (not transposed).
    let right = gemm(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0], 2, false).expect("ok");
    let wrong = Value::exact(vec![19.0, 22.0, 43.0, 50.0]);
    wrong_oracle_refused("coral/matmul", &right, &wrong);
}

/// In one output only the cancelling cell takes the exact path; an operand past 26 bits sends every
/// cell there.
#[test]
fn gemm_recomputes_only_the_loose_cells() {
    let big = 2f64.powi(30);
    let x = [big, 1.0, -big, 1.0, 2.0, 3.0];
    let w = [1.0, 1.0, 1.0];
    let v = gemm(&x, &w, 3, false).expect("two cells");
    assert_eq!(v.values, vec![1.0, 6.0]);
    assert_eq!(v.bounds[0], 0.0, "the cancelling cell: exact");
    assert!(v.bounds[1] > 0.0, "the other kept its plain bound");
    let v = gemm(&[0.1, 0.2], &[1.0, 1.0], 2, false).expect("one cell");
    assert!(
        v.bounds[0] <= U * v.values[0].abs() * 2.0,
        "53-bit operands: correctly rounded path"
    );
}

/// **A product that a later step reads is rounded once in every cell**, whatever its own allowance
/// would let pass: over 4,096 terms its bound is a two-hundredth of the plain one at most, it is
/// the number that the exact sum gives, and with a number added it is exact enough for that sum's
/// one rounding of 32 bits. Control: the plain sums of the same cells are not.
#[test]
fn a_product_that_is_read_on_is_rounded_once() {
    use crate::judge::relation::{judge_with, Extras, Relation};
    let (rows, n, k) = (3usize, 5usize, 4096usize);
    let val = |i: usize| ((i.wrapping_mul(2_654_435_761) >> 7) & 255) as f64 / 128.0 - 1.0;
    let x: Vec<f64> = (0..rows * k).map(|i| val(i) * 2f64.powi(42)).collect();
    let w: Vec<f64> = (0..n * k).map(|i| val(i + 12345)).collect();
    let (plain, once) = (
        gemm(&x, &w, k, false).expect("cells"),
        gemm(&x, &w, k, true).expect("cells"),
    );
    for i in 0..rows * n {
        let (exact, _) = super::super::sum::dot(&x[i / n * k..][..k], &w[i % n * k..][..k]);
        assert_eq!(once.values[i], exact, "cell {i}");
        assert!(
            once.bounds[i] <= U * exact.abs() && once.bounds[i] * 200.0 < plain.bounds[i],
            "cell {i}"
        );
    }
    let place: Vec<f64> = (0..rows * n).map(val).collect();
    let Ok(Relation::Within { class, .. }) = crate::judge::ops::entry("coral/add")
        .expect("a rule")
        .rule
        .at(Elem::F32)
    else {
        panic!("a sum's rule")
    };
    let refused = |of: &Value| {
        let sum = add(&[
            of.operand(),
            Term {
                values: &place,
                bounds: &[],
            },
        ])
        .expect("as long");
        let extras = Extras {
            bounds: &sum.bounds,
            ..Extras::default()
        };
        judge_with(
            class,
            Elem::F32,
            n as u64,
            &Elem::F32.stored(&sum.values),
            &sum.values,
            &extras,
        )
        .err()
    };
    assert_eq!(refused(&once), None);
    assert!(refused(&plain).is_some_and(|why| why.contains("not exact enough to judge by")));
}

/// **One long number anywhere in a large weight sends every cell to the correctly rounded path**:
/// the first, one in the middle and the last. Control: without it the cells keep their plain
/// bounds.
#[test]
fn one_long_number_in_a_large_weight_is_enough() {
    let (n, k) = (1040usize, 1024usize);
    let val = |i: usize| ((i.wrapping_mul(2_654_435_761) >> 7) & 255) as f64 / 128.0 + 1.0;
    let x: Vec<f64> = (0..k).map(val).collect();
    let mut w: Vec<f64> = (0..n * k).map(|i| val(i + 12345)).collect();
    let rounded = |w: &[f64]| {
        let v = gemm(&x, w, k, false).expect("one row");
        v.bounds
            .iter()
            .zip(&v.values)
            .filter(|(b, y)| **b <= U * y.abs())
            .count()
    };
    assert_eq!(rounded(&w), 0, "no cell cancels");
    for at in [0, n * k / 2, n * k - 1] {
        let was = std::mem::replace(&mut w[at], 0.1);
        assert_eq!(rounded(&w), n, "the long number at {at}");
        w[at] = was;
    }
}

/// **The largest served class's time** (Llama 1-GPU gate|up at 2048 rows: 2048 x 28672 x 4096,
/// 2.4e11 products). Run on the pool in release: `cargo test --release -p coral-oracle -- --ignored
/// --nocapture time_the_largest`.
#[test]
#[ignore = "about 3 GB and seconds of every core; run on the pool in release"]
fn time_the_largest_served_gemm_class() {
    let (rows, n, k) = (2048usize, 28672usize, 4096usize);
    let val = |i: usize| ((i.wrapping_mul(2_654_435_761) >> 7) & 255) as f64 / 128.0 - 1.0;
    let x: Vec<f64> = (0..rows * k).map(val).collect();
    let w: Vec<f64> = (0..n * k).map(|i| val(i + 12345)).collect();
    for read_on in [false, true] {
        let t = std::time::Instant::now();
        let v = gemm(&x, &w, k, read_on).expect("the class's shapes");
        let secs = t.elapsed().as_secs_f64();
        let once = |(b, y): &(&f64, &f64)| **b <= U * y.abs();
        let once = v.bounds.iter().zip(&v.values).filter(once).count();
        let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
        println!(
            "TIMING gemm {rows}x{n}x{k}, read on {read_on}: {secs:.1} s on {threads} threads, {} cells, {once} rounded once",
            v.values.len()
        );
        assert_eq!(v.values.len(), rows * n);
    }
}

/// Rows 2 and 0 of a 3-row table; an index past the table and a negative one give zero rows.
#[test]
fn lookup_hand_case() {
    let table = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let v = lookup(&table, &[2.0, 0.0, 3.0, -1.0], 2).expect("integer indices");
    assert_eq!(
        v,
        Value::exact(vec![5.0, 6.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    );
    assert!(lookup(&table, &[1.5], 2).is_err(), "a fractional index");
    // Control: an out-of-range index clamped to the table's edge rows, not a zero row.
    let wrong = Value::exact(vec![5.0, 6.0, 1.0, 2.0, 5.0, 6.0, 1.0, 2.0]);
    wrong_oracle_refused("coral/lookup", &v, &wrong);
}

/// A table of two rows, times 3 / 2, and two auxiliary rows: words 0 and 1 are the table's, 2 and 3
/// the auxiliary ones as they are. No other word names a row, and neither does 2 where there is
/// none.
#[test]
fn lookup_or_auxiliary_hand_case() {
    let (table, auxiliary) = ([2.0, 4.0, 6.0, 8.0], [1.0, 2.0, 3.0, 4.0]);
    let of = |word, there: Option<&[f64]>| lookup_or_auxiliary(word, &table, there, 2, (3, 2));
    assert_eq!(of(1.0, None), Ok(Value::exact(vec![9.0, 12.0])));
    assert_eq!(of(1.0, Some(&auxiliary)), Ok(Value::exact(vec![9.0, 12.0])));
    let v = of(3.0, Some(&auxiliary)).expect("the second auxiliary row");
    assert_eq!(v, Value::exact(vec![3.0, 4.0]));
    for (word, there) in [
        (4.0, Some(&auxiliary[..])),
        (2.0, None),
        (-1.0, Some(&auxiliary)),
        (2.5, Some(&auxiliary)),
    ] {
        assert!(of(word, there).is_err(), "word {word}");
    }
    // Control: an auxiliary row that is scaled as a word's is.
    wrong_oracle_refused(
        "coral/lookup-or-auxiliary",
        &v,
        &Value::exact(vec![4.5, 6.0]),
    );
}

/// Two places: rows `[1, 2]` and `[3, 4]` of a width-2 input beside rows `[5]` and `[6]` of a
/// width-1 input give rows `[1, 2, 5]` and `[3, 4, 6]`.
#[test]
fn concat_hand_case() {
    let v = concat(&[&[1.0, 2.0, 3.0, 4.0][..], &[5.0, 6.0][..]], 2);
    assert_eq!(v, Value::exact(vec![1.0, 2.0, 5.0, 3.0, 4.0, 6.0]));
    // Control: the inputs laid end to end (an all-gather's rank-major bytes, before the permute).
    wrong_oracle_refused(
        "coral/concat",
        &v,
        &Value::exact(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    );
}

/// Columns 1..3 of rows of 4.
#[test]
fn slice_hand_case() {
    let v = slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 4, 1, 2).expect("in range");
    assert_eq!(v, Value::exact(vec![2.0, 3.0, 6.0, 7.0]));
    assert!(
        slice(&[1.0, 2.0, 3.0, 4.0], 4, 3, 2).is_err(),
        "past the row"
    );
    // Control: the slice from column 0.
    wrong_oracle_refused("coral/slice", &v, &Value::exact(vec![1.0, 2.0, 5.0, 6.0]));
}

/// Width 4 (two angles), `theta = 10000`: frequencies 1 and `10000^(-1/2) = 0.01`; at position 2
/// the angles are 2 and 0.02, each twice. Stretched with factor 8, low 1, high 4: over an original
/// context of 100 the second frequency turns 0.16 times (slow: divided by 8), the first 15.9 times
/// (left alone); over 1571 the second turns 2.5 times and is blended strictly between. Controls:
/// the interleaved pairing (element `i` at angle `i / 2`) and the stretch ignored are refused.
#[test]
fn rope_angles_hand_case() {
    let close = |got: &[f64], want: &[f64]| {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "{got:?} vs {want:?}");
        }
    };
    let (c2, c02, s2, s02) = (
        -0.416_146_836_547_142_4,
        0.999_800_006_666_577_8,
        0.909_297_426_825_681_7,
        0.019_998_666_693_333_08,
    );
    let cos = rope_angles(&[2.0], 4, 10_000, None, Trig::Cos).expect("ok");
    close(&cos.values, &[c2, c02, c2, c02]);
    let sin = rope_angles(&[2.0], 4, 10_000, None, Trig::Sin).expect("ok");
    close(&sin.values, &[s2, s02, s2, s02]);
    assert!(
        cos.bounds.iter().all(|&b| b > 0.0 && b < 1e-12),
        "{:?}",
        cos.bounds
    );
    let slow = RopeStretch {
        factor: 8,
        low: 1,
        high: 4,
        original: 100,
    };
    let st = rope_angles(&[2.0], 4, 10_000, Some(slow), Trig::Cos).expect("ok");
    close(
        &st.values,
        &[c2, 0.999_996_875_001_627_6, c2, 0.999_996_875_001_627_6],
    );
    let mid = rope_angles(
        &[1.0],
        4,
        10_000,
        Some(RopeStretch {
            original: 1571,
            ..slow
        }),
        Trig::Sin,
    )
    .expect("ok");
    assert!(
        mid.values[1] > 0.001_25_f64.sin() && mid.values[1] < 0.01_f64.sin(),
        "blended: {}",
        mid.values[1]
    );
    assert!(
        rope_angles(&[1.0], 3, 10_000, None, Trig::Cos).is_err(),
        "an odd width"
    );
    assert!(
        rope_angles(&[1.0], 4, 0, None, Trig::Cos).is_err(),
        "theta 0"
    );
    assert!(
        rope_angles(
            &[1.0],
            4,
            10,
            Some(RopeStretch {
                low: 4,
                high: 4,
                ..slow
            }),
            Trig::Cos
        )
        .is_err(),
        "low = high"
    );
    // Control 1: the interleaved pairing, element i at angle i / 2.
    wrong_oracle_refused(
        "coral/rope-cos",
        &cos,
        &Value::exact(vec![c2, c2, c02, c02]),
    );
    // Control 2: the stretch ignored.
    let st_sin = rope_angles(&[2.0], 4, 10_000, Some(slow), Trig::Sin).expect("ok");
    wrong_oracle_refused("coral/rope-sin", &st_sin, &sin);
}

/// The run of 2 from element 1 of [1, 2, 3, 4], three times; a run past the input is refused.
/// Control: the run read from element 0.
#[test]
fn repeat_slice_hand_case() {
    let v = repeat_slice(&[1.0, 2.0, 3.0, 4.0], 1, 2, 3).expect("in range");
    assert_eq!(v, Value::exact(vec![2.0, 3.0, 2.0, 3.0, 2.0, 3.0]));
    assert!(
        repeat_slice(&[1.0, 2.0], 1, 2, 1).is_err(),
        "a run past the input"
    );
    wrong_oracle_refused(
        "coral/repeat-slice",
        &v,
        &Value::exact(vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0]),
    );
}

/// **A turn that gives 0 is known to give 0**, also of values that no format holds, such as a norm
/// that is not stored.
#[test]
fn a_turn_that_cancels_is_exact() {
    let term = |v| Term {
        values: v,
        bounds: &[],
    };
    let v = rotate(&term(&[1.0 / 3.0; 2]), &[0.7; 2], &[0.7; 2], 2).expect("a turn");
    assert_eq!((v.values[0], v.bounds[0]), (0.0, 0.0));
    assert!(v.values[1] > 0.4 && v.bounds[1] < 1e-16);
}
