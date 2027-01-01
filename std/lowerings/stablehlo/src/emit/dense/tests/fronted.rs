//! Operators that are another one with something done to an input first: a gate cut at a limit, a
//! norm without a weight, a turn taken back, a product of one group.
use super::{check, numbers, result_of, rows, steps, In, BF16};
use crate::ir::Element::{Bf16, F32};
use crate::why::EmitError;

/// By how much the two lists are apart, as the runner measures it.
fn apart(want: &[f64], other: &[f64]) -> f64 {
    let far = |(a, b): (&f64, &f64)| (a - b).abs() / a.abs().max(1.0);
    want.iter().zip(other).map(far).fold(0.0, f64::max)
}

/// The two formats, each with its word and the limit for `n` operations in f32.
fn formats(n: u32) -> [(&'static str, u64, crate::ir::Element, f64); 2] {
    [("bf16", 0, Bf16, BF16), ("f32", 1, F32, steps(n))]
}

#[test]
fn a_gate_and_its_value_are_cut_at_the_limit() {
    let silu = |g: f64| g / (1.0 + (-g).exp());
    let (gate, up) = (numbers(2 * 24, 41), numbers(2 * 24, 42));
    // The limit 5 / 2: many numbers of both are beyond it, on either side.
    let l = 2.5;
    let by = |f: &dyn Fn(f64, f64) -> f64| -> Vec<f64> {
        gate.iter().zip(&up).map(|(g, u)| f(*g, *u)).collect()
    };
    let want = by(&|g, u| silu(g.min(l)) * u.clamp(-l, l));
    for (name, format, e, tolerance) in formats(12) {
        let given = [rows(e, 2, &gate), rows(e, 2, &up)];
        let name = format!("cut-gated-silu-{name}");
        let words = [24, 5, 2, format];
        check(
            &name,
            "coral/cut-gated-silu",
            &words,
            2,
            &given,
            want.clone(),
            tolerance,
        );
    }
    // Each other way to cut is seen by the case.
    for (what, wrong) in [
        ("behind the product", by(&|g, u| (silu(g) * u).clamp(-l, l))),
        ("above alone", by(&|g, u| silu(g.min(l)) * u.min(l))),
        (
            "the gate below too",
            by(&|g, u| silu(g.clamp(-l, l)) * u.clamp(-l, l)),
        ),
        ("not at all", by(&|g, u| silu(g) * u)),
    ] {
        let most = apart(&want, &wrong);
        assert!(most > 10.0 * BF16, "{what}: {most}");
    }
}

/// Each row of `width` over the root of `eps` and the mean of the squares of its `of` numbers.
fn scaled(x: &[f64], width: usize, of: usize, eps: f64) -> Vec<f64> {
    let one = |at: usize| {
        let from = at / of * of;
        let squares: f64 = x[from..from + of].iter().map(|v| v * v).sum();
        x[at] / (squares / of as f64 + eps).sqrt()
    };
    assert_eq!(of % width, 0);
    (0..x.len()).map(one).collect()
}

#[test]
fn a_norm_without_a_weight_is_taken_row_by_row() {
    // Two items of three rows of 8, each row of another size.
    let mut x = numbers(2 * 3 * 8, 43);
    for (at, v) in x.iter_mut().enumerate() {
        *v /= [1.0, 4.0, 16.0][at / 8 % 3];
    }
    let want = scaled(&x, 8, 8, 0.5);
    for (name, format, e, tolerance) in formats(7) {
        let name = format!("rms-scale-{name}");
        let words = [3, 8, 1, 2, format];
        let given = [rows(e, 2, &x)];
        check(
            &name,
            "coral/rms-scale",
            &words,
            2,
            &given,
            want.clone(),
            tolerance,
        );
    }
    for (what, wrong) in [
        ("over all rows of an item", scaled(&x, 8, 24, 0.5)),
        ("no epsilon", scaled(&x, 8, 8, 0.0)),
    ] {
        let most = apart(&want, &wrong);
        assert!(most > 10.0 * BF16, "{what}: {most}");
    }
}

#[test]
fn a_turn_is_taken_back() {
    let (heads, dim) = (3, 4);
    let x = numbers(2 * heads * dim, 44);
    let (cos, sin) = (numbers(2 * dim / 2, 45), numbers(2 * dim / 2, 46));
    let turned = |cos: &[f64], sin: &[f64], sign: f64, other: fn(usize) -> usize| -> Vec<f64> {
        let one = |at: usize| {
            let (item, i) = (at / (heads * dim), at % dim);
            let angle = item * dim / 2 + i / 2;
            let s = if i % 2 == 0 { sign } else { -sign };
            x[at] * cos[angle] + s * x[at - i + other(i)] * sin[angle]
        };
        (0..x.len()).map(one).collect()
    };
    let want = turned(&cos, &sin, 1.0, |i| i ^ 1);
    for (name, format, e, tolerance) in formats(0) {
        let given = [rows(e, 2, &x), rows(e, 2, &cos), rows(e, 2, &sin)];
        let name = format!("unrotate-pairs-{name}");
        let words = [heads as u64, dim as u64, format];
        check(
            &name,
            "coral/unrotate-pairs",
            &words,
            2,
            &given,
            want.clone(),
            tolerance,
        );
    }
    for (what, wrong) in [
        ("forwards", turned(&cos, &sin, -1.0, |i| i ^ 1)),
        ("cosines for sines", turned(&sin, &cos, 1.0, |i| i ^ 1)),
        (
            "the number half a head on",
            turned(&cos, &sin, 1.0, |i| (i + 2) % 4),
        ),
    ] {
        let most = apart(&want, &wrong);
        assert!(most > 10.0 * BF16, "{what}: {most}");
    }
}

#[test]
fn a_product_of_one_group_is_the_product() {
    let (out, inner) = (3, 5);
    let (x, w) = (numbers(2 * inner, 47), numbers(out * inner, 48));
    let one = |at: usize| -> f64 {
        let (item, row) = (at / out, at % out);
        (0..inner)
            .map(|k| w[row * inner + k] * x[item * inner + k])
            .sum()
    };
    let want: Vec<f64> = (0..2 * out).map(one).collect();
    for (name, format, e, tolerance) in formats(0) {
        let weight = In::Flat(e, vec![out as u64, inner as u64], w.clone());
        let name = format!("grouped-matmul-{name}");
        let words = [1, out as u64, inner as u64, format];
        let given = [rows(e, 2, &x), weight];
        check(
            &name,
            "coral/grouped-matmul",
            &words,
            2,
            &given,
            want.clone(),
            tolerance,
        );
    }
}

#[test]
fn what_does_not_fit_is_refused() {
    let row = (Bf16, Ok(&[2, 8][..]));
    let half = (F32, Ok(&[2, 2][..]));
    let weight = (Bf16, Err(&[3, 8][..]));
    let two = (Bf16, Err(&[6, 4][..]));
    let made = |id: &str, words: &[u64], inputs: &[_]| result_of(id, words, 2, inputs);
    let (cut, scale) = ("coral/cut-gated-silu", "coral/rms-scale");
    let (back, group) = ("coral/unrotate-pairs", "coral/grouped-matmul");
    assert!(made(cut, &[8, 10, 1, 0], &[row, row]).is_ok());
    assert!(made(scale, &[2, 4, 1, 1_000_000, 0], &[row]).is_ok());
    assert!(made(back, &[2, 4, 0], &[row, half, half]).is_ok());
    assert!(made(group, &[1, 3, 8, 0], &[row, weight]).is_ok());
    for (what, id, words, inputs) in [
        ("no limit", cut, vec![8, 0, 1, 0], vec![row, row]),
        (
            "a limit over nothing",
            cut,
            vec![8, 10, 0, 0],
            vec![row, row],
        ),
        (
            "a value of another length",
            cut,
            vec![8, 10, 1, 0],
            vec![row, half],
        ),
        ("no epsilon", scale, vec![2, 4, 0, 1, 0], vec![row]),
        (
            "rows that are not the input's",
            scale,
            vec![3, 4, 1, 2, 0],
            vec![row],
        ),
        ("a weight", scale, vec![2, 4, 1, 2, 0], vec![row, row]),
        (
            "a head without pairs",
            back,
            vec![1, 7, 0],
            vec![row, half, half],
        ),
        (
            "as many sines as numbers",
            back,
            vec![2, 4, 0],
            vec![row, half, row],
        ),
        ("two groups", group, vec![2, 3, 4, 0], vec![row, two]),
    ] {
        let made = made(id, &words, &inputs);
        assert!(
            matches!(made, Err(EmitError::Shape { .. })),
            "{what}: {made:?}"
        );
    }
}
