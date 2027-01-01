//! Operators that compute, each in both number formats: the format word says how the result is
//! stored, and the inputs are in the same here.
use super::{check, flat, numbers, rows, steps, BF16};
use crate::ir::Element;

/// The format words with their elements, and the limit of each for an operator that is off by
/// `exact_to` in f32.
fn formats(exact_to: f64) -> [(&'static str, u64, Element, f64); 2] {
    assert!(
        exact_to < 1.0 / 65536.0,
        "more than one rounding to bf16 leaves"
    );
    [
        ("bf16", 0, Element::Bf16, BF16),
        ("f32", 1, Element::F32, exact_to),
    ]
}

#[test]
fn a_product_is_each_row_with_each_weight_row() {
    // Three items of two places; the weight has 5 outputs of 4 inputs.
    let (x, w) = (numbers(3 * 2 * 4, 10), numbers(5 * 4, 11));
    let mut want = vec![];
    for line in x.chunks(4) {
        for weight in w.chunks(4) {
            want.push(line.iter().zip(weight).map(|(a, b)| a * b).sum());
        }
    }
    // Four products of sixteenths: exact in f32.
    for (name, format, e, tolerance) in formats(0.0) {
        let given = [rows(e, 3, &x), flat(e, &[5, 4], &w)];
        let words = [2, 5, 4, format];
        let name = format!("matmul-{name}");
        let want = want.clone();
        check(&name, "coral/matmul", &words, 3, &given, want, tolerance);
    }
}

#[test]
fn a_norm_divides_by_the_root_of_the_mean_square() {
    // Two items of two places of width 6. An epsilon of 3/2 is large enough to be seen, and the
    // second row is all but zero, so that it counts most there.
    let (mut x, w) = (numbers(4 * 6, 12), numbers(6, 13));
    for small in &mut x[6..12] {
        *small /= 256.0;
    }
    let mut want = vec![];
    for line in x.chunks(6) {
        let mean = line.iter().map(|v| v * v).sum::<f64>() / 6.0;
        let root = (mean + 1.5).sqrt();
        want.extend(line.iter().zip(&w).map(|(v, w)| v * w / root));
    }
    // The squares and their sum are exact. Then a division and a sum, which the root halves; the
    // root, allowed 4 steps; and two products: 7 steps.
    for (name, format, e, tolerance) in formats(steps(7)) {
        let given = [rows(e, 2, &x), flat(e, &[6], &w)];
        let words = [2, 6, 3, 2, format];
        let name = format!("rms-norm-{name}");
        let want = want.clone();
        check(&name, "coral/rms-norm", &words, 2, &given, want, tolerance);
    }
}

#[test]
fn a_sum_has_all_its_terms() {
    let terms = [14, 15, 16].map(|seed| numbers(2 * 5, seed));
    let want: Vec<f64> = (0..10).map(|i| terms.iter().map(|t| t[i]).sum()).collect();
    // Sixteenths: exact in f32.
    for (name, format, e, tolerance) in formats(0.0) {
        let given = terms.clone().map(|t| rows(e, 2, &t));
        let name = format!("add-{name}");
        let want = want.clone();
        check(
            &name,
            "coral/add",
            &[5, 3, format],
            2,
            &given,
            want,
            tolerance,
        );
    }
}

#[test]
fn a_gated_activation_opens_by_its_gate() {
    let (gate, up) = (numbers(2 * 6, 18), numbers(2 * 6, 19));
    let want: Vec<f64> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    // The exponential, allowed 8 steps, one sum, one quotient and two products: 12 steps.
    for (name, format, e, tolerance) in formats(steps(12)) {
        let given = [rows(e, 2, &gate), rows(e, 2, &up)];
        let name = format!("gated-silu-{name}");
        let want = want.clone();
        check(
            &name,
            "coral/gated-silu",
            &[6, format],
            2,
            &given,
            want,
            tolerance,
        );
    }
}

#[test]
fn a_gate_far_below_zero_is_nearly_closed() {
    // Where the gate is low the other factor is large, so that an error of the small sigmoid is
    // seen as a part of it. No one asks for the row's number behind a NaN; the others stay what
    // they are.
    let nan = f64::NAN;
    let gate = [
        -100.0, -20.0, -5.0, 0.0, 100.0, nan, -12.0, -8.0, 5.0, 20.0, -20.0, -5.0,
    ];
    let up = [
        4.0,
        134_217_728.0,
        64.0,
        4.0,
        0.5,
        1.0,
        262_144.0,
        1024.0,
        -2.0,
        3.0,
        -134_217_728.0,
        -256.0,
    ];
    let want: Vec<f64> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    // As many steps as above.
    for (name, format, e, tolerance) in formats(steps(12)) {
        let given = [rows(e, 2, &gate), rows(e, 2, &up)];
        let name = format!("gated-silu-low-{name}");
        let want = want.clone();
        check(
            &name,
            "coral/gated-silu",
            &[6, format],
            2,
            &given,
            want,
            tolerance,
        );
    }
}

#[test]
fn rotary_position_turns_the_halves_of_each_head() {
    // Two items of two places, three heads of four. The cosines and sines are any numbers, other
    // ones in each half, so that a factor from the wrong half is seen.
    let x = numbers(2 * 2 * 3 * 4, 20);
    let (cos, sin) = (numbers(2 * 2 * 4, 21), numbers(2 * 2 * 4, 22));
    let mut want = vec![];
    for place in 0..4 {
        for head in 0..3 {
            let at = |i: usize| x[(place * 3 + head) * 4 + i];
            for i in 0..4 {
                let partner = if i < 2 { -at(i + 2) } else { at(i - 2) };
                want.push(at(i) * cos[place * 4 + i] + partner * sin[place * 4 + i]);
            }
        }
    }
    // Two products of sixteenths: exact in f32.
    for (name, format, e, tolerance) in formats(0.0) {
        let given = [rows(e, 2, &x), rows(e, 2, &cos), rows(e, 2, &sin)];
        let words = [2, 3, 4, format];
        let name = format!("rotate-{name}");
        let want = want.clone();
        check(&name, "coral/rotate", &words, 2, &given, want, tolerance);
    }
}
