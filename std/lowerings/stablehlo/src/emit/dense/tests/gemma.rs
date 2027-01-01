//! What Gemma 3's layers have beside Llama's: a row times a number of the model, and the gate by
//! GELU's `tanh` form. Each number is worked out with how far the program's may be from it.
//!
//! **The limits**, with `u = 2^-24`. The scale: the quotient is rounded once and the product once.
//! The gate: its square, its cube, the factor of the cube and that product are 4 roundings, the
//! gate itself has the cube's sign, so their sum is off by `5 u` of its size, and `2 z` by `7 u`
//! with its factor and that product. An exponential takes that as a part of its value,
//! `7 u |2 z|`, and is right to [`FUNCTION`]; the sum with 1, the quotient and the product with the
//! value are 3 roundings more. So a gate of -9, where `2 z` is -66, is right to `474 u` of its
//! value, some `2^-15`, and its value is `2^-93`. The last rounding is the format's.
use super::by_meaning::at_the_ends;
use super::gated_attention::uneven;
use super::{check, rows, In};
use crate::cases::{given, on_one_chip};
use crate::emit::OperatorInput;
use crate::ir::{BinaryOperation, Element, Number, Order};
use crate::tests::near::{exact, is_seen, limit, numbers_of, sum, NearNumber, BF16, F32_, FUNCTION};
use Element::{Bf16, F32, U32};

/// The format words with their elements and one rounding of each.
const FORMATS: [(&str, u64, Element, f64); 2] = [("bf16", 0, Bf16, BF16), ("f32", 1, F32, F32_)];

/// `x` times `over / under`.
pub fn scaled(x: &[f64], (over, under): (u64, u64), unit: f64) -> Vec<NearNumber> {
    let by = exact(&[over as f64 / under as f64])[0].rounded(F32_);
    let one = |x: NearNumber| x.times(by).rounded(F32_).rounded(unit);
    exact(x).into_iter().map(one).collect()
}

/// `2 z`, for `z = sqrt(2 / pi) (x + 0.044715 x^3)`.
fn twice_inner(x: NearNumber, of_the_cube: f64) -> NearNumber {
    let part = exact(&[of_the_cube])[0].rounded(F32_);
    let cube = x.times(x).rounded(F32_).times(x).rounded(F32_);
    let inner = sum(&[x, cube.times(part).rounded(F32_)], &[(1, F32_)]);
    let two_roots = 2.0 * std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2;
    let two_roots = exact(&[two_roots])[0].rounded(F32_);
    inner.times(two_roots).rounded(F32_)
}

/// `gate / (1 + exp(-2 z)) * up`.
fn gated_by(gate: &[f64], up: &[f64], of_the_cube: f64, unit: f64) -> Vec<NearNumber> {
    let one = |(g, u): (NearNumber, NearNumber)| {
        let twice = twice_inner(g, of_the_cube);
        let open = at_the_ends(twice, FUNCTION, |z| 1.0 / (1.0 + (-z).exp()));
        // The sum with 1, and the quotient, whose upper side is the gate itself.
        let mut active = g.times(open.rounded(F32_)).rounded(F32_);
        // Where the exponential is past f32's largest number, or the quotient below its least one
        // that is no denormal, the program has 0.
        if active.v.abs() < 2f64.powi(-125) {
            active.off = active.off.max(active.v.abs());
        }
        active.times(u).rounded(F32_).rounded(unit)
    };
    exact(gate).into_iter().zip(exact(up)).map(one).collect()
}

/// The gate by GELU's `tanh` form.
pub fn gelu_gated(gate: &[f64], up: &[f64], unit: f64) -> Vec<NearNumber> {
    gated_by(gate, up, 0.044_715, unit)
}

/// Planted: `gate / 2 * (1 + tanh z)`, each step in f32.
fn gated_by_tanh(gate: &[f64], up: &[f64]) -> Vec<NearNumber> {
    let one = |(g, u): (&f64, &f64)| {
        let g = *g as f32;
        let z = 0.797_884_6_f32 * (g + 0.044_715 * g * g * g);
        f64::from(g / 2.0 * (1.0 + z.tanh()) * *u as f32)
    };
    exact(&gate.iter().zip(up).map(one).collect::<Vec<_>>())
}

/// Two items of 16 gates with their values. Of the first eight each is lower than the one before
/// and its value as much larger, so that an error of the small gate is seen as a part of it; behind
/// them two that are 0 in f32, one whose cube is past its largest number on either side, and large
/// and small ones.
pub fn gates() -> (Vec<f64>, Vec<f64>) {
    let two = |n: i32| 2f64.powi(n);
    let low = [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.5, -9.0];
    let its = [
        4.0,
        64.0,
        two(10),
        two(16),
        -two(24),
        two(36),
        two(60),
        -two(92),
    ];
    let rest = [
        -12.0,
        -100.0,
        two(43),
        -two(43),
        20.0,
        100.0,
        two(-30),
        -two(-30),
    ];
    let of_rest = [4.0, -8.0, 0.5, 3.0, -3.0, 2.0, two(30), two(31)];
    let gate = [&low[..], &rest, &uneven(16, 8)].concat();
    let up = [&its[..], &of_rest, &uneven(16, 9)].concat();
    (gate, up)
}

#[test]
fn a_row_times_a_number_of_the_model() {
    let x = uneven(2 * 6, 1);
    // Gemma 3 27B's, one that no f32 is, and one below 1.
    for by in [(147, 2), (33, 10), (5, 8)] {
        for (bits, format, element, unit) in FORMATS {
            let wanted = scaled(&x, by, unit);
            let name = format!("scale-{}-{}-{bits}", by.0, by.1);
            is_seen(&name, &wanted, &scaled(&x, (by.1, by.0), unit));
            check(
                &name,
                "coral/scale",
                &[6, by.0, by.1, format],
                2,
                &[rows(element, 2, &x)],
                numbers_of(&wanted),
                limit(&wanted),
            );
        }
    }
    // What is not finite stays so, and what is no number is not asked for.
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let given = [rows(F32, 2, &[inf, -inf, nan, 2.0])];
    let wanted = vec![inf, -inf, nan, 147.0];
    let words = [2, 147, 2, 1];
    check("scale-large", "coral/scale", &words, 2, &given, wanted, 0.0);
}

#[test]
fn a_gate_by_gelu_is_right_where_it_is_nearly_closed() {
    let (gate, up) = gates();
    for (bits, format, element, unit) in FORMATS {
        let wanted = gelu_gated(&gate, &up, unit);
        let name = format!("gated-gelu-tanh-{bits}");
        // Without the cube; by `tanh`, which has lost a small gate; and by another activation.
        is_seen(&name, &wanted, &gated_by(&gate, &up, 0.0, unit));
        is_seen(&name, &wanted, &gated_by_tanh(&gate, &up));
        let silu = super::by_meaning::gated(&exact(&gate), &exact(&up));
        is_seen(&name, &wanted, &silu);
        check(
            &name,
            "coral/gated-gelu-tanh",
            &[16, format],
            2,
            &[rows(element, 2, &gate), rows(element, 2, &up)],
            numbers_of(&wanted),
            limit(&wanted),
        );
    }
}

/// Infinities come out where the formula has them, and what is no number is none: at a gate of
/// minus infinity too, where an infinite number is divided by one.
#[test]
fn a_gate_that_is_not_finite() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let gate = [inf, inf, 3.0, -inf, nan, 1.0];
    let up = [2.0, -2.0, -inf, 1.0, 1.0, nan];
    let wanted = [inf, -inf, -inf, nan, nan, nan];
    let (id, words) = ("coral/gated-gelu-tanh", [6, 1]);
    let inputs = [rows(F32, 1, &gate), rows(F32, 1, &up)];
    let name = "gated-gelu-tanh-infinite";
    check(name, id, &words, 1, &inputs, wanted.to_vec(), 0.0);
    // The same numbers, each asked whether it is one: by its bits, since a compiler may take a
    // number for equal to itself.
    let none = wanted.map(|x: f64| f64::from(u8::from(x.is_nan())));
    let shape = [1, 6];
    let inputs = [given(F32, &shape, gate), given(F32, &shape, up)];
    let name = "dense-gated-gelu-tanh-none";
    on_one_chip(name, &inputs, &[none.to_vec()], 0.0, |b, v| {
        let inputs = [OperatorInput::Rows(v[0]), OperatorInput::Rows(v[1])];
        let made = crate::emit::operator(b, id, &words, 1, &inputs)?.expect("an operator");
        let bits = b.bits_as(made, U32)?;
        let size = b.constant(Number::Int(0x7fff_ffff), U32, &shape)?;
        let size = b.binary(BinaryOperation::And, bits, size)?;
        let infinite = b.constant(Number::Int(0x7f80_0000), U32, &shape)?;
        Ok(vec![b.compare(Order::Gt, size, infinite)?])
    });
}

/// An input of the wrong length, words that are none and a quotient that is none.
#[test]
fn gates_and_scales_that_do_not_fit_are_refused() {
    let refused = |id: &str, words: &[u64], inputs: &[In]| {
        let made = super::module(id, words, 2, inputs);
        assert!(made.is_err(), "{id} {words:?}");
    };
    let row = |n: usize| rows(Bf16, 2, &vec![1.0; 2 * n]);
    let (scale, gate) = ("coral/scale", "coral/gated-gelu-tanh");
    refused(scale, &[4, 0, 2, 0], &[row(4)]);
    refused(scale, &[4, 147, 0, 0], &[row(4)]);
    // A fraction without a short decimal, for which a text has no characters.
    refused(scale, &[4, 10, 3, 0], &[row(4)]);
    refused(scale, &[4, 1 << 63, 2, 0], &[row(4)]);
    refused(scale, &[4, 147, 2, 2], &[row(4)]);
    refused(scale, &[5, 147, 2, 0], &[row(4)]);
    refused(gate, &[4, 0], &[row(4)]);
    refused(gate, &[4, 0], &[row(4), row(3)]);
    refused(gate, &[4, 2], &[row(4), row(4)]);
    refused(gate, &[4, 1, 0], &[row(4), row(4)]);
}
