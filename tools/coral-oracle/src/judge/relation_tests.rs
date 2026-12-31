use super::*;
use crate::judge::stored::Elem;

/// bf16 bytes of `xs`.
fn bf16s(xs: &[f64]) -> Vec<u8> {
    xs.iter().flat_map(|&x| Elem::Bf16.encode(x)).collect()
}

/// The classes are the dense ops' bounds: elementwise 2 ulps and no row term, summed 1 ulp + 2^-8
/// (the op crate's numbers); an op's constant is its class; a typo names no class.
#[test]
fn the_tolerance_classes_read_the_one_table() {
    let t = |c: ToleranceClass| c.tolerance();
    assert_eq!(
        (
            t(ToleranceClass::ELEMENTWISE).ulps,
            t(ToleranceClass::ELEMENTWISE).rel_row
        ),
        (2.0, 0.0)
    );
    assert_eq!(
        (
            t(ToleranceClass::SUMMED).ulps,
            t(ToleranceClass::SUMMED).rel_row
        ),
        (1.0, 2f64.powi(-8))
    );
    for c in ToleranceClass::ALL {
        assert_eq!(ToleranceClass::from_name(c.name()), Some(c));
    }
    let of = |id: &str| ToleranceClass(*crate::policy::rule(id).expect("a row"));
    assert_eq!(
        (of("coral/matmul"), of("coral/rotate")),
        (ToleranceClass::SUMMED, ToleranceClass::ELEMENTWISE)
    );
    // A rule that is neither named one judges by its own numbers.
    let other = of("coral/gated-delta");
    assert_eq!(
        (
            other.tolerance().ulps,
            other.tolerance().rel_row,
            other.name()
        ),
        (1.0, 2f64.powi(-6), "bound")
    );
    assert_eq!(
        ToleranceClass::from_name("f32acc"),
        None,
        "negative control: a typo is no class"
    );
}

/// The exact oracle output passes every class at share 0; a bf16 rounding of an f64 reference
/// passes within one ulp.
#[test]
fn the_oracle_and_its_rounding_pass() {
    let exact = [1.0, -2.5, 0.333_333_333, 100.0];
    let raw = bf16s(&exact);
    for c in ToleranceClass::ALL {
        let w = judge(c, Elem::Bf16, 0, &raw, &exact).expect("a rounded reference is admissible");
        assert!(w <= 1.0, "{}: share {w}", c.name());
    }
    assert_eq!(judge_exact(&raw, &raw), Ok(0.0));
}

/// **A reference one step of `f64` below a power of two has the unit of its own binade**: an error
/// of two of those passes and the next stored number is refused. With the unit of the binade above,
/// twice as large, that one passed at half of its allowance.
#[test]
fn an_error_past_two_units_just_below_a_power_of_two_is_refused() {
    for e in [-100, -3, 0, 1, 14, 100] {
        let (exact, unit) = (
            f64::from_bits(2f64.powi(e).to_bits() - 1),
            2f64.powi(e - 1 - 7),
        );
        let judged = |x: f64| {
            judge(
                ToleranceClass::ELEMENTWISE,
                Elem::Bf16,
                0,
                &bf16s(&[x]),
                &[exact],
            )
        };
        assert_eq!(
            allowance(ToleranceClass::ELEMENTWISE, Elem::Bf16, exact, 0.0),
            2.0 * unit
        );
        assert!(
            judged(2f64.powi(e)).is_ok() && judged(2f64.powi(e) - unit).is_ok(),
            "the two numbers beside it, 2^{e}"
        );
        assert!(
            judged(2f64.powi(e) + 2.0 * unit).is_err(),
            "the next number above 2^{e}"
        );
        assert!(
            judged(2f64.powi(e) - 3.0 * unit).is_err(),
            "three units below 2^{e}"
        );
    }
}

/// Planted controls: the planted wrong value and the sign flip are refused at every class; a
/// flipped low bit is refused by the exact judge, and a flipped high (exponent) bit by the
/// admissible one.
#[test]
fn negative_controls_wrong_value_sign_flip_and_flipped_bit_are_refused() {
    let exact: Vec<f64> = (0..64).map(|i| (f64::from(i) - 20.0) * 0.37).collect();
    let raw = bf16s(&exact);
    for c in ToleranceClass::ALL {
        let bad = planted_wrong_value(c, Elem::Bf16, 16, &raw, &exact).expect("a plant");
        assert!(
            judge(c, Elem::Bf16, 16, &bad, &exact).is_err(),
            "{}: the planted wrong value passed",
            c.name()
        );
        let flip = sign_flip(Elem::Bf16, &raw, &exact).expect("a flip");
        assert!(
            judge(c, Elem::Bf16, 16, &flip, &exact).is_err(),
            "{}: the sign flip passed",
            c.name()
        );
    }
    let low = flipped_bit(&raw, 0, 0).expect("in range");
    assert!(
        judge_exact(&low, &raw).is_err(),
        "the exact judge refuses one flipped bit"
    );
    // Byte 1 bit 6 of a bf16 is an exponent bit: the value moves by a power of two.
    let i = exact
        .iter()
        .position(|&x| x.abs() > 1.0)
        .expect("a large element");
    let high = flipped_bit(&raw, 2 * i + 1, 6).expect("in range");
    assert!(
        judge(ToleranceClass::SUMMED, Elem::Bf16, 0, &high, &exact).is_err(),
        "an exponent flip is refused"
    );
    assert_eq!(
        flipped_bit(&raw, raw.len(), 0),
        None,
        "a flip past the bytes is none"
    );
}

/// An integer output (a sticky flag, all zeros) gets a change of one as its plant, which only the
/// exact match accepts as wrong; its allowance is 0 at every class.
#[test]
fn integer_outputs_are_exact_and_their_plant_is_one() {
    let exact = [0.0; 4];
    let raw: Vec<u8> = exact.iter().flat_map(|&x| Elem::U32.encode(x)).collect();
    assert_eq!(allowance(ToleranceClass::SUMMED, Elem::U32, 5.0, 1e9), 0.0);
    let bad = planted_wrong_value(ToleranceClass::ELEMENTWISE, Elem::U32, 0, &raw, &exact)
        .expect("a plant");
    assert!(judge(ToleranceClass::ELEMENTWISE, Elem::U32, 0, &bad, &exact).is_err());
    assert!(judge(ToleranceClass::ELEMENTWISE, Elem::U32, 0, &raw, &exact).is_ok());
}

/// Non-finite references: a NaN reference fails, an infinite one passes only on the same infinity.
#[test]
fn nonfinite_references() {
    let exact = [f64::INFINITY, 1.0];
    assert!(judge(
        ToleranceClass::SUMMED,
        Elem::F32,
        0,
        &[f32::INFINITY.to_le_bytes(), 1f32.to_le_bytes()].concat(),
        &exact
    )
    .is_ok());
    assert!(judge(
        ToleranceClass::SUMMED,
        Elem::F32,
        0,
        &[f32::MAX.to_le_bytes(), 1f32.to_le_bytes()].concat(),
        &exact
    )
    .is_err());
    let nan = [f64::NAN, 1.0];
    assert!(judge(
        ToleranceClass::SUMMED,
        Elem::F32,
        0,
        &[0f32.to_le_bytes(), 1f32.to_le_bytes()].concat(),
        &nan
    )
    .is_err());
}

/// The row-wise match: an error inside the whole output's allowance but outside its small row's own
/// is refused, and a row-wise output with no row width is refused.
#[test]
fn row_wise_match_judges_each_row_at_its_own_scale() {
    // Row 0 large, row 1 tiny: 2^-8 of row 0's scale is far more than row 1 allows on its own.
    let exact = [256.0, 128.0, 0.01, 0.02];
    let mut got = exact;
    got[2] += 0.5;
    let raw = bf16s(&got);
    assert!(
        judge(ToleranceClass::SUMMED, Elem::Bf16, 0, &raw, &exact).is_ok(),
        "one row: inside the whole allowance"
    );
    assert!(
        judge_rows(
            ToleranceClass::SUMMED,
            Elem::Bf16,
            2,
            &raw,
            &exact,
            &Extras::default()
        )
        .is_err(),
        "row by row: refused"
    );
    assert!(
        judge_rows(
            ToleranceClass::SUMMED,
            Elem::Bf16,
            0,
            &raw,
            &exact,
            &Extras::default()
        )
        .is_err(),
        "no row width: refused"
    );
}

/// Length mismatches and a row width that does not divide the output are refused by name, never
/// judged short.
#[test]
fn shape_mismatches_are_refused() {
    let exact = [1.0, 2.0, 3.0];
    let raw = bf16s(&exact);
    assert!(judge(ToleranceClass::SUMMED, Elem::Bf16, 0, &raw[..4], &exact).is_err());
    assert!(
        judge(ToleranceClass::SUMMED, Elem::Bf16, 2, &raw, &exact).is_err(),
        "3 elements are not rows of 2"
    );
    assert!(judge_exact(&raw[..4], &raw).is_err());
    assert!(worst_share(ToleranceClass::SUMMED, Elem::Bf16, 0, &raw[..4], &exact).is_err());
}

/// A large output is judged in parallel parts and gives what one pass gives (the worst share and
/// the first refusal).
#[test]
fn parts_give_one_pass_results() {
    let n = (1 << 20) + 5;
    let exact: Vec<f64> = (0..n).map(|i| ((i % 97) as f64) * 0.25).collect();
    let raw: Vec<u8> = exact.iter().flat_map(|&x| Elem::F32.encode(x)).collect();
    assert_eq!(
        judge(ToleranceClass::SUMMED, Elem::F32, 0, &raw, &exact),
        Ok(0.0)
    );
    let mut bad = raw.clone();
    Elem::F32.store(&mut bad, n - 1, 1e6);
    let e = judge(ToleranceClass::SUMMED, Elem::F32, 0, &bad, &exact)
        .expect_err("the last element is wrong");
    assert!(e.starts_with(&format!("element {}", n - 1)), "{e}");
}

/// Planted control (nonfinite's): when the exact answer is beyond bf16's finite range, a finite
/// output is refused, even the largest finite bf16, which the allowance at that magnitude would
/// otherwise admit; the same infinity passes. An exact answer that rounds to the largest finite
/// value is still judged within its allowance.
#[test]
fn negative_control_a_finite_output_past_the_formats_range_is_refused() {
    let max = f64::from(crate::judge::stored::bf16_val(0x7f7f));
    let past = 3.40e38;
    assert!(Elem::Bf16.round(past).is_infinite() && !Elem::Bf16.round(max).is_infinite());
    let exact = [past, 1.0];
    for c in ToleranceClass::ALL {
        let finite = bf16s(&[max, 1.0]);
        let e = judge(c, Elem::Bf16, 0, &finite, &exact)
            .expect_err("a finite output where the answer overflows");
        assert!(
            e.contains("beyond bf16's finite range"),
            "{}: {e}",
            c.name()
        );
        assert!(
            judge(c, Elem::Bf16, 0, &bf16s(&[f64::INFINITY, 1.0]), &exact).is_ok(),
            "{}: +inf passes",
            c.name()
        );
        assert!(
            judge(c, Elem::Bf16, 0, &finite, &[max, 1.0]).is_ok(),
            "{}: the largest finite value",
            c.name()
        );
    }
}
