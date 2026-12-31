//! The correctly rounded sum against cases with a known exact answer: catastrophic cancellation, a
//! half-way tie, and more terms than a running `f64` sum keeps.
use super::*;

#[test]
fn fsum_is_exact_where_a_running_sum_is_not() {
    // 1 + 2^-60 - 1: a running sum gives 0, the exact sum is 2^-60.
    let tiny = 2f64.powi(-60);
    assert_eq!(1.0 + tiny - 1.0, 0.0, "a running sum loses the small term");
    assert_eq!(fsum([1.0, tiny, -1.0]), (tiny, true));
    // A million terms of fl(0.1) = 3602879701896397 * 2^-55 and one -100000: the exact sum is
    // 200000 * 2^-55 (representable), which fsum returns exactly; a running sum drifts far from it.
    let tenth = 0.1f64;
    assert_eq!(
        fsum(std::iter::repeat_n(tenth, 1_000_000).chain([-100_000.0])),
        (200_000.0 * 2f64.powi(-55), true)
    );
    let running: f64 = std::iter::repeat_n(tenth, 1_000_000).sum::<f64>() - 100_000.0;
    assert!(
        (running - 200_000.0 * 2f64.powi(-55)).abs() > 1e-9,
        "control: the running sum drifts ({running:e})"
    );
}

/// A sum exactly half-way between two doubles rounds to even, as the one correct rounding does.
#[test]
fn fsum_rounds_a_half_way_sum_to_even() {
    let half_ulp = 2f64.powi(-53);
    assert_eq!(
        fsum([1.0, half_ulp]),
        (1.0, false),
        "1 + 2^-53 ties to 1 (even)"
    );
    let one_up = 1.0 + 2f64.powi(-52);
    assert_eq!(
        fsum([one_up, half_ulp]),
        (1.0 + 2f64.powi(-51), false),
        "ties to the even neighbour above"
    );
    assert_eq!(
        fsum([one_up, half_ulp, 2f64.powi(-100)]),
        (1.0 + 2f64.powi(-51), false),
        "just above half-way"
    );
    assert_eq!(
        fsum([1.0, half_ulp, 2f64.powi(-100)]),
        (1.0 + 2f64.powi(-52), false),
        "above half-way rounds up"
    );
    assert_eq!(fsum(Vec::<f64>::new()), (0.0, true));
}

#[test]
fn non_finite_terms_give_non_finite_sums() {
    assert!(fsum([1.0, f64::NAN]).0.is_nan());
    assert_eq!(fsum([1.0, f64::INFINITY]).0, f64::INFINITY);
    assert!(fsum([f64::INFINITY, f64::NEG_INFINITY]).0.is_nan());
    assert_eq!(
        fsum([f64::MAX, f64::MAX]).0,
        f64::INFINITY,
        "past the range"
    );
}

#[test]
fn dot_bounds_only_inexact_products_and_roundings() {
    assert_eq!(
        dot(&[1.5, -2.0], &[4.0, 3.0]),
        (0.0, 0.0),
        "exact products, exact sum"
    );
    assert_eq!(significant_bits(1.0), 1);
    assert_eq!(significant_bits(1.5), 2);
    assert_eq!(
        significant_bits(0.1),
        52,
        "0.1's significand ends in a zero bit"
    );
    assert_eq!(significant_bits(1.0 + 2f64.powi(-52)), 53);
    let (s, b) = dot(&[0.1], &[0.1]);
    assert!(
        b > 0.0 && (s - 0.01).abs() < 1e-17,
        "an inexact product carries a bound"
    );
}

/// Products of 53-bit numbers that cancel: what is left is theirs, and known as well as any other
/// sum.
#[test]
fn products_that_cancel_leave_their_exact_difference() {
    let (x, c) = (1.0 / 3.0, 0.7);
    assert_eq!(dot(&[x, x], &[c, -c]), (0.0, 0.0));
    // The next number above a third is 2^-54 away.
    assert_eq!(dot(&[x.next_up(), x], &[c, -c]), (c * 2f64.powi(-54), 0.0));
    let (s, b) = dot(&[1e-160], &[1e-160]);
    assert!(
        b >= TINY && s <= 1e-320 + b,
        "a product below the normal range may lose its rounding error"
    );
}

/// **The scan by all threads says what one thread says**: of every number of bf16, finite or not,
/// and of a weight whose only long value is the first, one in the middle, the last, or one on
/// either side of the border between two threads' parts. Control: without that value the weight
/// passes.
#[test]
fn a_long_value_is_found_wherever_it_lies() {
    let one_thread = |a: &[f64]| a.iter().all(|x| exact_operands(&[*x]));
    let bf16 = |bits: u32| f64::from(f32::from_bits((bits & 0xffff) << 16));
    for bits in 0..1 << 16 {
        assert_eq!(
            exact_operands(&[bf16(bits)]),
            bf16(bits).is_finite(),
            "{bits:#x}"
        );
    }
    let mut a: Vec<f64> = (0..20 * PART as u32 + 7)
        .map(|i| Some(bf16(i)).filter(|x| x.is_finite()).unwrap_or(1.0))
        .collect();
    assert!(
        exact_operands(&a) && one_thread(&a),
        "every finite number of bf16"
    );
    for long in [
        0.1,
        f64::NAN,
        f64::INFINITY,
        2f64.powi(501),
        1.0 + f64::EPSILON,
    ] {
        assert!(!exact_operands(&[1.0, long]), "{long}");
    }
    for at in [
        0,
        PART - 1,
        PART,
        a.len() / 2,
        20 * PART - 1,
        20 * PART,
        a.len() - 1,
    ] {
        let was = std::mem::replace(&mut a[at], 0.1);
        assert!(
            !exact_operands(&a) && !one_thread(&a),
            "a long value at {at}"
        );
        a[at] = was;
    }
    assert!(exact_operands(&a) && exact_operands(&[]));
}
