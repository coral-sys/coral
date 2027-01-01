//! Known answers for the host's floating-point `exp`, `sin`, `cos` and `PI` at points where the
//! exact value is known, and what `axiom_exp_pos`, `axiom_exp_adds`, `axiom_exp_does_not_fall` and
//! `axiom_exp_reaches` state, at a few points where the host's `exp` is finite and not zero.

#[test]
fn the_oracle_functions_give_the_known_values() {
    assert_eq!(0f64.exp(), 1.0);
    assert_eq!(0f64.sin(), 0.0);
    assert_eq!(0f64.cos(), 1.0);
    assert!((1f64.exp() - std::f64::consts::E).abs() <= f64::EPSILON * std::f64::consts::E);
    assert!(std::f64::consts::PI.sin().abs() <= f64::EPSILON);
    assert!((std::f64::consts::PI.cos() + 1.0).abs() <= f64::EPSILON);
}

#[test]
fn the_exponential_is_positive_where_it_is_finite() {
    for x in [-700.0f64, -10.0, -1.0, 0.0, 1.0, 10.0, 700.0] {
        assert!(x.exp() > 0.0, "exp({x})");
    }
}

/// The host's `exp` rounds each of the three numbers once, so the two sides may lie a few units in
/// the last place apart, and one more for each unit by which the sum `a + b` was rounded.
#[test]
fn the_exponential_of_a_sum_is_the_product() {
    let points = [-300.0f64, -3.25, -1.0, -0.125, 0.0, 0.5, 2.0, 17.75, 300.0];
    for a in points {
        for b in points {
            let (sum, product) = ((a + b).exp(), a.exp() * b.exp());
            assert!(
                (sum - product).abs() <= 8.0 * f64::EPSILON * sum,
                "{a} + {b}"
            );
        }
    }
}

/// Each point against each one that is not below it. The points lie so far apart that no rounding
/// of the host's `exp` can change the order of two.
#[test]
fn the_exponential_does_not_fall() {
    let points = [-700.0f64, -40.5, -1.0, -0.5, 0.0, 0.25, 1.0, 40.5, 700.0];
    let mut asked = 0;
    for (i, x) in points.iter().enumerate() {
        for y in &points[i..] {
            assert!(x <= y && x.exp() <= y.exp(), "{x} and {y}");
            asked += 1;
        }
    }
    assert_eq!(asked, 45, "every pair in order, and each point with itself");
}

/// The host's logarithm of each point is a number whose exponential is the point. The logarithm is
/// rounded once, by at most half a unit in its last place, and `exp` makes a relative error of that
/// size times the logarithm's own size, so the bound grows with it.
#[test]
fn the_exponential_reaches_every_number_above_0() {
    let points = [
        f64::MIN_POSITIVE,
        1e-300,
        1e-9,
        0.5,
        1.0,
        2.0,
        3.5,
        1e9,
        1e300,
    ];
    for x in points {
        let r = x.ln();
        assert!(r.is_finite(), "ln({x})");
        let bound = 4.0 * f64::EPSILON * (1.0 + r.abs());
        assert!((r.exp() - x).abs() <= bound * x, "{x}");
    }
}
