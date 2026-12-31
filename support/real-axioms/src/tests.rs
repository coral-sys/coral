//! Known answers for the host's floating-point `exp`, `sin`, `cos` and `PI` at points where the
//! exact value is known, and the sign that `axiom_exp_pos` states, at a few points where the host's
//! `exp` is finite and not zero.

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
