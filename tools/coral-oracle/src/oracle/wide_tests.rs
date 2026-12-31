//! The functions of [`Wide`] against values computed to 60 digits.
use super::*;

fn wide(x: f64) -> Wide {
    x.into()
}

#[test]
fn every_function_has_twice_an_f64s_digits() {
    let third = Wide {
        hi: 0.3333333333333333,
        lo: 1.850371707708594e-17,
    };
    for (name, got, hi, lo) in [
        (
            "e",
            wide(1.0).exp(),
            std::f64::consts::E,
            1.4456468917292502e-16,
        ),
        (
            "exp(-37.25)",
            wide(-37.25).exp(),
            6.64554417291507e-17,
            -5.891784267265031e-34,
        ),
        (
            "exp(300.5)",
            wide(300.5).exp(),
            3.202519714603633e+130,
            3.450128650899247e+112,
        ),
        (
            "root 2",
            wide(2.0).root(),
            std::f64::consts::SQRT_2,
            -9.667293313452913e-17,
        ),
        ("ln 2", wide(0.0).softplus(), LN_2.hi, LN_2.lo),
        (
            "softplus(-3)",
            wide(-3.0).softplus(),
            0.04858735157374206,
            -2.8911149045062954e-18,
        ),
        (
            "softplus(2.5)",
            wide(2.5).softplus(),
            2.5788897342925496,
            -1.6971384488584093e-17,
        ),
        (
            "sigmoid(-1.75)",
            wide(-1.75).sigmoid(),
            0.14804719803168948,
            -5.63314932917493e-18,
        ),
        ("1 / 3", wide(1.0) / wide(3.0), third.hi, third.lo),
        ("1 / 3 three times", third + third + third, 1.0, 0.0),
        ("(1 / 3)^2 9", third * third * wide(9.0), 1.0, 0.0),
        (
            "a small rest",
            wide(1.0) + wide(1e-25) - wide(1.0),
            1e-25,
            0.0,
        ),
    ] {
        let off = (got - Wide { hi, lo }).near().abs();
        // The rest of a sum that cancels has what is left of its digits.
        let room = if name == "a small rest" { 1e-6 } else { 1e-29 };
        assert!(off <= room * hi.abs(), "{name}: {got:?}, off by {off:e}");
    }
    // Far out nothing overflows: a gate that is shut or open to the last digit, and a rate as large
    // as its number.
    assert_eq!(
        (
            wide(-1440.0).exp(),
            wide(-1440.0).sigmoid(),
            wide(1440.0).sigmoid()
        ),
        (ZERO, ZERO, ONE)
    );
    assert_eq!(
        (wide(-1440.0).softplus(), wide(1440.0).softplus()),
        (ZERO, wide(1440.0))
    );
}
