//! `coral/gated-gelu-tanh`: the value times the tanh form of the gate's GELU.
use super::{tensor, Items, Mistake};
use crate::oracle::dense::{gelu_mul, silu_mul};

/// The value times `activation(gate)`.
fn gated(items: &Items<'_>, activation: fn(f64) -> f64) -> Result<Vec<f64>, String> {
    let (gate, up) = (tensor(items.own(), 0)?, tensor(items.own(), 1)?);
    Ok(gate
        .iter()
        .zip(up)
        .map(|(g, u)| activation(*g) * u)
        .collect())
}

/// The error function by its series, for `|x| < 4.3`, within `1e-8`.
fn erf(x: f64) -> f64 {
    let (mut term, mut sum) = (x, x);
    for n in 1..200 {
        term *= -x * x / f64::from(n);
        sum += term / f64::from(2 * n + 1);
    }
    sum * std::f64::consts::FRAC_2_SQRT_PI
}

/// GELU by the error function; past 6 it is 0 or the gate itself, to `1e-8`.
pub(crate) fn gelu_erf(g: f64) -> f64 {
    if g.abs() < 6.0 {
        g * 0.5 * (1.0 + erf(g / std::f64::consts::SQRT_2))
    } else {
        g.max(0.0)
    }
}

/// **The list** of mistakes that a test of a kernel must refuse.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "gate-and-value-exchanged",
        wrong: |_, items| Ok(gelu_mul(tensor(items.own(), 1)?, tensor(items.own(), 0)?)?.values),
    },
    Mistake {
        name: "erf-form",
        wrong: |_, items| gated(items, gelu_erf),
    },
    Mistake {
        name: "silu",
        wrong: |_, items| Ok(silu_mul(tensor(items.own(), 0)?, tensor(items.own(), 1)?)?.values),
    },
    Mistake {
        name: "relu",
        wrong: |_, items| gated(items, |g| g.max(0.0)),
    },
    Mistake {
        name: "gate-left-out",
        wrong: |_, items| gated(items, |_| 1.0),
    },
];
