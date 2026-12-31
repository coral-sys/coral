//! **Inputs of a value times a function of its gate** (`coral/gated-silu`, `coral/gated-gelu-tanh`,
//! `coral/gated-sigmoid`).
//!
//! Far above 0 each of the functions is the gate or 1, and far below it is 0: there one passes for
//! another. So a row has gates of every size side by side, and the next row has them in other
//! places.
use super::{large, plain, size, PortNumbers, InputCase, Set, Unit};

/// The gates, each a number of bf16. From 89 on the gate's own exponential is above the numbers of
/// 32 bits. From -88 to -8 the result is small and no zero; below, the rule lets a kernel store 0,
/// and never what comes of one infinity divided by another.
const GATES: [f64; 37] = [
    0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 2.5, -2.5, 3.0, -3.0, -3.5, 4.0, -4.0, -4.5, -5.25,
    6.0, -6.0, 8.5, -8.5, 12.0, -12.0, 20.0, -20.0, 33.0, -33.0, -47.0, 60.0, -60.0, 88.0, -88.0,
    -90.0, 92.0, -100.0, 0.0, 0.25,
];

/// The rows of a gate and a value of `length` numbers each.
fn beside(length: usize, shows: &'static [&'static str]) -> Vec<Set> {
    let case = |at: usize, name| {
        let gates = (0..length)
            .map(|i| GATES[(i + 7 * at + i / GATES.len()) % GATES.len()])
            .collect();
        InputCase::one(
            name,
            shows,
            vec![
                PortNumbers::Of(gates),
                PortNumbers::Of(plain(at, 1, length)),
            ],
        )
    };
    let far = InputCase::one(
        "large",
        &[],
        vec![large(plain(2, 0, length)), large(plain(2, 1, length))],
    );
    vec![Set::of(vec![
        case(0, "gates-of-every-size"),
        case(1, "gates-in-other-places"),
        far,
    ])]
}

/// The rows of a value times the SiLU of its gate.
///
/// # Errors
/// Words that are not the operator's.
pub fn silu(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let shows = &[
        "gate-and-value-exchanged",
        "sigmoid-alone",
        "relu",
        "gelu",
        "gate-left-out",
        "gate-not-activated",
        "value-left-out",
        "exponential-of-the-gate-overflows",
        "sigmoid-0-or-1-from-8-on",
        "next-rows-gate",
    ];
    Ok(beside(size(words, 0)?, shows))
}

/// The rows of a value times the GELU of its gate, in the form with a hyperbolic tangent.
///
/// # Errors
/// Words that are not the operator's.
pub fn gelu(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    Ok(beside(
        size(words, 0)?,
        &[
            "gate-and-value-exchanged",
            "erf-form",
            "silu",
            "relu",
            "gate-left-out",
        ],
    ))
}

/// The rows of a GELU by itself, in the form with a hyperbolic tangent.
///
/// # Errors
/// Words that are not the operator's.
pub fn gelu_alone(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let length = size(words, 0)?;
    let case = |at: usize, name| {
        let of = (0..length)
            .map(|i| GATES[(i + 7 * at + i / GATES.len()) % GATES.len()])
            .collect();
        InputCase::one(
            name,
            &["erf-form", "silu", "relu", "not-activated"],
            vec![PortNumbers::Of(of)],
        )
    };
    let far = InputCase::one("large", &[], vec![large(plain(2, 0, length))]);
    Ok(vec![Set::of(vec![
        case(0, "numbers-of-every-size"),
        case(1, "numbers-in-other-places"),
        far,
    ])])
}

/// The rows of values times the sigmoid of the gate that they share: each row's gate is of another
/// size.
///
/// # Errors
/// Words that are not the operator's.
pub fn sigmoid(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let (gates, each) = (size(words, 0)?, size(words, 1)?);
    let case = |at: usize, name, shows, gate: f64| {
        let of = (0..gates).map(|g| gate + 0.5 * (g % 3) as f64).collect();
        InputCase::one(
            name,
            shows,
            vec![
                PortNumbers::Of(of),
                PortNumbers::Of(plain(at, 1, gates * each)),
            ],
        )
    };
    let all = &["gate-not-activated", "gate-left-out", "next-rows-gate"];
    let cases = vec![
        case(0, "gate-below-zero", all, -3.0),
        case(1, "gate-above-zero", all, 1.0),
        case(2, "gate-shut", all, -20.0),
        case(
            3,
            "gate-open",
            &["gate-not-activated", "next-rows-gate"],
            20.0,
        ),
        // Half of each value, which 16 bits hold as it is.
        case(4, "gate-at-zero", all, 0.0),
        InputCase::one(
            "large",
            &[],
            vec![large(plain(5, 0, gates)), large(plain(5, 1, gates * each))],
        ),
    ];
    Ok(vec![Set::of(cases)])
}

#[cfg(test)]
#[path = "gates_tests.rs"]
mod tests;
