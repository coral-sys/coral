//! The element types as the tests need them: their numbers, and how an integer type wraps. Written
//! from the types' definitions, not from the text.
use crate::ir::{is_float, Element};

/// Every element type.
pub const ALL: [Element; 11] = [
    Element::Bool,
    Element::I8,
    Element::I32,
    Element::I64,
    Element::U8,
    Element::U16,
    Element::U32,
    Element::Bf16,
    Element::F16,
    Element::F32,
    Element::F8E4M3Fn,
];

/// A case's name: what it is about and the element.
pub fn named(what: &str, element: Element) -> String {
    format!("{what}-{element:?}").to_lowercase()
}

/// The bits of an integer type.
pub fn width(e: Element) -> u32 {
    if e == Element::Bool {
        1
    } else {
        8 * e.bytes() as u32
    }
}

/// An integer type with negative numbers.
pub fn signed(e: Element) -> bool {
    matches!(e, Element::I8 | Element::I32 | Element::I64)
}

/// An integer as type `e` holds it: its last bits.
pub fn wrapped(e: Element, x: i128) -> f64 {
    let all = 1i128 << width(e);
    let low = x.rem_euclid(all);
    (if signed(e) && low >= all / 2 {
        low - all
    } else {
        low
    }) as f64
}

/// Half a step of a float type at 1, the largest relative error of one rounding; 0 for whole
/// numbers.
pub fn half_step(e: Element) -> f64 {
    match e {
        Element::F8E4M3Fn => 1.0 / 16.0,
        Element::Bf16 => 1.0 / 256.0,
        Element::F16 => 1.0 / 2048.0,
        Element::F32 => 1.0 / f64::from(1 << 24),
        _ => 0.0,
    }
}

/// The least number of a type.
pub fn least(e: Element) -> f64 {
    match e {
        Element::F8E4M3Fn => -448.0,
        _ if is_float(e) => f64::NEG_INFINITY,
        _ if signed(e) => -(2f64.powi(width(e) as i32 - 1)),
        _ => 0.0,
    }
}

/// The largest number of a type; the i64 one is no f64.
pub fn most(e: Element) -> f64 {
    match e {
        Element::Bool => 1.0,
        _ if is_float(e) => -least(e),
        _ if signed(e) => -least(e) - 1.0,
        _ => 2f64.powi(width(e) as i32) - 1.0,
    }
}

/// Number `k` of up to 28 that differ and that every type has; of the truth values both, in no
/// order that a shape has.
pub fn distinct(e: Element, k: usize) -> f64 {
    assert!(k < 28);
    if e == Element::Bool {
        return ((k * k + k / 3) % 3 % 2) as f64;
    }
    ((8 + k % 8) << (k / 8)) as f64
}

/// The first `n` of [`distinct`].
pub fn some(e: Element, n: usize) -> Vec<f64> {
    (0..n).map(|k| distinct(e, k)).collect()
}

/// Every index of `shape`, the last dimension fastest: the order of an array.
pub fn indices(shape: &[u64]) -> Vec<Vec<usize>> {
    let mut all = vec![vec![]];
    for d in shape {
        all = (all.iter())
            .flat_map(|at| (0..*d as usize).map(move |i| [&at[..], &[i]].concat()))
            .collect();
    }
    all
}

/// Where `at` stands in an array of `shape`.
pub fn place(shape: &[u64], at: &[usize]) -> usize {
    assert_eq!(shape.len(), at.len());
    shape
        .iter()
        .zip(at)
        .fold(0, |p, (n, i)| p * *n as usize + i)
}
