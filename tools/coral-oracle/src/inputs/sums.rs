//! **Inputs of a sum of addends, of a tensor times a fraction, and of a matrix product**
//! (`coral/add`, `coral/scale`, `coral/matmul`).
//!
//! A product's row share is of its largest result, so one term of a wide sum is near the limit in
//! plain rows, and one number that is much larger than the rest, as a language model's rows have,
//! hides it. So in one row the first number stands alone and in one the last.
use super::{large, plain, size, PortNumbers, InputCase, Set, Unit};

/// The rows of a sum of tensors.
///
/// # Errors
/// Words that are not a sum's.
pub fn add(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let (length, count) = (size(words, 0)?, size(words, 1)?);
    let case = |at, name, f: fn(Vec<f64>) -> PortNumbers| {
        let ports = (0..count).map(|port| f(plain(at, port, length))).collect();
        InputCase::one(
            name,
            &[
                "last-addend-left-out",
                "last-addend-subtracted",
                "last-addend-of-the-next-row",
            ],
            ports,
        )
    };
    // The last addend takes all but a small part of the first off again: here a rounding on the way
    // counts most.
    let near = |(i, x): (usize, &f64)| -x * (1.0 + (i % 3 + 1) as f64 / 64.0);
    let first = plain(3, 0, length);
    let mut ports = vec![PortNumbers::Of(vec![0.0; length]); count];
    ports[count - 1] = PortNumbers::Of(first.iter().enumerate().map(near).collect());
    ports[0] = PortNumbers::Of(first);
    Ok(vec![Set::of(vec![
        case(0, "plain", PortNumbers::Of),
        case(1, "plain-again", PortNumbers::Of),
        case(2, "large", large),
        InputCase::one("nearly-cancels", &["last-addend-left-out"], ports),
    ])])
}

/// The rows of a tensor times a fraction.
///
/// # Errors
/// Words that are not a scale's.
pub fn scale(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let length = size(words, 0)?;
    let case = |name, x| {
        InputCase::one(
            name,
            &["scale-left-out", "scale-twice", "scale-inverted"],
            vec![x],
        )
    };
    // A scale that is wrong by less than a unit of 16 bits shows at a few fractions alone.
    let fraction = |i: usize| {
        (1.0 + (i % 128) as f64 / 128.0)
            * if (i / 128).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
    };
    let cases = vec![
        case("plain", PortNumbers::Of(plain(0, 0, length))),
        case(
            "every-fraction",
            PortNumbers::Of((0..length).map(fraction).collect()),
        ),
        case("large", large(plain(2, 0, length))),
    ];
    Ok(vec![Set::of(cases)])
}

/// The rows of a matrix product; over a port of codes those of [`super::fp8`].
///
/// # Errors
/// Words that are not a product's.
pub fn product(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    if let Some(group) = unit.group(0) {
        return super::fp8::product(words, group);
    }
    let (rows, inner) = (size(words, 0)?, size(words, 2)?);
    let case = |at, name, shows, keep: &dyn Fn(usize) -> bool| {
        let x = plain(at, 0, rows * inner);
        // The number that stands alone is no zero.
        let x = x
            .into_iter()
            .enumerate()
            .map(|(i, x)| match keep(i % inner) {
                true if x == 0.0 => 1.0,
                true => x,
                false => 0.0,
            });
        InputCase::one(
            name,
            shows,
            vec![PortNumbers::Of(x.collect()), PortNumbers::Held],
        )
    };
    let plain = &[
        "next-row-read",
        "weight-by-its-other-axis",
        "twice-the-result",
    ];
    let last = &[
        "last-term-left-out",
        "last-sixteen-terms-left-out",
        "last-eighth-left-out",
    ];
    let far = InputCase::one(
        "large",
        plain,
        vec![large(super::plain(3, 0, rows * inner)), PortNumbers::Held],
    );
    let cases = vec![
        far,
        case(0, "plain", plain, &|_| true),
        case(1, "first-number-alone", &["first-term-left-out"], &|i| {
            i == 0
        }),
        case(2, "last-number-alone", last, &|i| i + 1 == inner),
    ];
    Ok(vec![Set::of(cases)])
}

#[cfg(test)]
#[path = "sums_tests.rs"]
mod tests;
