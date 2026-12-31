//! **Inputs of what a picture's encoder has besides** (`coral/affine`, `coral/layer-norm`,
//! `coral/mean-rows`).
use super::{large, plain, size, PortNumbers, InputCase, Set, Unit};

/// How far the rows of a layer norm lie from 0, in their own size: a mean that is left in shows.
const AWAY: f64 = 3.0;

/// The rows of `(factor x - less) / over`: whole numbers from 0 to 255, each of them, in two
/// orders.
///
/// # Errors
/// Words that are not the operator's.
pub fn affine(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let length = size(words, 0)?;
    let case = |name, step: usize| {
        let of = (0..length)
            .map(|i| ((i * step + i / 256) % 256) as f64)
            .collect();
        InputCase::one(
            name,
            &["nothing-taken-off", "not-multiplied"],
            vec![PortNumbers::Of(of)],
        )
    };
    Ok(vec![Set::of(vec![
        case("every-byte", 1),
        case("every-byte-in-another-order", 77),
    ])])
}

/// The rows of a layer norm. Beside each other are rows of another size and with another mean, so
/// that one of them taken for the other shows.
///
/// # Errors
/// Words that are not the operator's.
pub fn layer_norm(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let (rows, width) = (size(words, 0)?, size(words, 1)?);
    let &[_, _, num, den, ..] = words else {
        return Err(format!("not a layer norm's words: {words:?}"));
    };
    // A power of two keeps each number as it is.
    let small = 2f64.powf((num as f64 / den as f64).sqrt().log2().round());
    let item = |at: usize, name, shows, f: &dyn Fn(usize, f64) -> f64| {
        let x = plain(at, 0, rows * width)
            .into_iter()
            .enumerate()
            .map(|(i, x)| f(i / width, x))
            .collect();
        InputCase::one(
            name,
            shows,
            vec![PortNumbers::Of(x), PortNumbers::Held, PortNumbers::Held],
        )
    };
    let ordinary = &[
        "bias-left-out",
        "weight-left-out",
        "sum-for-mean",
        "next-rows-scale",
    ];
    // One row in four has another size, so that neither neighbour is alike.
    let sized = |r: usize, x: f64| x * 2f64.powi((r % 4) as i32);
    Ok(vec![Set::of(vec![
        item(0, "plain", ordinary, &sized),
        item(1, "away-from-zero", &["mean-left-in"], &|r, x| {
            sized(r, x) + AWAY
        }),
        item(2, "as-small-as-the-epsilon", &["no-epsilon"], &|_, x| {
            x * small
        }),
        item(3, "zeros", &["no-epsilon"], &|_, _| 0.0),
        InputCase::one(
            "large",
            &[],
            vec![
                large(plain(4, 0, rows * width)),
                PortNumbers::Held,
                PortNumbers::Held,
            ],
        ),
    ])])
}

/// The rows of the means of groups of rows.
///
/// # Errors
/// Words that are not the operator's.
pub fn mean_rows(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let (groups, count, width) = (size(words, 0)?, size(words, 1)?, size(words, 2)?);
    let n = groups * count * width;
    let case = |at: usize, name, shows, keep: &dyn Fn(usize) -> bool| {
        let x = plain(at, 0, n).into_iter().enumerate().map(|(i, x)| {
            if keep(i / width % count) {
                x
            } else {
                0.0
            }
        });
        InputCase::one(name, shows, vec![PortNumbers::Of(x.collect())])
    };
    let all = &[
        "sum-for-mean",
        "last-row-left-out",
        "every-other-row-of-two-groups",
    ];
    Ok(vec![Set::of(vec![
        case(0, "plain", all, &|_| true),
        case(1, "last-row-alone", &["last-row-left-out"], &|r| {
            r + 1 == count
        }),
        InputCase::one("large", all, vec![large(plain(2, 0, n))]),
    ])])
}

#[cfg(test)]
#[path = "picture_tests.rs"]
mod tests;
