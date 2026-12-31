//! **The exact values of the operators of a picture's encoder** (`coral-op-dense`: `affine`,
//! `swap-axes`, `layer-norm`, `gelu-tanh`, `mean-rows`), over decoded operands and over an earlier
//! node's unrounded value. Bounds as in [`super::dense`].
use super::dense::{gelu_mul, rms_norm};
use super::sum::{fsum, TINY, U};
use super::{Term, Value};

/// **`coral/affine`**: `(up x - less) / parts` for each number. Bound: `x`'s own, times
/// `up / parts`, and three roundings of the larger term.
///
/// # Errors
/// A word past 2^53, or a divisor of 0.
pub fn affine(x: &Term<'_>, up: u64, less: u64, parts: u64) -> Result<Value, String> {
    if parts == 0 || [up, less, parts].iter().any(|w| *w > 1 << 53) {
        return Err(format!("({up} x - {less}) / {parts}"));
    }
    let (up, less, parts) = (up as f64, less as f64, parts as f64);
    let one = |(i, x0): (usize, &f64)| {
        let moved = up * x0;
        let bound = 4.0 * U * (moved.abs() + less) / parts + 1.01 * x.bound(i) * up / parts;
        ((moved - less) / parts, bound)
    };
    let (values, bounds) = x.values.iter().enumerate().map(one).unzip();
    Ok(Value::of(values, bounds))
}

/// Where the number at `at` of a result of `swap-axes` stands in its operand, by the words
/// `[_, b, c, d]`: run `(p, k, j)` is run `(p, j, k)` of the operand.
#[must_use]
pub fn swapped_from([_, b, c, d]: [usize; 4], at: usize) -> usize {
    let (run, e) = (at / d, at % d);
    let (j, k, p) = (run % b, run / b % c, run / b / c);
    ((p * b + j) * c + k) * d + e
}

/// **`coral/swap-axes`**: `a` x `b` x `c` runs of `d` as `a` x `c` x `b`. Exact: each number is one
/// of the operand's.
///
/// # Errors
/// An operand of another length than the words say.
pub fn swap_axes(x: &[f64], words: [usize; 4]) -> Result<Vec<f64>, String> {
    if x.len() != words.iter().product::<usize>() {
        return Err(format!("{} numbers for {words:?}", x.len()));
    }
    Ok((0..x.len()).map(|at| x[swapped_from(words, at)]).collect())
}

/// **`coral/layer-norm`**: `(x_i - m) w_i / sqrt(v + eps) + c_i` for each row of `width`, with `m`
/// its mean and `v` the mean of the squares of its distances from `m`.
///
/// Bound: the mean is within its rounding and the mean of the row's errors, so each distance has
/// the number's own error, that one and a rounding. The rest is [`rms_norm`]'s, and the bias adds a
/// rounding.
///
/// # Errors
/// As [`rms_norm`], and a bias that is not one row.
pub fn layer_norm(
    x: &Term<'_>,
    w: &[f64],
    c: &[f64],
    width: usize,
    (eps_num, eps_den): (u64, u64),
) -> Result<Value, String> {
    if width == 0 || !x.values.len().is_multiple_of(width) || c.len() != width {
        return Err(format!(
            "layer norm of {} numbers in rows of {width}, a bias of {}",
            x.values.len(),
            c.len()
        ));
    }
    let (mut less, mut errors) = (
        Vec::with_capacity(x.values.len()),
        Vec::with_capacity(x.values.len()),
    );
    for (r, row) in x.values.chunks(width).enumerate() {
        let bound = |i: usize| x.bound(r * width + i);
        // A row of one number is that number away from its mean by nothing, which the sum over the
        // width need not say.
        let flat = row.iter().all(|y| *y == row[0]);
        let mean = if flat {
            row[0]
        } else {
            fsum(row.iter().copied()).0 / width as f64
        };
        let of_mean = (0..width).map(bound).sum::<f64>() / width as f64
            + if flat { 0.0 } else { 4.0 * U * mean.abs() };
        less.extend(row.iter().map(|x| x - mean));
        errors.extend(
            row.iter()
                .enumerate()
                .map(|(i, x)| 1.01 * (bound(i) + of_mean) + U * (x - mean).abs()),
        );
    }
    let mut value = rms_norm(
        &Term {
            values: &less,
            bounds: &errors,
        },
        w,
        width,
        eps_num,
        eps_den,
        0,
    )?;
    for (i, (y, bound)) in value.values.iter_mut().zip(&mut value.bounds).enumerate() {
        *y += c[i % width];
        *bound += U * y.abs() + 4.0 * TINY;
    }
    Ok(value)
}

/// **`coral/gelu-tanh`**: `x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))) / 2`. Bound:
/// [`gelu_mul`]'s by 1, and `x`'s own error times the most that the function's slope is.
///
/// # Errors
/// None: every number has a value.
pub fn gelu_tanh(x: &Term<'_>) -> Result<Value, String> {
    let mut value = gelu_mul(x.values, &vec![1.0; x.values.len()])?;
    value
        .bounds
        .iter_mut()
        .enumerate()
        .for_each(|(i, b)| *b += GELU_MAX_SLOPE * x.bound(i));
    Ok(value)
}

/// The GELU's slope is nowhere above this.
pub const GELU_MAX_SLOPE: f64 = 1.13;

/// **`coral/mean-rows`**: for each group of `count` rows of `width` the mean row. Bound: the mean
/// of the operand's, and two roundings.
///
/// # Errors
/// An operand that is no whole number of groups.
pub fn mean_rows(x: &Term<'_>, count: usize, width: usize) -> Result<Value, String> {
    if count == 0 || width == 0 || !x.values.len().is_multiple_of(count * width) {
        return Err(format!(
            "the means of {count} rows of {width} of {} numbers",
            x.values.len()
        ));
    }
    let of = |at: usize| {
        let (group, e) = (at / width, at % width);
        let cells = || (0..count).map(move |r| (group * count + r) * width + e);
        let (sum, exact) = fsum(cells().map(|i| x.values[i]));
        let mean = sum / count as f64;
        let own = cells().map(|i| x.bound(i)).sum::<f64>() / count as f64;
        (
            mean,
            1.01 * own
                + if exact && count.is_power_of_two() {
                    0.0
                } else {
                    2.0 * U * mean.abs() + TINY
                },
        )
    };
    let (values, bounds) = (0..x.values.len() / count).map(of).unzip();
    Ok(Value::of(values, bounds))
}

#[cfg(test)]
#[path = "picture_tests.rs"]
mod tests;
