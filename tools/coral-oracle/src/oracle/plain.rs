//! **Attention by plain 64-bit sums, with a bound on what they round**, for the query heads that
//! share a key head.
//!
//! With `g(n) = n U / (1 - n U)` a sum of `n` numbers in any order lies within `g(n)` times the sum
//! of their sizes from the right one (Higham, 4.2). So:
//! - a score `q . k` is off by at most `g(terms of a lane) |q| |k|`, and so is what is under the
//!   exponential, scaled, for two scores and the four roundings beside them;
//! - a weight is off by that, relatively, and by the exponential's own ulp;
//! - a weighted sum is off by `g(keys / 4 + 4)` of the sizes that it adds, and by its weights'
//!   share.
//!
//! All three go with the largest key's size and the weighted sum of the values' sizes, which is
//! worked out beside the sum itself.
use super::exact::dot;
use super::sum::{gamma, TINY, U};
use super::Value;
use crate::judge::relation::ORACLE_SHARE;
use crate::judge::stored::within;

/// Keys whose numbers stay in the cache while every query head passes over them.
const NEAR: usize = 32;

/// Each key's score, times `scale` of the key: those of the first query head, then those of the
/// next.
pub(crate) fn scores(
    queries: &[&[f64]],
    keys: &[&[f64]],
    scale: &dyn Fn(usize) -> f64,
) -> Vec<f64> {
    let mut all = vec![0.0; queries.len() * keys.len()];
    // A key is read once for all heads.
    for (t, key) in keys.iter().enumerate() {
        let by = scale(t);
        all.iter_mut()
            .skip(t)
            .step_by(keys.len())
            .zip(queries)
            .for_each(|(score, q)| *score = by * dot(q, key));
    }
    all
}

/// The weights before they are divided by their sum: the largest score's is 1.
pub(crate) fn softmax(scores: &[f64]) -> Vec<f64> {
    let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    scores.iter().map(|s| (s - most).exp()).collect()
}

/// The sum of `xs`, in eight running sums.
pub(crate) fn total(xs: &[f64]) -> f64 {
    let (eights, rest) = xs.as_chunks::<8>();
    let mut sums = [0.0; 8];
    eights
        .iter()
        .for_each(|x| sums.iter_mut().zip(x).for_each(|(sum, x)| *sum += x));
    sums.iter().sum::<f64>() + rest.iter().sum::<f64>()
}

/// One query head's sums, by column.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Sums {
    /// `sum_t w[t] v[t]`.
    pub of: Vec<f64>,
    /// `sum_t w[t] |v[t]|`.
    pub sizes: Vec<f64>,
}

/// By query head the sums of `values`' rows of `width`, each by its weight there.
pub(crate) fn weighted(values: &[&[f64]], weights: &[&[f64]], width: usize) -> Vec<Sums> {
    let mut all = vec![
        Sums {
            of: vec![0.0; width],
            sizes: vec![0.0; width]
        };
        weights.len()
    ];
    for from in (0..values.len()).step_by(NEAR) {
        let rows = &values[from..values.len().min(from + NEAR)];
        for (sums, w) in all.iter_mut().zip(weights) {
            let (fours, rest) = rows.as_chunks::<4>();
            let (by, left) = w[from..from + rows.len()].as_chunks::<4>();
            for (v, w) in fours.iter().zip(by) {
                add(sums, *v, *w);
            }
            for (v, w) in rest.iter().zip(left) {
                add(sums, [v], [*w]);
            }
        }
    }
    all
}

/// Adds `N` rows, each by its weight.
#[inline(always)]
fn add<const N: usize>(sums: &mut Sums, rows: [&[f64]; N], by: [f64; N]) {
    let n = sums.of.len();
    let rows = rows.map(|row| &row[..n]);
    for (c, (sum, size)) in sums.of.iter_mut().zip(&mut sums.sizes[..n]).enumerate() {
        let terms: [f64; N] = std::array::from_fn(|i| by[i] * rows[i][c]);
        let (mut now, mut large) = (0.0, 0.0);
        for x in terms {
            now += x;
            large += x.abs();
        }
        *sum += now;
        *size += large;
    }
}

/// How far the weights of a query head are off, relatively, whose query is `q`: over keys of a size
/// of at most `longest`, their scores times `scale`.
fn off_weights(q: &[f64], longest: f64, scale: f64) -> f64 {
    // A lane's additions, those that join the lanes and the rest, the product, and the roundings of
    // the scale and of the difference of two scores.
    let rounds = gamma(q.len().div_ceil(8) + 24);
    (2.0 * rounds * scale * size(q) * longest).exp_m1() + 2.1 * U
}

/// The root of the sum of the squares, from above.
fn size(x: &[f64]) -> f64 {
    dot(x, x).sqrt() * (1.0 + 2f64.powi(-20))
}

/// The largest size of a number of `rows`; one that is none counts for nothing here and shows in
/// its sum.
fn largest(rows: &[&[f64]]) -> f64 {
    let more = |most: f64, x: &f64| if x.abs() > most { x.abs() } else { most };
    let mut lanes = [0.0; 8];
    let mut most = 0.0;
    for row in rows {
        let (eights, rest) = row.as_chunks::<8>();
        eights.iter().for_each(|x| {
            lanes
                .iter_mut()
                .zip(x)
                .for_each(|(lane, x)| *lane = more(*lane, x))
        });
        most = rest.iter().fold(most, more);
    }
    lanes.iter().fold(most, more)
}

/// **The attention of the query heads `queries` over one key head**: `keys` and `values` by place,
/// the scores times `scale`; `rate` is what the operator's rule allows of the terms' sizes. By
/// query head its value; `None` for one whose bound here is above half the judge's share of what
/// the rule gives its terms alone, or that has a number that is none.
pub(super) fn attention(
    queries: &[&[f64]],
    keys: &[&[f64]],
    values: &[&[f64]],
    scale: f64,
    rate: f64,
) -> Vec<Option<Value>> {
    // Nothing is weighed where a head sees no key.
    let Some(width) = values.first().map(|v| v.len()).filter(|_| !keys.is_empty()) else {
        return queries.iter().map(|_| None).collect();
    };
    let weights: Vec<Vec<f64>> = scores(queries, keys, &|_| scale)
        .chunks(keys.len())
        .map(softmax)
        .collect();
    let sums = weighted(
        values,
        &weights.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        width,
    );
    let longest = keys.iter().map(|k| size(k)).fold(0.0, f64::max);
    let largest = largest(values);
    // A weight below the normal numbers is off by two of the smallest, and so may a product be by
    // one.
    let n = keys.len();
    let small = |largest: f64| n as f64 * (2.0 * (largest * TINY) + 2.0 * TINY);
    let one = |((q, w), sums): ((&&[f64], &Vec<f64>), &Sums)| {
        let z = total(w);
        // Of the sizes that a sum adds: the additions in fours, the product, and the weights' own
        // share.
        let off = (gamma(n.div_ceil(4) + 8) + off_weights(q, longest, scale) + U)
            * (1.0 + 2f64.powi(-20));
        // Beyond this the products of two such shares count too.
        if !within(off, 2f64.powi(-21)) {
            return None;
        }
        let (mut out, mut bounds, mut also) = (
            Vec::with_capacity(width),
            Vec::with_capacity(width),
            Vec::with_capacity(width),
        );
        for (sum, size) in sums.of.iter().zip(&sums.sizes) {
            let (o, size) = (sum / z, size / z);
            let far = |o: f64| {
                (size * off + small(largest) / z + o * (off + small(1.0) / z) + U * o)
                    * (1.0 + 2f64.powi(-20))
            };
            let (bound, more) = (far(o.abs()), rate * (size - far(size)).max(0.0));
            // Beside a result of 0 no rule gives a share of the terms: what the smallest numbers
            // lose has to be far below any format's.
            let enough = if size == 0.0 {
                2f64.powi(-200)
            } else {
                0.5 * ORACLE_SHARE * more
            };
            if !within(bound, enough) {
                return None;
            }
            out.push(o);
            bounds.push(bound);
            also.push(more);
        }
        Some(Value {
            also,
            ..Value::of(out, bounds)
        })
    };
    queries.iter().zip(&weights).zip(&sums).map(one).collect()
}

#[cfg(test)]
#[path = "plain_tests.rs"]
mod tests;
