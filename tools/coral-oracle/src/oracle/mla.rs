//! **Latent attention's exact value** (`coral/mla-attend-latent`): the weight makes every head's
//! key and value of each latent, then the heads attend over the key places up to the query's own.
//!
//! `K_j = W_key c_j`, `V_j = W_value c_j`,
//! `z_j = (qn . K_j + qr . k_j) gain^2 / sqrt(nope + rope)`, `out = sum_j softmax(z)_j V_j`
//!
//! It is computed as `qn . K_j = (qn W_key) . c_j` and `out = W_value sum_j softmax(z)_j c_j`, the
//! same number: every head's keys and values of 163,840 places would be 10 GB. The tests hold it
//! against the order above.
//!
//! Every sum is a plain `f64` one, and the bound is one simple figure of what they can lose, far
//! below what a stored 16-bit result may be off. The CPU kernel of the operator shares no code with
//! this file.
use super::sum::gamma;
use super::{par_map, Value};

/// **The op's words** (`places, heads, nope, rope, latent, value, gain_num, gain_den`; the format
/// word is the judge's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatentAttention {
    /// Rows a member.
    pub places: usize,
    /// Heads.
    pub heads: usize,
    /// Entries of a head's query and key without position.
    pub nope: usize,
    /// Entries of a head's query and key with position.
    pub rope: usize,
    /// Entries of a latent.
    pub latent: usize,
    /// Entries of a head's value.
    pub value: usize,
    /// The gain's numerator.
    pub gain_num: u64,
    /// The gain's denominator.
    pub gain_den: u64,
}

impl LatentAttention {
    /// The largest scaled score that a query and a cached place can have where the operands'
    /// numbers, in the op's order, are at most `largest`: every term with its size.
    #[must_use]
    pub fn most_score(&self, [without, with, weight, latent, key]: [f64; 5]) -> f64 {
        let gain = self.gain_num as f64 / self.gain_den as f64;
        let terms = without * weight * latent * (self.nope * self.latent) as f64
            + with * key * self.rope as f64;
        gain * gain / ((self.nope + self.rope) as f64).sqrt() * terms
    }
}

/// **Its operands**, in the op's order.
#[derive(Clone, Copy, Debug)]
pub struct LatentOperands<'a> {
    /// The queries' part without position, `[places][heads][nope]`.
    pub qn: &'a [f64],
    /// Their part with position, `[places][heads][rope]`.
    pub qr: &'a [f64],
    /// The weight, `[heads][nope + value][latent]`: a head's key rows, then its value rows.
    pub weight: &'a [f64],
    /// The latents, one member a step, each `[places][latent]`.
    pub latents: &'a [&'a [f64]],
    /// The keys' part with position, one member a step, each `[places][rope]`.
    pub keys: &'a [&'a [f64]],
}

/// The dot product of `a` and `b` and that of their magnitudes, eight running sums each.
fn dot(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (mut sum, mut size) = ([0.0f64; 8], [0.0f64; 8]);
    for (x, y) in a.chunks(8).zip(b.chunks(8)) {
        for (l, (x, y)) in x.iter().zip(y).enumerate() {
            sum[l] += x * y;
            size[l] += (x * y).abs();
        }
    }
    (sum.iter().sum(), size.iter().sum())
}

/// Key place `t`'s row of `width`, from members of `places` rows.
fn place<'a>(of: &[&'a [f64]], places: usize, width: usize, t: usize) -> &'a [f64] {
    &of[t / places][t % places * width..][..width]
}

/// `x - y` into `to`.
fn less(x: &[f64], y: &[f64], to: &mut [f64]) {
    to.iter_mut()
        .zip(x.iter().zip(y))
        .for_each(|(to, (x, y))| *to = x - y);
}

/// The sum of rows of `width`, each times its number, and that sum with every term positive.
fn weighted<'a>(
    width: usize,
    rows: impl Iterator<Item = (f64, &'a [f64])>,
) -> (Vec<f64>, Vec<f64>) {
    let (mut sum, mut size) = (vec![0.0; width], vec![0.0; width]);
    for (by, row) in rows {
        for (l, x) in row.iter().enumerate() {
            sum[l] += by * x;
            size[l] += (by * x).abs();
        }
    }
    (sum, size)
}

/// **Latent attention's exact value**, `[places][heads][value]`.
///
/// The bound: only differences of scores count, and the difference of two cells is good to its last
/// place, so a score is taken as its distance from the largest one: a cell equal to that one's has
/// none, however large both scores are. A distance loses at most a [`gamma`] of itself with every
/// term positive, so a weight is off by at most the exponential of that. A result is off by what
/// the weights' errors move of the values and of their sum, and by one more `gamma` of the weighted
/// values with every term positive. Neither order of the products has more roundings.
///
/// # Errors
/// A size of 0, an operand of a length the words do not fix, no member or unequal counts of them,
/// or a number that is not finite (the op says nothing about it).
pub fn attend_latent(a: &LatentAttention, x: &LatentOperands<'_>) -> Result<Value, String> {
    let LatentAttention {
        places,
        heads,
        nope,
        rope,
        latent,
        value,
        gain_num,
        gain_den,
    } = *a;
    if [places, heads, nope, rope, latent, value].contains(&0) || gain_num == 0 || gain_den == 0 {
        return Err(format!("a word is 0: {a:?}"));
    }
    let lens = |name: &str, got: usize, want: usize| {
        if got == want {
            Ok(())
        } else {
            Err(format!("{name}: {got} elements, the words fix {want}"))
        }
    };
    let made = nope + value;
    lens(
        "the queries without position",
        x.qn.len(),
        places * heads * nope,
    )?;
    lens(
        "the queries with position",
        x.qr.len(),
        places * heads * rope,
    )?;
    lens("the weight", x.weight.len(), heads * made * latent)?;
    if x.latents.is_empty() || x.latents.len() != x.keys.len() {
        return Err(format!(
            "{} members of latents, {} of keys",
            x.latents.len(),
            x.keys.len()
        ));
    }
    for (c, k) in x.latents.iter().zip(x.keys) {
        lens("a member of latents", c.len(), places * latent)?;
        lens("a member of keys", k.len(), places * rope)?;
    }
    let mut all = [x.qn, x.qr, x.weight]
        .into_iter()
        .chain(x.latents.iter().copied())
        .chain(x.keys.iter().copied());
    if all.any(|t| t.iter().any(|v| !v.is_finite())) {
        return Err(
            "an operand holds a number that is not finite: the op says nothing about it".into(),
        );
    }
    let total = x.latents.len() * places;
    let latent_at = |t: usize| place(x.latents, places, latent, t);
    let key = |t: usize| place(x.keys, places, rope, t);
    let gain = gain_num as f64 / gain_den as f64;
    let scale = gain * gain / ((nope + rope) as f64).sqrt();
    // The most roundings a term of a score, and of a result, passes through.
    let rate = crate::judge::ops::rate("coral/mla-attend-latent", crate::policy::Size::Terms);
    let (in_score, in_result) = (
        gamma(latent + nope + rope + 32),
        gamma(latent + 2 * total + 32),
    );
    let rows = par_map(
        places * heads,
        total * (2 * latent + rope) + made * latent,
        &|n: usize| {
            let (qn, qr) = (&x.qn[n * nope..][..nope], &x.qr[n * rope..][..rope]);
            let weight = |i: usize| &x.weight[(n % heads * made + i) * latent..][..latent];
            // The key rows moved onto the query, and the same with every term positive.
            let (onto, onto_size) =
                weighted(latent, qn.iter().enumerate().map(|(i, q)| (*q, weight(i))));
            let seen = total - places + n / heads + 1;
            let score = |j: usize| dot(&onto, latent_at(j)).0 + dot(qr, key(j)).0;
            let best = (0..seen)
                .map(|j| (j, score(j)))
                .fold((0, f64::NEG_INFINITY), |b, x| if x.1 > b.1 { x } else { b })
                .0;
            // How far each score lies above the best one's, from the difference of the two cells,
            // and what that may be off by.
            let (mut cell, mut turned) = (vec![0.0; latent], vec![0.0; rope]);
            let mut above = |j: usize| {
                less(latent_at(j), latent_at(best), &mut cell);
                less(key(j), key(best), &mut turned);
                let (by_key, key_size) = dot(qr, &turned);
                let size = dot(&onto_size, &cell).1 + key_size;
                (
                    scale * (dot(&onto, &cell).0 + by_key),
                    in_score * scale * size,
                )
            };
            // Each weight, the best one's being 1, and the most it may be off by.
            let weights: Vec<(f64, f64)> = (0..seen)
                .map(|j| {
                    let (z, off) = above(j);
                    (z.exp(), (z + off).exp() - z.exp())
                })
                .collect();
            let (sum, off) = weights
                .iter()
                .fold((0.0, 0.0), |(s, o), w| (s + w.0, o + w.1));
            let cells = |of: fn(&(f64, f64)) -> f64| {
                weighted(
                    latent,
                    weights
                        .iter()
                        .enumerate()
                        .map(move |(j, w)| (of(w), latent_at(j))),
                )
            };
            let ((mean, mean_size), (_, off_size)) = (cells(|w| w.0), cells(|w| w.1));
            (nope..made)
                .map(|e| {
                    let of = |x: &[f64]| dot(weight(e), x);
                    let (terms, terms_off) = (of(&mean_size).1, of(&off_size).1);
                    let (out, size) = (of(&mean).0 / sum, terms / sum);
                    // The sum of the weights may be smaller by `off`.
                    let moved = (terms_off + off * size) / (sum - off).max(0.0);
                    let bound = 1.01 * (moved + 2.0 * in_result * size) + f64::MIN_POSITIVE;
                    // The size that the operator's rule goes with ([`crate::policy::Size::Terms`]),
                    // from below, so that the judge never allows more than the rule.
                    let sizes = (terms - terms_off).max(0.0);
                    (out, bound, rate * BELOW * sizes / (sum + off))
                })
                .fold(
                    (vec![], vec![], vec![]),
                    |mut all: (Vec<f64>, Vec<f64>, Vec<f64>), (out, bound, also)| {
                        all.0.push(out);
                        all.1.push(bound);
                        all.2.push(also);
                        all
                    },
                )
        },
    );
    let mut all = Value::of(vec![], vec![]);
    for (values, bounds, also) in rows {
        all.values.extend(values);
        all.bounds.extend(bounds);
        all.also.extend(also);
    }
    Ok(all)
}

/// What the roundings of a sum of positive terms here may take from it, or add.
const BELOW: f64 = 1.0 - 1e-9;

#[cfg(test)]
#[path = "mla_tests.rs"]
mod tests;
