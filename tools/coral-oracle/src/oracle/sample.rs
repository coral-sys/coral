//! **The `Sample` op's relation** (`coral/sample`, defined in `coral_op_dense::sample`): which
//! tokens a row's settings allow, so the judge can test the served sampler's pick on both sides of
//! the cuts' band.
//!
//! - Greedy settings (temperature bits 0, negative or not finite, or top-k 1): only the first index
//!   of the largest logit.
//! - Otherwise, settings that leave no candidate (top-p at most 0, or min-p above 1): only `-1`.
//! - Otherwise a token the kernel's cuts may keep, in the kernel's order. Min-p may keep `u` when
//!   its weight `e^((l_u - l_max) / T)` is at least `min_p (1 - b)`, and surely keeps it at
//!   `min_p (1 + b)`. Top-k may keep `t` when fewer than top-k tokens that surely pass min-p rank
//!   above it. Top-p may keep `t` when the weight ranked above it over those sure tokens is below
//!   `top_p + b` times the weight of every token that may survive min-p and top-k.
//!
//! `b` is the op's own band, `1 / SAMPLE_CUT_BAND_INVERSE` (`2^-15`, read from the op crate). The
//! relation says nothing about the random draw: which allowed token is picked is not claimed, so
//! the race is not checked. It is evaluated in `f64` over the decoded logits; its roundings (about
//! `vocab * 2^-53` of a sum) are far below the band. Rank order is logit descending, ties to the
//! lower index, `-0` and `+0` one value.
use super::int_at;
use coral_op_dense::sample::SAMPLE_CUT_BAND_INVERSE;

/// The band of the top-p and min-p cuts, the op's own: `1 / SAMPLE_CUT_BAND_INVERSE`.
pub fn band() -> f64 {
    1.0 / SAMPLE_CUT_BAND_INVERSE as f64
}

/// A row with no candidate: `-1`.
pub const NO_PICK: i64 = -1;

/// The value of an f32 setting's bits as the kernel reads them: a positive finite value as itself,
/// 0 for anything else (negative, infinite, NaN).
pub fn f32_value(bits: u32) -> f64 {
    if bits >= 0x7f80_0000 {
        0.0
    } else {
        f64::from(f32::from_bits(bits))
    }
}

/// Min-p's value: a positive subnormal reads as 0 (admission refuses such a request).
pub fn min_p_value(bits: u32) -> f64 {
    if (1..0x80_0000).contains(&bits) {
        0.0
    } else {
        f32_value(bits)
    }
}

/// **One row's settings words**: temperature, top-k, top-p and min-p as their raw words (the stream
/// and the seeded flag set the draw, which the relation does not claim).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleSettings {
    /// The temperature's f32 bits.
    pub temperature: u32,
    /// The top-k word (an i32's bits).
    pub top_k: u32,
    /// Top-p's f32 bits.
    pub top_p: u32,
    /// Min-p's f32 bits.
    pub min_p: u32,
}

impl SampleSettings {
    /// **The settings of a row's seven decoded words**.
    ///
    /// # Errors
    /// Fewer than seven words, or a word that is not a 32-bit integer.
    pub fn from_integers(w: &[f64]) -> Result<SampleSettings, String> {
        if w.len() < 7 {
            return Err(format!("{} settings words, the op takes 7", w.len()));
        }
        let word = |i: usize| -> Result<u32, String> {
            let v = int_at(w[i])?;
            u32::try_from(v).map_err(|_| format!("settings word {i} is {v}, not 32 bits"))
        };
        Ok(SampleSettings {
            temperature: word(0)?,
            top_k: word(1)?,
            top_p: word(2)?,
            min_p: word(3)?,
        })
    }

    /// Greedy: temperature bits 0, negative or not finite, or top-k 1.
    pub fn greedy(self) -> bool {
        self.temperature == 0 || self.temperature >= 0x7f80_0000 || self.top_k == 1
    }

    /// No candidate outside greedy: top-p at most 0, or a finite min-p above 1.
    pub fn no_candidate(self) -> bool {
        self.top_p == 0
            || self.top_p >= 0x7f80_0000
            || (0x3f80_0001..0x7f80_0000).contains(&self.min_p)
    }
}

/// The first index of the largest entry of `row` (`None` for an empty row).
pub fn first_max(row: &[f64]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (j, &x) in row.iter().enumerate() {
        if best.is_none_or(|b| x > row[b]) {
            best = Some(j);
        }
    }
    best
}

/// **The cut that refuses a token**, the first in the kernel's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleCut {
    /// The weight is below min-p's threshold.
    MinP,
    /// Top-k tokens or more rank above it.
    TopK,
    /// The weight ranked above it already reaches top-p.
    TopP,
}

/// **Which cut refuses each token** (outside greedy and with candidates left), `None` for a token
/// the cuts may keep: computed once in rank order, top-k's count and top-p's mass as prefix sums
/// over the tokens that surely pass min-p.
pub fn cut_by(s: SampleSettings, row: &[f64], b: f64) -> Vec<Option<SampleCut>> {
    let Some(top) = first_max(row) else {
        return Vec::new();
    };
    let (t, lmax) = (f32_value(s.temperature), row[top]);
    let (min_p, top_p) = (min_p_value(s.min_p), f32_value(s.top_p));
    let w: Vec<f64> = row.iter().map(|&l| ((l - lmax) / t).exp()).collect();
    let may_min = |u: usize| w[u] >= min_p * (1.0 - b);
    let sure_min = |u: usize| w[u] >= min_p * (1.0 + b);
    let top_k_on = s.top_k > 0 && s.top_k < 0x8000_0000;
    // For each token, the count and the weight of the sure tokens ranked above it.
    let mut sure_count = vec![0u64; row.len()];
    let mut sure_mass = vec![0.0f64; row.len()];
    let (mut count, mut mass) = (0u64, 0.0f64);
    for u in rank_order(row) {
        sure_count[u] = count;
        sure_mass[u] = mass;
        if sure_min(u) {
            count += 1;
            mass += w[u];
        }
    }
    let top_k_keeps = |u: usize| !top_k_on || sure_count[u] < u64::from(s.top_k);
    let may_survive = |u: usize| may_min(u) && top_k_keeps(u);
    let total: f64 = (0..row.len())
        .filter(|&u| may_survive(u))
        .map(|u| w[u])
        .sum();
    (0..row.len())
        .map(|u| {
            if !may_min(u) {
                Some(SampleCut::MinP)
            } else if !top_k_keeps(u) {
                Some(SampleCut::TopK)
            } else if sure_mass[u] < (top_p + b) * total {
                None
            } else {
                Some(SampleCut::TopP)
            }
        })
        .collect()
}

/// The tokens in rank order: logit descending, ties to the lower index (-0 and +0 compare equal).
pub fn rank_order(row: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &c| {
        row[c]
            .partial_cmp(&row[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&c))
    });
    order
}

/// **The tokens the cuts may keep**, one flag per token ([`cut_by`]).
pub fn kept(s: SampleSettings, row: &[f64], b: f64) -> Vec<bool> {
    cut_by(s, row, b).iter().map(Option::is_none).collect()
}

/// **Whether `pick` satisfies the relation** for logits `row` under settings `s`, at band `b`.
pub fn allowed(s: SampleSettings, row: &[f64], pick: i64, b: f64) -> bool {
    if s.greedy() {
        return first_max(row).is_some_and(|m| pick == m as i64);
    }
    if s.no_candidate() {
        return pick == NO_PICK;
    }
    usize::try_from(pick)
        .ok()
        .filter(|&p| p < row.len())
        .is_some_and(|p| kept(s, row, b)[p])
}

#[cfg(test)]
#[path = "sample_tests.rs"]
mod tests;
