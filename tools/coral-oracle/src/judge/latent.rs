//! **A discrete output judged through one latent witness**: a kernel computes a discrete
//! output (a token id) from a real row, its *latent* (the logits row a sampler reads), and the
//! output is admissible when some row within the relation's allowance of the latent gives that
//! output under the op's exact meaning. The kernel's own rounding (a softmax, a log, a sum in
//! `f32`) is what the witness absorbs; the decision over the witness is exact.
//!
//! The judge evaluates one witness per row, the one that favours the output most
//! ([`favouring_witness`]): the chosen entry raised by its allowance and every other entry lowered
//! by its own. The row passes when the op's exact meaning of that witness is the output
//! ([`judge_rows`]):
//!
//! - **Sound:** a pass exhibits a witness inside the allowance (the favouring one), which is all
//!   the contract asks.
//! - **The exact answer passes** for a meaning that only gains from its chosen entry rising and the
//!   others falling (a sampler's rank, weight, top-p share and race score all move toward the
//!   chosen token).
//! - An output that names no entry (negative: "no pick" or "not finite") is judged on the latent
//!   itself, and a row matched exactly (allowance 0, a greedy pick) is judged on the latent: its
//!   witness is the row itself.

use super::relation::ToleranceClass;
use super::stored::Elem;
use super::Verdict;

/// The verdict's relation name.
pub const RELATION: &str = "latent";

/// **Each entry's allowance** of latent row `latent` under tolerance class `class` at the kernel's
/// working format `elem` (the relation's one formula at the row's largest finite `|entry|`); 0 for
/// a non-finite entry, kept as it is.
pub fn allowance(class: ToleranceClass, elem: Elem, latent: &[f64]) -> Vec<f64> {
    let s_row = latent
        .iter()
        .filter(|x| x.is_finite())
        .fold(0.0f64, |m, x| m.max(x.abs()));
    latent
        .iter()
        .map(|&x| {
            if x.is_finite() {
                super::relation::allowance(class, elem, x, s_row)
            } else {
                0.0
            }
        })
        .collect()
}

/// **The witness that favours output `got`**: entry `got` raised by its allowance and every other
/// entry lowered by its own; the latent itself when `got` names no entry (negative or past the
/// row).
pub fn favouring_witness(latent: &[f64], got: i64, allow: &[f64]) -> Vec<f64> {
    let chosen = usize::try_from(got).ok().filter(|&c| c < latent.len());
    latent
        .iter()
        .zip(allow)
        .enumerate()
        .map(|(j, (&x, &a))| match chosen {
            None => x,
            Some(c) if j == c => x + a,
            Some(_) => x - a,
        })
        .collect()
}

/// **The witness that disfavours output `got`**: [`favouring_witness`] the other way. An output
/// that is the exact meaning of both witnesses is decided with margin: any kernel within the
/// allowance computes it (a planted control is built on such rows).
pub fn disfavouring_witness(latent: &[f64], got: i64, allow: &[f64]) -> Vec<f64> {
    let neg: Vec<f64> = allow.iter().map(|a| -a).collect();
    favouring_witness(latent, got, &neg)
}

/// **One row's discrete output**, its latent and each latent entry's allowance (all zeros for a row
/// matched exactly).
#[derive(Clone, Debug)]
pub struct LatentOutput<'a> {
    /// The latent row the kernel read.
    pub latent: &'a [f64],
    /// The kernel's output.
    pub got: i64,
    /// Each latent entry's allowance ([`allowance`], or zeros).
    pub allow: Vec<f64>,
}

/// **Judge rows of discrete outputs**: row `r` passes when `meaning(r, w)` of its favouring witness
/// `w` is its output. The verdict names the first row that does not and what the witness gave
/// instead.
pub fn judge_rows(rows: &[LatentOutput<'_>], meaning: &dyn Fn(usize, &[f64]) -> i64) -> Verdict {
    judge_rows_claimed(rows, meaning, None)
}

/// **[`judge_rows`] over the claimed rows only**: `claimed` one flag per row (`None`: every row);
/// an unclaimed row (an item with a decoded input that is not finite) is not judged.
pub fn judge_rows_claimed(
    rows: &[LatentOutput<'_>],
    meaning: &dyn Fn(usize, &[f64]) -> i64,
    claimed: Option<&[bool]>,
) -> Verdict {
    if let Some(c) = claimed.filter(|c| c.len() != rows.len()) {
        return Verdict::refused(
            RELATION,
            None,
            format!("a claim mask of {} flags over {} rows", c.len(), rows.len()),
        );
    }
    for (r, row) in rows
        .iter()
        .enumerate()
        .filter(|&(r, _)| super::relation::is_claimed(claimed, r))
    {
        if row.allow.len() != row.latent.len() {
            let why = format!(
                "row {r}: {} allowances for {} entries",
                row.allow.len(),
                row.latent.len()
            );
            return Verdict::refused(RELATION, Some(r), why);
        }
        let w = favouring_witness(row.latent, row.got, &row.allow);
        let exact = meaning(r, &w);
        if exact != row.got {
            let why = format!(
                "row {r}: the kernel gave {}, the exact meaning of the witness that favours it most gives {exact}",
                row.got
            );
            return Verdict::refused(RELATION, Some(r), why);
        }
    }
    Verdict::passed(RELATION, 0.0, None)
}

#[cfg(test)]
#[path = "latent_tests.rs"]
mod tests;
