//! **The exact values of the experts' ops** (`coral/expert-choice`, `coral/expert-weights`,
//! `coral/expert-product`, `coral/expert-sum`), over decoded operands: which experts a row takes,
//! their weights, each one's matrix times the row, and the weighted sum. A unit may hold several of
//! them and store the last value alone, so every op but the first takes operands that carry an
//! error bound. Softmax scores, no groups of experts (Qwen3.6, DeepSeek-V2-Lite).
//!
//! The choice has no one right value: a kernel's f32 softmax cannot tell scores that nearly tie
//! ([`choice`]).
use super::sum::{dot_fast, dot_with_sizes, gamma, TINY, U};
use super::{int_at, Term, Value};

/// How far a score may be from the exact one for a choice to be judged by it: `2^-16`, absolute, on
/// the softmax. A real router's f32 softmax needed `3e-10`. A slack on the logits would refuse
/// vLLM's router, which chooses by the softmax.
pub const CHOICE_SLACK: f64 =
    1.0 / (1u64 << coral_op_dense::experts::choice::EXPERT_CHOICE_SLACK_BITS) as f64;

/// How well a score has to be known here for a choice by it to be judged: a score that moves by so
/// much moves the softmax by a thirtieth of [`CHOICE_SLACK`] at most. Where a row of 2,048 numbers
/// has some of 16,384, the largest that the tester writes, a score of DeepSeek-V2-Lite's router is
/// known to a tenth of a millionth, an eighth of this.
pub(super) const KNOWN: f64 = CHOICE_SLACK / 16.0;

/// A softmax's relative error here: the exponent's rounding (at most 745 `U`), `exp`, the sum and
/// the quotients, with room.
const SOFTMAX_ERROR: f64 = 4096.0 * U;

/// The softmax of `logits`.
///
/// # Errors
/// A logit that is not finite, or none.
fn softmax(logits: &[f64]) -> Result<Vec<f64>, String> {
    if let Some(i) = logits.iter().position(|x| !x.is_finite()) {
        return Err(format!("logit {i} is not finite: outside the op"));
    }
    let largest = logits
        .iter()
        .copied()
        .reduce(f64::max)
        .ok_or("a row of no logits")?;
    let shares: Vec<f64> = logits.iter().map(|x| (x - largest).exp()).collect();
    let whole: f64 = shares.iter().sum();
    Ok(shares.iter().map(|s| s / whole).collect())
}

/// The experts that `ids` name, of `experts`.
///
/// # Errors
/// A number that is no expert.
pub(crate) fn named(ids: &[f64], experts: usize) -> Result<Vec<usize>, String> {
    let one = |id: &f64| {
        usize::try_from(int_at(*id)?)
            .ok()
            .filter(|e| *e < experts)
            .ok_or(format!("{id} is no expert of {experts}"))
    };
    ids.iter().map(one).collect()
}

/// **Whether a row with `logits` may take the experts `ids`**: different ones, and the best of some
/// scores that are each within [`CHOICE_SLACK`] of the exact softmax. So none left out is better
/// than one taken by more than twice the slack.
///
/// # Errors
/// Why not, or a logit that is not finite.
pub fn choice(logits: &[f64], ids: &[f64]) -> Result<(), String> {
    chosen(logits, ids, 2.0 * CHOICE_SLACK)
}

/// **[`choice`] whatever `f64` rounded**: two scores may be off by `SOFTMAX_ERROR` each, for none
/// is above 1, and their comparison by one rounding more. That is taken off the slack, so what
/// passes here is a choice by the real numbers.
///
/// # Errors
/// As [`choice`].
pub fn surely_a_choice(logits: &[f64], ids: &[f64]) -> Result<(), String> {
    chosen(logits, ids, 2.0 * (CHOICE_SLACK - SOFTMAX_ERROR - U))
}

/// Whether `ids` are different experts of which none is worse than one left out by more than
/// `room`.
fn chosen(logits: &[f64], ids: &[f64], room: f64) -> Result<(), String> {
    best_of(&softmax(logits)?, ids, room)
}

/// **Whether `ids` are different experts of which none has a score of `scores` that is below one
/// left out by more than `room`.**
///
/// # Errors
/// Why not.
pub(crate) fn best_of(scores: &[f64], ids: &[f64], room: f64) -> Result<(), String> {
    let taken = named(ids, scores.len())?;
    if let Some(e) = taken
        .iter()
        .enumerate()
        .find_map(|(j, e)| taken[..j].contains(e).then_some(e))
    {
        return Err(format!("expert {e} is taken twice"));
    }
    let Some(&worst) = taken
        .iter()
        .min_by(|a, b| scores[**a].total_cmp(&scores[**b]))
    else {
        return Err("a choice of no expert".to_string());
    };
    match (0..scores.len()).find(|e| !taken.contains(e) && scores[*e] > scores[worst] + room) {
        Some(e) => Err(format!(
            "expert {worst} is taken ({:.3e}) and the better {e} is not ({:.3e})",
            scores[worst], scores[e]
        )),
        None => Ok(()),
    }
}

/// **The choice with no slack**: the `chosen` experts with the largest logits, best first, the
/// lower number first at a tie.
///
/// # Errors
/// A logit that is not finite, or more experts to take than there are.
pub fn best(logits: &[f64], chosen: usize) -> Result<Value, String> {
    softmax(logits)?;
    ranked(logits, chosen)
}

/// The numbers of the `chosen` largest of `scores`, the largest first, the lower number first at a
/// tie.
///
/// # Errors
/// More to take than there are.
pub(crate) fn ranked(scores: &[f64], chosen: usize) -> Result<Value, String> {
    if chosen > scores.len() {
        return Err(format!("{chosen} of {} experts", scores.len()));
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    Ok(Value::exact(
        order[..chosen].iter().map(|e| *e as f64).collect(),
    ))
}

/// **The weights of the experts `ids`** (`coral/expert-weights`): their softmax times `factor` (a
/// numerator and a denominator), divided by their sum when `normalized`.
///
/// # Errors
/// An id that names no expert, a logit that is not finite, or a denominator of 0.
pub fn weights(
    logits: &[f64],
    ids: &[f64],
    normalized: bool,
    factor: (u64, u64),
) -> Result<Value, String> {
    if factor.1 == 0 {
        return Err("a factor over 0".to_string());
    }
    let (scores, taken) = (softmax(logits)?, named(ids, logits.len())?);
    // Divided by their sum they are the softmax of the taken experts alone. Taken from the whole
    // row's, they would all be 0 where the best expert is far above them and not taken.
    let own = if normalized {
        softmax(&taken.iter().map(|e| logits[*e]).collect::<Vec<_>>())?
    } else {
        taken.iter().map(|e| scores[*e]).collect()
    };
    let factor = factor.0 as f64 / factor.1 as f64;
    let values: Vec<f64> = own.iter().map(|v| v * factor).collect();
    let bounds = values
        .iter()
        .map(|w| w.abs() * SOFTMAX_ERROR + 8.0 * TINY * factor.max(1.0))
        .collect();
    Ok(Value::of(values, bounds))
}

/// **How far the weights `value` of the experts `ids` move where each of `logits` moves by up to
/// `moved`**: a weight moves by its own share, times what its logit moves by and what the mean of
/// those does that it is divided over, all experts or, `normalized`, those taken.
///
/// # Errors
/// As [`weights`].
pub fn weights_moved(
    logits: &[f64],
    ids: &[f64],
    normalized: bool,
    value: &[f64],
    moved: &[f64],
) -> Result<Vec<f64>, String> {
    let taken = named(ids, logits.len())?;
    let mean = |of: &[usize]| -> Result<f64, String> {
        let shares = softmax(&of.iter().map(|e| logits[*e]).collect::<Vec<_>>())?;
        Ok(shares.iter().zip(of).map(|(p, e)| p * moved[*e]).sum())
    };
    let all: Vec<usize> = (0..logits.len()).collect();
    let mean = mean(if normalized { &taken } else { &all })?;
    // Exactly, and not to the first order: a share is an exponential of what moves.
    let one = |(w, e): (&f64, &usize)| w.abs() * (moved[*e] + mean).exp_m1();
    Ok(value.iter().zip(&taken).map(one).collect())
}

/// The words of `coral/expert-product` that its value reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickProduct {
    /// The experts in all.
    pub experts: usize,
    /// Length of an input row.
    pub inner: usize,
    /// Length of a result row.
    pub out: usize,
    /// Whether pick `j` reads input row `j` (the product after the gate), or all picks the one row.
    pub own: bool,
    /// The first expert whose matrix is among the operands.
    pub from: usize,
}

/// **One row's product with each expert it takes** (`coral/expert-product`): result row `j` is the
/// matrix of expert `ids[j]` times pick `j`'s input row. That matrix is block `ids[j] - from` of
/// `parts`, one part after the other, each of whole blocks of `out` rows of `inner`. An expert
/// without a block there, which another device has, gives zeros.
///
/// # Errors
/// An operand of another length, or an id that names no expert.
pub fn product(
    p: PickProduct,
    x: Term<'_>,
    ids: &[f64],
    parts: &[&[f64]],
) -> Result<Value, String> {
    let (rows, one) = (if p.own { ids.len() } else { 1 }, p.inner * p.out);
    if one == 0
        || x.values.len() != rows * p.inner
        || parts.iter().any(|m| !m.len().is_multiple_of(one))
    {
        return Err(format!(
            "{} inputs and {} weight parts for {p:?} and {} picks",
            x.values.len(),
            parts.len(),
            ids.len()
        ));
    }
    let blocks: Vec<&[f64]> = parts.iter().flat_map(|m| m.chunks_exact(one)).collect();
    let mut value = Value::exact(vec![0.0; ids.len() * p.out]);
    let error = gamma(p.inner + 3);
    for (j, expert) in named(ids, p.experts)?.into_iter().enumerate() {
        let Some(matrix) = expert.checked_sub(p.from).and_then(|at| blocks.get(at)) else {
            continue;
        };
        let from = if p.own { j * p.inner } else { 0 };
        // A row of zeros gives zeros, and nothing is rounded.
        let zeros = (from..from + p.inner).all(|k| x.values[k] == 0.0 && x.bound(k) == 0.0);
        let least = if zeros { 0.0 } else { p.inner as f64 * TINY };
        let (row, off) = (
            &x.values[from..from + p.inner],
            x.bounds.get(from..from + p.inner),
        );
        // Each term passes fewer additions than there are terms, and one rounding of its own.
        let off = off.filter(|off| off.iter().any(|b| *b != 0.0));
        for (o, w) in matrix.chunks_exact(p.inner).enumerate() {
            let (sum, rounds) = dot_fast(row, w);
            let carried = off.map_or(0.0, |off| dot_with_sizes(off, w));
            (value.values[j * p.out + o], value.bounds[j * p.out + o]) =
                (sum, rounds + carried * (1.0 + 4.0 * error) + least);
        }
    }
    Ok(value)
}

/// How far each number of [`product`] moves where the rows move by `moved`: over the sizes of the
/// weights, of which nothing is copied.
///
/// # Errors
/// As [`product`].
pub fn product_moved(
    p: PickProduct,
    moved: &[f64],
    ids: &[f64],
    parts: &[&[f64]],
) -> Result<Vec<f64>, String> {
    let (rows, one) = (if p.own { ids.len() } else { 1 }, p.inner * p.out);
    if one == 0 || moved.len() != rows * p.inner {
        return Err(format!(
            "{} numbers move for {p:?} and {} picks",
            moved.len(),
            ids.len()
        ));
    }
    let blocks: Vec<&[f64]> = parts.iter().flat_map(|m| m.chunks_exact(one)).collect();
    let mut out = vec![0.0; ids.len() * p.out];
    for (j, (expert, out)) in named(ids, p.experts)?
        .into_iter()
        .zip(out.chunks_exact_mut(p.out))
        .enumerate()
    {
        let Some(matrix) = expert.checked_sub(p.from).and_then(|at| blocks.get(at)) else {
            continue;
        };
        let row = &moved[if p.own { j * p.inner } else { 0 }..][..p.inner];
        out.iter_mut()
            .zip(matrix.chunks_exact(p.inner))
            .for_each(|(out, w)| *out = dot_with_sizes(row, w));
    }
    Ok(out)
}

/// **The largest slope of `silu`** within `off` of `g`: 1.1 anywhere, and below 0 at most
/// `e^t (1 + |t|)` at `t`, which grows with `t`: so the range's upper end says it. Of
/// `s (1 + t (1 - s))` with `s = 1 / (1 + e^-t)`, the first factor is below `e^t` and the second at
/// most `1 + |t|`.
fn silu_slope(g: f64, off: f64) -> f64 {
    let top = (g + off).next_up();
    if top < 0.0 {
        (top.exp() * (1.0 - top)).min(1.1)
    } else {
        1.1
    }
}

/// **[`super::dense::silu_mul`] over operands that carry bounds**: the gate between an expert's two
/// products. What the gate may be off by comes through by the slope there (`silu_slope`): a gate
/// far below 0 gives 0 whatever it is exactly, and codes with a scale are made from such a 0. What
/// the value multiplied may be off by comes through as `silu` of the gate, not as the gate: far
/// below 0 that is next to nothing, and with the gate itself a small result had a bound above its
/// own size.
///
/// # Errors
/// Operands of different lengths.
pub fn gate(gate: Term<'_>, up: Term<'_>) -> Result<Value, String> {
    let mut value = super::dense::silu_mul(gate.values, up.values)?;
    let through = super::dense::silu_mul(gate.values, &vec![1.0; gate.values.len()])?;
    for (i, bound) in value.bounds.iter_mut().enumerate() {
        let (share, u) = (
            through.values[i].abs() + through.bounds[i],
            up.values[i].abs(),
        );
        *bound += (silu_slope(gate.values[i], gate.bound(i)) * gate.bound(i) * (u + up.bound(i))
            + share * up.bound(i))
            * (1.0 + 8.0 * U);
    }
    Ok(value)
}

/// **The weighted sum of the experts' results** (`coral/expert-sum`): `weights[j]` times row `j` of
/// `results`, added.
///
/// # Errors
/// Results that are not one row a weight.
pub fn sum(weights: Term<'_>, results: Term<'_>) -> Result<Value, String> {
    let chosen = weights.values.len();
    if chosen == 0 || !results.values.len().is_multiple_of(chosen) {
        return Err(format!(
            "{} results for {chosen} weights",
            results.values.len()
        ));
    }
    let width = results.values.len() / chosen;
    let error = gamma(chosen + 3);
    let of = |o: usize| {
        let (mut sum, mut size, mut carried, mut least) = (0.0, 0.0, 0.0, 0.0);
        for (j, w) in weights.values.iter().enumerate() {
            let (y, by, bw) = (
                results.values[j * width + o],
                results.bound(j * width + o),
                weights.bound(j),
            );
            sum += w * y;
            size += (w * y).abs();
            carried += w.abs() * by + bw * (y.abs() + by);
            // A term with a factor that is 0 is 0, and nothing is rounded.
            least += if (*w == 0.0 && bw == 0.0) || (y == 0.0 && by == 0.0) {
                0.0
            } else {
                TINY
            };
        }
        (sum, (error * size + carried) * (1.0 + 4.0 * error) + least)
    };
    let (values, bounds) = (0..width).map(of).unzip();
    Ok(Value::of(values, bounds))
}

#[cfg(test)]
#[path = "experts_tests.rs"]
mod tests;
