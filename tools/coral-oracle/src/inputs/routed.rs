//! **Rows for DeepSeek-V4's router and its cut gate.** The bias stays the model's, so the logits
//! are made for a ranking that is wanted with it. One row has all logits alike: there the bias
//! alone chooses. Another has them where a kernel of 32 bits makes every score 0.
use super::routes::scores as placed;
use super::{plain, size, InputCase, PortNumbers, Set, Unit};
use crate::oracle::experts::ranked;
use coral_operator_values::math::root_softplus;

/// What a score is at least that is made for a ranking: there the logit of a score is about its
/// square, and 16 bits hold it well.
const LEAST: f64 = 1.0;
/// From this rank on the scores stand still.
const LEVEL: usize = 12;

/// The logit whose score is `s`: `ln(e^(s^2) - 1)`.
fn logit(s: f64) -> f64 {
    s * s + (-(-s * s).exp()).ln_1p()
}

/// **The rows of a choice.**
///
/// # Errors
/// Words that are not the operator's, and a bias that is written anew in each step.
pub fn choice(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    let experts = size(words, 0)?;
    let bias = unit
        .weight(1, 0, experts)
        .ok_or("the bias is no weight here")?;
    let most = bias.iter().copied().fold(f64::MIN, f64::max);
    let case = |name: &'static str, shows, logits: Vec<f64>| {
        InputCase::one(
            name,
            shows,
            vec![PortNumbers::Of(logits), PortNumbers::Held],
        )
    };
    // The logits by which the ranks go by turns to the experts from both ends, a step of `by`
    // between two.
    let falling = |row: usize, by: f64| -> Vec<f64> {
        let wanted = placed(row, experts, |rank| {
            most + LEAST + by * (LEVEL.saturating_sub(rank)) as f64
        });
        wanted
            .iter()
            .zip(&bias)
            .map(|(r, b)| logit(r - b))
            .collect()
    };
    let all: &[&str] = &["one-rank-late", "least-likely-first", "next-rows-scores"];
    Ok(vec![Set::of(vec![
        case("falling", all, falling(0, 0.25)),
        case("falling-at-other-experts", all, falling(1, 0.375)),
        case("bias-alone", &["bias-left-out"], vec![1.0; experts]),
        // Every score is under the room of one, so any choice by the bias is right.
        case(
            "below-32-bits",
            &[],
            placed(3, experts, |rank| -17.0 - rank.min(LEVEL) as f64 / 4.0),
        ),
        case(
            "in-the-thousands",
            &[],
            placed(4, experts, |rank| 2048.0 - 16.0 * rank.min(60) as f64),
        ),
    ])])
}

/// **The rows of the weights**, each with the experts of the largest logits.
///
/// # Errors
/// Words that are not the operator's.
pub fn weights(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let (experts, chosen) = (size(words, 0)?, size(words, 1)?);
    let case = |name: &'static str, shows, logits: Vec<f64>| {
        let taken = ranked(&root_softplus(&logits), chosen)?.values;
        Ok(InputCase::one(
            name,
            shows,
            vec![PortNumbers::Of(logits), PortNumbers::Of(taken)],
        ))
    };
    let all: &[&str] = &[
        "softplus-without-its-root",
        "softmax-for-the-scores",
        "next-experts-weight",
        "sum-of-all-experts",
        "factor-left-out",
        "next-rows-logits",
    ];
    let cases: Result<Vec<InputCase>, String> = [
        case(
            "falling",
            all,
            placed(0, experts, |rank| 3.0 - 0.5 * rank.min(LEVEL) as f64),
        ),
        case(
            "falling-at-other-experts",
            all,
            placed(1, experts, |rank| 2.0 - 0.75 * rank.min(LEVEL) as f64),
        ),
        case(
            "one-far-above",
            &[],
            placed(2, experts, |rank| if rank == 0 { 40.0 } else { -6.0 }),
        ),
        case(
            "in-the-thousands",
            &["sum-of-all-experts"],
            placed(3, experts, |rank| 2048.0 - 16.0 * rank.min(60) as f64),
        ),
        // The scores of these are 2^-12 and less, and a kernel of 32 bits has 0 for each.
        case(
            "below-32-bits",
            &[],
            placed(4, experts, |rank| -17.0 - rank.min(LEVEL) as f64 / 4.0),
        ),
    ]
    .into_iter()
    .collect();
    Ok(vec![Set::of(cases?)])
}

/// The gates, over the limit: on both sides of it above and below, and where `silu` bends.
const GATES: [f64; 16] = [
    0.5, -0.5, 1.125, -1.0, 2.0, -2.0, 0.25, -0.125, 0.0625, -0.25, 6.0, -6.0, 1.5, -1.5, 0.75,
    -3.0,
];

/// **The rows of a value times the gate, both cut.**
///
/// # Errors
/// Words that are not the operator's.
pub fn cut(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let (length, limit) = (size(words, 0)?, words[1] as f64 / words[2] as f64);
    let all: &[&str] = &[
        "gate-and-value-exchanged",
        "gate-not-cut",
        "value-not-cut",
        "value-cut-above-alone",
        "gate-cut-below-too",
        "relu",
        "next-rows-gate",
    ];
    let case = |row: usize, name: &'static str| {
        let gates = (0..length)
            .map(|i| limit * GATES[(i + 7 * row + i / GATES.len()) % GATES.len()])
            .collect();
        // Every second value lies beyond the limit, on either side.
        let ups = plain(row, 1, length)
            .iter()
            .enumerate()
            .map(|(i, x)| limit * x * if i % 2 == 0 { 0.75 } else { 4.0 })
            .collect();
        InputCase::one(
            name,
            all,
            vec![PortNumbers::Of(gates), PortNumbers::Of(ups)],
        )
    };
    Ok(vec![Set::of(vec![
        case(0, "gates-of-every-size"),
        case(1, "gates-in-other-places"),
    ])])
}

#[cfg(test)]
#[path = "routed_tests.rs"]
mod tests;
