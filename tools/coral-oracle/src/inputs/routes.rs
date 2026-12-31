//! **Inputs of a router**: which experts a row takes (`coral/expert-choice`) and with which weights
//! (`coral/expert-weights`), from a score for each expert.
//!
//! The first and the last expert are among those taken in one row, and the next row takes others.
//! Weights that are all alike hide an exchange of two, and one weight that is nearly all hides
//! whether they are divided by their sum. Scores in the thousands ask for a softmax that takes the
//! largest one off first.
use super::{size, PortNumbers, InputCase, Set, Unit, LARGE};
use crate::oracle::experts::best;

/// A router's scores: a name, and the score by rank.
type Scores = (&'static str, &'static [&'static str], fn(usize) -> f64);

const CHOICE: &[&str] = &["one-rank-late", "least-likely-first", "next-rows-scores"];
const FALLING: &[&str] = &[
    "one-rank-late",
    "least-likely-first",
    "next-rows-scores",
    "logits-for-the-shares",
    "next-experts-weight",
];
const ALIKE: &[&str] = &[
    "one-rank-late",
    "least-likely-first",
    "next-rows-scores",
    "not-normalized",
    "factor-left-out",
    "logits-for-the-shares",
];

/// Each a number of bf16. From the ninth rank on the scores stand still, so that the shares of
/// those not taken add up.
const SCORES: [Scores; 7] = [
    ("falling", FALLING, |rank| 3.0 - 0.25 * rank as f64),
    ("falling-at-other-experts", FALLING, |rank| {
        2.0 - 0.5 * rank.min(20) as f64
    }),
    ("nearly-alike", ALIKE, |rank| {
        0.5 - rank.min(9) as f64 / 64.0
    }),
    ("one-far-above", CHOICE, |rank| {
        if rank == 0 {
            40.0
        } else {
            -(rank.min(32) as f64) / 8.0
        }
    }),
    ("in-the-thousands", FALLING, |rank| {
        2048.0 - 16.0 * rank.min(60) as f64
    }),
    ("far-below-zero", FALLING, |rank| {
        -1024.0 - 8.0 * rank.min(100) as f64
    }),
    // The largest that a served model may have inside: in 16 bits all of them are infinite, and no
    // expert is before another.
    ("large", &[], |rank| {
        LARGE * (1.0 - rank.min(60) as f64 / 64.0)
    }),
];

/// The scores of row `row`, by expert. Ranks go by turns to the experts from the front and from the
/// back, further in for each row.
pub(super) fn scores(row: usize, experts: usize, of: impl Fn(usize) -> f64) -> Vec<f64> {
    let mut all = vec![0.0; experts];
    for rank in 0..experts {
        let place = if rank % 2 == 0 {
            rank / 2
        } else {
            experts - 1 - rank / 2
        };
        all[(place + row * (experts / 3)) % experts] = of(rank);
    }
    all
}

/// The rows of a choice.
///
/// # Errors
/// Words that are not the operator's.
pub fn choice(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let experts = size(words, 0)?;
    let case = |(at, (name, shows, of)): (usize, &Scores)| {
        InputCase::one(
            *name,
            shows,
            vec![PortNumbers::Of(scores(at, experts, *of))],
        )
    };
    Ok(vec![Set::of(SCORES.iter().enumerate().map(case).collect())])
}

/// The rows of the weights, each with the experts that its scores choose.
///
/// # Errors
/// Words that are not the operator's.
pub fn weights(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let (experts, chosen) = (size(words, 0)?, size(words, 1)?);
    let case = |(at, (name, shows, of)): (usize, &Scores)| {
        let scores = scores(at, experts, *of);
        let taken = best(&scores, chosen)?.values;
        Ok(InputCase::one(
            *name,
            shows,
            vec![PortNumbers::Of(scores), PortNumbers::Of(taken)],
        ))
    };
    Ok(vec![Set::of(
        SCORES
            .iter()
            .enumerate()
            .map(case)
            .collect::<Result<_, String>>()?,
    )])
}

/// The rows of a unit that copies the experts that rows take, as one GPU's to the other: `chosen`
/// numbers of `experts` a row, all different, and in every row and place others than in the row
/// before.
///
/// # Errors
/// More experts to take than there are.
pub fn copied(experts: usize, chosen: usize) -> Result<Vec<Set>, String> {
    let case = |(at, (name, _, of)): (usize, &Scores)| {
        Ok(InputCase::one(
            *name,
            &[],
            vec![PortNumbers::Of(
                best(&scores(at, experts, *of), chosen)?.values,
            )],
        ))
    };
    Ok(vec![Set::of(
        SCORES
            .iter()
            .enumerate()
            .map(case)
            .collect::<Result<_, String>>()?,
    )])
}

#[cfg(test)]
#[path = "routes_tests.rs"]
mod tests;
