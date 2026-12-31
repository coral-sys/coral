//! **Inputs of the word that a step starts from** (`coral/feed-word`) **and of the sampler**
//! (`coral/sample`): rows with tokens just inside and just past each cut and a stream that draws
//! one of them ([`crate::near_cut`]), and greedy rows with two largest scores.
//!
//! A pick says little: at plain scores a kernel with a wrong cut nearly always picks a token that
//! the right one could pick too.
use super::{size, PortNumbers, InputCase, Set, Unit};
use crate::near_cut::{every, NearCutPick};

/// The place of the first of the two largest scores of a greedy row, and of the second.
const TIE: (usize, usize) = (40_001, 77_777);

/// The rows of a sampler.
///
/// # Errors
/// A vocabulary that is too small for the rows, which stand near its real size.
pub fn sample(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let vocab = size(words, 0)?;
    let mut cases: Vec<InputCase> = every(vocab)?.iter().map(near).collect();
    let mut scores = vec![-8.0; vocab];
    (scores[TIE.0], scores[TIE.1]) = (3.0, 3.0);
    // Temperature 0 is greedy, whatever the cuts say.
    let words = |stream| {
        PortNumbers::Of(vec![
            0.0,
            0.0,
            f64::from(1f32.to_bits()),
            0.0,
            stream,
            7.0,
            1.0,
        ])
    };
    let ports = vec![
        PortNumbers::Of(scores),
        words(3.0),
        PortNumbers::Of(vec![1_000.0]),
    ];
    cases.push(InputCase::one(
        "greedy-with-two-largest",
        &["greedy-takes-the-last-largest"],
        ports,
    ));
    Ok(vec![Set::of(cases)])
}

/// The rows of the word that a step takes: the host's, or the one that the step before picked; one
/// outside the vocabulary is 0.
///
/// # Errors
/// Words that are not the operator's.
pub fn feed_token(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let vocab = size(words, 0)? as f64;
    let of = |word: f64| PortNumbers::Of(vec![word]);
    let case = |name, shows, ports| InputCase::one(name, shows, ports);
    let cases = vec![
        case(
            "the-hosts-word",
            &["next-rows-word"],
            vec![of(vocab - 1.0), PortNumbers::Nothing],
        ),
        case(
            "the-word-of-the-step-before",
            &["the-leafs-word-always", "next-rows-word"],
            vec![of(3.0), of(vocab - 2.0)],
        ),
        case(
            "one-past-the-vocabulary",
            &["a-word-outside-kept"],
            vec![of(5.0), of(vocab)],
        ),
        case(
            "below-zero",
            &["a-word-outside-kept"],
            vec![of(7.0), of(-1.0)],
        ),
    ];
    Ok(vec![Set::of(cases)])
}

/// The row of a token near a cut.
fn near(edge: &NearCutPick) -> InputCase {
    let target = edge.target();
    // A token that the operator lets a kernel leave out is no answer that a right one must give.
    let must = target.sixteenths < -16;
    let ports = vec![
        PortNumbers::Of(edge.logits.clone()),
        PortNumbers::Of((0..7).map(|e| f64::from(edge.word(e))).collect()),
        PortNumbers::Of(vec![edge.at.position as f64]),
    ];
    let one_of = if must {
        target.tokens.iter().map(|t| *t as f64).collect()
    } else {
        vec![]
    };
    InputCase {
        one_of,
        ..InputCase::one(edge.name, &[], ports)
    }
}

#[cfg(test)]
#[path = "picks_tests.rs"]
mod tests;
