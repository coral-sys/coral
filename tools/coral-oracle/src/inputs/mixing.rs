//! **Rows for the weights by which the copies of the hidden row are mixed** (`coral/hyper-weights`,
//! `coral/hyper-last`). The projection's rows are the model's own, so the copies are made of them:
//! then each number before the sigmoid and the softmax is some units from its offset, whatever the
//! size of the weight.
use super::{plain, InputCase, PortNumbers, Set, Unit, LARGE};
use crate::oracle::family::FamilyOp;
use crate::oracle::mixing::MixingOp;

/// How far from its offset the farthest number lies that a row is made for.
const FAR: f64 = 2.0;

/// What the rows show of the weights of a layer's half, and of those behind the last layer.
const SHOWN: [&[&str]; 2] = [
    &[
        "mean-square-left-out",
        "offsets-left-out",
        "one-scale-for-all",
        "factor-two-left-out",
        "last-copy-left-out",
        "matrix-turned",
        "balanced-once",
        "next-rows-copies",
    ],
    &[
        "mean-square-left-out",
        "offsets-left-out",
        "last-copy-left-out",
        "next-rows-copies",
    ],
];

/// The rows of a half's weights.
///
/// # Errors
/// Words that are not the operator's, and a projection that is no weight.
pub fn weights(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    rows("coral/hyper-weights", words, unit, SHOWN[0])
}

/// The rows of the weights behind the last layer.
///
/// # Errors
/// As [`weights`].
pub fn last(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    rows("coral/hyper-last", words, unit, SHOWN[1])
}

/// Three rows whose numbers lie up to [`FAR`] from their offsets, each otherwise, the third with
/// the largest copies; and one with copies as small as the root of the epsilon.
fn rows(
    id: &str,
    words: &[u64],
    unit: &dyn Unit,
    shows: &'static [&'static str],
) -> Result<Vec<Set>, String> {
    let (of, _) = MixingOp::of_words(id, words).ok_or("no such operator")??;
    let all = of.copies * of.width;
    let f = unit
        .weight(1, 0, of.rows() * all)
        .ok_or("the projection is no weight here")?;
    let scale = unit
        .weight(2, 0, if of.rounds.is_some() { 3 } else { 1 })
        .ok_or("the scales are no weight here")?;
    let made = |row: usize, size: f64| -> Vec<f64> {
        let wanted = plain(row, 1, of.rows());
        let mut x: Vec<f64> = plain(row, 0, all);
        let mut lean = vec![0.0; all];
        for (i, by) in f.chunks_exact(all).enumerate() {
            let length = by.iter().map(|x| x * x).sum::<f64>().sqrt();
            if length > 0.0 {
                let much = wanted[i] / length;
                lean.iter_mut().zip(by).for_each(|(x, f)| *x += much * f);
            }
        }
        // By how much the copies lean to the rows, so that no number lies farther than FAR: the
        // copies' own length changes little by it, or it is all that they are.
        let farthest = f
            .chunks_exact(all)
            .enumerate()
            .map(|(i, by)| {
                let level: f64 = by.iter().zip(&lean).map(|(f, x)| f * x).sum();
                (level * scale[of.scale_of(i)]).abs()
            })
            .fold(0.0, f64::max);
        if farthest > 0.0 {
            let much = FAR * of.root(&x) / farthest;
            x.iter_mut()
                .zip(&lean)
                .for_each(|(x, lean)| *x += much * lean);
        }
        x.iter().map(|x| x * size).collect()
    };
    let case = |name: &str, shows, x| {
        InputCase::one(
            name,
            shows,
            vec![
                PortNumbers::Of(x),
                PortNumbers::Held,
                PortNumbers::Held,
                PortNumbers::Held,
            ],
        )
    };
    Ok(vec![Set::of(vec![
        case("spread", shows, made(0, 4.0)),
        case("spread-otherwise", shows, made(1, 0.25)),
        case("large", &shows[..1], made(2, LARGE)),
        case("near-the-epsilon", &shows[..1], made(3, of.eps.sqrt())),
    ])])
}

#[cfg(test)]
#[path = "mixing_tests.rs"]
mod tests;
