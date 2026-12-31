//! `coral/rms-norm-plus-one`: `x / sqrt(mean(x^2) + epsilon) * (1 + w)`.
use super::{tensor, Items, Mistake};

/// The norm of each of an item's rows, with `epsilon` under the root, the squares' sum over
/// `over(width)` and each weight `w` taken as `weight(w)`.
fn normed(
    words: &[u64],
    items: &Items<'_>,
    (epsilon, over): (f64, fn(f64) -> f64),
    weight: fn(f64) -> f64,
) -> Result<Vec<f64>, String> {
    let (x, w) = (tensor(items.own(), 0)?, tensor(items.own(), 1)?);
    let width = words[1] as usize;
    let row = |x: &[f64]| {
        let scale =
            1.0 / (x.iter().map(|v| v * v).sum::<f64>() / over(width as f64) + epsilon).sqrt();
        x.iter()
            .zip(w)
            .map(|(v, w)| v * scale * weight(*w))
            .collect::<Vec<f64>>()
    };
    Ok(x.chunks(width).flat_map(row).collect())
}

/// The operator's own epsilon.
fn epsilon(words: &[u64]) -> f64 {
    words[2] as f64 / words[3] as f64
}

/// The norm with nothing else wrong and the epsilon `epsilon`.
fn with_epsilon(words: &[u64], items: &Items<'_>, epsilon: f64) -> Result<Vec<f64>, String> {
    normed(words, items, (epsilon, |n| n), |w| 1.0 + w)
}

/// **The list** of mistakes that a test of a kernel must refuse.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "no-epsilon",
        wrong: |words, items| with_epsilon(words, items, 0.0),
    },
    Mistake {
        name: "weight-without-one",
        wrong: |words, items| normed(words, items, (epsilon(words), |n| n), |w| w),
    },
    Mistake {
        name: "weight-left-out",
        wrong: |words, items| normed(words, items, (epsilon(words), |n| n), |_| 1.0),
    },
    Mistake {
        name: "sum-for-mean",
        wrong: |words, items| normed(words, items, (epsilon(words), |_| 1.0), |w| 1.0 + w),
    },
];

/// What is asked beside the list.
pub const MORE: &[Mistake] = &[
    // Another model's. Asked of any other epsilon than the one it puts in.
    Mistake {
        name: "epsilon-of-1e-5",
        wrong: |words, items| with_epsilon(words, items, 1e-5),
    },
];
