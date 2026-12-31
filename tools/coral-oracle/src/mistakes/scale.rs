//! `coral/scale`: a tensor times `numerator / denominator`.
use super::{tensor, Items, Mistake};

/// The operand times `by`.
fn times(items: &Items<'_>, by: f64) -> Result<Vec<f64>, String> {
    Ok(tensor(items.own(), 0)?.iter().map(|x| x * by).collect())
}

/// The operator's own fraction.
fn fraction(words: &[u64]) -> f64 {
    words[1] as f64 / words[2] as f64
}

/// The root of the tensor's length, which a model's embedding is scaled by before it is rounded.
fn root(words: &[u64]) -> f64 {
    (words[0] as f64).sqrt()
}

/// **The list** of mistakes that a test of a kernel must refuse.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "scale-left-out",
        wrong: |_, items| times(items, 1.0),
    },
    Mistake {
        name: "scale-twice",
        wrong: |words, items| times(items, fraction(words) * fraction(words)),
    },
    Mistake {
        name: "scale-inverted",
        wrong: |words, items| times(items, 1.0 / fraction(words)),
    },
];

/// What is asked beside the list.
pub const MORE: &[Mistake] = &[
    // Asked where the fraction is the root of the length as bf16 holds it, and not the root itself:
    // 73.5 for 5,376.
    Mistake {
        name: "root-before-its-rounding",
        wrong: |words, items| times(items, root(words)),
    },
];
