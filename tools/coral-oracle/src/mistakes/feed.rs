//! The plain mistakes of `coral/feed-word`: a word taken from the wrong place, or one outside the
//! vocabulary handed on.
use super::{tensor, Items, Mistake};
use crate::oracle::feed_token::feed_token;
use crate::oracle::Members;

/// The list.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "the-leafs-word-always",
        wrong: leaf_always,
    },
    Mistake {
        name: "a-word-outside-kept",
        wrong: outside_kept,
    },
    Mistake {
        name: "next-rows-word",
        wrong: |w, items| fed(w, items.next()?),
    },
];

/// The word that the step takes with the operands `of`.
fn fed(words: &[u64], of: &[Members<'_>]) -> Result<Vec<f64>, String> {
    let vocab = usize::try_from(words[0]).map_err(|_| format!("a vocabulary of {}", words[0]))?;
    feed_token(tensor(of, 0)?, before(of), vocab).map(|v| v.values)
}

/// The output of the step before, if there is one.
fn before<'a>(of: &[Members<'a>]) -> Option<&'a [f64]> {
    of.get(1).and_then(|m| m.0.first()).map(|t| t.values)
}

fn leaf_always(words: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let own = items.own();
    if before(own).is_none() {
        return Err("the row takes the leaf's word, as it should".into());
    }
    fed(words, &own[..1])
}

fn outside_kept(_: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let own = items.own();
    Ok(before(own).unwrap_or(tensor(own, 0)?).to_vec())
}

#[cfg(test)]
#[path = "feed_tests.rs"]
mod tests;
