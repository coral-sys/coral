//! The plain mistakes of `coral/gated-sigmoid`: `u / (1 + e^-g)` for a gate `g` and each of the
//! values `u` that it serves.

use super::{tensor, Items, Mistake};

/// **The list** of mistakes that a test of a kernel must refuse.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "gate-not-activated",
        wrong: |w, i| gated(w, tensor(i.own(), 0)?, i, |g, u| g * u),
    },
    Mistake {
        name: "gate-left-out",
        wrong: |w, i| gated(w, tensor(i.own(), 0)?, i, |_, u| u),
    },
    Mistake {
        name: "next-rows-gate",
        wrong: |w, i| gated(w, tensor(i.next()?, 0)?, i, |g, u| u / (1.0 + (-g).exp())),
    },
];

/// `f` of each value of the asked item and its gate among `gates`: word 1 says how many values in a
/// row one gate serves.
fn gated(
    words: &[u64],
    gates: &[f64],
    items: &Items<'_>,
    f: fn(f64, f64) -> f64,
) -> Result<Vec<f64>, String> {
    let (values, each) = (tensor(items.own(), 1)?, words[1] as usize);
    if each == 0 || values.len() != gates.len() * each {
        return Err(format!(
            "{} values for {} gates of {each} each",
            values.len(),
            gates.len()
        ));
    }
    Ok(values
        .iter()
        .enumerate()
        .map(|(i, &u)| f(gates[i / each], u))
        .collect())
}
