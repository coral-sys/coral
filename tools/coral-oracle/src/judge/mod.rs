//! **The judge**: the executable relation per op id, keyed by the op's spec digest. A kernel output
//! read back from a run is judged against the oracle by its op's relation ([`ops::lookup`]): exact
//! (every byte the oracle's), within the admissible allowance of its tolerance class
//! ([`relation`]), or, for a discrete output, through one latent witness of the real row it was
//! computed from ([`latent`]). Plain functions over byte buffers: no device, no runner. The judge
//! is disclosed, not proved: accuracy is the judge's relation on tested cases.

pub mod latent;
pub mod ops;
pub mod plant;
pub mod relation;
pub mod stored;

use crate::policy::Margins;
use relation::{OutMatch, Relation};

/// **A judge's verdict on one output**: the relation it was judged by, the worst share of the
/// allowance (at most 1 when admissible; 0 for an exact match), where, and why not when not
/// admissible.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    /// The relation's name (`exact`, a tolerance class's name, `latent`).
    pub relation: &'static str,
    /// The worst `|got - ref| / allowance` (infinite when refused).
    pub worst_share: f64,
    /// The element or row with the worst share, or the first refused one.
    pub worst_index: Option<usize>,
    /// Whether the output is admissible.
    pub admissible: bool,
    /// Why not, when not admissible.
    pub refusal: Option<String>,
    /// How near an admissible output of a rounded operator came; `None` for any other.
    pub margins: Option<Margins>,
}

impl Verdict {
    /// An admissible verdict.
    pub fn passed(relation: &'static str, worst_share: f64, worst_index: Option<usize>) -> Verdict {
        Verdict {
            relation,
            worst_share,
            worst_index,
            admissible: true,
            refusal: None,
            margins: None,
        }
    }

    /// A refusal, `why` named.
    pub fn refused(relation: &'static str, worst_index: Option<usize>, why: String) -> Verdict {
        Verdict {
            relation,
            worst_share: f64::INFINITY,
            worst_index,
            admissible: false,
            refusal: Some(why),
            margins: None,
        }
    }
}

/// **One output as read back, with what the oracle gives for it**, and which of its elements the
/// contract claims a value for (the case computes the mask from the decoded inputs: an item with
/// one that is not finite; the judge skips its relation, and only that, for an unclaimed element).
pub enum Observed<'a> {
    /// The output's bytes and the oracle's bytes (an exact relation).
    Bytes {
        /// The kernel's bytes.
        got: &'a [u8],
        /// The oracle's bytes.
        want: &'a [u8],
        /// Which elements are claimed, one flag each (`None`: all); an element is
        /// `got.len() / claimed.len()` bytes.
        claimed: Option<&'a [bool]>,
    },
    /// The output's bytes and the oracle's f64 reference per element, in rows of `row` (`0`: one
    /// row).
    Values {
        /// The kernel's bytes.
        got: &'a [u8],
        /// The oracle's reference, one per element.
        exact: &'a [f64],
        /// The oracle's error bound per element (empty: every reference exact); see
        /// [`relation::ORACLE_SHARE`].
        bounds: &'a [f64],
        /// What the op's own relation allows beside its class ([`relation::Extras::also`]).
        also: &'a [f64],
        /// Another right value of an element, where it has one ([`relation::Extras::other`]; empty:
        /// none).
        other: &'a [Option<f64>],
        /// Elements per row (`0`: the whole output is one row).
        row: u64,
        /// Which elements are claimed, one flag each, row-major in the oracle's order (`None`:
        /// all).
        claimed: Option<&'a [bool]>,
    },
    /// Discrete outputs, each with the latent row it was computed from, and the op's exact meaning
    /// of a row.
    Latent {
        /// Each output and its latent row (allowances are taken from the relation's class here).
        rows: &'a [(i64, &'a [f64])],
        /// The op's exact meaning: row `r`'s output for a latent row.
        meaning: &'a dyn Fn(usize, &[f64]) -> i64,
        /// Which rows are claimed, one flag each (`None`: all).
        claimed: Option<&'a [bool]>,
    },
}

/// **Judge one output of op `id`** at its spec digest `spec`, stored as `out` (the plan's output
/// format; for a latent op, the latent's): the op table's relation at that format
/// ([`ops::lookup`]), then [`judge_by`].
pub fn judge(id: &str, spec: &[u8; 32], out: stored::Elem, observed: &Observed<'_>) -> Verdict {
    match ops::lookup(id, spec, out) {
        Ok(rel) => judge_by(rel, observed),
        Err(why) => Verdict::refused("unknown", None, why),
    }
}

/// **Judge one output by relation `rel`**. An observation of the wrong form for the relation is
/// refused (an exact op is never judged within an allowance, nor an admissible one byte for byte).
pub fn judge_by(rel: Relation, observed: &Observed<'_>) -> Verdict {
    let at = |r: Result<f64, String>, name: &'static str| match r {
        Ok(w) => Verdict::passed(name, w, None),
        Err(why) => {
            let index = first_index(&why);
            Verdict::refused(name, index, why)
        }
    };
    match (rel, observed) {
        (Relation::Exact, Observed::Bytes { got, want, claimed }) => {
            at(relation::judge_exact_claimed(got, want, *claimed), "exact")
        }
        (
            Relation::Within {
                class,
                elem,
                matching,
            },
            Observed::Values {
                got,
                exact,
                bounds,
                also,
                other,
                row,
                claimed,
            },
        ) => {
            let extras = relation::Extras {
                bounds,
                claimed: *claimed,
                also,
                other,
            };
            let r = match matching {
                OutMatch::Approximate => relation::judged(class, elem, *row, got, exact, &extras),
                OutMatch::ApproxRows => {
                    let share = relation::judge_rows(class, elem, *row, got, exact, &extras);
                    share.and_then(|s| {
                        relation::judged(class, elem, *row, got, exact, &extras)
                            .map(|(_, near)| (s, near))
                    })
                }
            };
            match r {
                Ok((share, near)) => Verdict {
                    margins: Some(near),
                    ..Verdict::passed(class.name(), share, None)
                },
                Err(why) => at(Err(why), class.name()),
            }
        }
        (
            Relation::Latent { class, elem },
            Observed::Latent {
                rows,
                meaning,
                claimed,
            },
        ) => {
            let rows: Vec<latent::LatentOutput<'_>> = rows
                .iter()
                .map(|&(got, l)| latent::LatentOutput {
                    latent: l,
                    got,
                    allow: latent::allowance(class, elem, l),
                })
                .collect();
            latent::judge_rows_claimed(&rows, *meaning, *claimed)
        }
        (rel, _) => Verdict::refused(
            "mismatch",
            None,
            format!("an observation of the wrong form for {rel:?}"),
        ),
    }
}

/// The element or byte a refusal names first (`element N`, `byte N`, `value N`), if any.
fn first_index(why: &str) -> Option<usize> {
    ["element ", "byte ", "value "].iter().find_map(|p| {
        let rest = why.split(p).nth(1)?;
        rest.split(|c: char| !c.is_ascii_digit())
            .next()?
            .parse()
            .ok()
    })
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
