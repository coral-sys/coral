//! **The mistakes of an entry of a block and of its two lookups**: a step that is left out, another
//! half of a kept row, other weights, and another row of a table.
use super::{tensor, Items, Mistake};
use crate::oracle::entries::{row_back, EntryBlocks, Steps};
use crate::oracle::plain::{softmax, total};
use crate::oracle::{dense, Members};
use crate::policy::mistakes::{Required, When, ALWAYS, ITEMS};
use std::ops::Range;

/// A block of more steps than one.
const STEPS: &[When] = &[When::Above(0, 1)];
/// The block before is read too.
const BEFORE: &[When] = &[When::Is(1, 1)];

/// What a kernel that makes an entry has to refuse.
pub const ENTRY_REQUIRED: &[Required] = &[
    ("gates-left-out", ALWAYS),
    ("weights-of-the-first-number", &[When::Above(2, 1)]),
    ("weights-not-divided", ALWAYS),
    ("first-step-left-out", STEPS),
    ("last-step-left-out", STEPS),
    ("halves-exchanged", BEFORE),
    ("block-before-left-out", BEFORE),
    ("next-rows-values", ITEMS),
];

/// The wrong function of each.
pub const ENTRY: &[Mistake] = &[
    Mistake {
        name: "gates-left-out",
        wrong: |w, i| {
            made(w, i, |of| Wrong {
                weigh: |gates| vec![1.0 / gates.len() as f64; gates.len()],
                ..of
            })
        },
    },
    // As where a row has one gate for all its numbers.
    Mistake {
        name: "weights-of-the-first-number",
        wrong: |w, i| made(w, i, |of| Wrong { gate: |_| 0, ..of }),
    },
    Mistake {
        name: "weights-not-divided",
        wrong: |w, i| {
            made(w, i, |of| Wrong {
                weigh: softmax,
                ..of
            })
        },
    },
    Mistake {
        name: "first-step-left-out",
        wrong: |w, i| {
            made(w, i, |of| Wrong {
                takes: of.takes.start + 1..of.takes.end,
                ..of
            })
        },
    },
    Mistake {
        name: "last-step-left-out",
        wrong: |w, i| {
            made(w, i, |of| Wrong {
                takes: of.takes.start..of.takes.end - 1,
                ..of
            })
        },
    },
    Mistake {
        name: "halves-exchanged",
        wrong: |w, i| {
            made(w, i, |of| Wrong {
                moved: of.blocks.block,
                ..of
            })
        },
    },
    Mistake {
        name: "block-before-left-out",
        wrong: |w, i| {
            made(w, i, |of| Wrong {
                takes: of.blocks.block.saturating_sub(of.steps.first)..of.takes.end,
                ..of
            })
        },
    },
    Mistake {
        name: "next-rows-values",
        wrong: |w, i| {
            let (blocks, own) = steps(w, i)?;
            let next = blocks.steps(i.next()?)?;
            // As many steps as both have, the last ones.
            let n = own.gates.len().min(next.values.len());
            let steps = Steps {
                values: next.values[next.values.len() - n..].to_vec(),
                gates: own.gates[own.gates.len() - n..].to_vec(),
                first: blocks.window() - n,
            };
            Wrong::right(blocks, steps).mean()
        },
    },
];

/// One more, which only an entry of fewer steps than a full window shows, and no contract is asked
/// for.
pub const ENTRY_MORE: &[Mistake] = &[Mistake {
    name: "places-counted-from-the-first-step",
    wrong: |w, i| {
        let (_, own) = steps(w, i)?;
        if own.first == 0 {
            return Err("a full window: its first step has the first place".into());
        }
        made(w, i, |of| Wrong {
            moved: of.blocks.window() - of.steps.first,
            ..of
        })
    },
}];

/// **An entry as a wrong kernel makes it.**
struct Wrong<'a> {
    blocks: EntryBlocks,
    steps: Steps<'a>,
    /// The steps that it takes, of those that are read.
    takes: Range<usize>,
    /// By how many places further on in the window it takes a step to stand, round its end.
    moved: usize,
    /// Of which number the gates weigh number `e`.
    gate: fn(usize) -> usize,
    /// The weights by the gates.
    weigh: fn(&[f64]) -> Vec<f64>,
}

/// The weights of a softmax.
fn shares(gates: &[f64]) -> Vec<f64> {
    let weights = softmax(gates);
    let all = total(&weights);
    weights.iter().map(|w| w / all).collect()
}

impl<'a> Wrong<'a> {
    /// No mistake yet.
    fn right(blocks: EntryBlocks, steps: Steps<'a>) -> Wrong<'a> {
        Wrong {
            takes: 0..steps.values.len(),
            blocks,
            steps,
            moved: 0,
            gate: |e| e,
            weigh: shares,
        }
    }

    fn mean(&self) -> Result<Vec<f64>, String> {
        if self.takes.is_empty() {
            return Err("no step is left".into());
        }
        let column = |m: usize, e: usize| {
            let place = (self.steps.first + m + self.moved) % self.blocks.window();
            self.blocks.column(place, e)
        };
        let number = |e: usize| {
            let gates: Vec<f64> = self
                .takes
                .clone()
                .map(|m| self.steps.gates[m][column(m, (self.gate)(e))])
                .collect();
            let weights = (self.weigh)(&gates);
            let terms: Vec<f64> = self
                .takes
                .clone()
                .zip(weights)
                .map(|(m, w)| w * self.steps.values[m][column(m, e)])
                .collect();
            total(&terms)
        };
        Ok((0..self.blocks.width).map(number).collect())
    }
}

/// The words of an entry, and the asked item's steps.
fn steps<'a>(w: &[u64], i: &Items<'a>) -> Result<(EntryBlocks, Steps<'a>), String> {
    let size = |at: usize| {
        w.get(at)
            .and_then(|w| usize::try_from(*w).ok())
            .ok_or_else(|| format!("no size word {at} in {w:?}"))
    };
    let blocks = EntryBlocks {
        block: size(0)?,
        before: size(1)?,
        width: size(2)?,
    };
    let steps = blocks.steps(i.own())?;
    Ok((blocks, steps))
}

/// The asked item's entry with one mistake.
fn made<'a>(
    w: &[u64],
    i: &Items<'a>,
    wrong: impl Fn(Wrong<'a>) -> Wrong<'a>,
) -> Result<Vec<f64>, String> {
    let (blocks, steps) = steps(w, i)?;
    wrong(Wrong::right(blocks, steps)).mean()
}

/// What a kernel that looks up a row by a place in a block has to refuse.
pub const IN_BLOCK_REQUIRED: &[Required] = &[
    ("next-place", ALWAYS),
    ("place-not-counted-in-its-block", STEPS),
    ("place-counted-from-the-blocks-end", STEPS),
    ("next-items-row", ITEMS),
];

/// The wrong function of each.
pub const IN_BLOCK: &[Mistake] = &[
    Mistake {
        name: "next-place",
        wrong: |w, i| row(w, i, i.own(), |at, block| (at + 1) % block),
    },
    Mistake {
        name: "place-not-counted-in-its-block",
        wrong: |w, i| row(w, i, i.own(), |at, block| at.min(block - 1)),
    },
    Mistake {
        name: "place-counted-from-the-blocks-end",
        wrong: |w, i| row(w, i, i.own(), |at, block| block - 1 - at % block),
    },
    Mistake {
        name: "next-items-row",
        wrong: |w, i| row(w, i, i.next()?, |at, block| at % block),
    },
];

/// What a kernel that looks up a row so many places before has to refuse.
pub const BACK_REQUIRED: &[Required] = &[
    ("next-table-row", ALWAYS),
    ("positions-own-row", &[When::Above(2, 0)]),
    ("next-items-row", ITEMS),
];

/// The wrong function of each.
pub const BACK: &[Mistake] = &[
    Mistake {
        name: "next-table-row",
        wrong: |w, i| {
            let back = w[2] as usize;
            row(w, i, i.own(), |at, rows| {
                (row_back(rows, back, at) + 1) % rows
            })
        },
    },
    Mistake {
        name: "positions-own-row",
        wrong: |w, i| row(w, i, i.own(), |at, rows| row_back(rows, 0, at)),
    },
    Mistake {
        name: "next-items-row",
        wrong: |w, i| {
            let back = w[2] as usize;
            row(w, i, i.next()?, |at, rows| row_back(rows, back, at))
        },
    },
];

/// The row of the asked item's table that `other` makes of the position of `ids` and of the number
/// of rows, the first word; the second is the width.
fn row(
    w: &[u64],
    i: &Items<'_>,
    ids: &[Members<'_>],
    other: impl Fn(usize, usize) -> usize,
) -> Result<Vec<f64>, String> {
    let at = tensor(ids, 0)?.first().ok_or("no position")?;
    let of = other(*at as usize, w[0] as usize);
    dense::lookup(tensor(i.own(), 1)?, &[of as f64], w[1] as usize).map(|v| v.values)
}
