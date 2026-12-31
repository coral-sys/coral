//! **An entry that stands for a block of tokens** (`coral/block-entry`): of the kept rows of a
//! block's steps the mean, number by number, each step by the softmax of its gates; and the two
//! lookups that go with it, of a row by a position's place in its block (`coral/lookup-in-block`)
//! and of the row so many places before the position (`coral/lookup-back`).
use super::family::{rounded, tensor_of, FamilyOp, FamilyOperator, PlacedOperand, Words};
use super::plain::{softmax, total};
use super::sum::{gamma, TINY, U};
use super::{dense, int_at, Members, Value};
use crate::inputs::entries as inputs;
use crate::judge::ops::{rate, OpEntry, OpRule};
use crate::judge::stored::Elem;
use crate::mistakes::entries as mistakes;
use crate::policy::{share, PolicyRule, Size};

/// **A mean by the softmax of kept gates**: one unit of what is stored, and `2^-16` of the sizes of
/// its terms. vLLM (`fused_compress_quant_cache.py`) reads gates and values of 32 bits and works in
/// 32 bits. There a gate that lies up to 64 below the largest gives its weight within `2^-17`, and
/// a sum of 128 terms is off by `2^-17` of their sizes at most.
const BY_GATES: PolicyRule = PolicyRule {
    units: 1,
    shares: &[share(Size::Terms, 16)],
    most: None,
};

/// The operators of this family.
pub const OPERATORS: &[FamilyOperator] = &[
    FamilyOperator {
        entry: rounded(
            "coral/block-entry",
            BY_GATES,
            [
                0xb4, 0xfa, 0xfe, 0x52, 0xe3, 0x36, 0x01, 0xab, 0x2b, 0x54, 0x8b, 0x5b, 0x37, 0x17,
                0x43, 0x5f, 0xb7, 0xe9, 0x0a, 0xe3, 0x55, 0x73, 0x75, 0x15, 0xf9, 0x81, 0x8f, 0xca,
                0x1b, 0x53, 0xa3, 0xa6,
            ],
        ),
        ty: "BlockEntry",
        beside: "",
        required: mistakes::ENTRY_REQUIRED,
        mistakes: mistakes::ENTRY,
        more: mistakes::ENTRY_MORE,
        // EntryBlocks of four steps, and the block before.
        words: &[4, 1, 8, 0],
        inputs: inputs::block_mean,
        formula: None,
    },
    FamilyOperator {
        entry: OpEntry {
            id: "coral/lookup-in-block",
            rule: OpRule::Exact,
            digest: Some([
                0x21, 0x7e, 0x6c, 0x8b, 0x2f, 0x8c, 0xa2, 0x9f, 0x13, 0x46, 0x47, 0x56, 0x73, 0x19,
                0xea, 0xe9, 0xb0, 0x77, 0x78, 0x9d, 0x7f, 0xbb, 0x04, 0x4f, 0x2e, 0x9e, 0x39, 0x26,
                0xde, 0x90, 0x73, 0x83,
            ]),
        },
        ty: "LookupInBlock",
        beside: "",
        required: mistakes::IN_BLOCK_REQUIRED,
        mistakes: mistakes::IN_BLOCK,
        more: &[],
        words: &[4, 8],
        inputs: inputs::in_block,
        formula: None,
    },
    FamilyOperator {
        entry: OpEntry {
            id: "coral/lookup-back",
            rule: OpRule::Exact,
            digest: Some([
                0xa5, 0x76, 0x19, 0xec, 0x1d, 0xba, 0xc5, 0x17, 0x0e, 0x45, 0x39, 0x27, 0xcd, 0x12,
                0x36, 0x58, 0x87, 0x2e, 0xc1, 0x5f, 0xb7, 0x03, 0xf9, 0xe2, 0xe6, 0x13, 0x03, 0x75,
                0x23, 0x53, 0xd0, 0x45,
            ]),
        },
        ty: "LookupBack",
        beside: "",
        required: mistakes::BACK_REQUIRED,
        mistakes: mistakes::BACK,
        more: &[],
        words: &[64, 8, 3],
        inputs: inputs::back,
        formula: None,
    },
];

/// **An operator of this family with its words.**
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BlockEntryOp {
    /// `coral/block-entry` (block, before, width, format): a member a step of its values, and of
    /// its gates.
    Entry(EntryBlocks),
    /// `coral/lookup-in-block` (block, width): a position; a table of `block` rows.
    InBlock {
        /// Rows of the table.
        block: usize,
        /// Numbers of a row.
        width: usize,
    },
    /// `coral/lookup-back` (rows, width, back): a position; a table of `rows` rows.
    Back {
        /// Rows of the table.
        rows: usize,
        /// Numbers of a row.
        width: usize,
        /// How many rows before the position's own.
        back: usize,
    },
}

/// **The steps that an entry is made of**: its own block's, and those of the block before where
/// `before` is 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryBlocks {
    /// Steps of a block.
    pub block: usize,
    /// EntryBlocks before its own: 0 or 1.
    pub before: usize,
    /// Numbers of the entry.
    pub width: usize,
}

/// The steps that are read, those of the full window that are there, in order.
pub(crate) struct Steps<'a> {
    /// The values of each.
    pub values: Vec<&'a [f64]>,
    /// Its gates.
    pub gates: Vec<&'a [f64]>,
    /// The place of the first one: how many steps of the full window are missing in front.
    pub first: usize,
}

impl EntryBlocks {
    /// The most steps that an entry reads.
    pub(crate) fn window(&self) -> usize {
        (1 + self.before) * self.block
    }

    /// Numbers of a kept row: one entry's for each block that a step may stand in.
    pub(crate) fn row(&self) -> usize {
        (1 + self.before) * self.width
    }

    /// The column of number `e` in the row of the step at `place`.
    pub(crate) fn column(&self, place: usize, e: usize) -> usize {
        place / self.block * self.width + e
    }

    /// The last steps of `args`, as many as the window has.
    pub(crate) fn steps<'a>(&self, args: &[Members<'a>]) -> Result<Steps<'a>, String> {
        let of = |i: usize| -> Result<Vec<&'a [f64]>, String> {
            let all = &args
                .get(i)
                .ok_or_else(|| format!("there is no operand {i}"))?
                .0;
            match all.iter().find(|m| m.values.len() != self.row()) {
                Some(m) => Err(format!(
                    "operand {i}: a step of {} numbers, the words fix {}",
                    m.values.len(),
                    self.row()
                )),
                None => Ok(all[all.len().saturating_sub(self.window())..]
                    .iter()
                    .map(|m| m.values)
                    .collect()),
            }
        };
        if args.first().map(|m| m.0.len()) != args.get(1).map(|m| m.0.len()) {
            return Err("another number of steps with values than with gates".into());
        }
        let (values, gates) = (of(0)?, of(1)?);
        if values.is_empty() {
            return Err("an entry of no step".into());
        }
        let first = self.window() - values.len();
        Ok(Steps {
            values,
            gates,
            first,
        })
    }

    /// The exact entry of `steps`: each number, how far it may be off here, and `by` times the
    /// sizes of its terms, which the rule gives.
    fn mean(&self, steps: &Steps<'_>, by: f64) -> Value {
        let n = steps.values.len();
        let mut out = Value::of(Vec::new(), Vec::new());
        for e in 0..self.width {
            let at = |of: &[&[f64]], m: usize| of[m][self.column(steps.first + m, e)];
            let gates: Vec<f64> = (0..n).map(|m| at(&steps.gates, m)).collect();
            let (least, most) = gates
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), g| {
                    (a.min(*g), b.max(*g))
                });
            let weights = softmax(&gates);
            let all = total(&weights);
            let terms = |size: &dyn Fn(f64) -> f64| -> f64 {
                let terms: Vec<f64> = (0..n)
                    .map(|m| weights[m] * size(at(&steps.values, m)))
                    .collect();
                total(&terms) / all
            };
            let (value, sizes) = (terms(&|x| x), terms(&f64::abs));
            // A weight is off by the difference under its exponential, one that is no 0 by at most
            // 746 of them, and by the exponential's own unit; the sums by their additions.
            let off = 2.0 * ((most - least).min(746.0) + 4.0) * U + 2.0 * gamma(n + 4);
            let lost = (0..n)
                .map(|m| at(&steps.values, m).abs())
                .fold(1.0, f64::max);
            out.values.push(value);
            out.bounds.push(off * sizes + 4.0 * n as f64 * TINY * lost);
            out.also.push(by * sizes);
        }
        out
    }
}

/// The row of a table of `rows` that a position `p` reads, `back` places before it: the first one
/// before that, and the last one behind the end.
pub(crate) fn row_back(rows: usize, back: usize, p: usize) -> usize {
    p.saturating_sub(back).min(rows - 1)
}

fn read(id: &str, w: &[u64]) -> Result<(BlockEntryOp, Option<Elem>), String> {
    match id {
        "coral/block-entry" => {
            let words = Words::of(w, 4, 1)?;
            let of = EntryBlocks {
                block: words.size(0)?,
                before: words.size(1)?,
                width: words.size(2)?,
            };
            if of.before > 1 || of.width == 0 {
                return Err(format!("{of:?} is no entry"));
            }
            let sizes = of.block.checked_mul(2).zip(of.width.checked_mul(2));
            sizes.ok_or_else(|| format!("{of:?} is too large to count"))?;
            Ok((BlockEntryOp::Entry(of), words.format(3)?))
        }
        "coral/lookup-in-block" => {
            let words = Words::of(w, 2, 2)?;
            let (block, width) = (words.size(0)?, words.size(1)?);
            Ok((BlockEntryOp::InBlock { block, width }, None))
        }
        _ => {
            let words = Words::of(w, 3, 2)?;
            let (rows, width, back) = (words.size(0)?, words.size(1)?, words.size(2)?);
            Ok((BlockEntryOp::Back { rows, width, back }, None))
        }
    }
}

/// The table's rows as the words give them, and the position.
fn table<'a>(
    args: &[Members<'a>],
    rows: usize,
    width: usize,
) -> Result<(usize, &'a [f64]), String> {
    let numbers = rows
        .checked_mul(width)
        .ok_or_else(|| format!("{rows} rows of {width} are too many to count"))?;
    let at = int_at(tensor_of(args, 0, 1)?.values[0])?;
    let at = usize::try_from(at).map_err(|_| format!("the position {at}"))?;
    Ok((at, tensor_of(args, 1, numbers)?.values))
}

impl FamilyOp for BlockEntryOp {
    fn of_words(id: &str, w: &[u64]) -> Option<Result<(BlockEntryOp, Option<Elem>), String>> {
        OPERATORS
            .iter()
            .any(|row| row.entry.id == id)
            .then(|| read(id, w))
    }

    fn id(&self) -> &'static str {
        match self {
            BlockEntryOp::Entry(_) => "coral/block-entry",
            BlockEntryOp::InBlock { .. } => "coral/lookup-in-block",
            BlockEntryOp::Back { .. } => "coral/lookup-back",
        }
    }

    fn row_len(&self) -> usize {
        match self {
            BlockEntryOp::Entry(of) => of.width,
            BlockEntryOp::InBlock { width, .. } | BlockEntryOp::Back { width, .. } => *width,
        }
    }

    fn arity(&self) -> usize {
        2
    }

    fn member(&self, _: usize) -> Option<usize> {
        match self {
            BlockEntryOp::Entry(of) => Some(of.row()),
            BlockEntryOp::InBlock { .. } | BlockEntryOp::Back { .. } => None,
        }
    }

    fn names_a_row(&self, i: usize) -> bool {
        i == 0 && !matches!(self, BlockEntryOp::Entry(_))
    }

    fn value(&self, args: &[Members<'_>]) -> Result<Value, String> {
        let row = |of: &[f64], r: usize, width: usize| dense::lookup(of, &[r as f64], width);
        match *self {
            BlockEntryOp::Entry(of) => Ok(of.mean(&of.steps(args)?, rate(self.id(), Size::Terms))),
            BlockEntryOp::InBlock { block, width } => {
                let (at, of) = table(args, block, width)?;
                row(of, at % block, width)
            }
            BlockEntryOp::Back { rows, width, back } => {
                let (at, of) = table(args, rows, width)?;
                row(of, row_back(rows, back, at), width)
            }
        }
    }

    /// Every step of a full window has the result as its values, and all gates are alike. What a
    /// step has for the block that it does not stand in may be anything.
    fn in_front(&self, result: &[Option<f64>]) -> Option<Vec<PlacedOperand>> {
        let BlockEntryOp::Entry(of) = self else {
            return None;
        };
        let steps = |one: &dyn Fn(usize) -> Option<f64>| -> Vec<Option<f64>> {
            (0..of.window())
                .flat_map(|place| {
                    let mut row = vec![None; of.row()];
                    (0..of.width).for_each(|e| row[of.column(place, e)] = one(e));
                    row
                })
                .collect()
        };
        Some(vec![(0, steps(&|e| result[e])), (1, steps(&|_| Some(0.0)))])
    }

    /// Of each step the numbers for the block that it stands in, of its values as of its gates.
    fn reads(&self, _: usize, n: usize) -> Option<Vec<bool>> {
        let BlockEntryOp::Entry(of) = self else {
            return None;
        };
        // The last step stands at the end of the window.
        let behind = |i: usize| (n - 1 - i) / of.row();
        let read = |i: usize| {
            let place = of.window().checked_sub(1 + behind(i));
            place.is_some_and(|place| i % of.row() / of.width == place / of.block)
        };
        Some((0..n).map(read).collect())
    }
}

#[cfg(test)]
#[path = "entries_tests.rs"]
mod tests;
