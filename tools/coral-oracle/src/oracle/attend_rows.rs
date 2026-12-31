//! **Attention without an order for some of the rows** (`coral/attention-rows`): what one device
//! computes of a picture whose rows are split over several. Each of its rows reads the keys and the
//! values of all, so a row's value is the one that `coral/attention` has for it, and it is made by
//! that operator's own sums ([`attention_items`]).
//!
//! That operator has as many queries as a member has key places. So queries and keys are cut into
//! members of a size that divides both: no sum changes by it, since the key places keep their
//! order.
use super::attention::{attention_items, Attention, AttentionItem, Mask};
use super::family::{rounded, tensor_of, FamilyOp, FamilyOperator, Words};
use super::{Members, Value};
use crate::inputs::attention as inputs;
use crate::judge::stored::Elem;
use crate::mistakes::attend_rows as mistakes;
use crate::policy::WEIGHED;

/// The operator of this family. Its line is the one of `coral/attention`, whose arithmetic a kernel
/// does here too.
pub const OPERATORS: &[FamilyOperator] = &[
    // As the rows of `coral/attention`, which it is of all of them.
    FamilyOperator {
        entry: rounded(
            "coral/attention-rows",
            WEIGHED,
            [
                0xbe, 0x8b, 0x23, 0x43, 0x67, 0xe1, 0x6b, 0x5f, 0xde, 0x83, 0x89, 0xf2, 0x42, 0xea,
                0xed, 0x40, 0x09, 0xcc, 0xcb, 0x36, 0x79, 0xd0, 0x38, 0xe0, 0xdf, 0xe6, 0x87, 0xcc,
                0x9d, 0xd8, 0xcd, 0x91,
            ],
        ),
        ty: "AttendRows",
        beside: "",
        required: mistakes::REQUIRED,
        mistakes: mistakes::MISTAKES,
        more: &[],
        // Two rows over four places, four heads over two key heads.
        words: &[2, 4, 4, 2, 8, 0],
        inputs: inputs::of_some_rows,
        formula: None,
    },
];

/// `coral/attention-rows` (rows, places, heads, kv_heads, dim, format): `rows` rows of queries; the
/// keys; the values, each one or more members of `places` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsOp {
    /// Query rows.
    pub rows: usize,
    /// Key places a member.
    pub places: usize,
    /// Query heads.
    pub heads: usize,
    /// KV heads, a divisor of `heads`.
    pub kv_heads: usize,
    /// The head width.
    pub dim: usize,
}

impl RowsOp {
    /// Its words, and the format of the result.
    pub(crate) fn read(w: &[u64]) -> Result<(RowsOp, Option<Elem>), String> {
        let words = Words::of(w, 6, 5)?;
        let op = RowsOp {
            rows: words.size(0)?,
            places: words.size(1)?,
            heads: words.size(2)?,
            kv_heads: words.size(3)?,
            dim: words.size(4)?,
        };
        if !op.heads.is_multiple_of(op.kv_heads) {
            return Err(format!("{} heads over {} key heads", op.heads, op.kv_heads));
        }
        let row = op
            .heads
            .checked_mul(op.dim)
            .and_then(|row| row.checked_mul(op.rows.max(op.places)));
        row.ok_or_else(|| format!("{op:?} is too large to count"))?;
        Ok((op, words.format(5)?))
    }

    /// `coral/attention` without an order, with `places` rows a member.
    pub(crate) fn whole(&self, places: usize) -> Attention {
        let RowsOp {
            heads,
            kv_heads,
            dim,
            ..
        } = *self;
        Attention {
            places,
            heads,
            kv_heads,
            dim,
            mask: Mask::Full,
            skip: false,
            divisor: dim,
        }
    }

    /// The members of operand `i`, in order: the keys or the values.
    pub(crate) fn members<'a>(
        &self,
        args: &[Members<'a>],
        i: usize,
    ) -> Result<Vec<&'a [f64]>, String> {
        let (Some(of), Some(len)) = (args.get(i), self.member(i)) else {
            return Err(format!("there is no list of members at operand {i}"));
        };
        match of.0.iter().find(|m| m.values.len() != len) {
            Some(m) => Err(format!(
                "operand {i}: a member of {} elements, the words fix {len}",
                m.values.len()
            )),
            None => Ok(of.0.iter().map(|m| m.values).collect()),
        }
    }
}

/// The largest number that divides both.
fn common(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        common(b, a % b)
    }
}

impl FamilyOp for RowsOp {
    fn of_words(id: &str, w: &[u64]) -> Option<Result<(RowsOp, Option<Elem>), String>> {
        (id == OPERATORS[0].entry.id).then(|| RowsOp::read(w))
    }

    fn id(&self) -> &'static str {
        OPERATORS[0].entry.id
    }

    fn row_len(&self) -> usize {
        self.heads * self.dim
    }

    fn arity(&self) -> usize {
        3
    }

    fn member(&self, i: usize) -> Option<usize> {
        (i > 0).then_some(self.places * self.kv_heads * self.dim)
    }

    fn value(&self, args: &[Members<'_>]) -> Result<Value, String> {
        let q = tensor_of(args, 0, self.rows * self.heads * self.dim)?;
        let part = common(self.rows, self.places);
        let whole = self.whole(part);
        let member = part * self.kv_heads * self.dim;
        let (k, v) = (self.members(args, 1)?, self.members(args, 2)?);
        let k: Vec<&[f64]> = k.iter().flat_map(|m| m.chunks(member)).collect();
        let v: Vec<&[f64]> = v.iter().flat_map(|m| m.chunks(member)).collect();
        let items: Vec<AttentionItem<'_>> = q
            .values
            .chunks(part * self.heads * self.dim)
            .map(|q| AttentionItem {
                q,
                k: &k,
                v: &v,
                marks: None,
            })
            .collect();
        let mut out = Value::of(Vec::new(), Vec::new());
        for of in attention_items(&whole, &items).map_err(|(_, why)| why)? {
            out.values.extend(of.values);
            out.bounds.extend(of.bounds);
            out.also.extend(of.also);
            out.summed_exactly += of.summed_exactly;
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "attend_rows_tests.rs"]
mod tests;
