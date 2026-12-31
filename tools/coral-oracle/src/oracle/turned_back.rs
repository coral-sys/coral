//! **The turn of neighbouring pairs taken back** (`coral/unrotate-pairs`), by which DeepSeek-V4
//! asks rows of a block that are kept with the block's own turn: `coral/rotate-pairs` over the
//! heads of one place with each sine negated, and so by the same rule.
use super::family::{rounded, FamilyOp, FamilyOperator, PlacedOperand, Words};
use super::{turn, Members, Term, Value};
use crate::inputs::turns as inputs;
use crate::judge::stored::Elem;
use crate::mistakes::turn as mistakes;
use crate::policy::SUMMED;

/// The operator of this family.
pub const OPERATORS: &[FamilyOperator] = &[FamilyOperator {
    entry: rounded(
        "coral/unrotate-pairs",
        SUMMED,
        [
            0xb6, 0xc1, 0x52, 0x87, 0x17, 0x0b, 0x6d, 0x72, 0x04, 0x78, 0xd6, 0xd6, 0xf8, 0x04,
            0x44, 0x42, 0x9c, 0x7c, 0x2a, 0x9e, 0x17, 0xad, 0xf9, 0x70, 0x8c, 0x5f, 0x28, 0x2c,
            0x3d, 0x14, 0xbc, 0x1b,
        ],
    ),
    ty: "UnrotatePairs",
    beside: "",
    required: mistakes::BACK_REQUIRED,
    mistakes: mistakes::BACK,
    more: &[],
    words: &[2, 8, 0],
    inputs: inputs::back,
    formula: None,
}];

/// `coral/unrotate-pairs` (heads, dim, format): rows of heads; cosines; sines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnedBackOp {
    /// The heads, which all take the same angles.
    pub heads: usize,
    /// Numbers of a head.
    pub dim: usize,
}

impl TurnedBackOp {
    /// The numbers of the heads, the cosines and the sines.
    fn parts<'a>(&self, args: &[Members<'a>]) -> Result<[Term<'a>; 3], String> {
        let half = self.dim / 2;
        let one = |i, len| super::family::tensor_of(args, i, len);
        Ok([one(0, self.heads * self.dim)?, one(1, half)?, one(2, half)?])
    }
}

fn read(w: &[u64]) -> Result<(TurnedBackOp, Option<Elem>), String> {
    let words = Words::of(w, 3, 2)?;
    let op = TurnedBackOp {
        heads: words.size(0)?,
        dim: words.size(1)?,
    };
    if !op.dim.is_multiple_of(2) || op.heads.checked_mul(op.dim).is_none() {
        return Err(format!("{op:?} has no pairs"));
    }
    Ok((op, words.format(2)?))
}

impl FamilyOp for TurnedBackOp {
    fn of_words(id: &str, w: &[u64]) -> Option<Result<(TurnedBackOp, Option<Elem>), String>> {
        (id == OPERATORS[0].entry.id).then(|| read(w))
    }

    fn id(&self) -> &'static str {
        OPERATORS[0].entry.id
    }

    fn row_len(&self) -> usize {
        self.dim
    }

    fn arity(&self) -> usize {
        3
    }

    fn takes_a_bound(&self, _: usize) -> bool {
        true
    }

    fn value(&self, args: &[Members<'_>]) -> Result<Value, String> {
        let [x, cos, sin] = self.parts(args)?;
        let other: Vec<f64> = sin.values.iter().map(|s| -s).collect();
        let other = Term {
            values: &other,
            ..sin
        };
        turn::pairs(&x, &cos, &other, 1, self.dim)
    }

    fn carried(
        &self,
        args: &[Members<'_>],
        _: &Value,
        moved: &[Option<&[f64]>],
    ) -> Result<Vec<f64>, String> {
        let of = self.parts(args)?.map(|t| t.values);
        Ok(turn::pairs_moved(of, moved, 1, self.dim))
    }

    fn in_front(&self, result: &[Option<f64>]) -> Option<Vec<PlacedOperand>> {
        Some(vec![(0, result.to_vec())])
    }
}

#[cfg(test)]
#[path = "turned_back_tests.rs"]
mod tests;
