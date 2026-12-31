//! **The best entries of a long text out of what several devices found, each in its part**
//! (`coral/choice-of-parts`): DeepSeek-V4 looks its text through on four devices, and each tells
//! its best entries with their scores. The choice has one answer, also among equal scores, so every
//! device makes the same one and nothing else is accepted.
use super::family::{tensor_of, FamilyOp, FamilyOperator, Words};
use super::{int_at, Members, Value};
use crate::inputs::joint_choice as inputs;
use crate::judge::ops::{OpEntry, OpRule};
use crate::judge::stored::Elem;
use crate::mistakes::joint_choice as mistakes;
use coral_operator_values::math::choice_of_parts;

/// The operator of this family.
pub const OPERATORS: &[FamilyOperator] = &[FamilyOperator {
    entry: OpEntry {
        id: "coral/choice-of-parts",
        rule: OpRule::Exact,
        digest: Some([
            0x4a, 0x55, 0xf8, 0x68, 0xd5, 0xb7, 0xe0, 0x34, 0x01, 0x8b, 0x8b, 0x44, 0x39, 0xf1,
            0xfb, 0xbc, 0xb2, 0x5e, 0xb2, 0xdd, 0xb3, 0xb9, 0xa7, 0x51, 0x7b, 0x01, 0xe9, 0x97,
            0xbb, 0x2e, 0x8e, 0xf1,
        ]),
    },
    ty: "ChoiceOfParts",
    beside: "",
    required: mistakes::REQUIRED,
    mistakes: mistakes::MISTAKES,
    more: &[],
    words: &[3, 4],
    inputs: inputs::rows,
    formula: None,
}];

/// `coral/choice-of-parts` (parts, chosen): of each part `chosen` numbers, -1 for each that is not
/// there, and then their scores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointChoiceOp {
    /// How many parts tell their best.
    pub parts: usize,
    /// How many each tells, and how many are chosen.
    pub chosen: usize,
}

impl JointChoiceOp {
    /// What each part tells.
    pub(crate) fn told<'a>(&self, args: &[Members<'a>]) -> Result<Vec<&'a [f64]>, String> {
        (0..self.parts)
            .map(|i| tensor_of(args, i, 2 * self.chosen).map(|t| t.values))
            .collect()
    }
}

pub(crate) fn read(w: &[u64]) -> Result<JointChoiceOp, String> {
    let words = Words::of(w, 2, 2)?;
    let op = JointChoiceOp {
        parts: words.size(0)?,
        chosen: words.size(1)?,
    };
    let numbers = op
        .chosen
        .checked_mul(2)
        .and_then(|n| n.checked_mul(op.parts));
    numbers.ok_or_else(|| format!("{op:?} is too large to count"))?;
    Ok(op)
}

impl FamilyOp for JointChoiceOp {
    fn of_words(id: &str, w: &[u64]) -> Option<Result<(JointChoiceOp, Option<Elem>), String>> {
        (id == OPERATORS[0].entry.id).then(|| read(w).map(|op| (op, None)))
    }

    fn id(&self) -> &'static str {
        OPERATORS[0].entry.id
    }

    fn row_len(&self) -> usize {
        self.chosen
    }

    fn arity(&self) -> usize {
        self.parts
    }

    fn value(&self, args: &[Members<'_>]) -> Result<Value, String> {
        let told = self.told(args)?;
        for part in &told {
            let (ids, scores) = part.split_at(self.chosen);
            ids.iter().try_for_each(|id| int_at(*id).map(|_| ()))?;
            if let Some(s) = scores.iter().find(|s| !s.is_finite()) {
                return Err(format!("the score {s}"));
            }
        }
        Ok(Value::exact(choice_of_parts(&told, self.chosen)))
    }
}

#[cfg(test)]
#[path = "joint_choice_tests.rs"]
mod tests;
