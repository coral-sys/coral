//! **Operators in families**: an operator that came after the tested contracts got their lines has
//! one row ([`FamilyOperator`]) and one kind of [`FamilyOp`], both in the family's own file, and
//! stands in no shared table. Everything that is asked of it by id finds the row here: its rule and
//! pinned meaning, the mistakes that a kernel has to refuse and their wrong functions, its inputs;
//! its value, the mistakes and most rows of numbers come from its formula where it has one
//! (`by_formula`). Everything that is asked of it by words goes through [`FamilyOp`].
//!
//! **Its rule and its mistakes are in the text of a contract that has it, and of no other**
//! ([`crate::policy::text_of`], [`crate::policy::unit_text`]). The table that every tested line
//! names stays as it is, so a new operator makes no line an older one.
use super::{
    attend_rows, entries, hyper, joint_choice, kept_rows, mixing, mx, rounded_experts, routed,
    turned_back, Members, Value,
};
use crate::inputs::Make;
use crate::judge::ops::{OpEntry, OpRule};
use crate::judge::relation::{OutMatch, ToleranceClass};
use crate::judge::stored::Elem;
use crate::mistakes::Mistake;
use crate::policy::mistakes::Required;
use crate::places::Formula;
use crate::policy::PolicyRule;

/// **All that is asked of an operator by its id.**
#[derive(Clone, Copy, Debug)]
pub struct FamilyOperator {
    /// Its id, how its results are judged, and the digest of its meaning.
    pub entry: OpEntry,
    /// The type by which `cargo coral meanings` names it.
    pub ty: &'static str,
    /// What its rule adds beside units and shares where no [`PolicyRule`] says it, for the end of
    /// its line; empty for most.
    pub beside: &'static str,
    /// The mistakes that a kernel has to refuse, by name; the first one for every contract.
    pub required: &'static [Required],
    /// The wrong function of each of them.
    pub mistakes: &'static [Mistake],
    /// More of them, which a test of the inputs asks and no contract is asked.
    pub more: &'static [Mistake],
    /// Small words at which every mistake of the list is one, for tests.
    pub words: &'static [u64],
    /// Its rows of numbers.
    pub inputs: Make,
    /// The formula that its value, its mistakes and most of its rows come from, where it has one.
    pub(crate) formula: Option<&'static Formula>,
}

/// An operator whose results are judged by the line `rule`, each row at its own size.
pub const fn rounded(id: &'static str, rule: PolicyRule, digest: [u8; 32]) -> OpEntry {
    let rule = OpRule::Within {
        class: ToleranceClass(rule),
        matching: OutMatch::Approximate,
    };
    OpEntry {
        id,
        rule,
        digest: Some(digest),
    }
}

/// **The families**, each a list in its own file.
pub const FAMILIES: &[&[FamilyOperator]] = &[
    hyper::OPERATORS,
    attend_rows::OPERATORS,
    rounded_experts::OPERATORS,
    routed::OPERATORS,
    // Its words are read with the quantizer's (`Op::from_attributes`).
    mx::OPERATORS,
    kept_rows::OPERATORS,
    entries::OPERATORS,
    mixing::OPERATORS,
    turned_back::OPERATORS,
    joint_choice::OPERATORS,
];

/// Every operator of a family.
pub fn operators() -> impl Iterator<Item = &'static FamilyOperator> + Clone {
    FAMILIES.iter().flat_map(|of| of.iter())
}

/// The row of an operator with a formula, from which its value, its mistakes and its rows of
/// numbers come (`places`); `inputs` makes those that stand behind the found ones.
pub(crate) const fn by_formula(
    entry: OpEntry,
    ty: &'static str,
    words: &'static [u64],
    formula: &'static Formula,
    inputs: Make,
) -> FamilyOperator {
    FamilyOperator {
        entry,
        ty,
        beside: "",
        required: &[],
        mistakes: &[],
        more: &[],
        words,
        inputs,
        formula: Some(formula),
    }
}

/// The row of operator `id`, if a family has it.
#[must_use]
pub fn operator(id: &str) -> Option<&'static FamilyOperator> {
    operators().find(|row| row.entry.id == id)
}

/// The place of an operand, and its numbers, `None` for one that may be any.
pub type PlacedOperand = (usize, Vec<Option<f64>>);

/// **All that is asked of an operator by its words.** What has a body here is what most operators
/// say.
pub trait FamilyOp: Sized {
    /// The operator `id` with the words `w`, and the format that they name; `None` where the family
    /// has no such operator.
    fn of_words(id: &str, w: &[u64]) -> Option<Result<(Self, Option<Elem>), String>>;

    /// Its id.
    fn id(&self) -> &'static str;

    /// Elements of a row of its result, whose largest number a rule's share is of.
    fn row_len(&self) -> usize;

    /// How many operands it reads.
    fn arity(&self) -> usize;

    /// **Its exact value.** The operands are as many as [`FamilyOp::arity`] says; their lengths are
    /// asked here. What its rule adds beside units and row is in the value ([`Value::also`]).
    ///
    /// # Errors
    /// Operands that do not fit the words.
    fn value(&self, args: &[Members<'_>]) -> Result<Value, String>;

    /// How many numbers a member of operand `i` has, where that is a list of members, as the keys
    /// of an attention; `None` for one tensor.
    fn member(&self, _i: usize) -> Option<usize> {
        None
    }

    /// Whether operand `i` says which row of a table is read: a whole number, of which a kernel
    /// moves nothing.
    fn names_a_row(&self, _i: usize) -> bool {
        false
    }

    /// Whether operand `i` may be known within a bound: the result of an earlier step.
    fn takes_a_bound(&self, _i: usize) -> bool {
        false
    }

    /// **How far each number of the result `value` moves where the operands move by `moved`**, a
    /// list an operand and none for one that is seen.
    ///
    /// # Errors
    /// An operand moves that the operator has no word for.
    fn carried(
        &self,
        _args: &[Members<'_>],
        value: &Value,
        moved: &[Option<&[f64]>],
    ) -> Result<Vec<f64>, String> {
        unmoved(value, moved)
    }

    /// Whether it chooses experts: then its rule is a choice's, and [`FamilyOp::chooses`] judges
    /// it.
    fn is_choice(&self) -> bool {
        false
    }

    /// **Whether a row with these operands may take the experts `ids`.**
    ///
    /// # Errors
    /// Why not, and operands that do not fit the words.
    fn chooses(&self, _args: &[Members<'_>], _ids: &[f64]) -> Result<(), String> {
        Err(format!("{} chooses no expert", self.id()))
    }

    /// **Whether a kernel may give the numbers `got` for one row with these operands**, for an
    /// operator whose rule is a choice and that chooses no expert.
    ///
    /// # Errors
    /// Why not, and operands that do not fit the words.
    fn accepts(&self, _args: &[Members<'_>], _got: &[f64]) -> Result<(), String> {
        Err(format!(
            "{} says nothing of what a kernel may give",
            self.id()
        ))
    }

    /// **Operands under which the result is like `result`**, in another size, turned or rounded:
    /// each by its place, with its numbers, `None` for one that may be any; the operands that are
    /// not named may hold anything. So a row that a later step should read comes in through these.
    /// `None`: no such operands are known.
    fn in_front(&self, _result: &[Option<f64>]) -> Option<Vec<PlacedOperand>> {
        None
    }

    /// **Which of the `n` numbers of operand `i` it reads**, where it leaves some alone; `None`:
    /// all.
    fn reads(&self, _i: usize, _n: usize) -> Option<Vec<bool>> {
        None
    }
}

/// No operand moves, so the result does not.
///
/// # Errors
/// An operand that moves.
pub(crate) fn unmoved(value: &Value, moved: &[Option<&[f64]>]) -> Result<Vec<f64>, String> {
    match moved.iter().position(Option::is_some) {
        Some(i) => Err(format!(
            "operand {i} is a hidden step, and there is no word for how the result moves with it"
        )),
        None => Ok(vec![0.0; value.values.len()]),
    }
}

/// **An operator of one of the families.**
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OpFamily {
    /// The copies of the hidden row.
    Hyper(hyper::HyperOp),
    /// Attention of some rows.
    Rows(attend_rows::RowsOp),
    /// DeepSeek-V4's experts.
    Experts(rounded_experts::ExpertsOp),
    /// DeepSeek-V4's router and its cut gate.
    Router(routed::RoutedOp),
    /// What DeepSeek-V4 keeps of a row.
    Kept(kept_rows::KeptOp),
    /// Its entries of blocks of tokens.
    Entries(entries::BlockEntryOp),
    /// The weights of its copies.
    Mixing(mixing::MixingOp),
    /// A turn taken back.
    TurnedBack(turned_back::TurnedBackOp),
    /// A choice out of what several parts found.
    JointChoice(joint_choice::JointChoiceOp),
}

/// The same question to whichever family it is.
macro_rules! ask {
    ($of:expr, $op:ident => $answer:expr) => {
        match $of {
            OpFamily::Hyper($op) => $answer,
            OpFamily::Rows($op) => $answer,
            OpFamily::Experts($op) => $answer,
            OpFamily::Router($op) => $answer,
            OpFamily::Kept($op) => $answer,
            OpFamily::Entries($op) => $answer,
            OpFamily::Mixing($op) => $answer,
            OpFamily::TurnedBack($op) => $answer,
            OpFamily::JointChoice($op) => $answer,
        }
    };
}

/// `of` as an operator of `family`, where that has it.
fn in_family<F: FamilyOp>(
    family: fn(F) -> OpFamily,
    id: &str,
    w: &[u64],
) -> Option<Result<(OpFamily, Option<Elem>), String>> {
    let of = F::of_words(id, w)?;
    Some(
        of.map(|(op, format)| (family(op), format))
            .map_err(|why| format!("{id}: {why}")),
    )
}

impl FamilyOp for OpFamily {
    fn of_words(id: &str, w: &[u64]) -> Option<Result<(OpFamily, Option<Elem>), String>> {
        // An operator that stands in no list of FAMILIES is none.
        operator(id)?;
        in_family(OpFamily::Hyper, id, w)
            .or_else(|| in_family(OpFamily::Rows, id, w))
            .or_else(|| in_family(OpFamily::Experts, id, w))
            .or_else(|| in_family(OpFamily::Router, id, w))
            .or_else(|| in_family(OpFamily::Kept, id, w))
            .or_else(|| in_family(OpFamily::Entries, id, w))
            .or_else(|| in_family(OpFamily::Mixing, id, w))
            .or_else(|| in_family(OpFamily::TurnedBack, id, w))
            .or_else(|| in_family(OpFamily::JointChoice, id, w))
    }

    fn id(&self) -> &'static str {
        ask!(self, op => op.id())
    }

    fn row_len(&self) -> usize {
        ask!(self, op => op.row_len())
    }

    fn arity(&self) -> usize {
        ask!(self, op => op.arity())
    }

    fn value(&self, args: &[Members<'_>]) -> Result<Value, String> {
        ask!(self, op => op.value(args))
    }

    fn member(&self, i: usize) -> Option<usize> {
        ask!(self, op => op.member(i))
    }

    fn names_a_row(&self, i: usize) -> bool {
        ask!(self, op => op.names_a_row(i))
    }

    fn takes_a_bound(&self, i: usize) -> bool {
        ask!(self, op => op.takes_a_bound(i))
    }

    fn carried(
        &self,
        args: &[Members<'_>],
        value: &Value,
        moved: &[Option<&[f64]>],
    ) -> Result<Vec<f64>, String> {
        ask!(self, op => op.carried(args, value, moved))
    }

    fn is_choice(&self) -> bool {
        ask!(self, op => op.is_choice())
    }

    fn accepts(&self, args: &[Members<'_>], got: &[f64]) -> Result<(), String> {
        ask!(self, op => op.accepts(args, got))
    }

    fn chooses(&self, args: &[Members<'_>], ids: &[f64]) -> Result<(), String> {
        ask!(self, op => op.chooses(args, ids))
    }

    fn in_front(&self, result: &[Option<f64>]) -> Option<Vec<PlacedOperand>> {
        ask!(self, op => op.in_front(result))
    }

    fn reads(&self, i: usize, n: usize) -> Option<Vec<bool>> {
        ask!(self, op => op.reads(i, n))
    }
}

/// **An operator's words**, read with a refusal that names the word.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Words<'a>(&'a [u64]);

impl<'a> Words<'a> {
    /// `w`, which has to be `count` words, each of the first `sizes` at least 1.
    ///
    /// # Errors
    /// Another number of words, or a size of 0.
    pub(crate) fn of(w: &'a [u64], count: usize, sizes: usize) -> Result<Words<'a>, String> {
        if w.len() != count {
            return Err(format!("{} words, the op takes {count}", w.len()));
        }
        match w.iter().take(sizes).position(|x| *x == 0) {
            Some(i) => Err(format!("size word {i} is 0")),
            None => Ok(Words(w)),
        }
    }

    /// Word `i` as a size.
    ///
    /// # Errors
    /// One that this host cannot count.
    pub(crate) fn size(self, i: usize) -> Result<usize, String> {
        usize::try_from(self.0[i]).map_err(|_| format!("word {i} is {}", self.0[i]))
    }

    /// Word `i` as the format of the result.
    ///
    /// # Errors
    /// A word that names none.
    pub(crate) fn format(self, i: usize) -> Result<Option<Elem>, String> {
        super::format_of(self.0[i])
            .map(Some)
            .ok_or_else(|| format!("format word {}", self.0[i]))
    }
}

/// The one tensor of operand `i`, which has to have `len` numbers.
///
/// # Errors
/// Another number of them.
pub(crate) fn tensor_of<'a>(
    args: &[Members<'a>],
    i: usize,
    len: usize,
) -> Result<super::Term<'a>, String> {
    match args.get(i).map(|m| &m.0[..]) {
        Some([one]) if one.values.len() == len => Ok(*one),
        Some([one]) => Err(format!(
            "operand {i}: {} elements, the words fix {len}",
            one.values.len()
        )),
        Some(m) => Err(format!(
            "operand {i}: {} members, the op reads one tensor",
            m.len()
        )),
        None => Err(format!("there is no operand {i}")),
    }
}

#[cfg(test)]
#[path = "family_tests.rs"]
mod tests;
