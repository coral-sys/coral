//! **A node whose value the text makes for some items alone** ([`ForSome`]): the walk's word for
//! it, and what such a node is (`full_of`).
//!
//! The text has a row for each entry of a list, `which`, and entry `k` says for which item row `k`
//! is. The node is the contract's own value for EVERY item: its operator of what its operands are
//! to every item. No line of the text has that. So the node owes nothing by what it is, and the
//! value that the text does have is held against it row by row
//! (`gathered` in proofs/for_some.rs).
//!
//! **No other note is needed.** The note of the value is that of an operator over so many rows as
//! the list has entries, as of any other value. That its operands are the node's, taken by the
//! list, is what the check of the node asks.
//!
//! A node may be made of lists too, the last rows of each item's request, which the text reads for
//! the named items alone ([`of_lines`]): then the note is one of such a read.
//!
//! A node may join what all chips have of an earlier value of the list ([`joined`]): then the note
//! is one over all chips' parts, and every chip has the node.
//!
//! An operand that is such a node itself has to go by the SAME list: the same value of the module,
//! and not another with equal numbers. So two lists are never taken for one.
//!
//! [`node`] is the check of such a node. [`rows`] is that of the value: whoever reads it for an
//! item goes by that, and by the item's being in the list.
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
use super::last_rows::LastRowsNote;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{exact_rows::*, for_some::where_one_list, rows::*, within_rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::entry::BlockEntry;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    copy::{concat_exact, width_upto, Concat, Slice},
    norm::{rms_norm_exact, RmsNorm},
    places::lemma_by_row_lens,
    rotate::{rotate_pairs_exact, RotatePairs},
};
#[cfg(verus_keep_ghost)]
use coral_op_quant::mx_parts::{MxCodes, MxScales, PartOp};
use vstd::prelude::*;

pub mod joined;
pub mod node;
pub mod of_lines;
pub mod rows;

verus! {

/// A run of the numbers that a read has of each row: a list to each item.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RunOfLines {
    /// The read, as the module's note has it.
    pub read: LastRowsNote,
    /// The first number of the run, and how many.
    pub run: (u64, u64),
}

/// What an operand of such a node is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SomeOperand {
    /// A value with a row for each item, of which the text takes those that the list names.
    Taken(Val),
    /// An array that is the same for all rows.
    Flat(Val),
    /// An earlier node of this kind, by its place in [`super::unit::WhoHasWhat::some`].
    Same(usize),
    /// The last rows of the item's request, which the text reads for the listed items.
    Read(RunOfLines),
    /// What each chip has of an earlier node of this kind, by its place there: chip `p`'s is the
    /// node's operand `p`. It stands for all operands of a join, and alone.
    Parts(usize),
}

/// A value that the text makes for the items of a list, and what it is made of.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ForSome {
    /// The operator.
    pub of: ProvedOperator,
    /// Its words.
    pub words: Vec<u64>,
    /// The list: a whole number for each row of the value, the item that the row is for.
    pub which: Val,
    /// The node's operands, in order.
    pub operands: Vec<SomeOperand>,
    /// The value that the text has: a row for each entry of the list.
    pub value: Val,
    /// The number of the note of that value: this operator, of the operands' rows.
    pub note: usize,
    /// How many items a step has at the most.
    pub items: u64,
    /// How many numbers the node has for an item.
    pub long: u64,
}

/// What names such a value: its place in the walk's list, and the shape that the node has. It has
/// no list of its own, so that a node's place can be copied.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SomeSeen {
    /// Its place in [`super::unit::WhoHasWhat::some`].
    pub by: usize,
    /// How many items a step has at the most.
    pub items: u64,
    /// How many numbers the node has for an item.
    pub long: u64,
}

/// The operators that a node of this kind may be: each has one exact value. Another one is refused
/// by name.
pub(crate) open spec fn may_be_for_some(of: ProvedOperator) -> bool {
    of is Concat || of is RmsNorm || of is Slice || of is BlockEntry || of is RotatePairs
        || of is MxCodes || of is MxScales
}

/// **The operator's own value of these operands, for every item.**
pub(crate) open spec fn exact_of(
    of: ProvedOperator,
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    to: Ty,
) -> HloMeaning {
    match of {
        ProvedOperator::Concat => exact_rows::<Concat>(words, xs, to),
        ProvedOperator::RmsNorm => exact_rows::<RmsNorm>(words, xs, to),
        ProvedOperator::Slice => exact_rows::<Slice>(words, xs, to),
        ProvedOperator::BlockEntry => exact_rows::<ShapedOp<BlockEntry>>(words, xs, to),
        ProvedOperator::RotatePairs => exact_rows::<RotatePairs>(words, xs, to),
        ProvedOperator::MxCodes => exact_within::<PartOp<MxCodes>>(words, xs, to),
        ProvedOperator::MxScales => exact_within::<PartOp<MxScales>>(words, xs, to),
        _ => arbitrary(),
    }
}

/// The value of whose parts on all chips `s` is the join, if it is one: its place.
pub(crate) open spec fn joins_of(s: ForSome) -> Option<usize> {
    if s.operands@.len() == 1 {
        match s.operands@[0] {
            SomeOperand::Parts(j) => Some(j),
            _ => None,
        }
    } else {
        None
    }
}

/// The same, of a value of the walk's.
pub(crate) fn joined_of(s: &ForSome) -> (r: Option<usize>)
    ensures
        r == joins_of(*s),
{
    if s.operands.len() != 1 {
        return None;
    }
    match &s.operands[0] {
        SomeOperand::Parts(j) => Some(*j),
        _ => None,
    }
}

/// The join of what the chips have of `x`, for every item. In a run whose list is not one on all
/// chips it is nothing: there the chips' rows are not of one item.
pub(crate) open spec fn join_of(s: ForSome, f: ModuleValues, x: HloMeaning) -> HloMeaning {
    exact_join::<Concat>(
        attr_words(s.words@),
        f.chips,
        where_one_list(x, (f.m)(s.which)),
        rows_of(s.items, s.long as nat),
    )
}

/// **What such a node is**: its operator's value for every item, of what its operands are to every
/// item. An operand that is such a node is the one of an earlier place.
pub(crate) open spec fn full_of(some: Seq<ForSome>, f: ModuleValues, n: int) -> HloMeaning
    decreases n, 1int,
{
    match joins_of(some[n]) {
        Some(j) => join_of(
            some[n],
            f,
            if 0 <= j < n {
                full_of(some, f, j as int)
            } else {
                arbitrary()
            },
        ),
        None => exact_of(
            some[n].of,
            attr_words(some[n].words@),
            full_before(some, f, n),
            rows_of(some[n].items, some[n].long as nat),
        ),
    }
}

/// The operands of value `n` of the list, as far as they stand before it.
pub(crate) open spec fn full_before(some: Seq<ForSome>, f: ModuleValues, n: int) -> Seq<
    OperandMeaning,
>
    decreases n, 0int,
{
    Seq::new(
        some[n].operands@.len(),
        |a: int|
            match some[n].operands@[a] {
                SomeOperand::Taken(v) => OperandMeaning::Rows((f.m)(v)),
                SomeOperand::Flat(v) => OperandMeaning::Flat((f.m)(v)),
                SomeOperand::Same(j) => if 0 <= j < n {
                    OperandMeaning::Rows(full_of(some, f, j as int))
                } else {
                    arbitrary()
                },
                SomeOperand::Read(r) => run_full(r, f),
                SomeOperand::Parts(_) => arbitrary(),
            },
    )
}

/// What each item reads of such a run.
pub(crate) open spec fn run_full(r: RunOfLines, f: ModuleValues) -> OperandMeaning {
    OperandMeaning::List(
        Element::F32,
        r.read.run_of(f, (r.run.0 as int, r.run.1 as int), Element::F32),
    )
}

/// What operand `x` is to every item.
pub(crate) open spec fn operand_full(
    some: Seq<ForSome>,
    f: ModuleValues,
    x: SomeOperand,
) -> OperandMeaning {
    match x {
        SomeOperand::Taken(v) => OperandMeaning::Rows((f.m)(v)),
        SomeOperand::Flat(v) => OperandMeaning::Flat((f.m)(v)),
        SomeOperand::Same(j) => OperandMeaning::Rows(full_of(some, f, j as int)),
        SomeOperand::Read(r) => run_full(r, f),
        // The join's case has it whole (`join_of`).
        SomeOperand::Parts(_) => arbitrary(),
    }
}

/// The operands of value `n` of the list to every item.
pub(crate) open spec fn all_full(some: Seq<ForSome>, f: ModuleValues, n: int) -> Seq<
    OperandMeaning,
> {
    Seq::new(some[n].operands@.len(), |a: int| operand_full(some, f, some[n].operands@[a]))
}

/// Each operand of value `n` that is such a value stands before it.
pub(crate) open spec fn goes_back(some: Seq<ForSome>, n: int) -> bool {
    forall|a: int|
        0 <= a < some[n].operands@.len() ==> (
        #[trigger] some[n].operands@[a] matches SomeOperand::Same(j) ==> j < n)
}

/// So it is its operator's value of these.
pub(crate) proof fn lemma_full_is(some: Seq<ForSome>, f: ModuleValues, n: int)
    requires
        0 <= n < some.len() && goes_back(some, n) && joins_of(some[n]) is None,
    ensures
        full_of(some, f, n) == exact_of(
            some[n].of,
            attr_words(some[n].words@),
            all_full(some, f, n),
            rows_of(some[n].items, some[n].long as nat),
        ),
{
    let (xs, all) = (full_before(some, f, n), all_full(some, f, n));
    assert(xs =~= all) by {
        assert forall|a: int| 0 <= a < all.len() implies xs[a] == all[a] by {
            assert(some[n].operands@[a] matches SomeOperand::Same(j) ==> j < n);
        }
    }
}

/// It has the type that names it.
pub(crate) proof fn lemma_full_typed(some: Seq<ForSome>, f: ModuleValues, n: int)
    requires
        0 <= n < some.len() && may_be_for_some(some[n].of),
    ensures
        typed_as(full_of(some, f, n), rows_of(some[n].items, some[n].long as nat)),
{
    reveal(typed_as);
}

// ---------------------------------------------------------------- How long such a value is
/// Wherever the operator has a value it is `long` numbers.
pub(crate) open spec fn has_length(of: ProvedOperator, words: Seq<nat>, long: nat) -> bool {
    match of {
        ProvedOperator::Concat => is_long::<Concat>(words, long),
        ProvedOperator::RmsNorm => is_long::<RmsNorm>(words, long),
        ProvedOperator::Slice => is_long::<Slice>(words, long),
        ProvedOperator::BlockEntry => is_long::<ShapedOp<BlockEntry>>(words, long),
        ProvedOperator::RotatePairs => is_long::<RotatePairs>(words, long),
        ProvedOperator::MxCodes => is_long::<PartOp<MxCodes>>(words, long),
        ProvedOperator::MxScales => is_long::<PartOp<MxScales>>(words, long),
        _ => false,
    }
}

/// The lengths by the operators' words.
proof fn lemma_lengths(w: Seq<nat>)
    ensures
        w.len() == 4 ==> is_long::<Slice>(w, w[0] * w[3]),
        w.len() == 5 ==> is_long::<RmsNorm>(w, w[0] * w[1]),
        w.len() >= 1 ==> is_long::<Concat>(w, w[0] * width_upto(w, (w.len() - 1) as nat)),
        w.len() == 4 ==> is_long::<ShapedOp<BlockEntry>>(w, w[2]),
        w.len() == 4 ==> is_long::<RotatePairs>(w, w[0] * (w[1] * w[2])),
        w.len() == 4 ==> is_long::<PartOp<MxCodes>>(w, w[0]),
        w.len() == 4 && w[1] > 0 ==> is_long::<PartOp<MxScales>>(w, w[0] / w[1]),
{
    lemma_shaped_is_long::<BlockEntry>(w);
    lemma_by_row_lens();
    reveal(is_long);
    reveal(rms_norm_exact);
    reveal(concat_exact);
    reveal(rotate_pairs_exact);
}

/// The sum of the widths that the words of `coral/concat` name.
fn widths(words: &[u64]) -> (r: Option<u64>)
    requires
        words@.len() >= 1,
    ensures
        r matches Some(n) ==> n == width_upto(attr_words(words@), (words@.len() - 1) as nat),
{
    let mut width: u64 = 0;
    let mut k: usize = 1;
    while k < words.len()
        invariant
            1 <= k <= words@.len(),
            width == width_upto(attr_words(words@), (k - 1) as nat),
        decreases words@.len() - k,
    {
        width = width.checked_add(words[k])?;
        k += 1;
    }
    Some(width)
}

/// How many numbers an operator of this kind gives by its words; `None` for one that is not of it,
/// or that gives none.
pub(crate) fn long_of(of: ProvedOperator, words: &[u64]) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n > 0 && may_be_for_some(of) && has_length(
            of,
            attr_words(words@),
            n as nat,
        ),
{
    proof {
        lemma_lengths(attr_words(words@));
    }
    let four = words.len() == 4;
    let n = match of {
        ProvedOperator::Slice if four => words[0].checked_mul(words[3])?,
        ProvedOperator::RmsNorm if words.len() == 5 => words[0].checked_mul(words[1])?,
        ProvedOperator::Concat if !words.is_empty() => words[0].checked_mul(widths(words)?)?,
        ProvedOperator::BlockEntry if four => words[2],
        ProvedOperator::RotatePairs if four => {
            words[0].checked_mul(words[1].checked_mul(words[2])?)?
        },
        ProvedOperator::MxCodes if four => words[0],
        ProvedOperator::MxScales if four && words[1] > 0 => words[0] / words[1],
        _ => return None,
    };
    if n > 0 {
        Some(n)
    } else {
        None
    }
}

} // verus!
