//! **A name that a server's list of operators has not, no row of its table has.** The plan's
//! verifier takes a table only if each row's name is in the server's list (`op_specs_ok`). So what
//! the check asks of the rows of a known operator (`rows_are`) is true, for want of a row, where
//! the list has not its name (`lemma_not_held`). Llama's list has no operator of DeepSeek-V4's.
//!
//! **That a list has not a name** is shown by going through the list once, with a mark of each name
//! that tells them apart (`name_mark`): its length, the first letter behind `coral/` and the last
//! but one. **Two names with one mark never pass for a list without the name**: the list then does
//! not lack that mark, so the lemma's condition fails and Verus refuses the proof that uses it, at
//! that line. Then the mark needs another letter. For another operator that the dense list has not,
//! one line in `others_are` and one in `lemma_no_dense_row_is_another` are enough.
#[cfg(verus_keep_ghost)]
use crate::proofs::operators::{others_are, rows_are};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{GraphData, RegisteredSpec};
use coral_graph_ir::plugin::list::{Cons, IdList, Named};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::{
    op::{OpList, OpSpec},
    specs::{op_spec_ok, op_specs_ok},
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    operators::DenseOperators,
    routed::{RoutedChoice, RoutedWeights},
};
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    mx::QuantMx,
    experts_and_product::ExpertsAndProduct,
    mx_parts::{MxCodes, MxScales, PartOp},
};
#[cfg(verus_keep_ghost)]
use coral_op_hyper_connections::mixing::{HyperIn, HyperLast, HyperOut, HyperWeights};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::{cut_gated_silu::CutGatedSilu, rms_scale::RmsScale, shaped::ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::{
    attend::{AttendBlocks, GroupedMatmul, UnrotatePairs},
    entry::{BlockEntry, LookupBack, LookupInBlock},
    taken::AttendTakenBlocks,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::OperatorSemantics;
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_by_scores::{BlockScores, ChoiceByScores, EntriesOfPart};
use vstd::prelude::*;

verus! {

/// The length of a name, its first letter behind `coral/`, and its last letter but one.
// verus-lint: allow(no-new-open-spec): the words of a condition, which a caller has to see
pub open spec fn name_mark(id: Seq<char>) -> (nat, char, char) {
    (id.len(), id[6], id[id.len() - 2])
}

/// A list of names, by their marks.
pub trait Marked: IdList {
    /// No entry's name has this mark.
    spec fn lacks(mark: (nat, char, char)) -> bool;

    /// So it has no name of that mark.
    proof fn lemma_lacks(id: Seq<char>)
        requires
            Self::lacks(name_mark(id)),
        ensures
            Self::index_of(id) == Self::len(),
    ;
}

impl Marked for () {
    open spec fn lacks(mark: (nat, char, char)) -> bool {
        true
    }

    proof fn lemma_lacks(id: Seq<char>) {
    }
}

impl<A: Named, T: Marked> Marked for Cons<A, T> {
    open spec fn lacks(mark: (nat, char, char)) -> bool {
        name_mark(A::id()) != mark && T::lacks(mark)
    }

    proof fn lemma_lacks(id: Seq<char>) {
        T::lemma_lacks(id);
    }
}

/// **Where the server's list has not `A`'s name, each row with that name is `A`**: there is none.
pub proof fn lemma_not_held<O: OpList + Marked, A: OpSpec>(
    p: OperatorSemantics,
    ops: Seq<RegisteredSpec>,
    g: GraphData,
)
    requires
        op_specs_ok::<O>(ops, g) && O::lacks(name_mark(A::id())),
    ensures
        rows_are::<A>(p, ops),
        forall|n: int| 0 <= n < ops.len() ==> (#[trigger] ops[n]).id@ != A::id(),
{
    reveal(op_specs_ok);
    reveal(rows_are);
    O::lemma_lacks(A::id());
    assert forall|n: int| 0 <= n < ops.len() implies (#[trigger] ops[n]).id@ != A::id() by {
        assert(op_spec_ok::<O>(ops, g, n));
    }
}

// ---------------------------------------------------------------- The dense operators
/// The dense list has no name with a mark that is none of its names'.
proof fn lemma_dense_lacks(mark: (nat, char, char))
    requires
        mark != (12, 'm', 'u'),
        mark != (9, 'a', 'd'),
        mark != (11, 's', 'c'),
        mark != (12, 'c', 'a'),
        mark != (12, 'r', 't'),
        mark != (16, 'g', 'l'),
        mark != (15, 'a', 'o'),
        mark != (12, 'l', 'u'),
        mark != (14, 'r', 'r'),
        mark != (12, 's', 'l'),
        mark != (11, 'i', 'u'),
        mark != (12, 'w', 'h'),
        mark != (18, 'r', 'c'),
        mark != (14, 'r', 'o'),
        mark != (14, 'r', 'i'),
        mark != (23, 'r', 'n'),
        mark != (21, 'g', 'n'),
        mark != (22, 'a', 'e'),
        mark != (11, 's', 'l'),
        mark != (23, 'm', 'n'),
        mark != (18, 'r', 'r'),
        mark != (14, 't', 'o'),
        mark != (14, 't', 'i'),
        mark != (19, 'e', 'c'),
        mark != (20, 'e', 't'),
        mark != (20, 'e', 'c'),
        mark != (16, 'e', 'u'),
        mark != (15, 'c', 'e'),
        mark != (16, 'c', 'f'),
        mark != (17, 'g', 't'),
        mark != (22, 'g', 'a'),
        mark != (19, 'g', 'i'),
        mark != (15, 'f', 'r'),
        mark != (19, 's', 'c'),
        mark != (20, 's', 'a'),
        mark != (12, 'a', 'n'),
        mark != (15, 's', 'e'),
        mark != (16, 'l', 'r'),
        mark != (15, 'g', 'n'),
        mark != (15, 'm', 'w'),
        mark != (25, 'l', 'r'),
        mark != (19, 'f', 's'),
        mark != (20, 'a', 'w'),
        mark != (17, 'l', 'w'),
    ensures
        DenseOperators::lacks(mark),
{
    reveal_strlit("coral/matmul");
    reveal_strlit("coral/add");
    reveal_strlit("coral/slice");
    reveal_strlit("coral/concat");
    reveal_strlit("coral/rotate");
    reveal_strlit("coral/gated-silu");
    reveal_strlit("coral/attention");
    reveal_strlit("coral/lookup");
    reveal_strlit("coral/rms-norm");
    reveal_strlit("coral/sample");
    reveal_strlit("coral/input");
    reveal_strlit("coral/weight");
    reveal_strlit("coral/repeat-slice");
    reveal_strlit("coral/rope-cos");
    reveal_strlit("coral/rope-sin");
    reveal_strlit("coral/rms-norm-plus-one");
    reveal_strlit("coral/gated-gelu-tanh");
    reveal_strlit("coral/attention-scaled");
    reveal_strlit("coral/scale");
    reveal_strlit("coral/mla-attend-latent");
    reveal_strlit("coral/rotate-pairs");
    reveal_strlit("coral/turn-cos");
    reveal_strlit("coral/turn-sin");
    reveal_strlit("coral/expert-choice");
    reveal_strlit("coral/expert-weights");
    reveal_strlit("coral/expert-product");
    reveal_strlit("coral/expert-sum");
    reveal_strlit("coral/conv-step");
    reveal_strlit("coral/conv-shift");
    reveal_strlit("coral/gated-delta");
    reveal_strlit("coral/gated-delta-read");
    reveal_strlit("coral/gated-sigmoid");
    reveal_strlit("coral/feed-word");
    reveal_strlit("coral/section-slice");
    reveal_strlit("coral/section-concat");
    reveal_strlit("coral/affine");
    reveal_strlit("coral/swap-axes");
    reveal_strlit("coral/layer-norm");
    reveal_strlit("coral/gelu-tanh");
    reveal_strlit("coral/mean-rows");
    reveal_strlit("coral/lookup-or-auxiliary");
    reveal_strlit("coral/first-largest");
    reveal_strlit("coral/attention-rows");
    reveal_strlit("coral/lookup-rows");
    coral_op_dense::sample::lemma_sample_id();
    coral_op_dense::first_largest::lemma_first_largest_id();
}

/// **No row of a table over the dense list is one of the known operators that the list has not.**
pub proof fn lemma_no_dense_row_is_another(
    p: OperatorSemantics,
    ops: Seq<RegisteredSpec>,
    g: GraphData,
)
    requires
        op_specs_ok::<DenseOperators>(ops, g),
    ensures
        others_are(p, ops),
{
    reveal(others_are);
    reveal_strlit("coral/cut-gated-silu");
    lemma_dense_lacks(name_mark("coral/cut-gated-silu"@));
    lemma_not_held::<DenseOperators, ShapedOp<CutGatedSilu>>(p, ops, g);
    reveal_strlit("coral/grouped-matmul");
    lemma_dense_lacks(name_mark("coral/grouped-matmul"@));
    lemma_not_held::<DenseOperators, ShapedOp<GroupedMatmul>>(p, ops, g);
    reveal_strlit("coral/rms-scale");
    lemma_dense_lacks(name_mark("coral/rms-scale"@));
    lemma_not_held::<DenseOperators, ShapedOp<RmsScale>>(p, ops, g);
    reveal_strlit("coral/routed-choice");
    lemma_dense_lacks(name_mark("coral/routed-choice"@));
    lemma_not_held::<DenseOperators, RoutedChoice>(p, ops, g);
    reveal_strlit("coral/routed-weights");
    lemma_dense_lacks(name_mark("coral/routed-weights"@));
    lemma_not_held::<DenseOperators, RoutedWeights>(p, ops, g);
    reveal_strlit("coral/unrotate-pairs");
    lemma_dense_lacks(name_mark("coral/unrotate-pairs"@));
    lemma_not_held::<DenseOperators, ShapedOp<UnrotatePairs>>(p, ops, g);
    reveal_strlit("coral/block-entry");
    lemma_dense_lacks(name_mark("coral/block-entry"@));
    lemma_not_held::<DenseOperators, ShapedOp<BlockEntry>>(p, ops, g);
    reveal_strlit("coral/attend-blocks");
    lemma_dense_lacks(name_mark("coral/attend-blocks"@));
    lemma_not_held::<DenseOperators, ShapedOp<AttendBlocks>>(p, ops, g);
    reveal_strlit("coral/attend-taken-blocks");
    lemma_dense_lacks(name_mark("coral/attend-taken-blocks"@));
    lemma_not_held::<DenseOperators, ShapedOp<AttendTakenBlocks>>(p, ops, g);
    reveal_strlit("coral/lookup-back");
    lemma_dense_lacks(name_mark("coral/lookup-back"@));
    lemma_not_held::<DenseOperators, ShapedOp<LookupBack>>(p, ops, g);
    reveal_strlit("coral/lookup-in-block");
    lemma_dense_lacks(name_mark("coral/lookup-in-block"@));
    lemma_not_held::<DenseOperators, ShapedOp<LookupInBlock>>(p, ops, g);
    reveal_strlit("coral/block-scores");
    lemma_dense_lacks(name_mark("coral/block-scores"@));
    lemma_not_held::<DenseOperators, BlockScores>(p, ops, g);
    reveal_strlit("coral/entries-of-part");
    lemma_dense_lacks(name_mark("coral/entries-of-part"@));
    lemma_not_held::<DenseOperators, EntriesOfPart>(p, ops, g);
    reveal_strlit("coral/choice-by-scores");
    lemma_dense_lacks(name_mark("coral/choice-by-scores"@));
    lemma_not_held::<DenseOperators, ChoiceByScores>(p, ops, g);
    reveal_strlit("coral/quant-mx");
    lemma_dense_lacks(name_mark("coral/quant-mx"@));
    lemma_not_held::<DenseOperators, QuantMx>(p, ops, g);
    reveal_strlit("coral/rounded-experts-and-product");
    lemma_dense_lacks(name_mark("coral/rounded-experts-and-product"@));
    lemma_not_held::<DenseOperators, ExpertsAndProduct>(p, ops, g);
    reveal_strlit("coral/mx-codes");
    lemma_dense_lacks(name_mark("coral/mx-codes"@));
    lemma_not_held::<DenseOperators, PartOp<MxCodes>>(p, ops, g);
    reveal_strlit("coral/mx-scales");
    lemma_dense_lacks(name_mark("coral/mx-scales"@));
    lemma_not_held::<DenseOperators, PartOp<MxScales>>(p, ops, g);
    reveal_strlit("coral/hyper-in");
    lemma_dense_lacks(name_mark("coral/hyper-in"@));
    lemma_not_held::<DenseOperators, ShapedOp<HyperIn>>(p, ops, g);
    reveal_strlit("coral/hyper-last");
    lemma_dense_lacks(name_mark("coral/hyper-last"@));
    lemma_not_held::<DenseOperators, ShapedOp<HyperLast>>(p, ops, g);
    reveal_strlit("coral/hyper-out");
    lemma_dense_lacks(name_mark("coral/hyper-out"@));
    lemma_not_held::<DenseOperators, ShapedOp<HyperOut>>(p, ops, g);
    reveal_strlit("coral/hyper-weights");
    lemma_dense_lacks(name_mark("coral/hyper-weights"@));
    lemma_not_held::<DenseOperators, ShapedOp<HyperWeights>>(p, ops, g);
}

} // verus!
