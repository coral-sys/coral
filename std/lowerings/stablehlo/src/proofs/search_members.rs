//! **The members of the search's two lists are as long as the operator's words say**
//! (`lemma_members_fit`), wherever the operator has a value: an entry's codes are a line of the
//! words' width, and its scale is one number. It stands alone, with each step a fact of its own, so
//! that nothing around it changes what its proof finds.
#[cfg(verus_keep_ghost)]
use super::rows::{list_of, TensorNumbers};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    choice::block_choice_fits,
    choice_by_scores::{as_choice, block_scores_exact, BlockScores},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_div_by_self;
use vstd::prelude::*;

verus! {

/// Member `e` of a list of tensors has that length.
spec fn is_long(ins: Seq<Tensor>, e: int, long: int) -> bool {
    ins[e].len() == long
}

/// What the operator asks of its two lists.
proof fn lemma_asked_lengths(words: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        BlockScores::exact(words, ins) is Some,
    ensures
        ins.len() == 4 && ins[2].len() == ins[3].len(),
        forall|e: int| 0 <= e < ins[2].len() ==> #[trigger] is_long(ins[2], e, words[1] as int),
        forall|e: int|
            0 <= e < ins[3].len() ==> #[trigger] is_long(
                ins[3],
                e,
                words[1] as int / words[3] as int,
            ),
{
    let w = as_choice(words);
    assert(block_choice_fits(w, ins)) by {
        reveal(block_scores_exact);
    }
    assert(w[1] == words[1] && w[4] == words[3]);
    reveal(block_choice_fits);
    assert forall|e: int| 0 <= e < ins[2].len() implies #[trigger] is_long(
        ins[2],
        e,
        words[1] as int,
    ) by {
        assert(ins[2][e].len() == w[1]);
    }
    assert forall|e: int| 0 <= e < ins[3].len() implies #[trigger] is_long(
        ins[3],
        e,
        words[1] as int / words[3] as int,
    ) by {
        assert(ins[3][e].len() == w[1] as int / w[4] as int);
    }
}

/// A list's tensors are as many and as long as its members.
proof fn lemma_list_lengths(l: Seq<TensorNumbers>)
    ensures
        list_of(l).len() == l.len(),
        forall|e: int| 0 <= e < l.len() ==> #[trigger] is_long(list_of(l), e, l[e].len() as int),
{
    reveal(list_of);
    assert forall|e: int| 0 <= e < l.len() implies #[trigger] is_long(
        list_of(l),
        e,
        l[e].len() as int,
    ) by {
        assert(list_of(l)[e].len() == l[e].len());
    }
}

/// **Each member has its length**, if the operator has a value for the two lists.
pub(crate) proof fn lemma_member_lengths(
    words: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
    (codes, scales): (Seq<TensorNumbers>, Seq<TensorNumbers>),
)
    requires
        BlockScores::exact(words, ins) is Some && 0 < words[1] && words[3] == words[1],
        ins[2] == list_of(codes) && ins[3] == list_of(scales),
    ensures
        codes.len() == scales.len(),
        forall|e: int|
            0 <= e < codes.len() ==> (#[trigger] codes[e]).len() == words[1] && scales[e].len()
                == 1,
{
    lemma_asked_lengths(words, ins);
    lemma_list_lengths(codes);
    lemma_list_lengths(scales);
    lemma_div_by_self(words[1] as int);
    assert forall|e: int| 0 <= e < codes.len() implies (#[trigger] codes[e]).len() == words[1]
        && scales[e].len() == 1 by {
        assert(is_long(ins[2], e, words[1] as int));
        assert(is_long(list_of(codes), e, codes[e].len() as int));
        assert(is_long(ins[3], e, words[1] as int / words[3] as int));
        assert(is_long(list_of(scales), e, scales[e].len() as int));
    }
}

} // verus!
