//! **The round computes what the run says**: the served ops, at the deployment's words, give the
//! ids, the logits and the block of `run`. So the block has place 1 filled and place 0 still masked
//! because `coral/unmask` says so.
use crate::model::*;
use crate::run::*;
use crate::toy_op::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::families::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::ops::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use vstd::prelude::*;

verus! {

/// The attributes of the deployment's `coral/unmask`.
pub proof fn lemma_unmask_attrs() -> (a: UnmaskAttrs)
    ensures
        a == unmask_attrs(unmask_words()),
        a.places == 3 && a.block == 2 && a.vocab == 3 && a.mask == 2,
        a.schedule =~= seq![1nat, 2],
{
    unmask_attrs(unmask_words())
}

/// The numbers of the round, one by one.
pub proof fn lemma_round_nums()
    ensures
        tensor(ids_nums()) =~= seq![1real, 2real, 2real],
        tensor(logit_nums()) =~= seq![2real, 1real, 1real, 1real, 3real, 1real],
        tensor(block_nums()) =~= seq![2real, 1real],
        tensor(prompt_nums()) =~= seq![1real],
        tensor(weight_nums()) =~= seq![1real, 0real, 0real, 0real, 2real, 0real],
{
}

/// The ids: the prompt's token, then two masks, since there is no round before.
pub proof fn lemma_round_ids()
    ensures
        block_exact(OpId(1), seq![seq![tensor(prompt_nums())], seq![]]) == Some(tensor(ids_nums())),
{
    lemma_round_nums();
    reveal(prompt_tokens_fit);
    let a = ids_words(ids_attr_words());
    let words = seq![tensor(prompt_nums())];
    assert(padded(a, words) =~= seq![1real]);
    assert(all_masks(a.block, a.mask) =~= seq![2real, 2real]);
    assert(padded(a, words) + all_masks(a.block, a.mask) =~= tensor(ids_nums()));
}

/// The logits: the weight plus the prompt's token.
pub proof fn lemma_round_logits()
    ensures
        block_exact(OpId(3), seq![seq![tensor(ids_nums())], seq![tensor(weight_nums())]]) == Some(
            tensor(logit_nums()),
        ),
{
    lemma_round_nums();
    let ins = seq![seq![tensor(ids_nums())], seq![tensor(weight_nums())]];
    assert(toy_logits(ins)->0 =~= tensor(logit_nums()));
}

/// The best token of each place is 0, then 1, and place 1 has the larger logit.
proof fn lemma_round_tops(a: UnmaskAttrs)
    requires
        a.block == 2 && a.vocab == 3 && a.mask == 2,
    ensures
        top(a, tensor(logit_nums()), 0) == 0,
        top(a, tensor(logit_nums()), 1) == 1,
        next_upto(a, tensor(logit_nums()), seq![2real, 2real], 2) == 1,
{
    lemma_round_nums();
    reveal_with_fuel(top_upto, 4);
    reveal_with_fuel(next_upto, 3);
}

/// **Place 1 is filled, and place 0 is not.**
pub proof fn lemma_round_block()
    ensures
        block_exact(OpId(4), seq![seq![tensor(logit_nums())], seq![tensor(ids_nums())]]) == Some(
            tensor(block_nums()),
        ),
{
    lemma_round_nums();
    let a = lemma_unmask_attrs();
    let (l, ids) = (tensor(logit_nums()), tensor(ids_nums()));
    let (cur, out) = (seq![2real, 2real], seq![2real, 1real]);
    assert(block_of(a, ids) =~= cur);
    assert(unmask_ins_ok(a, l, ids)) by {
        reveal(unmask_ins_ok);
        reveal(all_ids);
        reveal(is_id);
        assert forall|j: int| 0 <= j < 2 implies is_id(#[trigger] cur[j], 3) by {
            assert(cur[j] == id_real(2));
        }
    }
    assert(filled(2, cur) == 0 && filled(2, out) == 1) by {
        reveal_with_fuel(filled_upto, 3);
    }
    assert(goal(a.schedule, 0) == 1) by {
        reveal_with_fuel(goal_upto, 3);
    }
    lemma_round_tops(a);
    assert(cur.update(1, id_real(1)) =~= out);
    reveal_with_fuel(fill, 3);
}

/// Control: a block with the token in the place of the mask is not what the round leaves.
proof fn lemma_exchanged_places_refused()
    ensures
        block_exact(OpId(4), seq![seq![tensor(logit_nums())], seq![tensor(ids_nums())]]) != Some(
            seq![1real, 2real],
        ),
{
    lemma_round_block();
    lemma_round_nums();
    assert(tensor(block_nums())[0] != seq![1real, 2real][0]);
}

} // verus!
