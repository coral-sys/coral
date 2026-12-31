//! **What the round's three ops say of the run's values** (`unit_runs::kernel_computes`), at the op
//! rows of the deployment. The first round starts from two masks and fills place 1, whose logit is
//! the larger; `round_values` has it. The second starts from that block, `[2, 1]`, and fills place
//! 0, the one place left.
#[cfg(verus_keep_ghost)]
use {
    crate::model::*,
    crate::round_values::*,
    crate::run::{block_nums, ids_nums, logit_nums, prompt_nums, tensor, weight_nums},
    crate::toy_op::toy_logits,
    coral_decode_rules::block::families::*,
    coral_decode_rules::block::ops::{
        all_ids, fill, filled, filled_upto, goal, goal_upto, id_real, is_id, next_upto, padded,
        prompt_tokens_fit, started_from, top, top_upto, unmask_ins_ok, UnmaskAttrs,
    },
    coral_spec::model::graph::OpId,
    super::env::one_semantics,
    super::unit_runs::*,
    super::world::*,
};
use vstd::prelude::*;

verus! {

/// The ids of the second round: the prompt's token, then the block before.
proof fn lemma_second_ids()
    ensures
        block_exact(OpId(1), seq![seq![prompt_value()], before_of(3)]) == Some(ids_of(3)),
{
    reveal(prompt_tokens_fit);
    let a = ids_words(ids_attr_words());
    let words = seq![prompt_value()];
    assert(padded(a, words) =~= seq![1real]);
    assert(started_from(a, before_of(3)) == block_of(2));
    assert(padded(a, words) + block_of(2) =~= ids_of(3));
}

/// Its logits: they read the prompt's token alone, so they are the first round's.
proof fn lemma_second_logits()
    ensures
        block_exact(OpId(3), seq![seq![ids_of(3)], seq![weight_value()]]) == Some(logits_of(3)),
{
    let ins = seq![seq![ids_of(3)], seq![weight_value()]];
    assert(toy_logits(ins)->0 =~= logits_of(3));
}

/// Place 0 is the only one that holds the mask, and its best token is 0.
proof fn lemma_second_tops(a: UnmaskAttrs)
    requires
        a.block == 2 && a.vocab == 3 && a.mask == 2,
    ensures
        top(a, logits_of(3), 0) == 0,
        next_upto(a, logits_of(3), block_of(2), 2) == 0,
{
    reveal_with_fuel(top_upto, 4);
    reveal_with_fuel(next_upto, 3);
}

/// **Place 0 is filled, and place 1 keeps its token.**
proof fn lemma_second_block()
    ensures
        block_exact(OpId(4), seq![seq![logits_of(3)], seq![ids_of(3)]]) == Some(block_of(3)),
{
    let a = lemma_unmask_attrs();
    let (l, ids, cur, out) = (logits_of(3), ids_of(3), block_of(2), block_of(3));
    assert(coral_decode_rules::block::ops::block_of(a, ids) =~= cur);
    assert(unmask_ins_ok(a, l, ids)) by {
        reveal(unmask_ins_ok);
        reveal(all_ids);
        reveal(is_id);
        assert(cur[0] == id_real(2) && cur[1] == id_real(1));
    }
    assert(filled(2, cur) == 1 && filled(2, out) == 2) by {
        reveal_with_fuel(filled_upto, 3);
    }
    assert(goal(a.schedule, 1) == 2) by {
        reveal_with_fuel(goal_upto, 3);
    }
    lemma_second_tops(a);
    assert(cur.update(0, id_real(0)) =~= out);
    reveal_with_fuel(fill, 3);
}

/// What the ops give in round `k`.
proof fn lemma_round_exact(k: nat)
    requires
        k == 2 || k == 3,
    ensures
        block_exact(OpId(1), seq![seq![prompt_value()], before_of(k)]) == Some(ids_of(k)),
        block_exact(OpId(3), seq![seq![ids_of(k)], seq![weight_value()]]) == Some(logits_of(k)),
        block_exact(OpId(4), seq![seq![logits_of(k)], seq![ids_of(k)]]) == Some(block_of(k)),
{
    if k == 2 {
        lemma_round_nums();
        lemma_round_ids();
        lemma_round_logits();
        lemma_round_block();
        assert(tensor(prompt_nums()) == prompt_value() && tensor(weight_nums()) == weight_value());
        assert(tensor(ids_nums()) == ids_of(2) && tensor(logit_nums()) == logits_of(2) && tensor(
            block_nums(),
        ) == block_of(2));
    } else {
        lemma_second_ids();
        lemma_second_logits();
        lemma_second_block();
    }
}

/// **The ops and the formats of the deployment say what the run needs.**
pub proof fn lemma_kernel_computes()
    ensures
        kernel_computes(one_semantics()),
{
    reveal(block_policy);
    assert forall|k: nat| k == 2 || k == 3 implies #[trigger] ops_relate(one_semantics(), k) by {
        lemma_round_exact(k);
    }
}

/// Control: the second round's ops do not give a block that swaps the two tokens.
proof fn lemma_exchanged_tokens_refused()
    ensures
        block_exact(OpId(4), seq![seq![logits_of(3)], seq![ids_of(3)]]) != Some(seq![1real, 0real]),
{
    lemma_second_block();
    assert(block_of(3)[0] != seq![1real, 0real][0]);
}

} // verus!
