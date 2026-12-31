//! Negative controls: broken block-diffusion inputs, each refused for its named reason. Where the
//! refusal could have another reason, the control also shows that the input without the fault is
//! accepted.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::block::graph::*;
#[cfg(verus_keep_ghost)]
use crate::block::ops::*;
#[cfg(verus_keep_ghost)]
use crate::block::rule::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::binding_ok;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::kernel_contract::{Binding, KernelContract};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::eval::EvaluationContext;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::{Args, Mem, Names};
use vstd::prelude::*;

verus! {

/// One unit as core's binding check reads it: the world, the kernel's contract, its binding, and
/// what it ran with.
ghost struct BoundUnit {
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
}

/// **A causal mask in a full-mask graph.** The mask is part of the op row, so a causal attention is
/// another row, here any row but the graph's. A unit whose body has that op at an attention node is
/// refused: the ops differ.
proof fn control_causal_mask_is_another_op(
    u: BoundUnit,
    c: BlockModel,
    layer: nat,
    causal: OpId,
    bi: int,
)
    requires
        layer < c.layers,
        u.w.operator_graph.nodes[node(6 + 4 * layer)] == node_at(c, 6 + 4 * layer),
        causal != OpId(op_attn()),
        0 <= bi < u.k.body.len(),
        u.b.body_nodes[bi] == node(6 + 4 * layer),
        u.k.body[bi].op == causal,
    ensures
        !binding_ok(u.w, u.k, u.b, u.args, u.names, u.m),
{
    reveal(node_at);
    assert(node_at(c, 6 + 4 * layer).op == OpId(op_attn()));
    if binding_ok(u.w, u.k, u.b, u.args, u.names, u.m) {
        assert(u.w.operator_graph.nodes[u.b.body_nodes[bi]].op == u.k.body[bi].op);
    }
}

/// The two masks are different functions: the first place of a full-mask attention sees the places
/// after it.
proof fn control_causal_mask_changes_the_value()
    ensures
        ({
            let x = seq![1real, 1real, 1real, 1real, 1real];
            let w = zero_tensor(5);
            &&& toy_attn(false, x, w, x)[0] == 5real
            &&& toy_attn(true, x, w, x)[0] == 1real
        }),
{
    reveal(toy_attn);
    reveal_with_fuel(seen_sum, 6);
}

/// **A filled place that changes later** is no result of `unmask`.
proof fn control_filled_place_changes(
    a: UnmaskAttrs,
    logits: Tensor,
    ids: Tensor,
    out: Tensor,
    j: int,
)
    requires
        unmask_wf(a),
        0 <= j < a.block,
        block_of(a, ids)[j] != id_real(a.mask),
        out[j] != block_of(a, ids)[j],
    ensures
        unmask_exact(a, logits, ids) != Some(out),
{
    reveal(fills);
    reveal(place_ok);
    if unmask_exact(a, logits, ids) == Some(out) {
        lemma_unmask_facts(a, logits, ids, out);
        assert(place_ok(a, logits, block_of(a, ids), out, j));
    }
}

/// **Parameters of another round count**: one round in place of three. The toy graph's first round
/// may leave two masks, which a one-round `unmask` may not.
proof fn control_other_round_count(p2: BlockParams)
    requires
        p2 == (BlockParams {
            unmask: UnmaskAttrs { schedule: seq![3nat], ..toy_unmask() },
            ..toy_params()
        }),
    ensures
        !block_params_ok(toy_deployment(), toy_policy(), p2),
{
    reveal(toy_policy);
    reveal(toy_block);
    reveal(toy_deployment);
    reveal(block_graph);
    lemma_toy_params();
    lemma_toy_unmask_at_first_round();
    let ins = seq![seq![round_value(2, 13)], seq![toy_ids(2)]];
    let op = OpId(op_unmask());
    let out = toy_block(1);
    assert((toy_policy().rel)(op, ins, out));
    reveal(shape_ok);
    reveal(emit_shape);
    reveal(op_is_unmask);
    if unmask_exact(p2.unmask, ins[0][0], ins[1][0]) == Some(out) {
        assert(unmask_wf(p2.unmask)) by {
            reveal(unmask_wf);
        }
        lemma_unmask_facts(p2.unmask, ins[0][0], ins[1][0], out);
        reveal_with_fuel(filled_upto, 4);
        lemma_goal_reaches(p2.unmask.schedule, filled(2, block_of(p2.unmask, ins[1][0])), 0, 1);
        assert(filled(2, out) == 1);
    }
    assert(toy_deployment().reference_graph.nodes[p2.emit].op == op);
}

/// **An emitted node that is not `unmask`**: the head, whose op is not discrete.
proof fn control_emits_another_node(p2: BlockParams)
    requires
        p2.emit == node(13),
    ensures
        !block_params_ok(toy_deployment(), toy_policy(), p2),
{
    reveal(node_at);
    reveal(toy_deployment);
    reveal(block_graph);
    reveal(shape_ok);
    reveal(emit_shape);
    assert(node_at(toy(), 13).op == OpId(op_head()));
}

/// **Parameters of another block size**: the ids would have another length.
proof fn control_other_block_size(p2: BlockParams)
    requires
        p2.context == 2,
        p2.unmask.places == 5,
        p2.unmask.block != 3,
    ensures
        !block_params_ok(toy_deployment(), toy_policy(), p2),
{
    reveal(shape_ok);
}

/// **A graph that pads**: a step before the first round would stand for a block.
proof fn control_padded_graph(d: Deployment, policy: OperatorSemantics, p: BlockParams)
    requires
        d.reference_graph.padding.pad is Some,
    ensures
        !block_params_ok(d, policy, p),
{
    reveal(shape_ok);
}

/// **A padding id inside the vocabulary** could be a real prompt token.
proof fn control_padding_id_in_the_vocabulary(p2: BlockParams)
    requires
        p2.pad < p2.unmask.vocab,
    ensures
        !block_params_ok(toy_deployment(), toy_policy(), p2),
{
    reveal(shape_ok);
}

/// **Two prompt tokens swapped** give other ids.
proof fn control_swapped_prompt_tokens()
    ensures
        ({
            let a = ids_attrs(toy_params());
            let good = ids_exact(a, seq![token_id_value(1), token_id_value(0)], Seq::empty());
            let swapped = ids_exact(a, seq![token_id_value(0), token_id_value(1)], Seq::empty());
            good is Some && swapped is Some && good != swapped
        }),
{
    reveal(toy_params);
    reveal(prompt_tokens_fit);
    let a = ids_attrs(toy_params());
    let good = ids_exact(a, seq![token_id_value(1), token_id_value(0)], Seq::empty());
    let swapped = ids_exact(a, seq![token_id_value(0), token_id_value(1)], Seq::empty());
    assert(good->0[0] == 1real);
    assert(swapped->0[0] == 0real);
}

/// **The first round and a later one**: with no block before it the ids end in masks, with one they
/// end in that block, and two blocks are refused.
proof fn control_blocks_before(b: Tensor, words: Seq<Tensor>)
    requires
        b.len() == 3,
        words == seq![token_id_value(1)],
    ensures
        ({
            let a = ids_attrs(toy_params());
            &&& ids_exact(a, words, Seq::empty()) == Some(padded(a, words) + all_masks(3, 2))
            &&& ids_exact(a, words, seq![b]) == Some(padded(a, words) + b)
            &&& ids_exact(a, words, seq![b, b]) is None
        }),
{
    reveal(toy_params);
    reveal(prompt_tokens_fit);
}

/// **Attention that reads a padded place** gives another value; id 9 stands for "nothing is
/// padding".
proof fn control_attention_reads_padding()
    ensures
        ({
            let ids = seq![3real, 1real];
            &&& seen_sum(false, 3, ids, ids, 1, 2) == 1real
            &&& seen_sum(false, 9, ids, ids, 1, 2) == 4real
        }),
{
    reveal_with_fuel(seen_sum, 3);
}

/// How much padding stands before the prompt does not matter to attention: with `k` more padded
/// places in front, every place gets the same sum.
proof fn lemma_attention_ignores_padding(
    pad: nat,
    k: nat,
    ids: Tensor,
    x: Tensor,
    front: Tensor,
    i: int,
    n: nat,
)
    requires
        n <= ids.len() == x.len(),
        front.len() == k,
    ensures
        seen_sum(false, pad, Seq::new(k, |j: int| id_real(pad)) + ids, front + x, i + k, k + n)
            == seen_sum(false, pad, ids, x, i, n),
    decreases n,
{
    reveal_with_fuel(seen_sum, 2);
    let pads = Seq::new(k, |j: int| id_real(pad));
    if n == 0 {
        lemma_padding_adds_nothing(pad, k, ids, x, front, i + k, k);
    } else {
        lemma_attention_ignores_padding(pad, k, ids, x, front, i, (n - 1) as nat);
        assert((pads + ids)[k + n - 1] == ids[n - 1]);
        assert((front + x)[k + n - 1] == x[n - 1]);
    }
}

proof fn lemma_padding_adds_nothing(
    pad: nat,
    k: nat,
    ids: Tensor,
    x: Tensor,
    front: Tensor,
    i: int,
    n: nat,
)
    requires
        n <= k,
        front.len() == k,
    ensures
        seen_sum(false, pad, Seq::new(k, |j: int| id_real(pad)) + ids, front + x, i, n) == 0real,
    decreases n,
{
    reveal_with_fuel(seen_sum, 2);
    if n > 0 {
        lemma_padding_adds_nothing(pad, k, ids, x, front, i, (n - 1) as nat);
    }
}

} // verus!
