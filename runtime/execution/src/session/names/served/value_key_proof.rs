//! **Each key of a record that computes a value names a step whose stage serves it**
//! (`lemma_value_key`). The record has one batch token, whose step is its whole chain. So its keys
//! are the load step's, the batch token's and the chain's first position. There is no key for the
//! step before the batch token, since the chain has none.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::*;
use vstd::prelude::*;

verus! {

/// `lemma_value_key`.
pub(super) proof fn lemma_value_key_named(
    p: Seq<StageUses>,
    l: LinksV,
    step_graph: StepGraph,
    bt: Batch,
    k: ItemKey,
)
    requires
        stages_serve(p, l, InvocationKind::TakesValue),
        batched_requests_staged(step_graph, l, SubmittedAs::Values(bt)),
        bt.wf() && is_value_record(bt),
        frame_names(bt.den(), StepId(0)).contains_key(k),
    ensures
        ({
            let s = frame_names(bt.den(), StepId(0))[k];
            in_step_graph(step_graph, s) && stage_serves(p, stage_of(step_graph, s), k)
        }),
{
    reveal(stages_serve);
    reveal(values_staged);
    let b = bt.den();
    bt.lemma_batch();
    lemma_value_steps(bt);
    let s = StepId(b[0].first);
    let st = stage_of(step_graph, s);
    assert(b[0].wf() && b[0].chain.last() == s && b[0].chain[0] == s);
    assert(in_step_graph(step_graph, s) && value_stage(l, st));
    lemma_frame_key(b, StepId(0), k);
    if k.group == -1 {
        lemma_load_name(b, StepId(0));
        assert(serves_at(p, l.load_stage, Use::Load));
    } else if k.group == -2 {
        lemma_token_names(b, StepId(0), 0);
        assert(stage_asked(l, p, InvocationKind::TakesValue, st, Use::BatchToken));
    } else if k.group == -3 {
        lemma_back_name(b, StepId(0), 0, 0);
        assert(k == ItemKey { group: -3, index: first_token_index(b, 0) + 0 });
    } else {
        assert(k == ItemKey { group: 0, index: 0 });
        lemma_position_names_step(b, StepId(0), 0, 0);
        assert(stage_asked(l, p, InvocationKind::TakesValue, st, Use::Kept));
        assert(stage_asked(l, p, InvocationKind::TakesValue, st, Use::Past));
    }
}

} // verus!
