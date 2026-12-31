//! Controls of `goes_on`: a chain of emitted words whose later steps have not the whole prompt
//! before them, or are no steps that go on.
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::parent;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{chain_ok, goes_on};
use coral_spec::execution::session::ClaimRule;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::keeps_parents;
use coral_spec::serving::request::{ReqId, Served};
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// Control: **a later step reads a part of the prompt.** Its parent on the `j`-th kept edge is not
/// that of the step before it: a round of block diffusion that hangs off the first word of its
/// prompt, say, and reads that word alone. All its reads are the request's own, so no other line of
/// the claim refuses it.
proof fn control_part_of_the_prompt(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
    i: int,
    j: int,
)
    requires
        0 < i < c.len() && 0 <= j < rule.links.kept.len(),
        parent(w.r.step_graph, c[i], rule.links.kept[j]) != parent(
            w.r.step_graph,
            c[i - 1],
            rule.links.kept[j],
        ),
    ensures
        !chain_ok(w, rule.links, rule.valid, q, c, outs),
{
    reveal(chain_ok);
    reveal(keeps_parents);
    if chain_ok(w, rule.links, rule.valid, q, c, outs) {
        assert(goes_on(w, rule.links, c[i], c[i - 1], outs[i - 1]));
    }
}

/// Control: **a later step is of another stage**, one that computes something else than the step
/// the rule goes on with.
proof fn control_other_stage(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
    i: int,
)
    requires
        0 < i < c.len() && c[i].0 < w.r.step_graph.steps.len()
            && w.r.step_graph.steps[c[i].0 as int].stage != rule.links.stage,
    ensures
        !chain_ok(w, rule.links, rule.valid, q, c, outs),
{
    reveal(chain_ok);
    if chain_ok(w, rule.links, rule.valid, q, c, outs) {
        assert(goes_on(w, rule.links, c[i], c[i - 1], outs[i - 1]));
    }
}

} // verus!
