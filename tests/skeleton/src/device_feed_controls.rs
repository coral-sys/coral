//! Controls of `fed_at` for a rule with a feed edge: which word a candidate computed on, and who
//! gave it. The candidate follows a step that put out `t`.
#[cfg(verus_keep_ghost)]
use crate::chain::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, GraphNodeId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::parent;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{DeviceFeedLink, LinksV};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;

verus! {

/// The test rule's links with the feed edge 8.
spec fn feeding() -> LinksV {
    LinksV {
        feed: Some(
            DeviceFeedLink {
                edge: EdgeId(8),
                join: GraphNodeId { base: 3, sub: 0 },
                from: chain_links().output,
            },
        ),
        ..chain_links()
    }
}

/// The one candidate `s`, which follows a step whose output is `t` and is reported as computing on
/// `f`.
spec fn one_fed(c: GhostCandidates, s: StepId, t: TensorDataV, f: TensorDataV) -> bool {
    c.len() == 1 && c.steps == seq![s] && c.up == seq![None::<u32>] && c.last == seq![Some(t)]
        && c.fed == Some(seq![f])
}

/// Step `s` is in the run at the rule's stage, and the engine put some value into its leaf.
spec fn leaf_filled(r: Run, s: StepId) -> bool {
    let id = ValueId { step: s, node: word_leaf() };
    s.0 < r.step_graph.steps.len() && r.step_graph.steps[s.0 as int].stage == chain_links().stage
        && r.engine_fed.contains(id) && r.ingress.contains_key(id)
}

/// Without a feed edge the condition is the one on the leaf alone.
proof fn lemma_no_feed_edge(sem: Sem, r: Run, l: LinksV, c: GhostCandidates, j: int)
    requires
        l.feed is None,
    ensures
        fed_at(sem, r, l, c, j) == ({
            let id = ValueId { step: c.steps[j], node: l.input_node };
            &&& c.steps[j].0 < r.step_graph.steps.len()
                && r.step_graph.steps[c.steps[j].0 as int].stage == l.stage
            &&& c.fed is Some == l.fed && r.engine_fed.contains(id) == l.fed
            &&& c.fed matches Some(f) ==> r.ingress.contains_key(id) && f[j].meaning(sem.codecs)
                == Some(r.ingress[id])
        }),
{
}

/// Accepted: a step whose parent on the feed edge is the one it follows computed on that one's
/// output, whatever its leaf holds.
proof fn control_fed_on_the_device(
    sem: Sem,
    r: Run,
    c: GhostCandidates,
    s: StepId,
    p: StepId,
    t: TensorDataV,
)
    requires
        one_fed(c, s, t, t),
        leaf_filled(r, s),
        parent(r.step_graph, s, chain()) == Some(p),
        parent(r.step_graph, s, EdgeId(8)) == Some(p),
    ensures
        fed_at(sem, r, feeding(), c, 0),
{
    reveal(chain_links);
}

/// Refused: the step reads another step's output on the device.
proof fn control_fed_by_another_step(
    sem: Sem,
    r: Run,
    c: GhostCandidates,
    s: StepId,
    p: StepId,
    p2: StepId,
    t: TensorDataV,
    f: TensorDataV,
)
    requires
        one_fed(c, s, t, f),
        parent(r.step_graph, s, chain()) == Some(p),
        parent(r.step_graph, s, EdgeId(8)) == Some(p2),
        p2 != p,
    ensures
        !fed_at(sem, r, feeding(), c, 0),
{
    reveal(chain_links);
}

/// Refused: the word reported for a step fed on the device is not the output before it.
proof fn control_device_word_misreported(
    sem: Sem,
    r: Run,
    c: GhostCandidates,
    s: StepId,
    p: StepId,
    t: TensorDataV,
    f: TensorDataV,
)
    requires
        one_fed(c, s, t, f),
        parent(r.step_graph, s, EdgeId(8)) == Some(p),
        f != t,
    ensures
        !fed_at(sem, r, feeding(), c, 0),
{
    reveal(chain_links);
}

/// Refused: a step without a parent on the feed edge computed on its leaf, which holds something
/// else.
proof fn control_host_word_misreported(
    sem: Sem,
    r: Run,
    c: GhostCandidates,
    s: StepId,
    t: TensorDataV,
)
    requires
        one_fed(c, s, t, t),
        parent(r.step_graph, s, EdgeId(8)) is None,
        t.meaning(sem.codecs) != Some(r.ingress[ValueId { step: s, node: word_leaf() }]),
    ensures
        !fed_at(sem, r, feeding(), c, 0),
{
    reveal(chain_links);
}

} // verus!
