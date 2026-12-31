//! **The group that the session states for a batch token is a range of its request's chain**
//! (`lemma_group_span_in_chain`), and a batch token stated to be alone is alone
//! (`lemma_single_step_alone`).
//!
//! A batch token says how many positions of its group are before it and after it. In the step graph
//! the group ends as many steps after the batch token's step, and begins as many before it
//! (`feeds::batch_token_matches_step_graph`). These are step numbers, but the names need positions
//! of the chain (`group_at`). The two agree. The steps of one batched request in a record are
//! numbered without a gap, which gives the last position. Inside a group each step follows the one
//! numbered before it, which gives the first.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::group_window::group_at;
#[cfg(verus_keep_ghost)]
use super::lone_window::alone;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::lemma_chain_parent_at;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::steps_lone;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use vstd::prelude::*;

verus! {

/// The position of step `s` in its group, by step numbers: the group ends `after` steps after it
/// and begins `before` steps before it, and the step before the first one is of another group.
// verus-lint: allow(no-new-open-spec): the clause of batch_token_matches_step_graph, for one edge
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn spans(d: StepGraph, e: EdgeId, s: StepId, before: int, after: int) -> bool {
    let s0 = StepId((s.0 - before) as nat);
    &&& s.0 < d.steps.len() && 0 <= after && 0 <= before <= s.0
    &&& d.steps[s.0 as int].last == StepId((s.0 + after) as nat)
    &&& d.steps[s0.0 as int].last == d.steps[s.0 as int].last
    &&& parent(d, s0, e) matches Some(q) ==> d.steps[q.0 as int].last != d.steps[s.0 as int].last
}

/// Inside a group, the step at position `k - j` of the chain has the number of the one at position
/// `k` less `j`.
proof fn lemma_back_in_group(d: StepGraph, c: Seq<StepId>, k: int, before: int, after: int, j: int)
    requires
        step_graph_wf(d) && is_chain_to(d, c.last(), d.group, c),
        0 <= k < c.len() && spans(d, d.group, c[k], before, after),
        0 <= j <= before,
    ensures
        j <= k && c[k - j].0 == c[k].0 - j,
    decreases j,
{
    if j > 0 {
        lemma_back_in_group(d, c, k, before, after, j - 1);
        let (s, t) = (c[k], c[k].0 - (j - 1));
        let s0 = StepId((s.0 - before) as nat);
        assert(group_whole(d, s0));
        assert(parent(d, StepId(t as nat), d.group) == Some(StepId((t - 1) as nat))) by {
            reveal(group_whole);
            assert(s0.0 < t <= d.steps[s0.0 as int].last.0);
            assert(d.steps[t].last == d.steps[s0.0 as int].last);
        }
        assert(c[k - (j - 1)] == StepId(t as nat));
        lemma_chain_parent_at(d, c.last(), d.group, c, k - (j - 1));
    }
}

/// **The group of the batch token at position `k` is the positions `first` to `last` of its
/// chain.** The steps from position `old` on are the record's own and have consecutive numbers.
pub(super) proof fn lemma_group_span_in_chain(
    d: StepGraph,
    c: Seq<StepId>,
    old: int,
    k: int,
    first: int,
    last: int,
)
    requires
        step_graph_wf(d) && is_chain_to(d, c.last(), d.group, c),
        0 <= old <= k && first <= k <= last < c.len(),
        forall|q: int| old <= q < c.len() ==> (#[trigger] c[q]).0 == c[old].0 + (q - old),
        spans(d, d.group, c[k], k - first, last - k),
    ensures
        group_at(d, c, k, first, last),
{
    let s = c[k];
    assert(c[last].0 == s.0 + (last - k));
    assert(d.steps[s.0 as int].last == c[last]);
    assert(group_whole(d, s));
    assert(c[last].0 < d.steps.len()) by {
        reveal(group_whole);
    }
    lemma_back_in_group(d, c, k, k - first, last - k, k - first);
    assert(c[first] == StepId((s.0 - (k - first)) as nat));
    if first > 0 {
        lemma_chain_parent_at(d, c.last(), d.group, c, first);
    }
}

/// **A batch token stated to be alone is a group of its own.**
pub(super) proof fn lemma_single_step_alone(d: StepGraph, s: StepId)
    requires
        spans(d, d.group, s, 0, 0),
    ensures
        alone(d, s),
{
    assert(StepId((s.0 - 0) as nat) == s && StepId((s.0 + 0) as nat) == s);
}

/// Every step is alone in a graph where each step is computed alone.
pub(super) proof fn lemma_lone_alone(d: StepGraph, s: StepId)
    requires
        steps_lone(d) && s.0 < d.steps.len(),
    ensures
        alone(d, s),
{
    reveal(steps_lone);
    assert(d.steps[s.0 as int].last == StepId(s.0 as int as nat));
    if let Some(p) = parent(d, s, d.group) {
        assert(d.steps[p.0 as int].last == StepId(p.0 as int as nat));
    }
}

} // verus!
