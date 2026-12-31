//! What was delivered, and `request_dependencies_and_leaves_valid`, for a run read between records.
//! The served run cut to its records `0..=k` (`cut_served`) settles the rule's log
//! (`StepRule::lemma_settled` at record `k + 1`, by `resumption::client_output::lemma_log_cut`) and
//! owns every delivered step, if the session delivers only from finished records
//! (`delivered_upto`).
#[cfg(verus_keep_ghost)]
use super::premises::{cut_served, delivered_upto};
#[cfg(verus_keep_ghost)]
use super::serves::claim_facts;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{
    later_right, steps_placed, stitched,
    client_output::{came_below, lemma_log_cut},
    ResumedRuns,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{step_graph_wf, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::{cut, cut_emitted, invocations_ok_through};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{
    lemma_cut_step_graph, lemma_cut_parts, lemma_floor_same, lemma_invocations_floor,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;

verus! {

/// The cut run is the run cut at record `k + 1` (`run_below`): its records, a prefix of the step
/// graph that has every step they run, the same weights and leaf values, and the emissions of
/// records `0..=k`. It needs that the records are numbered in order, and nothing about what a
/// device did.
pub proof fn lemma_cut_below(d: coral_spec::execution::plan_verifier::Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        run_below(r, cut(r, k), k + 1),
{
    broadcast use vstd::seq_lib::group_filter_ensures, Seq::lemma_filter_contains_rev;

    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_cut_step_graph(d, r, k);
    reveal(run_below);
    reveal(same_inputs);
    reveal(cut_emitted);
    let f = |e: Emission| e.invocation <= k;
    assert forall|i: int|
        0 <= i < r.emitted.len() && (#[trigger] r.emitted[i]).invocation < k
            + 1 implies c.emitted.contains(r.emitted[i]) by {
        assert(f(r.emitted[i]));
    }
    assert forall|i: int| 0 <= i < c.emitted.len() implies r.emitted.contains(
        #[trigger] c.emitted[i],
    ) by {
        assert(r.emitted.filter(f).contains(c.emitted[i]));
    }
}

/// **Where a run is cut depends on its records alone**: a run with the same records and as many
/// steps is cut at the same place, whatever comes before each step.
pub proof fn lemma_cut_below_same(r: Run, z: Run, k: nat)
    requires
        run_below(r, cut(r, k), k + 1),
        z == (Run { step_graph: z.step_graph, ..r }) && z.step_graph.steps.len()
            == r.step_graph.steps.len(),
    ensures
        run_below(z, cut(z, k), k + 1),
{
    let (c, e) = (cut(r, k), cut(z, k));
    lemma_cut_parts(r, k);
    lemma_cut_parts(z, k);
    lemma_invocations_floor(r, k + 1);
    lemma_floor_same(z, r, k + 1);
    reveal(run_below);
    reveal(same_inputs);
    reveal(cut_emitted);
    assert(e.step_graph.steps.len() == c.step_graph.steps.len() && e.invocations == c.invocations
        && e.emitted == c.emitted);
    assert(e.step_graph.steps.is_prefix_of(z.step_graph.steps));
    assert forall|i: int, s: StepId| #[trigger] in_invocation(e, i, s) implies s.0
        < e.step_graph.steps.len() by {
        assert(in_invocation(c, i, s));
    }
    assert forall|i: int, s: StepId| k + 1 <= i && #[trigger] in_invocation(z, i, s) implies s.0
        >= e.step_graph.steps.len() by {
        assert(in_invocation(r, i, s));
    }
}

/// If every emission is of a record up to `k`, the cut keeps all of them.
proof fn lemma_all_kept(s: Seq<Emission>, k: nat)
    requires
        forall|i: int| 0 <= i < s.len() ==> (#[trigger] s[i]).invocation <= k,
    ensures
        s.filter(|e: Emission| e.invocation <= k) == s,
    decreases s.len(),
{
    let f = |e: Emission| e.invocation <= k;
    reveal(Seq::filter);
    if s.len() > 0 {
        let t = s.drop_last();
        assert forall|i: int| 0 <= i < t.len() implies (#[trigger] t[i]).invocation <= k by {
            assert(t[i] == s[i]);
        }
        lemma_all_kept(t, k);
        assert(f(s.last()));
        assert(t.push(s.last()) =~= s);
    } else {
        assert(s.filter(f) =~= s);
    }
}

/// **The cut settles the rule's log and owns every delivered step.** Both are said of the stitched
/// run (`stitched`), in which a request that was set aside has one chain. If records `0..=k` are
/// finished and every delivery is from them, then the log that the rule keeps of the live run is
/// one of the cut run, every delivered step is one of its request's own steps in the cut table, and
/// the later runs `a` stay right. `came_below`: only those records emitted an output.
pub proof fn lemma_cut_log<O: OpList, R: StepRule<O>>(
    w: Served,
    h: Deliveries<R::ReqState>,
    rule: R,
    a: ResumedRuns,
    k: nat,
)
    requires
        k < w.r.invocations.len(),
        invocations_ok_through(w.d, w.r, k),
        claim_facts::<O, R>(stitched(w, R::links(rule.words()), a), h, rule, k),
        later_right(w, R::links(rule.words()), a) && steps_placed(w) && came_below(w.r, k + 1),
    ensures
        rule.log_ok(stitched(cut_served(w, k), R::links(rule.words()), a), h),
        steps_owned(stitched(cut_served(w, k), R::links(rule.words()), a).m, h),
        later_right(cut_served(w, k), R::links(rule.words()), a),
        cut_served(w, k).r.emitted == w.r.emitted,
{
    let (w2, z) = (cut_served(w, k), stitched(w, R::links(rule.words()), a));
    lemma_cut_below(w.d, w.r, k);
    lemma_floor_same(z.r, w.r, k + 1);
    assert(cut(z.r, k).step_graph.steps.len() == w2.r.step_graph.steps.len()) by {
        lemma_cut_parts(z.r, k);
        lemma_cut_parts(w.r, k);
        lemma_invocations_floor(w.r, k + 1);
    }
    assert(w2.r.emitted == w.r.emitted) by {
        reveal(came_below);
        lemma_all_kept(w.r.emitted, k);
        lemma_cut_parts(w.r, k);
        reveal(cut_emitted);
    }
    assert(step_graph_wf(w.r.step_graph)) by {
        reveal(invocations_ok_through);
    }
    reveal(claim_facts);
    reveal(delivered_upto);
    lemma_log_cut::<O, R>(w, w2, rule, h, a, k + 1);
}

} // verus!
