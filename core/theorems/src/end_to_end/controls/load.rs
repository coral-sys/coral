//! Controls of `steps_read_loaded_weights` and of the arguments of every invocation: a server that
//! never loaded or loaded twice, one with a step that reads no weights or reads a step that is not
//! older, one that says it read an invocation which it does not show, and one whose invocation has
//! a number out of its plan's range.
use coral_spec::execution::memory::ParamId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::parent;
use coral_spec::model::graph::{EdgeId, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{run_of, steps_read_loaded_weights};
use coral_spec::execution::session::SessionTrace;
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, invocation_args_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::invocations_args_ok;
use vstd::prelude::*;

verus! {

/// Control: **the weights were never loaded**: the graph's first step is one of a request, at
/// another stage than rule `k`'s load.
proof fn control_never_loaded(t: SessionTrace, k: int)
    requires
        t.step_graph.steps.len() > 0 && t.opened.rules.contains_key(k),
        t.step_graph.steps[0].stage != t.opened.rules[k].links.load_stage,
    ensures
        !steps_read_loaded_weights(t) && !release_claim(t),
{
    reveal(steps_read_loaded_weights);
    reveal(release_claim);
}

/// Control: **a step reads no weights that the load made**: step `s` has no parent on rule `k`'s
/// load edge, or one that is not the load.
proof fn control_step_without_weights(t: SessionTrace, k: int, s: StepId)
    requires
        t.opened.rules.contains_key(k) && 0 < s.0 < t.step_graph.steps.len(),
        parent(t.step_graph, s, t.opened.rules[k].links.load_edge) != Some(StepId(0)),
    ensures
        !steps_read_loaded_weights(t) && !release_claim(t),
{
    reveal(steps_read_loaded_weights);
    reveal(release_claim);
}

/// Control: **the weights are loaded a second time**: a later step is of the load stage.
proof fn control_loaded_twice(t: SessionTrace, k: int, s: StepId)
    requires
        t.opened.rules.contains_key(k) && 0 < s.0 < t.step_graph.steps.len(),
        t.step_graph.steps[s.0 as int].stage == t.opened.rules[k].links.load_stage,
    ensures
        !steps_read_loaded_weights(t) && !release_claim(t),
{
    reveal(steps_read_loaded_weights);
    reveal(release_claim);
    if steps_read_loaded_weights(t) {
        assert(parent(t.step_graph, s, t.opened.rules[k].links.load_edge) == Some(StepId(0)));
    }
}

/// Control: **a step reads from a later one**, or from itself: the parent of step `i` on edge `e`
/// is not older.
proof fn control_parent_not_older(t: SessionTrace, i: int, e: EdgeId)
    requires
        0 <= i < t.step_graph.steps.len() && t.step_graph.steps[i].parents.contains_key(e)
            && t.step_graph.steps[i].parents[e].0 >= i,
    ensures
        !steps_read_loaded_weights(t) && !release_claim(t),
{
    reveal(steps_read_loaded_weights);
    reveal(release_claim);
}

/// Control: **the last invocation read is none of the trace's**: `upto` lies past the end, so the
/// run up to it would be of invocations that nobody knows.
proof fn control_read_past_the_end(t: SessionTrace)
    requires
        t.upto >= t.submitted_invocations.len(),
    ensures
        !steps_read_loaded_weights(t) && !release_claim(t),
{
    reveal(steps_read_loaded_weights);
    reveal(release_claim);
}

/// Control: **invocation `n` was given a number that its plan does not take**: parameter `p` is
/// above its largest value. It may be an invocation that nobody read.
proof fn control_number_out_of_range(t: SessionTrace, w: Served, n: int, p: ParamId)
    requires
        run_of(t, w) && 0 <= n < w.r.invocations.len(),
        ({
            let (st, f) = (
                w.r.invocations[n],
                t.opened.d.plans[w.r.invocations[n].plan as int].frame,
            );
            f.params.contains_key(p) && st.args.ints[p] > f.params[p].hi
        }),
    ensures
        !invocations_args_ok(t.opened.d, w.r) && !release_claim(t),
{
    if invocations_args_ok(t.opened.d, w.r) {
        assert(invocation_args_ok(t.opened.d, w.r.invocations[n]));
        assert(args_ok(t.opened.d, w.r.invocations[n].plan, w.r.invocations[n].args));
    }
    reveal(release_claim);
    reveal(run_serves);
}

} // verus!
