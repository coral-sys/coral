//! **The stitched run is cut as the run is.**
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::plugin::step_rule::{same_inputs, same_request};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::step_graph_extends;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::in_invocation;
#[cfg(verus_keep_ghost)]
use super::stitch::lemma_one_giver;

verus! {

/// `w2` is run `w` cut to its first steps, and every request that was preempted had its tokens
/// before the cut.
#[verifier::opaque]
spec fn cut_of(w: Served, w2: Served, l: LinksV, a: ResumedRuns) -> bool {
    let n = w2.r.step_graph.steps.len();
    &&& later_right(w, l, a) && steps_placed(w)
    &&& w2.sem == w.sem && w2.d == w.d && step_graph_extends(w2.r.step_graph, w.r.step_graph)
        && same_inputs(w2.r, w.r) && w2.m == requests_before_step(w.m, n)
    &&& forall|q: ReqId, k: int|
        0 <= k < later_of(a, q).len() ==> (#[trigger] later_of(a, q)[k]).before.last().0 < n
}

/// A step that is left after the cut has the same input chain.
proof fn lemma_chain_cut(w: Served, w2: Served, l: LinksV, a: ResumedRuns, s: StepId)
    requires
        cut_of(w, w2, l, a) && s.0 < w2.r.step_graph.steps.len(),
    ensures
        input_chain(w2.r, l, s) == input_chain(w.r, l, s),
{
    reveal(cut_of);
    lemma_chain_extends(w2.r.step_graph, w.r.step_graph, l.input_edge, s);
}

/// **A step that is left after the cut was given by the same later run.** The first output step of
/// that run is on the step's chain, so it is left too.
proof fn lemma_gives_cut(
    w: Served,
    w2: Served,
    l: LinksV,
    a: ResumedRuns,
    q: ReqId,
    k: int,
    s: StepId,
)
    requires
        cut_of(w, w2, l, a) && s.0 < w2.r.step_graph.steps.len(),
    ensures
        gives(w2, l, a, q, k, s) == gives(w, l, a, q, k, s),
{
    let n = w2.r.step_graph.steps.len();
    let (x, c) = (later_of(a, q)[k], input_chain(w.r, l, s));
    lemma_chain_cut(w, w2, l, a, s);
    lemma_map_upto(w.m, n);
    lemma_chain_rises(w.r.step_graph, l.input_edge, s);
    assert(w2.m == requests_before_step(w.m, n)) by {
        reveal(cut_of);
    }
    reveal(gives);
    if gives(w, l, a, q, k, s) {
        assert(c[x.first_at()].0 < c[c.len() - 1].0);
        assert(w2.m.contains_key(x.run));
        assert(w2.m[x.run].own.contains(s));
        assert(w2.m[x.run].first_out == w.m[x.run].first_out);
    }
    if gives(w2, l, a, q, k, s) {
        assert(w.m.contains_key(x.run) && w.m[x.run].own.contains(s));
        assert(w2.m[x.run].first_out == w.m[x.run].first_out);
    }
}

/// The chain that a later run was noted with consists of steps that are left after the cut.
proof fn lemma_before_cut(
    w: Served,
    w2: Served,
    l: LinksV,
    a: ResumedRuns,
    q: ReqId,
    k: int,
    i: int,
)
    requires
        cut_of(w, w2, l, a) && 0 <= k < later_of(a, q).len() && 0 <= i < later_of(
            a,
            q,
        )[k].before.len(),
    ensures
        later_of(a, q)[k].before[i].0 < w2.r.step_graph.steps.len(),
{
    reveal(cut_of);
    reveal(later_right);
    let (x, z) = (later_of(a, q)[k], stitched(w, l, a));
    assert(later_at(w, l, a, q, k));
    assert(x.before == input_chain(z.r, l, x.before.last())) by {
        reveal(later_at);
    }
    lemma_chain_rises(z.r.step_graph, l.input_edge, x.before.last());
    if i < x.before.len() - 1 {
        assert(x.before[i].0 < x.before[x.before.len() - 1].0);
    }
}

/// A step that is left after the cut is the same in the stitched run.
proof fn lemma_step_cut(w: Served, w2: Served, l: LinksV, a: ResumedRuns, s: StepId)
    requires
        cut_of(w, w2, l, a) && s.0 < w2.r.step_graph.steps.len(),
    ensures
        stitched_step(w2, l, a, s) == stitched_step(w, l, a, s),
{
    let (d, d2) = (w.r.step_graph, w2.r.step_graph);
    assert(step_graph_extends(d2, d) && later_right(w, l, a) && steps_placed(w)) by {
        reveal(cut_of);
    }
    assert(d2.steps[s.0 as int] == d.steps[s.0 as int]);
    assert forall|at: (ReqId, int)| #[trigger]
        gives(w2, l, a, at.0, at.1, s) == gives(w, l, a, at.0, at.1, s) by {
        lemma_gives_cut(w, w2, l, a, at.0, at.1, s);
    }
    if giver_of(w, l, a, s) is Some {
        let at = giver_of(w, l, a, s)->0;
        assert(gives(w, l, a, at.0, at.1, s));
        assert(gives(w2, l, a, at.0, at.1, s));
        let to = giver_of(w2, l, a, s)->0;
        assert(gives(w2, l, a, to.0, to.1, s));
        assert(gives(w, l, a, to.0, to.1, s));
        lemma_one_giver(w, l, a, s, at, to);
        let x = later_of(a, at.0)[at.1];
        assert(0 <= at.1 < later_of(a, at.0).len() && 0 <= x.first_at() < x.before.len()) by {
            reveal(gives);
        }
        lemma_chain_cut(w, w2, l, a, s);
        lemma_before_cut(w, w2, l, a, at.0, at.1, x.first_at());
        let b = x.before[x.first_at()];
        assert(d2.steps[b.0 as int] == d.steps[b.0 as int]);
        assert forall|e: EdgeId| #[trigger]
            stands_behind(w2, l, x, s, e) == stands_behind(w, l, x, s, e) by {
            assert(parent(d2, s, e) == parent(d, s, e));
            assert(parent(d2, b, e) == parent(d, b, e));
        }
        assert(stitched_step(w2, l, a, s).parents =~= stitched_step(w, l, a, s).parents);
    } else {
        assert forall|at: (ReqId, int)| !#[trigger] gives(w2, l, a, at.0, at.1, s) by {
            assert(!gives(w, l, a, at.0, at.1, s));
        }
    }
}

/// The steps of the stitched run are cut with those of the run.
proof fn lemma_step_graph_cut(w: Served, w2: Served, l: LinksV, a: ResumedRuns)
    requires
        cut_of(w, w2, l, a),
    ensures
        step_graph_extends(stitched(w2, l, a).r.step_graph, stitched(w, l, a).r.step_graph),
        stitched(w2, l, a).r.step_graph.steps.len() == w2.r.step_graph.steps.len(),
{
    let (z, z2) = (stitched(w, l, a), stitched(w2, l, a));
    let n = w2.r.step_graph.steps.len();
    assert(n <= w.r.step_graph.steps.len()) by {
        reveal(cut_of);
    }
    assert forall|i: int| 0 <= i < n implies #[trigger] z2.r.step_graph.steps[i]
        == z.r.step_graph.steps[i] by {
        lemma_step_cut(w, w2, l, a, StepId(i as nat));
    }
    assert(z2.r.step_graph.steps =~= z.r.step_graph.steps.take(n as int));
}

/// The table of the stitched run is cut too, and a request keeps each step that is left.
proof fn lemma_table_cut(w: Served, w2: Served, l: LinksV, a: ResumedRuns)
    requires
        cut_of(w, w2, l, a),
    ensures
        requests_cut(stitched(w, l, a).m, stitched(w2, l, a).m),
        forall|q: ReqId, s: StepId|
            w2.m.contains_key(q) && s.0 < w2.r.step_graph.steps.len() && stitched(
                w,
                l,
                a,
            ).m.contains_key(q) && stitched(w, l, a).m[q].own.contains(s) ==> #[trigger] stitched(
                w2,
                l,
                a,
            ).m[q].own.contains(s),
{
    broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

    let (z, z2) = (stitched(w, l, a), stitched(w2, l, a));
    let n = w2.r.step_graph.steps.len();
    lemma_map_upto(w.m, n);
    assert(w2.m == requests_before_step(w.m, n) && n <= w.r.step_graph.steps.len()) by {
        reveal(cut_of);
    }
    assert forall|q: ReqId| #[trigger] z2.m.contains_key(q) implies z.m.contains_key(q)
        && same_request(z2.m[q], z.m[q]) && z2.m[q].own.subset_of(z.m[q].own) by {
        assert(w2.m.contains_key(q) && !is_later(a, q));
        assert(w.m.contains_key(q));
        assert forall|s: StepId| #[trigger] z2.m[q].own.contains(s) implies z.m[q].own.contains(
            s,
        ) by {
            if !w2.m[q].own.contains(s) {
                let k = choose|k: int| #[trigger] gives(w2, l, a, q, k, s);
                assert(gives(w2, l, a, q, k, s));
                assert(s.0 < n) by {
                    reveal(gives);
                }
                lemma_gives_cut(w, w2, l, a, q, k, s);
                assert(gives(w, l, a, q, k, s));
            }
        }
    }
    assert(requests_cut(z.m, z2.m)) by {
        reveal(requests_cut);
    }
    assert forall|q: ReqId, s: StepId|
        w2.m.contains_key(q) && s.0 < n && z.m.contains_key(q) && z.m[q].own.contains(
            s,
        ) implies #[trigger] z2.m[q].own.contains(s) by {
        assert(z2.m.contains_key(q));
        if !w.m[q].own.contains(s) {
            let k = choose|k: int| #[trigger] gives(w, l, a, q, k, s);
            assert(gives(w, l, a, q, k, s));
            lemma_gives_cut(w, w2, l, a, q, k, s);
            assert(gives(w2, l, a, q, k, s));
        }
    }
}

/// A later run took in the delivered tokens at each step that is left.
proof fn lemma_took_cut(w: Served, w2: Served, l: LinksV, a: ResumedRuns, x: ResumedRun)
    requires
        cut_of(w, w2, l, a) && took_delivered(w, l, x),
    ensures
        took_delivered(w2, l, x),
{
    let n = w2.r.step_graph.steps.len();
    lemma_map_upto(w.m, n);
    assert(w2.m == requests_before_step(w.m, n) && step_graph_extends(
        w2.r.step_graph,
        w.r.step_graph,
    ) && same_inputs(w2.r, w.r) && w2.sem == w.sem) by {
        reveal(cut_of);
    }
    reveal(took_delivered);
    assert forall|s: StepId| #[trigger]
        w2.m[x.run].own.contains(s) && w2.m.contains_key(x.run) && x.first_at() < input_chain(
            w2.r,
            l,
            s,
        ).len() - 1 <= x.before.len() implies {
        let (i, id) = (input_chain(w2.r, l, s).len() - 1 - x.first_at(), input_value(l, s));
        &&& w2.r.step_graph.steps[s.0 as int].stage == l.stage && feed_parent(
            w2.r.step_graph,
            l,
            s,
        ) is None
        &&& w2.r.engine_fed.contains(id) && w2.r.ingress.contains_key(id) && x.outs[i - 1].meaning(
            w2.sem.codecs,
        ) == Some(w2.r.ingress[id])
    } by {
        assert(w.m.contains_key(x.run) && w.m[x.run].own.contains(s) && s.0 < n);
        lemma_chain_cut(w, w2, l, a, s);
        assert(w2.r.step_graph.steps[s.0 as int] == w.r.step_graph.steps[s.0 as int]);
        reveal(same_inputs);
        let id = input_value(l, s);
        assert(w2.r.ingress.contains_key(id) == w.r.ingress.contains_key(id));
    }
}

/// Each step that is left keeps the parents of its run's first output step.
proof fn lemma_keeps_cut(w: Served, w2: Served, l: LinksV, a: ResumedRuns, x: ResumedRun)
    requires
        cut_of(w, w2, l, a) && keeps_first(w, l, x),
    ensures
        keeps_first(w2, l, x),
{
    let (d, d2) = (w.r.step_graph, w2.r.step_graph);
    let n = d2.steps.len();
    lemma_map_upto(w.m, n);
    assert(w2.m == requests_before_step(w.m, n) && step_graph_extends(d2, d)) by {
        reveal(cut_of);
    }
    reveal(keeps_first);
    assert forall|s: StepId| #[trigger]
        w2.m[x.run].own.contains(s) && w2.m.contains_key(x.run) && x.first_at() < input_chain(
            w2.r,
            l,
            s,
        ).len() - 1 implies keeps_parents(d2, s, StepId(w2.m[x.run].first_out), l.kept) by {
        let f = StepId(w.m[x.run].first_out);
        assert(w.m.contains_key(x.run) && w.m[x.run].own.contains(s) && s.0 < n && f.0 < n);
        lemma_chain_cut(w, w2, l, a, s);
        assert(keeps_parents(d, s, f, l.kept));
        assert(d2.steps[s.0 as int] == d.steps[s.0 as int] && d2.steps[f.0 as int]
            == d.steps[f.0 as int]);
        assert(forall|e: EdgeId| #[trigger]
            parent(d2, s, e) == parent(d, s, e) && parent(d2, f, e) == parent(d, f, e));
        reveal(keeps_parents);
    }
}

/// Each later run is right in the cut run.
proof fn lemma_later_cut(w: Served, w2: Served, l: LinksV, a: ResumedRuns, q: ReqId, k: int)
    requires
        cut_of(w, w2, l, a) && 0 <= k < later_of(a, q).len(),
        forall|i: int|
            0 <= i < later_of(a, q)[k].outs.len() ==> gave(
                w2,
                l,
                later_of(a, q)[k].before[later_of(a, q)[k].first_at() + i],
                #[trigger] later_of(a, q)[k].outs[i],
            ),
    ensures
        later_at(w2, l, a, q, k),
{
    let n = w2.r.step_graph.steps.len();
    let (x, z, z2) = (later_of(a, q)[k], stitched(w, l, a), stitched(w2, l, a));
    let last = x.before.last();
    reveal(later_at);
    assert(later_at(w, l, a, q, k) && !is_later(a, q) && w2.m == requests_before_step(w.m, n)) by {
        reveal(cut_of);
        reveal(later_right);
        assert(later_of(a, q).len() > 0);
    }
    lemma_map_upto(w.m, n);
    lemma_before_cut(w, w2, l, a, q, k, x.first_at());
    lemma_before_cut(w, w2, l, a, q, k, x.before.len() - 1);
    lemma_step_graph_cut(w, w2, l, a);
    lemma_table_cut(w, w2, l, a);
    lemma_chain_extends(z2.r.step_graph, z.r.step_graph, l.input_edge, last);
    lemma_took_cut(w, w2, l, a, x);
    lemma_keeps_cut(w, w2, l, a, x);
    assert(w2.m.contains_key(q) && w2.m[q].input == w.m[q].input && w2.m[q].first_out
        == w.m[q].first_out);
    assert(w2.m.contains_key(x.run) ==> w.m.contains_key(x.run) && w2.m[x.run].first_out
        == w.m[x.run].first_out);
    assert(z.m.contains_key(q));
    assert forall|i: int| 0 <= i < x.outs.len() implies z2.m[q].own.contains(
        #[trigger] x.before[x.first_at() + i],
    ) && gave(w2, l, x.before[x.first_at() + i], x.outs[i]) by {
        lemma_before_cut(w, w2, l, a, q, k, x.first_at() + i);
        assert(z.m[q].own.contains(x.before[x.first_at() + i]));
        assert(gave(w2, l, x.before[x.first_at() + i], x.outs[i]));
    }
}

/// **The stitched run is cut as the run is**, at a record before which every request that was
/// preempted had its tokens.
pub proof fn lemma_stitched_cut(w: Served, w2: Served, l: LinksV, a: ResumedRuns, f: nat)
    requires
        later_right(w, l, a) && steps_placed(w) && step_graph_wf(w.r.step_graph),
        w2.sem == w.sem && w2.d == w.d && run_below(w.r, w2.r, f) && w2.m == requests_before_step(
            w.m,
            w2.r.step_graph.steps.len(),
        ),
        forall|q: ReqId, k: int|
            0 <= k < later_of(a, q).len() ==> (#[trigger] later_of(a, q)[k]).before.last().0
                < w2.r.step_graph.steps.len(),
        forall|q: ReqId, k: int, i: int|
            0 <= k < later_of(a, q).len() && 0 <= i < later_of(a, q)[k].outs.len() ==> gave(
                w2,
                l,
                later_of(a, q)[k].before[later_of(a, q)[k].first_at() + i],
                #[trigger] later_of(a, q)[k].outs[i],
            ),
    ensures
        run_below(stitched(w, l, a).r, stitched(w2, l, a).r, f) && requests_cut(
            stitched(w, l, a).m,
            stitched(w2, l, a).m,
        ),
        later_right(w2, l, a),
        forall|q: ReqId, s: StepId|
            w2.m.contains_key(q) && s.0 < w2.r.step_graph.steps.len() && stitched(
                w,
                l,
                a,
            ).m.contains_key(q) && stitched(w, l, a).m[q].own.contains(s) ==> #[trigger] stitched(
                w2,
                l,
                a,
            ).m[q].own.contains(s),
{
    let (z, z2) = (stitched(w, l, a), stitched(w2, l, a));
    assert(cut_of(w, w2, l, a)) by {
        reveal(run_below);
        reveal(cut_of);
    }
    lemma_step_graph_cut(w, w2, l, a);
    lemma_table_cut(w, w2, l, a);
    assert(run_below(z.r, z2.r, f)) by {
        reveal(run_below);
        assert forall|k: int, s: StepId| #[trigger] in_invocation(z2.r, k, s) implies s.0
            < z2.r.step_graph.steps.len() by {
            assert(in_invocation(w2.r, k, s));
        }
        assert forall|k: int, s: StepId| f <= k && #[trigger] in_invocation(z.r, k, s) implies s.0
            >= z2.r.step_graph.steps.len() by {
            assert(in_invocation(w.r, k, s));
        }
        assert(same_inputs(z2.r, z.r)) by {
            reveal(same_inputs);
        }
    }
    assert forall|q: ReqId, k: int| 0 <= k < later_of(a, q).len() implies #[trigger] later_at(
        w2,
        l,
        a,
        q,
        k,
    ) by {
        lemma_later_cut(w, w2, l, a, q, k);
    }
    reveal(later_right);
}

} // verus!
