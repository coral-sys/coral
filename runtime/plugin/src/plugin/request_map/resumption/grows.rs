//! **The stitched run grows as the run does.**
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::stitch::lemma_one_giver;
#[cfg(verus_keep_ghost)]
use crate::plugin::step_rule::{same_inputs, same_request};

verus! {

/// `w2` is `w` with steps appended: no old step changes its owner, and a run that is new in the
/// table has its first output step among the new steps.
#[verifier::opaque]
spec fn grew(w: Served, w2: Served) -> bool {
    &&& run_extends(w.r, w2.r) && requests_kept(w.m, w2.m)
    &&& forall|q: ReqId| #[trigger]
        w2.m.contains_key(q) && !w.m.contains_key(q) ==> w.r.step_graph.steps.len()
            <= w2.m[q].first_out
    &&& forall|q: ReqId, s: StepId|
        w.m.contains_key(q) && s.0 < w.r.step_graph.steps.len() && #[trigger] w2.m[q].own.contains(
            s,
        ) ==> w.m[q].own.contains(s)
}

/// The first output step of a request is a step of the run, and so is each of its own steps.
proof fn lemma_steps_there(w: Served, q: ReqId)
    requires
        steps_placed(w) && w.m.contains_key(q),
    ensures
        w.m[q].first_out < w.r.step_graph.steps.len(),
        forall|s: StepId| #[trigger] w.m[q].own.contains(s) ==> s.0 < w.r.step_graph.steps.len(),
{
    reveal(steps_placed);
}

/// An old step has the same input chain in the longer run.
proof fn lemma_old_chain(w: Served, w2: Served, l: LinksV, s: StepId)
    requires
        grew(w, w2) && s.0 < w.r.step_graph.steps.len(),
    ensures
        input_chain(w2.r, l, s) == input_chain(w.r, l, s),
{
    reveal(grew);
    reveal(run_extends);
    lemma_chain_extends(w.r.step_graph, w2.r.step_graph, l.input_edge, s);
}

/// The later run that gave an old step is the same.
proof fn lemma_old_gives(
    w: Served,
    w2: Served,
    l: LinksV,
    a: ResumedRuns,
    q: ReqId,
    k: int,
    s: StepId,
)
    requires
        grew(w, w2) && s.0 < w.r.step_graph.steps.len(),
    ensures
        gives(w2, l, a, q, k, s) == gives(w, l, a, q, k, s),
{
    let x = later_of(a, q)[k];
    let c = input_chain(w.r, l, s);
    lemma_old_chain(w, w2, l, s);
    lemma_chain_rises(w.r.step_graph, l.input_edge, s);
    reveal(gives);
    reveal(grew);
    reveal(requests_kept);
    if w.m.contains_key(x.run) {
        assert(w2.m[x.run].own.contains(s) == w.m[x.run].own.contains(s));
    } else if gives(w2, l, a, q, k, s) {
        assert(c[x.first_at()].0 <= c[c.len() - 1].0);
    }
}

/// Which later run gave an old step stays the same (see `lemma_old_gives`).
proof fn lemma_old_giver(w: Served, w2: Served, l: LinksV, a: ResumedRuns, s: StepId)
    requires
        steps_placed(w) && later_right(w, l, a),
        grew(w, w2) && s.0 < w.r.step_graph.steps.len(),
    ensures
        giver_of(w2, l, a, s) == giver_of(w, l, a, s),
        giver_of(w, l, a, s) matches Some(at) ==> gives(w, l, a, at.0, at.1, s),
{
    assert forall|at: (ReqId, int)| #[trigger]
        gives(w2, l, a, at.0, at.1, s) == gives(w, l, a, at.0, at.1, s) by {
        lemma_old_gives(w, w2, l, a, at.0, at.1, s);
    }
    if giver_of(w, l, a, s) is Some {
        let x = giver_of(w, l, a, s)->0;
        assert(gives(w2, l, a, x.0, x.1, s));
        let y = giver_of(w2, l, a, s)->0;
        assert(gives(w2, l, a, y.0, y.1, s));
        lemma_one_giver(w, l, a, s, x, y);
    } else if giver_of(w2, l, a, s) is Some {
        let y = giver_of(w2, l, a, s)->0;
        assert(gives(w2, l, a, y.0, y.1, s));
        assert(gives(w, l, a, y.0, y.1, s));
    }
}

/// An old step that a later run gave has the same parent on each edge of the stitched run.
proof fn lemma_old_behind(
    w: Served,
    w2: Served,
    l: LinksV,
    a: ResumedRuns,
    at: (ReqId, int),
    s: StepId,
    e: EdgeId,
)
    requires
        steps_placed(w) && later_right(w, l, a),
        grew(w, w2) && s.0 < w.r.step_graph.steps.len() && gives(w, l, a, at.0, at.1, s),
    ensures
        stands_behind(w2, l, later_of(a, at.0)[at.1], s, e) == stands_behind(
            w,
            l,
            later_of(a, at.0)[at.1],
            s,
            e,
        ),
{
    let x = later_of(a, at.0)[at.1];
    lemma_old_chain(w, w2, l, s);
    assert(0 <= at.1 < later_of(a, at.0).len()) by {
        reveal(gives);
    }
    assert(x.before[x.first_at()].0 < w.r.step_graph.steps.len()) by {
        reveal(later_right);
        assert(later_at(w, l, a, at.0, at.1));
        reveal(later_at);
        lemma_steps_there(w, at.0);
    }
    assert(w.r.step_graph.steps.is_prefix_of(w2.r.step_graph.steps)) by {
        reveal(grew);
        reveal(run_extends);
    }
    let f = x.before[x.first_at()];
    assert(w2.r.step_graph.steps[f.0 as int] == w.r.step_graph.steps[f.0 as int]);
    assert(w2.r.step_graph.steps[s.0 as int] == w.r.step_graph.steps[s.0 as int]);
}

/// An old step of the stitched run stays as it was.
proof fn lemma_old_step(w: Served, w2: Served, l: LinksV, a: ResumedRuns, s: StepId)
    requires
        steps_placed(w) && later_right(w, l, a),
        grew(w, w2) && s.0 < w.r.step_graph.steps.len(),
    ensures
        s.0 < w2.r.step_graph.steps.len() && stitched_step(w2, l, a, s) == stitched_step(
            w,
            l,
            a,
            s,
        ),
{
    lemma_old_giver(w, w2, l, a, s);
    assert(w.r.step_graph.steps.is_prefix_of(w2.r.step_graph.steps)) by {
        reveal(grew);
        reveal(run_extends);
    }
    assert(w2.r.step_graph.steps[s.0 as int] == w.r.step_graph.steps[s.0 as int]);
    if let Some(at) = giver_of(w, l, a, s) {
        assert forall|e: EdgeId| #[trigger]
            stands_behind(w2, l, later_of(a, at.0)[at.1], s, e) == stands_behind(
                w,
                l,
                later_of(a, at.0)[at.1],
                s,
                e,
            ) by {
            lemma_old_behind(w, w2, l, a, at, s, e);
        }
        assert(stitched_step(w2, l, a, s).parents =~= stitched_step(w, l, a, s).parents);
    }
}

/// The stitched run grows.
proof fn lemma_run_grows(w: Served, w2: Served, l: LinksV, a: ResumedRuns)
    requires
        steps_placed(w) && later_right(w, l, a) && grew(w, w2),
    ensures
        run_extends(stitched(w, l, a).r, stitched(w2, l, a).r),
{
    let (z, z2) = (stitched(w, l, a).r, stitched(w2, l, a).r);
    assert(run_extends(w.r, w2.r)) by {
        reveal(grew);
    }
    reveal(run_extends);
    assert forall|i: int| 0 <= i < z.step_graph.steps.len() implies z2.step_graph.steps[i]
        == #[trigger] z.step_graph.steps[i] by {
        lemma_old_step(w, w2, l, a, StepId(i as nat));
    }
    assert(z.step_graph.steps =~= z2.step_graph.steps.take(z.step_graph.steps.len() as int));
    assert(z.step_graph.steps.is_prefix_of(z2.step_graph.steps));
    assert(same_inputs(z, z2)) by {
        reveal(same_inputs);
    }
}

/// The stitched run's table keeps its requests.
proof fn lemma_table_grows(w: Served, w2: Served, l: LinksV, a: ResumedRuns)
    requires
        steps_placed(w) && grew(w, w2),
    ensures
        requests_kept(stitched(w, l, a).m, stitched(w2, l, a).m),
{
    broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

    let (m, m2) = (stitched(w, l, a).m, stitched(w2, l, a).m);
    assert(requests_kept(w.m, w2.m)) by {
        reveal(grew);
    }
    reveal(requests_kept);
    assert forall|q: ReqId| #[trigger] m.contains_key(q) implies m2.contains_key(q) && same_request(
        m2[q],
        m[q],
    ) && m[q].own.subset_of(m2[q].own) by {
        assert(w.m.contains_key(q) && !is_later(a, q));
        assert(w2.m.contains_key(q));
        assert forall|s: StepId| #[trigger] m[q].own.contains(s) implies m2[q].own.contains(s) by {
            if !w.m[q].own.contains(s) {
                let k = choose|k: int| #[trigger] gives(w, l, a, q, k, s);
                assert(gives(w, l, a, q, k, s));
                assert(s.0 < w.r.step_graph.steps.len()) by {
                    reveal(gives);
                    lemma_steps_there(w, later_of(a, q)[k].run);
                }
                lemma_old_gives(w, w2, l, a, q, k, s);
                assert(gives(w2, l, a, q, k, s));
            }
        }
    }
}

/// What a request had when it was preempted is in the run: its last step is an old one.
proof fn lemma_before_there(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, k: int)
    requires
        steps_placed(w) && later_at(w, l, a, q, k) && !is_later(a, q),
    ensures
        later_of(a, q)[k].before.last().0 < w.r.step_graph.steps.len(),
        stitched(w, l, a).m.contains_key(q),
{
    broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

    let x = later_of(a, q)[k];
    let s = x.before.last();
    reveal(later_at);
    let i = x.outs.len() - 1;
    assert(x.before[x.first_at() + i] == s);
    assert(stitched(w, l, a).m[q].own.contains(s));
    lemma_steps_there(w, q);
    if !w.m[q].own.contains(s) {
        let j = choose|j: int| #[trigger] gives(w, l, a, q, j, s);
        assert(gives(w, l, a, q, j, s));
        reveal(gives);
        lemma_steps_there(w, later_of(a, q)[j].run);
    }
}

/// A later run stays right.
proof fn lemma_later_stays(w: Served, w2: Served, l: LinksV, a: ResumedRuns, q: ReqId, k: int)
    requires
        steps_placed(w) && later_right(w, l, a) && grew(w, w2) && w2.sem == w.sem,
        0 <= k < later_of(a, q).len() && took_delivered(w2, l, later_of(a, q)[k]) && keeps_first(
            w2,
            l,
            later_of(a, q)[k],
        ),
        w2.m.contains_key(later_of(a, q)[k].run) ==> same_text(w2.m, later_of(a, q)[k].run, q),
    ensures
        later_at(w2, l, a, q, k),
{
    let x = later_of(a, q)[k];
    let (z, z2) = (stitched(w, l, a), stitched(w2, l, a));
    assert(later_at(w, l, a, q, k) && !is_later(a, q)) by {
        reveal(later_right);
    }
    lemma_before_there(w, l, a, q, k);
    lemma_run_grows(w, w2, l, a);
    lemma_table_grows(w, w2, l, a);
    assert(run_extends(w.r, w2.r) && requests_kept(w.m, w2.m)) by {
        reveal(grew);
    }
    reveal(later_at);
    assert(w2.m.contains_key(q) && same_request(w2.m[q], w.m[q]) && z.m[q].own.subset_of(
        z2.m[q].own,
    )) by {
        reveal(requests_kept);
    }
    assert(w2.m.contains_key(x.run) ==> x.before.last().0 < w2.m[x.run].first_out) by {
        reveal(grew);
        reveal(requests_kept);
        if w.m.contains_key(x.run) {
            assert(same_request(w2.m[x.run], w.m[x.run]));
        }
    }
    assert(input_chain(z2.r, l, x.before.last()) == input_chain(z.r, l, x.before.last())) by {
        reveal(run_extends);
        lemma_chain_extends(z.r.step_graph, z2.r.step_graph, l.input_edge, x.before.last());
    }
    assert forall|i: int| 0 <= i < x.outs.len() implies z2.m[q].own.contains(
        #[trigger] x.before[x.first_at() + i],
    ) && gave(w2, l, x.before[x.first_at() + i], x.outs[i]) by {
        let s = x.before[x.first_at() + i];
        assert(z.m[q].own.contains(s) && gave(w, l, s, x.outs[i]));
        reveal(gave);
        reveal(run_extends);
        let e = choose|e: int|
            0 <= e < w.r.emitted.len() && (#[trigger] w.r.emitted[e]).value == (ValueId {
                step: s,
                node: l.output,
            }) && x.outs[i].meaning(w.sem.codecs) == Some(w.r.emitted[e].out);
        assert(w2.r.emitted[e] == w.r.emitted[e]);
    }
}

/// **The stitched run grows as the run does**, and its later runs stay right: a run that is new in
/// the table has its first output step among the new steps, no old step changes its owner, and at
/// the places of the delivered tokens the new steps took in these tokens.
pub proof fn lemma_stitched_grows(w: Served, w2: Served, l: LinksV, a: ResumedRuns)
    requires
        later_right(w, l, a) && steps_placed(w),
        w2.sem == w.sem && w2.d == w.d && run_extends(w.r, w2.r) && requests_kept(w.m, w2.m),
        forall|q: ReqId| #[trigger]
            w2.m.contains_key(q) && !w.m.contains_key(q) ==> w.r.step_graph.steps.len()
                <= w2.m[q].first_out,
        forall|q: ReqId, s: StepId|
            w.m.contains_key(q) && s.0 < w.r.step_graph.steps.len()
                && #[trigger] w2.m[q].own.contains(s) ==> w.m[q].own.contains(s),
        forall|q: ReqId, k: int|
            0 <= k < later_of(a, q).len() ==> took_delivered(w2, l, #[trigger] later_of(a, q)[k])
                && keeps_first(w2, l, later_of(a, q)[k]) && (w2.m.contains_key(
                later_of(a, q)[k].run,
            ) ==> same_text(w2.m, later_of(a, q)[k].run, q)),
    ensures
        later_right(w2, l, a),
        run_extends(stitched(w, l, a).r, stitched(w2, l, a).r) && requests_kept(
            stitched(w, l, a).m,
            stitched(w2, l, a).m,
        ),
{
    assert(grew(w, w2)) by {
        reveal(grew);
    }
    lemma_run_grows(w, w2, l, a);
    lemma_table_grows(w, w2, l, a);
    assert forall|q: ReqId, k: int| 0 <= k < later_of(a, q).len() implies #[trigger] later_at(
        w2,
        l,
        a,
        q,
        k,
    ) by {
        assert(took_delivered(w2, l, later_of(a, q)[k]));
        lemma_later_stays(w, w2, l, a, q, k);
    }
    reveal(later_right);
}

/// **A run with the same steps and the same table has the same stitched steps and table**, and its
/// later runs stay right. This is what a call leaves that submits nothing: only records and outputs
/// may be added.
pub proof fn lemma_stitched_still(w: Served, w2: Served, l: LinksV, a: ResumedRuns)
    requires
        later_right(w, l, a) && steps_placed(w),
        w2.sem == w.sem && w2.d == w.d && w2.m == w.m && w2.r.step_graph == w.r.step_graph
            && run_extends(w.r, w2.r),
    ensures
        later_right(w2, l, a),
        stitched(w2, l, a).m == stitched(w, l, a).m && stitched(w2, l, a).r.step_graph == stitched(
            w,
            l,
            a,
        ).r.step_graph,
{
    let (z, z2) = (stitched(w, l, a), stitched(w2, l, a));
    assert(grew(w, w2)) by {
        reveal(grew);
        reveal(requests_kept);
    }
    assert forall|i: int| 0 <= i < z.r.step_graph.steps.len() implies z2.r.step_graph.steps[i]
        == #[trigger] z.r.step_graph.steps[i] by {
        lemma_old_step(w, w2, l, a, StepId(i as nat));
    }
    assert(z2.r.step_graph.steps =~= z.r.step_graph.steps);
    lemma_same_table(w, w2, l, a);
    assert forall|q: ReqId, k: int| 0 <= k < later_of(a, q).len() implies #[trigger] later_at(
        w2,
        l,
        a,
        q,
        k,
    ) by {
        assert(later_at(w, l, a, q, k)) by {
            reveal(later_right);
        }
        lemma_same_words(w, w2, l, a, q, k);
        lemma_later_stays(w, w2, l, a, q, k);
    }
    reveal(later_right);
}

/// The stitched run has the run's steps, each of its stage and computed together with the same
/// ones: only parents differ.
pub proof fn lemma_stitched_steps(w: Served, l: LinksV, a: ResumedRuns)
    ensures
        stitched(w, l, a).r.step_graph.steps.len() == w.r.step_graph.steps.len(),
        forall|i: int|
            0 <= i < w.r.step_graph.steps.len() ==> (#[trigger] stitched(
                w,
                l,
                a,
            ).r.step_graph.steps[i]).last == w.r.step_graph.steps[i].last && stitched(
                w,
                l,
                a,
            ).r.step_graph.steps[i].stage == w.r.step_graph.steps[i].stage,
{
}

/// The stitched run's table is the same.
proof fn lemma_same_table(w: Served, w2: Served, l: LinksV, a: ResumedRuns)
    requires
        steps_placed(w) && grew(w, w2) && w2.m == w.m && w2.r.step_graph == w.r.step_graph,
    ensures
        stitched(w2, l, a).m == stitched(w, l, a).m,
{
    broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

    let (m, m2) = (stitched(w, l, a).m, stitched(w2, l, a).m);
    assert forall|q: ReqId, k: int, s: StepId| #[trigger]
        gives(w2, l, a, q, k, s) == gives(w, l, a, q, k, s) by {
        if s.0 < w.r.step_graph.steps.len() {
            lemma_old_gives(w, w2, l, a, q, k, s);
        } else {
            reveal(gives);
            let p = later_of(a, q)[k].run;
            if w.m.contains_key(p) {
                lemma_steps_there(w, p);
            }
        }
    }
    assert forall|q: ReqId| #[trigger] m.contains_key(q) implies m2[q] == m[q] by {
        assert forall|s: StepId| #[trigger] m2[q].own.contains(s) == m[q].own.contains(s) by {
            if exists|k: int| #[trigger] gives(w, l, a, q, k, s) {
                let k = choose|k: int| #[trigger] gives(w, l, a, q, k, s);
                assert(gives(w2, l, a, q, k, s));
            }
            if exists|k: int| #[trigger] gives(w2, l, a, q, k, s) {
                let k = choose|k: int| #[trigger] gives(w2, l, a, q, k, s);
                assert(gives(w, l, a, q, k, s));
            }
        }
        assert(m2[q].own =~= m[q].own);
    }
    assert(m2 =~= m);
}

/// A later run took in the same tokens, and its steps keep the same parents.
proof fn lemma_same_words(w: Served, w2: Served, l: LinksV, a: ResumedRuns, q: ReqId, k: int)
    requires
        steps_placed(w) && later_at(w, l, a, q, k),
        w2.sem == w.sem && w2.m == w.m && w2.r.step_graph == w.r.step_graph && run_extends(
            w.r,
            w2.r,
        ),
    ensures
        took_delivered(w2, l, later_of(a, q)[k]) && keeps_first(w2, l, later_of(a, q)[k]),
        w2.m.contains_key(later_of(a, q)[k].run) ==> same_text(w2.m, later_of(a, q)[k].run, q),
{
    let x = later_of(a, q)[k];
    reveal(later_at);
    assert(keeps_first(w2, l, x)) by {
        reveal(keeps_first);
    }
    assert(took_delivered(w2, l, x)) by {
        reveal(took_delivered);
        assert(same_inputs(w.r, w2.r)) by {
            reveal(run_extends);
        }
        reveal(same_inputs);
        assert forall|s: StepId| #[trigger]
            w2.m[x.run].own.contains(s) && w2.m.contains_key(x.run) && x.first_at() < input_chain(
                w2.r,
                l,
                s,
            ).len() - 1 <= x.before.len() implies ({
            let (i, id) = (input_chain(w2.r, l, s).len() - 1 - x.first_at(), input_value(l, s));
            &&& w2.r.step_graph.steps[s.0 as int].stage == l.stage && feed_parent(
                w2.r.step_graph,
                l,
                s,
            ) is None
            &&& w2.r.engine_fed.contains(id) && w2.r.ingress.contains_key(id) && x.outs[i
                - 1].meaning(w2.sem.codecs) == Some(w2.r.ingress[id])
        }) by {
            lemma_steps_there(w, x.run);
            assert(w.m[x.run].own.contains(s));
            assert(input_value(l, s).step.0 < w.r.step_graph.steps.len());
        }
    }
}

} // verus!
