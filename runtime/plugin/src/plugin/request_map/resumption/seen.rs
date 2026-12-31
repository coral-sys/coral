//! **A step of the stitched run, for a caller that notes its output**: whose it is there, and what
//! stands before it.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::stitch::lemma_one_giver;

verus! {

/// **A step that later run `at` gave**: it is the client's own. Where it took in the last of the
/// delivered tokens, it comes after the step that gave the last token before that run; otherwise
/// after the one that it has as its parent. `e`: an edge on which it has the parent that it has on
/// the input edge, or none; and on a kept edge neither it nor the client's first output step has
/// one, since a step that gives an output reads no value.
pub proof fn lemma_given_seen(
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    at: (ReqId, int),
    s: StepId,
    e: EdgeId,
)
    requires
        steps_placed(w) && later_right(w, l, a) && gives(w, l, a, at.0, at.1, s),
        l.kept.contains(e) && e != l.input_edge ==> parent(w.r.step_graph, s, e) is None && parent(
            w.r.step_graph,
            StepId(w.m[at.0].first_out),
            e,
        ) is None,
        parent(w.r.step_graph, s, e) is Some ==> parent(w.r.step_graph, s, e) == parent(
            w.r.step_graph,
            s,
            l.input_edge,
        ),
    ensures
        ({
            let (x, z) = (later_of(a, at.0)[at.1], stitched(w, l, a));
            &&& z.m.contains_key(at.0) && z.m[at.0].own.contains(s)
            &&& parent(z.r.step_graph, s, e) == if parent(w.r.step_graph, s, e) is Some
                && input_chain(w.r, l, s).len() == x.before.len() + 1 {
                Some(x.before.last())
            } else {
                parent(w.r.step_graph, s, e)
            }
        }),
{
    let (q, k, d, i) = (at.0, at.1, w.r.step_graph, l.input_edge);
    let (x, z, c) = (later_of(a, q)[k], stitched(w, l, a), input_chain(w.r, l, s));
    reveal(gives);
    reveal(steps_placed);
    reveal(later_right);
    reveal(later_at);
    assert(later_at(w, l, a, q, k) && !is_later(a, q));
    assert(giver_of(w, l, a, s) == Some(at)) by {
        assert(gives(w, l, a, at.0, at.1, s));
        let to = choose|to: (ReqId, int)| #[trigger] gives(w, l, a, to.0, to.1, s);
        lemma_one_giver(w, l, a, s, at, to);
    }
    assert(StepId(s.0 as int as nat) == s && z.r.step_graph.steps[s.0 as int] == stitched_step(
        w,
        l,
        a,
        s,
    ));
    assert(w.m.dom().filter(|p: ReqId| !is_later(a, p)).contains(q));
    if l.kept.contains(e) && e != i {
        assert(x.before[x.first_at()] == StepId(w.m[q].first_out));
    } else if parent(d, s, e) is Some {
        // The chain runs up to `s`, each step right after the one before it.
        let p = parent(d, s, i)->0;
        lemma_chain_rises(d, i, s);
        lemma_chain_step(d, i, s, p);
        lemma_chain_rises(d, i, p);
        let n = c.len() as int;
        assert(c[n - 2] == p && c[n - 1] == s);
        assert(c[x.first_at()].0 <= p.0);
        if n == x.before.len() + 1 {
            assert(c[x.before.len() - 1] == p);
            let j = choose|j: int| 0 <= j < x.before.len() && #[trigger] c[j] == p;
            assert(j == x.before.len() - 1);
            assert(x.before.last().0 < s.0);
        } else {
            assert forall|j: int| 0 <= j < x.before.len() implies #[trigger] c[j] != p by {
                assert(c[j].0 < c[n - 2].0);
            }
        }
    }
}

/// **A step of a run that is no later run** has the same owner and the same parents in the stitched
/// run.
pub proof fn lemma_own_seen(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, s: StepId)
    requires
        steps_placed(w) && w.m.contains_key(q) && !is_later(a, q) && w.m[q].own.contains(s),
    ensures
        ({
            let z = stitched(w, l, a);
            &&& z.m.contains_key(q) && z.m[q].own.contains(s) && z.m[q].first_out
                == w.m[q].first_out
            &&& s.0 < w.r.step_graph.steps.len() && z.r.step_graph.steps[s.0 as int]
                == w.r.step_graph.steps[s.0 as int]
            &&& forall|e: EdgeId| #[trigger]
                parent(z.r.step_graph, s, e) == parent(w.r.step_graph, s, e)
        }),
{
    reveal(steps_placed);
    reveal(owned_once);
    assert forall|at: (ReqId, int)| !#[trigger] gives(w, l, a, at.0, at.1, s) by {
        if gives(w, l, a, at.0, at.1, s) {
            reveal(gives);
            let p = later_of(a, at.0)[at.1].run;
            assert(w.m.contains_key(p) && w.m[p].own.contains(s));
            assert(p == q);
            reveal(is_later);
            assert(later_of(a, at.0)[at.1].run == q);
        }
    }
    assert(StepId(s.0 as int as nat) == s);
    assert(w.m.dom().filter(|p: ReqId| !is_later(a, p)).contains(q));
}

} // verus!
