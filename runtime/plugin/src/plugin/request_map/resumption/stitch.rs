//! **The stitched run is the run where no request was preempted, and preempting one changes nothing
//! of it.**
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;

verus! {

/// **With no later run the stitched run is the run itself.** So nothing changes for a session that
/// preempts no request.
pub proof fn lemma_stitched_none(w: Served, l: LinksV, a: ResumedRuns)
    requires
        forall|q: ReqId| #[trigger] later_of(a, q).len() == 0,
    ensures
        stitched(w, l, a) == w,
        later_right(w, l, a),
{
    broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

    reveal(gives);
    reveal(is_later);
    reveal(later_right);
    let z = stitched(w, l, a);
    assert forall|q: ReqId, k: int, s: StepId| !#[trigger] gives(w, l, a, q, k, s) by {
        assert(later_of(a, q).len() == 0);
    }
    assert forall|i: int|
        0 <= i < w.r.step_graph.steps.len() implies #[trigger] z.r.step_graph.steps[i]
        == w.r.step_graph.steps[i] by {
        assert(giver_of(w, l, a, StepId(i as nat)) is None);
    }
    assert(z.r.step_graph.steps =~= w.r.step_graph.steps);
    assert forall|q: ReqId| !#[trigger] is_later(a, q) by {
        assert(forall|p: ReqId| #[trigger] later_of(a, p).len() == 0);
    }
    assert forall|q: ReqId| #[trigger] w.m.contains_key(q) implies z.m.contains_key(q) && z.m[q]
        == w.m[q] by {
        assert(!is_later(a, q));
        assert(z.m[q].own =~= w.m[q].own);
    }
    assert(z.m =~= w.m);
}

/// **Only one later run gives a step**: two runs own no step in common, and a run is of one
/// request.
pub proof fn lemma_one_giver(
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    s: StepId,
    at: (ReqId, int),
    to: (ReqId, int),
)
    requires
        steps_placed(w) && later_right(w, l, a),
        gives(w, l, a, at.0, at.1, s) && gives(w, l, a, to.0, to.1, s),
    ensures
        at == to,
{
    reveal(gives);
    reveal(steps_placed);
    reveal(owned_once);
    reveal(later_right);
    let (x, y) = (later_of(a, at.0)[at.1], later_of(a, to.0)[to.1]);
    assert(w.m[x.run].own.contains(s) && w.m[y.run].own.contains(s));
    assert(x.run == y.run);
}

/// The later runs of each request with one more of `q`.
pub proof fn lemma_one_more(a: ResumedRuns, q: ReqId, x: ResumedRun)
    ensures
        ({
            let b = a.insert(q, later_of(a, q).push(x));
            &&& later_of(b, q) == later_of(a, q).push(x)
            &&& forall|p: ReqId| p != q ==> #[trigger] later_of(b, p) == later_of(a, p)
            &&& forall|p: ReqId| #[trigger] is_later(b, p) <==> is_later(a, p) || p == x.run
        }),
{
    broadcast use vstd::map::group_map_lemmas;

    let b = a.insert(q, later_of(a, q).push(x));
    let n = later_of(a, q).len() as int;
    assert(later_of(b, q) == later_of(a, q).push(x));
    assert forall|p: ReqId| p != q implies #[trigger] later_of(b, p) == later_of(a, p) by {}
    assert forall|p: ReqId| #[trigger] is_later(b, p) <==> is_later(a, p) || p == x.run by {
        reveal(is_later);
        assert(later_of(b, q)[n].run == x.run);
        if is_later(a, p) {
            let (o, k) = choose|o: ReqId, k: int|
                0 <= k < later_of(a, o).len() && (#[trigger] later_of(a, o)[k]).run == p;
            assert(later_of(b, o)[k].run == p);
        }
        if is_later(b, p) {
            let (o, k) = choose|o: ReqId, k: int|
                0 <= k < later_of(b, o).len() && (#[trigger] later_of(b, o)[k]).run == p;
            if !(o == q && k == n) {
                assert(later_of(a, o)[k].run == p);
            }
        }
    }
}

/// A later run that has no step so far gives none, so the stitched run is the same.
proof fn lemma_one_more_stitched(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, x: ResumedRun)
    requires
        steps_placed(w) && later_right(w, l, a) && !w.m.contains_key(x.run),
    ensures
        stitched(w, l, a.insert(q, later_of(a, q).push(x))) == stitched(w, l, a),
{
    broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

    let b = a.insert(q, later_of(a, q).push(x));
    let (z, y) = (stitched(w, l, a), stitched(w, l, b));
    lemma_one_more(a, q, x);
    assert forall|p: ReqId, k: int, s: StepId| #[trigger]
        gives(w, l, b, p, k, s) == gives(w, l, a, p, k, s) by {
        reveal(gives);
    }
    assert forall|i: int|
        0 <= i < w.r.step_graph.steps.len() implies #[trigger] y.r.step_graph.steps[i]
        == z.r.step_graph.steps[i] by {
        let s = StepId(i as nat);
        if giver_of(w, l, a, s) is Some {
            let at = giver_of(w, l, a, s)->0;
            assert(gives(w, l, a, at.0, at.1, s));
            assert(gives(w, l, b, at.0, at.1, s));
            let to = giver_of(w, l, b, s)->0;
            assert(gives(w, l, b, to.0, to.1, s));
            assert(gives(w, l, a, to.0, to.1, s));
            lemma_one_giver(w, l, a, s, at, to);
            assert(later_of(b, at.0)[at.1] == later_of(a, at.0)[at.1]) by {
                reveal(gives);
            }
        } else {
            assert forall|at: (ReqId, int)| !#[trigger] gives(w, l, b, at.0, at.1, s) by {
                assert(!gives(w, l, a, at.0, at.1, s));
            }
        }
    }
    assert(y.r.step_graph.steps =~= z.r.step_graph.steps);
    assert forall|p: ReqId| #[trigger] w.m.contains_key(p) && !is_later(a, p) implies y.m[p]
        == z.m[p] by {
        assert(!is_later(b, p));
        assert forall|s: StepId| #[trigger] y.m[p].own.contains(s) == z.m[p].own.contains(s) by {
            if exists|k: int| #[trigger] gives(w, l, a, p, k, s) {
                let k = choose|k: int| #[trigger] gives(w, l, a, p, k, s);
                assert(gives(w, l, b, p, k, s));
            }
            if exists|k: int| #[trigger] gives(w, l, b, p, k, s) {
                let k = choose|k: int| #[trigger] gives(w, l, b, p, k, s);
                assert(gives(w, l, a, p, k, s));
            }
        }
        assert(y.m[p].own =~= z.m[p].own);
    }
    assert forall|p: ReqId| #[trigger] y.m.contains_key(p) == z.m.contains_key(p) by {
        assert(is_later(b, p) == (is_later(a, p) || p == x.run));
    }
    assert(y.m =~= z.m);
}

/// **Preempting a request changes nothing of the stitched run**: the new number has no step so far.
pub proof fn lemma_preempt(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, x: ResumedRun)
    requires
        steps_placed(w) && later_right(w, l, a) && !is_later(a, q) && !is_later(a, x.run) && x.run
            != q && !w.m.contains_key(x.run) && later_of(a, x.run).len() == 0,
        w.m.contains_key(q) && x.outs.len() > 0 && 0 <= x.first_at() && x.first_at() + 1
            == input_tokens(w.m[q].input).len(),
        x.before == input_chain(stitched(w, l, a).r, l, x.before.last()) && x.before[x.first_at()]
            == StepId(w.m[q].first_out),
        forall|i: int|
            0 <= i < x.outs.len() ==> stitched(w, l, a).m[q].own.contains(
                #[trigger] x.before[x.first_at() + i],
            ) && gave(w, l, x.before[x.first_at() + i], x.outs[i]),
        later_of(a, q).len() > 0 ==> later_of(a, q).last().before.is_prefix_of(x.before),
    ensures
        stitched(w, l, a.insert(q, later_of(a, q).push(x))) == stitched(w, l, a),
        later_right(w, l, a.insert(q, later_of(a, q).push(x))),
{
    let b = a.insert(q, later_of(a, q).push(x));
    let n = later_of(a, q).len() as int;
    lemma_one_more(a, q, x);
    lemma_one_more_stitched(w, l, a, q, x);
    assert(forall|p: ReqId, k: int|
        0 <= k < later_of(a, p).len() ==> #[trigger] later_at(w, l, a, p, k)) by {
        reveal(later_right);
    }
    assert forall|p: ReqId, k: int| 0 <= k < later_of(b, p).len() implies #[trigger] later_at(
        w,
        l,
        b,
        p,
        k,
    ) by {
        if p == q && k == n {
            assert(took_delivered(w, l, x)) by {
                reveal(took_delivered);
            }
            assert(keeps_first(w, l, x)) by {
                reveal(keeps_first);
            }
            assert(k > 0 ==> later_of(b, q)[k - 1] == later_of(a, q).last());
        } else {
            assert(later_at(w, l, a, p, k));
            assert(later_of(b, p)[k] == later_of(a, p)[k]);
            assert(k > 0 ==> later_of(b, p)[k - 1] == later_of(a, p)[k - 1]);
        }
        reveal(later_at);
    }
    assert forall|p: ReqId| #[trigger] later_of(b, p).len() > 0 implies !is_later(b, p) by {
        reveal(later_right);
        if p != q {
            assert(later_of(b, p) == later_of(a, p));
        }
    }
    assert forall|p: ReqId, k: int, o: ReqId, j: int|
        0 <= k < later_of(b, p).len() && 0 <= j < later_of(b, o).len() && (#[trigger] later_of(
            b,
            p,
        )[k]).run == (#[trigger] later_of(b, o)[j]).run implies p == o && k == j by {
        reveal(later_right);
        reveal(is_later);
        if !(p == q && k == n) {
            assert(later_of(b, p)[k] == later_of(a, p)[k]);
        }
        if !(o == q && j == n) {
            assert(later_of(b, o)[j] == later_of(a, o)[j]);
        }
    }
    reveal(later_right);
}

} // verus!
