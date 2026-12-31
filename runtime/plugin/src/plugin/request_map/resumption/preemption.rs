//! **A request is preempted, as its session knows it**: what the later run is noted with is what
//! the request has kept (`steps_kept`, `outputs_kept`), and with it the stitched run stays the same
//! and each later run right. A session has no request map of its whole run, so nothing here asks
//! for one.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::stitch::{lemma_one_more, lemma_preempt};
#[cfg(verus_keep_ghost)]
use crate::plugin::step_rule::{outputs_kept, steps_kept, Deliveries};

verus! {

/// **What a later run was noted with is the beginning of what its request has kept since**: its
/// outputs, and the step that gave the last of them.
#[verifier::opaque]
pub open spec fn kept_noted<S>(a: ResumedRuns, h: Deliveries<S>) -> bool {
    forall|c: ReqId, k: int|
        0 <= k < later_of(a, c).len() ==> {
            let x = #[trigger] later_of(a, c)[k];
            &&& 0 < x.outs.len() <= steps_kept(h, c).len() && x.outs.is_prefix_of(
                outputs_kept(h, c),
            )
            &&& x.before.last() == steps_kept(h, c)[x.outs.len() - 1]
        }
}

/// What a request kept stays, as the first part of what it keeps later.
proof fn lemma_kept_prefix<S>(h: Deliveries<S>, h2: Deliveries<S>, q: ReqId)
    requires
        h.is_prefix_of(h2),
    ensures
        steps_kept(h, q).is_prefix_of(steps_kept(h2, q)) && outputs_kept(h, q).is_prefix_of(
            outputs_kept(h2, q),
        ),
    decreases h2.len(),
{
    if h2.len() == h.len() {
        assert(h2 =~= h);
    } else {
        assert(h.is_prefix_of(h2.drop_last()));
        lemma_kept_prefix(h, h2.drop_last(), q);
    }
}

/// A longer history keeps `kept_noted`.
pub proof fn lemma_kept_noted_grows<S>(a: ResumedRuns, h: Deliveries<S>, h2: Deliveries<S>)
    requires
        kept_noted(a, h) && h.is_prefix_of(h2),
    ensures
        kept_noted(a, h2),
{
    reveal(kept_noted);
    assert forall|c: ReqId, k: int| 0 <= k < later_of(a, c).len() implies ({
        let x = #[trigger] later_of(a, c)[k];
        &&& 0 < x.outs.len() <= steps_kept(h2, c).len() && x.outs.is_prefix_of(outputs_kept(h2, c))
        &&& x.before.last() == steps_kept(h2, c)[x.outs.len() - 1]
    }) by {
        let x = later_of(a, c)[k];
        lemma_kept_prefix(h, h2, c);
        let (s, s2, o, o2) = (
            steps_kept(h, c),
            steps_kept(h2, c),
            outputs_kept(h, c),
            outputs_kept(h2, c),
        );
        assert(s2[x.outs.len() - 1] == s2.subrange(0, s.len() as int)[x.outs.len() - 1]);
        assert(x.outs =~= o2.subrange(0, x.outs.len() as int)) by {
            assert forall|i: int| 0 <= i < x.outs.len() implies x.outs[i] == #[trigger] o2[i] by {
                assert(x.outs[i] == o.subrange(0, x.outs.len() as int)[i]);
                assert(o[i] == o2.subrange(0, o.len() as int)[i]);
            }
        }
    }
}

/// `kept_noted` holds when no request was preempted: there is no note.
pub proof fn lemma_none_noted<S>(a: ResumedRuns, h: Deliveries<S>)
    requires
        forall|q: ReqId| #[trigger] later_of(a, q).len() == 0,
    ensures
        kept_noted(a, h),
{
    reveal(kept_noted);
}

/// `kept_noted` holds with one more later run of `q`, noted with all that `q` has kept.
pub proof fn lemma_kept_noted_more<S>(a: ResumedRuns, h: Deliveries<S>, q: ReqId, x: ResumedRun)
    requires
        kept_noted(a, h),
        x.outs == outputs_kept(h, q) && x.outs.len() == steps_kept(h, q).len() && x.outs.len() > 0,
        x.before.last() == steps_kept(h, q).last(),
    ensures
        kept_noted(a.insert(q, later_of(a, q).push(x)), h),
{
    let b = a.insert(q, later_of(a, q).push(x));
    lemma_one_more(a, q, x);
    reveal(kept_noted);
    assert forall|c: ReqId, k: int| 0 <= k < later_of(b, c).len() implies ({
        let y = #[trigger] later_of(b, c)[k];
        &&& 0 < y.outs.len() <= steps_kept(h, c).len() && y.outs.is_prefix_of(outputs_kept(h, c))
        &&& y.before.last() == steps_kept(h, c)[y.outs.len() - 1]
    }) by {
        if c == q && k == later_of(a, q).len() {
            assert(x.outs =~= outputs_kept(h, q).subrange(0, x.outs.len() as int));
        } else {
            assert(later_of(b, c)[k] == later_of(a, c)[k]);
        }
    }
}

// ---------------------------------------------------------------- Places on the chain
/// The parent of a step that later run `x` gave, on the chain of the stitched run: for its first
/// step there the last step that the run was noted with, otherwise the step's own parent.
proof fn lemma_given_parent(w: Served, l: LinksV, a: ResumedRuns, s: StepId)
    requires
        steps_placed(w) && later_right(w, l, a),
        s.0 < w.r.step_graph.steps.len() && giver_of(w, l, a, s) is Some,
    ensures
        ({
            let (z, at, c) = (stitched(w, l, a), giver_of(w, l, a, s)->0, input_chain(w.r, l, s));
            let x = later_of(a, at.0)[at.1];
            &&& parent(w.r.step_graph, s, l.input_edge) is Some
            &&& if c.len() == x.before.len() + 1 {
                parent(z.r.step_graph, s, l.input_edge) == Some(x.before.last()) && input_chain(
                    z.r,
                    l,
                    x.before.last(),
                ) == x.before
            } else {
                parent(z.r.step_graph, s, l.input_edge) == parent(w.r.step_graph, s, l.input_edge)
            }
        }),
{
    let (z, at, e, d) = (stitched(w, l, a), giver_of(w, l, a, s)->0, l.input_edge, w.r.step_graph);
    let (x, c) = (later_of(a, at.0)[at.1], input_chain(w.r, l, s));
    let b = x.before.len() as int;
    assert(gives(w, l, a, at.0, at.1, s));
    assert(0 <= at.1 < later_of(a, at.0).len() && w.m.contains_key(x.run) && 0 <= x.first_at() < b
        < c.len() && c[x.first_at()] == StepId(w.m[x.run].first_out)) by {
        reveal(gives);
    }
    assert(later_at(w, l, a, at.0, at.1)) by {
        reveal(later_right);
    }
    assert(x.before.last().0 < w.m[x.run].first_out && x.before == input_chain(
        z.r,
        l,
        x.before.last(),
    )) by {
        reveal(later_at);
    }
    if parent(d, s, e) is None {
        lemma_chain_first(d, e, s);
    }
    let t = parent(d, s, e)->0;
    lemma_chain_step(d, e, s, t);
    lemma_chain_rises(d, e, t);
    lemma_chain_rises(d, e, s);
    let n = c.len() - 2;
    assert(c[n] == t && c[n + 1] == s);
    assert(c[x.first_at()].0 < c[n + 1].0);
    assert(StepId(s.0 as int as nat) == s);
    assert(z.r.step_graph.steps[s.0 as int] == stitched_step(w, l, a, s));
    if n < b {
        assert(n == b - 1);
        assert(0 <= n < x.before.len() && c[n] == t);
        let i = choose|i: int| 0 <= i < x.before.len() && #[trigger] c[i] == t;
        assert(i == n) by {
            if i < n {
                assert(c[i].0 < c[n].0);
            }
        }
        assert(stands_behind(w, l, x, s, e) == Some(x.before[n]));
    } else {
        assert forall|i: int| 0 <= i < x.before.len() implies #[trigger] c[i] != t by {
            assert(c[i].0 < c[n].0);
        }
        assert(stands_behind(w, l, x, s, e) == Some(t));
    }
}

/// **A step has the same place in the stitched run**: as many steps stand before it on the chain.
pub proof fn lemma_same_place(w: Served, l: LinksV, a: ResumedRuns, s: StepId)
    requires
        steps_placed(w) && later_right(w, l, a),
    ensures
        input_chain(stitched(w, l, a).r, l, s).len() == input_chain(w.r, l, s).len(),
    decreases s.0,
{
    let (z, e, d) = (stitched(w, l, a), l.input_edge, w.r.step_graph);
    if s.0 >= d.steps.len() {
        lemma_chain_first(d, e, s);
        lemma_chain_first(z.r.step_graph, e, s);
        return;
    }
    if giver_of(w, l, a, s) is Some {
        let at = giver_of(w, l, a, s)->0;
        let x = later_of(a, at.0)[at.1];
        lemma_given_parent(w, l, a, s);
        let t = parent(d, s, e)->0;
        lemma_chain_step(d, e, s, t);
        if input_chain(w.r, l, s).len() == x.before.len() + 1 {
            lemma_chain_step(z.r.step_graph, e, s, x.before.last());
        } else {
            lemma_same_place(w, l, a, t);
            lemma_chain_step(z.r.step_graph, e, s, t);
        }
    } else {
        assert(StepId(s.0 as int as nat) == s);
        assert(z.r.step_graph.steps[s.0 as int] == d.steps[s.0 as int]);
        match parent(d, s, e) {
            Some(t) => {
                lemma_same_place(w, l, a, t);
                lemma_chain_step(d, e, s, t);
                lemma_chain_step(z.r.step_graph, e, s, t);
            },
            None => {
                lemma_chain_first(d, e, s);
                lemma_chain_first(z.r.step_graph, e, s);
            },
        }
    }
}

/// The steps of a chain that goes on over the input edge come one right after the other on it.
proof fn lemma_steps_stand(
    z: Served,
    l: LinksV,
    valid: ISet<TensorDataV>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
    i: int,
)
    requires
        chain_ok(z, l, valid, q, c, outs) && 0 <= i < c.len(),
        l.across == l.input_edge && l.within == l.input_edge,
    ensures
        input_chain(z.r, l, c[i]) == input_chain(z.r, l, c[0]).drop_last() + c.take(i + 1),
    decreases i,
{
    let e = l.input_edge;
    lemma_chain_rises(z.r.step_graph, e, c[0]);
    if i == 0 {
        assert(input_chain(z.r, l, c[0]) =~= input_chain(z.r, l, c[0]).drop_last() + c.take(1));
    } else {
        lemma_steps_stand(z, l, valid, q, c, outs, i - 1);
        assert(coral_spec::serving::session::goes_on(z, l, c[i], c[i - 1], outs[i - 1])) by {
            reveal(chain_ok);
        }
        lemma_chain_step(z.r.step_graph, e, c[i], c[i - 1]);
        assert(c.take(i + 1) =~= c.take(i).push(c[i]));
        assert(input_chain(z.r, l, c[i]) =~= input_chain(z.r, l, c[0]).drop_last() + c.take(i + 1));
    }
}

// ---------------------------------------------------------------- One more later run
/// The later run with the number `run` that goes on after all that request `q` has kept.
// verus-lint: allow(no-new-open-spec): the three fields of one later run
pub open spec fn behind_kept<S>(
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    h: Deliveries<S>,
    q: ReqId,
    run: ReqId,
) -> ResumedRun {
    ResumedRun {
        run,
        before: input_chain(stitched(w, l, a).r, l, steps_kept(h, q).last()),
        outs: outputs_kept(h, q),
    }
}

/// **A request is preempted after all that it has kept**: the stitched run stays as it is, and each
/// later run is right, the new one too. `valid`: the outputs that the rule keeps, of which
/// `StepRule::lemma_kept_chain` gives the chain.
pub proof fn lemma_preempt_noted<S>(
    w: Served,
    l: LinksV,
    valid: ISet<TensorDataV>,
    a: ResumedRuns,
    h: Deliveries<S>,
    q: ReqId,
    run: ReqId,
)
    requires
        steps_placed(w) && later_right(w, l, a) && kept_noted(a, h),
        l.across == l.input_edge && l.within == l.input_edge,
        w.m.contains_key(q) && !is_later(a, q),
        run != q && !w.m.contains_key(run) && !is_later(a, run) && later_of(a, run).len() == 0,
        chain_ok(stitched(w, l, a), l, valid, q, steps_kept(h, q), outputs_kept(h, q))
            && steps_kept(h, q).len() > 0,
        input_chain(w.r, l, StepId(w.m[q].first_out)).len() == input_tokens(w.m[q].input).len(),
    ensures
        ({
            let x = behind_kept(w, l, a, h, q, run);
            let b = a.insert(q, later_of(a, q).push(x));
            &&& stitched(w, l, b) == stitched(w, l, a) && later_right(w, l, b) && kept_noted(b, h)
            &&& x.before.last() == steps_kept(h, q).last() && x.first_at() + 1 == input_tokens(
                w.m[q].input,
            ).len()
        }),
{
    let (z, c, outs, x) = (
        stitched(w, l, a),
        steps_kept(h, q),
        outputs_kept(h, q),
        behind_kept(w, l, a, h, q, run),
    );
    let head = input_chain(z.r, l, c[0]).drop_last();
    let n = c.len() as int;
    assert(c.len() == outs.len() && c[0] == StepId(w.m[q].first_out)) by {
        reveal(chain_ok);
        assert(w.m.dom().filter(|q: ReqId| !is_later(a, q)).contains(q));
    }
    lemma_same_place(w, l, a, c[0]);
    lemma_steps_stand(z, l, valid, q, c, outs, n - 1);
    assert(c.take(n) =~= c);
    lemma_chain_rises(z.r.step_graph, l.input_edge, c.last());
    lemma_chain_rises(z.r.step_graph, l.input_edge, c[0]);
    assert(x.before == head + c && x.first_at() == head.len());
    assert(x.before[x.first_at()] == c[0]);
    assert forall|i: int| 0 <= i < x.outs.len() implies z.m[q].own.contains(
        #[trigger] x.before[x.first_at() + i],
    ) && gave(w, l, x.before[x.first_at() + i], x.outs[i]) by {
        assert(x.before[x.first_at() + i] == c[i]);
        reveal(chain_ok);
        assert(z.m[q].own.contains(c[i]) && gave(z, l, c[i], outs[i]));
        reveal(gave);
    }
    if later_of(a, q).len() > 0 {
        let k = later_of(a, q).len() - 1;
        let y = later_of(a, q)[k];
        let m = y.outs.len() as int;
        assert(0 < m <= n && y.before.last() == c[m - 1]) by {
            reveal(kept_noted);
        }
        assert(y.before == input_chain(z.r, l, y.before.last())) by {
            reveal(later_right);
            assert(later_at(w, l, a, q, k));
            reveal(later_at);
        }
        lemma_steps_stand(z, l, valid, q, c, outs, m - 1);
        assert(y.before =~= x.before.subrange(0, y.before.len() as int));
    }
    lemma_preempt(w, l, a, q, x);
    lemma_kept_noted_more(a, h, q, x);
}

} // verus!
