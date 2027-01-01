//! **From the log that a rule keeps of the stitched run to what was delivered to each client**: the
//! log goes over to the run up to the last record that was read (`lemma_log_cut`), and there its
//! one chain is the segments that the release claim asks of the run itself
//! (`lemma_collecting_keeps_runs`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::reach::kept::{lemma_first_alone, lemma_output_steps_alone, lemma_pads_alone};
#[cfg(verus_keep_ghost)]
use super::{cut::lemma_stitched_cut, stitch::lemma_stitched_none};
#[cfg(verus_keep_ghost)]
use crate::plugin::serving::seal::rule_served;
#[cfg(verus_keep_ghost)]
use crate::plugin::step_rule::{entries_in, entry_owned, steps_owned, client_output_of, Deliveries};
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::segments::lemma_client_output_from_one_chain;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::in_invocation;

verus! {

/// **Each output that came back is of a record below `f`, which ran its step.**
#[verifier::opaque]
pub open spec fn came_below(r: Run, f: nat) -> bool {
    forall|i: int|
        0 <= i < r.emitted.len() ==> (#[trigger] r.emitted[i]).invocation < f && in_invocation(
            r,
            r.emitted[i].invocation as int,
            r.emitted[i].value.step,
        )
}

/// A step that gave an output is in the run cut at `f`, and gave it there.
proof fn lemma_gave_cut(w: Served, w2: Served, l: LinksV, f: nat, s: StepId, out: TensorDataV)
    requires
        came_below(w.r, f) && run_below(w.r, w2.r, f) && w2.sem == w.sem && gave(w, l, s, out),
    ensures
        gave(w2, l, s, out) && s.0 < w2.r.step_graph.steps.len(),
{
    reveal(gave);
    reveal(came_below);
    reveal(run_below);
    let e = choose|e: int|
        0 <= e < w.r.emitted.len() && (#[trigger] w.r.emitted[e]).value == (ValueId {
            step: s,
            node: l.output,
        }) && TensorDataV::meaning(out, w.sem.codecs) == Some(w.r.emitted[e].out);
    let x = w.r.emitted[e];
    assert(w2.r.emitted.contains(x));
    let j = choose|j: int| 0 <= j < w2.r.emitted.len() && w2.r.emitted[j] == x;
    assert(w2.r.emitted[j].value == (ValueId { step: s, node: l.output }));
    assert(in_invocation(w2.r, x.invocation as int, s));
}

/// **The log goes over to the cut run**: what a rule keeps of the stitched run holds of the
/// stitched cut one, each delivered step is one of its request's own there, and the later runs stay
/// right.
pub proof fn lemma_log_cut<O: OpList, R: StepRule<O>>(
    w: Served,
    w2: Served,
    rule: R,
    h: Deliveries<R::ReqState>,
    a: ResumedRuns,
    f: nat,
)
    requires
        ({
            let l = R::links(rule.words());
            let (z, n) = (stitched(w, l, a), w2.r.step_graph.steps.len());
            &&& rule.log_ok(z, h) && steps_owned(z.m, h) && entries_in(
                h,
                n,
                requests_before_step(z.m, n),
            )
            &&& later_right(w, l, a) && steps_placed(w) && step_graph_wf(w.r.step_graph)
            &&& w2.sem == w.sem && w2.d == w.d && run_below(w.r, w2.r, f) && w2.m
                == requests_before_step(w.m, n) && came_below(w.r, f)
        }),
    ensures
        ({
            let l = R::links(rule.words());
            rule.log_ok(stitched(w2, l, a), h) && steps_owned(stitched(w2, l, a).m, h)
                && later_right(w2, l, a)
        }),
{
    let l = R::links(rule.words());
    let (z, z2, n) = (stitched(w, l, a), stitched(w2, l, a), w2.r.step_graph.steps.len());
    assert forall|q: ReqId, k: int, i: int|
        0 <= k < later_of(a, q).len() && 0 <= i < later_of(a, q)[k].outs.len() implies gave(
        w2,
        l,
        later_of(a, q)[k].before[later_of(a, q)[k].first_at() + i],
        #[trigger] later_of(a, q)[k].outs[i],
    ) by {
        let x = later_of(a, q)[k];
        lemma_noted_gave(w, l, a, q, k, i);
        lemma_gave_cut(w, w2, l, f, x.before[x.first_at() + i], x.outs[i]);
    }
    assert forall|q: ReqId, k: int| 0 <= k < later_of(a, q).len() implies (#[trigger] later_of(
        a,
        q,
    )[k]).before.last().0 < n by {
        let x = later_of(a, q)[k];
        let i = x.outs.len() - 1;
        lemma_noted_gave(w, l, a, q, k, i);
        lemma_gave_cut(w, w2, l, f, x.before[x.first_at() + i], x.outs[i]);
    }
    lemma_stitched_cut(w, w2, l, a, f);
    lemma_map_upto(w.m, n);
    lemma_map_upto(z.m, n);
    assert forall|q: ReqId| #[trigger]
        requests_before_step(z.m, n).contains_key(q) implies z2.m.contains_key(q) by {
        assert(z.m.contains_key(q) && z.m[q].first_out < n);
        assert(w.m.contains_key(q) && !is_later(a, q) && z.m[q].first_out == w.m[q].first_out);
        assert(w2.m.contains_key(q));
        assert(w2.m.dom().filter(|q: ReqId| !is_later(a, q)).contains(q));
    }
    assert(entries_in(h, z2.r.step_graph.steps.len(), z2.m)) by {
        reveal(entries_in);
    }
    assert(steps_owned(z2.m, h)) by {
        reveal(steps_owned);
        reveal(entry_owned);
        reveal(entries_in);
        assert forall|i: int| 0 <= i < h.len() implies #[trigger] entry_owned(z2.m, h[i]) by {
            let q = h[i].req;
            assert(entry_owned(z.m, h[i]));
            assert(requests_before_step(z.m, n).contains_key(q));
            assert(z2.m.contains_key(q) && w2.m.contains_key(q));
            assert forall|j: int| 0 <= j < h[i].commit.steps.len() implies z2.m[q].own.contains(
                #[trigger] h[i].commit.steps[j],
            ) by {
                assert(z.m[q].own.contains(h[i].commit.steps[j]));
            }
        }
    }
    rule.lemma_settled(z, z2, h, f);
}

/// What the notes say of an output that a request had.
proof fn lemma_noted_gave(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, k: int, i: int)
    requires
        later_right(w, l, a) && 0 <= k < later_of(a, q).len(),
    ensures
        ({
            let x = later_of(a, q)[k];
            x.outs.len() > 0 && 0 <= x.first_at() && (0 <= i < x.outs.len() ==> gave(
                w,
                l,
                x.before[x.first_at() + i],
                x.outs[i],
            )) && x.before[x.first_at() + x.outs.len() - 1] == x.before.last()
        }),
{
    assert(later_at(w, l, a, q, k)) by {
        reveal(later_right);
    }
    reveal(later_at);
}

/// **What was delivered to each client is its own**, by the rule's log of the stitched run: tokens
/// of the segments that the runs of its text gave, cut as the rule says. With no later run in the
/// session the stitched run is the run, and it is one chain.
pub proof fn lemma_collecting_keeps_runs<O: OpList, R: StepRule<O>>(
    w: Served,
    rule: R,
    h: Deliveries<R::ReqState>,
    a: ResumedRuns,
    q: ReqId,
)
    requires
        ({
            let l = R::links(rule.words());
            let z = stitched(w, l, a);
            &&& rule.log_ok(z, h) && steps_owned(z.m, h)
            &&& request_map_ok(w, l) && links_ok(optimized_graph(w.d), l) && step_graph_pads_ok(
                optimized_graph(w.d),
                w.r.step_graph,
            )
            &&& (exists|p: ReqId| #[trigger] later_of(a, p).len() > 0) ==> resumption_premises(
                w,
                l,
                a,
            )
        }),
        w.m.contains_key(q) && !is_later(a, q) ==> rule.admits_ok(w.m[q].input),
    ensures
        client_output_valid(
            w,
            rule_served::<O, R>(rule, R::links(rule.words())),
            numbers_of(a, q),
            q,
            client_output_of(h, q),
        ),
{
    let l = R::links(rule.words());
    let (z, v, t) = (stitched(w, l, a), rule_served::<O, R>(rule, l), client_output_of(h, q));
    assert(v.links == l && v.valid == rule.valid_set() && forall|
        x: ReqInput,
        y: ClientOutput,
        outs: Seq<TensorDataV>,
    | #[trigger]
        (v.cut)(x, y, outs) == rule.output_cut_ok(x, y, outs)) by {
        reveal(rule_served);
    }
    if t.chunks.len() > 0 || t.done {
        assert(z.m.contains_key(q) ==> w.m.contains_key(q) && !is_later(a, q) && z.m[q].input
            == w.m[q].input);
        let (c, outs) = rule.lemma_client_output_ok(z, h, q);
        if exists|p: ReqId| #[trigger] later_of(a, p).len() > 0 {
            let x = GivenChain { q, steps: c, outs };
            assert(one_chain(w, v, a, x));
            lemma_resumed_client_output(w, v, a, x, t);
        } else {
            lemma_stitched_none(w, l, a);
            lemma_starts_placed(w, l);
            rule.lemma_committed_fed(w, h);
            lemma_output_steps_alone(w, l, v.valid, q, c, outs);
            lemma_pads_alone(optimized_graph(w.d), w.r.step_graph);
            lemma_first_alone(w, l, h, q, c);
            assert(numbers_of(a, q) =~= Seq::<ReqId>::empty());
            lemma_client_output_from_one_chain(w, v, q, t);
        }
    } else {
        reveal(client_output_valid);
    }
}

} // verus!
