//! **A request computed again.** A request that was preempted goes on in a later run of its text,
//! which has a number and steps of its own. A decode rule knows one chain for each request. So its
//! log is said of the *stitched* run: the run itself, in which each step that a later run gave
//! stands after the steps that gave the tokens before it, whichever run they were of.
//! `lemma_resumed_client_output` turns the one chain that a rule shows there into the segments that
//! the release claim asks of the run itself.
//!
//! A later run takes in the tokens that were already delivered to its client, each from the host.
//! Nobody reads what it puts out at such a place.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
// Named by structs that are in plain cargo's build too.
use coral_spec::model::graph::StepId;
use coral_spec::serving::request::ReqId;
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use crate::plugin::step_rule::{requests_cut, requests_kept, run_below, run_extends};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::links_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{step_graph_pads_ok, padding_ok, Step};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{no_lookback_reads, closed_over_request_local};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    output_chain_reads_own_only, output_chain_valid_from, chain_ok, gave, given_before,
    request_id_of_attempt, same_text, segment_ok, segments_ok, client_output_valid,
    output_tokens_in_order,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{emitted_once, owned_once};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::ClaimRule;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{Segment, ClientOutput};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{input_chain, keeps_parents};

pub mod preemption;
pub mod request_inputs;
pub mod chains;
pub mod cut;
pub mod grows;
pub mod reads;
pub mod seen;
pub mod stitch;
pub mod client_output;
pub mod as_read;
#[cfg(verus_keep_ghost)]
use chains::{lemma_first_run_chain, lemma_run_chain, lemma_runs_follow};
#[cfg(verus_keep_ghost)]
use reads::{lemma_chain_of_one_run_alone, lemma_delivered_places_unread};

verus! {

/// One later run of a request's text.
pub ghost struct ResumedRun {
    /// The number that the server gave it.
    pub run: ReqId,
    /// The request's stitched chain when it was preempted: the steps of its input, then those that
    /// gave its outputs. The first output step is the one that takes in the last row.
    pub before: Seq<StepId>,
    /// The outputs that it had then.
    pub outs: Seq<TensorDataV>,
}

/// The later runs of each request, in order.
pub type ResumedRuns = Map<ReqId, Seq<ResumedRun>>;

impl ResumedRun {
    /// The place of the first output step on the chain.
    // verus-lint: allow(no-new-open-spec): one difference of lengths
    pub open spec fn first_at(self) -> int {
        self.before.len() - self.outs.len()
    }
}

/// The later runs of `q`.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn later_of(a: ResumedRuns, q: ReqId) -> Seq<ResumedRun> {
    if a.contains_key(q) {
        a[q]
    } else {
        Seq::empty()
    }
}

/// Their numbers: what the trace says of `q`.
// verus-lint: allow(no-new-open-spec): one field of each
pub open spec fn numbers_of(a: ResumedRuns, q: ReqId) -> Seq<ReqId> {
    later_of(a, q).map_values(|x: ResumedRun| x.run)
}

// ---------------------------------------------------------------- The stitched run
/// **Later run `k` of `q` gave step `s`**: it is that run's own, and stands after the places whose
/// tokens were delivered before. That it is the run's own has to be asked: another request may
/// begin after a page that the run left in the cache, and then its chain goes through the same
/// steps.
#[verifier::opaque]
pub open spec fn gives(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, k: int, s: StepId) -> bool {
    let (x, c) = (later_of(a, q)[k], input_chain(w.r, l, s));
    &&& 0 <= k < later_of(a, q).len() && w.m.contains_key(x.run) && w.m[x.run].own.contains(s)
    &&& 0 <= x.first_at() < x.before.len() < c.len() && c[x.first_at()] == StepId(
        w.m[x.run].first_out,
    )
}

/// Which later run gave step `s`. `None`: no later run gave it, and it is the same step in the
/// stitched run.
pub closed spec fn giver_of(w: Served, l: LinksV, a: ResumedRuns, s: StepId) -> Option<
    (ReqId, int),
> {
    if exists|at: (ReqId, int)| #[trigger] gives(w, l, a, at.0, at.1, s) {
        Some(choose|at: (ReqId, int)| #[trigger] gives(w, l, a, at.0, at.1, s))
    } else {
        None
    }
}

/// The parent on edge `e`, in the stitched run, of a step `s` that run `x` gave. On an edge that
/// the rule keeps it is the parent of the first output step. On any other edge it is the step's own
/// parent, or, where that is at the place of a token delivered before, the step that gave the
/// client the token of that place.
pub closed spec fn stands_behind(
    w: Served,
    l: LinksV,
    x: ResumedRun,
    s: StepId,
    e: EdgeId,
) -> Option<StepId> {
    let c = input_chain(w.r, l, s);
    if l.kept.contains(e) && e != l.input_edge {
        parent(w.r.step_graph, x.before[x.first_at()], e)
    } else {
        match parent(w.r.step_graph, s, e) {
            Some(p) => if exists|i: int| 0 <= i < x.before.len() && #[trigger] c[i] == p {
                Some(x.before[choose|i: int| 0 <= i < x.before.len() && #[trigger] c[i] == p])
            } else {
                Some(p)
            },
            None => None,
        }
    }
}

/// Step `s` of the stitched run.
pub closed spec fn stitched_step(w: Served, l: LinksV, a: ResumedRuns, s: StepId) -> Step {
    let old = w.r.step_graph.steps[s.0 as int];
    match giver_of(w, l, a, s) {
        None => old,
        Some(at) => {
            let x = later_of(a, at.0)[at.1];
            Step {
                parents: IMap::new(
                    |e: EdgeId| stands_behind(w, l, x, s, e) is Some,
                    |e: EdgeId| stands_behind(w, l, x, s, e)->0,
                ),
                ..old
            }
        },
    }
}

/// `q` is the number of a later run.
#[verifier::opaque]
pub open spec fn is_later(a: ResumedRuns, q: ReqId) -> bool {
    exists|p: ReqId, k: int|
        0 <= k < later_of(a, p).len() && (#[trigger] later_of(a, p)[k]).run == q
}

/// The request table of the stitched run: no later run is in it, and a request has the steps that
/// its later runs gave.
pub closed spec fn stitched_table(w: Served, l: LinksV, a: ResumedRuns) -> RequestMap {
    Map::new(
        w.m.dom().filter(|q: ReqId| !is_later(a, q)),
        |q: ReqId|
            ReqSpec {
                own: ISet::new(
                    |s: StepId|
                        w.m[q].own.contains(s) || exists|k: int| #[trigger] gives(w, l, a, q, k, s),
                ),
                ..w.m[q]
            },
    )
}

/// **The stitched run**: another graph of steps and another table. The records, what the steps took
/// in and what came back are the run's.
// verus-lint: allow(no-new-open-spec): which parts of the run change; what they change to is closed
pub open spec fn stitched(w: Served, l: LinksV, a: ResumedRuns) -> Served {
    let step_graph = StepGraph {
        steps: Seq::new(
            w.r.step_graph.steps.len(),
            |i: int| stitched_step(w, l, a, StepId(i as nat)),
        ),
        ..w.r.step_graph
    };
    Served { r: Run { step_graph, ..w.r }, m: stitched_table(w, l, a), ..w }
}

// ---------------------------------------------------------------- What the session notes of its
// later runs
/// **Run `x` took in the tokens delivered to its client**: each of its steps at the place of such a
/// token, except the first output step, is a step that goes on, and took the output of the place
/// before from the host.
#[verifier::opaque]
pub open spec fn took_delivered(w: Served, l: LinksV, x: ResumedRun) -> bool {
    forall|s: StepId| #[trigger]
        w.m[x.run].own.contains(s) && w.m.contains_key(x.run) && x.first_at() < input_chain(
            w.r,
            l,
            s,
        ).len() - 1 <= x.before.len() ==> {
            let (i, id) = (input_chain(w.r, l, s).len() - 1 - x.first_at(), input_value(l, s));
            &&& w.r.step_graph.steps[s.0 as int].stage == l.stage && feed_parent(
                w.r.step_graph,
                l,
                s,
            ) is None
            &&& w.r.engine_fed.contains(id) && w.r.ingress.contains_key(id) && x.outs[i
                - 1].meaning(w.sem.codecs) == Some(w.r.ingress[id])
        }
}

/// **Each step of run `x` after its first output step keeps that one's parents** on the edges that
/// the rule keeps: so it reads the step that the run itself reads for a picture, and no other that
/// holds the same bytes.
#[verifier::opaque]
pub open spec fn keeps_first(w: Served, l: LinksV, x: ResumedRun) -> bool {
    forall|s: StepId| #[trigger]
        w.m[x.run].own.contains(s) && w.m.contains_key(x.run) && x.first_at() < input_chain(
            w.r,
            l,
            s,
        ).len() - 1 ==> keeps_parents(w.r.step_graph, s, StepId(w.m[x.run].first_out), l.kept)
}

/// Later run `k` of `q` is right: it is of `q`'s text, `before` is what `q` had, and it took in the
/// tokens of these places; and it began after the last step that `q` had, so no step has a later
/// one as its parent.
#[verifier::opaque]
pub open spec fn later_at(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, k: int) -> bool {
    let (x, z) = (later_of(a, q)[k], stitched(w, l, a));
    &&& w.m.contains_key(q) && (w.m.contains_key(x.run) ==> same_text(w.m, x.run, q)
        && x.before.last().0 < w.m[x.run].first_out)
    &&& x.outs.len() > 0 && 0 <= x.first_at() && x.first_at() + 1 == input_tokens(
        w.m[q].input,
    ).len()
    &&& x.before == input_chain(z.r, l, x.before.last()) && x.before[x.first_at()] == StepId(
        w.m[q].first_out,
    )
    &&& forall|i: int|
        0 <= i < x.outs.len() ==> z.m[q].own.contains(#[trigger] x.before[x.first_at() + i])
            && gave(w, l, x.before[x.first_at() + i], x.outs[i])
    &&& k > 0 ==> later_of(a, q)[k - 1].before.is_prefix_of(x.before)
    &&& took_delivered(w, l, x) && keeps_first(w, l, x)
}

/// **What the session notes of its later runs is right.** Each run is right; the number of a later
/// run is not that of a request that was preempted, and it belongs to one run only.
#[verifier::opaque]
pub open spec fn later_right(w: Served, l: LinksV, a: ResumedRuns) -> bool {
    &&& forall|q: ReqId, k: int|
        0 <= k < later_of(a, q).len() ==> #[trigger] later_at(w, l, a, q, k)
    &&& forall|q: ReqId| #[trigger] later_of(a, q).len() > 0 ==> !is_later(a, q)
    &&& forall|q: ReqId, k: int, p: ReqId, j: int|
        0 <= k < later_of(a, q).len() && 0 <= j < later_of(a, p).len() && (#[trigger] later_of(
            a,
            q,
        )[k]).run == (#[trigger] later_of(a, p)[j]).run ==> q == p && k == j
}

/// **Each step has at most one owner**: no step is two requests' own, and each own step and each
/// first output step is one of the run. The request map gives this (`request_map_ok`), and a
/// session has it of its whole run.
#[verifier::opaque]
pub open spec fn steps_placed(w: Served) -> bool {
    &&& owned_once(w.m)
    &&& forall|q: ReqId, s: StepId|
        w.m.contains_key(q) && #[trigger] w.m[q].own.contains(s) ==> s.0
            < w.r.step_graph.steps.len()
    &&& forall|q: ReqId| #[trigger]
        w.m.contains_key(q) ==> w.m[q].first_out < w.r.step_graph.steps.len()
            && w.m[q].own.contains(StepId(w.m[q].first_out))
}

/// The request map gives `steps_placed`.
pub proof fn lemma_steps_placed(w: Served, l: LinksV)
    requires
        request_map_ok(w, l),
    ensures
        steps_placed(w),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(owned_once);
    reveal(steps_placed);
    assert forall|q: ReqId| #[trigger] w.m.contains_key(q) implies request_ok(w, l, w.m[q]) by {}
}

/// What the lemmas below assume of a run. All of it but `later_right` is also said of a session's
/// run without a later one. That what a step computes from its own output stays in that step,
/// except the token that the next one takes in, is said by `links_ok` (`local_leaves_stay`).
// verus-lint: allow(no-new-open-spec): a list of names, each opaque or closed where it is said
pub open spec fn resumption_premises(w: Served, l: LinksV, a: ResumedRuns) -> bool {
    &&& request_map_ok(w, l) && later_right(w, l, a)
    &&& links_ok(optimized_graph(w.d), l) && l.fed && l.input_first
    &&& step_graph_wf(w.r.step_graph) && step_graph_pads_ok(optimized_graph(w.d), w.r.step_graph)
        && padding_ok(optimized_graph(w.d)) && optimized_graph(w.d).padding.pad is None
        && emitted_once(w.r.emitted)
}

// ---------------------------------------------------------------- From one chain to segments
/// Which run of `q`'s text gave step `s`: 0 its own, `k + 1` its later run `k`.
pub closed spec fn run_of_step(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, s: StepId) -> nat {
    if exists|k: int| #[trigger] gives(w, l, a, q, k, s) {
        ((choose|k: int| #[trigger] gives(w, l, a, q, k, s)) + 1) as nat
    } else {
        0
    }
}

/// The steps of the run that gave step `n - 1` of the stitched chain `c`, one for each output up to
/// that one: as they are in the run itself, with its own steps at the places of the tokens
/// delivered before.
pub closed spec fn run_steps_to(
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    q: ReqId,
    c: Seq<StepId>,
    n: int,
) -> Seq<StepId> {
    let r = run_of_step(w, l, a, q, c[n - 1]);
    if r == 0 {
        c.take(n)
    } else {
        input_chain(w.r, l, c[n - 1]).skip(later_of(a, q)[r - 1].first_at())
    }
}

/// One chain of a request: its steps and their outputs.
pub ghost struct GivenChain {
    /// The request, by its client's number.
    pub q: ReqId,
    /// The steps.
    pub steps: Seq<StepId>,
    /// The output of each.
    pub outs: Seq<TensorDataV>,
}

/// What a rule showed of the stitched run: one chain of a request.
// verus-lint: allow(no-new-open-spec): what the session's proof has to bring, one line each
pub open spec fn one_chain(w: Served, rule: ClaimRule, a: ResumedRuns, x: GivenChain) -> bool {
    &&& resumption_premises(w, rule.links, a) && w.m.contains_key(x.q) && !is_later(a, x.q)
    &&& chain_ok(stitched(w, rule.links, a), rule.links, rule.valid, x.q, x.steps, x.outs)
}

// ---------------------------------------------------------------- The parents
/// **The run that gave output `n - 1` is a segment**, with `m` outputs given before it.
proof fn lemma_segment_to(w: Served, rule: ClaimRule, a: ResumedRuns, x: GivenChain, n: int, m: int)
    requires
        one_chain(w, rule, a, x) && 0 <= m < n <= x.steps.len() == x.outs.len(),
        ({
            let r = run_of_step(w, rule.links, a, x.q, x.steps[n - 1]);
            r <= later_of(a, x.q).len() && (m == 0 <==> r == 0) && (m > 0 ==> m == later_of(
                a,
                x.q,
            )[r - 1].outs.len())
        }),
    ensures
        ({
            let (r, s) = (
                run_of_step(w, rule.links, a, x.q, x.steps[n - 1]),
                run_steps_to(w, rule.links, a, x.q, x.steps, n),
            );
            let p = request_id_of_attempt(x.q, numbers_of(a, x.q), r);
            &&& s.len() == n && same_text(w.m, p, x.q)
            &&& output_chain_valid_from(w, rule.links, rule.valid, p, s, x.outs.take(n), m as nat)
                && output_chain_reads_own_only(w, rule.links, p, s)
        }),
{
    let (q, c, outs) = (x.q, x.steps, x.outs);
    let (l, r) = (rule.links, run_of_step(w, rule.links, a, q, c[n - 1]));
    let s = run_steps_to(w, l, a, q, c, n);
    let ys = outs.take(n);
    if r == 0 {
        lemma_first_run_chain(w, rule, a, x, n);
        assert(output_chain_valid_from(w, l, rule.valid, q, s, ys, 0)) by {
            reveal(output_chain_valid_from);
        }
        reveal(chain_ok);
        lemma_chain_of_one_run_alone(w, l, a, q, s, ys);
    } else {
        let p = later_of(a, q)[r - 1].run;
        assert(numbers_of(a, q)[r - 1] == p);
        lemma_run_chain(w, rule, a, x, n, m);
        assert forall|i: int| 0 < i < n implies coral_spec::serving::session::goes_on(
            w,
            l,
            #[trigger] s[i],
            s[i - 1],
            ys[i - 1],
        ) by {
            assert(ys[i - 1] == outs[i - 1]);
        }
        lemma_delivered_places_unread(w, l, a, p, s, ys, m as nat);
        lemma_chain_of_one_run_alone(w, l, a, p, s, ys);
        reveal(output_chain_valid_from);
    }
}

/// **The first `n` outputs are made up of segments.**
proof fn lemma_segments_to(
    w: Served,
    rule: ClaimRule,
    a: ResumedRuns,
    x: GivenChain,
    n: int,
) -> (segs: Seq<Segment>)
    requires
        one_chain(w, rule, a, x) && 0 < n <= x.steps.len() == x.outs.len(),
    ensures
        segments_ok(w, rule, x.q, numbers_of(a, x.q), segs, x.outs.take(n)) && segs.last().run
            == run_of_step(w, rule.links, a, x.q, x.steps[n - 1]),
    decreases n,
{
    let (q, c, outs) = (x.q, x.steps, x.outs);
    let (l, again, ys) = (rule.links, numbers_of(a, q), outs.take(n));
    let r = run_of_step(w, l, a, q, c[n - 1]);
    let m = lemma_runs_follow(w, rule, a, x, n);
    let one = Segment { run: r, steps: run_steps_to(w, l, a, q, c, n) };
    lemma_segment_to(w, rule, a, x, n, m);
    assert(ys.take(n) =~= ys);
    if m == 0 {
        let segs = seq![one];
        assert(segment_ok(w, rule, q, again, segs, ys, 0)) by {
            reveal(segment_ok);
        }
        reveal(segments_ok);
        segs
    } else {
        let few = lemma_segments_to(w, rule, a, x, m);
        let segs = few.push(one);
        reveal(segments_ok);
        let j = few.len() as int;
        assert(few.last().steps.len() == m);
        assert forall|k: int| 0 <= k < segs.len() implies #[trigger] segment_ok(
            w,
            rule,
            q,
            again,
            segs,
            ys,
            k,
        ) by {
            reveal(segment_ok);
            if k < j {
                assert(segment_ok(w, rule, q, again, few, outs.take(m), k));
                assert(segs[k] == few[k] && given_before(segs, k) == given_before(few, k));
                assert(outs.take(m).take(few[k].steps.len() as int) =~= ys.take(
                    few[k].steps.len() as int,
                ));
            } else {
                assert(segs[j] == one && given_before(segs, j) == m);
            }
        }
        assert forall|k: int| 0 < k < segs.len() implies segs[k - 1].run < (#[trigger] segs[k]).run
            && segs[k - 1].steps.len() < segs[k].steps.len() by {
            if k < j {
                assert(segs[k] == few[k] && segs[k - 1] == few[k - 1]);
            } else {
                assert(segs[k - 1] == few.last());
            }
        }
        segs
    }
}

/// **What a rule shows of the stitched run is what the release claim asks of the run**: the tokens
/// delivered to the client of `q` are those of the segments that its runs gave.
pub proof fn lemma_resumed_client_output(
    w: Served,
    rule: ClaimRule,
    a: ResumedRuns,
    x: GivenChain,
    output: ClientOutput,
)
    requires
        one_chain(w, rule, a, x),
        output_tokens_in_order(output, x.outs) && (rule.cut)(w.m[x.q].input, output, x.outs),
    ensures
        client_output_valid(w, rule, numbers_of(a, x.q), x.q, output),
{
    let (q, c, outs) = (x.q, x.steps, x.outs);
    let again = numbers_of(a, q);
    assert(c.len() == outs.len()) by {
        reveal(chain_ok);
    }
    let n = c.len() as int;
    assert(outs.take(n) =~= outs);
    let segs = if n > 0 {
        lemma_segments_to(w, rule, a, x, n)
    } else {
        let segs = seq![Segment { run: 0, steps: c }];
        lemma_first_run_chain(w, rule, a, x, 0);
        assert(c.take(0) =~= c && outs.take(0) =~= outs);
        lemma_chain_of_one_run_alone(w, rule.links, a, q, c, outs);
        assert(segment_ok(w, rule, q, again, segs, outs, 0)) by {
            reveal(segment_ok);
            reveal(output_chain_valid_from);
        }
        reveal(segments_ok);
        segs
    };
    assert(segments_ok(w, rule, q, again, segs, outs));
    reveal(client_output_valid);
}

} // verus!
