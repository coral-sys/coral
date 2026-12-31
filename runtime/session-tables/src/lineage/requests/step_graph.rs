//! What lineage keeps of every step, so that the record keeps `record_step_graph_ok`: one fact per
//! step (`step_ok`), checked when the step is linked. The fact names no last input step of a
//! request that the step does not already know.
//!
//! - S0. A step of a request names a registered request.
//! - S1. A step that took an input token is of a stage that takes one and not of the load stage.
//!   Each of its parents is its parent on the input edge (a link of several input tokens chains on
//!   every edge that chains), or the load step on the load edge, or a step that holds a value on
//!   the edge of its kind.
//! - S2. A step of a request is not of the load stage.
//! - S3. Every parent of a step of `q` that is not a client step, on any edge, is `q`'s last input
//!   step or a step of `q` that is not a client step; or the load step on the load edge, when that
//!   edge is neither `across` nor `within` nor the feed edge.
//! - S5. A client step of request `q` is of the input stage. If the first output step takes in the
//!   last input token, it may also be of the first-output stage, and then it is `q`'s last input
//!   step.
//! - S7. A step of `q` that is not a client step (it took no input token, or a fed one) comes after
//!   `q`'s last input step.
//! - S8. If the record knows the input tokens of a step's chain, the step has no parent on the feed
//!   edge, and the input tokens of its parent on the input edge are known too. The token of a step
//!   fed on the GPU is not known when the step is linked, so that step and all after it have no
//!   known input tokens. A request's input is known, so no step of an input chain was fed on the
//!   GPU, whoever linked it.
//! - S9. Where the first output step takes in the last input token, a step of `q` that is not a
//!   client step has a parent on the input edge. So its input chain goes through `q`'s last input
//!   step.
//!
//! `lemma_step_graph_from_steps` turns these, with `requests_ok`, into `record_step_graph_ok`.
//! Registering a new request (`lemma_register_steps`) and pushing steps (`lemma_push_all_steps`)
//! keep them for every old step; lineage shows them of each new step.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::edge_chain;

verus! {

/// Step `p` is a step of request `q` that is not a client step.
// verus-lint: allow(no-new-open-spec): a named piece of the step facts lineage keeps, read as stated by lineage
pub open spec fn nonclient_of(t: LineageLog, q: ReqId, p: StepId) -> bool {
    p.0 < t.steps.len() && line(t.steps, p).req == Some(q) && !line(t.steps, p).is_client()
}

/// A non-client step of request `q` may have `p` as its parent on edge `e` (S3).
// verus-lint: allow(no-new-open-spec): a named piece of the step facts lineage keeps, read as stated by lineage
pub open spec fn q_parent_ok(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    q: ReqId,
    e: EdgeId,
    p: StepId,
) -> bool {
    t.reqs[q].last == Some(p) || nonclient_of(t, q, p) || (e == l.load_edge && e != l.across && e
        != l.within && l.feed != Some(e) && is_load_step_in_log(d, l, t, p))
}

/// Each parent of step `s` is its parent on the input edge, or the load step on the load edge, or a
/// step that holds a value on the edge of its kind (S1).
#[verifier::opaque]
pub open spec fn step_parents_ok(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    s: StepId,
) -> bool {
    forall|e: EdgeId| #[trigger]
        parent(d, s, e) matches Some(p) ==> parent(d, s, l.input_edge) == Some(p) || e
            == l.load_edge && is_load_step_in_log(d, l, t, p) || holds_value_for_edge(l, t, e, p)
}

/// Every parent of step `s` is allowed for a non-client step of `q` (S3).
#[verifier::opaque]
pub open spec fn q_parents_ok(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    q: ReqId,
    s: StepId,
) -> bool {
    forall|e: EdgeId| #[trigger] parent(d, s, e) matches Some(p) ==> q_parent_ok(d, l, t, q, e, p)
}

/// **What lineage keeps of step `s`**: S0 to S9 above.
#[verifier::opaque]
pub open spec fn step_ok(d: StepGraph, l: StepGraphLinks, t: LineageLog, s: StepId) -> bool {
    let ln = line(t.steps, s);
    let st = d.steps[s.0 as int].stage;
    &&& ln.req matches Some(q) ==> t.reqs.contains_key(q) && st != l.load_stage
    &&& ln.token is Some ==> chain_stage_ok(d, l, s) && step_parents_ok(d, l, t, s)
    &&& ln.is_client() ==> st == l.input_stage || l.input_first && st == l.first_stage
        && t.reqs[ln.req->0].last == Some(s)
    &&& ln.req is Some && !ln.is_client() ==> (t.reqs[ln.req->0].last matches Some(x) && x.0 < s.0)
        && q_parents_ok(d, l, t, ln.req->0, s)
    &&& known_input_tokens_ok(d, l, t, s)
    &&& ln.req is Some && !ln.is_client() && l.input_first ==> parent(d, s, l.input_edge) is Some
}

/// S8 of step `s`.
#[verifier::opaque]
pub open spec fn known_input_tokens_ok(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    s: StepId,
) -> bool {
    line(t.steps, s).took is Some ==> {
        &&& step_graph_feed_parent(d, l, s) is None
        &&& parent(d, s, l.input_edge) matches Some(p) ==> line(t.steps, p).took is Some
    }
}

/// Every step of the step graph meets `step_ok`.
#[verifier::opaque]
pub open spec fn steps_ok(d: StepGraph, l: StepGraphLinks, t: LineageLog) -> bool {
    forall|s: StepId| s.0 < d.steps.len() ==> #[trigger] step_ok(d, l, t, s)
}

// ---------------------------------------------------------------- Chains
/// For a step of the chain that ends at `x`, its own chain is the prefix of that chain up to it.
proof fn lemma_chain_prefix(d: StepGraph, e: EdgeId, x: StepId, i: int)
    requires
        0 <= i < edge_chain(d, e, x).len(),
    ensures
        edge_chain(d, e, edge_chain(d, e, x)[i]) == edge_chain(d, e, x).take(i + 1),
    decreases x.0,
{
    let c = edge_chain(d, e, x);
    lemma_chain_rises(d, e, x);
    if i == c.len() - 1 {
        assert(c.take(i + 1) =~= c);
    } else {
        match parent(d, x, e) {
            Some(p) => {
                lemma_chain_step(d, e, x, p);
                let cp = edge_chain(d, e, p);
                assert(c[i] == cp[i]);
                lemma_chain_prefix(d, e, p, i);
                assert(cp.take(i + 1) =~= c.take(i + 1));
            },
            None => {
                lemma_chain_first(d, e, x);
            },
        }
    }
}

/// For a step of the chain that ends at `x`, its parent on the edge is the step before it on that
/// chain.
pub(super) proof fn lemma_chain_parent(d: StepGraph, e: EdgeId, x: StepId, i: int, p: StepId)
    requires
        0 <= i < edge_chain(d, e, x).len(),
        parent(d, edge_chain(d, e, x)[i], e) == Some(p),
    ensures
        i >= 1,
        edge_chain(d, e, x)[i - 1] == p,
{
    let c = edge_chain(d, e, x);
    lemma_chain_prefix(d, e, x, i);
    lemma_chain_step(d, e, c[i], p);
    lemma_chain_rises(d, e, p);
    let cp = edge_chain(d, e, p);
    assert(cp.push(c[i]) == c.take(i + 1));
    assert(cp.len() == i);
    assert(cp =~= c.take(i));
    assert(cp[cp.len() - 1] == p);
}

// ---------------------------------------------------------------- From the step facts to
// record_step_graph_ok
/// The facts of request `q`'s last input step `x` that `record_step_graph_ok` reads: the steps of
/// its chain took input tokens, are steps of the step graph, rise, and from `x`'s `base` on are
/// client steps of `q`; `base` is on the chain, at or before `x`.
proof fn lemma_last_chain(d: StepGraph, l: StepGraphLinks, t: LineageLog, q: ReqId)
    requires
        requests_ok(t, d, l.input_edge),
        t.reqs.contains_key(q),
        t.reqs[q].last is Some,
    ensures
        ({
            let x = t.reqs[q].last->0;
            let c = edge_chain(d, l.input_edge, x);
            &&& x.0 < t.steps.len() && line(t.steps, x).client_of(q)
            &&& t.steps.len() == d.steps.len()
            &&& c.len() >= 1 && c.last() == x
            &&& forall|i: int|
                0 <= i < c.len() ==> (#[trigger] line(t.steps, c[i])).token is Some && c[i].0 <= x.0
            &&& forall|i: int|
                0 <= i < c.len() && c[i].0 >= line(t.steps, x).base.0 ==> (#[trigger] line(
                    t.steps,
                    c[i],
                )).client_of(q)
            &&& line(t.steps, x).base.0 <= x.0
        }),
{
    reveal(requests_ok);
    reveal(line_ok);
    reveal(held);
    let x = t.reqs[q].last->0;
    let c = edge_chain(d, l.input_edge, x);
    assert(req_ok(t, q));
    assert(line_ok(t.steps, d, l.input_edge, x));
    lemma_chain_rises(d, l.input_edge, x);
    assert forall|i: int| 0 <= i < c.len() implies (#[trigger] line(t.steps, c[i])).token is Some
        && c[i].0 <= x.0 by {
        if i < c.len() - 1 {
            assert(c[i].0 < c[c.len() - 1].0);
        }
    }
    let b = choose|k: int| 0 <= k < c.len() && c[k] == line(t.steps, x).base;
    assert(c[b].0 <= x.0);
}

/// A step of `q`'s chain that is `q`'s own is a client step of `q`.
proof fn lemma_own_on_chain(d: StepGraph, l: StepGraphLinks, t: LineageLog, q: ReqId, i: int)
    requires
        requests_ok(t, d, l.input_edge),
        t.reqs.contains_key(q),
        t.reqs[q].last is Some,
        0 <= i < edge_chain(d, l.input_edge, t.reqs[q].last->0).len(),
        own_steps_of(t, d, l.input_edge, q, t.reqs[q].last->0).contains(
            edge_chain(d, l.input_edge, t.reqs[q].last->0)[i],
        ),
    ensures
        line(t.steps, edge_chain(d, l.input_edge, t.reqs[q].last->0)[i]).client_of(q),
{
    lemma_last_chain(d, l, t, q);
}

/// A non-client step of `q` is off `q`'s chain, so it is `q`'s own.
proof fn lemma_nonclient_own(d: StepGraph, l: StepGraphLinks, t: LineageLog, q: ReqId, p: StepId)
    requires
        requests_ok(t, d, l.input_edge),
        steps_ok(d, l, t),
        t.reqs.contains_key(q),
        t.reqs[q].last is Some,
        nonclient_of(t, q, p),
    ensures
        own_steps_of(t, d, l.input_edge, q, t.reqs[q].last->0).contains(p),
        !edge_chain(d, l.input_edge, t.reqs[q].last->0).contains(p),
{
    lemma_last_chain(d, l, t, q);
    reveal(steps_ok);
    assert(step_ok(d, l, t, p));
    reveal(step_ok);
    let c = edge_chain(d, l.input_edge, t.reqs[q].last->0);
    if c.contains(p) {
        let i = choose|i: int| 0 <= i < c.len() && c[i] == p;
        assert(c[i].0 <= (t.reqs[q].last->0).0);
    }
}

/// If the input tokens of a step's chain are known, they are known for every step of that chain, so
/// none of them was fed on the GPU.
pub(super) proof fn lemma_known_chain(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    x: StepId,
    i: int,
)
    requires
        steps_ok(d, l, t),
        x.0 < d.steps.len(),
        line(t.steps, x).took is Some,
        0 <= i < edge_chain(d, l.input_edge, x).len(),
    ensures
        step_graph_feed_parent(d, l, edge_chain(d, l.input_edge, x)[i]) is None && line(
            t.steps,
            edge_chain(d, l.input_edge, x)[i],
        ).took is Some,
    decreases x.0,
{
    let e = l.input_edge;
    let c = edge_chain(d, e, x);
    lemma_chain_rises(d, e, x);
    assert(known_input_tokens_ok(d, l, t, x)) by {
        reveal(steps_ok);
        assert(step_ok(d, l, t, x));
        reveal(step_ok);
    }
    reveal(known_input_tokens_ok);
    if i < c.len() - 1 {
        match parent(d, x, e) {
            Some(p) => {
                lemma_chain_step(d, e, x, p);
                assert(c[i] == edge_chain(d, e, p)[i]);
                lemma_known_chain(d, l, t, p, i);
            },
            None => {
                lemma_chain_first(d, e, x);
            },
        }
    }
}

/// `step_graph_parents_stay`, the stage clauses and `reads_own` for request `q`, from the step
/// facts.
proof fn lemma_step_graph_req(d: StepGraph, l: StepGraphLinks, t: LineageLog, q: ReqId)
    requires
        requests_ok(t, d, l.input_edge),
        steps_ok(d, l, t),
        t.reqs.contains_key(q),
        t.reqs[q].last is Some,
    ensures
        step_graph_req_ok(d, l, t, q, t.reqs[q].last->0),
{
    reveal(step_parents_ok);
    reveal(q_parents_ok);
    reveal(step_graph_req_ok);
    reveal(step_graph_parents_stay);
    reveal(step_graph_parents_in);
    let e = l.input_edge;
    let x = t.reqs[q].last->0;
    let c = edge_chain(d, e, x);
    let own = own_steps_of(t, d, e, q, x);
    lemma_last_chain(d, l, t, q);
    assert(line(t.steps, x).took is Some) by {
        reveal(requests_ok);
        assert(req_ok(t, q));
    }
    assert forall|i: int| 0 <= i < c.len() implies step_graph_feed_parent(
        d,
        l,
        #[trigger] c[i],
    ) is None && line(t.steps, c[i]).took is Some by {
        lemma_known_chain(d, l, t, x, i);
    }
    reveal(steps_ok);
    // The chain's steps took input tokens: their parents stay on the chain, or are the load step.
    assert forall|i: int| 0 <= i < c.len() implies chain_stage_ok(d, l, #[trigger] c[i])
        && step_graph_parents_in(d, l, t, c[i], |p: StepId| c.contains(p)) by {
        assert(line(t.steps, c[i]).token is Some);
        assert(step_ok(d, l, t, c[i]));
        reveal(step_ok);
        assert forall|e2: EdgeId| #[trigger] parent(d, c[i], e2) is Some implies ({
            let p = parent(d, c[i], e2)->0;
            c.contains(p) || e2 == l.load_edge && is_load_step_in_log(d, l, t, p)
                || holds_value_for_edge(l, t, e2, p)
        }) by {
            let p = parent(d, c[i], e2)->0;
            if parent(d, c[i], e) == Some(p) {
                lemma_chain_parent(d, e, x, i, p);
                assert(c[i - 1] == p);
            }
        }
    }
    // An own step's parents are own steps, chain steps or the load step; it is not of the load
    // stage; it reads back only own steps.
    assert forall|s: StepId| #[trigger] own.contains(s) implies step_graph_parents_in(
        d,
        l,
        t,
        s,
        |p: StepId| own.contains(p) || c.contains(p),
    ) && d.steps[s.0 as int].stage != l.load_stage && step_graph_reads_own(d, l, own, s) by {
        assert(step_ok(d, l, t, s));
        reveal(step_ok);
        if c.contains(s) {
            let i = choose|i: int| 0 <= i < c.len() && c[i] == s;
            lemma_own_on_chain(d, l, t, q, i);
            assert(step_graph_parents_in(d, l, t, c[i], |p: StepId| c.contains(p)));
        } else {
            assert(!line(t.steps, s).is_client());
            assert forall|e2: EdgeId| #[trigger] parent(d, s, e2) is Some implies ({
                let p = parent(d, s, e2)->0;
                own.contains(p) || c.contains(p) || e2 == l.load_edge && is_load_step_in_log(
                    d,
                    l,
                    t,
                    p,
                ) || holds_value_for_edge(l, t, e2, p)
            }) by {
                let p = parent(d, s, e2)->0;
                assert(q_parent_ok(d, l, t, q, e2, p));
                if nonclient_of(t, q, p) {
                    lemma_nonclient_own(d, l, t, q, p);
                } else if p == x {
                    assert(c[c.len() - 1] == x);
                }
            }
            assert forall|e2: EdgeId|
                (e2 == l.across || e2 == l.within || l.feed == Some(e2)) && #[trigger] parent(
                    d,
                    s,
                    e2,
                ) is Some implies own.contains(parent(d, s, e2)->0) by {
                let p = parent(d, s, e2)->0;
                assert(q_parent_ok(d, l, t, q, e2, p));
                if nonclient_of(t, q, p) {
                    lemma_nonclient_own(d, l, t, q, p);
                } else {
                    assert(p == x);
                    assert(c[c.len() - 1] == x);
                }
            }
        }
    }
    // An own step of the chain is a client step: of the input stage, or the last input step of the
    // first-output stage.
    assert forall|i: int|
        0 <= i < c.len() && own.contains(#[trigger] c[i]) && !(l.input_first && c[i]
            == x) implies d.steps[c[i].0 as int].stage == l.input_stage by {
        lemma_own_on_chain(d, l, t, q, i);
        assert(step_ok(d, l, t, c[i]));
        reveal(step_ok);
    }
    assert(step_graph_parents_stay(d, l, t, c, own));
}

/// **`record_step_graph_ok` from the step facts**: a right record whose every step meets `step_ok`.
pub proof fn lemma_step_graph_from_steps(d: StepGraph, l: StepGraphLinks, t: LineageLog)
    requires
        requests_ok(t, d, l.input_edge),
        steps_ok(d, l, t),
    ensures
        record_step_graph_ok(d, l, t),
{
    reveal(record_step_graph_ok);
    assert forall|q: ReqId| #[trigger]
        t.reqs.contains_key(q) && t.reqs[q].last is Some implies step_graph_req_ok(
        d,
        l,
        t,
        q,
        t.reqs[q].last->0,
    ) by {
        lemma_step_graph_req(d, l, t, q);
    }
}

// ---------------------------------------------------------------- Kept by register and push
/// Registering a request that is not registered, with the input tokens of `rl`, keeps every step's
/// facts.
pub proof fn lemma_register_steps(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    q: ReqId,
    rl: ReqLine,
)
    requires
        steps_ok(d, l, t),
        t.steps.len() == d.steps.len(),
        !t.reqs.contains_key(q),
    ensures
        steps_ok(
            d,
            l,
            register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered),
        ),
{
    reveal(step_parents_ok);
    reveal(known_input_tokens_ok);
    reveal(q_parents_ok);
    reveal(steps_ok);
    let t2 = register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered);
    assert forall|s: StepId| s.0 < d.steps.len() implies #[trigger] step_ok(d, l, t2, s) by {
        assert(step_ok(d, l, t, s));
        reveal(step_ok);
        let ln = line(t.steps, s);
        if ln.req is Some {
            assert(ln.req->0 != q);
        }
        assert forall|e: EdgeId| #[trigger] parent(d, s, e) is Some implies (is_load_step_in_log(
            d,
            l,
            t,
            parent(d, s, e)->0,
        ) == is_load_step_in_log(d, l, t2, parent(d, s, e)->0)) by {}
        if ln.req is Some && !ln.is_client() {
            let r = ln.req->0;
            assert forall|e: EdgeId| #[trigger] parent(d, s, e) is Some implies q_parent_ok(
                d,
                l,
                t2,
                r,
                e,
                parent(d, s, e)->0,
            ) by {
                let p = parent(d, s, e)->0;
                assert(q_parent_ok(d, l, t, r, e, p));
            }
        }
    }
}

/// Pushing one step keeps every request's last input step once it has one, and every old line.
proof fn lemma_push_step_keeps(t: LineageLog, p: Option<StepId>, n: PushedStep)
    ensures
        push_step(t, p, n).steps.len() == t.steps.len() + 1,
        forall|i: int|
            0 <= i < t.steps.len() ==> #[trigger] push_step(t, p, n).steps[i] == t.steps[i],
        forall|q: ReqId| #[trigger]
            push_step(t, p, n).reqs.contains_key(q) == t.reqs.contains_key(q),
        forall|q: ReqId|
            t.reqs.contains_key(q) && t.reqs[q].last is Some ==> #[trigger] push_step(
                t,
                p,
                n,
            ).reqs[q].last == t.reqs[q].last,
{
    reveal(push_step);
}

/// Pushing a link's steps keeps every request's last input step once it has one.
proof fn lemma_push_all_keeps(t: LineageLog, d2: StepGraph, e: EdgeId, news: Seq<PushedStep>)
    ensures
        forall|q: ReqId|
            t.reqs.contains_key(q) && t.reqs[q].last is Some ==> #[trigger] push_all(
                t,
                d2,
                e,
                news,
            ).reqs[q].last == t.reqs[q].last,
    decreases news.len(),
{
    if news.len() > 0 {
        let rest = news.drop_last();
        lemma_push_all_keeps(t, d2, e, rest);
        lemma_push_all_lines(t, d2, e, rest);
        let t1 = push_all(t, d2, e, rest);
        lemma_push_step_keeps(t1, parent(d2, StepId(t1.steps.len()), e), news.last());
    }
}

/// An old step keeps its facts when steps are appended to the step graph and pushed to the record.
pub proof fn lemma_push_all_steps(
    d: StepGraph,
    d3: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    d2: StepGraph,
    news: Seq<PushedStep>,
)
    requires
        steps_ok(d, l, t),
        t.steps.len() == d.steps.len(),
        d.steps.is_prefix_of(d3.steps),
    ensures
        forall|s: StepId|
            s.0 < d.steps.len() ==> #[trigger] step_ok(
                d3,
                l,
                push_all(t, d2, l.input_edge, news),
                s,
            ),
{
    reveal(step_parents_ok);
    reveal(known_input_tokens_ok);
    reveal(q_parents_ok);
    reveal(steps_ok);
    let t2 = push_all(t, d2, l.input_edge, news);
    lemma_push_all_lines(t, d2, l.input_edge, news);
    lemma_push_all_keeps(t, d2, l.input_edge, news);
    assert forall|s: StepId| s.0 < d.steps.len() implies #[trigger] step_ok(d3, l, t2, s) by {
        assert(step_ok(d, l, t, s));
        reveal(step_ok);
        assert(d3.steps[s.0 as int] == d.steps[s.0 as int]);
        assert(line(t2.steps, s) == line(t.steps, s));
        let ln = line(t.steps, s);
        assert forall|e: EdgeId| #[trigger] parent(d3, s, e) == parent(d, s, e) by {}
        assert forall|p: StepId|
            p.0 < s.0 && #[trigger] is_load_step_in_log(d, l, t, p) implies is_load_step_in_log(
            d3,
            l,
            t2,
            p,
        ) by {
            assert(d3.steps[p.0 as int] == d.steps[p.0 as int]);
            assert(line(t2.steps, p) == line(t.steps, p));
        }
        if ln.token is Some {
            assert forall|e: EdgeId| #[trigger] parent(d3, s, e) is Some implies parent(
                d3,
                s,
                l.input_edge,
            ) == parent(d3, s, e) || e == l.load_edge && is_load_step_in_log(
                d3,
                l,
                t2,
                parent(d3, s, e)->0,
            ) || holds_value_for_edge(l, t2, e, parent(d3, s, e)->0) by {
                assert(parent(d3, s, e) == parent(d, s, e));
                let p = parent(d3, s, e)->0;
                assert(p.0 < t.steps.len() ==> line(t2.steps, p) == line(t.steps, p));
                assert(parent(d3, s, l.input_edge) == parent(d, s, l.input_edge));
            }
        }
        if ln.req is Some && !ln.is_client() {
            let r = ln.req->0;
            assert forall|e: EdgeId| #[trigger] parent(d3, s, e) is Some implies q_parent_ok(
                d3,
                l,
                t2,
                r,
                e,
                parent(d3, s, e)->0,
            ) by {
                assert(parent(d3, s, e) == parent(d, s, e));
                let p = parent(d, s, e)->0;
                assert(q_parent_ok(d, l, t, r, e, p));
                if nonclient_of(t, r, p) {
                    assert(line(t2.steps, p) == line(t.steps, p));
                }
            }
        }
        if ln.is_client() && t.reqs[ln.req->0].last == Some(s) {
            assert(t2.reqs[ln.req->0].last == Some(s));
        }
    }
}

/// In a right record, a step's input chain is as long as the input tokens that its line says the
/// chain took in.
pub proof fn lemma_took_len(t: LineageLog, d: StepGraph, e: EdgeId, s: StepId)
    requires
        requests_ok(t, d, e),
        s.0 < d.steps.len(),
        line(t.steps, s).took is Some,
    ensures
        edge_chain(d, e, s).len() == line(t.steps, s).took->Some_0.len(),
{
    reveal(requests_ok);
    assert(line_ok(t.steps, d, e, s));
    assert(held(t.steps, edge_chain(d, e, s), line(t.steps, s).took->Some_0));
}

/// If the input tokens of a new step's chain are known, so are those of its parent on the input
/// edge (S8).
pub proof fn lemma_known_parent(
    t: LineageLog,
    d: StepGraph,
    d2: StepGraph,
    e: EdgeId,
    news: Seq<PushedStep>,
    j: int,
    t2: LineageLog,
)
    requires
        news_ok(t, d, d2, e, news, j),
        0 <= j < news.len(),
        news[j].took is Some,
        t.steps.len() == d.steps.len(),
        forall|i: int| 0 <= i < t.steps.len() ==> #[trigger] t2.steps[i] == t.steps[i],
        forall|i: int|
            0 <= i < news.len() ==> (#[trigger] t2.steps[t.steps.len() + i]).took == news[i].took,
    ensures
        parent(d2, StepId((d.steps.len() + j) as nat), e) matches Some(p) ==> line(
            t2.steps,
            p,
        ).took is Some,
{
    reveal(news_ok);
    if let Some(p) = parent(d2, StepId((d.steps.len() + j) as nat), e) {
        if p.0 < d.steps.len() {
            assert(t2.steps[p.0 as int] == t.steps[p.0 as int]);
        } else {
            let i = p.0 - d.steps.len();
            assert(p.0 < d.steps.len() + j);
            assert(t2.steps[t.steps.len() + i].took == news[i].took);
        }
    }
}

} // verus!
