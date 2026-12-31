//! The record of a run cut to its first `n` steps (`record_below`): the lines of those steps, and
//! every registered request with its last input step when that step is below `n`. Every fact of a
//! step names that step, earlier steps, and its request's last input step when that is earlier, so
//! the cut record is right for the cut step graph and keeps `step_ok` and `record_step_graph_ok`
//! (`lemma_record_ok_below`).
//!
//! The cut record keeps every registered request; the requests that the request map of the cut run
//! speaks of (its table) are only those that have their last input step in it. A request whose last
//! input step comes at or after the cut, still in its prompt there, keeps its input in the cut
//! record but is in no table of the cut run. The lemmas hold for any `n`; the producer cuts at a
//! record boundary (`invocations_floor`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::step_graph::*;
use super::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::edge_chain;

verus! {

/// A last input step in the record cut to its first `n` steps: kept when it is below `n`.
// verus-lint: allow(no-new-open-spec): the cut record states each request's last input step with it
pub open spec fn last_below(x: Option<StepId>, n: nat) -> Option<StepId> {
    if x matches Some(s) && s.0 < n {
        x
    } else {
        None
    }
}

/// A request's line in the record cut to its first `n` steps: its last input step is left out when
/// it is not below `n`.
// verus-lint: allow(no-new-open-spec): the cut record states each request's line with it
pub open spec fn line_below(rl: ReqLine, n: nat) -> ReqLine {
    ReqLine { last: last_below(rl.last, n), ..rl }
}

/// **The record cut to its first `n` steps.**
// verus-lint: allow(no-new-open-spec): the request map of a cut run reads the cut record with it
pub open spec fn record_below(t: LineageLog, n: nat) -> LineageLog {
    LineageLog {
        steps: t.steps.take(n as int),
        reqs: t.reqs.map_values(|rl: ReqLine| line_below(rl, n)),
    }
}

/// The step graph cut to its first `n` steps.
// verus-lint: allow(no-new-open-spec): the cut run's step graph is stated with it
pub open spec fn step_graph_upto(d: StepGraph, n: nat) -> StepGraph {
    StepGraph { steps: d.steps.take(n as int), ..d }
}

/// What the cut record says of a registered request: it is still registered, and its last input
/// step, if the cut record has one, is the one it had.
pub proof fn lemma_request_below(t: LineageLog, n: nat, q: ReqId)
    ensures
        record_below(t, n).reqs.contains_key(q) == t.reqs.contains_key(q),
        t.reqs.contains_key(q) ==> record_below(t, n).reqs[q] == line_below(t.reqs[q], n),
{
}

/// Step `s` below `n` keeps its line, and its chain on edge `e`, in the cut record and the cut step
/// graph.
pub(in crate::lineage) proof fn lemma_step_chain_below(
    t: LineageLog,
    d: StepGraph,
    e: EdgeId,
    n: nat,
    s: StepId,
)
    requires
        t.steps.len() == d.steps.len(),
        n <= d.steps.len(),
        s.0 < n,
    ensures
        edge_chain(d, e, s) == edge_chain(step_graph_upto(d, n), e, s),
        forall|i: int|
            0 <= i < edge_chain(d, e, s).len() ==> (#[trigger] edge_chain(d, e, s)[i]).0 <= s.0
                && line(record_below(t, n).steps, edge_chain(d, e, s)[i]) == line(
                t.steps,
                edge_chain(d, e, s)[i],
            ),
        line(record_below(t, n).steps, s) == line(t.steps, s),
{
    let dn = step_graph_upto(d, n);
    assert(dn.steps.is_prefix_of(d.steps));
    lemma_chain_extends(dn, d, e, s);
    lemma_chain_rises(d, e, s);
    let c = edge_chain(d, e, s);
    assert forall|i: int| 0 <= i < c.len() implies (#[trigger] c[i]).0 <= s.0 by {
        if i < c.len() - 1 {
            assert(c[i].0 < c[c.len() - 1].0);
        }
    }
}

/// **A right record cut to its first `n` steps is right for the step graph cut there.**
pub proof fn lemma_requests_below(t: LineageLog, d: StepGraph, e: EdgeId, n: nat)
    requires
        requests_ok(t, d, e),
        n <= d.steps.len(),
    ensures
        requests_ok(record_below(t, n), step_graph_upto(d, n), e),
{
    reveal(requests_ok);
    let tn = record_below(t, n);
    let dn = step_graph_upto(d, n);
    assert forall|s: StepId| s.0 < dn.steps.len() implies #[trigger] line_ok(
        tn.steps,
        dn,
        e,
        s,
    ) by {
        assert(line_ok(t.steps, d, e, s));
        lemma_step_chain_below(t, d, e, n, s);
    }
    assert forall|q: ReqId| #[trigger] tn.reqs.contains_key(q) implies req_ok(tn, q) by {
        lemma_request_below(t, n, q);
        assert(req_ok(t, q));
    }
}

/// Step `s` below `n` keeps `step_ok` in the cut step graph and record.
proof fn lemma_step_ok_below(d: StepGraph, l: StepGraphLinks, t: LineageLog, n: nat, s: StepId)
    requires
        step_ok(d, l, t, s),
        t.steps.len() == d.steps.len(),
        n <= d.steps.len(),
        s.0 < n,
    ensures
        step_ok(step_graph_upto(d, n), l, record_below(t, n), s),
{
    let tn = record_below(t, n);
    let dn = step_graph_upto(d, n);
    reveal(step_ok);
    reveal(known_input_tokens_ok);
    let ln = line(t.steps, s);
    assert(line(tn.steps, s) == ln);
    assert(dn.steps[s.0 as int] == d.steps[s.0 as int]);
    if let Some(q) = ln.req {
        lemma_request_below(t, n, q);
    }
    assert forall|e: EdgeId| #[trigger] parent(dn, s, e) == parent(d, s, e) by {}
    assert forall|p: StepId| p.0 < s.0 implies (#[trigger] is_load_step_in_log(dn, l, tn, p))
        == is_load_step_in_log(d, l, t, p) by {
        assert(dn.steps[p.0 as int] == d.steps[p.0 as int]);
        assert(line(tn.steps, p) == line(t.steps, p));
    }
    if ln.token is Some {
        reveal(step_parents_ok);
        assert forall|e: EdgeId| #[trigger] parent(dn, s, e) is Some implies (parent(
            dn,
            s,
            e,
        ) matches Some(p) ==> parent(dn, s, l.input_edge) == Some(p) || e == l.load_edge
            && is_load_step_in_log(dn, l, tn, p) || holds_value_for_edge(l, tn, e, p)) by {
            assert(parent(dn, s, e) == parent(d, s, e));
            assert(line(tn.steps, parent(d, s, e)->0) == line(t.steps, parent(d, s, e)->0));
            assert(parent(dn, s, l.input_edge) == parent(d, s, l.input_edge));
        }
    }
    if ln.req is Some && !ln.is_client() {
        let q = ln.req->0;
        reveal(q_parents_ok);
        assert forall|e: EdgeId| #[trigger] parent(dn, s, e) is Some implies (parent(
            dn,
            s,
            e,
        ) matches Some(p) ==> q_parent_ok(dn, l, tn, q, e, p)) by {
            assert(parent(dn, s, e) == parent(d, s, e));
            let p = parent(d, s, e)->0;
            assert(q_parent_ok(d, l, t, q, e, p));
            assert(line(tn.steps, p) == line(t.steps, p));
        }
    }
}

/// **The record cut to its first `n` steps** is right for the step graph cut there. Every step
/// keeps `step_ok`, so the cut record meets `record_step_graph_ok`. Every registered request stays
/// registered, and keeps its last input step if that step is below `n`.
pub proof fn lemma_record_ok_below(d: StepGraph, l: StepGraphLinks, t: LineageLog, n: nat)
    requires
        requests_ok(t, d, l.input_edge),
        steps_ok(d, l, t),
        n <= d.steps.len(),
    ensures
        requests_ok(record_below(t, n), step_graph_upto(d, n), l.input_edge),
        steps_ok(step_graph_upto(d, n), l, record_below(t, n)),
        record_step_graph_ok(step_graph_upto(d, n), l, record_below(t, n)),
{
    lemma_ok_len(t, d, l.input_edge);
    lemma_requests_below(t, d, l.input_edge, n);
    reveal(steps_ok);
    let dn = step_graph_upto(d, n);
    let tn = record_below(t, n);
    assert forall|s: StepId| s.0 < dn.steps.len() implies #[trigger] step_ok(dn, l, tn, s) by {
        assert(step_ok(d, l, t, s));
        lemma_step_ok_below(d, l, t, n, s);
    }
    lemma_step_graph_from_steps(dn, l, tn);
}

} // verus!
