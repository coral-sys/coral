//! **The clients after a record that computes a value** ([`lemma_value_queue`]): the queue, the
//! places in it, the requests and the table of those that gave an output are what they were. The
//! new step is of no request, so no request has its first output by it.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::run::*;
use super::super::steps::value::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::requests_sent::lemma_upto_whole;
#[cfg(verus_keep_ghost)]
use super::value_sent::lemma_value_sent;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::{answer::terms_of, reqs_admitted};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::{
    has_first, lemma_table_drawn, table_next, table_whole,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{reqs_aux_inputs_keyed, steps_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    first_out_ok, line, record_below,
    requests::record_below::{lemma_request_below, line_below},
    Lineage,
};
use coral_runtime_session_tables::lineage::{requests::StepLine, LineageLog};
use coral_spec::model::graph::{Step, StepGraph, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::parent;
use coral_spec::serving::links::LinksV;
use coral_spec::serving::request::ReqId;
use vstd::prelude::*;

verus! {

/// **A step of no request gives none its first output**: a request that has one with it had it
/// before.
proof fn lemma_none_begins(
    a: (LineageLog, StepGraph),
    b: (LineageLog, StepGraph),
    x: (StepLine, Step),
    lk: LinksV,
    q: ReqId,
)
    requires
        b.0.steps == a.0.steps.push(x.0) && b.0.reqs == a.0.reqs && x.0.req is None,
        b.1 == (StepGraph { steps: a.1.steps.push(x.1), ..a.1 }) && a.0.steps.len()
            == a.1.steps.len(),
        a.0.reqs[q].last matches Some(l) ==> l.0 < a.0.steps.len(),
        has_first(b.0, b.1, lk, q),
    ensures
        has_first(a.0, a.1, lk, q),
{
    let (l, n) = (b.0.reqs[q].last->0, a.0.steps.len());
    let f = choose|f: StepId| #[trigger] first_out_ok(b.0, b.1, lk, q, l, f);
    assert(f.0 != n) by {
        if f.0 == n {
            assert(line(b.0.steps, f) == x.0);
        }
    }
    assert(b.1.steps[f.0 as int] == a.1.steps[f.0 as int] && b.0.steps[f.0 as int]
        == a.0.steps[f.0 as int]);
    assert(line(b.0.steps, f) == line(a.0.steps, f));
    assert(parent(b.1, f, lk.input_edge) == parent(a.1, f, lk.input_edge) && parent(
        b.1,
        f,
        lk.across,
    ) == parent(a.1, f, lk.across) && parent(b.1, f, lk.within) == parent(a.1, f, lk.within));
    assert(first_out_ok(a.0, a.1, lk, q, l, f));
}

/// **Each request that is served keeps its first output step in the table**, and no request is
/// added to it.
proof fn lemma_value_begun<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        begun_right(t.new.begun@, t.new.table@, t.new.delivery.emitter(), t.new.fault is Some),
{
    let (a, b, lk, n, n0) = (
        t.old.handle.steps(),
        t.new.handle.steps(),
        t.links(),
        t.new.ran(),
        t.old.handle.steps().step_graph().steps.len(),
    );
    let (e, begun, m) = (t.old.delivery.emitter(), t.old.begun@, t.old.table@);
    let (tn, dn) = (
        record_below(b.requests(), n),
        StepGraph { steps: b.step_graph().steps.take(n as int), ..b.step_graph() },
    );
    lemma_value_sent(t, s);
    reveal(values_out);
    Lineage::lemma_value_linked(b, a, s.value, s.unit);
    a.lemma_lines();
    lemma_upto_whole(a);
    lemma_upto_whole(b);
    assert(begun_right(begun, m, e, false)) by {
        t.old.lemma_begun_right();
    }
    assert(t.w.m == m && t.w.r.step_graph == a.step_graph()) by {
        reveal(ExecutionState::is_run);
        assert(a.step_graph().steps.take(n0 as int) =~= a.step_graph().steps);
    }
    assert(table_whole(t.w, lk, a.requests()) && steps_right(
        a,
        t.w,
        lk,
        coral_runtime_execution::session::leaves_given::leaf_value_rules::<L::Ops, R>(
            t.old.path.startup().step_rule(),
        ),
    )) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
        reveal(requests_right);
    }
    assert forall|q: ReqId| #[trigger] m.contains_key(q) implies tn.reqs.contains_key(q) by {
        reveal(steps_right);
        lemma_table_drawn(t.w, lk, a.requests());
    }
    assert(t.new.begun == t.old.begun && t.new.delivery == t.old.delivery && t.new.table@
        == table_next(m, tn, dn, lk));
    reveal(begun_right);
    reveal(table_next);
    if s.r is Ok {
        assert(b.step_graph().steps.take(n as int) =~= b.step_graph().steps);
        assert(tn == b.requests() && dn == b.step_graph());
        assert forall|q: ReqId| #[trigger]
            t.new.table@.contains_key(q) && e.request_is_served(q) implies begun.contains_key(
            q.0,
        ) by {
            if !m.contains_key(q) {
                let x = (b.requests().steps.last(), b.step_graph().steps.last());
                lemma_request_below(a.requests(), n0, q);
                assert(a.requests().reqs[q] == line_below(a.requests().reqs[q], n0));
                lemma_none_begins(
                    (a.requests(), a.step_graph()),
                    (b.requests(), b.step_graph()),
                    x,
                    lk,
                    q,
                );
                assert(has_first(
                    record_below(a.requests(), t.w.r.step_graph.steps.len()),
                    t.w.r.step_graph,
                    lk,
                    q,
                ));
                reveal(table_whole);
            }
        }
    }
}

/// `lemma_values_queue`.
pub(in crate::execution_state) proof fn lemma_value_queue<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        queue_right(
            t.new.intake,
            t.new.delivery.emitter(),
            t.new.handle,
            t.new.path.startup().spec_rule_index(),
        ),
        places_right(t.new.delivery.emitter(), t.new.reads.waits(), t.new.fault is Some)
            && ends_right(t.new.ends@, t.new.delivery.emitter(), t.new.reads.waits()),
        requests_admitted(t.new.delivery.emitter(), t.new.handle, t.new.later()) && gave_right(
            t.new.gave@,
            t.new.reads,
            t.new.handle,
        ),
        begun_right(t.new.begun@, t.new.table@, t.new.delivery.emitter(), t.new.fault is Some),
{
    let (e, h0, h1, rule) = (
        t.old.delivery.emitter(),
        t.old.handle,
        t.new.handle,
        t.old.path.startup().spec_rule_index(),
    );
    lemma_value_begun(t, s);
    lemma_value_sent(t, s);
    reveal(values_out);
    Lineage::lemma_value_linked(h1.steps(), h0.steps(), s.value, s.unit);
    assert(queue_right(t.old.intake, e, h0, rule) && places_right(e, t.old.reads.waits(), false)
        && ends_right(t.old.ends@, e, t.old.reads.waits()) && requests_admitted(
        e,
        h0,
        t.old.later(),
    ) && gave_right(t.old.gave@, t.old.reads, h0)) by {
        t.old.lemma_queue_right();
        t.old.lemma_places_right();
        t.old.lemma_ends_right();
        t.old.lemma_requests_admitted();
        t.old.lemma_gave_right();
    }
    assert(t.new.delivery == t.old.delivery && t.new.intake == t.old.intake && t.new.ends
        == t.old.ends && t.new.gave == t.old.gave && t.new.reads.waits() == t.old.reads.waits());
    assert(queue_right(t.new.intake, e, h1, rule)) by {
        reveal(queue_right);
        assert(terms_of(e, h1) == terms_of(e, h0));
    }
    assert(places_right(e, t.new.reads.waits(), t.new.fault is Some)) by {
        reveal(places_right);
    }
    assert(requests_admitted(e, h1, t.new.later())) by {
        reveal(requests_admitted);
        reveal(reqs_admitted);
        reveal(reqs_aux_inputs_keyed);
    }
    assert(gave_right(t.new.gave@, t.new.reads, h1)) by {
        reveal(gave_right);
    }
}

} // verus!
