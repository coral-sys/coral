//! **What a record that computes a value adds, seen from outside** (`lemma_values_grew`): one step
//! of no request, one record in flight, and one unit that holds the value. All else is as it was or
//! longer.
//!
//! `proved::value_sent::lemma_value_sent` has what the calls' contracts give of the lists and of
//! the engine's steps.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::proved::{sent::lemma_table_grew, value_sent::lemma_value_sent};
use super::super::*;
use super::run::*;
use super::value::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    leaves_given::leaf_value_rules,
    path::calls::given::lemma_submit_listed,
    request_table::{table_next, table_right},
    steps_took::{inputs_below, lemma_clauses, lemma_took, settled},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{step_graph_links, schema_links, record_below, Lineage};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::same_inputs;
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// What `value_sent::lemma_value_sent` leaves out: no more host reads, one more submission in
/// flight after an Ok, and the lineage goes on.
pub(super) proof fn lemma_value_more<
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
        ({
            let (p0, p1, a, b) = (
                t.old.path.view(),
                t.new.path.view(),
                t.old.handle.steps(),
                t.new.handle.steps(),
            );
            &&& p1.lists.1 == p0.lists.1 && (s.r is Ok ==> p1.in_flight.len() == p0.in_flight.len()
                + 1)
            &&& a.step_graph().steps.is_prefix_of(b.step_graph().steps)
                && a.requests().steps.is_prefix_of(b.requests().steps) && reqs_later(
                a.requests(),
                b.requests(),
            )
        }),
{
    lemma_value_sent(t, s);
    reveal(values_out);
    lemma_submit_listed(
        (t.old.path.view(), t.new.path.view()),
        s.tables,
        s.c,
        s.at(),
        s.r,
        t.old.path.startup().served().d(),
    );
    Lineage::lemma_value_linked(t.new.handle.steps(), t.old.handle.steps(), s.value, s.unit);
    reveal(reqs_later);
}

/// **What the steps took in and the request table only grow**, from a run of the state before.
proof fn lemma_value_took<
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
        requests_kept(t.old.table@, t.new.table@) && took_later(
            t.old.took@,
            t.new.took@,
            t.old.ran(),
        ),
{
    lemma_value_sent(t, s);
    lemma_value_more(t, s);
    let (w, l, rule, n) = (t.w, t.links(), t.old.handle.rule(), t.new.ran());
    let (a, b, v) = (
        t.old.handle.steps(),
        t.new.handle.steps(),
        leaf_value_rules::<L::Ops, R>(rule),
    );
    let n0 = a.step_graph().steps.len();
    let step_graph = StepGraph { steps: b.step_graph().steps.take(n as int), ..b.step_graph() };
    let w2 = Served {
        r: Run { step_graph, ingress: t.new.took@.values, engine_fed: t.new.took@.fed, ..w.r },
        m: t.new.table@,
        ..w
    };
    assert(w.m == t.old.table@ && w.r.ingress == t.old.took@.values && w.r.engine_fed
        == t.old.took@.fed && w.r.step_graph.steps == a.step_graph().steps.take(n0 as int)) by {
        reveal(ExecutionState::is_run);
    }
    assert(a.step_graph().steps.take(n0 as int) =~= a.step_graph().steps);
    assert(rule == t.old.path.startup().step_rule() && schema_links(a.schema()) == step_graph_links(
        l,
    )) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    assert(requests_right(a, w, rule)) by {
        assert(t.old.run_holds(w));
        reveal(ExecutionState::run_holds);
    }
    assert(inputs_below(w.r) && table_right(w, l, a.requests())) by {
        reveal(requests_right);
        lemma_clauses::<L::Ops, R>(a, w, rule);
    }
    assert(settled(b, w, w2, l, v, n)) by {
        reveal(values_out);
        reveal(settled);
    }
    // The graph of the lineage is still the rule's, and each step has its line.
    super::super::proved::requests::lemma_ground_of(t.old, w);
    b.lemma_lines();
    lemma_took(b, w, w2, l, v, n);
    assert(took_later(t.old.took@, t.new.took@, t.old.ran())) by {
        reveal(same_inputs);
        reveal(took_later);
    }
    assert(w2.m == table_next(w.m, record_below(b.requests(), n), step_graph, l)) by {
        reveal(values_out);
    }
    lemma_table_grew(a, b, w, w2, l, n);
}

/// `lemma_values_grew`.
pub(super) proof fn lemma_value_grows<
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
        t.new.grew(&t.old) && t.new.same_clients(&t.old),
        s.r is Ok ==> t.new.next_record() == t.old.next_record() + 1 && t.new.in_flight()
            == t.old.in_flight() + 1,
        t.new.handle.steps().step_in_unit() == t.old.handle.steps().step_in_unit().insert(
            (s.value.kind, s.unit),
            StepId(t.old.handle.steps().step_graph().steps.len()),
        ),
{
    lemma_value_sent(t, s);
    lemma_value_more(t, s);
    lemma_value_took(t, s);
    reveal(values_out);
    Lineage::lemma_value_linked(t.new.handle.steps(), t.old.handle.steps(), s.value, s.unit);
    Emitter::lemma_extends_refl(&t.old.delivery.emitter());
    let (e, h, k) = (t.old.reads.emitted(), t.old.delivery.history(), t.old.kinds@);
    assert(e.is_prefix_of(e) && h.is_prefix_of(h) && k.is_prefix_of(k));
    assert(k =~= t.new.kinds@.subrange(0, k.len() as int));
}

} // verus!
