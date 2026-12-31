//! **The outputs that were written down, owed and handed out, after a record that computes a
//! value** (`lemma_values_outputs`). The record gives none, so all three are the old ones, in a run
//! that goes on.
//!
//! What is left to show is that the records still take the run's steps in turn: the record runs the
//! one new step, and names no later one.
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
use super::super::proved::{
    clients::lemma_kept_later, readouts_noted::lemma_added_in_turn, value_sent::lemma_value_sent,
};
#[cfg(verus_keep_ghost)]
use crate::execution_state::steps::submit::run_later;
use super::super::*;
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::submit::{steps_between, took_in_right};
use super::value::*;
#[cfg(verus_keep_ghost)]
use super::{value_grew_proof::lemma_value_more, value_sources_proof::lemma_value_path};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    path::{
        calls::{
            given::{lemma_hosts_later, lemma_later_parts},
        },
        groups::lemma_path,
    },
    readouts::emit::{lemma_emitted_later, lemma_outputs_later, outputs_right},
    session_run::lemma_records_are,
    step_records::steps_in_turn,
    steps_took::steps_right,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::lemma_names_below;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{records_extend, run_extends};
use coral_spec::model::graph::StepId;
use coral_spec::execution::memory::ItemKey;
use vstd::prelude::*;

verus! {

/// The record runs the one new step, and all that it names is of that step or an older one.
proof fn lemma_value_steps<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(old: ExecutionState<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        values_judged(old, s),
        0 < old.handle.steps().step_graph().steps.len(),
    ensures
        ({
            let (x, n0) = (s.at().steps@, old.handle.steps().step_graph().steps.len());
            x.steps == steps_between(n0, n0 + 1) && forall|key: ItemKey| #[trigger]
                x.names.contains_key(key) ==> x.names[key].0 < n0 + 1
        }),
{
    let (bt, n0) = (s.batch, old.handle.steps().step_graph().steps.len());
    reveal(values_judged);
    reveal(row_of_value);
    coral_runtime_execution::session::names::lemma_value_steps(bt);
    assert(bt.wf() && bt.load@ == StepId(0) && bt.den().len() == 1 && bt.den()[0].chain == seq![
        StepId(n0),
    ] && bt.steps() == seq![StepId(n0)]);
    assert(s.at().steps@.steps == bt.steps());
    assert(s.at().steps@.steps =~= steps_between(n0, n0 + 1));
    bt.lemma_batch();
    lemma_names_below(bt.den(), StepId(0), n0 + 1);
}

/// **The run's steps are the lineage's**, before the call and after it: with the new step if the
/// record is on the list.
proof fn lemma_value_step_graphs<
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
        t.turned(),
        values_out(t, s),
    ensures
        t.w.r.step_graph == t.old.handle.steps().step_graph(),
        t.w2.r.step_graph == if values_listed(t) {
            t.new.handle.steps().step_graph()
        } else {
            t.old.handle.steps().step_graph()
        },
{
    let (a, b) = (t.old.handle.steps(), t.new.handle.steps());
    lemma_value_sent(t, s);
    reveal(ExecutionState::is_run);
    assert(a.step_graph().steps.take(a.step_graph().steps.len() as int) =~= a.step_graph().steps
        && b.step_graph().steps.take(b.step_graph().steps.len() as int) =~= b.step_graph().steps);
    assert(b.value_linked(a, s.value, s.unit)) by {
        reveal(values_out);
    }
    Lineage::lemma_value_linked(b, a, s.value, s.unit);
    assert(b.step_graph().steps.take(a.step_graph().steps.len() as int) =~= a.step_graph().steps);
}

/// **The records still take the run's steps in turn.**
proof fn lemma_value_in_turn<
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
        t.turned(),
        values_out(t, s),
        t.w2.d == t.w.d && steps_in_turn(t.w.r),
    ensures
        steps_in_turn(t.w2.r),
{
    let (p0, p1, r0, r1, d) = (t.old.path.view(), t.new.path.view(), t.w.r, t.w2.r, t.w.d);
    let (a, b, l0, l1) = (t.old.handle.steps(), t.new.handle.steps(), p0.lists.2, p1.lists.2);
    let k = l0.len();
    lemma_value_sent(t, s);
    lemma_value_more(t, s);
    lemma_value_path(t, s);
    assert(path_holds(p0, d, r0)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p0, d, r0);
    lemma_path(p1, d, r1);
    lemma_records_are(l0, r0);
    lemma_records_are(l1, r1);
    a.lemma_load(StepId(0));
    assert(values_judged(t.old, s)) by {
        reveal(values_out);
    }
    lemma_value_steps(t.old, s);
    lemma_value_step_graphs(t, s);
    assert forall|i: int| 0 <= i < r0.invocations.len() implies (#[trigger] r1.invocations[i]).steps
        == r0.invocations[i].steps && r1.invocations[i].names == r0.invocations[i].names by {
        assert(l0[i] == l1.subrange(0, l0.len() as int)[i]);
        assert(l1[i].steps == r1.invocations[i].steps && l0[i].steps == r0.invocations[i].steps);
    }
    if values_listed(t) {
        let x = s.at().steps@;
        assert(l1.last() == l1[k as int] && l1[k as int].steps == r1.invocations[k as int].steps
            && l1[k as int].names == r1.invocations[k as int].names);
        assert(r1.invocations[k as int].steps =~= x.steps && r1.invocations[k as int].names
            == x.names);
    }
    b.lemma_step_graph_wf();
    lemma_added_in_turn(r0, r1, k);
}

/// Nothing was written down, and what was written before is still of its record under the longer
/// list.
proof fn lemma_value_emitted<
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
        t.turned(),
        values_out(t, s),
        run_later(t.w, t.w2),
    ensures
        emitted_right(t.new.session(), t.w2, t.new.reads.collected()),
{
    let (p0, p1, c) = (t.old.path.view(), t.new.path.view(), t.old.reads.collected());
    let (h, h2) = (t.old.session(), t.new.session());
    lemma_value_sent(t, s);
    assert(emitted_right(h, t.w, c)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    lemma_later_parts(p0, p1);
    lemma_hosts_later(p0, p1);
    reveal(values_out);
    assert(h.kinds.is_prefix_of(h2.kinds)) by {
        assert(h2.kinds.subrange(0, h.kinds.len() as int) =~= h.kinds);
    }
    assert(h2.emitted == h.emitted);
    reveal(run_later);
    reveal(run_extends);
    reveal(records_extend);
    lemma_emitted_later(h, h2, t.w, t.w2, c, c);
}

/// The record owes nobody an output, so the notes are the old ones, in a run that goes on.
proof fn lemma_value_owed<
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
        t.turned(),
        values_out(t, s),
        run_later(t.w, t.w2),
        t.new.runs == t.old.runs && run_later(t.old.stitched(t.w), t.new.stitched(t.w2)),
    ensures
        outputs_right(t.new.reads, t.seen()),
{
    let (x, y) = (t.old.reads, t.new.reads);
    let v0 = SeenOutputs {
        served: t.old.stitched(t.w),
        links: t.old.links(),
        schema: t.old.handle.steps().schema(),
    };
    lemma_value_sent(t, s);
    assert(outputs_right(x, v0)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    assert(steps_in_turn(t.w.r)) by {
        reveal(outputs_right);
        super::super::proved::stitched::lemma_stitched_turns(t.w, t.old.links(), t.old.later());
    }
    reveal(run_later);
    lemma_value_in_turn(t, s);
    super::super::proved::stitched::lemma_stitched_turns(t.w2, t.new.links(), t.new.later());
    lemma_outputs_later(x, v0, t.new.stitched(t.w2));
    reveal(values_out);
    reveal(outputs_right);
    assert(y.ready() == x.ready() && y.owed() == x.owed());
}

/// The emitter is the old one, and its facts hold of the longer run, whose table names only
/// admitted requests.
proof fn lemma_value_delivery<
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
        t.turned(),
        values_out(t, s),
        run_later(t.old.stitched(t.w), t.new.stitched(t.w2)) && took_in_right(t),
        requests_admitted(t.new.delivery.emitter(), t.new.handle, t.new.later()),
    ensures
        delivery_right(t.new.delivery, t.new.handle, t.new.stitched(t.w2)),
{
    let (d, h0, h1) = (t.new.delivery, t.old.handle, t.new.handle);
    lemma_value_sent(t, s);
    assert(delivery_right(t.old.delivery, h0, t.old.stitched(t.w))) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    assert(d.inv(&h1.outputs(), &h1.rule(), h1.steps().schema(), t.old.stitched(t.w))) by {
        reveal(values_out);
        reveal(delivery_right);
    }
    // The table names registered requests. Each of those was admitted or is a later run, and the
    // stitched run has no later runs.
    assert(d.emitter().invocations_only_admitted(t.new.stitched(t.w2).m)) by {
        reveal(steps_right);
        lemma_stitched_admitted(d.emitter(), h1, t.new.later(), t.w2, t.new.links());
    }
    lemma_kept_later::<L::Ops, R, W>(d, h1, t.old.stitched(t.w), t.new.stitched(t.w2));
}

/// `lemma_values_outputs`.
pub(super) proof fn lemma_value_gives_none<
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
        t.turned(),
        values_out(t, s),
        run_later(t.w, t.w2) && took_in_right(t),
        t.new.runs == t.old.runs && run_later(t.old.stitched(t.w), t.new.stitched(t.w2)),
        requests_admitted(t.new.delivery.emitter(), t.new.handle, t.new.later()),
    ensures
        emitted_right(t.new.session(), t.w2, t.new.reads.collected()) && outputs_right(
            t.new.reads,
            SeenOutputs {
                served: t.new.stitched(t.w2),
                links: t.new.links(),
                schema: t.new.handle.steps().schema(),
            },
        ),
        delivery_right(t.new.delivery, t.new.handle, t.new.stitched(t.w2)),
{
    lemma_value_emitted(t, s);
    lemma_value_owed(t, s);
    lemma_value_delivery(t, s);
}

} // verus!
