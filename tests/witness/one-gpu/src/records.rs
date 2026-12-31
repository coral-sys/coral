//! **The records and the trace of a run**, from what `world` says that each event received and
//! computed: one text for each example whose `world` says it.
#[cfg(verus_keep_ghost)]
use {
    super::run::*, super::size::ROWS, super::world::*, coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*, coral_spec::model::eval::*,
    coral_spec::model::graph::*, coral_spec::execution::memory::*, coral_spec::execution::run::*,
};
use vstd::prelude::*;

verus! {

/// A pointer to the start of slot `k`.
pub open spec fn at_slot(k: nat) -> SlotWord {
    SlotWord::Ptr(Some(slot_addr(k)))
}

/// The calls of event `j`'s one part: one.
pub open spec fn part_sent(j: nat) -> Seq<Sent> {
    seq![sent_of(j)]
}

/// What a host row runs computes nothing.
pub proof fn lemma_host_computes_nothing(k: nat, u: nat)
    requires
        k < n_records() && u < n_units(k),
        row_of(event_at(k, u)) != DeviceId(1),
    ensures
        body_of(k, u) == IMap::<(int, int), Tensor>::empty(),
{
    lemma_unit_at(k, u);
    assert(body_of(k, u) =~= IMap::<(int, int), Tensor>::empty());
}

/// Unit `u` of record `k`. Opaque: `lemma_run_unit`.
#[verifier::opaque]
pub open spec fn run_unit(k: nat, u: nat) -> UnitEvent {
    UnitEvent {
        args: run_args(k),
        events: seq![step_event(event_at(k, u))],
        body_values: body_of(k, u),
    }
}

/// Unit `u` of record `k`, field by field.
pub proof fn lemma_run_unit(k: nat, u: nat)
    ensures
        run_unit(k, u).args == run_args(k),
        run_unit(k, u).events == seq![step_event(event_at(k, u))],
        run_unit(k, u).body_values == body_of(k, u),
{
    reveal(run_unit);
}

/// Record `k` as the session sent it, with the units that ran.
pub open spec fn run_invocation(k: nat) -> PlanInvocation {
    PlanInvocation {
        steps: steps_of(k),
        plan: plan_of(k),
        args: run_args(k),
        names: run_names(k),
        units: Seq::new(n_units(k), |u: int| run_unit(k, u as nat)),
    }
}

/// Event `j` as its row ran it, to the end.
pub open spec fn run_op(j: nat) -> DeviceOp {
    DeviceOp {
        step: record_of(j),
        plan: plan_of(record_of(j)),
        unit: unit_of(j),
        local: 0,
        sent: IMap::new(|l: nat| l < 1, |l: nat| sent_of(j)),
        staged: staged_of(j),
        unfinished: ISet::empty(),
        event: step_event(j),
    }
}

/// The output of step `s`: its token, which the host read from its record's outbox.
pub open spec fn run_emission(s: nat) -> Emission {
    let k = step_record(s);
    Emission {
        value: value_at(s, 5),
        out: token_of(s),
        invocation: k,
        via: 1,
        read: EventRef { step: k, unit: 5, local: 0 },
    }
}

/// **`es` are the run's outputs**: as many, each of the run's is in it, and no other. The run's are
/// of different steps, so with as many entries none stands twice. Where a record gives one output
/// they stand in the run's order too. Of two outputs of one record no order is asked: the engine
/// says none, and what a client reads takes its order from the chain of steps, not from this list.
pub open spec fn outputs_here(es: Seq<Emission>) -> bool {
    &&& ROWS == 1 ==> es == run_emitted()
    &&& es.len() == run_emitted().len()
    &&& forall|i: int| 0 <= i < es.len() ==> run_emitted().contains(#[trigger] es[i])
    &&& forall|i: int| 0 <= i < run_emitted().len() ==> es.contains(#[trigger] run_emitted()[i])
}

/// **The trace**: the events, one after another. Opaque: `lemma_op_event`.
#[verifier::opaque]
pub open spec fn run_device_trace() -> DeviceTrace {
    DeviceTrace { mem0: run_mem(0), ops: Seq::new(n_events(), |j: int| run_op(j as nat)) }
}

/// The plan invocations, in order.
pub open spec fn run_records() -> Seq<PlanInvocation> {
    Seq::new(n_records(), |k: int| run_invocation(k as nat))
}

/// Record `k`'s units, each of one event, and where it starts and ends.
pub proof fn lemma_run_record(k: nat)
    requires
        k < n_records(),
    ensures
        run_invocation(k).units.len() == n_units(k) && run_invocation(k).args == run_args(k)
            && run_invocation(k).plan == plan_of(k),
        forall|u: int|
            0 <= u < n_units(k) ==> {
                let x = #[trigger] run_invocation(k).units[u];
                &&& x == run_unit(k, u as nat) && x.args == run_args(k) && x.events.len() == 1
                    && x.events[0] == step_event(event_at(k, u as nat))
                &&& x.body_values == body_of(k, u as nat)
                &&& entry(x) == run_mem(event_at(k, u as nat)) && exit(x) == run_mem(
                    event_at(k, u as nat) + 1,
                )
            },
        invocation_entry(run_invocation(k)) == run_mem(first_event(k)),
        invocation_exit(run_invocation(k)) == run_mem(first_event(k) + n_units(k)),
{
    assert forall|u: int| 0 <= u < n_units(k) implies {
        let x = #[trigger] run_invocation(k).units[u];
        &&& x == run_unit(k, u as nat) && x.args == run_args(k) && x.events.len() == 1
            && x.events[0] == step_event(event_at(k, u as nat))
        &&& x.body_values == body_of(k, u as nat)
        &&& entry(x) == run_mem(event_at(k, u as nat)) && exit(x) == run_mem(
            event_at(k, u as nat) + 1,
        )
    } by {
        lemma_run_unit(k, u as nat);
    }
    assert(run_invocation(k).units[0] == run_unit(k, 0));
    assert(run_invocation(k).units[n_units(k) - 1] == run_unit(k, (n_units(k) - 1) as nat));
}

/// Op `j` of the trace is event `j`, of its record and with its record's plan.
pub proof fn lemma_op_event(j: nat)
    requires
        j < n_events(),
    ensures
        run_device_trace().ops.len() == n_events() && run_device_trace().ops[j as int] == run_op(j),
        op_ref(run_op(j)) == ref_of(j) && run_op(j).event == step_event(j) && run_op(j).unfinished
            == ISet::<DeviceId>::empty(),
        record_of(j) < n_records() && unit_of(j) < run_invocation(record_of(j)).units.len()
            && run_op(j).plan == run_invocation(record_of(j)).plan,
        run_invocation(record_of(j)).units[unit_of(j) as int].events.len() == 1,
        run_invocation(record_of(j)).units[unit_of(j) as int].events[0] == step_event(j),
{
    reveal(run_device_trace);
    lemma_event_at(j);
    lemma_run_record(record_of(j));
    assert(run_invocation(record_of(j)).units[unit_of(j) as int] == run_unit(
        record_of(j),
        unit_of(j),
    ));
}

/// **The trace runs back to back**, each op changing memory at its stores alone.
pub proof fn lemma_run_device_trace()
    ensures
        device_trace_wf(run_device_trace()) && run_device_trace().ops.len() == n_events(),
{
    let t = run_device_trace();
    reveal(run_device_trace);
    assert forall|i: int| 0 <= i < t.ops.len() implies same_outside(
        #[trigger] t.ops[i].event.m0,
        t.ops[i].event.m1,
        t.ops[i].event.stores,
    ) by {
        lemma_mem_step(i as nat);
    }
    assert forall|i: int| 0 <= i < t.ops.len() - 1 implies #[trigger] t.ops[i].event.m1 == t.ops[i
        + 1].event.m0 by {
        assert(t.ops[i] == run_op(i as nat) && t.ops[i + 1] == run_op((i + 1) as nat));
    }
    assert(t.ops[0] == run_op(0));
}

} // verus!
