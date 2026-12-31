//! **The plan invocations of a run like the example's are the ones that its submitted records and
//! its trace give** (`steps_written`, a line of `path_run`): whatever the run's logs are, the
//! records' events are the trace's, in its order.
//!
//! `run_subs` is the list of the submitted records, a value of the session's state.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::producer::{lemma_steps_written, steps_written},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    coral_spec::execution::run::written::{BodyValues, SubmittedInvocation, plans_run, written},
    super::like::steps_like,
    super::plans::*,
    super::rules::lemma_ref_order,
    super::run::*,
    super::world::*,
};
#[cfg(verus_keep_ghost)]
use {
    coral_theorems::execution::run::written::bodies::lemma_written_bodies,
    coral_theorems::execution::run::written::{
        lemma_ops_once, lemma_written_replays, lemma_written_shape,
    },
};
use vstd::prelude::*;

verus! {

/// Record `k` as it was submitted.
pub open spec fn submitted(k: nat) -> SubmittedInvocation {
    SubmittedInvocation {
        steps: run_invocation(k).steps,
        plan: plan_of(k),
        args: run_args(k),
        names: run_names(k),
    }
}

/// The submitted records.
pub open spec fn run_subs() -> Seq<SubmittedInvocation> {
    Seq::new(n_records(), |k: int| submitted(k as nat))
}

// ---------------------------------------------------------------- The records over the trace
/// The inner values of each unit of the run.
spec fn run_bodies() -> BodyValues {
    |k: nat, u: int| body_of(k, u as nat)
}

/// The plan invocations that the submitted records and the run's trace give.
spec fn run_written(d: Deployment) -> Seq<PlanInvocation> {
    written(d, run_subs(), run_device_trace(), run_bodies())
}

/// Each submitted record runs a plan with units, each of one event.
pub proof fn lemma_subs_run(d: Deployment)
    requires
        runs_on(d),
    ensures
        plans_run(d, run_subs()),
        forall|k: int, u: int|
            0 <= k < n_records() && 0 <= u < n_units(k as nat) ==> (#[trigger] contract_of(
                d,
                plan_of(k as nat),
                u,
            )).events.len() == 1,
        forall|k: int|
            0 <= k < n_records() ==> d.plans[#[trigger] plan_of(k as nat) as int].units.len()
                == n_units(k as nat),
{
    assert forall|k: int, u: int| 0 <= k < n_records() && 0 <= u < n_units(k as nat) implies (
    #[trigger] contract_of(d, plan_of(k as nat), u)).events.len() == 1 by {
        let j = event_at(k as nat, u as nat);
        lemma_unit_at(k as nat, u as nat);
        assert(event_right(d, j));
        reveal(event_right);
    }
    reveal(plans_run);
    let l = run_subs();
    assert forall|k: int, u: int|
        0 <= k < l.len() && 0 <= u < d.plans[l[k].plan as int].units.len() implies (
    #[trigger] contract_of(d, l[k].plan, u)).events.len() >= 1 by {
        assert(contract_of(d, plan_of(k as nat), u).events.len() == 1);
    }
}

/// The written records' shape: each unit has one event.
proof fn lemma_written_counts(d: Deployment)
    requires
        runs_on(d),
    ensures
        run_written(d).len() == n_records(),
        invocation_entry(run_written(d)[0]) == run_mem(0),
        forall|k: int|
            0 <= k < n_records() ==> invocation_shape_ok(d, #[trigger] run_written(d)[k])
                && run_written(d)[k].units.len() == n_units(k as nat),
        forall|k: int, u: int|
            0 <= k < n_records() && 0 <= u < n_units(k as nat) ==> (#[trigger] run_written(
                d,
            )[k].units[u]).events.len() == 1,
        forall|k: int|
            0 <= k < n_records() - 1 ==> invocation_exit(#[trigger] run_written(d)[k])
                == invocation_entry(run_written(d)[k + 1]),
{
    reveal(run_device_trace);
    lemma_subs_run(d);
    lemma_written_shape(d, run_subs(), run_device_trace(), run_bodies());
    let w = run_written(d);
    assert forall|k: int, u: int| 0 <= k < n_records() && 0 <= u < n_units(k as nat) implies (
    #[trigger] w[k].units[u]).events.len() == 1 by {
        assert(w[k].plan == plan_of(k as nat));
        assert(contract_of(d, plan_of(k as nat), u).events.len() == 1);
    }
}

/// The written record of event `j`.
spec fn written_at(d: Deployment, j: nat) -> EventExecution {
    run_written(d)[record_of(j) as int].units[unit_of(j) as int].events[0]
}

/// The written record of event `j` is the run's step event.
proof fn lemma_written_event(d: Deployment, r0: Run, j: nat)
    requires
        runs_on(d),
        r0.trace == run_device_trace() && steps_like(r0),
        j < n_events(),
    ensures
        written_at(d, j) == step_event(j),
    decreases j,
{
    let w = run_written(d);
    lemma_subs_run(d);
    lemma_written_counts(d);
    lemma_event_at(j);
    lemma_op_event(j);
    let r = Run { invocations: w, ..r0 };
    lemma_names_once(r0);
    lemma_ops_once(r0);
    lemma_written_replays(d, run_subs(), run_bodies(), r);
    assert(op_replayed(r, j as int)) by {
        reveal(invocations_replay);
        assert(r.trace.ops[j as int] == run_op(j));
        assert(w[record_of(j) as int].units[unit_of(j) as int].events.len() == 1);
    }
    assert(written_at(d, j).m0 == run_mem(j)) by {
        if j > 0 {
            let i = (j - 1) as nat;
            lemma_event_at(i);
            lemma_written_event(d, r0, i);
            let k = record_of(i) as int;
            assert(w[k].units[unit_of(i) as int].events.len() == 1);
            assert(invocation_shape_ok(d, w[k]));
            if record_of(j) == k {
                assert(unit_of(j) == unit_of(i) + 1);
                assert(exit(w[k].units[unit_of(i) as int]) == entry(
                    w[k].units[unit_of(i) as int + 1],
                ));
            } else {
                assert(record_of(j) == k + 1 && unit_of(j) == 0 && unit_of(i) == n_units(k as nat)
                    - 1);
                assert(invocation_exit(w[k]) == invocation_entry(w[k + 1]));
            }
        }
    }
    lemma_mem_step(j);
}

/// No two ops of the trace are one event.
proof fn lemma_names_once(r: Run)
    requires
        r.trace == run_device_trace() && steps_like(r),
    ensures
        ops_name_events(r),
{
    reveal(ops_name_events);
    lemma_op_event(0);
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() implies r.trace.ops[i].step < r.invocations.len()
        && r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan
        && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
        && r.trace.ops[i].local
        < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len() by {
        lemma_op_event(i as nat);
        lemma_event_at(i as nat);
        assert(op_ref(run_op(i as nat)).local == 0);
    }
    assert forall|i: int, i2: int| 0 <= i < i2 < r.trace.ops.len() implies (
    #[trigger] r.trace.ops[i]).step != (#[trigger] r.trace.ops[i2]).step || r.trace.ops[i].unit
        != r.trace.ops[i2].unit || r.trace.ops[i].local != r.trace.ops[i2].local by {
        lemma_op_event(i as nat);
        lemma_op_event(i2 as nat);
        lemma_ref_order(i as nat, i2 as nat);
        assert(op_ref(run_op(i as nat)) != op_ref(run_op(i2 as nat)));
    }
}

/// Written record `k`, without its units: it is the run's, and each unit has the record's arguments
/// and the run's inner values.
proof fn lemma_written_head(d: Deployment, k: nat)
    requires
        runs_on(d),
        k < n_records(),
    ensures
        ({
            let (s, w) = (run_invocation(k), run_written(d)[k as int]);
            &&& w.steps == s.steps && w.plan == s.plan && w.args == s.args && w.names == s.names
                && w.units.len() == n_units(k)
            &&& forall|u: int|
                0 <= u < n_units(k) ==> (#[trigger] w.units[u]).args == run_args(k)
                    && w.units[u].body_values == body_of(k, u as nat)
        }),
{
    lemma_subs_run(d);
    lemma_written_counts(d);
    lemma_written_shape(d, run_subs(), run_device_trace(), run_bodies());
    lemma_written_bodies(d, run_subs(), run_device_trace(), run_bodies());
    let w = run_written(d)[k as int];
    assert(run_subs()[k as int] == submitted(k));
    assert(invocation_shape_ok(d, w));
}

/// Unit `u` of written record `k` is the run's.
proof fn lemma_written_unit(d: Deployment, r: Run, k: nat, u: nat)
    requires
        runs_on(d),
        r.trace == run_device_trace() && steps_like(r),
        k < n_records() && u < n_units(k),
    ensures
        run_invocation(k).units[u as int] == run_written(d)[k as int].units[u as int],
{
    let (a, b) = (run_invocation(k).units[u as int], run_written(d)[k as int].units[u as int]);
    let j = event_at(k, u);
    lemma_run_record(k);
    lemma_written_head(d, k);
    lemma_written_counts(d);
    lemma_unit_at(k, u);
    lemma_written_event(d, r, j);
    assert(written_at(d, j) == b.events[0]);
    assert(a.events =~= b.events);
}

/// Written record `k` is the run's.
proof fn lemma_written_record(d: Deployment, r: Run, k: nat)
    requires
        runs_on(d),
        r.trace == run_device_trace() && steps_like(r),
        k < n_records(),
    ensures
        run_invocation(k) == run_written(d)[k as int],
{
    let (s, w) = (run_invocation(k), run_written(d)[k as int]);
    lemma_written_head(d, k);
    assert forall|u: int| 0 <= u < n_units(k) implies s.units[u] == #[trigger] w.units[u] by {
        lemma_written_unit(d, r, k, u as nat);
    }
    assert(s.units =~= w.units);
}

/// **The run's plan invocations are those that its submitted records and its trace give.**
proof fn lemma_steps_are_written(d: Deployment, r: Run)
    requires
        runs_on(d),
        r.trace == run_device_trace() && steps_like(r),
    ensures
        r.invocations == run_written(d),
{
    lemma_written_counts(d);
    assert forall|k: int| 0 <= k < n_records() implies #[trigger] r.invocations[k] == run_written(
        d,
    )[k] by {
        lemma_written_record(d, r, k as nat);
    }
    assert(r.invocations =~= run_written(d));
}

/// **The plan invocations are the submitted ones over the trace**, of every run with the example's
/// records and trace, whatever its logs are.
pub proof fn lemma_steps_written_of(d: Deployment, r: Run)
    requires
        runs_on(d),
        r.trace == run_device_trace() && steps_like(r),
    ensures
        steps_written(d, r),
{
    lemma_subs_run(d);
    lemma_steps_are_written(d, r);
    lemma_steps_written(d, r, run_subs(), run_bodies());
}

} // verus!
