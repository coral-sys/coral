//! **The session has a run like the example's** (`ExecutionState::is_run`), of every session state
//! whose parts hold the values from which the run is made.
//!
//! The state is asked through one ghost struct of a session's parts (`ExecutionParts`), which
//! `run_values` reads value by value. `session_run` is the run: what the devices did is the
//! example's, and the rest is the session's own.
//!
//! | Part of the run | Is |
//! |---|---|
//! | the trace, and what each unit computed | the example's |
//! | the records' steps, plans, arguments and names | the example's, which are the submitted ones |
//! | the logs, the stream number, the captured graphs, the memory given | the session's own |
//! | the steps, what they took in, the word that the engine fed, the outputs, the request table | the session's own |
//! | the weights | verified startup's own |
//!
//! So nothing is asked of how a log's entries are numbered, of its notes, or of what the list
//! holds. No value of a session is made here. Whether the logs fit the example's events
//! (`like::logs_fit`) is not asked here either.
//!
//! The engine has a lemma that gives a run of any trace (`has_run::lemma_run_over`). It leaves open
//! what the GPU's units computed, so `device_ok` could not be shown of its run.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::control::PageReusePolicy,
    coral_runtime_session::execution_state::built_of::steps_count,
    coral_runtime_execution::session::opened_ok::OpenCtx,
    coral_runtime_execution::session::opened_ok::{opened_ok, plan_ok},
    coral_runtime_execution::session::opened_plans::OpenedPlans,
    coral_runtime_execution::session::path::for_reader::lemma_path_run_for_reader,
    coral_runtime_execution::session::path::groups::is_run_of_path,
    coral_runtime_execution::session::producer::{captures_of, given_of, lemma_captures_of},
    coral_runtime_execution::session::session_run::{
        host_values_named, lemma_host_values_of, lemma_records_are_of,
    },
    coral_runtime_runner::host_units::HostWork,
    coral_runtime_runner::host_units::{host_units_ok, on_host},
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::entry,
    coral_spec::model::eval::*,
    coral_spec::model::graph::*,
    coral_spec::execution::memory::DeviceId,
    coral_spec::execution::run::Run,
    super::deploy::*,
    super::env::*,
    super::fits::lemma_runs_on,
    super::like::steps_like,
    super::path_run::{lemma_steps_written_of, run_subs},
    super::plans::*,
    super::run::*,
    super::world::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
use super::linked::*;
use coral_runtime_session::execution_state::built_of::ExecutionParts;
use coral_kernel_host::fill::{FillKernel, FillUnit};
use vstd::prelude::*;

verus! {

/// The parts of a session of this deployment, with its op list, its step rule and its host kernel.
pub type OneParts<P, B, W> = ExecutionParts<OneOps, OneRule, P, B, FillKernel, W>;

/// **The run of the state `x`**: the example's trace and records, with the session's own logs and
/// values. Its steps are the ones that the session's records run, however many a record runs.
pub open spec fn session_run<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>) -> Run {
    Run {
        step_graph: StepGraph {
            steps: x.handle.steps().step_graph().steps.take(steps_count(x.path.lists.2) as int),
            ..x.handle.steps().step_graph()
        },
        invocations: run_records(),
        ingress: x.took.values,
        weights: x.startup.weights,
        engine_fed: x.took.fed,
        emitted: x.own.ghost_readouts().emitted,
        trace: run_device_trace(),
        logs: x.path.sides.logs(),
        sid: x.path.sides.sid(),
        captured: captures_of(&x.path.sides),
        given: given_of(&x.path.sides),
    }
}

/// `session_run`, served by the session's own request table.
pub open spec fn session_served<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>) -> Served {
    Served { sem: one_semantics(), d: one_d(), r: session_run(x), m: x.table }
}

/// **What the state holds that the run is made from**: the records that the path submitted, rows
/// that are well formed, and verified startup of this deployment. The rest of the run is the
/// state's own, whatever it is.
pub open spec fn run_values<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>) -> bool {
    &&& x.path.lists.2 == run_subs() && x.path.sides.inv()
    &&& x.startup.d == one_d() && x.startup.pe == one_env()
}

/// A unit of record `k` that runs on a host row computes nothing.
proof fn lemma_no_body_on_host(k: nat, u: nat, h: DeviceId)
    requires
        k < n_records() && u < n_units(k),
        on_host(one_d(), plan_of(k), u as int, h),
    ensures
        body_of(k, u) == IMap::<(int, int), Tensor>::empty(),
{
    hide(one_d);
    let d = one_d();
    let j = event_at(k, u);
    lemma_runs_on();
    lemma_unit_at(k, u);
    reveal(on_host);
    assert(event_right(d, j));
    reveal(event_right);
    assert(contract_of(d, plan_of(k), u as int).events[0].launches[0].device == row_of(j));
    assert(is_host(d.devices, h));
    lemma_host_computes_nothing(k, u);
}

/// A unit that the host kernel runs in an opened plan is on a host row.
proof fn lemma_host_unit<B: Backend>(
    o: OpenedPlans<FillUnit>,
    c: OpenCtx,
    k: FillKernel,
    p: int,
    i: int,
    u: int,
    f: FillUnit,
) -> (h: DeviceId)
    requires
        c.deployment == one_d(),
        opened_ok::<B, FillKernel>(o, c, k),
        0 <= p < o.spec_plans().len() && 0 <= i < o.spec_plans()[p].spec_host_units().len(),
        o.spec_plans()[p].spec_host_units()[i].has(u, HostWork::Kernel(f)),
    ensures
        on_host(one_d(), p as nat, u, h),
{
    hide(one_d);
    let hu = o.spec_plans()[p].spec_host_units()[i];
    assert(plan_ok::<B, FillKernel>(o.spec_plans()[p], c, k, o.spec_hosts(), p)) by {
        reveal(opened_ok);
    }
    assert(hu.deployment() == one_d() && hu.plan() == p && host_units_ok::<B, FillKernel>(hu, k))
        by {
        reveal(plan_ok);
    }
    assert(on_host(one_d(), p as nat, u, hu.host())) by {
        reveal(host_units_ok);
    }
    hu.host()
}

/// **The host units computed what the kernel says**: a fill copies, and computes nothing.
pub proof fn lemma_host_values<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, c: OpenCtx)
    requires
        c.deployment == one_d(),
        opened_ok::<B, FillKernel>(x.path.opened.0, c, x.path.host.0),
    ensures
        host_values_named(x.producer_session_parts(), session_run(x)),
{
    hide(one_d);
    let (h, r, o) = (x.producer_session_parts(), session_run(x), x.path.opened.0);
    x.lemma_producer_session_parts();
    assert forall|k: int, i: int, u: int, f: FillUnit|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
            && r.invocations[k].plan < h.opened.0.spec_plans().len() && 0 <= i
            < h.opened.0.spec_plans()[r.invocations[k].plan as int].spec_host_units().len()
            && #[trigger] h.opened.0.spec_plans()[r.invocations[k].plan as int].spec_host_units()[i].has(
        u, HostWork::Kernel(f)) implies r.invocations[k].units[u].body_values
        == <FillKernel as HostKernel<B>>::body(
        &h.host.0,
        f,
        h.fixed_at_startup.sem,
        entry(r.invocations[k].units[u]),
        r.invocations[k].args,
    ) by {
        lemma_run_record(k as nat);
        let at = lemma_host_unit::<B>(o, c, x.path.host.0, r.invocations[k].plan as int, i, u, f);
        lemma_no_body_on_host(k as nat, u as nat, at);
    }
    lemma_host_values_of(h, r);
}

/// **The run is one of the path's.**
proof fn lemma_session_path<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>)
    requires
        run_values(x),
    ensures
        is_run_of_path(x.path, one_d(), session_run(x)),
{
    hide(one_d);
    let r = session_run(x);
    lemma_runs_on();
    x.path.sides.lemma_logs_are_logs(r.logs);
    lemma_captures_of(&x.path.sides, r);
    assert forall|k: int| 0 <= k < run_subs().len() implies (#[trigger] run_subs()[k]).steps
        == r.invocations[k].steps && run_subs()[k].plan == r.invocations[k].plan
        && run_subs()[k].args == r.invocations[k].args && run_subs()[k].names
        == r.invocations[k].names by {
        lemma_run_record(k as nat);
    }
    lemma_records_are_of(x.path.lists.2, r);
    lemma_steps_written_of(one_d(), r);
    lemma_path_run_for_reader(x.path, one_d(), r);
}

/// **The session has a run with the example's trace and records**, and with its own logs and its
/// own outputs.
pub proof fn lemma_session_run<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, c: OpenCtx)
    requires
        run_values(x),
        c.deployment == one_d() && opened_ok::<B, FillKernel>(x.path.opened.0, c, x.path.host.0),
    ensures
        x.is_run(session_served(x)),
        session_run(x).trace == run_device_trace() && steps_like(session_run(x)),
        session_run(x).logs == x.path.sides.logs() && session_run(x).emitted
            == x.own.ghost_readouts().emitted,
{
    hide(one_d);
    lemma_session_path(x);
    lemma_host_values(x, c);
    x.lemma_is_run(session_served(x));
}

} // verus!
