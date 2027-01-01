//! **A run over a device trace, with inner values that anyone may choose** (`lemma_run_with`).
//!
//! What a program computes on the way to its outputs, nobody observes. So the trace of a session
//! leaves the units' inner values open, but for the units that the host computes itself: those have
//! the values of the host kernel's own `body` (`host_unit_values_match`). Whoever knows more of a
//! program, for example what it computed, gives its values here and gets the run that has them.
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::by_invariant::can_run_over;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{plans_run, written, BodyValues};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::DeviceTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{executions_match_trace, host_unit_values_match, run_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::bodies::{lemma_written_bodies, lemma_written_events};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
use vstd::prelude::*;

verus! {

/// **The run of the session's records over the device trace `over`, with `v` as the units' inner
/// values.** All else in it is the session's trace.
#[verifier::opaque]
pub open spec fn run_with(t: SessionTrace, over: DeviceTrace, v: BodyValues) -> Served {
    Served {
        sem: t.opened.sem,
        d: t.opened.d,
        r: Run {
            step_graph: t.step_graph,
            invocations: written(t.opened.d, t.submitted_invocations, over, v),
            ingress: t.ingress,
            weights: t.opened.weights,
            engine_fed: t.engine_fed,
            emitted: t.emitted,
            trace: over,
            logs: t.world.logs,
            sid: t.world.sid,
            captured: t.world.captured,
            given: t.world.given,
        },
        m: t.table,
    }
}

/// **`v` has the host's own values at each unit that the host computes**, over the memory from
/// which the unit starts in this run. Of every other unit it may say anything.
#[verifier::opaque]
pub open spec fn hosts_own(t: SessionTrace, over: DeviceTrace, v: BodyValues) -> bool {
    host_unit_values_match(t.inner, run_with(t, over, v).r)
}

/// **The session's trace can be the run with these values**, whatever they are elsewhere. `w0`: any
/// run that it can be; it shows that the session's records run plans of the deployment.
pub proof fn lemma_run_with(t: SessionTrace, w0: Served, over: DeviceTrace, v: BodyValues)
    requires
        run_of(t, w0),
        hosts_own(t, over, v),
    ensures
        run_of(t, run_with(t, over, v)),
{
    reveal(run_with);
    let r = run_with(t, over, v).r;
    reveal(hosts_own);
    reveal(run_of);
    assert(executions_match_trace(t, r)) by {
        reveal(executions_match_trace);
        assert(r.invocations == written(t.opened.d, t.submitted_invocations, r.trace, v));
    }
}

/// **There are such values**, over each trace over which the session has a run.
pub proof fn lemma_own_values(t: SessionTrace, over: DeviceTrace) -> (v: BodyValues)
    requires
        can_run_over(t, over),
    ensures
        hosts_own(t, over, v),
{
    reveal(can_run_over);
    reveal(run_with);
    let w = choose|w: Served| #[trigger] run_of(t, w) && w.r.trace == over;
    reveal(run_of);
    reveal(executions_match_trace);
    let v = choose|v: BodyValues|
        w.r.invocations == #[trigger] written(t.opened.d, t.submitted_invocations, w.r.trace, v);
    assert(run_with(t, over, v).r.invocations == w.r.invocations);
    reveal(host_unit_values_match);
    reveal(hosts_own);
    v
}

/// **The inner values of a unit that the host does not compute are free**: with any `x` in their
/// place there are values that are the host's own at each unit of the host.
pub proof fn lemma_free_elsewhere(
    t: SessionTrace,
    w0: Served,
    over: DeviceTrace,
    v: BodyValues,
    at: (int, int),
    x: IMap<(int, int), Tensor>,
) -> (v2: BodyValues)
    requires
        run_of(t, w0),
        hosts_own(t, over, v),
        0 <= at.0 < t.submitted_invocations.len(),
        0 <= at.1 < t.opened.d.plans[t.submitted_invocations[at.0].plan as int].units.len(),
        (t.inner)(t.submitted_invocations[at.0].plan, at.1) is None,
    ensures
        hosts_own(t, over, v2),
        run_with(t, over, v2).r.invocations[at.0].units[at.1].body_values == x,
{
    reveal(run_with);
    let (d, l) = (t.opened.d, t.submitted_invocations);
    let v2: BodyValues = |k: nat, u: int|
        if k == at.0 && u == at.1 {
            x
        } else {
            v(k, u)
        };
    assert(plans_run(d, l)) by {
        reveal(run_of);
        reveal(executions_match_trace);
    }
    let (a, b) = (written(d, l, over, v), written(d, l, over, v2));
    lemma_written_shape(d, l, over, v);
    lemma_written_shape(d, l, over, v2);
    lemma_written_bodies(d, l, over, v);
    lemma_written_bodies(d, l, over, v2);
    assert(invocation_shape_ok(d, b[at.0]));
    assert(host_unit_values_match(t.inner, run_with(t, over, v2).r)) by {
        reveal(hosts_own);
        reveal(host_unit_values_match);
        assert forall|k: int, u: int| 0 <= k < b.len() && 0 <= u < b[k].units.len() implies ((
        t.inner)(b[k].plan, u) matches Some(f) ==> (#[trigger] b[k].units[u]).body_values == f(
            entry(b[k].units[u]),
            b[k].args,
        )) by {
            assert(invocation_shape_ok(d, a[k]) && invocation_shape_ok(d, b[k]));
            lemma_written_events(d, l, over, v, v2, k, u);
            assert(a[k].units[u].body_values == v(k as nat, u));
            assert(b[k].units[u].body_values == v2(k as nat, u));
        }
    }
    reveal(hosts_own);
    v2
}

} // verus!
