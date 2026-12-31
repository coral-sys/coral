//! **The staged uploads of a run are what the plan verifier says of a copy** (`staged_units_said`,
//! which `lemma_host_meets_through` takes).
//!
//! An op that starts from staged bytes and runs on a device is an upload: its log entry holds the
//! staged bytes, and the submission rules let only an upload be staged. An upload's launch names a
//! peer, so the plan verifier checked its contract as a copy. It has the copy form, with one event
//! and one launch, its ports lie in the bytes that it moves, and the record's arguments lie in the
//! frame's ranges.
//!
//! What only the record can say of the copy's bytes is `uploads_given`. Module `given` shows it
//! from the log and the record, and `logs_there` shows that the record's memory holds what the log
//! left.
pub mod given;
pub mod logs_there;

#[cfg(verus_keep_ghost)]
use super::{copy_planned, staged_units_said, upload_fits, upload_named, upload_ran, upload_said};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::{form_names, plan::lemma_copy_planned, CopyMove};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::{copies_ok, copy_form};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{ContractData, DeploymentData, FrameData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_units_launch_once;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::host_static::{built_launch_once, lemma_built_launch_once};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// **An op that starts from staged bytes is an upload**: it is a device's, its log entry holds the
/// staged bytes (what the vendor ran of it), and the submission rules let only an upload be staged.
proof fn lemma_staged_is_upload(d: Deployment, r: Run, i: int)
    requires
        device_ran_logged_calls(d, r),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        events_touch_own_devices(d),
        0 <= i < r.trace.ops.len(),
        invocation_shape_ok(d, r.invocations[r.trace.ops[i].step as int]),
        r.trace.ops[i].staged is Some,
        !op_on_host(d, r.trace.ops[i]),
    ensures
        is_upload(d, r, op_ref(r.trace.ops[i])),
{
    let o = r.trace.ops[i];
    let e = op_ref(o);
    lemma_ops_name_events(d, r);
    let c = contract_of(d, o.plan, o.unit as int);
    let st = r.invocations[o.step as int];
    assert(invocation_args_ok(d, st));
    assert(o.plan == st.plan && st.plan < d.plans.len() && o.unit
        < d.plans[st.plan as int].units.len());
    assert(st.units[o.unit as int].events.len() == contract_of(
        d,
        st.plan,
        o.unit as int,
    ).events.len());
    assert(c.events[o.local as int].launches.len() > 0) by {
        let q = o.plan as int;
        assert(contract_of(d, q as nat, o.unit as int).events[o.local as int]
            == c.events[o.local as int]);
    }
    let dev = c.events[o.local as int].launches[0].device;
    assert(event_of(d, r, e) == c.events[o.local as int]);
    assert(launched_on(event_of(d, r, e), dev));
    assert(parts(d, r, e).contains(dev));
    assert(!is_host(d.devices, dev)) by {
        reveal(op_on_host);
        assert(c.events[o.local as int].launches[0].device == dev);
    }
    let n = choose|n: int| #[trigger] logged(r.logs, dev, n, e) && entry_ran(d, r, dev, n, o);
    assert(logged(r.logs, dev, n, e) && entry_ran(d, r, dev, n, o));
    reveal(entry_ran);
    assert(r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len());
    assert(r.logs[dev][n] is Op);
    assert(r.logs[dev][n]->Op_at == e && r.logs[dev][n]->Op_staged is Some);
    assert(submitted_launches_ok(d, r)) by {
        reveal(submission_prefix_rules);
    }
}

/// **No op the engine built is a collective**, from the plans and the submission rules alone: the
/// plan verifier's `host_units_launch_once` for units with work on a host, `lemma_staged_is_upload`
/// for staged ops of the others.
pub(in crate::session) proof fn lemma_built_one_launch(d: Deployment, r: Run)
    requires
        host_units_launch_once(d),
        device_trace_ops_wf(d, r.trace),
        device_ran_logged_calls(d, r),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        forall|k: int|
            0 <= k < r.invocations.len() ==> invocation_shape_ok(d, #[trigger] r.invocations[k]),
    ensures
        built_launch_once(d, r),
{
    lemma_ops_name_events(d, r);
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).staged is Some
            && !unit_host_built(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ) implies is_upload(d, r, op_ref(r.trace.ops[i])) by {
        let o = r.trace.ops[i];
        assert(op_in_plan(d, o));
        assert(invocation_shape_ok(d, r.invocations[o.step as int]));
        assert(!op_on_host(d, o)) by {
            reveal(op_on_host);
        }
        lemma_staged_is_upload(d, r, i);
    }
    lemma_built_launch_once(d, r);
}

/// **What the record gives each upload that is not host-built**, for every reading of its contract
/// as a copy: the staged bytes lie in the write views, the integer facts hold after the copy
/// (`upload_fits`), and the bytes that it reads are the staged ones (`upload_named`). It comes from
/// the facts that give `upload_fits`, `upload_words`, `slot_holds` and `staged_holds`.
#[verifier::opaque]
pub closed spec fn uploads_given(d: Deployment, r: Run, k: nat) -> bool {
    forall|k2: int, u: int, i: int, b: Mem, kd: ContractData, mv: CopyMove|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
            && #[trigger] upload_ran(r, k2, u, i, b) && !unit_host_built(
            d,
            r.invocations[k2].plan,
            u,
        ) && copy_form(kd) && #[trigger] form_names(kd, mv) && contract_of(
            d,
            r.invocations[k2].plan,
            u,
        ) == kd.den() ==> upload_fits(r, k2, u, kd.den(), mv, b) && exists|
            nm: (Addr, Addr, Seq<u8>),
        | #[trigger]
            upload_named(r, k2, u, kd.den(), b, nm)
}

/// The facts of the run from which a staged unit's log entry and copy form follow.
pub closed spec fn staged_run(x: DeploymentData, r: Run) -> bool {
    &&& copies_ok(x) && input_bounds_ok(x) && events_touch_own_devices(x.den())
    &&& device_ran_logged_calls(x.den(), r) && submission_prefix_rules(x.den(), r)
        && invocations_args_ok(x.den(), r) && seal_physical(x.den())
    &&& staged_ops_ok(x.den(), r)
    &&& forall|k: int|
        0 <= k < r.invocations.len() ==> invocation_shape_ok(x.den(), #[trigger] r.invocations[k])
}

/// `staged_run`, from the plan checks and what holds of a run with finished records.
pub(crate) proof fn lemma_staged_run_of(x: DeploymentData, r: Run)
    requires
        copies_ok(x) && input_bounds_ok(x),
        device_ran_logged_calls(x.den(), r) && submission_prefix_rules(x.den(), r)
            && invocations_args_ok(x.den(), r) && seal_physical(x.den()),
        staged_ops_ok(x.den(), r),
        forall|k: int|
            0 <= k < r.invocations.len() ==> invocation_shape_ok(
                x.den(),
                #[trigger] r.invocations[k],
            ),
    ensures
        staged_run(x, r),
{
}

/// One staged op of a unit that is not host-built: it ran as the unit's one event, and the unit has
/// the plan's copy form.
proof fn lemma_staged_op_planned(x: DeploymentData, r: Run, i: int) -> (p: (
    ContractData,
    FrameData,
    CopyMove,
))
    requires
        staged_run(x, r),
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].staged is Some,
        finished(r.trace.ops[i]),
        !unit_host_built(x.den(), r.trace.ops[i].plan, r.trace.ops[i].unit as int),
    ensures
        copy_planned(
            x.den(),
            r,
            r.trace.ops[i].step as int,
            r.trace.ops[i].unit as int,
            p.0,
            p.1,
            p.2,
        ),
        upload_ran(
            r,
            r.trace.ops[i].step as int,
            r.trace.ops[i].unit as int,
            i,
            r.trace.ops[i].staged->Some_0,
        ),
{
    reveal(staged_ops_ok);
    let d = x.den();
    let o = r.trace.ops[i];
    lemma_ops_name_events(d, r);
    let st = r.invocations[o.step as int];
    let u = o.unit as int;
    let j = o.local as int;
    assert(invocation_shape_ok(d, st) && invocation_args_ok(d, st));
    assert(st.units[u].events.len() == contract_of(d, st.plan, u).events.len() && st.units[u].args
        == st.args);
    assert(!op_on_host(d, o)) by {
        reveal(op_on_host);
    }
    lemma_staged_is_upload(d, r, i);
    assert(event_of(d, r, op_ref(o)) == contract_of(d, st.plan, u).events[j]);
    assert(contract_of(d, st.plan, u).events[j].launches.len() == 1 && contract_of(
        d,
        st.plan,
        u,
    ).events[j].launches[0].peer is Some) by {
        reveal(is_upload);
    }
    reveal(PlanData::den);
    lemma_copy_planned(x, st.plan as int, u, st.args, j)
}

/// The staged op of a finished unit, which has finished: no two ops name one event.
proof fn lemma_staged_op_of(d: Deployment, r: Run, k2: int, u: int) -> (i: int)
    requires
        submission_prefix_rules(d, r),
        unit_staged(r, k2, u),
        unit_finished(r, k2, u),
    ensures
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].step == k2 && r.trace.ops[i].unit == u,
        r.trace.ops[i].staged is Some,
        finished(r.trace.ops[i]),
{
    reveal(unit_staged);
    reveal(unit_finished);
    lemma_ops_name_events(d, r);
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k2 && r.trace.ops[i].unit
            == u && r.trace.ops[i].staged is Some;
    let j = r.trace.ops[i].local as int;
    assert(event_finished(r, k2, u, j));
    reveal(event_finished);
    let i2 = choose|i2: int|
        0 <= i2 < r.trace.ops.len() && #[trigger] r.trace.ops[i2].step == k2 && r.trace.ops[i2].unit
            == u && r.trace.ops[i2].local == j && finished(r.trace.ops[i2]);
    assert(i == i2);
    i
}

/// **`upload_said` holds of every finished staged unit that is not host-built**
/// (`staged_units_said`).
pub proof fn lemma_staged_units_said(x: DeploymentData, r: Run, k: nat)
    requires
        staged_run(x, r),
        uploads_given(x.den(), r, k),
    ensures
        staged_units_said(x.den(), r, k),
{
    let d = x.den();
    reveal(staged_units_said);
    reveal(uploads_given);
    lemma_ops_name_events(d, r);
    assert forall|k2: int, u: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
            && unit_staged(r, k2, u) && !unit_host_built(d, r.invocations[k2].plan, u)
            && #[trigger] unit_finished(r, k2, u) implies exists|
        i: int,
        kd: ContractData,
        f: FrameData,
        mv: CopyMove,
        b: Mem,
    | #[trigger]
        upload_said(d, r, (k2, u, i), kd, f, mv, b) by {
        let i = lemma_staged_op_of(d, r, k2, u);
        let o = r.trace.ops[i];
        assert(o.plan == r.invocations[k2].plan && r.invocations[o.step as int]
            == r.invocations[k2]);
        let p = lemma_staged_op_planned(x, r, i);
        let b = o.staged->Some_0;
        assert(upload_ran(r, k2, u, i, b));
        assert(upload_said(d, r, (k2, u, i), p.0, p.1, p.2, b));
    }
}

} // verus!
