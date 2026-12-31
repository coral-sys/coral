//! **Each record that the path submitted whole is on the logs of its GPUs, launch by launch**
//! (`execution::session::invocations_sent`). The proof reads the session's lists and plans, and
//! uses no statement about what a device or the host did.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo strips what reads them")
)]
use super::view::PathView;
#[cfg(verus_keep_ghost)]
use super::groups::{lemma_path, lemma_state, path_holds, sent_whole};
#[cfg(verus_keep_ghost)]
use crate::session::control::planned::{exits_of, lemma_exits_on_hosts, lemma_planned_cover};
#[cfg(verus_keep_ghost)]
use crate::session::producer::lemma_listed_steps;
#[cfg(verus_keep_ghost)]
use crate::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::logged_all::lemma_whole_record_logged;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{is_host, launched_on};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{launch_sent, invocations_sent};
use coral_spec::execution::run::{EventRef, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    entry_has, event_of, is_event, logged, parts, submitted_launches_ok, Submission,
};
use vstd::prelude::*;

verus! {

/// A log entry for an event of the plan stands for each of the event's launches on that GPU: it is
/// the launch alone, or a replayed graph that lists all of them.
proof fn lemma_entry_launches(d: Deployment, r: Run, x: DeviceId, n: int, e: EventRef, l: int)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, x, n, e),
        0 <= l < event_of(d, r, e).launches.len() && event_of(d, r, e).launches[l].device == x,
    ensures
        launch_sent(r.logs, x, n, e, l),
{
    reveal(entry_has);
    reveal(launch_sent);
    if let Submission::Replay { launches: at, .. } = r.logs[x][n] {
        let j = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e;
        assert(event_of(d, r, at[j].0).launches[l].device == x);
        let j2 = choose|j2: int| 0 <= j2 < at.len() && #[trigger] at[j2] == (at[j].0, l as nat);
        assert(at[j2] == (e, l as nat));
    }
}

/// Each part of a record that was submitted whole is on the log of its GPU.
proof fn lemma_part_logged<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    e: EventRef,
    x: DeviceId,
) -> (n: int)
    requires
        path_holds(p, d, r),
        e.step < p.next,
        input_bounds_ok(p.opened.1.raw),
        is_event(d, r, e) && parts(d, r, e).contains(x) && !is_host(d.devices, x),
    ensures
        logged(r.logs, x, n, e),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_planned_cover(d, p.sides, p.host, p.opened.0, (p.lists.0, p.lists.2));
    lemma_exits_on_hosts::<B, K>(p.opened.0, p.opened.1, p.host.0);
    lemma_listed_steps(d, r, p.lists.2);
    assert(sent_whole(p.lists.0, e.step as int));
    lemma_whole_record_logged(p.host, p.sides, p.lists, exits_of(p.opened.0), d, r, (e, x));
    choose|n: int| #[trigger] logged(r.logs, x, n, e)
}

/// So each launch of such a record is on the log of its GPU.
proof fn lemma_launch_sent<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    e: EventRef,
    l: int,
)
    requires
        path_holds(p, d, r),
        e.step < p.next,
        submitted_launches_ok(d, r),
        input_bounds_ok(p.opened.1.raw),
        is_event(d, r, e) && 0 <= l < event_of(d, r, e).launches.len() && !is_host(
            d.devices,
            event_of(d, r, e).launches[l].device,
        ),
    ensures
        exists|n: int| #[trigger]
            launch_sent(r.logs, event_of(d, r, e).launches[l].device, n, e, l),
{
    hide(submitted_launches_ok);
    let x = event_of(d, r, e).launches[l].device;
    assert(launched_on(event_of(d, r, e), x) && parts(d, r, e).contains(x));
    let n = lemma_part_logged(p, d, r, e, x);
    lemma_entry_launches(d, r, x, n, e, l);
}

/// **Each record up to `upto`, all of them submitted whole, is on the logs of its GPUs with every
/// launch of its plan.**
pub proof fn lemma_records_sent<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    upto: nat,
)
    requires
        path_holds(p, d, r),
        upto < p.next,
        submitted_launches_ok(d, r),
        input_bounds_ok(p.opened.1.raw),
    ensures
        invocations_sent(d, r, upto),
{
    hide(submitted_launches_ok);
    reveal(invocations_sent);
    assert forall|e: EventRef, l: int|
        #![trigger event_of(d, r, e).launches[l]]
        is_event(d, r, e) && e.step <= upto && 0 <= l < event_of(d, r, e).launches.len()
            && !is_host(d.devices, event_of(d, r, e).launches[l].device) implies exists|n: int|
     #[trigger]
        launch_sent(r.logs, event_of(d, r, e).launches[l].device, n, e, l) by {
        lemma_launch_sent(p, d, r, e, l);
    }
}

} // verus!
