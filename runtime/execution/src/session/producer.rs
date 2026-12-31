//! **The engine's own runs satisfy the premises of the end-to-end theorem**
//! (`lemma_runs_reachable_prefix`).
//!
//! A session is read between calls: records `0..=k` have finished, and a later one may be half
//! submitted. The lemma says that such a run satisfies `unfinished_serving(sem, d, r, k)`, so the
//! run cut after record `k` is `reachable`, which `theorem_e2e` requires. It never says this of the
//! whole run, and no invariant between calls could.
//!
//! **Physical safety depends on no fact about values.** `lemma_runs_physical` gives
//! `unfinished_physical(d, r, k)` from what the session submitted; `lemma_runs_reachable_prefix`
//! calls it and adds what serving needs. If a premise of the second is false, the first still
//! holds.
//!
//! They start from the session's state (`session_run::session_holds`, by its parts, over the one
//! record `SessionParts`) and the deployment that the plan verifier accepted. **What the lemmas
//! here require of the session is `open_physical` and `open_serving`**: one named premise a line,
//! each in only one of them, either here or in the list of a piece (`staging_order_facts`,
//! `session_record_facts`, `host_work_facts`, `log_order_facts`) that they name. The running
//! session proves every line from its invariant (`execution_state::steps::lines`). The premises
//! about devices and host work are separate: those of `ran_physical`, and `device_ok` for serving.
//! They are trusted (`core/spec/premises/`), and nothing else is. No rule excludes a host write
//! that no log entry records; types do (`FillSlot`, `StartupArena`).
//!
//! This covers any number of devices and their hosts, with one log each. A device of the
//! deployment for which the session has no handle has no log: the session submitted nothing there
//! (`Sides::logs_are`).
//!
//! `r` is the run with the world in it (`unseen_run_parts::run_with_unseen_parts`). `holds_run` is
//! the part of the session's state that the rules on the logs read: the logs, the steps, the
//! captured graphs and the memory that the handles gave. The session cannot know what the devices
//! did, so that is in the `requires`.
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::record_below;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::comm_calls::lemma_listed_comm_ordered;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::logged_all::{
    lemma_listed_records_logged, lemma_steps_of_subs, steps_of_subs,
};
#[cfg(verus_keep_ghost)]
use crate::session::control::planned::{
    exits_of, lemma_exits_on_hosts, lemma_planned_copies, lemma_planned_cover, lemma_planned_dones,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use crate::session::args_given::{
    ranges_from_open, lemma_addresses_apart, lemma_buffers_given,
    lemma_device_ranges_given_by_backend, lemma_homes_listed, lemma_names_apart, lemma_rows_apart,
    made_given, names_logged,
};
#[cfg(verus_keep_ghost)]
use crate::session::homes::opened::SessionAllocations;
#[cfg(verus_keep_ghost)]
use crate::session::host_writes::SessionPlaces;
#[cfg(verus_keep_ghost)]
use crate::session::host_meets::lemma_host_built_through;
#[cfg(verus_keep_ghost)]
use crate::session::host_writes::records_placed;
#[cfg(verus_keep_ghost)]
use crate::session::kept_args::memory_of;
#[cfg(verus_keep_ghost)]
use crate::session::input_ingress::{lemma_input_ingress_upto, other_leaves_fit, SessionStepInputs};
#[cfg(verus_keep_ghost)]
use crate::session::kept_args::lemma_session_neighbour_args;
#[cfg(verus_keep_ghost)]
use crate::session::pinned_ingress::{lemma_pinned_ingress_through, weights_fixed};
#[cfg(verus_keep_ghost)]
use crate::session::row_lines::lemma_rows_shaped;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::links_ok;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::held::{
    host_holds_no_ticket, lemma_log_run, lemma_tickets_named, submitted_on_devices, tickets_kept,
    tokens_inv, waits_backed, waits_name_earlier,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::host_live::lemma_host_buffers_live;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::logs::{
    graphs_keep_plan, lemma_joined_edges_logged, lemma_sides_in_order, logs_in_order,
    plan_edges_joined, saw_refs_logged, saws_list_nothing,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::parts::{lemma_parts_ordered, logs_on_streams};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::edges_logged::owners_match;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use crate::session::host_built::{copies_checked, lemma_session_host_built};
#[cfg(verus_keep_ghost)]
use crate::session::host_meets::planned::lemma_built_one_launch;
#[cfg(verus_keep_ghost)]
use crate::session::host_physical::lemma_host_works_did;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::writes_fixed::host_writes_fixed;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::uses::one_writer::host_buffer_one_writer;
#[cfg(verus_keep_ghost)]
use crate::session::rules::fences_forward::lemma_session_fences_forward;
#[cfg(verus_keep_ghost)]
use crate::session::rules::first::at_most_once::lemma_session_at_most_once;
#[cfg(verus_keep_ghost)]
use crate::session::rules::first::host_entries::lemma_host_entries_own;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::host_live::host_parts_ordered;
#[cfg(verus_keep_ghost)]
use crate::session::rules::early_parts::lemma_early_parts_apart;
#[cfg(verus_keep_ghost)]
use crate::session::rules::host_homes::lemma_host_logs;
#[cfg(verus_keep_ghost)]
use crate::session::rules::graphs_keep::lemma_session_keeps_plan;
#[cfg(verus_keep_ghost)]
use crate::session::rules::replays_match::{
    lemma_session_edges_joined, lemma_session_in_graph, lemma_session_records_on_one,
    lemma_session_replays_match,
};
#[cfg(verus_keep_ghost)]
use crate::session::rules::same_record::{
    host_writes_waited, lemma_host_writes_waited, lemma_record_parts_ordered,
};
#[cfg(verus_keep_ghost)]
use crate::session::rules::logs_ordered::lemma_session_logs_ordered;
#[cfg(verus_keep_ghost)]
use crate::session::staging_order_facts::staging_order_facts;
#[cfg(verus_keep_ghost)]
use crate::session::{
    concurrent_copies::{lemma_pages_waited, pages_waited},
    rules::copy_stream::lemma_session_copy_stream,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::{host_logs_ops, lemma_two_streams};
#[cfg(verus_keep_ghost)]
use crate::session::session_record_facts::{record_physical_facts, record_serving_facts};
#[cfg(verus_keep_ghost)]
use crate::session::host_work_facts::{
    host_works_fit, lemma_works_in_views, host_work_physical_facts, host_work_serving_facts,
};
#[cfg(verus_keep_ghost)]
use crate::session::log_order_facts::log_order_facts;
#[cfg(verus_keep_ghost)]
use crate::session::records_seen::{lemma_session_records_complete, seen_upto};
#[cfg(verus_keep_ghost)]
use crate::session::opened::{first_entry_stored, lemma_first_entry_stored};
#[cfg(verus_keep_ghost)]
use crate::session::step_records::{lemma_records_ok, steps_in_turn};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seen::{given_by, of_gpu};
#[cfg(verus_keep_ghost)]
use crate::session::upload_fit::{
    copy_stream_uploads_restore,
    no_facts_after_restore_upload::lemma_restore_upload_states_no_fact,
    off_staged::{run_ranges_known, lemma_off_staged},
};
#[cfg(verus_keep_ghost)]
use crate::session::concurrent_copies::copies_off_staged;
#[cfg(verus_keep_ghost)]
use crate::session::session_run::{
    lemma_records_are, lemma_session_runs, lemma_session_values, records_are, session_runs,
    session_values, SessionParts,
};
#[cfg(verus_keep_ghost)]
use crate::session::names::{
    in_session::lemma_session_names,
    join::{lemma_names_text, records_right},
};
#[cfg(verus_keep_ghost)]
use crate::session::rules::uploads_staged::{
    restore_upload_entries, lemma_session_restore_upload_entries, lemma_session_uploads_staged,
};
#[cfg(verus_keep_ghost)]
use crate::session::rules::waits_named::lemma_waits_named;
#[cfg(verus_keep_ghost)]
use crate::session::rules::host_waits::lemma_host_waits_single;
#[cfg(verus_keep_ghost)]
use crate::session::rules::waits_known::lemma_session_waits_known;
#[cfg(verus_keep_ghost)]
use crate::session::sources::lemma_stored_sources;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::aligned::frames_aligned;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::kept_placed;
#[cfg(verus_keep_ghost)]
use crate::session::rules::parts_waited::lemma_parts_waited;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::host_facts;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::kept_stated;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::verified;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{is_device, Backend, DevRange, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    HostWorkEntry, host_entries_own, host_memory_truthful, host_thread_logged, kept_slots_truthful,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::host_works_did;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Sem, EvaluationContext};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{step_graph_wf, GraphNodeId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{DeviceId, ItemKey};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{
    buffer_writers_ordered, copy_peers_host, host_buffers_have_one_use, host_units_launch_once,
    joints_ordered,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::past_run;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::{lemma_unordered_ops_apart_before, lemma_param_facts};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::plan_edges_logged;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::{facts_in_line, walk_ctx};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{BodyValues, SubmittedInvocation, plans_run, written};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::{
    lemma_ops_once, lemma_written_replays, lemma_written_shape,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The session's run
/// The run's plan invocations are written from some list of submitted records over its trace
/// (`written` is a function of the two), each of a plan that runs something. This also holds with a
/// record in flight.
#[verifier::opaque]
pub closed spec fn steps_written(d: Deployment, r: Run) -> bool {
    exists|l: Seq<SubmittedInvocation>, bodies: BodyValues|
        plans_run(d, l) && r.invocations == #[trigger] written(d, l, r.trace, bodies)
}

/// The memory that the session's handles gave, with one entry for each allocation.
pub closed spec fn given_of<B: Backend>(sides: &Sides<B>) -> Seq<(DeviceId, int, nat)> {
    given_by(sides.devices(), sides.devices().len() as int)
}

/// Every range that a handle gave belongs to the run: entry `g` of handle `e` is in `given_of`.
pub proof fn lemma_given_has<B: Backend>(sides: &Sides<B>, e: int, g: int)
    requires
        0 <= e < sides.devices().len(),
        0 <= g < sides.devices()[e].view().given.len(),
    ensures
        given_of(sides).contains(sides.devices()[e].view().given[g]),
{
    lemma_given_by_has(sides.devices(), sides.devices().len() as int, e, g);
}

/// `lemma_given_has`, for the first `n` handles.
proof fn lemma_given_by_has<B: Backend>(ds: Seq<B>, n: int, e: int, g: int)
    requires
        0 <= e < n <= ds.len(),
        0 <= g < ds[e].view().given.len(),
    ensures
        given_by(ds, n).contains(ds[e].view().given[g]),
    decreases n,
{
    let (before, last) = (given_by(ds, n - 1), ds[n - 1].view().given);
    if e < n - 1 {
        lemma_given_by_has(ds, n - 1, e, g);
        let i = choose|i: int| 0 <= i < before.len() && before[i] == ds[e].view().given[g];
        assert((before + last)[i] == before[i]);
    } else {
        assert((before + last)[before.len() + g] == last[g]);
    }
}

/// `steps_written`, from the list of submitted records.
pub proof fn lemma_steps_written(
    d: Deployment,
    r: Run,
    l: Seq<SubmittedInvocation>,
    bodies: BodyValues,
)
    requires
        plans_run(d, l),
        r.invocations == written(d, l, r.trace, bodies),
    ensures
        steps_written(d, r),
{
    reveal(steps_written);
}

/// Each record has the units of its plan, and each unit the events of its contract.
pub proof fn lemma_steps_shape(d: Deployment, r: Run)
    requires
        steps_written(d, r),
    ensures
        forall|k: int|
            0 <= k < r.invocations.len() ==> invocation_shape_ok(d, #[trigger] r.invocations[k])
                && forall|u: int|
                0 <= u < r.invocations[k].units.len() ==> (
                #[trigger] r.invocations[k].units[u]).events.len() == contract_of(
                    d,
                    r.invocations[k].plan,
                    u,
                ).events.len(),
{
    reveal(steps_written);
    let (l, bodies) = choose|l: Seq<SubmittedInvocation>, bodies: BodyValues|
        plans_run(d, l) && r.invocations == #[trigger] written(d, l, r.trace, bodies);
    lemma_written_shape(d, l, r.trace, bodies);
}

/// Run `r` of deployment `d` is the session's. There is a device handle, and each is for `d` and
/// for a GPU row of its device table (`Backend::opened` checks this at run time). Each host side is
/// for a host of `d`. The run's logs are the ones that the handles and the hosts
/// keep, and its session is theirs. Its steps are the first ones that the session linked: steps
/// that no record has run yet may follow, and none of them is computed together with one that ran.
/// Its plan invocations are what was submitted and what the trace did, the graphs that the handles
/// captured are its captured graphs, and the memory that it was given is what the handles gave.
#[verifier::opaque]
pub closed spec fn holds_run<B: Backend>(
    sides: &Sides<B>,
    steps: &Lineage,
    d: Deployment,
    r: Run,
) -> bool {
    &&& sides.inv() && sides.logs_are(r.logs)
    &&& sides.sid() == r.sid && sides.devices().len() >= 1
    &&& forall|i: int|
        0 <= i < sides.devices().len() ==> (#[trigger] sides.devices()[i]).view().deployment == d
            && is_device(d, sides.devices()[i].view().device)
    &&& forall|j: int|
        0 <= j < sides.hosts().len() ==> is_host(d.devices, (#[trigger] sides.hosts()[j]).host())
    &&& steps.inv() && r.step_graph.steps.is_prefix_of(steps.step_graph().steps)
        && r.step_graph.group == steps.step_graph().group && steps.no_group_crosses(
        r.step_graph.steps.len(),
    )
    &&& steps_written(d, r)
    &&& captures_are(sides, r)
    &&& r.given == given_of(sides)
}

/// Every graph that a device handle captured is the run's graph of that device and id, as the
/// backend recorded it (`replays_match` reads `r.captured`).
#[verifier::opaque]
pub closed spec fn captures_are<B: Backend>(sides: &Sides<B>, r: Run) -> bool {
    forall|i: int, g: nat|
        0 <= i < sides.devices().len()
            && #[trigger] sides.devices()[i].view().captured.contains_key(g) ==> {
            let h = sides.devices()[i].view();
            r.captured.contains_key((h.device, g)) && r.captured[(h.device, g)] == h.captured[g]
        }
}

/// What `captures_are` says of graph `g` of handle `i`.
pub proof fn lemma_captured_at<B: Backend>(sides: &Sides<B>, r: Run, i: int, g: nat)
    requires
        captures_are(sides, r),
        0 <= i < sides.devices().len(),
        sides.devices()[i].view().captured.contains_key(g),
    ensures
        r.captured.contains_key((sides.devices()[i].view().device, g)),
        r.captured[(sides.devices()[i].view().device, g)] == sides.devices()[i].view().captured[g],
{
    reveal(captures_are);
}

/// The graphs of the last handle among `ds[..n]` on device `x`. `None`: there is no such handle.
closed spec fn dev_captures<B: Backend>(ds: Seq<B>, x: DeviceId, n: int) -> Option<
    IMap<nat, RecordedGraph>,
>
    decreases n,
{
    if n <= 0 || n > ds.len() {
        None
    } else if ds[n - 1].view().device == x {
        Some(ds[n - 1].view().captured)
    } else {
        dev_captures(ds, x, n - 1)
    }
}

/// The handles' captured graphs, by device and graph id: what the session's run starts with.
pub closed spec fn captures_of<B: Backend>(sides: &Sides<B>) -> IMap<
    (DeviceId, nat),
    RecordedGraph,
> {
    let ds = sides.devices();
    IMap::new(
        |k: (DeviceId, nat)|
            dev_captures(ds, k.0, ds.len() as int) matches Some(c) && c.contains_key(k.1),
        |k: (DeviceId, nat)| dev_captures(ds, k.0, ds.len() as int)->Some_0[k.1],
    )
}

/// The graphs that `dev_captures` finds are those of some handle.
proof fn lemma_dev_captures_some<B: Backend>(ds: Seq<B>, x: DeviceId, n: int) -> (d: int)
    requires
        dev_captures(ds, x, n) is Some,
    ensures
        0 <= d < n && d < ds.len() && ds[d].view().device == x && dev_captures(ds, x, n) == Some(
            ds[d].view().captured,
        ),
    decreases n,
{
    if ds[n - 1].view().device == x {
        n - 1
    } else {
        lemma_dev_captures_some(ds, x, n - 1)
    }
}

/// **What the seen world says of memory and graphs, in terms of the session's own maps**:
/// `given_of` is the handles' memory in their order, and `captures_of` has each handle's graphs and
/// no others.
pub proof fn lemma_given_and_captured<B: Backend>(sides: &Sides<B>)
    requires
        sides.inv(),
    ensures
        given_of(sides) == given_by(sides.devices(), sides.devices().len() as int),
        forall|d: int, g: nat|
            0 <= d < sides.devices().len() ==> (#[trigger] captures_of(sides).contains_key(
                (sides.devices()[d].view().device, g),
            ) <==> sides.devices()[d].view().captured.contains_key(g)),
        forall|d: int, g: nat|
            0 <= d < sides.devices().len() && sides.devices()[d].view().captured.contains_key(g)
                ==> #[trigger] captures_of(sides)[(sides.devices()[d].view().device, g)]
                == sides.devices()[d].view().captured[g],
        forall|k: (DeviceId, nat)| #[trigger]
            captures_of(sides).contains_key(k) ==> of_gpu(sides.devices(), k.0),
{
    reveal(of_gpu);
    let ds = sides.devices();
    let n = ds.len() as int;
    sides.lemma_owners_apart();
    assert forall|d: int, g: nat| 0 <= d < ds.len() implies dev_captures(
        ds,
        (#[trigger] ds[d]).view().device,
        n,
    ) == Some(ds[d].view().captured) && (#[trigger] captures_of(sides).contains_key(
        (ds[d].view().device, g),
    ) <==> ds[d].view().captured.contains_key(g)) by {
        lemma_dev_captures_found(ds, ds[d].view().device, n, d);
    }
    assert forall|d: int, g: nat|
        0 <= d < ds.len() && ds[d].view().captured.contains_key(g) implies #[trigger] captures_of(
        sides,
    )[(ds[d].view().device, g)] == ds[d].view().captured[g] by {
        assert(captures_of(sides).contains_key((ds[d].view().device, g)));
    }
    assert forall|k: (DeviceId, nat)| #[trigger] captures_of(sides).contains_key(k) implies of_gpu(
        ds,
        k.0,
    ) by {
        let d = lemma_dev_captures_some(ds, k.0, n);
        assert(ds[d].view().device == k.0);
    }
}

/// If no two handles are on one device, `dev_captures` finds the graphs of handle `d`.
proof fn lemma_dev_captures_found<B: Backend>(ds: Seq<B>, x: DeviceId, n: int, d: int)
    requires
        0 <= d < n <= ds.len(),
        ds[d].view().device == x,
        forall|d1: int, d2: int|
            0 <= d1 < ds.len() && 0 <= d2 < ds.len() && d1 != d2 ==> (
            #[trigger] ds[d1]).view().device != (#[trigger] ds[d2]).view().device,
    ensures
        dev_captures(ds, x, n) == Some(ds[d].view().captured),
    decreases n,
{
    if d < n - 1 {
        assert(ds[n - 1].view().device != ds[d].view().device);
        lemma_dev_captures_found(ds, x, n - 1, d);
    }
}

/// A run that starts with the handles' captured graphs (`captures_of`) satisfies `captures_are`.
pub proof fn lemma_captures_of<B: Backend>(sides: &Sides<B>, r: Run)
    requires
        sides.inv(),
        r.captured == captures_of(sides),
    ensures
        captures_are(sides, r),
{
    reveal(captures_are);
    sides.lemma_owners_apart();
    let ds = sides.devices();
    assert forall|i: int, g: nat|
        0 <= i < sides.devices().len()
            && #[trigger] sides.devices()[i].view().captured.contains_key(g) implies ({
        let h = sides.devices()[i].view();
        r.captured.contains_key((h.device, g)) && r.captured[(h.device, g)] == h.captured[g]
    }) by {
        lemma_dev_captures_found(ds, ds[i].view().device, ds.len() as int, i);
    }
}

/// `captures_are` is preserved while the handles keep their devices and graphs and the run keeps
/// its graphs.
pub proof fn lemma_captures_kept<B: Backend>(s0: &Sides<B>, s1: &Sides<B>, r0: Run, r1: Run)
    requires
        captures_are(s0, r0),
        s1.devices().len() == s0.devices().len(),
        forall|d: int|
            0 <= d < s0.devices().len() ==> (#[trigger] s1.devices()[d]).view().device
                == s0.devices()[d].view().device && s1.devices()[d].view().captured
                == s0.devices()[d].view().captured,
        r1.captured == r0.captured,
    ensures
        captures_are(s1, r1),
{
    reveal(captures_are);
    assert forall|i: int, g: nat|
        0 <= i < s1.devices().len() && #[trigger] s1.devices()[i].view().captured.contains_key(
            g,
        ) implies ({
        let h = s1.devices()[i].view();
        r1.captured.contains_key((h.device, g)) && r1.captured[(h.device, g)] == h.captured[g]
    }) by {
        assert(s0.devices()[i].view().captured.contains_key(g));
    }
}

/// `holds_run` from its parts.
pub proof fn lemma_holds_run_intro<B: Backend>(
    sides: &Sides<B>,
    steps: &Lineage,
    d: Deployment,
    r: Run,
)
    requires
        sides.inv() && sides.logs_are(r.logs),
        sides.sid() == r.sid && sides.devices().len() >= 1,
        forall|i: int|
            0 <= i < sides.devices().len() ==> (#[trigger] sides.devices()[i]).view().deployment
                == d && is_device(d, sides.devices()[i].view().device),
        forall|j: int|
            0 <= j < sides.hosts().len() ==> is_host(
                d.devices,
                (#[trigger] sides.hosts()[j]).host(),
            ),
        steps.inv() && r.step_graph.steps.is_prefix_of(steps.step_graph().steps)
            && r.step_graph.group == steps.step_graph().group,
        // The steps that ran end at the end of a group.
        steps.no_group_crosses(r.step_graph.steps.len()),
        steps_written(d, r),
        captures_are(sides, r),
        r.given == given_of(sides),
    ensures
        holds_run(sides, steps, d, r),
{
    reveal(holds_run);
}

/// What the session's state gives about its run. The sides' logs are the run's, every host side is
/// on a host, every log is on the streams that it may have (`logs_on_streams`), the logs are
/// in order, and the step graph is well formed. The token rules and the two facts about waits hold.
/// No `Saw` lists an occurrence, and one that did would list logged occurrences. Every ticket that
/// a call held is of a device's part, no host call held one, and the plan invocations are written.
pub proof fn lemma_holds_run<B: Backend>(sides: &Sides<B>, steps: &Lineage, d: Deployment, r: Run)
    requires
        holds_run(sides, steps, d, r),
    ensures
        sides.inv() && sides.logs_are(r.logs) && sides.sid() == r.sid,
        forall|j: int|
            0 <= j < sides.hosts().len() ==> is_host(
                d.devices,
                (#[trigger] sides.hosts()[j]).host(),
            ),
        forall|i: int|
            0 <= i < sides.devices().len() ==> is_device(
                d,
                (#[trigger] sides.devices()[i]).view().device,
            ),
        captures_are(sides, r),
        r.given == given_of(sides),
        steps.inv() && r.step_graph.steps.is_prefix_of(steps.step_graph().steps),
        logs_on_streams(r),
        logs_in_order(r),
        step_graph_wf(r.step_graph),
        tokens_ok(r),
        waits_name_earlier(r),
        waits_backed(r),
        saw_refs_logged(r.logs),
        saws_list_nothing(r.logs),
        tickets_kept(r.logs, sides.dev_ids()),
        submitted_on_devices(d, r),
        host_holds_no_ticket(d, r),
        steps_written(d, r),
{
    reveal(holds_run);
    sides.lemma_logs_on_streams(r);
    lemma_sides_in_order(sides, r);
    sides.lemma_logs_are_logs(r.logs);
    sides.lemma_logs_kept();
    reveal(tokens_inv);
    lemma_log_run(r);
    assert forall|y: DeviceId| #[trigger] sides.dev_ids().contains(y) implies !is_host(
        d.devices,
        y,
    ) by {
        reveal(Sides::dev_ids);
        let i = choose|i: int|
            0 <= i < sides.devices().len() && #[trigger] sides.devices()[i].view().device == y;
        assert(is_device(d, sides.devices()[i].view().device));
    }
    lemma_tickets_named(d, r, sides.dev_ids());
    steps.lemma_prefix_wf(r.step_graph);
}

/// What the trusted premise `host_thread_logged` says of the order of host work, given that no
/// occurrence is logged twice and that host entries name events of their own host.
proof fn lemma_host_did(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        host_thread_logged(d, r, ran),
        submissions_at_most_once(r),
        host_entries_own(d, r),
    ensures
        host_order_ok(d, r),
        host_waits_ran(d, r),
        host_parts_logged(d, r),
{
    reveal(host_thread_logged);
    reveal(host_parts_logged);
}

/// What the trusted premise `host_memory_truthful` says of the trace's memory, given the rules,
/// that no two calls race, that host work stayed within its events' views and that every op's
/// integer preconditions held on its own past: each host op changed only what it stored.
proof fn lemma_host_memory(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        host_memory_truthful(d, r, ran),
        engine_duties(d, r),
        host_buffers_have_one_use(d),
        host_entries_own(d, r),
        host_works_fit(d, r, ran),
    ensures
        in_order_before(d, r, r.trace.ops.len() as int) ==> host_back_to_back(d, r),
{
    lemma_works_in_views(d, r, ran);
    reveal(host_memory_truthful);
}

// ---------------------------------------------------------------- Pieces of the core's premises
/// Every stored entry fact of records `0..=k` has its source: it arrives there, or its points are
/// what the exit facts of earlier records left. Integer entry facts are not included, since they
/// are carried from the record before (`lemma_carry_first`).
#[verifier::opaque]
pub closed spec fn stored_entries_sourced(d: Deployment, r: Run, k: nat) -> bool {
    forall|k2: int, x: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= x < entry_of(d, r, k2).len() && (entry_of(
            d,
            r,
            k2,
        )[x] is Stores) ==> #[trigger] entry_sourced(d, r, k2, x)
}

/// Every emission of records `0..=k` is the value of an exit fact that the host read (the clause of
/// `engine_protocol_ok_through` about emissions).
#[verifier::opaque]
pub closed spec fn emissions_backed(cx: CodecEnv, d: Deployment, r: Run, k: nat) -> bool {
    forall|e: int|
        0 <= e < r.emitted.len() && r.emitted[e].invocation <= k ==> emission_backed(
            cx,
            d,
            r,
            #[trigger] r.emitted[e],
        )
}

/// `emissions_backed` from its clause, for a proof outside this file.
pub proof fn lemma_emissions_backed_intro(cx: CodecEnv, d: Deployment, r: Run, k: nat)
    requires
        forall|e: int|
            0 <= e < r.emitted.len() && r.emitted[e].invocation <= k ==> emission_backed(
                cx,
                d,
                r,
                #[trigger] r.emitted[e],
            ),
    ensures
        emissions_backed(cx, d, r, k),
{
    reveal(emissions_backed);
}

/// The names of records `0..=k` are right (the last clause of `engine_protocol_ok_through`).
#[verifier::opaque]
pub closed spec fn names_upto(cx: CodecEnv, d: Deployment, r: Run, k: nat) -> bool {
    forall|k2: int|
        0 <= k2 <= k && k2 < r.invocations.len() ==> invocation_names_ok(
            EvaluationContext {
                operator_graph: optimized_graph(d),
                step_graph: r.step_graph,
                policy: arbitrary(),
                codecs: cx,
                ingress: r.ingress,
                weights: r.weights,
            },
            d,
            #[trigger] r.invocations[k2],
        )
}

/// `names_upto`, from what the join of its parts proves (`names::join::lemma_names_upto`).
proof fn lemma_names_fold(cx: CodecEnv, d: Deployment, r: Run, k: nat)
    requires
        records_right(cx, d, r, k),
    ensures
        names_upto(cx, d, r, k),
{
    lemma_names_text(cx, d, r, k);
    reveal(names_upto);
}

/// The plan invocations are written from the session's own list: the list from which they are
/// written has the same records.
pub proof fn lemma_written_subs(d: Deployment, r: Run, subs: Seq<SubmittedInvocation>) -> (bodies:
    BodyValues)
    requires
        steps_written(d, r),
        records_are(subs, r),
    ensures
        plans_run(d, subs) && r.invocations == written(d, subs, r.trace, bodies),
        r.invocations.len() == subs.len() && (subs.len() > 0 ==> r.invocations[0].steps
            == subs[0].steps),
{
    reveal(steps_written);
    let (l, bodies) = choose|l: Seq<SubmittedInvocation>, bodies: BodyValues|
        plans_run(d, l) && r.invocations == #[trigger] written(d, l, r.trace, bodies);
    lemma_written_shape(d, l, r.trace, bodies);
    lemma_records_are(subs, r);
    assert(l =~= subs);
    if subs.len() > 0 {
        assert(subs[0].steps == r.invocations[0].steps);
    }
    bodies
}

/// **Integer entry facts are carried, from the plans and the arguments alone**: every plan passes
/// on every one of them, and neighbouring records agree on what it mentions. This assumes no stored
/// fact, so a proof about stored facts may use it, and with it what the finished records did
/// (`lemma_finished_invocations`, which requires this carry).
pub proof fn lemma_carry_first(d: Deployment, r: Run, k: nat)
    requires
        entry_facts_at_exits(d),
        neighbour_args_agree(d, r),
        invocations_args_ok(d, r),
    ensures
        int_carry_next(d, r),
        int_carry_ok_through(d, r, k),
{
    assert forall|k2: int| 0 <= k2 < r.invocations.len() implies #[trigger] r.invocations[k2].plan
        < d.plans.len() by {
        assert(invocation_args_ok(d, r.invocations[k2]));
    }
    lemma_carry_next_from_plans(d, r);
    reveal(int_carry_next);
    reveal(int_carry_ok_through);
    assert forall|k2: int, x: int|
        0 < k2 <= k && k2 < r.invocations.len() && 0 <= x < entry_of(d, r, k2).len() && !((
        #[trigger] entry_of(d, r, k2)[x]) is Stores) implies exists|j: int, y: int|
        0 <= j < k2 && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k2, x) by {
        let y = choose|y: int|
            0 <= y < exit_of(d, r, k2 - 1).len() && #[trigger] carried(d, r, k2 - 1, y, k2, x);
        assert(carried(d, r, k2 - 1, y, k2, x));
    }
}

/// Every entry fact of records `0..=k` has its source: a stored one by the premise, an integer one
/// by the carry (those of record 0 are startup facts).
proof fn lemma_sources_join(d: Deployment, r: Run, k: nat)
    requires
        stored_entries_sourced(d, r, k),
        int_carry_ok_through(d, r, k),
    ensures
        forall|k2: int, x: int|
            0 <= k2 <= k && k2 < r.invocations.len() && 0 <= x < entry_of(d, r, k2).len()
                ==> #[trigger] entry_sourced(d, r, k2, x),
{
    reveal(stored_entries_sourced);
    reveal(int_carry_ok_through);
    assert forall|k2: int, x: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= x < entry_of(
            d,
            r,
            k2,
        ).len() implies #[trigger] entry_sourced(d, r, k2, x) by {
        if !(entry_of(d, r, k2)[x] is Stores) && k2 > 0 {
            let (j, y) = choose|j: int, y: int|
                0 <= j < k2 && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(
                    d,
                    r,
                    j,
                    y,
                    k2,
                    x,
                );
            coral_theorems::execution::run::emissions_explained::points::lemma_whole_carry(
                d,
                r,
                j,
                y,
                k2,
                x,
            );
        }
    }
}

/// `engine_protocol_ok_through`, from its clauses.
proof fn lemma_runtime_from(cx: CodecEnv, d: Deployment, r: Run, k: nat)
    requires
        stored_entries_sourced(d, r, k),
        int_carry_ok_through(d, r, k),
        startup_ints_ok(d, r),
        emissions_backed(cx, d, r, k),
        unordered_invocations_disjoint(d, r),
        invocations_args_ok(d, r),
        names_upto(cx, d, r, k),
    ensures
        engine_protocol_ok_through(cx, d, r, k),
{
    lemma_sources_join(d, r, k);
    reveal(emissions_backed);
    reveal(names_upto);
    reveal(engine_protocol_ok_through);
}

/// **Every record replays the trace**, also one in flight: its plan invocations are written from
/// the trace.
pub proof fn lemma_steps_replay(d: Deployment, r: Run)
    requires
        steps_written(d, r),
        ops_name_events(r),
    ensures
        invocations_replay(d, r),
{
    reveal(steps_written);
    let (l, bodies) = choose|l: Seq<SubmittedInvocation>, bodies: BodyValues|
        plans_run(d, l) && r.invocations == #[trigger] written(d, l, r.trace, bodies);
    lemma_ops_once(r);
    lemma_written_replays(d, l, bodies, r);
}

/// The run's plan invocations have the shape of the session's own list, since they are written from
/// a list of the same plans.
pub proof fn lemma_listed_steps(d: Deployment, r: Run, subs: Seq<SubmittedInvocation>)
    requires
        steps_written(d, r),
        r.invocations.len() == subs.len(),
        forall|q: int| 0 <= q < subs.len() ==> (#[trigger] r.invocations[q]).plan == subs[q].plan,
    ensures
        steps_of_subs(d, r, subs),
{
    reveal(steps_written);
    let (l, bodies) = choose|l: Seq<SubmittedInvocation>, bodies: BodyValues|
        plans_run(d, l) && r.invocations == #[trigger] written(d, l, r.trace, bodies);
    lemma_steps_of_subs(d, r, l, bodies);
    reveal(steps_of_subs);
}

/// **The records of the session's run are valid** (`invocations_ok`), also one in flight: they take
/// the run's steps in turn.
proof fn lemma_session_records(d: Deployment, pe: SemanticsEnv, r: Run)
    requires
        verified(d, pe),
        step_graph_wf(r.step_graph),
        steps_in_turn(r),
        steps_written(d, r),
    ensures
        invocations_ok(d, r),
{
    reveal(steps_written);
    let (l, bodies) = choose|l: Seq<SubmittedInvocation>, bodies: BodyValues|
        plans_run(d, l) && r.invocations == #[trigger] written(d, l, r.trace, bodies);
    lemma_records_ok(d, r, l, bodies);
}

/// **The records of a session's run are numbered in turn, up to record `k`**
/// (`invocations_ok_through`), whatever a device did.
pub proof fn lemma_records_ok_through<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        session_runs(h, pe, d, r),
        verified(d, pe),
    ensures
        invocations_ok_through(d, r, k),
{
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    lemma_session_records(d, pe, r);
    reveal(invocations_ok_through);
    reveal(names_below_later);
}

/// The run is well formed, and so is the run up to record `k`, from the clauses.
proof fn lemma_run_wf_from(d: Deployment, r: Run, k: nat)
    requires
        invocations_ok(d, r),
        invocations_replay(d, r),
        fences_forward(r),
        forall|i: int| 0 <= i < r.trace.ops.len() ==> op_in_plan(d, #[trigger] r.trace.ops[i]),
    ensures
        run_wf(d, r),
        run_wf_through(d, r, k),
{
    assert(invocations_ok_through(d, r, k)) by {
        reveal(invocations_ok_through);
        reveal(names_below_later);
    }
    assert(invocations_replay_through(d, r, k)) by {
        reveal(invocations_replay_through);
        assert forall|i: int|
            #![trigger r.trace.ops[i]]
            0 <= i < r.trace.ops.len() && r.trace.ops[i].step < r.invocations.len()
                && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
                && r.trace.ops[i].local
                < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len() implies op_replayed(
        r, i) by {}
    }
    reveal(run_wf_through);
}

/// The submission rules, from each of them.
proof fn lemma_prefix_rules_from(d: Deployment, r: Run)
    requires
        submitted_launches_ok(d, r),
        submissions_at_most_once(r),
        logs_ordered(r),
        waits_named(d, r),
        replays_match(d, r),
        comm_ordered(d, r),
        uploads_staged(d, r) && kept_uploads_ok(d, r),
        tokens_ok(r),
        slots_kept(d, r),
        host_order_ok(d, r),
        host_waits_ran(d, r),
        host_parts_logged(d, r),
        waits_cover_hb(d, r),
        waits_backed_by_tokens(d, r),
        fences_forward(r),
        ops_name_events(r),
        early_parts_apart(d, r),
    ensures
        submission_prefix_rules(d, r),
{
    reveal(submission_prefix_rules);
}

/// Each record's own arguments fit its plan (`invocations_args_ok` without its two clauses about
/// the whole run).
#[verifier::opaque]
pub closed spec fn records_args_ok(d: Deployment, r: Run) -> bool {
    forall|k: int|
        0 <= k < r.invocations.len() ==> invocation_args_ok(d, #[trigger] r.invocations[k])
}

/// `records_args_ok` from its clause, for a proof outside this file.
pub proof fn lemma_records_args_intro(d: Deployment, r: Run)
    requires
        forall|k: int|
            0 <= k < r.invocations.len() ==> invocation_args_ok(d, #[trigger] r.invocations[k]),
    ensures
        records_args_ok(d, r),
{
    reveal(records_args_ok);
}

/// What `records_args_ok` says of each record, for a proof outside this file.
pub proof fn lemma_records_args(d: Deployment, r: Run)
    requires
        records_args_ok(d, r),
    ensures
        forall|k: int|
            0 <= k < r.invocations.len() ==> invocation_args_ok(d, #[trigger] r.invocations[k]),
{
    reveal(records_args_ok);
}

/// **The arguments of the whole run are right** (`invocations_args_ok`): each record's own, and,
/// from where the buffers are, that every device buffer is memory that a handle gave and that
/// buffers of two devices of one machine share no address.
proof fn lemma_args_placed(dd: DeploymentData, homes: &SessionAllocations, r: Run, p: SessionPlaces)
    requires
        r.invocations.len() > 0,
        records_args_ok(dd.den(), r),
        frames_aligned(dd.den()),
        homes.fits(dd),
        records_placed(dd.den(), r, p),
        ranges_from_open(dd, r, p, homes.at_open()),
        made_given(dd, r, homes.at_open()),
        names_logged(r, p, homes.log()),
        p.start == homes.first_name(),
    ensures
        invocations_args_ok(dd.den(), r),
{
    let d = dd.den();
    reveal(records_args_ok);
    assert(invocation_args_ok(d, r.invocations[0]));
    assert(d.plans.len() == dd.plans@.len()) by {
        reveal(DeploymentData::den);
    }
    homes.lemma_fits(dd, r.invocations[0].plan as int);
    lemma_device_ranges_given_by_backend(dd, r, p, homes.at_open());
    lemma_buffers_given(d, r, p);
    lemma_homes_listed(dd, r, p, homes.at_open());
    lemma_names_apart(d, r, p, homes.log());
    lemma_rows_apart(d, r, p, homes.at_open());
    lemma_addresses_apart(d, r, p);
}

// ---------------------------------------------------------------- What the lemmas take
/// **The premises about what ran on which physical safety rests**: what the devices and the host
/// did with what was submitted. All are trusted (`core/spec/premises/`), and none is about a value.
#[verifier::opaque]
pub open spec fn ran_physical<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
) -> bool {
    &&& device_trace_wf_ok(d, r)
    &&& device_ran_logged_calls(d, r)
    &&& device_respects_waits(d, r)
    &&& completion_reports_truthful(d, r)
    &&& device_safe(d, r)
    &&& device_trace_logged(d, r)
    &&& host_thread_logged(d, r, h.sides.ran())
    &&& host_memory_truthful(d, r, h.sides.ran())
    &&& kept_slots_truthful(d, r, h.sides.ran())
}

/// **What physical safety requires of the session**, which the session proves itself
/// (`execution_state::needs_proof`). Serving and `request_dependencies_and_leaves_valid` rest on it
/// too. Each `open_<piece>_physical` is a list of its own, in the piece's file; the lines here and
/// in `open_rules` are about the session's own state.
#[verifier::opaque]
pub open spec fn open_physical<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
    k: nat,
) -> bool {
    &&& open_rules(h, d, r)
    &&& host_work_physical_facts(
        h,
        d,
        r,
    )
    // If a copy and a step on two streams share a page that one of them writes, one waits for the
    // other. This depends on the premises about what ran, so it is not among the lines of the
    // rules.
    &&& pages_waited(
        d,
        r,
    )
    // What the session saw of records `0..=k`: every part is logged, and the last call of record
    // `k` on each row was seen by a `Saw`. `lemma_session_records_complete` derives
    // `invocations_complete` from it. The path establishes it: `PathParts::wait_oldest` calls
    // `Sides::saw`, and `PathParts::read_outbox` calls `Sides::host_saw` for the host on
    // which it read.
    &&& seen_upto(d, r, k)
}

/// The part of physical safety on which the submission rules rest (`lemma_submission_rules`). It
/// says nothing of the host's own work, whose clause about uploads (`uploads_filled`) is proved
/// from the rules.
#[verifier::opaque]
pub open spec fn open_rules<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
) -> bool {
    &&& staging_order_facts(h, d, r)
    &&& record_physical_facts(h, d, r)
    &&& log_order_facts(
        h,
        r,
    )
    // Where the buffers are. The homes fit the plans, each record ran with homes of its plan, and
    // those are the homes made at startup except for host memory (`lemma_session_neighbour_args`:
    // two neighbouring records agree on what an integer entry fact mentions).
    &&& h.homes.fits(h.opened.1.raw)
    &&& memory_of(h.opened.1.raw, h.placed, h.homes.allocation_ranges_of_plans())
    &&& ranges_from_open(
        h.opened.1.raw,
        r,
        h.placed,
        h.homes.at_open(),
    )
    // The homes made at startup on a device are memory that its handle gave. The inboxes' names are
    // the ones that the session logged, all above what was made at startup (`lemma_args_placed`
    // gives the run-wide half of `invocations_args_ok` from these).
    &&& made_given(h.opened.1.raw, r, h.homes.at_open())
    &&& names_logged(r, h.placed, h.homes.log())
    &&& h.placed.start == h.homes.first_name()
}

/// **What serving requires of the session** besides what physical safety does: which values the run
/// took in, held and gave out. The session proves this itself too (`execution_state::needs_proof`).
/// Physical safety and `request_dependencies_and_leaves_valid` depend on none of it. The lists of
/// the pieces are in their files, as above.
#[verifier::opaque]
pub open spec fn open_serving<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
    k: nat,
) -> bool {
    &&& record_serving_facts(h, d, r, k)
    &&& host_work_serving_facts(
        h,
        d,
        r,
        k,
    )
    // The input leaves: those that are not at the rule's input node have their lengths
    // (`lemma_input_ingress_upto`).
    &&& other_leaves_fit(
        d,
        r,
        h.links,
    )
    // The outputs that the host's own work read.
    &&& emissions_backed(h.fixed_at_startup.sem.codecs, d, r, k)
}

/// What the plan verifier proved of accepted plan data, as far as the lemmas below use it.
#[verifier::opaque]
pub open spec fn plans_accepted(dd: DeploymentData, pe: SemanticsEnv) -> bool {
    let d = dd.den();
    &&& verified(d, pe)
    &&& entry_facts_at_exits(d) && entry_params_fixed(d)
    &&& host_facts(d) && exit_facts_single_launch(d) && host_buffers_have_one_use(d)
        && host_units_launch_once(d)
    &&& host_writes_fixed(d) && host_buffer_one_writer(d)
    &&& kept_stated(dd) && kept_placed(dd) && frames_aligned(d) && input_bounds_ok(dd)
    &&& buffer_writers_ordered(d) && joints_ordered(d)
    &&& copies_checked(d)
}

// ---------------------------------------------------------------- Physical safety, by stages
/// **What the session's own list and the plans give**, without any trusted premise: nothing here
/// says what a device or the host did. So `submitted_launches_ok` and `submissions_at_most_once`,
/// which the premises about host work require first, cannot depend on those premises.
proof fn lemma_session_listed<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        plans_accepted(h.opened.1.raw, pe),
        k < r.invocations.len(),
        session_runs(h, pe, d, r),
        open_rules(h, d, r),
    ensures
        submitted_launches_ok(d, r) && replays_match(d, r) && uploads_staged(d, r)
            && kept_uploads_ok(d, r) && invocations_logged(d, r),
        submissions_at_most_once(r) && logs_ordered(r) && comm_ordered(d, r) && fences_forward(r)
            && host_entries_own(d, r),
        waits_named(d, r) && waits_backed_by_tokens(d, r) && plan_edges_logged(d, r)
            && host_writes_waited(d, r),
        early_parts_apart(d, r) && slots_kept(d, r) && invocations_args_ok(d, r)
            && restore_upload_entries(d, r),
{
    reveal(plans_accepted);
    reveal(open_rules);
    reveal(staging_order_facts);
    reveal(record_physical_facts);
    reveal(log_order_facts);
    lemma_session_runs(h, pe, d, r);
    lemma_session_replays_match(h, pe, d, r);
    lemma_session_edges_joined(h, pe, d, r);
    let (sides, steps) = (&h.sides, &h.steps);
    lemma_holds_run(sides, steps, d, r);
    lemma_session_at_most_once(sides, steps, d, r);
    lemma_session_logs_ordered(sides, steps, d, r);
    lemma_session_fences_forward(sides, steps, d, r);
    lemma_args_placed(h.opened.1.raw, &h.homes, r, h.placed);
    lemma_planned_copies(d, r, h.sides, h.host, h.opened.0, h.lists);
    lemma_planned_dones(d, h.sides, h.host, h.opened.0, h.lists);
    lemma_planned_cover(d, h.sides, h.host, h.opened.0, (h.lists.0, h.lists.2));
    lemma_exits_on_hosts::<B, K>(h.opened.0, h.opened.1, h.host.0);
    lemma_listed_steps(d, r, h.lists.2);
    lemma_listed_records_logged(h.host, h.sides, h.lists, exits_of(h.opened.0), d, r);
    // What may run on the copy stream, and that no record is on both queues.
    lemma_session_records_on_one(h, pe, d, r);
    lemma_session_copy_stream(h, pe, d, r);
    lemma_listed_comm_ordered(h.host, h.sides, h.lists, exits_of(h.opened.0), d, r);
    lemma_waits_named(d, r);
    assert(owners_match(d, h.sides)) by {
        reveal(owners_match);
    }
    lemma_host_waits_single(h.host, sides, h.lists, d, r, exits_of(h.opened.0));
    lemma_joined_edges_logged(d, r);
    lemma_host_writes_waited(d, r);
    lemma_record_parts_ordered(d, r);
    lemma_early_parts_apart(d, r);
    lemma_host_entries_own(d, r);
    lemma_session_uploads_staged(sides, steps, d, r, h.host, h.lists);
    lemma_session_restore_upload_entries(sides, steps, d, r, h.host, h.lists);
    lemma_session_waits_known(sides, steps, d, r);
}

/// **The arguments of every record are right**, whatever the devices and the host did: the part of
/// `lemma_session_listed` about them alone.
pub proof fn lemma_session_args<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        plans_accepted(h.opened.1.raw, pe),
        k < r.invocations.len(),
        session_runs(h, pe, d, r),
        open_rules(h, d, r),
    ensures
        invocations_args_ok(d, r),
{
    lemma_session_listed(h, pe, d, r, k);
}

/// **What the call of each upload from a host cache slot was** (`restore_upload_entries`), from the
/// session's list alone.
pub proof fn lemma_restore_upload_calls<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        plans_accepted(h.opened.1.raw, pe),
        k < r.invocations.len(),
        session_runs(h, pe, d, r),
        open_rules(h, d, r),
    ensures
        restore_upload_entries(d, r),
{
    lemma_session_listed(h, pe, d, r, k);
}

/// **The submission rules hold of the session's run.** Only two premises about what ran are used,
/// both trusted: the trace runs what the logs hold (`device_trace_logged`), and the order and the
/// log of host work (`host_thread_logged`). The premises about devices require these rules, so a
/// proof of the rules from one of them would be circular; they are not in the `requires`.
pub proof fn lemma_submission_rules<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        plans_accepted(h.opened.1.raw, pe),
        k < r.invocations.len(),
        session_runs(h, pe, d, r),
        open_rules(h, d, r),
        device_trace_logged(d, r),
        host_thread_logged(d, r, h.sides.ran()),
    ensures
        submission_prefix_rules(d, r),
        host_order_ok(d, r) && host_waits_ran(d, r) && host_entries_own(d, r),
        invocations_args_ok(d, r) && invocations_logged(d, r),
{
    lemma_session_listed(h, pe, d, r, k);
    reveal(plans_accepted);
    reveal(open_rules);
    reveal(staging_order_facts);
    reveal(record_physical_facts);
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    lemma_ops_named_by_logs(d, r);
    // With two queues, an order between two calls of a GPU is a chain of waits, since each event is
    // one launch there.
    lemma_session_copy_stream(h, pe, d, r);
    lemma_host_logs(d, h.sides, r);
    assert(plan_edges_joined(d, r)) by {
        reveal(log_order_facts);
        lemma_session_edges_joined(h, pe, d, r);
    }
    lemma_session_in_graph(h, pe, d, r);
    lemma_parts_waited(d, r);
    lemma_host_did(d, r, h.sides.ran());
    lemma_prefix_rules_from(d, r);
}

/// **The session's run is well formed**, and so up to record `k`: its records are written from its
/// list and replay the trace.
proof fn lemma_session_wf(d: Deployment, pe: SemanticsEnv, r: Run, k: nat)
    requires
        verified(d, pe),
        step_graph_wf(r.step_graph),
        steps_in_turn(r),
        steps_written(d, r),
        device_trace_logged(d, r),
        submission_prefix_rules(d, r),
    ensures
        run_wf(d, r) && run_wf_through(d, r, k),
{
    lemma_submission_prefix_rules(d, r);
    lemma_ops_in_plan_by_logs(d, r);
    assert(ops_name_events(r)) by {
        reveal(submission_prefix_rules);
    }
    lemma_steps_replay(d, r);
    lemma_session_records(d, pe, r);
    lemma_run_wf_from(d, r, k);
}

/// **The order of the run's work**: parts that share memory are ordered, on GPUs and on hosts. It
/// requires neither `device_trace_wf_ok` nor `device_safe`.
proof fn lemma_work_ordered(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        seal_physical(d),
        plans_have_contracts(d) && copy_peers_host(d) && host_buffers_have_one_use(d),
        logs_in_order(r) && host_logs_ops(d, r) && graphs_keep_plan(d, r),
        host_parts_ordered(d, r),
        device_ran_logged_calls(d, r),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        host_thread_logged(d, r, ran),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        run_wf(d, r),
    ensures
        parts_ordered(d, r) && host_buffers_ordered(d, r) && device_trace_ops_wf(d, r.trace),
{
    assert(walk_ctx(d, r)) by {
        reveal(walk_ctx);
    }
    lemma_parts_ordered(d, r, ran);
    lemma_device_trace_ops_wf(d, r);
    lemma_host_buffers_live(d, r);
}

/// The session's calls run on two queues at most, and facts are passed on along the steps' queue:
/// the copies' queue has the session's plain copies alone.
proof fn lemma_session_streams<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
        logs_on_streams(r),
        walk_ctx(d, r) && joints_ordered(d),
    ensures
        at_most_two_streams(d, r) && facts_in_line(d, r) && joints_in_line(d, r),
{
    lemma_session_copy_stream(h, pe, d, r);
    lemma_two_streams(d, r);
}

/// **The conditions that the premises about what ran require first** (`engine_duties`): the
/// submission rules hold, the arguments, the seal and the argument facts of collectives are right,
/// and a copy stream has only the driver's copies. It also gives the order of the work. That no two
/// calls race is not among them, since it depends on what the premises say (`lemma_runs_physical`).
/// It uses only the open lines of the rules, not those about the host's own work and what was seen,
/// and reads the premises only for the order of the work.
pub proof fn lemma_duties_met<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        plans_accepted(h.opened.1.raw, pe),
        k < r.invocations.len(),
        session_runs(h, pe, d, r),
        ran_physical(h, d, r),
        open_rules(h, d, r),
    ensures
        engine_duties(d, r),
        host_buffers_have_one_use(d) && host_entries_own(d, r),
        apart_ctx(d, r) && buffer_writers_ordered(d) && facts_in_line(d, r) && walk_ctx(d, r),
        run_wf(d, r) && run_wf_through(d, r, k),
        parts_ordered(d, r) && host_buffers_ordered(d, r) && device_trace_ops_wf(d, r.trace),
        host_order_ok(d, r) && host_waits_ran(d, r) && invocations_logged(d, r),
{
    reveal(plans_accepted);
    reveal(ran_physical);
    reveal(open_rules);
    reveal(staging_order_facts);
    reveal(record_physical_facts);
    lemma_session_runs(h, pe, d, r);
    lemma_submission_rules(h, pe, d, r, k);
    let sides = &h.sides;
    lemma_holds_run(sides, &h.steps, d, r);
    lemma_session_wf(d, pe, r, k);
    lemma_host_logs(d, h.sides, r);
    lemma_session_keeps_plan(h, pe, d, r);
    lemma_work_ordered(d, r, sides.ran());
    // What is on the copies' queue, and that integer facts are passed on along the steps' queue.
    assert(walk_ctx(d, r)) by {
        reveal(walk_ctx);
    }
    lemma_session_streams(h, pe, d, r);
    assert(apart_ctx(d, r)) by {
        reveal(apart_ctx);
        reveal(submission_prefix_rules);
    }
    lemma_param_facts(d, r);
}

/// **No copy that may run on the copy stream stores into bytes that a step was sent**, and every
/// upload there copies from a host cache slot. This follows from the session's list, the homes and
/// verified startup's check of them.
pub proof fn lemma_session_off_staged<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        plans_accepted(h.opened.1.raw, pe),
        session_runs(h, pe, d, r),
        open_rules(h, d, r),
    ensures
        copies_off_staged(d, r) && copy_stream_uploads_restore(d, r),
{
    assert(run_ranges_known(h, d, r)) by {
        reveal(plans_accepted);
        reveal(open_rules);
        reveal(record_physical_facts);
        lemma_session_runs(h, pe, d, r);
        lemma_holds_run(&h.sides, &h.steps, d, r);
        reveal(records_args_ok);
        assert forall|k: int| 0 <= k < r.invocations.len() implies args_ok(
            d,
            (#[trigger] r.invocations[k]).plan,
            r.invocations[k].args,
        ) by {
            assert(invocation_args_ok(d, r.invocations[k]));
        }
        reveal(run_ranges_known);
    }
    lemma_off_staged(h, pe, d, r);
}

/// `unfinished_physical` from its parts.
proof fn lemma_unfinished_of_parts(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        seal_physical(d),
        submission_prefix_rules(d, r),
        invocations_complete(d, r, k as int),
        run_wf_through(d, r, k),
        device_trace_wf_ok(d, r),
        back_to_back(d, r),
        host_back_to_back(d, r),
        device_ran_logged_calls(d, r),
        staged_ops_ok(d, r),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        ops_in_events(d, r),
        startup_ints_ok(d, r),
        invocations_args_ok(d, r),
        int_carry_ok_through(d, r, k),
        contracts_apart(d, r),
        unordered_invocations_disjoint(d, r),
    ensures
        unfinished_physical(d, r, k),
{
    reveal(unfinished_physical);
}

/// **The premises of physical safety hold of the session's run**, up to its last finished record
/// `k`. It uses what the session submitted and no value: not the rows that the run took in, not
/// what a unit computed, not the claim's meaning. Its caller must prove one premise:
/// `first_entry_stored`, from the startup check of the load plan.
///
/// It requires no fact about names. A proof of `names_upto` that uses `unfinished_physical` takes
/// it from here, never from the serving lemma below, which proves `names_upto` from this one's
/// conclusion: that would be circular.
pub proof fn lemma_runs_physical<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        plans_accepted(h.opened.1.raw, pe),
        k < r.invocations.len(),
        first_entry_stored(d, r),
        session_runs(h, pe, d, r),
        ran_physical(h, d, r),
        open_physical(h, d, r, k),
    ensures
        unfinished_physical(d, r, k),
        run_wf(d, r),
        // What the proof also shows: every op's integer preconditions held on its own past, which
        // `device_ok` requires, and what the host's own work did.
        engine_duties(d, r) && contracts_apart(d, past_run(d, r)),
        entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int),
        host_works_did(d, r, h.sides.ran()),
        host_entries_own(d, r),
        copies_off_staged(d, r),
{
    reveal(plans_accepted);
    reveal(ran_physical);
    reveal(open_physical);
    reveal(open_rules);
    reveal(staging_order_facts);
    reveal(record_physical_facts);
    reveal(host_work_physical_facts);
    lemma_duties_met(h, pe, d, r, k);
    lemma_session_runs(h, pe, d, r);
    let sides = &h.sides;
    lemma_holds_run(sides, &h.steps, d, r);
    lemma_pages_waited(d, r);
    lemma_host_memory(d, r, sides.ran());
    lemma_first_entry_stored(d, r);
    assert(invocations_ok_through(d, r, k)) by {
        reveal(run_wf_through);
    }
    lemma_session_records_complete(d, r, k);
    lemma_session_neighbour_args(h.opened.1.raw, &h.homes, r, h.placed);
    lemma_carry_first(d, r, k);
    lemma_device_trace_ops_wf(d, r);
    lemma_built_one_launch(d, r);
    lemma_restore_upload_states_no_fact(h, pe, d, r);
    lemma_session_off_staged(h, pe, d, r);
    lemma_session_host_built(d, r, sides.ran(), h.uses);
    lemma_ownership_live(d, r);
    lemma_unfinished_of_parts(d, r, k);
    lemma_unfinished(d, r, k);
    assert(fences_forward(r)) by {
        reveal(submission_prefix_rules);
    }
    lemma_host_works_did(d, r, sides.ran());
}

/// **The session's run, cut after its last finished record, is reachable.** `k` is that record and
/// `h` the session (`SessionParts`), which also has the claim's meaning (`h.fix.sem`). To what
/// physical safety requires (`lemma_runs_physical`) it adds the session's values, the premise about
/// what kernels compute (`device_ok`), and the open lines about values.
pub proof fn lemma_runs_reachable_prefix<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        plans_accepted(h.opened.1.raw, pe),
        k < r.invocations.len(),
        first_entry_stored(d, r),
        session_runs(h, pe, d, r),
        ran_physical(h, d, r),
        open_physical(h, d, r, k),
        // What serving adds.
        session_values(h, r),
        weights_fixed(h.fixed_at_startup.sem.codecs, d, h.loaded_weights) && links_ok(
            optimized_graph(d),
            h.links,
        ),
        device_ok(h.fixed_at_startup.sem, d, r),
        open_serving(h, d, r, k),
    ensures
        unfinished_serving(h.fixed_at_startup.sem, d, r, k),
        reachable(h.fixed_at_startup.sem, d, cut(r, k)),
{
    lemma_runs_physical(h, pe, d, r, k);
    lemma_unfinished(d, r, k);
    lemma_session_runs(h, pe, d, r);
    lemma_session_values(h, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    reveal(plans_accepted);
    reveal(open_serving);
    reveal(record_serving_facts);
    reveal(host_work_serving_facts);
    let (steps, sem) = (&h.steps, h.fixed_at_startup.sem);
    lemma_rows_shaped(steps, r.step_graph.steps.len());
    steps.lemma_lines();
    let step_inputs = SessionStepInputs {
        links: h.links,
        lines: record_below(steps.requests(), r.step_graph.steps.len()),
        shape: nats(steps.schema().input_form.shape@),
    };
    lemma_pinned_ingress_through(sem.codecs, d, r, h.links, h.loaded_weights, h.sides.ran(), k);
    lemma_input_ingress_upto(
        sem.codecs,
        d,
        r,
        step_inputs,
        |id: ValueId| client_value(d, r, id),
        k,
    );
    lemma_input_ingress_upto(
        sem.codecs,
        d,
        r,
        step_inputs,
        |id: ValueId| input_node(d, id.node) && r.engine_fed.contains(id),
        k,
    );
    lemma_engine_ingress_upto(sem.codecs, d, r, k);
    lemma_stored_sources(h.opened.1.raw, r, k);
    assert(stored_entries_sourced(d, r, k)) by {
        reveal(stored_entries_sourced);
    }
    let bodies = lemma_written_subs(d, r, h.lists.2);
    lemma_session_names(h, pe, d, r, k, bodies);
    lemma_names_fold(sem.codecs, d, r, k);
    lemma_runtime_from(sem.codecs, d, r, k);
    lemma_host_built_through(sem, d, r, k);
    lemma_unordered_ops_apart_before(d, past_run(d, r));
    assert(kernel_units_ok(sem, d, r));
    assert(unfinished_serving(sem, d, r, k)) by {
        reveal(unfinished_serving);
    }
    lemma_cut_serving(sem, d, r, k);
}

} // verus!
