//! **One record's frame and its work list**: the names and homes (`record_frame`), and the plan's
//! events at the final frame (`build_work_list`), as the plan's own list or as the one whose
//! launches are captured.
//!
//! The captured list has each GPU's launches together. It is submitted only with its slices, and a
//! launch in none of them is submitted by itself between them. In every record, every buffer of the
//! capture is where the capture had it (`frozen::lemma_always_whole`). A plan without slices is
//! submitted as its own list, launch by launch.
//!
//! This file also has what startup computes from each plan's list for its records, beside its check
//! (`lists_ready`, `check_plan_list`).
mod works;

use crate::session::control::inbox_given::check_part_taken;
use crate::session::control::record_works::{self, InvocationParts};
use crate::session::homes::opened::SessionAllocations;
use crate::session::homes::FrameFault;
use crate::session::opened_plans::PlanOpened;
use crate::session::path::send::{
    GhostInvocationRequest, PlanParts, InvocationRequest, WorkListSources,
};
use crate::session::path::view::PathView;
use crate::session::path::{PathParts, PlanRuns};
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
use coral_runtime_runner::runner::plan_events::sources::{PlanSources, HostSource};
use coral_runtime_runner::runner::plan_events::{Doing as PlanDoing, PlanEvent, PlanOwner};
use coral_runtime_runner::runner::record::runs_at::RunAt;
use coral_runtime_runner::runner::record::work_list::WorkList;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::EventWork;
use coral_plan_ir::data::{DeploymentData, FrameData};
use coral_plan_ir::ids::BufferIx;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel, InvocationFrame};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::host_sources::{HostAddresses, LiveHostSlice};
use coral_runtime_plugin::plugin::StepRule;
use coral_spec::execution::plan_verifier::Deployment;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::session::control::built::{
        built_from, exits_listed, lemma_sides_listed, sides_listed, BuiltFrom,
    },
    crate::session::control::inbox_given::{
        gives_block, gives_part, hosts_given, inbox_given, lemma_hosts_given, part_item,
        part_taken, HostInputs,
    },
    crate::session::control::planned::{
        kept_by_kind, lemma_record_planned, lemma_some_run, record_planned, runs_as,
    },
    crate::session::control::record_works::{
        extra_right, first_given, given_at, item_right, launches_kept, may_skip, part_of,
        slot_right, works_right,
    },
    crate::session::homes::fixed::bases_in_order,
    crate::session::homes::params_fit,
    crate::session::homes::opened::named_once,
    crate::session::opened_ok::{lemma_kept_readbacks, lemma_opened_plan, plan_ok},
    crate::session::homes::opened::names_grew,
    crate::session::path::calls::path_later,
    crate::session::path::covered::{fixed_of, sides_right, sides_tied},
    crate::session::path::frozen::{captured_places_on_gpus, runs_home},
    crate::session::path::graphs::record_replayed,
    crate::session::path::groups::*,
    crate::session::opened_plans::{readback_count_matches_plan, OpenedPlans},
    crate::session::path::host_cache_slot_changes::{host_cache_table_right, no_host_cache_slot},
    crate::session::path::take::{takes_asked, takes_right, PlanTakes},
    crate::session::pinned_ingress::LoadedWeights,
    crate::session::path::send::{
        frame_fits, frame_gives, named_of, names_give, names_moved, refused, runner_said, sent_one,
        sub_of, weights_taken, submitted_record_applied, whole_taken, works_give,
        SubmittedInvocationStep,
    },
    coral_runtime_table_checks::staged_facts::record_leaves::leaf_reads_at,
    coral_runtime_runner::host_units::{
        host_units_ok, lemma_work_reads, on_host, work_ok, HostWork, PlanRead,
    },
    coral_runtime_runner::runner::event_work::{maps_owner, work_right, SessionInput, SideIndices},
    coral_runtime_runner::runner::plan_events::listed::{
        lemma_fill_fed, lemma_upload_filled, lemma_uploads_fed,
    },
    coral_runtime_runner::runner::plan_events::UploadFrom,
    coral_runtime_runner::runner::plan_events::{
        copies_alone, event_data, events_match, lemma_copy_entry, lemma_event_parts,
        lemma_same_doings_copy, one_fill_owner, pairs_ok, owner_device_id,
    },
    coral_runtime_runner::runner::plan_meet::readbacks::readback_count,
    coral_runtime_runner::runner::record::between::{
        lemma_grew_facts, lemma_listed_step, lemma_runs_on, listed_events,
    },
    coral_runtime_runner::runner::record::reads_planned::unit_reads_copied_block,
    coral_runtime_runner::runner::record::runs_at::{
        lemma_runs_fit_from, runs_fit, slices_cover, ReplaySlices,
    },
    coral_runtime_runner::runner::record::sent_replayed::{replays_sent, slices_within},
    coral_runtime_runner::runner::record::work_list::{holds_unsliced_events, lemma_rest_len},
    coral_runtime_runner::runner::record::kept::InvocationSubmission,
    coral_runtime_runner::runner::sides::Sides,
    coral_runtime_runner::runner::record::works_given::{
        item_is_made, item_made, lemma_hosts_bind_from, lemma_made_fits, lemma_made_in_order,
        list_made, WorkListInputs,
    },
    coral_runtime_runner::runner::record::{
        events_in_order, hosts_bind, lemma_item_parts, owner_id, works_fit, Doing, LogOwner,
    },
    coral_runtime_runner::runner::side_indices,
    coral_plan_devices::copy::copies_ok,
    coral_runtime_plugin::plugin::backend::{base_of, frame_args, is_device, same_handle},
    coral_runtime_plugin::plugin::resolve::*,
    coral_spec::execution::plan_verifier::{
        args_ok, contract_of, is_host, launched_on, writes_apart,
    },
    coral_spec::execution::memory::{Args, BufferId, DeviceId, ParamId},
    coral_spec::execution::run::Run,
};

#[cfg(verus_keep_ghost)]
use works::{
    lemma_item_row, lemma_no_host_cache_slot, lemma_works_from, lemma_works_go, lemma_works_made,
    lemma_works_planned, lemma_works_replay,
};

verus! {

// ---------------------------------------------------------------- The frame
/// **The record's arguments with names of its own**, and the bytes that it is given under them.
/// After the load no weight gets a name.
pub(super) fn record_frame<'g>(
    homes: &mut SessionAllocations,
    names: &mut HostAddresses,
    d: &DeploymentData,
    a: &InvocationRequest<'g>,
) -> (r: Result<(InvocationFrame, Vec<(u64, LiveHostSlice<'g>)>), FrameFault>)
    requires
        old(homes).fits(*d) && old(homes).follows(*old(names)),
        a.plan < d.plans@.len(),
    ensures
        names_give(*d, a.is_load, (*old(homes), *old(names)), (*final(homes), *final(names))),
        r matches Ok(y) ==> frame_gives(
            *d,
            a.asked(),
            (*old(homes), *old(names)),
            (*final(homes), *final(names)),
            y.0,
            y.1@,
        ) && final(homes).lent(*d, a.plan as int, y.0, ISet::empty()),
{
    let r = if a.is_load {
        homes.load_frame(names, d, a.plan, a.ints, a.given)
    } else {
        homes.record_frame(names, d, a.plan, a.ints, a.given)
    };
    names.kept();
    proof {
        reveal(names_give);
        reveal(frame_gives);
    }
    r
}

// ---------------------------------------------------------------- What startup checks of a plan's
// list
/// Event `j` changes which staging slot is on top for the GPU of event `up`: it is a fill for that
/// GPU, or an upload on it.
pub closed spec fn moves_top(pe: Seq<PlanEvent>, j: int, up: int) -> bool {
    match pe[j].doing {
        PlanDoing::Host { feeds, .. } => feeds < pe.len() && pe[feeds as int].owner == pe[up].owner,
        PlanDoing::Upload { .. } => pe[j].owner == pe[up].owner,
        _ => false,
    }
}

/// **The slot that was filled last is uploaded first**: between a fill and the upload that uses it,
/// there is no other fill for that GPU and no other upload on it. The runner takes each GPU's slots
/// from the top (`works_fit`).
#[verifier::opaque]
pub closed spec fn last_fill_first(pe: Seq<PlanEvent>) -> bool {
    forall|k: int, j: int|
        #![trigger pe[k], pe[j]]
        0 <= k < pe.len() && (pe[k].doing matches PlanDoing::Host { feeds, .. } && k < j < feeds
            < pe.len()) ==> !moves_top(pe, j, pe[k].doing->Host_feeds as int)
}

/// Whether the list is `last_fill_first`. `Err`: a fill, and an event between it and its upload
/// that changes which slot of that GPU is on top.
pub fn fills_last_first(pe: &[PlanEvent]) -> (r: Result<(), (usize, usize)>)
    ensures
        r is Ok ==> last_fill_first(pe@),
{
    let mut k: usize = 0;
    while k < pe.len()
        invariant
            k <= pe@.len(),
            forall|k2: int, j: int|
                #![trigger pe@[k2], pe@[j]]
                0 <= k2 < k && (pe@[k2].doing matches PlanDoing::Host { feeds, .. } && k2 < j
                    < feeds < pe@.len()) ==> !moves_top(pe@, j, pe@[k2].doing->Host_feeds as int),
        decreases pe@.len() - k,
    {
        if let PlanDoing::Host { feeds, .. } = pe[k].doing {
            if feeds < pe.len() {
                let up = pe[feeds].owner;
                let mut j = k + 1;
                while j < feeds
                    invariant
                        k < pe@.len() && k < j,
                        feeds < pe@.len() && up == pe@[feeds as int].owner,
                        forall|j2: int| k < j2 < j ==> !moves_top(pe@, j2, feeds as int),
                    decreases feeds - j,
                {
                    let top = match pe[j].doing {
                        PlanDoing::Host { feeds: f, .. } => f < pe.len() && pe[f].owner.same(&up),
                        PlanDoing::Upload { .. } => pe[j].owner.same(&up),
                        _ => false,
                    };
                    if top {
                        return Err((k, j));
                    }
                    j += 1;
                }
            }
        }
        k += 1;
    }
    proof {
        reveal(last_fill_first);
    }
    Ok(())
}

/// `from` is where event `k` reads on the host. A fill reads a buffer on its own host, which
/// is the home host of the GPU for which it fills a slot. Any other event reads nothing
/// there.
pub closed spec fn fill_home<B: Backend>(
    f: FrameData,
    devs: Seq<B>,
    pe: Seq<PlanEvent>,
    k: int,
    from: HostSource,
) -> bool {
    match pe[k].doing {
        PlanDoing::Host { feeds, .. } => {
            &&& from matches HostSource::Host { buffer } && buffer < f.buffers@.len()
                && f.buffers@[buffer as int].alloc < f.allocs@.len()
                && f.allocs@[f.buffers@[buffer as int].alloc as int].device == owner_device_id(
                pe[k].owner,
            )
            &&& forall|x: int|
                #![trigger devs[x]]
                0 <= x < devs.len() && feeds < pe.len() && devs[x].view().device == DeviceId(
                    owner_device_id(pe[feeds as int].owner) as nat,
                ) ==> devs[x].view().host == DeviceId(owner_device_id(pe[k].owner) as nat)
        },
        _ => from is Nothing,
    }
}

/// **What startup computes from plan `q`'s list for its records**: where each event reads, that the
/// slot filled last is uploaded first, that each fill runs on the home host of its GPU and
/// reads a buffer there, and on which of the opened hosts (`host`) the plan's host units
/// run, all of which are in the session's list `units`. None of it changes with a record.
#[verifier::opaque]
pub closed spec fn lists_ready<B: Backend, U>(
    f: FrameData,
    po: PlanOpened<U>,
    devs: Seq<B>,
    units: Seq<U>,
    from: PlanSources,
    host: int,
) -> bool {
    let pe = po.spec_events().events@;
    &&& from.of@.len() == pe.len() && last_fill_first(pe)
    &&& forall|k: int| 0 <= k < pe.len() ==> fill_home(f, devs, pe, k, #[trigger] from.of@[k])
    &&& 0 <= host < po.spec_host_units().len() && po.spec_host_units()[host].listed_in(units)
}

/// Two lists with readbacks at the same indices have the same number of them.
proof fn lemma_backs_same(a: Seq<PlanEvent>, b: Seq<PlanEvent>, n: int)
    requires
        0 <= n <= a.len() == b.len(),
        forall|i: int|
            #![trigger a[i]]
            #![trigger b[i]]
            0 <= i < a.len() ==> (a[i].doing is Read <==> b[i].doing is Read),
    ensures
        readback_count(a, n) == readback_count(b, n),
    decreases n,
{
    if n > 0 {
        lemma_backs_same(a, b, n - 1);
        assert(a[n - 1].doing is Read <==> b[n - 1].doing is Read);
    }
}

/// A record's work list has as many readbacks as its plan's list.
proof fn lemma_backs_listed(pe: Seq<PlanEvent>, ws: Seq<EventWork>, n: int)
    requires
        0 <= n <= pe.len() == ws.len(),
        forall|i: int|
            #![trigger ws[i]]
            #![trigger pe[i]]
            0 <= i < ws.len() ==> (pe[i].doing is Read <==> ws[i].work is Read),
    ensures
        listed_events(ws, true, n).len() == readback_count(pe, n),
    decreases n,
{
    if n > 0 {
        lemma_backs_listed(pe, ws, n - 1);
        lemma_listed_step(ws, n - 1);
        assert(pe[n - 1].doing is Read <==> ws[n - 1].work is Read);
    } else {
        lemma_listed_step(ws, 0);
    }
}

/// Whether each fill reads on its own host, which is the home host of the GPU for
/// which it fills a slot. `homes[x]`: the indices of handle `x`'s GPU and of its home host.
/// `Err`: a fill for which this is not so.
fn fills_at_home<B: Backend>(
    f: &FrameData,
    devs: Ghost<Seq<B>>,
    homes: &[(u64, u64)],
    pe: &[PlanEvent],
    of: &[HostSource],
) -> (r: Result<(), usize>)
    requires
        of@.len() == pe@.len(),
        homes@.len() == devs@.len(),
        forall|x: int|
            0 <= x < homes@.len() ==> (#[trigger] devs@[x]).view().device == DeviceId(
                homes@[x].0 as nat,
            ) && devs@[x].view().host == DeviceId(homes@[x].1 as nat),
    ensures
        r is Ok ==> forall|k: int|
            0 <= k < pe@.len() ==> fill_home(*f, devs@, pe@, k, #[trigger] of@[k]),
{
    let mut k: usize = 0;
    while k < pe.len()
        invariant
            k <= pe@.len() == of@.len(),
            homes@.len() == devs@.len(),
            forall|x: int|
                0 <= x < homes@.len() ==> (#[trigger] devs@[x]).view().device == DeviceId(
                    homes@[x].0 as nat,
                ) && devs@[x].view().host == DeviceId(homes@[x].1 as nat),
            forall|k2: int| 0 <= k2 < k ==> fill_home(*f, devs@, pe@, k2, #[trigger] of@[k2]),
        decreases pe@.len() - k,
    {
        if let PlanDoing::Host { feeds, .. } = pe[k].doing {
            let on = compute_owner_device_id(&pe[k].owner);
            let at_home = match of[k] {
                HostSource::Host { buffer } => buffer < f.buffers.len() as u64
                    && f.buffers[buffer as usize].alloc < f.allocs.len() as u64
                    && f.allocs[f.buffers[buffer as usize].alloc as usize].device == on,
                HostSource::Nothing => false,
            };
            if !at_home || feeds >= pe.len() {
                return Err(k);
            }
            let gpu = compute_owner_device_id(&pe[feeds].owner);
            let mut x: usize = 0;
            while x < homes.len()
                invariant
                    x <= homes@.len() == devs@.len(),
                    forall|y: int|
                        0 <= y < homes@.len() ==> (#[trigger] devs@[y]).view().device == DeviceId(
                            homes@[y].0 as nat,
                        ) && devs@[y].view().host == DeviceId(homes@[y].1 as nat),
                    forall|y: int|
                        0 <= y < x && (#[trigger] devs@[y]).view().device == DeviceId(gpu as nat)
                            ==> devs@[y].view().host == DeviceId(on as nat),
                decreases homes@.len() - x,
            {
                assert(devs@[x as int].view().device == DeviceId(homes@[x as int].0 as nat));
                if homes[x].0 == gpu && homes[x].1 != on {
                    return Err(k);
                }
                x += 1;
            }
        } else if let HostSource::Host { .. } = of[k] {
            return Err(k);
        }
        k += 1;
    }
    Ok(())
}

/// The index in the device table of a plan's row.
fn compute_owner_device_id(r: &PlanOwner) -> (x: u64)
    ensures
        x == owner_device_id(*r),
{
    proof {
        // `owner_device_id`'s two cases, for any event of any plan.
        lemma_event_parts(arbitrary(), 0, 0, 0, *r);
    }
    match r {
        PlanOwner::Device(x) => *x,
        PlanOwner::Host(x) => *x,
    }
}

/// **The check of one plan's list at startup** (`lists_ready`). `homes` as in `fills_at_home`.
/// `host`: the opened host on which the plan's units run, which are in the session's list.
/// `false`: no record of the plan could be submitted, so the path does not open.
pub fn check_plan_list<B: Backend, U>(
    f: &FrameData,
    po: &PlanOpened<U>,
    devs: (Ghost<Seq<B>>, &[(u64, u64)]),
    units: Ghost<Seq<U>>,
    from: &PlanSources,
    host: usize,
) -> (r: bool)
    requires
        devs.1@.len() == devs.0@.len(),
        forall|x: int|
            0 <= x < devs.1@.len() ==> (#[trigger] devs.0@[x]).view().device == DeviceId(
                devs.1@[x].0 as nat,
            ) && devs.0@[x].view().host == DeviceId(devs.1@[x].1 as nat),
        host < po.spec_host_units().len() && po.spec_host_units()[host as int].listed_in(units@),
    ensures
        r ==> lists_ready(*f, *po, devs.0@, units@, *from, host as int),
{
    let pe = po.events().events.as_slice();
    if from.of.len() != pe.len() || fills_last_first(pe).is_err() || fills_at_home(
        f,
        devs.0,
        devs.1,
        pe,
        from.of.as_slice(),
    ).is_err() {
        return false;
    }
    proof {
        reveal(lists_ready);
    }
    true
}

/// **The other check of one plan at startup**: no host that reads an exit fact (`read_rows`,
/// by index into `hosts`) is a handle's home host, so no fill of any record is in its log
/// (`host_reads_right`). `homes` as in `fills_at_home`.
pub fn reads_off_homes<B: Backend>(
    hosts: &[u64],
    read_rows: &[usize],
    devs: (Ghost<Seq<B>>, &[(u64, u64)]),
) -> (r: bool)
    requires
        devs.1@.len() == devs.0@.len(),
        forall|d: int|
            0 <= d < devs.1@.len() ==> (#[trigger] devs.0@[d]).view().host == DeviceId(
                devs.1@[d].1 as nat,
            ),
    ensures
        r ==> forall|x: int, d: int|
            #![trigger read_rows@[x], devs.0@[d]]
            0 <= x < read_rows@.len() && 0 <= d < devs.0@.len() ==> read_rows@[x] < hosts@.len()
                && DeviceId(hosts@[read_rows@[x] as int] as nat) != devs.0@[d].view().host,
{
    let mut x: usize = 0;
    while x < read_rows.len()
        invariant
            x <= read_rows@.len(),
            devs.1@.len() == devs.0@.len(),
            forall|d: int|
                0 <= d < devs.1@.len() ==> (#[trigger] devs.0@[d]).view().host == DeviceId(
                    devs.1@[d].1 as nat,
                ),
            forall|y: int, d: int|
                #![trigger read_rows@[y], devs.0@[d]]
                0 <= y < x && 0 <= d < devs.0@.len() ==> read_rows@[y] < hosts@.len() && DeviceId(
                    hosts@[read_rows@[y] as int] as nat,
                ) != devs.0@[d].view().host,
        decreases read_rows@.len() - x,
    {
        if read_rows[x] >= hosts.len() {
            return false;
        }
        let on = hosts[read_rows[x]];
        let mut d: usize = 0;
        while d < devs.1.len()
            invariant
                d <= devs.1@.len() == devs.0@.len(),
                forall|e: int|
                    0 <= e < devs.1@.len() ==> (#[trigger] devs.0@[e]).view().host == DeviceId(
                        devs.1@[e].1 as nat,
                    ),
                forall|e: int|
                    0 <= e < d ==> DeviceId(on as nat) != (#[trigger] devs.0@[e]).view().host,
            decreases devs.1@.len() - d,
        {
            if devs.1[d].1 == on {
                return false;
            }
            assert(devs.0@[d as int].view().host == DeviceId(devs.1@[d as int].1 as nat));
            d += 1;
        }
        x += 1;
    }
    true
}

/// The list with each GPU's launches together has the same fills and uploads at the same indices,
/// so what was checked for the plan's own list also holds for it.
proof fn lemma_grouped_ready<B: Backend>(
    raw: DeploymentData,
    q: int,
    reads: Seq<PlanRead>,
    devs: Seq<B>,
    own: Seq<PlanEvent>,
    pe: Seq<PlanEvent>,
    of: Seq<HostSource>,
)
    requires
        list_grouped(raw, q, reads, own, pe),
        pairs_ok(own),
        last_fill_first(own),
        of.len() == own.len(),
        forall|k: int|
            0 <= k < own.len() ==> fill_home(raw.plans@[q].frame, devs, own, k, #[trigger] of[k]),
    ensures
        last_fill_first(pe) && readback_count(pe, pe.len() as int) == readback_count(
            own,
            own.len() as int,
        ),
        forall|k: int|
            0 <= k < pe.len() ==> fill_home(raw.plans@[q].frame, devs, pe, k, #[trigger] of[k]),
{
    reveal(list_grouped);
    reveal(last_fill_first);
    lemma_backs_same(own, pe, own.len() as int);
    assert forall|k: int, j: int|
        #![trigger pe[k], pe[j]]
        0 <= k < pe.len() && (pe[k].doing matches PlanDoing::Host { feeds, .. } && k < j < feeds
            < pe.len()) implies !moves_top(pe, j, pe[k].doing->Host_feeds as int) by {
        assert(own[k] == pe[k]);
        lemma_fill_fed(own, k);
        let up = pe[k].doing->Host_feeds as int;
        assert(own[up] == pe[up]);
        assert(!moves_top(own, j, up));
        if !(own[j].doing is Launch) {
            assert(own[j] == pe[j]);
            if own[j].doing is Host {
                lemma_fill_fed(own, j);
                assert(own[own[j].doing->Host_feeds as int] == pe[own[j].doing->Host_feeds as int]);
            }
        }
    }
    assert forall|k: int| 0 <= k < pe.len() implies fill_home(
        raw.plans@[q].frame,
        devs,
        pe,
        k,
        #[trigger] of[k],
    ) by {
        assert(fill_home(raw.plans@[q].frame, devs, own, k, of[k]));
        if pe[k].doing is Host {
            assert(own[k] == pe[k]);
            lemma_fill_fed(own, k);
            assert(own[own[k].doing->Host_feeds as int] == pe[own[k].doing->Host_feeds as int]);
        }
    }
}

/// What was checked for a plan's list still holds while every handle keeps its device and its home
/// host. Memory that is allocated and graphs that are captured after the check do not
/// matter.
pub(super) proof fn lemma_lists_stay<B: Backend, U>(
    f: FrameData,
    po: PlanOpened<U>,
    devs: (Seq<B>, Seq<B>),
    units: Seq<U>,
    from: PlanSources,
    host: int,
)
    requires
        lists_ready(f, po, devs.0, units, from, host),
        devs.1.len() == devs.0.len(),
        forall|x: int|
            #![trigger devs.0[x]]
            #![trigger devs.1[x]]
            0 <= x < devs.0.len() ==> devs.1[x].view().device == devs.0[x].view().device
                && devs.1[x].view().host == devs.0[x].view().host,
    ensures
        lists_ready(f, po, devs.1, units, from, host),
{
    reveal(lists_ready);
    let pe = po.spec_events().events@;
    assert forall|k: int| 0 <= k < pe.len() implies fill_home(
        f,
        devs.1,
        pe,
        k,
        #[trigger] from.of@[k],
    ) by {
        assert(fill_home(f, devs.0, pe, k, from.of@[k]));
    }
}

// ---------------------------------------------------------------- What startup worked out of every
// plan
/// What startup computed for plan `q` is right: the slots that its records take (`takes_right`),
/// which are all that its copies need (`takes_asked`); the order and the hosts of its list
/// (`lists_ready`); and where its records' client leaves are read (each kept place belongs to a
/// client leaf, as `leaf_places` finds it). `at`: the handles, the session's units and the map of
/// rows.
#[verifier::opaque]
pub open(super) spec fn plan_ready<B: Backend, U>(
    raw: DeploymentData,
    opened: OpenedPlans<U>,
    at: (Seq<B>, Seq<U>, SideIndices),
    homes: SessionAllocations,
    q: int,
    t: PlanTakes,
) -> bool {
    &&& takes_right(
        (raw, q),
        homes.at_open(),
        homes.allocation_ranges_of_plans()@[q],
        at.2,
        t.takes@,
    ) && takes_asked((raw, q), t.takes@)
    &&& lists_ready(
        raw.plans@[q].frame,
        opened.spec_plans()[q],
        at.0,
        at.1,
        t.read_sources,
        t.host as int,
    )
    &&& forall|i: int|
        0 <= i < t.leaves@.len() ==> #[trigger] leaf_reads_at(
            raw.plans@[q].entry@,
            opened.spec_plans()[q].spec_plan_entry_facts().kinds(),
            t.leaves@[i].1 as int,
            t.leaves@[i].0,
        )
}

/// **What startup computed for every plan is right** (`plan_ready`). No call changes it.
#[verifier::opaque]
pub open(super) spec fn plans_ready<B: Backend, U>(
    raw: DeploymentData,
    opened: OpenedPlans<U>,
    at: (Seq<B>, Seq<U>, SideIndices),
    homes: SessionAllocations,
    takes: Seq<PlanTakes>,
) -> bool {
    &&& takes.len() == raw.plans@.len()
    &&& forall|q: int|
        0 <= q < takes.len() ==> plan_ready(raw, opened, at, homes, q, #[trigger] takes[q])
}

/// The same for a path's view, and the plans' runs have the capture's buffers at their homes.
// verus-lint: allow(no-new-open-spec): one call
pub open(super) spec fn ready_for<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    takes: Seq<PlanTakes>,
) -> bool {
    plans_ready(
        p.opened.1.raw,
        p.opened.0,
        (p.sides.devices(), p.host.1, p.side_indices),
        p.homes,
        takes,
    ) && runs_home(p.opened.1.raw, p.homes, p.replays)
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// **What the path keeps of every plan is right** (`plans_ready`): `open` checks it, and every
    /// call keeps it.
    // verus-lint: allow(no-new-open-spec): one call
    pub open(super) spec fn ready(&self) -> bool {
        ready_for(self.view(), self.takes@) && sides_right(
            self.view().opened,
            self.view().writers,
            self.covered,
        ) && sides_tied::<L::Ops, R>(self.startup.step_rule(), fixed_of(self.covered.sides@))
            && host_cache_table_right(self.host_cache_slots.by_gpu@, self.view())
    }
}

/// `plan_ready` for one plan.
pub(super) proof fn lemma_plan_ready<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    takes: Seq<PlanTakes>,
    q: int,
)
    requires
        ready_for(p, takes),
        0 <= q < p.opened.1.raw.plans@.len(),
    ensures
        q < takes.len(),
        plan_ready(
            p.opened.1.raw,
            p.opened.0,
            (p.sides.devices(), p.host.1, p.side_indices),
            p.homes,
            q,
            takes[q],
        ),
        q < p.replays.len() && captured_places_on_gpus(
            p.opened.1.raw,
            q,
            p.homes.at_open(),
            p.homes.allocation_ranges_of_plans()@[q],
            p.replays[q].places@,
        ),
{
    reveal(plans_ready);
    reveal(runs_home);
}

/// **`ready_for` still holds** while the plans, the units and the rows are the same, the homes at
/// startup and the homes of the plans' allocations are unchanged, and every handle keeps its
/// identity.
proof fn lemma_ready_stays<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    takes: Seq<PlanTakes>,
)
    requires
        ready_for(p0, takes),
        p1.opened == p0.opened && p1.host == p0.host && p1.side_indices == p0.side_indices
            && p1.replays == p0.replays,
        p1.homes.at_open() == p0.homes.at_open() && p1.homes.allocation_ranges_of_plans()
            == p0.homes.allocation_ranges_of_plans(),
        p1.sides.devices().len() == p0.sides.devices().len() && forall|x: int|
            0 <= x < p0.sides.devices().len() ==> same_handle(
                (#[trigger] p0.sides.devices()[x]).view(),
                p1.sides.devices()[x].view(),
            ),
    ensures
        ready_for(p1, takes),
{
    reveal(plans_ready);
    reveal(runs_home);
    let (raw, opened) = (p0.opened.1.raw, p0.opened.0);
    let (at0, at1) = (
        (p0.sides.devices(), p0.host.1, p0.side_indices),
        (p1.sides.devices(), p1.host.1, p1.side_indices),
    );
    assert forall|x: int|
        #![trigger at0.0[x]]
        #![trigger at1.0[x]]
        0 <= x < at0.0.len() implies at1.0[x].view().device == at0.0[x].view().device
        && at1.0[x].view().host == at0.0[x].view().host by {
        assert(same_handle(p0.sides.devices()[x].view(), p1.sides.devices()[x].view()));
        reveal(same_handle);
    }
    assert forall|q: int| 0 <= q < takes.len() implies plan_ready(
        raw,
        opened,
        at1,
        p1.homes,
        q,
        #[trigger] takes[q],
    ) by {
        assert(plan_ready(raw, opened, at0, p0.homes, q, takes[q]));
        reveal(plan_ready);
        lemma_lists_stay(
            raw.plans@[q].frame,
            opened.spec_plans()[q],
            (at0.0, at1.0),
            at0.1,
            takes[q].read_sources,
            takes[q].host as int,
        );
    }
}

/// After any call of the path.
pub(super) proof fn lemma_ready_later<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    takes: Seq<PlanTakes>,
)
    requires
        ready_for(p0, takes),
        path_later(p0, p1),
    ensures
        ready_for(p1, takes),
{
    reveal(path_later);
    lemma_grew_facts(p0.sides, p1.sides);
    lemma_ready_stays(p0, p1, takes);
}

/// After one record, whether it was submitted whole, submitted in part or refused.
pub(super) proof fn lemma_ready_sent<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: Option<SubmittedInvocationStep<B, K>>,
    takes: Seq<PlanTakes>,
)
    requires
        ready_for(p0, takes),
        sent_one(p0, p1, d, w),
    ensures
        ready_for(p1, takes) && p1.opened == p0.opened && p1.writers == p0.writers,
{
    reveal(sent_one);
    reveal(names_give);
    reveal(names_grew);
    match w {
        Some(w) => {
            reveal(submitted_record_applied);
            reveal(runner_said);
            lemma_grew_facts(p0.sides, p1.sides);
        },
        None => {
            reveal(refused);
            reveal(names_moved);
            reveal(same_handle);
        },
    }
    lemma_ready_stays(p0, p1, takes);
}

// ---------------------------------------------------------------- Whether the captured list goes
// out
/// If `places` names buffer `b`, one of its entries is for `b`, with the address that `base_of`
/// finds.
pub(super) proof fn lemma_place_listed(places: Seq<(u64, u64, u64)>, b: nat) -> (i: int)
    requires
        base_of(places, b) is Some,
    ensures
        0 <= i < places.len() && places[i].0 == b && base_of(places, b) == Some(
            coral_spec::execution::memory::Addr {
                device: DeviceId(places[i].1 as nat),
                offset: places[i].2 as int,
            },
        ),
    decreases places.len(),
{
    if places.last().0 == b {
        places.len() - 1
    } else {
        let i = lemma_place_listed(places.drop_last(), b);
        assert(places.drop_last()[i] == places[i]);
        i
    }
}

/// A record of a plan with `runs` is submitted with the plan's slices: the plan has some, and the
/// record keeps the places of the capture.
// verus-lint: allow(no-new-open-spec): one condition, which the choice and the list that it picks share
pub open(super) spec fn goes_whole(runs: PlanRuns, frame: InvocationFrame) -> bool {
    runs.slices@.len() > 0 && places_kept(runs.places@, frame.bases@)
}

/// **Whether the record is submitted as the list whose launches are captured**: exactly if the plan
/// has slices, since every record keeps their places (`frozen::lemma_always_whole`). A launch of
/// that list in no slice is submitted by itself.
pub(super) fn replays(runs: &PlanRuns, frame: Ghost<InvocationFrame>) -> (r: bool)
    requires
        places_kept(runs.places@, frame@.bases@),
    ensures
        r == goes_whole(*runs, frame@),
{
    !runs.slices.is_empty()
}

// ---------------------------------------------------------------- The bytes given
/// All bytes given as entry `g`, as one part of a block that consists of those bytes.
// verus-lint: allow(no-new-open-spec): one constructor
pub open(super) spec fn whole_part(g: (u64, LiveHostSlice)) -> InboxPart {
    InboxPart { buffer: BufferIx(g.0), start: 0, end: g.1@.len() as usize }
}

/// For each entry, some host unit of the list reads all of the bytes given.
#[verifier::opaque]
pub open(super) spec fn all_taken(
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    named: Seq<(u64, LiveHostSlice)>,
) -> bool {
    forall|n: int|
        0 <= n < named.len() ==> (#[trigger] named[n]).1@.len() <= usize::MAX && part_taken(
            frame,
            ws,
            whole_part(named[n]),
            named[n].1@,
        )
}

/// Whether some host unit reads each entry of `named` whole. It compares an address and a length,
/// and no bytes.
fn check_given_bytes_read(
    of: &[HostSource],
    ws: &WorkList,
    frame: &InvocationFrame,
    named: &[(u64, LiveHostSlice<'_>)],
    at: Ghost<Seq<RunAt>>,
) -> (r: bool)
    requires
        holds_unsliced_events(*ws, at@),
        hosts_given(of@, named@, *frame, ws@),
        named_once(named@),
    ensures
        r ==> all_taken(*frame, ws@, named@),
{
    let mut n: usize = 0;
    while n < named.len()
        invariant
            n <= named@.len() && holds_unsliced_events(*ws, at@),
            hosts_given(of@, named@, *frame, ws@),
            named_once(named@),
            forall|m: int|
                0 <= m < n ==> (#[trigger] named@[m]).1@.len() <= usize::MAX && part_taken(
                    *frame,
                    ws@,
                    whole_part(named@[m]),
                    named@[m].1@,
                ),
        decreases named@.len() - n,
    {
        let bytes = named[n].1.bytes();
        let p = InboxPart { buffer: BufferIx(named[n].0), start: 0, end: bytes.len() };
        let sent = Ghost(HostInputs { given: named@, block: named@[n as int].1@ });
        proof {
            reveal(gives_part);
            reveal(first_given);
            reveal(named_once);
            assert forall|j: int| 0 <= j < n implies (#[trigger] named@[j]).0
                != named@[n as int].0 by {}
            assert(first_given(named@, p.buffer.0, n as int));
            assert(named@[n as int].1@ =~= sent@.block.subrange(p.start as int, p.end as int));
        }
        if !check_part_taken(of, ws, frame, &p, sent, at) {
            return false;
        }
        assert(p == whole_part(named@[n as int]));
        n += 1;
    }
    proof {
        reveal(all_taken);
    }
    true
}

/// So a host unit reads each of the block's parts whole. Each part is the first entry given for its
/// buffer.
proof fn lemma_block_taken(
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    named: Seq<(u64, LiveHostSlice)>,
    parts: Seq<InboxPart>,
    block: Seq<u8>,
)
    requires
        all_taken(frame, ws, named),
        gives_block(named, parts, block),
    ensures
        inbox_given(frame, ws, parts, block),
{
    reveal(all_taken);
    reveal(gives_block);
    reveal(inbox_given);
    assert forall|x: int| 0 <= x < parts.len() implies part_taken(
        frame,
        ws,
        #[trigger] parts[x],
        block,
    ) by {
        let p = parts[x];
        assert(gives_part(named, p, block));
        reveal(gives_part);
        reveal(first_given);
        reveal(part_taken);
        reveal(part_item);
        let n = choose|n: int| #[trigger]
            first_given(named, p.buffer.0, n) && named[n].1@ == block.subrange(
                p.start as int,
                p.end as int,
            );
        let g = named[n];
        assert(part_taken(frame, ws, whole_part(g), g.1@));
        let i = choose|i: int| #[trigger] part_item(frame, ws, whole_part(g), g.1@, i);
        assert(g.1@.subrange(0, g.1@.len() as int) =~= g.1@);
        assert(part_item(frame, ws, p, block, i));
    }
}

/// So does a host unit for each weight that the load was given.
proof fn lemma_weights_taken(
    load: LoadedWeights,
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    named: Seq<(u64, LiveHostSlice)>,
)
    requires
        all_taken(frame, ws, named),
    ensures
        weights_taken(load, named, frame, ws),
{
    reveal(all_taken);
    reveal(weights_taken);
    reveal(whole_taken);
    assert forall|n: int| 0 <= n < named.len() implies whole_taken(
        frame,
        ws,
        #[trigger] named[n],
    ) by {
        let p = whole_part(named[n]);
        assert(p.buffer.0 == named[n].0 && p.start == 0 && p.end == named[n].1@.len() && part_taken(
            frame,
            ws,
            p,
            named[n].1@,
        ));
    }
}

// ---------------------------------------------------------------- What the list gives
/// What a record's list was built from, and the path for which it is.
pub ghost struct WorksOf<'g, 'a, B: Backend, K: HostKernel<B>> {
    /// The path before the record.
    pub p: PathView<B, K>,
    /// The deployment.
    pub d: Deployment,
    /// What was asked.
    pub a: GhostInvocationRequest,
    /// The parts of the list: the plan's own, or the captured one.
    pub x: InvocationParts<'g, 'a>,
    /// The final frame.
    pub frame: InvocationFrame,
    /// The opened host that the plan's units run on.
    pub host: int,
}

impl<'g, 'a, B: Backend, K: HostKernel<B>> WorksOf<'g, 'a, B, K> {
    /// The plan as it opened.
    spec fn po(self) -> PlanOpened<K::Unit> {
        self.p.opened.0.spec_plans()[self.a.plan]
    }

    /// The list as the runner's `list_made` reads it.
    spec fn made(self) -> WorkListInputs<B> {
        WorkListInputs {
            d: *self.x.deployment,
            q: self.x.plan as int,
            reads: self.po().spec_plan_host_reads(),
            pe: self.x.events.events@,
            s: self.p.sides,
            n: self.p.host.1.len(),
            at: (self.frame, self.p.side_indices),
        }
    }

    /// The list as `built.rs` reads it, in `r`, a run that has the record.
    spec fn from(self, r: Run) -> BuiltFrom<'g, 'a, B, K> {
        BuiltFrom {
            r,
            invocation: self.p.next,
            sides: self.p.sides,
            kern: self.p.host.0,
            host_units: self.p.host.1,
            plan_host_units: self.po().spec_host_units()[self.host],
            parts: self.x,
            frame_and_log_owners: (self.frame, self.p.side_indices),
            exit_reads: self.po().spec_plan_host_reads(),
        }
    }
}

/// **What holds for either list from which a record is built**: it has the plan's events with their
/// launches kept, and satisfies what startup checked for the plan's own list.
#[verifier::opaque]
spec fn works_from<B: Backend, K: HostKernel<B>>(c: WorksOf<B, K>) -> bool {
    let (raw, pe) = (*c.x.deployment, c.x.events.events@);
    &&& path_state(c.p, c.d) && c.p.opened.1.raw == raw && 0 <= c.a.plan < raw.plans@.len()
        && c.x.plan == c.a.plan && c.x.copies == (c.po().spec_plan_invocation_kind() is Copies)
    &&& frame_fits(c.d, c.a.plan, c.frame)
    &&& events_match(raw, c.a.plan, c.po().spec_plan_host_reads(), pe) && pairs_ok(pe)
        && one_fill_owner(pe) && (c.x.copies ==> copies_alone(pe))
    &&& launches_kept(raw, c.a.plan, pe, c.x.launches@)
    &&& c.x.read_sources.of@.len() == pe.len() && last_fill_first(pe)
        && readback_count_matches_plan(c.po(), readback_count(pe, pe.len() as int))
    &&& forall|k: int|
        0 <= k < pe.len() ==> fill_home(
            raw.plans@[c.a.plan].frame,
            c.p.sides.devices(),
            pe,
            k,
            #[trigger] c.x.read_sources.of@[k],
        )
    &&& 0 <= c.host < c.po().spec_host_units().len() && c.po().spec_host_units()[c.host].listed_in(
        c.p.host.1,
    )
    &&& forall|n: int|
        0 <= n < c.x.host_buffer_bytes@.len() ==> (#[trigger] c.x.host_buffer_bytes@[n]).1.sid()
            == c.p.sides.sid()
}

// ---------------------------------------------------------------- How the list goes out
/// `ws` is plan `q`'s own list, event by event.
#[verifier::opaque]
pub open(super) spec fn list_is_plans_own<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: int,
    ws: Seq<EventWork>,
) -> bool {
    let own = p.opened.0.spec_plans()[q].spec_events().events@;
    &&& ws.len() == own.len()
    &&& forall|i: int|
        0 <= i < ws.len() ==> item_of(
            p.opened.1.raw,
            q,
            p.sides.devices(),
            own[i],
            #[trigger] ws[i],
        )
}

/// `ws` is plan `q`'s list with each GPU's launches together, event by event.
#[verifier::opaque]
pub open(super) spec fn list_is_plans_grouped<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: int,
    ws: Seq<EventWork>,
) -> bool {
    let pe = p.replays[q].events.events@;
    &&& ws.len() == pe.len()
    &&& forall|i: int|
        0 <= i < ws.len() ==> item_of(p.opened.1.raw, q, p.sides.devices(), pe[i], #[trigger] ws[i])
}

/// **The list may be submitted with the slices `at`**: either there is none and the list is the
/// plan's own, or they are all the slices of the plan and the list is the grouped one, which may be
/// submitted in them. So no slice is left out, and no collective of the grouped list is submitted
/// by itself.
#[verifier::opaque]
pub open(super) spec fn list_may_go<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: int,
    ws: Seq<EventWork>,
    at: Seq<RunAt>,
) -> bool {
    ||| at.len() == 0 && list_is_plans_own(p, q, ws)
    ||| {
        &&& at == p.replays[q].slices@ && list_is_plans_grouped(p, q, ws) && pieces_in(
            p.opened.1.raw,
            q,
            p.replays[q].events.events@,
            at,
        )
        &&& p.replays[q].loose || slices_cover(ws, at)
    }
}

/// Each slice of `at` is one of `of`. This does not say that none is missing.
#[verifier::opaque]
pub open(super) spec fn slices_are_among(at: Seq<RunAt>, of: Seq<RunAt>) -> bool {
    forall|n: int| 0 <= n < at.len() ==> of.contains(#[trigger] at[n])
}

/// The last slices of `of` are among the slices of `of`.
pub(super) proof fn lemma_last_slices(at: Seq<RunAt>, of: Seq<RunAt>)
    requires
        at.len() <= of.len(),
        at == of.subrange(of.len() - at.len(), of.len() as int),
    ensures
        slices_are_among(at, of),
{
    reveal(slices_are_among);
    assert forall|n: int| 0 <= n < at.len() implies of.contains(#[trigger] at[n]) by {
        assert(of[of.len() - at.len() + n] == at[n]);
    }
}

/// **How the record `rec`, a frame and a list of plan `q`, is submitted.** With `whole`: in the
/// pieces that the plan's slices make, each of which fits. Otherwise: as the plan's own list,
/// launch by launch, if the plan's records may be submitted so.
#[verifier::opaque]
pub open(super) spec fn list_goes<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: int,
    rec: (InvocationFrame, Seq<EventWork>),
    whole: bool,
) -> bool {
    &&& 0 <= q < p.replays.len() && whole == goes_whole(p.replays[q], rec.0) && (whole
        || p.replays[q].loose)
    &&& if whole {
        &&& list_is_plans_grouped(p, q, rec.1) && pieces_in(
            p.opened.1.raw,
            q,
            p.replays[q].events.events@,
            p.replays[q].slices@,
        )
        &&& p.replays[q].loose || slices_cover(rec.1, p.replays[q].slices@)
        &&& forall|runs: ReplaySlices<B>|
            slices_are_among(runs.at@, p.replays[q].slices@) && *runs.graphs == p.graphs
                ==> #[trigger] runs_fit(p.sides, (p.next, rec.0, rec.1), runs)
    } else {
        list_is_plans_own(p, q, rec.1)
    }
}

/// `list_goes` for the list from which a record was built.
proof fn lemma_list_goes<B: Backend, K: HostKernel<B>>(
    c: WorksOf<B, K>,
    ws: Seq<EventWork>,
    whole: bool,
)
    requires
        works_from(c),
        list_made(c.made(), ws),
        whole == goes_whole(c.p.replays[c.a.plan], c.frame) && (whole
            || c.p.replays[c.a.plan].loose),
        if whole {
            *c.x.events == c.p.replays[c.a.plan].events
        } else {
            *c.x.events == c.po().spec_events()
        },
    ensures
        list_goes(c.p, c.a.plan, (c.frame, ws), whole),
{
    let q = c.a.plan;
    assert(path_state(c.p, c.d) && *c.x.deployment == c.p.opened.1.raw && 0 <= q
        < c.x.deployment.plans@.len()) by {
        reveal(works_from);
    }
    lemma_state_lists(c.p, c.d, q);
    if whole {
        lemma_works_replay(c, ws);
    } else {
        assert(list_is_plans_own(c.p, q, ws)) by {
            reveal(list_is_plans_own);
            reveal(list_made);
            assert forall|i: int| 0 <= i < ws.len() implies item_of(
                *c.x.deployment,
                q,
                c.p.sides.devices(),
                c.x.events.events@[i],
                #[trigger] ws[i],
            ) by {
                lemma_item_row(c, ws, i);
            }
        }
    }
    reveal(list_goes);
}

/// **What the runner requires of the slices** follows from `list_goes`: with `whole` each is one of
/// the plan's, otherwise there is none. That none is missing is `lemma_all_go`.
pub(super) proof fn lemma_runs_go<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: int,
    rec: (InvocationFrame, Seq<EventWork>),
    whole: bool,
    runs: ReplaySlices<B>,
)
    requires
        list_goes(p, q, rec, whole),
        *runs.graphs == p.graphs,
        if whole {
            slices_are_among(runs.at@, p.replays[q].slices@)
        } else {
            runs.at@.len() == 0
        },
    ensures
        runs_fit(p.sides, (p.next, rec.0, rec.1), runs),
{
    reveal(list_goes);
    if !whole {
        reveal(runs_fit);
    }
}

/// **The grouped list may be submitted with all of the plan's slices**, and the plan's own list
/// with none.
pub(super) proof fn lemma_all_go<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: int,
    rec: (InvocationFrame, Seq<EventWork>),
    whole: bool,
)
    requires
        list_goes(p, q, rec, whole),
    ensures
        list_may_go(
            p,
            q,
            rec.1,
            if whole {
                p.replays[q].slices@
            } else {
                Seq::empty()
            },
        ),
{
    reveal(list_goes);
    reveal(list_may_go);
}

/// **What the runner says about the slices that it was given, as a statement about the record**
/// (`record_replayed`): it was given all of the plan's, if the record kept the places and the plan
/// has any.
pub(super) proof fn lemma_record_replayed_as_given<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: int,
    x: InvocationSubmission,
    whole: bool,
    sides: Sides<B>,
)
    requires
        list_goes(p, q, (x.frame, x.ws), whole),
        replays_sent(sides, x.placed, slices_sent(p.replays[q], whole)) && slices_within(
            slices_sent(p.replays[q], whole),
            x.placed.len() as int,
        ),
    ensures
        record_replayed(sides, x, p.replays[q]),
{
    reveal(list_goes);
    reveal(record_replayed);
    if !whole && places_kept(p.replays[q].places@, x.frame.bases@) {
        assert(p.replays[q].slices@ =~= Seq::empty());
    }
}

// ---------------------------------------------------------------- The work list
/// **The entries of the slices with which the record is submitted may be left out of its list.**
proof fn lemma_may_skip<B: Backend, K: HostKernel<B>>(c: WorksOf<B, K>, whole: bool)
    requires
        works_from(c),
        whole ==> *c.x.events == c.p.replays[c.a.plan].events,
    ensures
        may_skip(c.x, c.p.side_indices, slices_sent(c.p.replays[c.a.plan], whole)),
{
    let (pe, at, devs) = (
        c.x.events.events@,
        slices_sent(c.p.replays[c.a.plan], whole),
        c.p.sides.devices(),
    );
    reveal(may_skip);
    if whole && at.len() > 0 {
        assert(path_state(c.p, c.d) && c.p.opened.1.raw == *c.x.deployment && 0 <= c.a.plan
            < c.x.deployment.plans@.len()) by {
            reveal(works_from);
        }
        lemma_state_lists(c.p, c.d, c.a.plan);
        reveal(slices_launch);
        assert forall|n: int, i: int| 0 <= n < at.len() && at[n].lo <= i < at[n].hi implies (
        #[trigger] pe[i]).doing is Launch && c.x.read_sources.of@[i] is Nothing && maps_owner(
            c.p.side_indices,
            pe[i].owner,
            LogOwner::Device((#[trigger] at[n]).dev),
        ) by {
            assert(pe[i].doing is Launch && pe[i].owner is Device
                && devs[at[n].dev as int].view().device == DeviceId(
                owner_device_id(pe[i].owner) as nat,
            ));
            assert(fill_home(
                c.x.deployment.plans@[c.a.plan].frame,
                devs,
                pe,
                i,
                c.x.read_sources.of@[i],
            )) by {
                reveal(works_from);
            }
            lemma_event_parts(*c.x.deployment, c.a.plan, 0, 0, pe[i].owner);
            reveal(maps_owner);
            reveal(side_indices::indices_right);
            reveal(side_indices::ids_mapped);
            assert(side_indices::device_ids(c.p.sides)[at[n].dev as int] == owner_device_id(
                pe[i].owner,
            ));
        }
    }
}

/// The slices with which a record of the plan `runs` is submitted: all of them, or none (`whole`,
/// from `replays`). The builder leaves out their entries, and the runner is given them. Both use
/// this one choice.
pub(super) fn slices_of_record(runs: &PlanRuns, whole: bool) -> (r: &[RunAt])
    ensures
        r@ == slices_sent(*runs, whole),
{
    if whole {
        runs.slices.as_slice()
    } else {
        &[]
    }
}

/// `slices_of_record` as a specification, with the same planted case.
// verus-lint: allow(no-new-open-spec): one choice, that the builder and the runner share
pub open(super) spec fn slices_sent(runs: PlanRuns, whole: bool) -> Seq<RunAt> {
    let all = runs.slices@;
    if whole {
        all
    } else {
        Seq::empty()
    }
}

/// **The record's work list at its final frame**: the plan's own, or the captured one if it is
/// submitted with the plan's slices (`whole`, from `replays`). `plan`: the opened plan, how it
/// replays, and what startup computed for it (`lists_ready`). `None`: an event has no work at this
/// frame, or no host unit reads some of the given bytes whole.
pub(super) fn build_work_list<'x, B: Backend, K: HostKernel<B>>(
    from: WorkListSources<'x, '_, B, K>,
    plan: PlanParts<'_, K::Unit>,
    a: &InvocationRequest<'x>,
    named: &[(u64, LiveHostSlice<'x>)],
    frame: &InvocationFrame,
    whole: bool,
    p: Ghost<(PathView<B, K>, Deployment)>,
) -> (r: Option<WorkList<'x>>)
    requires
        path_state(p@.0, p@.1) && frame_fits(p@.1, a.plan as int, *frame),
        p@.0.opened.1.raw == *from.0 && a.plan < from.0.plans@.len(),
        p@.0.host == (*from.1.0, from.1.1@) && p@.0.side_indices == *from.2,
        *plan.0 == p@.0.opened.0.spec_plans()[a.plan as int] && *plan.1
            == p@.0.replays[a.plan as int],
        lists_ready(
            from.0.plans@[a.plan as int].frame,
            *plan.0,
            p@.0.sides.devices(),
            from.1.1@,
            plan.2.read_sources,
            plan.2.host as int,
        ),
        named_of(named@, p@.0.names.sid()),
        whole == goes_whole(*plan.1, *frame) && (whole || plan.1.loose),
        bases_in_order(from.0.plans@[a.plan as int].frame, *frame),
    ensures
        r matches Some(ws) ==> {
            &&& works_give(p@.0, p@.1, a.asked(), named@, *frame, ws@)
            &&& ws@.len() > 0 && events_in_order(p@.0.next, ws@) && works_fit(
                ws@,
                from.1.1@.len(),
                p@.0.sides,
            )
            &&& hosts_bind(*from.1.0, from.1.1@, ws@, frame_args(*frame))
            &&& list_goes(p@.0, a.plan as int, (*frame, ws@), whole)
            &&& holds_unsliced_events(ws, slices_sent(*plan.1, whole))
        },
{
    let (d, host, side_indices) = from;
    let of = &plan.2.read_sources;
    let (events, launches) = if whole {
        (&plan.1.events, plan.1.launches.as_slice())
    } else {
        (plan.0.events(), plan.0.launches())
    };
    let x = InvocationParts {
        deployment: d,
        plan: a.plan,
        events,
        launches,
        read_sources: of,
        host_buffer_bytes: named,
        copies: matches!(plan.0.plan_invocation_kind(), InvocationKind::Copies),
    };
    let ghost c = WorksOf {
        p: p@.0,
        d: p@.1,
        a: a.asked(),
        x,
        frame: *frame,
        host: plan.2.host as int,
    };
    proof {
        lemma_state_lists(p@.0, p@.1, a.plan as int);
        reveal(named_of);
        lemma_works_from(c, whole);
        lemma_may_skip(c, whole);
        reveal(works_from);
        assert(bases_indexed(frame.bases@)) by {
            reveal(bases_in_order);
            reveal(bases_indexed);
        }
    }
    let skip = slices_of_record(plan.1, whole);
    let ws = match record_works::record_works::<B, K>(
        host,
        plan.0.host_units_on(plan.2.host),
        &x,
        (frame, side_indices),
        skip,
    ) {
        Ok(ws) => ws,
        Err(_) => return None,
    };
    proof {
        lemma_hosts_given::<B, K>(
            (*host.0, host.1@),
            c.po().spec_host_units()[c.host],
            x,
            (*frame, *side_indices),
            ws@,
        );
    }
    proof {
        lemma_rest_len(ws, skip@);
    }
    if ws.is_empty() || !check_given_bytes_read(of.of.as_slice(), &ws, frame, named, Ghost(skip@)) {
        return None;
    }
    proof {
        lemma_works_planned(c, ws@);
        lemma_works_go(c, ws@);
        lemma_works_made(c, ws@);
        assert(works_give(p@.0, p@.1, a.asked(), named@, *frame, ws@)) by {
            let b = a.asked().block;
            if gives_block(named@, b.0, b.1) {
                lemma_block_taken(*frame, ws@, named@, b.0, b.1);
            }
            lemma_weights_taken(p@.0.load, *frame, ws@, named@);
            assert(hosts_given(of.of@, named@, *frame, ws@));
            if !x.copies {
                lemma_no_host_cache_slot(c, ws@);
            }
            reveal(works_give);
        }
        assert(events_in_order(p@.0.next, ws@) && works_fit(ws@, host.1@.len(), p@.0.sides));
        assert(hosts_bind(*host.0, host.1@, ws@, frame_args(*frame)));
        lemma_list_goes(c, ws@, whole);
    }
    Some(ws)
}

} // verus!
