//! **The facts of a path, in groups.** Each group reads only the fields that it needs, and none
//! speaks of an arbitrary run, so a call that leaves those fields alone keeps the group without a
//! proof. `path_state` is all groups together; `path_holds` is what follows for a run.
//!
//! A clause that reads run records speaks of one run made from the path's own logs and records
//! (`run_of`). Any two runs of one path agree on every such clause (`lemma_two_runs`). Each group
//! is opaque, and only the files of this module can reveal one.
//!
//! What holds only while no call has failed stands under `sides.live()`; the rest holds after an
//! error too. Between two runs of one update of the block tables all of it holds: every ticket is
//! in `out`, and the update is noted once its last record was submitted.
//!
//! `table_kept` holds only between two calls, and stands beside the groups in the path's invariant:
//! while a step is being submitted there is no table state.
#[cfg(verus_keep_ghost)]
use {
    crate::session::args_given::{ranges_from_open, made_given, names_logged},
    crate::session::control::inbox_given::part_taken,
    crate::session::control::planned::works_planned,
    crate::session::control::record_works::launches_kept,
    crate::session::homes::opened::{SessionAllocations, host_row},
    crate::session::homes::reserved_pages::reserved_pages_right,
    crate::session::homes::pools::{pools_den, pools_fit},
    crate::session::homes::{
        AllocationRange, allocation_bytes, allocation_ranges_disjoint, is_source, params_fit,
    },
    crate::session::host_writes::placed::{marked_ranges, unwritten_placed},
    crate::session::host_writes::{SessionPlaces, records_placed, sources_unwritten},
    crate::session::inbox_log::{NameLog, lemma_no_names, names_kept},
    crate::session::kept_args::memory_of,
    crate::session::made_homes::ranges_given_by_handles,
    crate::session::names::plan_takes::copies_plan,
    crate::session::opened_ok::{OpenCtx, opened_ok},
    crate::session::opened_plans::{OpenedPlans, PlanOpened},
    crate::session::path::host_cache_slots::host_cache_slots_valid,
    crate::session::path::graphs::records_replayed,
    crate::session::path::joins::{group_joined, joins_of},
    crate::session::path::outs::{holds_none, lemma_steps_none, steps_in_flight},
    crate::session::path::send::{GhostInvocationRequest, ask_right, joins_flying, room_for},
    crate::session::path::table_slots::{all_tables_slot_count, SlotCountInputs},
    crate::session::path::each_table::{
        lemma_rows_list, one_table, pages_tabled, plans_apart, rows_list, tables_apart, tables_each,
    },
    crate::session::path::view::{PathLists, PathTables, PathView, TableNotes, is_load_record},
    crate::session::path::{InFlightSubmission, PlanRuns},
    crate::session::pinned_ingress::{LoadedWeights, fact_given, facts_given},
    crate::session::pool_rows::pools_held,
    crate::session::producer::{
        captures_are, captures_of, given_of, lemma_captures_of, lemma_steps_shape,
        lemma_steps_written, steps_written,
    },
    crate::session::records_seen::{entry_seen, seen_upto},
    crate::session::session_run::{lemma_records_are, lemma_records_are_of, records_are},
    crate::session::weights_sourced::loads_first,
    coral_collections::ragged::Ragged,
    coral_collections::nested_lists::NestedLists,
    coral_runtime_table_checks::frame_names::frame_names,
    coral_runtime_table_checks::staged_facts::block_table::{slots_fit, words_below},
    coral_runtime_table_checks::staged_facts::device_table::{
        TableRun, holds_words, run_right, update_of,
    },
    coral_runtime_table_checks::staged_facts::record_check::InboxPart,
    coral_runtime_table_checks::staged_facts::record_group::StepTableUpdate,
    coral_runtime_table_checks::staged_facts::record_open::const_len,
    coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter,
    coral_runtime_table_checks::staged_facts::carried::table_facts::updates_keep,
    coral_runtime_table_checks::staged_facts::table_open,
    coral_runtime_table_checks::frame_names::kind::kind_stepless,
    coral_runtime_table_checks::staged_facts::table_open::{
        UpdatePlan, run_ints, table_opened, update_opened, updates_opened,
    },
    coral_runtime_runner::runner::event_work::SideIndices,
    coral_runtime_runner::host_units::PlanRead,
    coral_runtime_runner::runner::plan_events::{
        Doing as PlanDoing, PlanEvent, copy_on, event_data, events_match, no_host_buffer,
        one_fill_owner, only_host_buffer, pairs_ok, owner_device_id, unit_events,
    },
    coral_runtime_runner::runner::record::between::{
        DeviceTickets, FinishedReadback, handles_match_deployment, evidence_listed, flying_ok,
        grew, landed_ok, lemma_grew_facts, lemma_open_grew, lemma_readers_open, lemma_rests_open,
        lemma_runs_on_grew, lemma_slots_len, listed_events, readers_before, ready_for_record,
        runs_on, slots_ready_for_record, host_cache_slot_ranges,
    },
    coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission},
    coral_runtime_runner::runner::record::{
        Doing, EventWork, TrackedHostCacheSlot, LogOwner, Outbox, TransferSlots, StagingSlot,
        keeps_after, last_use, occurrence, record_start, owner_id, run_of_record,
    },
    coral_runtime_runner::runner::record::last_use::{
        entry_of, readback_is_last_use, log_owner_of, slots_apart, slot_uses_knew_earlier,
        slots_last, uses,
    },
    coral_runtime_runner::runner::record::last_use::steps::lemma_last_open,
    coral_runtime_runner::runner::record::listed::listed,
    coral_runtime_runner::runner::record::runs_at::{RunAt, slices_cover},
    coral_runtime_runner::runner::record::work_list::in_slice,
    coral_runtime_runner::runner::{plan_meet, side_indices},
    coral_runtime_runner::runner::run_order::plan_before,
    coral_runtime_runner::runner::runs::only_captured,
    coral_runtime_runner::runner::sides::replay::RunGraph,
    coral_runtime_runner::runner::sides::teardown::{graphs_listed, graphs_owned},
    coral_runtime_runner::runner::sides::{Sides, run_log},
    coral_runtime_session_tables::ids::StoreShape,
    coral_plan_analysis::args::ints_den,
    coral_plan_ir::data::{DeploymentData, FrameData},
    coral_plan_ir::ids::BufferIx,
    coral_plan_verifier::only_upload::never_written,
    coral_plan_dataflow::kept_cache_writes::{
        PagedCacheLayout, PagedCacheLayoutData, caches_listed,
    },
    coral_runtime_plugin::plugin::arena::all_apart,
    coral_runtime_plugin::plugin::backend::{
        Backend, DevRange, HostKernel, InvocationFrame, base_of, frame_args, same_handle,
    },
    coral_runtime_plugin::plugin::held::tokens,
    coral_runtime_plugin::plugin::host_sources::{
        HostAddresses, gave, names_ok, part_of, ranges_below,
    },
    coral_runtime_plugin::plugin::open::{SealedCommunicatorsView, token_right, tokens_right},
    coral_runtime_plugin::plugin::step_rule::records_extend,
    crate::session::path::ends::{ends_right, records_wait_for_finished},
    coral_runtime_submission::tokens::entry_tokens,
    coral_spec::execution::plan_verifier::{
        Deployment, args_ok, is_host, invocation_shape_ok, writes_apart,
    },
    coral_spec::model::graph::StepId,
    coral_spec::execution::memory::{Addr, BufferId, DeviceId},
    coral_spec::execution::run::written::{BodyValues, SubmittedInvocation, plans_run, written},
    coral_spec::execution::run::{RecordedGraph, Run, DeviceTrace, entry_stream},
    vstd::arithmetic::mul::{
        lemma_mul_inequality, lemma_mul_inequality_converse, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{HostWorkEntry, source_byte};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
use vstd::prelude::*;

mod controls;
pub(super) mod enough;
mod every_rank;

mod state_says;
mod graphs_kept;
mod opened_state;
mod runs_sent;
#[cfg(verus_keep_ghost)]
pub use state_says::{
    lemma_next_may_go, lemma_path, lemma_run_of, lemma_same_records, lemma_sources_above,
    lemma_state, lemma_state_pages, lemma_state_reserved_pages_right, lemma_state_rows,
    lemma_state_table, lemma_two_runs,
};
#[cfg(verus_keep_ghost)]
pub(super) use state_says::lemma_state_lists;
#[cfg(verus_keep_ghost)]
pub(crate) use state_says::lemma_may_close;
#[cfg(verus_keep_ghost)]
pub use graphs_kept::{lemma_graphs_kept, lemma_rows_kept};
#[cfg(verus_keep_ghost)]
pub(super) use graphs_kept::lemma_captures_live;
#[cfg(verus_keep_ghost)]
pub(crate) use graphs_kept::lemma_none_captured;
#[cfg(verus_keep_ghost)]
pub use opened_state::lemma_homes_open;
#[cfg(verus_keep_ghost)]
pub(super) use opened_state::lemma_slots_open;
#[cfg(verus_keep_ghost)]
pub use runs_sent::{lemma_run_given, lemma_run_inside};

verus! {

// ---------------------------------------------------------------- One run of the path
/// A run whose records are `records`, over some trace. A clause about homes reads no more of a run
/// than this.
// verus-lint: allow(no-new-open-spec): one record, which the group lemmas read
pub open(super) spec fn run_with_records(d: Deployment, records: Seq<SubmittedInvocation>) -> Run {
    let trace = arbitrary::<DeviceTrace>();
    Run { invocations: written(d, records, trace, arbitrary::<BodyValues>()), trace, ..arbitrary() }
}

/// **One run of this path**, made from its own logs, memory, captures and records.
// verus-lint: allow(no-new-open-spec): one record, which the group lemmas read
pub open(super) spec fn run_of<B: Backend>(
    d: Deployment,
    sides: Sides<B>,
    records: Seq<SubmittedInvocation>,
) -> Run {
    Run {
        sid: sides.sid(),
        logs: sides.logs(),
        given: given_of(&sides),
        captured: captures_of(&sides),
        ..run_with_records(d, records)
    }
}

// ---------------------------------------------------------------- The rows
/// The device number of each handle.
// verus-lint: allow(no-new-open-spec): one map over the handles
pub open(super) spec fn gpu_ids_of<B: Backend>(devs: Seq<B>) -> Seq<u64> {
    devs.map_values(|b: B| b.view().device.0 as u64)
}

/// The handles and the hosts are the deployment's, their memory is what `made` says, the
/// GPUs' communicators are joined, and `side_indices` maps the rows of the deployment's device
/// table to the devices of the sides.
#[verifier::opaque]
pub open(super) spec fn sides_match_deployment<B: Backend>(
    d: Deployment,
    raw: DeploymentData,
    sides: Sides<B>,
    comms: SealedCommunicatorsView<B>,
    side_indices: SideIndices,
    made: Seq<AllocationRange>,
) -> bool {
    &&& sides.inv() && runs_on(sides, d) && handles_match_deployment(sides.devices())
    &&& forall|j: int|
        0 <= j < sides.hosts().len() ==> is_host(d.devices, (#[trigger] sides.hosts()[j]).host())
    &&& side_indices::indices_right(side_indices, sides)
    &&& sides.arena().wf() && sides.arena().deployment() == d
    &&& ranges_given_by_handles(raw, sides.devices(), made)
    &&& group_joined(d, sides.devices(), comms)
}

// ---------------------------------------------------------------- The lists
/// Record `q` of the list was submitted whole: every event of it is in a log.
// verus-lint: allow(no-new-open-spec): one equation, read as stated by every step
pub open(super) spec fn sent_whole(recs: Seq<InvocationSubmission>, q: int) -> bool {
    0 <= q < recs.len() && recs[q].placed.len() == recs[q].ws.len()
}

/// A record runs the load plan exactly if it is one that loads weights.
#[verifier::opaque]
pub open(super) spec fn load_plan_only_loads(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    load: int,
) -> bool {
    forall|k: int| 0 <= k < l.len() ==> ((#[trigger] l[k]).plan == load <==> is_load_record(d, k))
}

/// **The arguments of every submitted record fit its plan**: each integer is in its range, buffers
/// of different allocations do not overlap, and neither do two buffers of one unit that writes one
/// of them. The path has to state this itself: a record that stages has a slot in place of a home,
/// so the homes of the session do not give it.
#[verifier::opaque]
pub open(super) spec fn args_fit(d: Deployment, l: Seq<SubmittedInvocation>) -> bool {
    forall|k: int|
        0 <= k < l.len() ==> args_ok(d, (#[trigger] l[k]).plan, l[k].args) && writes_apart(
            d,
            l[k].plan,
            l[k].args,
        )
}

/// `ws`, the work list of a record of plan `p`, has as many readbacks as the plan has host reads. A
/// host read is on no work list. So a record with fewer readbacks would count as seen although a
/// read never ran, and one with more would leave an outbox that nobody reads.
#[verifier::opaque]
pub open(super) spec fn read_lands<U>(o: OpenedPlans<U>, p: int, ws: Seq<EventWork>) -> bool {
    listed_events(ws, true, ws.len() as int).len() == o.spec_plans()[p].spec_plan_host_reads().len()
}

/// **The host reads of the records are those that startup listed**: each record has one readback
/// for each read of its plan. The host of each read is no GPU's own host, so no fill
/// is in its log. Each read that ran is a unit that startup listed for its record's plan.
#[verifier::opaque]
pub open(super) spec fn host_reads_right<B: Backend, U>(
    o: OpenedPlans<U>,
    sides: Sides<B>,
    lists: PathLists,
) -> bool {
    &&& forall|q: int|
        0 <= q < lists.0.len() ==> read_lands(o, lists.2[q].plan as int, (#[trigger] lists.0[q]).ws)
    &&& forall|p: int|
        0 <= p < o.spec_plans().len() ==> (#[trigger] o.spec_plans()[p]).spec_read_hosts().len()
            == o.spec_plans()[p].spec_plan_host_reads().len()
    &&& forall|p: int, x: int|
        0 <= p < o.spec_plans().len() && 0 <= x < o.spec_plans()[p].spec_read_hosts().len()
            ==> #[trigger] o.spec_plans()[p].spec_read_hosts()[x] < o.spec_hosts().len()
    &&& forall|p: int, x: int, d: int|
        #![trigger o.spec_plans()[p].spec_read_hosts()[x], sides.devices()[d]]
        0 <= p < o.spec_plans().len() && 0 <= x < o.spec_plans()[p].spec_read_hosts().len() && 0
            <= d < sides.devices().len() ==> DeviceId(
            o.spec_hosts()[o.spec_plans()[p].spec_read_hosts()[x] as int] as nat,
        ) != sides.devices()[d].view().host
    &&& forall|q: int|
        0 <= q < lists.1.len() ==> plan_meet::read_of(
            o.spec_plans()[lists.2[(
            #[trigger] lists.1[q]).at.step as int].plan as int].spec_plan_host_reads(),
            lists.1[q].at.unit as int,
        )
}

/// The lists say what is in the logs, and each record is its plan's. `next` counts a record only
/// after an Ok of `submit_record`, so every record below it was submitted whole, also after a later
/// call has failed.
#[verifier::opaque]
pub open(super) spec fn lists_right<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    host: (K, Seq<K::Unit>),
    opened: (OpenedPlans<K::Unit>, OpenCtx),
    sides: Sides<B>,
    lists: PathLists,
    next: nat,
) -> bool {
    &&& opened_ok::<B, K>(opened.0, opened.1, host.0) && opened.1.deployment == d
    &&& listed(host, sides, lists, d) && plans_run(d, lists.2)
    &&& works_planned(d, sides, host, opened.0, (lists.0, lists.2)) && args_fit(d, lists.2)
    &&& load_plan_only_loads(d, lists.2, opened.1.load_plan)
    &&& host_reads_right(opened.0, sides, lists)
    &&& next <= lists.0.len() && forall|q: int| 0 <= q < next ==> #[trigger] sent_whole(lists.0, q)
    &&& sides.live() ==> next == lists.0.len()
}

// ---------------------------------------------------------------- The slots: where they are and
// who has them
/// The ranges of a list of slots: the staging slots, the outboxes, then the host cache slots.
// verus-lint: allow(no-new-open-spec): two maps side by side
pub open(super) spec fn slot_ranges<B: Backend>(sl: TransferSlots<B>) -> Seq<DevRange> {
    sl.stage@.map_values(|x: StagingSlot<B>| B::slot(&x.slot).range) + sl.reads@.map_values(
        |x: Outbox<B>| B::slot(&x.slot).range,
    ) + host_cache_slot_ranges(sl)
}

/// The ranges of every free slot.
// verus-lint: allow(no-new-open-spec): a list built a device at a time, which the slot steps unfold
pub open(super) spec fn free_ranges<B: Backend>(sl: Seq<TransferSlots<B>>) -> Seq<DevRange>
    decreases sl.len(),
{
    if sl.len() == 0 {
        Seq::empty()
    } else {
        free_ranges(sl.drop_last()) + slot_ranges(sl.last())
    }
}

/// Entry `l` of the homes at startup is a slot's or an outbox's, on a host, so no record
/// gives it another address.
// verus-lint: allow(no-new-open-spec): one lookup and its mark
pub open(super) spec fn host_entry(
    raw: DeploymentData,
    made: Seq<AllocationRange>,
    l: int,
) -> bool {
    0 <= l < made.len() && host_row(raw, made[l].device) && !is_source(made[l])
}

/// `r` is the whole of entry `l` of the homes at startup.
// verus-lint: allow(no-new-open-spec): three equations
pub open(super) spec fn is_entry(made: Seq<AllocationRange>, r: DevRange, l: int) -> bool {
    r.device() == DeviceId(made[l].device as nat) && r.base() == made[l].first && r.len()
        == made[l].size
}

/// **Every slot is where the arena put it, and is either free or in use**: no two slots share an
/// address, and each is one whole entry of the homes at startup, on a host.
#[verifier::opaque]
pub open(super) spec fn slots_owned<B: Backend>(
    raw: DeploymentData,
    free: Seq<TransferSlots<B>>,
    busy: Seq<DevRange>,
    given: Seq<DevRange>,
    made: Seq<AllocationRange>,
) -> bool {
    let all = free_ranges(free) + busy;
    &&& all_apart(all)
    &&& forall|i: int|
        0 <= i < all.len() ==> given.contains(#[trigger] all[i]) && all[i].len() > 0 && exists|
            l: int,
        | #[trigger]
            host_entry(raw, made, l) && is_entry(made, all[i], l)
}

/// **Every slot or outbox that a listed event used is one whole entry of the homes at startup**, on
/// a host. So two used ranges are equal or do not overlap.
#[verifier::opaque]
pub open(super) spec fn slots_at_ranges(
    raw: DeploymentData,
    recs: Seq<InvocationSubmission>,
    made: Seq<AllocationRange>,
) -> bool {
    forall|at: ISet<Addr>, u: (int, int)|
        0 <= u.0 < recs.len() && #[trigger] uses(recs, at, u) ==> exists|l: int| #[trigger]
            host_entry(raw, made, l) && at == allocation_bytes(made[l])
}

// ---------------------------------------------------------------- The slots: how many
/// The length in bytes of a ticket's slot.
// verus-lint: allow(no-new-open-spec): one field
pub open(super) spec fn ticket_len<B: Backend>(t: B::Ticket) -> int {
    B::ticket_slot(&t)->Some_0.range.len() as int
}

/// How many free slots of `n` bytes are in `sl`: outboxes if `back`, else staging slots.
// verus-lint: allow(no-new-open-spec): one count, by kind
pub open(super) spec fn free_slot_count<B: Backend>(
    sl: TransferSlots<B>,
    n: int,
    back: bool,
) -> nat {
    if back {
        sl.reads@.filter(|x: Outbox<B>| B::slot(&x.slot).range.len() == n).len()
    } else {
        sl.stage@.filter(|x: StagingSlot<B>| B::slot(&x.slot).range.len() == n).len()
    }
}

/// How many slots of `n` bytes the tickets `fs` hold on device `d`: outboxes if `back`, else
/// staging slots.
#[verifier::opaque]
pub open(super) spec fn flying_slots<B: Backend>(
    fs: Seq<DeviceTickets<B>>,
    d: int,
    n: int,
    back: bool,
) -> nat
    decreases fs.len(),
{
    if fs.len() == 0 {
        0
    } else {
        let f = fs.last();
        flying_slots(fs.drop_last(), d, n, back) + if back {
            f.reads@.filter(|t: (usize, B::Ticket)| t.0 == d && ticket_len::<B>(t.1) == n).len()
        } else {
            f.uploads@.filter(|t: (usize, B::Ticket)| t.0 == d && ticket_len::<B>(t.1) == n).len()
        }
    }
}

/// How many the submissions `out` hold, not counting one that loads weights.
#[verifier::opaque]
pub open(super) spec fn out_slots<B: Backend>(
    d: Deployment,
    out: Seq<InFlightSubmission<B>>,
    x: int,
    n: int,
    back: bool,
) -> nat
    decreases out.len(),
{
    if out.len() == 0 {
        0
    } else {
        let here = if is_load_record(d, out.last().last as int) {
            0
        } else {
            flying_slots(out.last().tickets_by_record@, x, n, back)
        };
        out_slots(d, out.drop_last(), x, n, back) + here
    }
}

/// How many outboxes of `n` bytes of device `d` wait to be read.
// verus-lint: allow(no-new-open-spec): one count
pub open(super) spec fn landed_slots<B: Backend>(
    landed: Seq<((nat, int), FinishedReadback<B>)>,
    d: int,
    n: int,
) -> nat {
    landed.filter(
        |x: ((nat, int), FinishedReadback<B>)| x.1.dev == d && B::slot(&x.1.slot).range.len() == n,
    ).len()
}

/// Event `j` of unit `u` of plan `q` copies between device `x` and the host buffer `b`: to the host
/// if `back`, else from it.
// verus-lint: allow(no-new-open-spec): the runner's own words for a copy, side by side
pub open(super) spec fn copies_slot(
    raw: DeploymentData,
    q: int,
    x: u64,
    b: int,
    back: bool,
    u: int,
    j: int,
) -> bool {
    let (e, f) = (event_data(raw, q, u, j), raw.plans@[q].frame);
    let (host, dev) = if back {
        (e.writes@, e.reads@)
    } else {
        (e.reads@, e.writes@)
    };
    &&& 0 <= u < raw.plans@[q].units@.len() && 0 <= j < unit_events(raw, q, u)
    &&& copy_on(raw, e, x) && only_host_buffer(raw, f, host, b as u64) && no_host_buffer(
        raw,
        f,
        dev,
    )
}

/// Host buffer `b` of plan `q` is `n` bytes long, and a slot or an outbox of device `x`.
#[verifier::opaque]
pub open(super) spec fn takes_slot(
    raw: DeploymentData,
    q: int,
    x: u64,
    n: int,
    back: bool,
    b: int,
) -> bool {
    const_len(raw.plans@[q].frame, b, n) && exists|u: int, j: int| #[trigger]
        copies_slot(raw, q, x, b, back, u, j)
}

/// How many slots of `n` bytes one record of plan `q` takes on device `x`.
// verus-lint: allow(no-new-open-spec): one count
pub open(super) spec fn plan_slot_count(
    raw: DeploymentData,
    q: int,
    x: u64,
    n: int,
    back: bool,
) -> nat {
    Seq::new(raw.plans@[q].frame.buffers@.len(), |b: int| b).filter(
        |b: int| takes_slot(raw, q, x, n, back, b),
    ).len()
}

/// How many slots of `n` bytes a submission whose token record is of plan `q` may take on device
/// `x`. `of`: the plans, the load plan's number, and the shapes of the block tables.
#[verifier::opaque]
pub open(super) spec fn max_submission_slots(
    of: SlotCountInputs,
    q: int,
    x: u64,
    n: int,
    back: bool,
) -> nat {
    // A copy takes the host cache slots that its caller names, and none of the slots counted here.
    let own = if copies_plan(of.0, q) {
        0
    } else {
        plan_slot_count(of.0, q, x, n, back)
    };
    if back {
        own
    } else {
        all_tables_slot_count(of.2, n) + own
    }
}

/// Plan `q` is one that a step may run, and the tickets `fs` hold no more slots than a submission
/// whose token record is of `q` may take.
#[verifier::opaque]
pub open(super) spec fn flying_within<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    fs: Seq<DeviceTickets<B>>,
    q: int,
) -> bool {
    &&& 0 <= q < of.0.plans@.len() && q != of.1
    &&& forall|d: int, n: int, back: bool|
        0 <= d < devs.len() ==> #[trigger] flying_slots(fs, d, n, back) <= max_submission_slots(
            of,
            q,
            devs[d].view().device.0 as u64,
            n,
            back,
        )
}

/// `flying_within` for the outboxes that wait to be read.
#[verifier::opaque]
pub open(super) spec fn landed_within<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    landed: Seq<((nat, int), FinishedReadback<B>)>,
    q: int,
) -> bool {
    &&& 0 <= q < of.0.plans@.len() && q != of.1
    &&& forall|d: int, n: int|
        0 <= d < devs.len() ==> #[trigger] landed_slots(landed, d, n) <= max_submission_slots(
            of,
            q,
            devs[d].view().device.0 as u64,
            n,
            true,
        )
}

/// `key` is `(d, n, q)`. Device `d` has slots of `n` bytes for `depth` submissions with token plan
/// `q`, and for the load until it was submitted. It has one more set of outboxes, for the
/// submission whose outboxes wait to be read. The count includes the slots in use, so it does not
/// change when slots are taken or returned.
#[verifier::opaque]
pub open(super) spec fn enough_for<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
    key: (int, int, int),
) -> bool {
    let (d, n, q) = key;
    let x = devs[d].view().device.0 as u64;
    let load = if is_load_record(of.0.den(), at.1 as int) {
        plan_slot_count(of.0, of.1, x, n, false)
    } else {
        0
    };
    &&& free_slot_count(free[d], n, false) + out_slots(of.0.den(), used.0, d, n, false) >= at.0
        * max_submission_slots(of, q, x, n, false) + load
    &&& free_slot_count(free[d], n, true) + out_slots(of.0.den(), used.0, d, n, true)
        + landed_slots(used.1, d, n) >= (at.0 + 1) * max_submission_slots(of, q, x, n, true)
}

/// **While fewer than `at.0` submissions that are not `light` are in flight, there is a free slot
/// of each length that the next one needs**: there are enough in all, and no submission in flight
/// holds more than its share. The load plan reads nothing back, so its record takes no outbox. It
/// is not the only plan, since the counts are over the others.
#[verifier::opaque]
pub open(super) spec fn slots_enough<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
) -> bool {
    &&& forall|d: int, n: int, q: int|
        0 <= d < devs.len() && 0 <= q < of.0.plans@.len() && q != of.1 ==> #[trigger] enough_for(
            of,
            devs,
            free,
            used,
            at,
            (d, n, q),
        )
    &&& forall|i: int|
        0 <= i < used.0.len() && !is_load_record(of.0.den(), (#[trigger] used.0[i]).last as int)
            && !used.0[i].light ==> exists|q: int| #[trigger]
            flying_within(
                of,
                devs,
                used.0[i].tickets_by_record@,
                q,
            )
        // A submission that copies holds none of these slots.
    &&& forall|i: int|
        0 <= i < used.0.len() && (#[trigger] used.0[i]).light ==> holds_none(
            devs.len() as int,
            used.0[i].tickets_by_record@,
        )
    &&& used.1.len() > 0 ==> exists|q: int| #[trigger] landed_within(of, devs, used.1, q)
    &&& of.0.plans@.len() > 1 && !copies_plan(of.0, of.1) && forall|x: u64, n: int| #[trigger]
        plan_slot_count(of.0, of.1, x, n, true) == 0
}

// ---------------------------------------------------------------- The slots: what is on its way
/// The number of the first record of submission `x`.
// verus-lint: allow(no-new-open-spec): one difference
pub open(super) spec fn first_of<B: Backend>(x: InFlightSubmission<B>) -> int {
    x.last + 1 - x.tickets_by_record@.len()
}

/// The first record that nobody has waited for yet: the first record of the oldest submission, or
/// the next record's number.
// verus-lint: allow(no-new-open-spec): one choice
pub open(super) spec fn first_waiting<B: Backend>(
    out: Seq<InFlightSubmission<B>>,
    next: nat,
) -> nat {
    if out.len() == 0 {
        next
    } else {
        first_of(out[0]) as nat
    }
}

/// The submissions in flight are the last records of the list, without a gap: each starts right
/// after the one before it ends.
#[verifier::opaque]
pub open(super) spec fn out_in_order<B: Backend>(
    out: Seq<InFlightSubmission<B>>,
    next: nat,
) -> bool {
    &&& forall|i: int| 0 <= i < out.len() ==> 0 <= first_of(#[trigger] out[i]) <= out[i].last
    &&& forall|i: int|
        0 <= i && i + 1 < out.len() ==> first_of(#[trigger] out[i + 1]) == out[i].last + 1
    &&& out.len() > 0 ==> out.last().last + 1 == next
}

/// `t` is the ticket of upload `u` of the list, and `u` is still the last use of the slot that the
/// ticket holds.
// verus-lint: allow(no-new-open-spec): two facts of one ticket, a trigger of record_tickets_current
pub open(super) spec fn staging_ticket_is_current<B: Backend>(
    sides: Sides<B>,
    recs: Seq<InvocationSubmission>,
    t: (usize, B::Ticket),
    u: (int, int),
) -> bool {
    &&& last_use::upload_is_last_use(recs, B::ticket_slot(&t.1)->Some_0.range.addrs(), u)
        && log_owner_of(recs, u) == LogOwner::Device(t.0)
    &&& tokens(&t.1) == entry_tokens(
        sides.sid(),
        owner_id(sides, log_owner_of(recs, u)),
        entry_of(sides, recs, u),
    )
}

/// `t` is the ticket of an upload of record `k` of the list, and that upload is still the last use
/// of the slot that the ticket holds.
#[verifier::opaque]
pub open(super) spec fn has_last_use_in<B: Backend>(
    sides: Sides<B>,
    recs: Seq<InvocationSubmission>,
    t: (usize, B::Ticket),
    k: int,
) -> bool {
    exists|i: int| #[trigger] staging_ticket_is_current(sides, recs, t, (k, i))
}

/// `f` are the tickets of record `k`, which was submitted whole, and the last use of each staging
/// slot that one of them holds is the record's own event.
#[verifier::opaque]
pub open(super) spec fn record_tickets_current<B: Backend>(
    sides: Sides<B>,
    recs: Seq<InvocationSubmission>,
    k: int,
    f: DeviceTickets<B>,
) -> bool {
    let (ws, rs) = (recs[k].ws, listed_events(recs[k].ws, true, recs[k].ws.len() as int));
    &&& sent_whole(recs, k) && flying_ok(sides, k as nat, ws, f)
    &&& forall|j: int|
        0 <= j < f.uploads@.len() ==> has_last_use_in(sides, recs, #[trigger] f.uploads@[j], k)
    &&& forall|j: int|
        0 <= j < f.reads@.len() ==> readback_is_last_use(
            recs,
            B::ticket_slot(&(#[trigger] f.reads@[j]).1)->Some_0.range.addrs(),
            (k, rs[j] as int),
        )
}

/// Each submission in flight has the tickets of each of its records.
#[verifier::opaque]
pub open(super) spec fn submission_tickets_current<B: Backend>(
    sides: Sides<B>,
    recs: Seq<InvocationSubmission>,
    out: Seq<InFlightSubmission<B>>,
) -> bool {
    forall|i: int, j: int|
        0 <= i < out.len() && 0 <= j < out[i].tickets_by_record@.len() ==> record_tickets_current(
            sides,
            recs,
            first_of(out[i]) + j,
            #[trigger] out[i].tickets_by_record@[j],
        )
}

/// `x.1` is the outbox of event `x.0.1` of record `x.0.0`, a readback on the GPU `x.1.dev`, as the
/// device left it: the host may read it, and nothing has used it since.
#[verifier::opaque]
pub open(super) spec fn outbox_of<B: Backend>(
    sides: Sides<B>,
    recs: Seq<InvocationSubmission>,
    x: ((nat, int), FinishedReadback<B>),
) -> bool {
    let ((k, i), l) = x;
    let (w, v) = (recs[k as int].ws[i], B::slot(&l.slot));
    &&& sent_whole(recs, k as int) && 0 <= i < recs[k as int].ws.len()
    &&& w.work matches Doing::Read { dst, .. } && v.range == dst && w.owner == LogOwner::Device(
        l.dev,
    )
    &&& landed_ok(sides, l, occurrence(k, w), v)
    &&& readback_is_last_use(recs, v.range.addrs(), (k as int, i))
}

/// Host read `q` of the list read what event `i` of record `k` copied back.
// verus-lint: allow(no-new-open-spec): one equation, a trigger of landed_right
pub open(super) spec fn read_of(lists: PathLists, k: int, i: int, q: int) -> bool {
    0 <= q < lists.1.len() && lists.1[q].rb.0 == occurrence(k as nat, lists.0[k].ws[i])
}

/// **The outboxes that wait are the last readbacks of the record that was waited for last, in
/// order**, and every other readback of the records below `first` was read.
#[verifier::opaque]
pub open(super) spec fn landed_right<B: Backend>(
    sides: Sides<B>,
    lists: PathLists,
    landed: Seq<((nat, int), FinishedReadback<B>)>,
    first: nat,
) -> bool {
    let rs = listed_events(lists.0[first - 1].ws, true, lists.0[first - 1].ws.len() as int);
    &&& landed.len() > 0 ==> first > 0 && landed.len() <= rs.len()
    &&& forall|i: int|
        0 <= i < landed.len() ==> outbox_of(sides, lists.0, #[trigger] landed[i]) && landed[i].0
            == ((first - 1) as nat, rs[rs.len() - landed.len() + i] as int)
    &&& forall|k: int, i: int|
        #![trigger lists.0[k].ws[i]]
        0 <= k < first && 0 <= i < lists.0[k].ws.len() && lists.0[k].ws[i].work is Read ==> (exists|
            q: int,
        | #[trigger]
            read_of(lists, k, i, q)) || exists|m: int|
            0 <= m < landed.len() && (#[trigger] landed[m]).0 == (k as nat, i)
}

/// A slot at `r` for device `x` lies on the host of every buffer that a plan may put in a
/// slot of its length there. `back`: it is an outbox.
#[verifier::opaque]
pub open(super) spec fn on_its_row(raw: DeploymentData, x: u64, r: DevRange, back: bool) -> bool {
    forall|q: int, b: int|
        0 <= q < raw.plans@.len() && !copies_plan(raw, q) && #[trigger] takes_slot(
            raw,
            q,
            x,
            r.len() as int,
            back,
            b,
        ) ==> r.device() == DeviceId(
            raw.plans@[q].frame.allocs@[raw.plans@[q].frame.buffers@[b].alloc as int].device as nat,
        )
}

/// **A slot of the right length is on the right host**, so the counts need not mention the
/// device: this holds for each free slot, each that a ticket holds, and each outbox that waits to
/// be read. `open` refuses, by name, plans in which one GPU takes slots of one length and kind from
/// two hosts. A plan that copies takes none of these: its host cache slots are on the hosts
/// that startup gave them.
#[verifier::opaque]
pub open(super) spec fn slots_on_rows<B: Backend>(
    raw: DeploymentData,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    out: Seq<InFlightSubmission<B>>,
    landed: Seq<((nat, int), FinishedReadback<B>)>,
) -> bool {
    let x = |d: int| devs[d].view().device.0 as u64;
    &&& forall|d: int, j: int|
        0 <= d < free.len() && 0 <= j < free[d].stage@.len() ==> on_its_row(
            raw,
            x(d),
            B::slot(&(#[trigger] free[d].stage@[j]).slot).range,
            false,
        )
    &&& forall|d: int, j: int|
        0 <= d < free.len() && 0 <= j < free[d].reads@.len() ==> on_its_row(
            raw,
            x(d),
            B::slot(&(#[trigger] free[d].reads@[j]).slot).range,
            true,
        )
    &&& forall|i: int, j: int, m: int|
        0 <= i < out.len() && 0 <= j < out[i].tickets_by_record@.len() && 0 <= m
            < out[i].tickets_by_record@[j].reads@.len() ==> {
            let t = #[trigger] out[i].tickets_by_record@[j].reads@[m];
            on_its_row(raw, x(t.0 as int), B::ticket_slot(&t.1)->Some_0.range, true)
        }
    &&& forall|i: int, j: int, m: int|
        #![trigger out[i].tickets_by_record@[j].uploads@[m]]
        0 <= i < out.len() && 0 <= j < out[i].tickets_by_record@.len() && 0 <= m
            < out[i].tickets_by_record@[j].uploads@.len() ==> {
            let t = out[i].tickets_by_record@[j].uploads@[m];
            on_its_row(raw, x(t.0 as int), B::ticket_slot(&t.1)->Some_0.range, false)
        }
    &&& forall|m: int|
        0 <= m < landed.len() ==> on_its_row(
            raw,
            x((#[trigger] landed[m]).1.dev as int),
            B::slot(&landed[m].1.slot).range,
            true,
        )
}

/// Only the last record of a submission reads something back, and one that loads weights reads
/// nothing back. So the outboxes that wait belong to one record.
#[verifier::opaque]
pub open(super) spec fn reads_last<B: Backend>(
    d: Deployment,
    out: Seq<InFlightSubmission<B>>,
) -> bool {
    forall|i: int, j: int|
        0 <= i < out.len() && 0 <= j < out[i].tickets_by_record@.len() && (j + 1
            < out[i].tickets_by_record@.len() || is_load_record(d, out[i].last as int)) ==> (
        #[trigger] out[i].tickets_by_record@[j]).reads@.len() == 0
}

/// The first record that may still have a host read to do: the one waited for last if none of its
/// outboxes was read, else the first that nobody has waited for.
// verus-lint: allow(no-new-open-spec): one choice between two numbers
pub open(super) spec fn first_unread_record(
    recs: Seq<InvocationSubmission>,
    landed: nat,
    first: nat,
) -> nat {
    if landed > 0 && first > 0 && landed == listed_events(
        recs[first - 1].ws,
        true,
        recs[first - 1].ws.len() as int,
    ).len() {
        (first - 1) as nat
    } else {
        first
    }
}

/// Each slot has one owner, its last use is known, enough are free for the depth, and the next
/// record may be submitted. `of`: the plans, the load plan's number and the shapes of the block
/// tables. `used`: the view's `out`, `busy` and `landed`. `at`: its `depth` and `next`.
#[verifier::opaque]
pub open(super) spec fn slots_right<B: Backend>(
    of: SlotCountInputs,
    sides: Sides<B>,
    lists: PathLists,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<DevRange>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
    made: Seq<AllocationRange>,
) -> bool {
    let (recs, reads) = (lists.0, lists.1);
    &&& at.0 >= 1
    &&& slot_uses_knew_earlier(sides, (recs, reads)) && slots_at_ranges(of.0, recs, made)
    &&& sides.live() ==> {
        // What the next `submit_record` requires: every log ends before it. The end that it is
        // given comes from `ends`.
        &&& ready_for_record(sides, None, at.1)
        &&& slots_ready_for_record(sides, free, at.1) && evidence_listed(sides, free, recs, reads)
        &&& slots_last(sides, (recs, reads), free) && slots_apart(free)
        &&& slots_owned(of.0, free, used.1, sides.arena().given(), made)
        &&& slots_on_rows(of.0, sides.devices(), free, used.0, used.2)
        &&& reads_last(
            of.0.den(),
            used.0,
        )
        // The host may read what waits: a host that only reads has no entry of that record
        // or of a later one.
        &&& readers_before(
            sides,
            record_start(first_unread_record(recs, used.2.len(), first_waiting(used.0, at.1))),
        )
        &&& steps_in_flight(used.0) <= at.0 && slots_enough(
            of,
            sides.devices(),
            free,
            (used.0, used.2),
            (at.0, at.1),
        )
        &&& out_in_order(used.0, at.1) && submission_tickets_current(sides, recs, used.0)
        &&& landed_right(
            sides,
            lists,
            used.2,
            first_waiting(used.0, at.1),
        )
        // The host cache slots, free and in flight.
        &&& host_cache_slots_valid(sides, (recs, reads), free, used.0, at.1)
    }
}

// ---------------------------------------------------------------- The homes
/// **A cache has as many units as the store that its pages come from.** `open` makes the pairs from
/// the stores that it is given, and the pages that the engine hands out are units of that same
/// store.
#[verifier::opaque]
pub open(super) spec fn pools_sized(
    pools: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
) -> bool {
    &&& stores.1.len() == pools.len()
    &&& forall|c: int|
        0 <= c < pools.len() ==> 0 <= #[trigger] stores.1[c] < stores.0.len() && pools[c].1
            == stores.0[stores.1[c]].units
}

/// **Every cache that the plans keep is on the list**: the rows of each entry fact in a page pool
/// are one of `pools`.
#[verifier::opaque]
pub open(super) spec fn pools_whole(
    raw: DeploymentData,
    pools: Seq<(PagedCacheLayout, int)>,
) -> bool {
    exists|ps: Seq<(PagedCacheLayoutData, u32)>|
        pools == #[trigger] pools_den(ps) && caches_listed(
            raw,
            ps.map_values(|p: (PagedCacheLayoutData, u32)| p.0),
        )
}

/// **Every name in the log belongs to at most one record** (`names_kept`): `names` is in order, a
/// record's homes at or above the first name are entries of it, and those of its own plan lie
/// between two marks between which no other record's names lie. It implies `names_logged`
/// (`lemma_names_logged`), which alone would let two records have one name.
#[verifier::opaque]
pub open(super) spec fn names_unique_to_records(
    r: Run,
    placed: SessionPlaces,
    names: Seq<AllocationRange>,
) -> bool {
    exists|marks: Seq<int>| #[trigger] names_kept(r, placed, NameLog { names, marks })
}

/// Each record's buffers lie in the homes made at startup, and the caches in their pools. `pools`
/// is the view's `pools` and `stores`.
#[verifier::opaque]
pub open(super) spec fn record_ranges_right(
    d: Deployment,
    raw: DeploymentData,
    load: int,
    homes: SessionAllocations,
    placed: SessionPlaces,
    records: Seq<SubmittedInvocation>,
    pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
) -> bool {
    let (made, r) = (homes.at_open(), run_with_records(d, records));
    &&& homes.fits(raw) && memory_of(raw, placed, homes.allocation_ranges_of_plans())
        && placed.start
        == homes.first_name()
    // A host buffer that no event writes has a source's home. One that an event writes, as every
    // slot, has none.
    &&& unwritten_placed(raw, homes.allocation_ranges_of_plans(), made, Some(load as usize))
        && sources_unwritten(raw, homes.allocation_ranges_of_plans(), made)
    &&& pools_fit(raw, pools.0) && pools_sized(pools.0, pools.1) && pools_whole(raw, pools.0)
    &&& ranges_from_open(raw, r, placed, made) && records_placed(d, r, placed)
    &&& names_unique_to_records(r, placed, homes.log()) && marked_ranges(r, placed, made)
}

// ---------------------------------------------------------------- The names
/// The names do not overlap, and all are above the memory that the arena gave.
#[verifier::opaque]
pub open(super) spec fn names_above(names: HostAddresses, given: Seq<DevRange>) -> bool {
    names_ok(names.names(), names.start(), names.next()) && ranges_below(given, names.start() - 1)
}

/// **Every host unit that ran read what the session named**: its source is a part of an entry of
/// the names. A weight is a name like any other.
#[verifier::opaque]
pub open(super) spec fn units_named(
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    names: HostAddresses,
) -> bool {
    forall|x: (DeviceId, int)| #[trigger]
        ran.contains_key(x) && ran[x] is Unit ==> gave(
            names.names(),
            ran[x]->Unit_src,
            ran[x]->Unit_from,
        )
}

/// Event `i` of record `x`, a host unit that was placed, ran what its item names: the source's
/// range and bytes, the slot's range, and the bytes that it left there
/// (`InvocationSubmission::left`), as many as the slot has. This holds also if the upload after it
/// was never placed.
#[verifier::opaque]
pub open(super) spec fn unit_ran<B: Backend>(
    sides: Sides<B>,
    x: InvocationSubmission,
    i: int,
) -> bool {
    let (j, n) = (x.placed[i].0->Host_0 as int, x.placed[i].1 as int);
    &&& i < x.left.len() && x.left.get(i).len() == x.ws[i].work->Host_dst.len()
    &&& x.placed[i].0 is Host && j < sides.hosts().len() && n < sides.hosts()[j].ran().len()
    &&& sides.hosts()[j].ran()[n] == (HostWorkEntry::Unit {
        src: x.ws[i].work->Host_from.range()@,
        from: x.ws[i].work->Host_from@,
        dst: x.ws[i].work->Host_dst@,
        after: x.left.get(i),
    })
}

/// What host read `x` returned, as its host keeps it.
// verus-lint: allow(bytes): the outbox's host bytes, as `HostWorkEntry` holds them
// verus-lint: allow(no-new-open-spec): one lookup, a trigger of hosts_ran
pub open(super) spec fn read_back<B: Backend>(
    sides: Sides<B>,
    x: LoggedHostRead,
    bytes: Seq<u8>,
) -> bool {
    &&& x.j < sides.hosts().len() && x.n < sides.hosts()[x.j as int].ran().len()
    &&& sides.hosts()[x.j as int].ran()[x.n as int] == (HostWorkEntry::Read { src: x.src@, bytes })
}

/// Host read `x` returned some bytes, which its host keeps; while the path is live, as many
/// as the outbox has. A read is logged before its length is known, so a read of another length is
/// on the list too, and it ended the path (`PathFault::ReadLength`). So for a path that has ended,
/// for whatever reason, this states no length, not even for a read that returned all bytes.
/// `hosts_ran` uses this name so that a proof can conclude it one read at a time.
#[verifier::opaque]
pub open(super) spec fn was_read<B: Backend>(sides: Sides<B>, x: LoggedHostRead) -> bool {
    exists|bytes: Seq<u8>| #[trigger]
        read_back(sides, x, bytes) && (sides.live() ==> bytes.len() == x.src.len())
}

/// **What the hosts did is what the list says** (`host_units_ran_from` of each record, kept), also
/// for a record that failed part way, as far as it was placed. No log entry holds the bytes, so
/// nothing else can state this after the call.
#[verifier::opaque]
pub open(super) spec fn hosts_ran<B: Backend>(
    sides: Sides<B>,
    recs: Seq<InvocationSubmission>,
    reads: Seq<LoggedHostRead>,
) -> bool {
    &&& forall|q: int, i: int|
        0 <= q < recs.len() && 0 <= i < recs[q].placed.len() && recs[q].ws[i].work is Host
            ==> #[trigger] unit_ran(sides, recs[q], i)
    &&& forall|q: int| 0 <= q < reads.len() ==> #[trigger] was_read(sides, reads[q])
}

/// Each entry fact of the load plan was given to a host unit of record 0, all of its bytes.
#[verifier::opaque]
pub open(super) spec fn load_weights_read(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    load: LoadedWeights,
) -> bool {
    forall|x: int| 0 <= x < load.facts.len() ==> #[trigger] fact_given(d, r, ran, load.facts[x])
}

/// If item `w` is a host unit, its source is a part of an entry of the names.
// verus-lint: allow(no-new-open-spec): one implication over `gave`, read as stated
pub open(super) spec fn item_named(w: EventWork, names: HostAddresses) -> bool {
    w.work is Host ==> gave(names.names(), w.work->Host_from.range()@, w.work->Host_from@)
}

/// **Every host unit of every listed record was given what the session named**, also one that was
/// never placed: the bytes are named before the record is submitted. `units_named` speaks only of
/// units that ran. If a record fails between two GPUs' fills of one inbox, the first GPU's upload
/// is in the log, and only this clause says that both fills read one block.
#[verifier::opaque]
pub open(super) spec fn items_named(recs: Seq<InvocationSubmission>, names: HostAddresses) -> bool {
    forall|q: int, i: int|
        0 <= q < recs.len() && 0 <= i < recs[q].ws.len() ==> item_named(
            #[trigger] recs[q].ws[i],
            names,
        )
}

/// Every name is above all memory, the host units read what the names say, and a unit of the load
/// record read each weight, once every event of that record was placed, whatever came after it. The
/// homes follow the names: a name that a home has is on the list of names.
#[verifier::opaque]
pub open(super) spec fn names_right<B: Backend>(
    d: Deployment,
    names: HostAddresses,
    sides: Sides<B>,
    lists: PathLists,
    next: nat,
    load: LoadedWeights,
    homes: SessionAllocations,
) -> bool {
    &&& names.wf() && names.sid() == sides.sid() && homes.follows(names)
    &&& names_above(names, sides.arena().given()) && units_named(sides.ran(), names) && items_named(
        lists.0,
        names,
    )
    &&& next >= 1 ==> names.loaded()
    &&& hosts_ran(sides, lists.0, lists.1)
    &&& facts_given(d, run_of(d, sides, lists.2), sides.ran(), load)
    &&& sent_whole(lists.0, 0) ==> load_weights_read(
        d,
        run_of(d, sides, lists.2),
        sides.ran(),
        load,
    )
}

// ---------------------------------------------------------------- The block table
/// **Each update starts from the words that the one before it left**, and only the first does not
/// rely on what a GPU holds: it sends the whole table. Each update has a token record of its own,
/// and its runs come after the token record of the one before.
#[verifier::opaque]
pub open(super) spec fn tables_chain(all: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>)) -> bool {
    let (tables, records, firsts) = all;
    &&& records.len() == tables.len() && firsts.len() == tables.len()
    &&& forall|i: int| 0 <= i < tables.len() ==> ((#[trigger] tables[i]).update.held <==> i > 0)
    &&& forall|i: int|
        0 <= i && i + 1 < tables.len() ==> (#[trigger] tables[i]).update.after == tables[i
            + 1].update.before && records[i] < firsts[i + 1]
    &&& forall|i: int, j: int|
        0 <= i < j < records.len() ==> #[trigger] records[i] < #[trigger] records[j]
}

/// Every update has the table's shape and as many words as the table. So runs that send each word
/// send each row, and none past the last. **Every** word is a page of the pool, which has `pool`
/// pages, also a word that no run sent.
#[verifier::opaque]
pub open(super) spec fn tables_shaped(
    tables: Seq<StepTableUpdate>,
    shape: Option<(int, int)>,
    pool: int,
) -> bool {
    forall|i: int|
        0 <= i < tables.len() ==> shape == Some(
            ((#[trigger] tables[i]).rows, tables[i].update.width),
        ) && tables[i].update.after.len() == tables[i].update.width * tables[i].rows && words_below(
            tables[i].update.after,
            pool,
        )
}

/// Record `k` of the list was submitted whole and runs no step: only the load key names a step, the
/// load's.
// verus-lint: allow(no-new-open-spec): three equations
pub open(super) spec fn runs_no_step(
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    k: int,
) -> bool {
    sent_whole(records.0, k) && records.1[k].steps == Seq::<StepId>::empty() && records.1[k].names
        == frame_names(Seq::empty(), StepId(0))
}

/// **Each noted update of the table was submitted whole**: its runs are consecutive records from
/// its first one on, one for each run, before its token record, and each has a length for which
/// there is a slot. The runs are what changed (`update_of`).
#[verifier::opaque]
pub open(super) spec fn table_updates_sent_whole(
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    next: nat,
) -> bool {
    &&& forall|i: int|
        0 <= i < tables.0.len() ==> update_of((#[trigger] tables.0[i]).update) && slots_fit(
            tables.0[i].update.sent,
            tables.0[i].rows,
        ) && 0 < tables.2[i] && tables.2[i] + tables.0[i].update.sent.len() <= tables.1[i] < next
            && sent_whole(records.0, tables.1[i] as int)
    &&& forall|i: int, j: int|
        0 <= i < tables.0.len() && 0 <= j < tables.0[i].update.sent.len() ==> runs_no_step(
            records,
            #[trigger] (tables.2[i] + j),
        )
}

/// Some host unit of the list reads buffer `b` from its first byte on, and what it reads is all of
/// `bytes`.
// verus-lint: allow(bytes): a run's host bytes, as `part_taken` takes them
#[verifier::opaque]
pub open(super) spec fn bytes_taken(
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    b: BufferIx,
    bytes: Seq<u8>,
) -> bool {
    exists|p: InboxPart|
        p.buffer == b && p.start == 0 && p.end == bytes.len() && #[trigger] part_taken(
            frame,
            ws,
            p,
            bytes,
        )
}

/// **Record `x`, of plan `plan`, sends `run` with the update plan `u`**: the run has that plan's
/// length, the integers name the run's own place in a table of `width` words a row, and the run's
/// bytes are in the inbox of **every** GPU's copy. The integers are those of the record's frame and
/// the bytes those of its work list; a note alone gives neither.
#[verifier::opaque]
pub open(super) spec fn run_sent_by_plan(
    u: UpdatePlan,
    width: int,
    run: TableRun,
    x: InvocationSubmission,
    plan: nat,
) -> bool {
    &&& plan == u.plan && run.spec_row_count() == u.rows
    &&& frame_args(x.frame).ints == ints_den(run_ints(u, width, run.spec_first_row()))
    &&& forall|c: int|
        0 <= c < u.copies@.len() ==> bytes_taken(
            x.frame,
            x.ws,
            (#[trigger] u.copies@[c]).inbox,
            run.spec_bytes(),
        )
}

/// Record `x`, of plan `plan`, sends `run` with some update plan.
#[verifier::opaque]
pub open(super) spec fn run_sent(
    update: Seq<UpdatePlan>,
    width: int,
    run: TableRun,
    x: InvocationSubmission,
    plan: nat,
) -> bool {
    exists|p: int|
        0 <= p < update.len() && run_sent_by_plan(#[trigger] update[p], width, run, x, plan)
}

/// The record that sent run `j` of noted update `i`.
// verus-lint: allow(no-new-open-spec): one sum, as `table_updates_sent_whole` has it
pub open(super) spec fn record_of_noted_run(
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    i: int,
    j: int,
) -> int {
    tables.2[i] + j
}

/// **Each run of each noted update was sent with an update plan of its length, to its own rows on
/// every GPU.** `table_sent::lemma_run_call` says where the call for one GPU writes it.
#[verifier::opaque]
pub open(super) spec fn update_given(
    update: Seq<UpdatePlan>,
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
) -> bool {
    forall|i: int, j: int|
        0 <= i < tables.0.len() && 0 <= j < tables.0[i].update.sent.len() ==> run_sent(
            update,
            tables.0[i].update.width,
            #[trigger] tables.0[i].update.sent[j],
            records.0[record_of_noted_run(tables, i, j)],
            records.1[record_of_noted_run(tables, i, j)].plan,
        )
}

/// **The runs `runs` of one submission, whose first record is `k`, were each sent right, as far as
/// they are on the list**: whether they were noted or not, and however much of their record was
/// submitted, since `run_sent` reads only its frame and its work list.
#[verifier::opaque]
pub open(super) spec fn runs_given(
    update: Seq<UpdatePlan>,
    width: int,
    runs: Seq<TableRun>,
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    k: int,
) -> bool {
    forall|i: int|
        0 <= i < runs.len() && k + i < records.1.len() ==> run_sent(
            update,
            width,
            #[trigger] runs[i],
            records.0[k + i],
            records.1[k + i].plan,
        )
}

/// **Each writer belongs to its plan**: it is made for the plan's places and entry facts. A plan
/// without one runs no step of a request: it loads weights, writes a table, copies, or only
/// proposes. The writer of a plan that only proposes is kept with the plan
/// (`PlanOpened::spec_plain_writer`).
#[verifier::opaque]
pub open(super) spec fn writers_right<U>(
    raw: DeploymentData,
    plans: Seq<PlanOpened<U>>,
    writers: Seq<Option<PlanBlockWriter>>,
) -> bool {
    &&& writers.len() == raw.plans@.len()
    &&& forall|q: int|
        0 <= q < writers.len() ==> match #[trigger] writers[q] {
            Some(w) => w.for_plan(plans[q].spec_table_places(), raw.plans@[q].entry@),
            None => kind_stepless(plans[q].spec_plan_invocation_kind()),
        }
}

/// **Each update plan was opened as an update**: its records run no step. `table_opened` does not
/// say this: it reads what a plan uploads and what writes the table, and a plan that also has a
/// unit that computes is of another kind.
#[verifier::opaque]
pub open(super) spec fn update_plans_have_kind<U>(
    plans: Seq<PlanOpened<U>>,
    update: Seq<UpdatePlan>,
) -> bool {
    forall|x: int|
        0 <= x < update.len() ==> plans[(
        #[trigger] update[x]).plan as int].spec_plan_invocation_kind() is Update
}

/// The home at startup of buffer `b` of plan `q`. `homes`: the homes of every plan's allocations,
/// by index, and the list of homes.
// verus-lint: allow(no-new-open-spec): one lookup
pub open(super) spec fn buffer_allocation(
    raw: DeploymentData,
    homes: (Ragged<usize>, Seq<AllocationRange>),
    q: int,
    b: int,
) -> AllocationRange {
    homes.1[homes.0@[q][raw.plans@[q].frame.buffers@[b].alloc as int] as int]
}

/// Plan `q` has buffer `b`, and it is a GPU's copy of the block table. `t` are the table's buffers,
/// by the number that each has in every plan.
#[verifier::opaque]
pub open(super) spec fn is_table(raw: DeploymentData, t: Seq<BufferIx>, q: int, b: int) -> bool {
    &&& 0 <= q < raw.plans@.len() && 0 <= b < raw.plans@[q].frame.buffers@.len()
    &&& exists|c: int| 0 <= c < t.len() && (#[trigger] t[c]).0 == b
}

/// Plan `q` is neither the load plan nor one of the update plans, and `b` is one of its buffers.
#[verifier::opaque]
pub open(super) spec fn beside_updates(
    raw: DeploymentData,
    load: int,
    update: Seq<UpdatePlan>,
    q: int,
    b: int,
) -> bool {
    &&& 0 <= q < raw.plans@.len() && 0 <= b < raw.plans@[q].frame.buffers@.len()
    &&& q != load && forall|x: int| 0 <= x < update.len() ==> (#[trigger] update[x]).plan != q
}

/// **No other plan stores on the home of a block table**: for a plan that is neither an update plan
/// nor the load, each buffer has another home, or no event of the plan stores a byte of it, whether
/// that plan names the table or not. A store lies in some buffer of its plan's frame, not always in
/// one that its event says it writes, so this speaks of every buffer, and of bytes
/// (`never_written`). `table_opened` speaks only of the table's own buffer: a scratch buffer placed
/// on the table's home would destroy the page numbers that every request reads. Without a table it
/// requires nothing.
#[verifier::opaque]
pub open(super) spec fn table_range_unshared_by_plan(
    of: (DeploymentData, int, Option<(int, int)>),
    update: Seq<UpdatePlan>,
    homes: (Ragged<usize>, Seq<AllocationRange>),
) -> bool {
    forall|q: int, b: int, q2: int, t: int| #[trigger]
        beside_updates(of.0, of.1, update, q, b) && #[trigger] is_table(
            of.0,
            table_open::rows_of(update, of.2).buffers,
            q2,
            t,
        ) ==> allocation_ranges_disjoint(
            buffer_allocation(of.0, homes, q, b),
            buffer_allocation(of.0, homes, q2, t),
        ) || never_written(of.0.den(), q as nat, BufferId(b as nat))
}

/// **The block table on every GPU is what the notes say.** The plans that write it are as they were
/// read at startup (`table_opened`), and state about it only what a run of the pool's pages leaves
/// true (`updates_keep`). Each noted update was submitted whole, before its token record, each run
/// with one of these plans to its rows on every GPU. The next update starts from its words. `of`:
/// the plans, the load plan's number and the shape of the table. `made`: the update plans of the
/// table, every plan's writer, and the number of pages of the table's store. `homes`: the homes of
/// every plan's allocations, and the homes at startup.
#[verifier::opaque]
pub open(super) spec fn table_matches_notes<U>(
    of: (DeploymentData, int, Option<(int, int)>),
    plans: Seq<PlanOpened<U>>,
    made: (Seq<UpdatePlan>, Seq<Option<PlanBlockWriter>>, int),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    next: nat,
) -> bool {
    &&& table_opened(of.0, made.0, of.1 as usize, of.2) && update_plans_have_kind(plans, made.0)
        && writers_right(of.0, plans, made.1)
    &&& updates_keep(of.0, made.0, of.2, made.2)
    &&& table_range_unshared_by_plan(of, made.0, homes)
    &&& tables_chain(tables) && tables_shaped(tables.0, of.2, made.2)
    &&& table_updates_sent_whole(tables, records, next) && update_given(made.0, tables, records)
}

/// The words that the last noted update left in its table. `None`: no update was noted.
// verus-lint: allow(no-new-open-spec): one choice
pub open(super) spec fn last_words(notes: Seq<StepTableUpdate>) -> Option<Seq<u32>> {
    if notes.len() == 0 {
        None
    } else {
        Some(notes.last().update.after)
    }
}

/// **The state of the block tables between two calls**, which the view does not have. There is one
/// exactly while the path is live, with an entry for each table of the view, of its shape and pool.
/// The words of each entry are those that the table's last noted update left. The path's invariant
/// has it beside `path_state`; while a step is being submitted there is none.
#[verifier::opaque]
pub open(super) spec fn table_kept(table: PathTables, live: bool, tables: Seq<TableNotes>) -> bool {
    &&& live <==> table is Some
    &&& table matches Some(s) ==> {
        &&& s.wf() && s.tables().len() == tables.len()
        &&& s.shapes().len() == tables.len() && s.pools().len() == tables.len()
            && s.submitted().len() == tables.len()
        &&& forall|i: int|
            0 <= i < tables.len() ==> s.shapes()[i] == (#[trigger] tables[i]).shape && s.pools()[i]
                == tables[i].page_count && s.submitted()[i] == last_words(tables[i].notes.0)
    }
}

// ---------------------------------------------------------------- The graphs
/// `bases` has every buffer of `places` at the address that it has there. It may have more buffers.
#[verifier::opaque]
pub open(super) spec fn places_kept(
    places: Seq<(u64, u64, u64)>,
    bases: Seq<(u64, u64, u64)>,
) -> bool {
    forall|b: nat|
        (#[trigger] base_of(places, b)) is Some ==> base_of(bases, b) == base_of(places, b)
}

/// No buffer is twice in `places`: they are in increasing order of their numbers.
#[verifier::opaque]
pub open(super) spec fn places_once(places: Seq<(u64, u64, u64)>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < places.len() ==> (#[trigger] places[i]).0 < (#[trigger] places[j]).0
}

/// Item `w` of a record is event `p` of plan `q`, and names what the plan puts before that event. A
/// launch carries the event's launches, an item of a GPU is on the event's GPU, and an item of a
/// host is on a host.
#[verifier::opaque]
pub open(super) spec fn item_of<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    p: PlanEvent,
    w: EventWork,
) -> bool {
    &&& p.doing is Launch <==> w.work is Launch
    &&& w.unit as int == p.unit as int && w.local as int == p.local as int && w.after@
        == plan_before(raw.den(), q as nat, p.unit as int, p.local as int)
    &&& p.doing is Launch ==> w.work->Launch_0@ == event_data(
        raw,
        q,
        p.unit as int,
        p.local as int,
    ).launches@
    &&& p.owner is Device <==> w.owner is Device
    &&& w.owner matches LogOwner::Device(d) ==> d < devs.len() && devs[d as int].view().device
        == DeviceId(owner_device_id(p.owner) as nat)
}

/// Record `rec` runs the grouped list of plan `q` at integers that the plan admits, and no buffer
/// of the capture has moved. A launch that reads an integer with more than one admitted value makes
/// other calls at another value, so no slice may contain it.
#[verifier::opaque]
pub open(super) spec fn runs_grouped<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    x: PlanRuns,
    rec: (nat, InvocationFrame, Seq<EventWork>),
) -> bool {
    &&& rec.2.len() == x.events.events@.len() && places_kept(x.places@, rec.1.bases@) && params_fit(
        raw.plans@[q].frame,
        frame_args(rec.1),
    )
    &&& forall|i: int|
        0 <= i < rec.2.len() ==> item_of(raw, q, devs, x.events.events@[i], #[trigger] rec.2[i])
}

/// Slice `a` fits record `rec`: what `lemma_runs_fit_from` requires of it, over the handles.
#[verifier::opaque]
pub open(super) spec fn slice_fits<B: Backend>(
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    a: RunAt,
) -> bool {
    let g = graphs@[a.dev as int][a.graph as int];
    &&& a.dev < devs.len() && a.dev < graphs@.len() && a.graph < graphs@[a.dev as int].len()
    &&& a.lo < a.hi <= rec.2.len() && g.run().len() == a.hi - a.lo
    &&& rec.2[a.lo as int].owner == LogOwner::Device(a.dev)
    &&& g.of(devs[a.dev as int].view())
    &&& run_of_record(rec, a.lo as int, g.run(), devs[a.dev as int].view().device)
    &&& keeps_after(rec.2, a.lo as int, g.run().len(), g.before())
    &&& a.last == forall|i: int|
        a.hi <= i < rec.2.len() ==> (#[trigger] rec.2[i]).owner != LogOwner::Device(a.dev)
}

/// The grouped list is the plan's own list `own` with its launches moved: it has the plan's events,
/// with fills and uploads paired, and every event that is not a launch keeps its index.
#[verifier::opaque]
pub open(super) spec fn list_grouped(
    raw: DeploymentData,
    q: int,
    reads: Seq<PlanRead>,
    own: Seq<PlanEvent>,
    events: Seq<PlanEvent>,
) -> bool {
    &&& events_match(raw, q, reads, events) && pairs_ok(events) && one_fill_owner(events)
    &&& events.len() == own.len() && forall|i: int|
        #![trigger events[i]]
        #![trigger own[i]]
        0 <= i < own.len() ==> (own[i].doing is Launch <==> events[i].doing is Launch) && (
        own[i].doing is Launch || events[i] == own[i])
}

/// **The list `pe` of plan `q` may be submitted in the slices `at`**: they are in order, and a
/// launch in none of them, which is submitted by itself, is not a collective. The list has each
/// GPU's launches together, so submitting it launch by launch would queue all collectives of one
/// GPU before the first one of the next.
#[verifier::opaque]
pub open(super) spec fn pieces_in(
    raw: DeploymentData,
    q: int,
    pe: Seq<PlanEvent>,
    at: Seq<RunAt>,
) -> bool {
    &&& forall|n: int| 0 <= n && n + 1 < at.len() ==> (#[trigger] at[n]).hi <= at[n + 1].lo
    &&& forall|i: int|
        0 <= i < pe.len() && (#[trigger] pe[i]).doing is Launch && !in_slice(at, i)
            ==> !table_open::joins(table_open::contract_at(raw, q, pe[i].unit as int))
}

/// **A record that uses the slices of plan `q` may do so**: its list may be submitted in these
/// slices, and each slice fits it, whatever its slots, its names and its admitted integers are. If
/// the plan's records may not be submitted launch by launch (`PlanRuns::loose`), every launch is in
/// a slice.
#[verifier::opaque]
pub open(super) spec fn plan_replays<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    x: PlanRuns,
) -> bool {
    x.slices@.len() > 0 ==> pieces_in(raw, q, x.events.events@, x.slices@) && forall|
        rec: (nat, InvocationFrame, Seq<EventWork>),
    | #[trigger]
        runs_grouped(raw, q, devs, x, rec) ==> (x.loose || slices_cover(rec.2, x.slices@))
            && forall|n: int|
            0 <= n < x.slices@.len() ==> slice_fits(devs, graphs, rec, #[trigger] x.slices@[n])
}

/// The slices `at` of the list `pe` are in order and contain only launches, each on the slice's
/// GPU. So a record's work list may leave their entries out (`may_skip`).
#[verifier::opaque]
pub open(super) spec fn slices_launch<B: Backend>(
    devs: Seq<B>,
    pe: Seq<PlanEvent>,
    at: Seq<RunAt>,
) -> bool {
    &&& forall|n: int|
        0 <= n < at.len() ==> (#[trigger] at[n]).lo < at[n].hi <= pe.len() && at[n].dev < devs.len()
    &&& forall|n: int| 0 <= n && n + 1 < at.len() ==> (#[trigger] at[n]).hi <= at[n + 1].lo
    &&& forall|n: int, i: int|
        0 <= n < at.len() && at[n].lo <= i < at[n].hi ==> (#[trigger] pe[i]).doing is Launch
            && pe[i].owner is Device && devs[(#[trigger] at[n]).dev as int].view().device
            == DeviceId(owner_device_id(pe[i].owner) as nat)
}

/// **Every graph that a handle ever captured is live**: only the close destroys one. A list of the
/// live graphs alone would not say that a handle without a live graph captured nothing.
#[verifier::opaque]
pub open(super) spec fn captures_live<B: Backend>(devices: Seq<B>) -> bool {
    forall|d: int, id: nat|
        0 <= d < devices.len() && #[trigger] devices[d].view().captured.contains_key(id)
            ==> devices[d].view().graph_comms.contains_key(id)
}

/// **An eager plan, one whose `captured` is `None`, has no slice**, so each of its records launches
/// the plan's own list, and none replays a graph.
#[verifier::opaque]
pub open(super) spec fn eager_unsliced(raw: DeploymentData, q: int, x: PlanRuns) -> bool {
    raw.plans@[q].captured is None ==> x.slices@.len() == 0
}

/// **If more than one submission may be in flight, a plan with a collective has slices, and no
/// record of it is submitted launch by launch.** So no collective is launched by itself beside one
/// that another submission's graph replays (`graphs::lemma_collective_replayed`). The same holds
/// for every plan, the load plan too. A plan that sends a block table has no collective
/// (`update_opened`).
#[verifier::opaque]
pub open(super) spec fn collectives_captured(
    raw: DeploymentData,
    depth: nat,
    runs: Seq<PlanRuns>,
) -> bool {
    depth > 1 ==> forall|q: int|
        0 <= q < runs.len() ==> table_open::no_collective(raw, q) || !(#[trigger] runs[q]).loose
            && runs[q].slices@.len() > 0
}

/// Each captured graph belongs to its own device, the graphs on the list are exactly the live ones
/// and every graph that a handle captured is live, the slices of each plan replay its records, and
/// an eager plan has none.
#[verifier::opaque]
pub open(super) spec fn graphs_right<B: Backend, K: HostKernel<B>>(
    raw: DeploymentData,
    devices: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    runs: Seq<PlanRuns>,
    opened: OpenedPlans<K::Unit>,
) -> bool {
    &&& graphs_owned(graphs, devices) && captures_live(devices)
    &&& runs.len() == raw.plans@.len()
    &&& forall|q: int|
        0 <= q < runs.len() ==> plan_replays(raw, q, devices, graphs, #[trigger] runs[q])
            && eager_unsliced(raw, q, runs[q]) && (runs[q].slices@.len() > 0 ==> list_grouped(
            raw,
            q,
            opened.spec_plans()[q].spec_plan_host_reads(),
            opened.spec_plans()[q].spec_events().events@,
            runs[q].events.events@,
        ) && launches_kept(raw, q, runs[q].events.events@, runs[q].launches@) && slices_launch(
            devices,
            runs[q].events.events@,
            runs[q].slices@,
        ) && places_once(runs[q].places@))
}

// ---------------------------------------------------------------- What was seen finished
/// Entry `n` of `dev`'s log, or a later one on the same queue, was seen to finish.
#[verifier::opaque]
pub open(super) spec fn seen_from_on(r: Run, dev: DeviceId, n: int) -> bool {
    exists|m: int|
        0 <= n <= m && entry_stream(r.logs[dev][m]) == entry_stream(r.logs[dev][n])
            && #[trigger] entry_seen(r, dev, m)
}

/// For every entry of record `x`, that entry or a later one on its queue was seen to finish.
#[verifier::opaque]
pub open(super) spec fn record_seen<B: Backend>(
    r: Run,
    sides: Sides<B>,
    x: InvocationSubmission,
) -> bool {
    forall|i: int|
        0 <= i < x.placed.len() ==> seen_from_on(
            r,
            owner_id(sides, (#[trigger] x.placed[i]).0),
            x.placed[i].1 as int,
        )
}

/// Every host unit of a record has an upload after it in the record. The upload knows that the
/// unit, or a later one, has finished; it may be that no other call knows it.
#[verifier::opaque]
pub open(super) spec fn host_units_have_uploads(ws: Seq<EventWork>) -> bool {
    forall|i: int|
        0 <= i < ws.len() && (#[trigger] ws[i]).work is Host ==> exists|j: int|
            i < j < ws.len() && (#[trigger] ws[j]).work is Upload
}

/// Every record below `at.0` was seen finished; `at.1` is the next record. `wait`: how many
/// outboxes wait to be read, and the first record that nobody has waited for. Between `at.0` and
/// that record are the records that finished with an outbox that was not read yet. Their entries
/// were seen, and so was every host read that ran, so the last read makes them count as seen.
#[verifier::opaque]
pub open(super) spec fn seen_right<B: Backend>(
    d: Deployment,
    sides: Sides<B>,
    lists: PathLists,
    at: (nat, nat),
    wait: (nat, nat),
) -> bool {
    let r = run_of(d, sides, lists.2);
    &&& at.0 <= at.1 && (at.0 >= 1 ==> seen_upto(d, r, (at.0 - 1) as nat))
    &&& forall|q: int|
        0 <= q < lists.0.len() ==> host_units_have_uploads((#[trigger] lists.0[q]).ws)
    &&& sides.live() ==> {
        &&& at.0 <= wait.1 <= at.1 && (wait.0 == 0 ==> at.0 == wait.1)
        &&& forall|q: int| at.0 <= q < wait.1 ==> record_seen(r, sides, #[trigger] lists.0[q])
        &&& forall|q: int|
            0 <= q < lists.1.len() ==> seen_from_on(
                r,
                owner_id(sides, LogOwner::Host((#[trigger] lists.1[q]).j)),
                lists.1[q].n as int,
            )
    }
}

// ---------------------------------------------------------------- The whole path
/// **What a path keeps between its calls**, after Ok and after Err: its groups. To `reveal` this
/// does not reveal any group.
#[verifier::opaque]
pub open spec fn path_state<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
) -> bool {
    let (raw, load, made) = (p.opened.1.raw, p.opened.1.load_plan, p.homes.at_open());
    // Copies are submitted to the copy stream exactly if startup said so.
    &&& p.sides.uses_copy_stream() == p.opened.0.spec_uses_copy_stream()
    &&& sides_match_deployment(d, raw, p.sides, p.comms, p.side_indices, made)
    &&& lists_right(d, p.host, p.opened, p.sides, p.lists, p.next)
    &&& slots_right(
        (raw, load, p.shapes()),
        p.sides,
        p.lists,
        p.free,
        (p.in_flight, p.busy, p.landed),
        (p.depth, p.next),
        made,
    )
    &&& record_ranges_right(d, raw, load, p.homes, p.placed, p.lists.2, (p.pools, p.stores))
    &&& names_right(d, p.names, p.sides, p.lists, p.next, p.load, p.homes)
    &&& tables_each(
        (raw, load),
        p.opened.0.spec_plans(),
        (p.update, p.writers),
        (p.homes.allocation_ranges_of_plans(), made),
        p.tables,
        (p.lists.0, p.lists.2),
        p.next,
    )
    &&& pages_tabled(raw, p.opened.0.spec_plans(), (p.pools, p.stores), p.update, p.shapes())
    &&& reserved_pages_right(d, p.opened.0.spec_plans(), p.pools, p.stores)
    &&& graphs_right::<B, K>(raw, p.sides.devices(), p.graphs, p.replays, p.opened.0)
        && records_replayed(p.sides, p.lists, p.replays, p.next)
    &&& collectives_captured(raw, p.depth, p.replays)
    &&& seen_right(
        d,
        p.sides,
        p.lists,
        (p.finished_records, p.next),
        (p.landed.len(), first_waiting(p.in_flight, p.next)),
    )
    // The newest end of each queue, and which record waits for which by these ends.
    &&& ends_right(p.sides, p.lists.0, p.ends, (p.next, first_waiting(p.in_flight, p.next)))
        && records_wait_for_finished(p.sides, p.lists.0, p.finished_at_submission)
}

/// **`r` is a run of this path**, as far as the path can say: it has the path's session and logs,
/// the memory that the handles gave, every graph that they captured, and the path's records, each
/// with the units and events of its plan (`steps_written`). It says nothing about what the devices
/// did. It requires no more than `producer::holds_run` with the path's records.
#[verifier::opaque]
pub open(super) spec fn is_run_of_path<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
) -> bool {
    &&& r.sid == p.sides.sid() && p.sides.logs_are(r.logs)
    &&& r.given == given_of(&p.sides) && captures_are(&p.sides, r)
    &&& records_are(p.lists.2, r) && steps_written(d, r)
}

/// **What the path says about `r`, one of its runs.**
#[verifier::opaque]
pub open(super) spec fn path_holds<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
) -> bool {
    let (raw, made) = (p.opened.1.raw, p.homes.at_open());
    &&& path_state(
        p,
        d,
    )
    // The logs, the session number, the memory, the captures and the records are the path's, and
    // only record 0 is a load.
    &&& is_run_of_path(p, d, r) && (r.invocations.len() > 0 ==> r.invocations[0].plan
        == p.opened.1.load_plan) && loads_first(
        r,
        p.opened.1.load_plan,
    )
    // What was seen finished. The logs only grow, so it stays true after a failure.
    &&& p.finished_records >= 1 ==> seen_upto(
        d,
        r,
        (p.finished_records - 1) as nat,
    )
    // The homes.
    &&& made_given(raw, r, made) && ranges_from_open(raw, r, p.placed, made) && records_placed(
        d,
        r,
        p.placed,
    )
    &&& names_logged(r, p.placed, p.homes.log()) && marked_ranges(r, p.placed, made) && pools_held(
        d,
        r,
        p.pools,
    )
    // The weights, which the hosts read.
    &&& facts_given(d, r, p.sides.ran(), p.load)
}

// ---------------------------------------------------------------- What follows of the statements
// alone
/// The two runs have the same plan invocations in everything that the path wrote: plan, arguments,
/// steps and names.
#[verifier::opaque]
pub open(super) spec fn same_steps(r0: Run, r1: Run) -> bool {
    &&& r1.invocations.len() == r0.invocations.len()
    &&& forall|k: int|
        #![trigger r1.invocations[k]]
        #![trigger r0.invocations[k]]
        0 <= k < r0.invocations.len() ==> r1.invocations[k].plan == r0.invocations[k].plan
            && r1.invocations[k].args == r0.invocations[k].args && r1.invocations[k].steps
            == r0.invocations[k].steps && r1.invocations[k].names == r0.invocations[k].names
}

/// The two runs have the same session, logs, memory and records: what `is_run_of_path` fixes for
/// both. A run may have a captured graph that no handle has, so this says nothing about graphs.
#[verifier::opaque]
pub open(super) spec fn runs_agree_on_path(r0: Run, r1: Run) -> bool {
    &&& r1.sid == r0.sid && r1.logs == r0.logs && r1.given == r0.given
    &&& same_steps(r0, r1)
}

/// The records of the two runs have the same units and events.
#[verifier::opaque]
pub open(super) spec fn same_shape(r0: Run, r1: Run) -> bool {
    forall|k: int|
        #![trigger r1.invocations[k]]
        0 <= k < r0.invocations.len() ==> r1.invocations[k].units.len()
            == r0.invocations[k].units.len() && forall|u: int|
            #![trigger r1.invocations[k].units[u]]
            0 <= u < r0.invocations[k].units.len() ==> r1.invocations[k].units[u].events.len()
                == r0.invocations[k].units[u].events.len()
}

} // verus!
