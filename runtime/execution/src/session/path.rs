//! **The path to the GPUs**: the one owner of everything that a session needs to run a record.
//! `PathParts` holds the verified startup, the handles and the hosts with their logs, the
//! captured graphs, the names, the homes, the block tables, the slots and the submissions in
//! flight, for any number of GPUs. A proof reads it as a `view::PathView`, whose facts are the
//! groups of `groups`.
use crate::session::control::record_works::KeptLaunch;
use crate::session::homes::opened::SessionAllocations;
use crate::session::host_writes::SessionPlaces;
#[cfg(verus_keep_ghost)]
use crate::session::opened::leaf_shapes;
#[cfg(verus_keep_ghost)]
use crate::session::opened_ok::ctx_of;
use crate::session::startup::VerifiedStartup;
use crate::session::path::host_cache_slot_changes::HostCacheSlotTable;
#[cfg(verus_keep_ghost)]
use crate::session::pinned_ingress::loaded_weights;
use coral_collections::ragged::Ragged;
use coral_collections::nested_lists::NestedLists;
use coral_runtime_table_checks::staged_facts::FactScratch;
use coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter;
use coral_runtime_table_checks::staged_facts::table_open::UpdatePlan;
use coral_runtime_runner::runner::event_work::SideIndices;
use coral_runtime_runner::runner::plan_events::PlanEvents;
use coral_runtime_runner::runner::record::between::{DeviceTickets, FinishedReadback};
use coral_runtime_runner::runner::record::runs_at::RunAt;
use coral_runtime_runner::runner::record::TransferSlots;
use coral_runtime_runner::runner::sides::replay::RunGraph;
use coral_runtime_runner::runner::sides::Sides;
use coral_runtime_session_tables::ids::StoreShape;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayout;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::DevRange;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use coral_runtime_plugin::plugin::joined::SealedCommunicators;
use coral_runtime_plugin::plugin::StepRule;
use crate::session::path::ends::QueueEnds;
#[cfg(verus_keep_ghost)]
use covered::fixed_of;
use covered::CoveredPlans;
use take::PlanTakes;
use view::{PathLists, PathTables, TableNotes};
#[cfg(verus_keep_ghost)]
use view::PathView;
use vstd::prelude::*;

pub mod build;
pub mod args_of;
pub mod calls;
pub mod copies_on_one;
pub mod capture;
pub mod close;
pub mod build_ahead;
pub mod covered;
pub mod ends;
pub mod ends_kept;
pub mod each_table;
pub mod restored_from_slot;
pub mod host_cache_slot_lists;
pub mod host_cache_slots;
pub mod host_cache_slot_table;
mod host_cache_slot_steps;
mod host_cache_slot_changes;
pub mod for_reader;
pub mod frozen;
pub mod graphs;
pub mod groups;
pub mod homes;
pub mod joins;
pub mod lists;
pub mod look;
pub mod load_read;
pub mod names;
pub mod numbers;
pub mod open;
pub mod outbox_held;
pub mod outbox_row;
pub mod outs;
pub mod place;
pub mod prepare;
pub mod records_sent;
pub mod rows;
pub mod run_half;
pub mod run_same;
pub mod send;
pub mod sent_table;
pub mod slots;
pub mod released_slots;
pub mod submit;
pub mod table_slots;
pub mod tables;
pub mod take;
pub mod view;
pub mod world_seen;

pub use fault::PathFault;

/// Why a path ended, in a module of its own: Verus generates undocumented accessors for a variant
/// that carries data, so the module allows that and holds nothing else.
mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use crate::session::homes::FrameFault;
    use crate::session::path::host_cache_slot_table::HostCacheSlotRefusal;
    use coral_runtime_runner::runner::record::InvocationRefused;
    use coral_runtime_plugin::plugin::backend::Fault;
    use vstd::prelude::*;

    verus! {

/// Why a path ended. **Each of these is final**, also one that says that nothing was queued.
pub enum PathFault {
    /// The path had ended before.
    Ended,
    /// A second load, a step before the load, a step that names the load plan, or a plan number
    /// that is out of range.
    OutOfTurn,
    /// The record's frame or its names were refused.
    Frame(FrameFault),
    /// The plan's work list at that frame was refused.
    WorkListRefused,
    /// A record of plan `plan`, which has a collective, would be submitted launch by launch
    /// while another submission may be in flight (`groups::collectives_captured`): not every launch
    /// of the plan was captured. Nothing of the record was submitted.
    LooseCollective { plan: usize },
    /// The runner refused record `record`, `NothingQueued` included.
    Submit { record: u64, refused: InvocationRefused },
    /// Device `device` reported a fault while a record was waited for or its outputs were read.
    Observe { device: usize, fault: Fault },
    /// Entry `at` of the host cache slots that a copy names was refused.
    HostCacheSlot { at: usize, why: HostCacheSlotRefusal },
    /// The record numbers ran out.
    Numbers,
    /// The host read of an outbox of device `device` returned `got` bytes, which is not the
    /// outbox's length.
    ReadLength { device: usize, got: usize },
}

} // verus!
}

verus! {

/// One submission in flight: the load, a step's table records and its token record, or a copy. Only
/// submissions that are no copies count towards the path's depth.
pub struct InFlightSubmission<B: Backend> {
    /// The number of its last record.
    last: u64,
    /// The tickets of each of its records, which hold the records' slots.
    tickets_by_record: Vec<DeviceTickets<B>>,
    /// It holds none of the steps' slots: its plan copies between the GPU and the host's memory.
    light: bool,
}

/// How the records of one plan are replayed, computed once at startup. If `at` is not empty, every
/// record uses `events` and `at`: each buffer of `places` is then where the capture had it, in
/// every record (`frozen::lemma_always_whole`). If `at` is empty, a record launches the plan's own
/// list event by event.
pub struct PlanRuns {
    /// The plan's list with each GPU's launches together. Every other event keeps its index.
    events: PlanEvents,
    /// The launches of each of its launch events, kept once at startup for the work list of every
    /// record.
    launches: Vec<Option<KeptLaunch>>,
    /// The buffers that no record moves, as the capture had them: `InvocationFrame::bases` without
    /// the buffers that have a slot or a name.
    places: Vec<(u64, u64, u64)>,
    /// The slices of `events`, in order. A launch that is in no slice is submitted by itself. Empty
    /// for an eager plan (its `captured` is `None`), and for a plan with a collective that was not
    /// captured. If more than one submission may be in flight, startup refuses such a plan with a
    /// collective.
    slices: Vec<RunAt>,
    /// Whether a record of the plan may be submitted launch by launch. False for a plan with a
    /// collective in a session that may have more than one submission in flight
    /// (`groups::collectives_captured`): such a record is submitted with its slices or refused.
    loose: bool,
}

/// **The path to the GPUs.** Each thing has one owner. A slot is in `free`, in a ticket of `out` or
/// in `landed`, and never leaves the path, so a caller cannot lose one. Only `Sides::live` says
/// whether the path is still usable.
pub struct PathParts<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> {
    /// The verified startup.
    startup: VerifiedStartup<'a, L, R, F, B, K>,
    /// The handles, one for each GPU, and the hosts, with their logs and the memory that
    /// they gave at startup.
    sides: Sides<B>,
    /// Each handle's communicator, by device. The close needs them.
    comms: SealedCommunicators<B>,
    /// Every captured graph, by device. The path is their one owner until the close destroys them.
    graphs: NestedLists<RunGraph<B>>,
    /// How each plan's records are replayed, by plan.
    runs: Vec<PlanRuns>,
    /// By plan, where its events read on the host, and the slots that its records take.
    takes: Vec<PlanTakes>,
    /// The writer of each plan's inbox block, by plan. `None` only for a plan whose records run no
    /// step of a request.
    writers: Vec<Option<PlanBlockWriter>>,
    /// The plans whose blocks are right as they are written, with what writes them.
    covered: CoveredPlans<L::Writer, L::Table>,
    /// The maker of names. It is separate from the sides, so that a named slice can be held while a
    /// record is submitted.
    names: HostAddresses,
    /// Every piece of memory of the plans.
    homes: SessionAllocations,
    /// For each row of the device table, its device among the handles or among the hosts.
    side_indices: SideIndices,
    /// Every plan's host units, one plan after another.
    units: Vec<K::Unit>,
    /// For each block table, the plans of its records, one for each length of a run.
    update: Ragged<UpdatePlan>,
    /// The block tables as last submitted. `None` while a step is being submitted, and for good
    /// once a call has failed.
    table: PathTables,
    /// How many submissions that are no copies may be in flight at once, at least one.
    depth: usize,
    /// How many copies between the GPU and the host's memory may be in flight besides those,
    /// computed at startup. 0: the startup asked for no host cache slot.
    max_copies_in_flight: usize,
    /// The free slots, by device.
    free: Vec<TransferSlots<B>>,
    /// The submissions in flight, oldest first.
    out: outs::Outs<B>,
    /// The outboxes of the submission that finished last that the host has still to read, in order.
    landed: Vec<FinishedReadback<B>>,
    /// The newest end that was seen on each queue.
    ends: Tracked<QueueEnds>,
    /// The buffer for the block of a record of one request, which belongs to no plan. It returns
    /// after each submission.
    scratch_block: Vec<u8>,
    /// The memory of the record check, kept from step to step. No statement speaks of it.
    scratch_facts: FactScratch,
    /// The slots of the record that is being submitted, by device. Empty between records.
    scratch_slots: Vec<TransferSlots<B>>,
    /// Which slot in the host's memory holds which piece of a kept page or state. No kind: the
    /// startup asked for no host cache.
    host_cache_slot_order: open::host_cache_slot_order::HostCacheSlotOrder,
    /// Where each host cache slot is, and which record filled it last.
    host_cache_slots: HostCacheSlotTable,
    /// The next record's number.
    next: u64,
    /// What was submitted, and with which addresses.
    notes: Ghost<PathNotes>,
}

/// What a path records for the proofs.
pub ghost struct PathNotes {
    /// The records, the host reads, and what each plan invocation is written from.
    pub lists: PathLists,
    /// The homes with which each record ran.
    pub placed: SessionPlaces,
    /// The block tables. An update is noted once all records of its submission were submitted.
    pub tables: Seq<TableNotes>,
    /// Every cache of the session, with the units of its store.
    pub pools: Seq<(PagedCacheLayout, int)>,
    /// The stores of the session, and for each cache the store that its pages come from.
    pub stores: (Seq<StoreShape>, Seq<int>),
    /// How many records the session has seen finished.
    pub seen: nat,
    /// For each record, how many records had been seen finished when it was submitted.
    pub handed: Seq<nat>,
    /// For each outbox that waits to be read, its record and the index of its readback there.
    pub landed: Seq<(nat, int)>,
}

/// The ranges of the slots that the tickets of one record hold: the staging slots of its uploads,
/// the outboxes of its readbacks, then the host cache slots of its copies.
pub closed spec fn ticket_slot_ranges<B: Backend>(f: DeviceTickets<B>) -> Seq<DevRange> {
    let of = |t: B::Ticket| B::ticket_slot(&t)->Some_0.range;
    f.uploads@.map_values(|t: (usize, B::Ticket)| of(t.1)) + f.reads@.map_values(
        |t: (usize, B::Ticket)| of(t.1),
    ) + f.kept@.map_values(|t: (usize, B::Ticket)| of(t.1))
}

/// The ranges of the slots in use: those that submissions in flight hold, then the outboxes that
/// were not read yet.
pub closed spec fn busy_ranges<B: Backend>(
    out: Seq<InFlightSubmission<B>>,
    landed: Seq<FinishedReadback<B>>,
) -> Seq<DevRange> {
    let held = |x: InFlightSubmission<B>|
        x.tickets_by_record@.map_values(|f: DeviceTickets<B>| ticket_slot_ranges(f)).flatten();
    out.map_values(held).flatten() + landed.map_values(
        |x: FinishedReadback<B>| B::slot(&x.slot).range,
    )
}

/// With nothing in flight and no outbox to read, no slot is in use.
proof fn lemma_none_busy<B: Backend>()
    ensures
        busy_ranges::<B>(Seq::empty(), Seq::empty()).len() == 0,
{
    let held = |x: InFlightSubmission<B>|
        x.tickets_by_record@.map_values(|f: DeviceTickets<B>| ticket_slot_ranges(f)).flatten();
    assert(Seq::<InFlightSubmission<B>>::empty().map_values(held) =~= Seq::<
        Seq<DevRange>,
    >::empty());
    reveal_with_fuel(Seq::flatten, 1);
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// The verified startup.
    pub closed spec fn startup(&self) -> VerifiedStartup<'a, L, R, F, B, K> {
        self.startup
    }

    /// Borrows the verified startup.
    pub fn startup_ref(&self) -> (r: &VerifiedStartup<'a, L, R, F, B, K>)
        ensures
            *r == self.startup(),
    {
        &self.startup
    }

    /// The block tables as last submitted, for the check of a record. `None` once a call has
    /// failed.
    pub closed spec fn table(&self) -> PathTables {
        self.table
    }

    /// What a proof reads of the path. Opaque, since it is wide: the body of a call that writes
    /// fields reads it through `send`'s `lemma_view` and `lemma_moved`.
    #[verifier::opaque]
    pub closed spec fn view(&self) -> PathView<B, K> {
        let (o, n) = (self.startup, self.notes@);
        let from = o.opened_from();
        PathView {
            sides: self.sides,
            comms: self.comms@,
            graphs: self.graphs,
            replays: self.runs@,
            writers: self.writers@,
            fixed: fixed_of(self.covered.sides@),
            update: self.update,
            host: (o.host_kernel(), self.units@),
            side_indices: self.side_indices,
            opened: (
                o.spec_opened_plans(),
                ctx_of(
                    o.served(),
                    from.load_plan,
                    (
                        R::links(o.step_rule().words()),
                        leaf_shapes::<L::Ops, R>(o.step_rule(), from.row_shape),
                    ),
                ),
            ),
            load: loaded_weights(o.spec_opened_plans().spec_checked_checkpoint(), from.files),
            homes: self.homes,
            placed: n.placed,
            names: self.names,
            lists: n.lists,
            tables: n.tables,
            pools: n.pools,
            stores: n.stores,
            depth: self.depth as nat,
            free: self.free@,
            in_flight: self.out@,
            busy: busy_ranges(self.out@, self.landed@),
            landed: Seq::new(self.landed@.len(), |i: int| (n.landed[i], self.landed@[i])),
            ends: self.ends@,
            finished_at_submission: n.handed,
            finished_records: n.seen,
            next: self.next as nat,
        }
    }
}

} // verus!
