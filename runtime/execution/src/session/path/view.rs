//! **What a proof reads of a path** (`PathView`), and which of its records load weights
//! (`is_load_record`).
use crate::session::homes::opened::SessionAllocations;
use crate::session::host_writes::SessionPlaces;
use crate::session::opened_ok::OpenCtx;
use crate::session::opened_plans::OpenedPlans;
use crate::session::path::{InFlightSubmission, PlanRuns};
use crate::session::pinned_ingress::LoadedWeights;
use coral_collections::ragged::Ragged;
use coral_collections::nested_lists::NestedLists;
use coral_runtime_table_checks::staged_facts::record_group::{StepTableUpdate, TableState};
use coral_runtime_table_checks::staged_facts::kept_block::step::BlockBuilderPlan;
use coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter;
use coral_runtime_table_checks::staged_facts::table_open::UpdatePlan;
use coral_runtime_runner::runner::event_work::SideIndices;
use coral_runtime_runner::runner::record::between::FinishedReadback;
use coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission};
use coral_runtime_runner::runner::record::TransferSlots;
use coral_runtime_runner::runner::sides::replay::RunGraph;
use coral_runtime_runner::runner::sides::Sides;
use coral_runtime_session_tables::ids::StoreShape;
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayout;
use coral_runtime_plugin::plugin::backend::{Backend, DevRange, HostKernel};
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use coral_runtime_plugin::plugin::open::SealedCommunicatorsView;
use crate::session::path::ends::QueueEnds;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::run::written::SubmittedInvocation;
use vstd::prelude::*;

verus! {

/// What a path submitted: the records, the host reads, and what each plan invocation is written
/// from.
pub type PathLists = (
    Seq<InvocationSubmission<'static>>,
    Seq<LoggedHostRead>,
    Seq<SubmittedInvocation>,
);

/// **The path's block tables**, as `PathParts::table` gives them. `None` once a call failed. Code
/// that only passes them on uses this type, so nothing outside `path` depends on the number of
/// tables.
pub type PathTables = Option<TableState>;

/// **One block table of a path**: what was fixed when the path opened, and what was noted since.
pub ghost struct TableNotes {
    /// Its rows, and the entries of a row.
    pub shape: (int, int),
    /// The number of pages of the pool that its words name: the units of its store.
    pub page_count: int,
    /// What each submission did to it, the token record that this preceded, and the first record of
    /// the submission's own runs.
    pub notes: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
}

/// **What a proof reads of a path.** A list by device has an entry for each GPU of the deployment.
pub ghost struct PathView<B: Backend, K: HostKernel<B>> {
    /// The handles and hosts. `sides.live()`: no call has failed.
    pub sides: Sides<B>,
    /// Each handle's communicator, by device.
    pub comms: SealedCommunicatorsView<B>,
    /// Every captured graph, by device.
    pub graphs: NestedLists<RunGraph<B>>,
    /// How the records of each plan replay, by plan.
    pub replays: Seq<PlanRuns>,
    /// The writer of each plan's inbox block, by plan.
    pub writers: Seq<Option<PlanBlockWriter>>,
    /// What each plan's side keeps from record to record: a record that is opened before a wait is
    /// closed over the same.
    pub fixed: Seq<Option<BlockBuilderPlan>>,
    /// The update plans of each block table, as they were read at startup.
    pub update: Ragged<UpdatePlan>,
    /// The host kernel and its units.
    pub host: (K, Seq<K::Unit>),
    /// The device and the host of each row of the device table.
    pub side_indices: SideIndices,
    /// The plans as they were opened, and what they were opened with.
    pub opened: (OpenedPlans<K::Unit>, OpenCtx),
    /// What startup fixed about the weights.
    pub load: LoadedWeights,
    /// The homes, now and at startup.
    pub homes: SessionAllocations,
    /// Where each record's buffers were.
    pub placed: SessionPlaces,
    /// The names of everything that the host units read, each with its bytes.
    pub names: HostAddresses,
    /// The records, the host reads, and what each plan invocation is written from.
    pub lists: PathLists,
    /// The block tables, one for each store whose units the GPU looks up.
    pub tables: Seq<TableNotes>,
    /// Every cache of the session, with the number of units of its store. There is one list, since
    /// every plan holds every cache.
    pub pools: Seq<(PagedCacheLayout, int)>,
    /// The stores of the session, and for each cache the store that its pages belong to.
    pub stores: (Seq<StoreShape>, Seq<int>),
    /// How many submissions may be in flight at once.
    pub depth: nat,
    /// The free slots, by device.
    pub free: Seq<TransferSlots<B>>,
    /// The submissions in flight, the oldest first.
    pub in_flight: Seq<InFlightSubmission<B>>,
    /// The ranges of the slots in use: those that submissions in flight hold, and the outboxes not
    /// read yet.
    pub busy: Seq<DevRange>,
    /// The outboxes that the host has yet to read, in order: the record and the index of its
    /// readback, and the slot with its evidence.
    pub landed: Seq<((nat, int), FinishedReadback<B>)>,
    /// The newest end that was seen on the steps' queue and on the copies' queue. A record's first
    /// events hold the one of the other queue.
    pub ends: QueueEnds,
    /// For each record, how many records had been seen finished (`seen`) when it was submitted.
    pub finished_at_submission: Seq<nat>,
    /// **How many records the session saw finished**: every part of every record below it is in its
    /// row's log, and that row has a `Saw` at or after it.
    pub finished_records: nat,
    /// The next record's number.
    pub next: nat,
}

/// By plan, what is kept of its writer's side, and its writer: all that an open record depends on
/// (`OpenedInvocation::open_for`).
pub type KeptSides = (Seq<Option<BlockBuilderPlan>>, Seq<Option<PlanBlockWriter>>);

impl<B: Backend, K: HostKernel<B>> PathView<B, K> {
    /// What an open record depends on. No call of the path changes it.
    // verus-lint: allow(no-new-open-spec): a pair of two fields
    pub open spec fn kept_sides(self) -> KeptSides {
        (self.fixed, self.writers)
    }

    /// The rows of each block table and its entries per row, from which the slots are counted.
    // verus-lint: allow(no-new-open-spec): one map
    pub open(super) spec fn shapes(self) -> Seq<(int, int)> {
        self.tables.map_values(|t: TableNotes| t.shape)
    }
}

/// **Record `k` loads the weights.** Only this definition says which record does: record 0. It
/// differs from `host_writes::placed::is_load`, which says that a plan is the load plan.
// verus-lint: allow(no-new-open-spec): one comparison, which every clause about the load reads as stated
pub open spec fn is_load_record(_d: Deployment, k: int) -> bool {
    k == 0
}

} // verus!
