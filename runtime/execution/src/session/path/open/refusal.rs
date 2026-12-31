//! Why no path was opened. This is a module of its own because Verus generates undocumented
//! accessors for a variant with data, and only this module allows them.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use crate::session::homes::opened::AllocationRangesRefusal;
use crate::session::homes::reserved_pages::ReservedPagesRefused;
use crate::session::homes::pools::PoolRefused;
use crate::session::opened_plans::launches_bound::WriterRefused;
use crate::session::path::capture::PlansNotCaptured;
use crate::session::host_writes::placed::SourceUnplaced;
use crate::session::host_writes::SourceWritten;
use coral_runtime_table_checks::staged_facts::kept_block::step::BlockBuilderFault;
use coral_runtime_table_checks::staged_facts::record_writer::WriterFault;
use coral_runtime_table_checks::staged_facts::table_of::{CacheFault, StoreFault};
use coral_runtime_table_checks::staged_facts::table_open::TableFault;
use coral_runtime_runner::runner::plan_events::sources::SourceRefused;
use coral_runtime_runner::runner::side_indices::IndicesRefused;
use coral_plan_ir::refusal::Refusal;
use coral_plan_dataflow::copy_numbers::NoNumbers;
use coral_runtime_plugin::plugin::arena::ArenaRefused;
use coral_runtime_plugin::plugin::backend::Fault;
use vstd::prelude::*;

verus! {

/// Why a deployment that asks for places in the host cache has no plans to offload and restore. It
/// is refused at startup: otherwise a request would wait forever, and nothing would say why.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NoOffloadPlans {
    /// The kinds of places in the host cache are not one for each store of pages, followed by one
    /// for the recurrent states if the model keeps any.
    Kinds {
        /// How many kinds there are.
        kinds: usize,
    },
    /// The model's stores of pages are not the ones that the host cache can hold: one that keeps
    /// every page and, only if the model keeps no recurrent state, a second one that is read
    /// through a window.
    Stores {
        /// How many stores of pages there are.
        stores: usize,
    },
    /// Two stores of pages use one block table, so it would be unknown whose pages a copy moves.
    SharedTable {
        /// The second of them, in the session's order.
        store: usize,
    },
    /// The model keeps recurrent states in more than one store.
    States {
        /// How many such stores there are.
        stores: usize,
    },
    /// No plan offloads a page of this store, or no plan offloads a state.
    Out {
        /// The store, in the session's order. `None`: a state.
        store: Option<usize>,
    },
    /// A copy of the offload plan `plan` is of no page that the plan names, or of two, or a place
    /// in the host cache has no piece of its length left on its GPU.
    Piece {
        /// The plan.
        plan: usize,
    },
    /// No fact says what the copy of plan `plan` moves that fills or reads its buffer `buffer` in
    /// the host's memory.
    UndescribedCopy {
        /// The plan.
        plan: u64,
        /// The buffer.
        buffer: u64,
    },
    /// No plan restores a page of this store, and of no other, from what the offload plans leave;
    /// or no plan restores a state.
    Back {
        /// The store, in the session's order. `None`: a state.
        store: Option<usize>,
    },
}

/// Why no path was opened. Nothing was submitted.
#[derive(Debug)]
pub enum PathRefused {
    /// The depth is zero, or so large that the slots cannot be counted.
    Depth,
    /// Plan `plan` has no home for allocation `alloc`, or the home is on another device or does not
    /// exist.
    Home { plan: usize, alloc: usize },
    /// Buffer `buffer` of plan `plan` holds the units of a cache or of a state, and has no home of
    /// its own, or its units have two lengths (`build_host_cache_kinds`).
    CacheUnit { plan: usize, buffer: u64 },
    /// Home `home` has no byte, and no device allocates zero bytes. An empty allocation needs a
    /// home of at least one byte.
    EmptyRange { home: usize },
    /// Home `home` was requested on row `row` of the device table, which is not a GPU.
    RangeOnNoGpu { home: usize, row: u64 },
    /// The update plans of a block table are wrong, or a plan uses the table in another way
    /// (`open_table`).
    Table(TableFault),
    /// The sizes of a block table do not make a table (`BlockTable::open`).
    TableSize,
    /// Plan `plan` is listed as an update plan of a block table, but runs steps or loads the
    /// weights.
    UpdateKind { plan: usize },
    /// Plan `plan` is an update plan of two block tables: a run for one could change the other.
    UpdateTwice { plan: usize },
    /// Buffer `buffer`, a GPU's copy of a block table, is also a copy of another table, or shares
    /// an allocation with one.
    TableTwice { buffer: usize },
    /// A cache's facts find its pages in the table of another store, or belong to no known cache
    /// (`check_caches_on`).
    CacheTable(CacheFault),
    /// The records of plan `plan` find a store's pages in the table of another one
    /// (`check_stores_on`), or a plan that only proposes tokens does not find its pages in the
    /// first table (`check_passes_on`).
    PlanTables { plan: usize, why: StoreFault },
    /// Plan `plan` only proposes tokens, and its block leaves a fact of its copies open that the
    /// first block table does not decide (`check_facts_placed`), or it reads rows of earlier
    /// records through another page table (`check_first_on`).
    PassTable { plan: usize, why: WriterFault },
    /// Plan `plan` only proposes tokens and loads `loads` pages at the front of a buffer at a place
    /// that no word gives. The store of these pages reserves only `kept` of them, so a request may
    /// hold the others (`passes_aside`).
    PassFront { plan: usize, loads: u32, reserved: u32 },
    /// The caches of the plans are refused (`caches_of`).
    Caches(Refusal),
    /// Some cache has no store.
    Stores,
    /// Plan `plan` copies, and what it reads on the GPU does not follow from numbers that a record
    /// can write (`copy_numbers`).
    CopyNumbers { plan: usize, why: NoNumbers },
    /// Plan `plan` copies pages of two stores, but one record names pages of only one.
    CopyOfTwoStores { plan: usize },
    /// Kind `kind` has no place in the host cache, or the places have more slots than can be
    /// numbered (`build_host_cache_kinds`). The kinds are the stores of pages in their order, then
    /// the states.
    HostCachePlaces { kind: usize, places: u32 },
    /// Plan `plan` moves `needs` pieces of one length through the host's memory, and there are only
    /// `has` slots for them, so no record of it could be submitted. The start asked for fewer
    /// places than the plan has pages, or for none.
    TooFewSlots { plan: usize, needs: usize, has: usize },
    /// The start asked for places in the host cache, and the plans cannot offload and restore
    /// (`find_offload_plans`).
    Offload(NoOffloadPlans),
    /// The store of cache `cache` names a table that the session does not have, or one whose words
    /// name pages of another pool.
    TablePool { cache: usize },
    /// A cache's buffer does not hold its store's units (`check_pools`).
    Pool(PoolRefused),
    /// The pages that a store reserves do not cover the loads of the plans that depend on the plan
    /// alone (`check_reserved_pages`).
    ReservedPages(ReservedPagesRefused),
    /// It is not determined where an event of plan `plan` reads on the host (`plan_sources`).
    Sources { plan: usize, why: SourceRefused },
    /// Event `event` of plan `plan` copies through a host buffer for which no slot can stand: its
    /// length is not a constant of the plan, it is not alone in its allocation, or another event
    /// uses it too.
    Copy { plan: usize, event: usize },
    /// The load plan has a readback. Nothing reads its outboxes, and none is counted for it.
    LoadReads,
    /// The host units of plan `plan` run on no host of the deployment.
    HostRow { plan: usize },
    /// The writer of plan `plan`'s inbox block is refused (`open_block_writer`).
    Writer { plan: usize, why: WriterFault },
    /// Plan `plan` runs tokens, and its blocks cannot be written (`BlockBuilder::open`). A block of
    /// such a plan is never read back, so there is no other way to serve it.
    Block { plan: usize, why: BlockBuilderFault },
    /// A kernel of plan `plan` needs tables that a plugin writes, and the plugin does not serve the
    /// plan, or a launch is not bound to these tables and to the states of its own layer
    /// (`writer_of`).
    PluginTables { plan: usize, why: WriterRefused },
    /// The sizes of plan `plan`'s memory have no value.
    Sizes { plan: usize },
    /// The load is the deployment's only plan: no other plan's count would cover the load's slots.
    LoadAlone,
    /// A GPU takes slots of `len` bytes in one direction on two hosts, but the counts do not
    /// name the host.
    TwoRows { gpu: u64, len: u64 },
    /// A staging slot of GPU `gpu` would lie on host `host`, which is not the GPU's home
    /// host, where the runner fills it.
    SlotRow { gpu: u64, host: u64 },
    /// In plan `plan`, event `event` takes the staging slot that fill `fill` left on top, before
    /// the upload that uses this fill.
    FillOrder { plan: usize, fill: usize, event: usize },
    /// A fill of plan `plan` does not read on the home host of the GPU for which it fills a
    /// slot (`check_plan_list`).
    FillOffHomeHost { plan: usize },
    /// Plan `plan` reads an output on the home host of a GPU, where fills would come between
    /// a record and its read (`reads_off_homes`).
    ReadOnHomeHost { plan: usize },
    /// The host's memory for slots and outboxes was refused, all of it or one slot
    /// (`ArenaRefused::TooLarge` has the bytes needed and the bound in the session's settings). Or
    /// the arena refused a handle, a side or a range.
    Memory(ArenaRefused),
    /// GPU `gpu`, an index in the device table, refused a home of `asked` bytes, and `fault` is its
    /// answer. The path needs `needed` bytes there in all, and the GPU had given `given` of them.
    /// How many bytes it could give in all is unknown here: at least `given`, and less than `given
    /// + asked` if the fault says that there is no room.
    GpuMemory { gpu: u64, needed: u64, given: u64, asked: u64, fault: Fault },
    /// No address is left for an inbox.
    AddressesExhausted,
    /// The homes do not fit the plans.
    Homes(AllocationRangesRefusal),
    /// A host buffer that its plan never writes is no inbox.
    Source(SourceUnplaced),
    /// An event of a plan writes a host buffer whose home is an inbox's or a weight's.
    Written(SourceWritten),
    /// Plan `plan` may store into its buffer `buffer`, which lies at the home of a GPU's block
    /// table, or the buffer has no home.
    TableRangeWritten { plan: usize, buffer: usize },
    /// The numbers of the devices and hosts are refused (`side_indices`).
    Rows(IndicesRefused),
    /// The graphs of the plans were not made, or a GPU accepts a launch in no record
    /// (`capture_plans`).
    Capture(PlansNotCaptured),
    /// A buffer of plan `plan` was captured at another place than its home (`find_moved_plan`).
    Moved { plan: usize },
}

} // verus!
