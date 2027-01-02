//! **How a path is opened**, in two steps. `ReadyPath::check` refuses by name every plan and every
//! size that does not fit, before any device is asked for anything. It finds where each event reads
//! on the host, the slots that each record takes, the writer of each block, the plans of the block
//! tables, and the caches. `PathParts::open` takes the opened devices, checks what only they can
//! say (each GPU's own host), asks for all memory, and captures the plans' graphs. It
//! returns a path in which all groups hold (`groups::path_state`), on any number of GPUs.
//!
//! **The number of slots follows from the plans and the depth** (`sizes`), so no caller can give
//! too few. Every slot is a home of the session, and each host buffer of a plan has the home that
//! is made here for it. The GPUs' homes are the caller's proposal
//! (`place::place_allocation_ranges`); they are checked, not trusted.
//!
//! **A refusal leaves no device open.** Once there are `Sides`, they go through the one teardown.
//! Before that, the arena or this module closes the handles. The refusal says how the teardown
//! ended, and that it was for the devices that were given (`closes`).
#![allow(
    clippy::result_large_err,
    reason = "a startup is refused once, and its refusal names all that it found"
)]
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use crate::session::opened_plans::launches_bound::hints_of;
use crate::session::homes::kept::Ragged;
use crate::session::homes::opened::SessionAllocations;
use crate::session::homes::reserved_pages::check_reserved_pages;
use crate::session::homes::pools::check_pools;
use crate::session::homes::AllocationRange;
use crate::session::host_writes::check_sources_unwritten;
use crate::session::host_writes::placed::check_sources_placed;
use crate::session::opened_ok::OpenCtx;
use crate::session::opened_plans::OpenedPlans;
use crate::session::startup::VerifiedStartup;
use crate::session::path::capture::capture_plans;
use crate::session::path::host_cache_slot_changes::HostCacheSlotTable;
use crate::session::path::frozen::find_moved_plan;
use crate::session::path::prepare::{check_plan_list, reads_off_homes};
use crate::session::path::take::PlanTakes;
#[cfg_attr(not(verus_keep_ghost), allow(unused_imports, reason = "a ghost type"))]
use crate::session::path::PathNotes;
#[cfg(verus_keep_ghost)]
use crate::session::path::ends::QueueEnds;
use crate::session::path::{PathParts, PlanRuns};
use checked::check_plans;
use coral_collections::nested_lists::NestedLists;
use coral_runtime_table_checks::staged_facts::block_table::BlockTable;
use coral_runtime_table_checks::staged_facts::kept_block::step::BlockBuilder;
use coral_runtime_table_checks::staged_facts::record_group::TableState;
use coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter;
use coral_runtime_table_checks::staged_facts::table_open::UpdatePlan;
use coral_runtime_table_checks::staged_facts::FactScratch;
use coral_runtime_runner::runner::event_work::SideIndices;
use coral_runtime_runner::runner::side_indices::side_indices;
use coral_runtime_runner::runner::sides::replay::RunGraph;
use coral_runtime_runner::runner::sides::teardown::teardown;
use coral_runtime_runner::runner::sides::Sides;
use coral_runtime_session_tables::ids::StoreShape;
use copies::{open_copies, plans_that_copy, CopyPlans};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lemma_plan_rule_facts, readout_facts};
#[cfg(verus_keep_ghost)]
use copies::copies_over;
use coral_plan_ir::data::DeploymentData;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_plan_dataflow::kept_cache_writes::{caches_of, PagedCacheLayout};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayoutData;
use coral_runtime_plugin::plugin::backend::{Backend, FaultAt, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::close::Closed;
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use coral_runtime_plugin::plugin::joined::SealedCommunicators;
use coral_runtime_plugin::plugin::open::{SealedCommunicatorsView, OpenedDevices, OpenedParts};
use coral_runtime_plugin::plugin::StepRule;
use devices::{handle_rows, build_sides_with_memory, HandleRows, SidesAtOpen};
use homes::allocation_ranges_of_plans;
use memory::{check_stage_rows, no_slots};
use sizes::{
    check_device_ranges, check_not_alone, check_slot_hosts, copying_of, needs_of, load_only_slots,
    pools_of, with_table_slots, SlotNeed,
};
use crate::session::path::outs::Outs;
use table_home::check_table_ranges_unshared;
use tables::{check_pages, check_tabled, open_tables, OpenTables};
use crate::session::path::covered::CoveredPlans;
#[cfg(verus_keep_ghost)]
use crate::session::path::covered::{
    fixed_of, lemma_sides_moved, sides_match_plans, sides_right, sides_tied,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::session::homes::opened::host_row,
    crate::session::homes::reserved_pages::{
        reserved_pages_right, lemma_reserved_pages_right_moved,
    },
    crate::session::homes::pools::{pools_den, pools_fit},
    crate::session::host_writes::{placed::unwritten_placed, sources_unwritten},
    crate::session::made_homes::{ranges_given_by_handles, lemma_homes_in_grown, lemma_host_home},
    crate::session::opened::{leaf_shapes, CheckedLoadPlan},
    crate::session::opened_ok::{ctx_of, opened_ok},
    crate::session::opened_plans::units_listed,
    crate::session::path::calls::open_gives,
    crate::session::path::capture::{lemma_only_same, lemma_plans_listed, only_graphs},
    crate::session::path::frozen::runs_home,
    crate::session::path::graphs::records_replayed,
    crate::session::path::ends::lemma_ends_open,
    crate::session::path::groups::*,
    coral_runtime_runner::runner::record::between::lemma_rests_open,
    crate::session::path::each_table::{
        lemma_tables_new, pages_tabled, pools_on_tables, initial_table_notes,
    },
    crate::session::path::table_slots::{sizes_are, SlotCountInputs},
    crate::session::path::host_cache_slots::host_cache_slots_fresh,
    crate::session::path::host_cache_slot_changes::lemma_host_cache_table_at_start,
    host_cache_slots_made::{host_cache_slot_is_new, kept_right},
    crate::session::path::slots::in_flight_tickets::path_slots_valid,
    crate::session::path::prepare::lists_ready,
    crate::session::path::InFlightSubmission,
    checked::{
        leaves_found, lemma_leaves_moved, lemma_no_outbox, lemma_plan_facts,
        host_requirements_checked, plans_checked,
    },
    coral_runtime_table_checks::staged_facts::record_group::lemma_tables_of,
    coral_runtime_runner::runner::record::between::FinishedReadback,
    coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission},
    coral_runtime_runner::runner::record::TransferSlots,
    coral_runtime_runner::runner::side_indices::{
        device_ids, host_ids, lemma_indices_right, indices_right,
    },
    coral_runtime_runner::runner::runs::only_captured,
    coral_runtime_runner::runner::sides::teardown::graphs_owned,
    coral_runtime_plugin::plugin::backend::DevRange,
    coral_runtime_plugin::plugin::close::at_rest,
    coral_runtime_plugin::plugin::host_sources::ranges_below,
    coral_runtime_plugin::plugin::open::tokens_right,
    coral_spec::execution::memory::DeviceId,
    coral_spec::execution::run::written::SubmittedInvocation,
    devices::{lemma_asks_listed, rows_read, sides_made},
    ended::{lemma_sides_closed, lemma_sides_same},
    fresh::*,
    homes::slots_have_ranges,
    memory::{
        handle_gave_memory, handles_gave_memory, lemma_slots_kept, slot_is_new, slot_place,
        slots_made, stages_home,
    },
    ready::{gpus_there, lemma_gpus_stay, lemma_gpus_there, lemma_plans_ready, ReadyAtOpen},
    sizes::{
        asked_of_gpus, range_indices_valid, lemma_proposed_more, copying_are, need_placed,
        needs_enough, plans_counted, takes_listed,
    },
    crate::session::path::take::takes_asked,
    slots_at_open::lemma_slots_fresh,
    tables::{
        lemma_tabled_moved, lemma_tables_fit, lemma_tables_moved, table_pools, table_shapes,
        tables_fresh, tables_opened,
    },
};

pub use crate::session::path::place::AllocationRangeRequest;
#[cfg(verus_keep_ghost)]
pub use ended::{
    closed_or_fault, closes, lemma_closes_same, lemma_devices_back, lemma_devices_same,
    lemma_devices_session, lemma_devices_trans, lemma_rest_closes, same_closed, same_devices,
};
pub use refusal::PathRefused;

mod checked;
pub mod copies;
pub mod copies_say;
mod devices;
pub mod ended;
pub mod host_cache;
mod host_cache_slots_made;
pub mod host_cache_slot_order;
mod fresh;
mod homes;
mod memory;
mod ready;
pub mod refusal;
mod sizes;
mod slots_at_open;
mod table_home;
mod tables;
pub mod offload_layout;
pub mod offload_plans;

verus! {

/// For each block table its number of rows and the entries of a row, and how many pages the words
/// of each may name.
type TableShapesAndPages = (Seq<(int, int)>, Seq<int>);

/// The caches, each with the units of its store, and the stores, with the store of each cache.
type CachesAndStores = (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>));

/// What the plans do not say about a path's memory. Plain code proposes it, and startup checks it
/// and refuses by name.
pub struct PathSizes {
    /// The GPUs' homes.
    pub homes: Vec<AllocationRangeRequest>,
    /// For each plan, the home of each allocation. The entry of an allocation on a host is
    /// not read, since the path makes its home. An entry past the plan's allocations is not read
    /// either.
    pub allocation_homes: Ragged<usize>,
    /// The most bytes of host memory that may be pinned, the places in the host cache included.
    pub limit: u64,
    /// The block tables with which the session starts, each with the plans of its records. A store
    /// names its table by the index here.
    pub tables: Vec<TableSizes>,
    /// The engine's stores, and for each cache that the plans keep (`caches_of`) the store that its
    /// pages come from.
    pub stores: (Vec<StoreShape>, Vec<usize>),
    /// How many submissions that are no copies may be in flight at once, at least one.
    pub depth: usize,
    /// Launches may run at one time in the captured graphs of the plans whose records have at most
    /// so many batch tokens. 0: every graph is a chain. It changes how fast a step is and nothing
    /// that is proved: each graph keeps the plan's order.
    pub side_by_side_tokens: u64,
    /// The places in the host cache that the startup asks for. `None`: there are none, and nothing
    /// is pinned for them.
    pub host_cache: Option<host_cache::HostCacheRequest>,
}

/// The numbers of one block table. Startup makes the table from them, so it need not trust one.
pub struct TableSizes {
    /// The plans of its records.
    pub plans: Vec<usize>,
    /// How many pages the pool has that its words name.
    pub page_count: u32,
    /// Its number of rows, and the entries of a row.
    pub size: (usize, usize),
}

/// **A startup whose plans fit a path**: everything that can be refused before a device gives
/// memory was checked.
pub struct ReadyPath<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> {
    startup: VerifiedStartup<'a, L, R, F, B, K>,
    homes: Vec<AllocationRangeRequest>,
    of: Ragged<usize>,
    limit: u64,
    tables: Vec<BlockTable>,
    update: Ragged<UpdatePlan>,
    /// For each table, its number of rows and the entries of a row.
    sizes: Vec<(usize, usize)>,
    depth: usize,
    side_by_side_tokens: u64,
    takes: Vec<PlanTakes>,
    writers: Vec<Option<PlanBlockWriter>>,
    /// By plan, what writes its blocks.
    covered: Vec<Option<BlockBuilder<L::Writer, L::Table>>>,
    slots: Vec<SlotNeed>,
    /// What the places in the host cache consist of. Empty: there are none.
    host_cache: Vec<host_cache::HostCacheKind>,
    /// How many copies to the host's memory and back may be in flight at once.
    max_copies_in_flight: usize,
    /// The caches, each with the units of its store, and the stores.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read only by specifications"))]
    pools: Ghost<CachesAndStores>,
}

/// Why no path was opened, and what happened to the devices.
pub struct PathOpenFailure {
    /// What was refused.
    pub why: PathRefused,
    /// How the teardown ended: each device was waited for and its communicator destroyed, or the
    /// first fault, after which the handles were given up.
    pub teardown: Result<Closed, FaultAt>,
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> ReadyPath<'a, L, R, F, B, K> {
    /// Only `check` makes one, so its checks hold.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        let (o, raw, load) = (
            self.startup.spec_opened_plans(),
            self.startup.served().raw(),
            self.startup.opened_from().load_plan,
        );
        &&& o.units_own() && self.depth >= 1 && raw.plans@.len() > 1 && range_indices_valid(
            raw,
            self.of,
            self.homes@.len(),
        )
        &&& plans_checked(raw, load, o.spec_hosts().len(), self.takes@) && writers_right(
            raw,
            o.spec_plans(),
            self.writers@,
        ) && leaves_found(raw, o.spec_plans(), self.takes@)
        &&& self.covered@.len() == raw.plans@.len() && sides_match_plans(
            raw.contracts@,
            o.spec_plans(),
            self.writers@,
            self.covered@,
        ) && sides_tied::<L::Ops, R>(self.startup.step_rule(), fixed_of(self.covered@))
        &&& tables_opened(
            raw,
            load,
            o.spec_plans(),
            self.update,
            self.shapes(),
            self.table_page_counts(),
        )
        &&& tables_fresh(self.tables@) && sizes_are(self.sizes@, self.shapes())
        &&& plans_counted((raw, load, self.shapes()), self.slots@, self.depth as nat)
            && asked_of_gpus(raw, self.homes@, self.slots@)
        &&& pools_fit(raw, self.pools@.0) && pools_sized(self.pools@.0, self.pools@.1)
            && pools_whole(raw, self.pools@.0)
        &&& pools_on_tables(self.pools@.0, self.pools@.1, self.table_page_counts())
        &&& pages_tabled(raw, o.spec_plans(), self.pools@, self.update, self.shapes())
            && reserved_pages_right(
            self.startup.served().d(),
            o.spec_plans(),
            self.pools@.0,
            self.pools@.1,
        )
    }

    /// The verified startup.
    pub closed spec fn spec_startup(&self) -> VerifiedStartup<'a, L, R, F, B, K> {
        self.startup
    }

    /// For each block table, its number of rows and the entries of a row.
    pub closed spec fn shapes(&self) -> Seq<(int, int)> {
        table_shapes(self.tables@)
    }

    /// For each table, how many pages its words may name.
    pub closed spec fn table_page_counts(&self) -> Seq<int> {
        table_pools(self.tables@)
    }

    /// The caches, each with the units of its store.
    pub closed spec fn spec_cache_page_counts(&self) -> Seq<(PagedCacheLayout, int)> {
        self.pools@.0
    }

    /// The engine's stores, and for each cache that the plans keep the store that its pages come
    /// from.
    pub closed spec fn stores(&self) -> (Seq<StoreShape>, Seq<int>) {
        self.pools@.1
    }

    /// How many submissions that are no copies may be in flight at once.
    pub closed spec fn depth(&self) -> nat {
        self.depth as nat
    }

    /// The most bytes of host memory that the path may pin.
    pub closed spec fn limit(&self) -> nat {
        self.limit as nat
    }

    /// **Checks that the plans of `startup` fit a path of the sizes `sizes`.** It asks no device
    /// for anything.
    ///
    /// It also returns what a record of each plan that copies writes, which the session needs and
    /// the path does not.
    pub fn check(startup: VerifiedStartup<'a, L, R, F, B, K>, sizes: PathSizes) -> (r: Result<
        (Self, CopyPlans),
        PathRefused,
    >)
        requires
            startup.spec_opened_plans().units_own(),
        ensures
            r matches Ok(x) ==> x.1.over() == copies_over::<L>(
                startup.served().raw(),
                startup.served().keys().parts,
                x.0.spec_cache_page_counts(),
                x.0.stores(),
            ),
            r matches Ok(x) ==> x.0.spec_startup() == startup && x.0.depth() == sizes.depth
                && x.0.limit() == sizes.limit,
            r matches Ok(x) ==> x.0.shapes() == sizes.tables@.map_values(
                |t: TableSizes| (t.size.0 as int, t.size.1 as int),
            ),
            r matches Ok(x) ==> x.0.table_page_counts() == sizes.tables@.map_values(
                |t: TableSizes| t.page_count as int,
            ),
            r matches Ok(x) ==> x.0.stores() == (
                sizes.stores.0@,
                sizes.stores.1@.map_values(|s: usize| s as int),
            ),
    {
        startup.facts();
        let d = startup.deployment().data();
        startup.deployment().rule_facts();
        proof {
            lemma_plan_rule_facts::<L>(startup.served().raw(), startup.served().keys());
        }
        let load = load_of(&startup);
        let at = Ghost((startup_open_context(&startup), startup.host_kernel()));
        let side_by_side_tokens = sizes.side_by_side_tokens;
        let (homes, of, limit, stores, depth) = (
            sizes.homes,
            sizes.allocation_homes,
            sizes.limit,
            sizes.stores,
            sizes.depth,
        );
        let asked = sizes.host_cache;
        if depth == 0 {
            return Err(PathRefused::Depth);
        }
        check_not_alone(d)?;
        check_device_ranges(d, &of, homes.as_slice())?;
        let mut steps: u64 = 0;
        proof {
            lemma_opened_len::<B, K>(startup.spec_opened_plans(), at@.0, at@.1);
        }
        let opened = open_tables(
            d,
            startup.plans(),
            sizes.tables.as_slice(),
            load,
            startup.deployment().events(),
            &mut steps,
        )?;
        let caches = match caches_of(d, &mut steps) {
            Ok(cs) => cs,
            Err(why) => return Err(PathRefused::Caches(why)),
        };
        check_tabled(
            d,
            startup.plans(),
            (&caches, &stores),
            &opened,
            Ghost(load as int),
            startup.deployment().events(),
            &mut steps,
        )?;
        let ghost cs = caches@;
        let OpenTables { tables, update, sizes: table_sizes } = opened;
        let pools = pools_of(Ghost(*d), caches, &stores)?;
        assert(forall|i: int| 0 <= i < cs.len() ==> cs[i] == (#[trigger] pools@[i]).0) by {
            assert(forall|i: int|
                0 <= i < pools@.len() ==> pools@.map_values(|p: (PagedCacheLayoutData, u32)| p.0)[i]
                    == pools@[i].0);
        }
        if let Err(why) = check_pools(d, pools.as_slice()) {
            return Err(PathRefused::Pool(why));
        }
        proof {
            reveal(pools_sized);
            assert forall|c: int| 0 <= c < stores.1@.len() implies (#[trigger] stores.1@[c])
                < stores.0@.len() by {
                assert(0 <= stores.1@.map_values(|s: usize| s as int)[c] < stores.0@.len());
            }
        }
        let which = plans_that_copy(startup.plans(), d.plans.len());
        if let Err(why) = check_reserved_pages::<K::Unit>(
            d,
            which.as_slice(),
            pools.as_slice(),
            &stores,
            Ghost(startup.spec_opened_plans().spec_plans()),
        ) {
            return Err(PathRefused::ReservedPages(why));
        }
        let paged = check_pages(pools.as_slice(), &stores, tables.as_slice());
        paged?;
        let links = startup.links();
        let word = if links.fed {
            Some(links.input_node)
        } else {
            None
        };
        let hints = match hints_of::<L::Writer>(startup.arguments()) {
            Ok(hints) => hints,
            Err(why) => return Err(PathRefused::PluginTables { plan: 0, why }),
        };
        let (takes, writers, covered) = check_plans::<B, K, L::Writer, L::Table>(
            d,
            startup.plans(),
            load,
            (word, hints.as_slice(), startup.leaves_by_place()),
            at,
        )?;
        assert(sides_tied::<L::Ops, R>(startup.step_rule(), fixed_of(covered@))) by {
            reveal(sides_tied);
        }
        let of_v = Ghost((*d, load as int, table_shapes(tables@)));
        let copying = copying_of::<B, K>(d, startup.plans(), at, of_v);
        assert(copying@.len() == takes@.len()) by {
            reveal(copying_are);
            reveal(plans_checked);
        }
        check_slot_hosts(takes.as_slice(), copying.as_slice())?;
        proof {
            lemma_takes_listed(
                *d,
                load as int,
                startup.spec_opened_plans().spec_hosts().len(),
                takes@,
            );
            lemma_tables_fit(
                *d,
                load as int,
                startup.spec_opened_plans().spec_plans(),
                update,
                table_shapes(tables@),
                table_pools(tables@),
                table_sizes@,
            );
        }
        let slots = match needs_of(
            takes.as_slice(),
            &update,
            table_sizes.as_slice(),
            load,
            depth,
            copying.as_slice(),
            of_v,
        ) {
            Some(x) => x,
            None => return Err(PathRefused::Depth),
        };
        assert(asked_of_gpus(*d, homes@, slots@)) by {
            reveal(asked_of_gpus);
        }
        assert(forall|i: int|
            0 <= i < cs.len() ==> cs[i].den() == (#[trigger] pools_den(pools@)[i]).0);
        let seen = Ghost(
            (pools_den(pools@), (stores.0@, stores.1@.map_values(|s: usize| s as int))),
        );
        let copies_most = match &asked {
            Some(ask) => host_cache::copies_room(ask.max_pages_each_way, stores.0.len()),
            None => 0,
        };
        assert(of@.len() == d.plans@.len()) by {
            reveal(range_indices_valid);
        }
        let host_cache = match &asked {
            Some(ask) => host_cache::build_host_cache_kinds(
                d,
                &of,
                pools.as_slice(),
                (stores.1.as_slice(), stores.0.len()),
                ask,
            )?,
            None => Vec::new(),
        };
        let parts = &startup.deployment().key_forms().parts;
        let over = Ghost(copies_over::<L>(*d, *parts, seen@.0, seen@.1));
        proof {
            lemma_opened_len::<B, K>(startup.spec_opened_plans(), at@.0, at@.1);
            reveal(readout_facts);
        }
        let none = Vec::<bool>::new();
        let windows = match &asked {
            Some(ask) => ask.windows.as_slice(),
            None => none.as_slice(),
        };
        let copies = open_copies::<L>(
            d,
            which.as_slice(),
            pools.as_slice(),
            &stores,
            (parts, over),
            offload_layout::HostCacheLayout {
                takes: takes.as_slice(),
                kinds: host_cache.as_slice(),
                homes: homes.as_slice(),
                windows,
            },
            &mut steps,
        )?;
        Ok(
            (
                ReadyPath {
                    startup,
                    homes,
                    of,
                    limit,
                    tables,
                    update,
                    sizes: table_sizes,
                    depth,
                    side_by_side_tokens,
                    takes,
                    writers,
                    covered,
                    slots,
                    host_cache,
                    max_copies_in_flight: copies_most,
                    pools: seen,
                },
                copies,
            ),
        )
    }

    /// The verified startup.
    pub fn startup(&self) -> (r: &VerifiedStartup<'a, L, R, F, B, K>)
        ensures
            *r == self.spec_startup(),
    {
        &self.startup
    }
}

/// What the plans were opened from, in the form of the path's view.
spec fn startup_open_context<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(o: &VerifiedStartup<'_, L, R, F, B, K>) -> OpenCtx {
    ctx_of(
        o.served(),
        o.opened_from().load_plan,
        (
            R::links(o.step_rule().words()),
            leaf_shapes::<L::Ops, R>(o.step_rule(), o.opened_from().row_shape),
        ),
    )
}

/// The load plan's number, in the form that the groups use.
fn load_of<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(o: &VerifiedStartup<'_, L, R, F, B, K>) -> (load: usize)
    ensures
        load == o.opened_from().load_plan && load < o.served().raw().plans@.len(),
{
    o.facts();
    proof {
        reveal(CheckedLoadPlan::checked);
    }
    o.plans().checked_checkpoint().load()
}

/// What a path has besides its sides, once these are made.
struct Made {
    homes: SessionAllocations,
    side_indices: SideIndices,
    runs: Vec<PlanRuns>,
}

/// What `make` reads of the checked startup.
struct CheckedPathParts<
    'x,
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> {
    startup: &'x VerifiedStartup<'a, L, R, F, B, K>,
    of: &'x Ragged<usize>,
    update: &'x Ragged<UpdatePlan>,
    takes: &'x [PlanTakes],
    slots: &'x [SlotNeed],
    /// For each block table its number of rows and the entries of a row, and how many pages the
    /// words of each may name.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost, read only by proofs"))]
    shapes: Ghost<TableShapesAndPages>,
}

impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> CheckedPathParts<'_, '_, L, R, F, B, K> {
    /// The plans' data and the load plan's number.
    spec fn plans(self) -> (DeploymentData, int) {
        (self.startup.served().raw(), self.startup.opened_from().load_plan)
    }

    /// What was checked about them.
    #[verifier::opaque]
    spec fn right(self) -> bool {
        let (raw, load) = self.plans();
        &&& raw.plans@.len() > 1 && plans_checked(
            raw,
            load,
            self.startup.spec_opened_plans().spec_hosts().len(),
            self.takes@,
        )
        &&& tables_opened(
            raw,
            load,
            self.startup.spec_opened_plans().spec_plans(),
            *self.update,
            self.shapes@.0,
            self.shapes@.1,
        )
    }
}

/// **The homes that startup checked.** `list` is the first part of them, the homes that have
/// memory: the GPUs' homes and the slots.
#[verifier::opaque]
spec fn allocation_ranges_checked(
    of: (DeploymentData, int),
    update: Ragged<UpdatePlan>,
    shapes: Seq<(int, int)>,
    homes: SessionAllocations,
    list: Seq<AllocationRange>,
) -> bool {
    let (ats, made) = (homes.allocation_ranges_of_plans(), homes.at_open());
    &&& homes.fits(of.0) && homes.log().len() == 0 && list.is_prefix_of(made)
    &&& unwritten_placed(of.0, ats, made, Some(of.1 as usize)) && sources_unwritten(of.0, ats, made)
    &&& table_ranges_unshared(of, update, shapes, (ats, made))
}

/// Checks the homes against the plans.
fn check_plan_allocation_ranges<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(
    from: &CheckedPathParts<'_, '_, L, R, F, B, K>,
    names: &mut HostAddresses,
    memory: (Vec<AllocationRange>, Vec<usize>),
    devs: Ghost<Seq<B>>,
) -> (r: Result<SessionAllocations, PathRefused>)
    requires
        from.right() && range_indices_valid(from.plans().0, *from.of, memory.0@.len()),
        old(names).start() == old(names).next() && old(names).names().len() == 0,
        ranges_given_by_handles(from.plans().0, devs@, memory.0@) && memory.1@.len()
            == from.slots@.len(),
        forall|i: int, n: int|
            0 <= i < from.slots@.len() && 0 <= n < from.slots@[i].count ==> #[trigger] slot_place(
                (memory.0@, memory.1@),
                from.slots@,
                i,
                n,
            ),
    ensures
        final(names).names().len() == 0 && final(names).sid() == old(names).sid()
            && final(names).loaded() == old(names).loaded(),
        old(names).start() <= final(names).start(),
        r matches Ok(h) ==> {
            &&& allocation_ranges_checked(from.plans(), *from.update, from.shapes@.0, h, memory.0@)
            &&& h.follows(*final(names)) && ranges_given_by_handles(
                from.plans().0,
                devs@,
                h.at_open(),
            )
            &&& forall|q: int|
                0 <= q < from.takes@.len() ==> slots_have_ranges(
                    (from.plans().0, q),
                    h.at_open(),
                    h.of_plan(q),
                    #[trigger] from.takes@[q].takes@,
                )
        },
{
    from.startup.facts();
    from.startup.deployment().rule_facts();
    proof {
        lemma_plan_rule_facts::<L>(from.startup.served().raw(), from.startup.served().keys());
    }
    let d = from.startup.deployment().data();
    let opened = from.startup.plans().checked_checkpoint();
    let (load, weights) = (load_of(from.startup), opened.buffers());
    let (mut list, first) = memory;
    let ghost before = list@;
    proof {
        reveal(CheckedPathParts::right);
        reveal(range_indices_valid);
        reveal(plans_checked);
        assert forall|q: int| 0 <= q < d.plans@.len() implies takes_asked(
            (*d, q),
            (#[trigger] from.takes@[q]).takes@,
        ) by {
            assert(host_requirements_checked(
                *d,
                load as int,
                from.startup.spec_opened_plans().spec_hosts().len(),
                q,
                from.takes@[q],
            ));
            reveal(host_requirements_checked);
        }
    }
    let of = allocation_ranges_of_plans(
        d,
        from.of,
        (load, weights.as_slice()),
        from.takes,
        (from.slots, first.as_slice()),
        &mut list,
        names,
    )?;
    if let Err(why) = check_sources_placed(d, &of, list.as_slice(), Some(load)) {
        return Err(PathRefused::Source(why));
    }
    if let Err(why) = check_sources_unwritten(d, &of, list.as_slice()) {
        return Err(PathRefused::Written(why));
    }
    check_table_ranges_unshared::<K::Unit>(
        d,
        load,
        from.update,
        &of,
        list.as_slice(),
        Ghost((from.startup.spec_opened_plans().spec_plans(), from.shapes@)),
        from.startup.deployment().events(),
    )?;
    let ghost (ats, made) = (of, list@);
    let homes = match SessionAllocations::open(d, list, of, names, B::slot_grain()) {
        Ok(h) => h,
        Err(why) => return Err(PathRefused::Homes(why)),
    };
    proof {
        lemma_host_homes(*d, devs@, before, made, made.len() as int);
        assert(made.take(made.len() as int) =~= made);
        reveal(allocation_ranges_checked);
        assert forall|q: int| 0 <= q < from.takes@.len() implies slots_have_ranges(
            (*d, q),
            homes.at_open(),
            homes.of_plan(q),
            #[trigger] from.takes@[q].takes@,
        ) by {
            assert(homes.of_plan(q) == ats@[q]);
        }
    }
    Ok(homes)
}

/// The homes after those that have memory are all on hosts, where no handle gave anything.
proof fn lemma_host_homes<B: Backend>(
    raw: DeploymentData,
    devs: Seq<B>,
    list: Seq<AllocationRange>,
    made: Seq<AllocationRange>,
    n: int,
)
    requires
        ranges_given_by_handles(raw, devs, list) && list.is_prefix_of(made) && list.len() <= n
            <= made.len(),
        forall|i: int| list.len() <= i < made.len() ==> host_row(raw, (#[trigger] made[i]).device),
    ensures
        ranges_given_by_handles(raw, devs, made.take(n)),
    decreases n,
{
    if n == list.len() {
        assert(made.take(n) =~= list);
    } else {
        lemma_host_homes(raw, devs, list, made, n - 1);
        lemma_host_home(raw, devs, made.take(n - 1), made[n - 1]);
        assert(made.take(n) =~= made.take(n - 1).push(made[n - 1]));
    }
}

/// **Makes the homes, the row map, and the graphs of every plan.** After a refusal too, the sides
/// and the list of graphs are fit for the teardown. `depth.0`: how many submissions may be in
/// flight, which decides whether a plan with a collective needs a graph; `depth.1`:
/// `PathSizes::side_by_side_tokens`.
fn make<L: SessionLibrary, R: StepRule<L::Ops>, F: CheckpointFormat, B: Backend, K: HostKernel<B>>(
    from: &CheckedPathParts<'_, '_, L, R, F, B, K>,
    sides: &mut Sides<B>,
    names: &mut HostAddresses,
    memory: (Vec<AllocationRange>, Vec<usize>),
    graphs: &mut NestedLists<RunGraph<B>>,
    depth: (usize, u64),
    comms: Ghost<SealedCommunicatorsView<B>>,
) -> (r: Result<Made, PathRefused>)
    requires
        from.right() && range_indices_valid(from.plans().0, *from.of, memory.0@.len()),
        old(names).start() == old(names).next() && old(names).names().len() == 0,
        sides_new(from.plans().0.den(), *old(sides), comms@) && graphs_owned(
            *old(graphs),
            old(sides).devices(),
        ),
        ranges_given_by_handles(from.plans().0, old(sides).devices(), memory.0@) && memory.1@.len()
            == from.slots@.len(),
        forall|i: int, n: int|
            0 <= i < from.slots@.len() && 0 <= n < from.slots@[i].count ==> #[trigger] slot_place(
                (memory.0@, memory.1@),
                from.slots@,
                i,
                n,
            ),
    ensures
        final(sides).inv() && graphs_owned(*final(graphs), final(sides).devices())
            && tokens_right::<B>(comms@, final(sides).devices()),
        final(names).names().len() == 0 && final(names).sid() == old(names).sid(),
        final(names).loaded() == old(names).loaded() && old(names).start() <= final(names).start(),
        only_graphs((*old(sides), *final(sides)), (*old(graphs), *final(graphs))),
        r matches Ok(m) ==> {
            let (raw, s) = (from.plans().0, *final(sides));
            &&& s.live() && allocation_ranges_checked(
                from.plans(),
                *from.update,
                from.shapes@.0,
                m.homes,
                memory.0@,
            ) && m.homes.follows(*final(names))
            &&& ranges_given_by_handles(raw, s.devices(), m.homes.at_open()) && indices_right(
                m.side_indices,
                s,
            ) && m.side_indices.devices@.len() == raw.devices@.len()
            &&& graphs_right::<B, K>(
                raw,
                s.devices(),
                *final(graphs),
                m.runs@,
                from.startup.spec_opened_plans(),
            )
            &&& collectives_captured(raw, depth.0 as nat, m.runs@) && runs_home(
                raw,
                m.homes,
                m.runs@,
            )
            &&& forall|q: int|
                0 <= q < from.takes@.len() ==> slots_have_ranges(
                    (raw, q),
                    m.homes.at_open(),
                    m.homes.of_plan(q),
                    #[trigger] from.takes@[q].takes@,
                )
        },
{
    from.startup.facts();
    from.startup.deployment().rule_facts();
    proof {
        lemma_plan_rule_facts::<L>(from.startup.served().raw(), from.startup.served().keys());
    }
    let d = from.startup.deployment().data();
    let ghost (s0, g0) = (*sides, *graphs);
    proof {
        lemma_new_tokens(d.den(), s0, comms@);
        lemma_only_same(s0, g0);
        reveal(sides_new);
    }
    let homes = check_plan_allocation_ranges(from, names, memory, Ghost(s0.devices()))?;
    let (devices, hosts) = (sides.device_ids(), sides.host_ids());
    let side_indices = match side_indices(d.devices.len(), devices.as_slice(), hosts.as_slice()) {
        Ok(m) => m,
        Err(why) => return Err(PathRefused::Rows(why)),
    };
    proof {
        assert(devices@ =~= device_ids(s0) && hosts@ =~= host_ids(s0));
        lemma_indices_right(side_indices, s0, devices@, hosts@);
        reveal(allocation_ranges_checked);
        lemma_plans_listed::<F, L, B, K>(
            from.startup.spec_opened_plans(),
            from.startup.served(),
            from.startup.host_kernel(),
            from.startup.opened_from().load_plan,
            (from.startup.opened_from().files, from.startup.opened_from().pins),
            startup_open_context(from.startup).leaves,
        );
    }
    let runs = capture_plans::<B, K>(d, depth, from.startup.plans(), &homes, sides, graphs);
    proof {
        let s1 = *sides;
        reveal(only_graphs);
        lemma_captured_views(s0, s1);
        lemma_tokens_captured(s0, s1, comms@);
        lemma_homes_in_grown(*d, s0.devices(), s1.devices(), homes.at_open());
        assert(device_ids(s1) =~= device_ids(s0) && host_ids(s1) =~= host_ids(s0));
        lemma_indices_right(side_indices, s1, devices@, hosts@);
    }
    match runs {
        Ok(runs) => match find_moved_plan(d, &homes, runs.as_slice()) {
            None => Ok(Made { homes, side_indices, runs }),
            Some(plan) => Err(PathRefused::Moved { plan }),
        },
        Err(why) => Err(PathRefused::Capture(why)),
    }
}

/// Closes the devices after a refusal before there are sides and before the arena takes the
/// devices. The refusal says how that ended.
fn refuse<B: Backend>(d: &DeploymentData, parts: OpenedParts<B>, why: PathRefused) -> (r:
    PathOpenFailure)
    requires
        parts.right(d.den()),
    ensures
        closed_or_fault(parts.devs@, r.teardown),
{
    let teardown = parts.close(Ghost(d.den()));
    proof {
        if teardown is Ok {
            reveal(closes);
            reveal(at_rest);
        }
    }
    PathOpenFailure { why, teardown }
}

/// What the plans were opened from, the host kernel, the handles, and the kernel's units in the
/// session's list.
type OpenedPlanContext<B, K> = (OpenCtx, K, Seq<B>, Seq<<K as HostKernel<B>>::Unit>);

/// Checks what only the opened devices can say about the plans, before any memory is asked for: the
/// hosts of the fills and of the host reads.
fn check_devices<B: Backend, K: HostKernel<B>>(
    d: &DeploymentData,
    o: &OpenedPlans<K::Unit>,
    takes: &[PlanTakes],
    handle_devices: &HandleRows,
    at: Ghost<OpenedPlanContext<B, K>>,
) -> (r: Result<(), PathRefused>)
    requires
        opened_ok::<B, K>(*o, at@.0, at@.1) && at@.0.raw == *d && rows_read(at@.2, *handle_devices),
        takes@.len() == d.plans@.len(),
        forall|q: int|
            0 <= q < takes@.len() ==> (#[trigger] takes@[q]).host < o.spec_hosts().len()
                && o.spec_plans()[q].spec_host_units()[takes@[q].host as int].listed_in(at@.3),
    ensures
        r is Ok ==> reads_apart(*o, at@.2) && forall|q: int|
            0 <= q < takes@.len() ==> lists_ready(
                d.plans@[q].frame,
                o.spec_plans()[q],
                at@.2,
                at@.3,
                (#[trigger] takes@[q]).read_sources,
                takes@[q].host as int,
            ),
{
    proof {
        lemma_opened_len::<B, K>(*o, at@.0, at@.1);
    }
    let devs = Ghost(at@.2);
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && d.plans@.len() == takes@.len() && o.spec_plans().len()
                == d.plans@.len() && devs@ == at@.2,
            opened_ok::<B, K>(*o, at@.0, at@.1) && at@.0.raw == *d && rows_read(
                at@.2,
                *handle_devices,
            ),
            forall|p: int|
                0 <= p < takes@.len() ==> (#[trigger] takes@[p]).host < o.spec_hosts().len()
                    && o.spec_plans()[p].spec_host_units()[takes@[p].host as int].listed_in(at@.3),
            forall|p: int|
                0 <= p < q ==> lists_ready(
                    d.plans@[p].frame,
                    o.spec_plans()[p],
                    at@.2,
                    at@.3,
                    (#[trigger] takes@[p]).read_sources,
                    takes@[p].host as int,
                ),
            forall|p: int, x: int, e: int|
                #![trigger o.spec_plans()[p].spec_read_hosts()[x], at@.2[e]]
                0 <= p < q && 0 <= x < o.spec_plans()[p].spec_read_hosts().len() && 0 <= e
                    < at@.2.len() ==> o.spec_plans()[p].spec_read_hosts()[x] < o.spec_hosts().len()
                    && DeviceId(
                    o.spec_hosts()[o.spec_plans()[p].spec_read_hosts()[x] as int] as nat,
                ) != at@.2[e].view().host,
        decreases d.plans@.len() - q,
    {
        let (plan, t) = (o.plan(q), &takes[q]);
        proof {
            lemma_plan_facts::<B, K>(*o, at@.0, at@.1, q as int);
            reveal(rows_read);
        }
        if !check_plan_list::<B, K::Unit>(
            &d.plans[q].frame,
            plan,
            (devs, handle_devices.homes.as_slice()),
            Ghost(at@.3),
            &t.read_sources,
            t.host,
        ) {
            return Err(PathRefused::FillOffHomeHost { plan: q });
        }
        if !reads_off_homes::<B>(
            o.hosts(),
            plan.read_rows(),
            (devs, handle_devices.homes.as_slice()),
        ) {
            return Err(PathRefused::ReadOnHomeHost { plan: q });
        }
        q += 1;
    }
    proof {
        reveal(reads_apart);
    }
    Ok(())
}

/// What the proof that all groups hold reads besides the path itself.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost, read only by proofs"))]
ghost struct PartsAtOpen {
    /// For each block table its number of rows and the entries of a row, and how many pages the
    /// words of each may name.
    shapes: TableShapesAndPages,
    /// The caches, each with the units of its store, and the stores.
    pools: CachesAndStores,
    /// The homes that have memory, and the index at which each kind of slot begins.
    at: (Seq<AllocationRange>, Seq<usize>),
}

/// The slots of each plan are listed in the form that the counts read.
proof fn lemma_takes_listed(raw: DeploymentData, load: int, hosts: nat, takes: Seq<PlanTakes>)
    requires
        plans_checked(raw, load, hosts, takes),
    ensures
        takes_listed(raw, takes),
{
    reveal(plans_checked);
    assert forall|q: int| 0 <= q < takes.len() implies takes_asked(
        (raw, q),
        (#[trigger] takes[q]).takes@,
    ) by {
        assert(host_requirements_checked(raw, load, hosts, q, takes[q]));
        reveal(host_requirements_checked);
    }
}

/// Ranges that end below a number end below a larger one.
proof fn lemma_below_more(rs: Seq<DevRange>, n: int, m: int)
    requires
        ranges_below(rs, n) && n <= m,
    ensures
        ranges_below(rs, m),
{
    reveal(ranges_below);
}

/// The units of each plan's fills are in the session's list, after they were moved there.
proof fn lemma_units_there<B: Backend, K: HostKernel<B>>(
    raw: DeploymentData,
    o: (OpenedPlans<K::Unit>, OpenedPlans<K::Unit>),
    list: Seq<K::Unit>,
    takes: Seq<PlanTakes>,
    at: (int, OpenCtx, K),
)
    requires
        opened_ok::<B, K>(o.1, at.1, at.2) && at.1.raw == raw && o.1.spec_hosts()
            == o.0.spec_hosts() && o.1.spec_plans().len() == o.0.spec_plans().len(),
        forall|p: int|
            0 <= p < o.0.spec_plans().len() ==> units_listed(
                o.0.spec_plans()[p],
                #[trigger] o.1.spec_plans()[p],
                list,
            ),
        plans_checked(raw, at.0, o.0.spec_hosts().len(), takes),
    ensures
        takes.len() == raw.plans@.len() && plans_checked(raw, at.0, o.1.spec_hosts().len(), takes),
        forall|q: int|
            0 <= q < takes.len() ==> (#[trigger] takes[q]).host < o.1.spec_hosts().len()
                && o.1.spec_plans()[q].spec_host_units()[takes[q].host as int].listed_in(list),
{
    reveal(plans_checked);
    lemma_opened_len::<B, K>(o.1, at.1, at.2);
    assert forall|q: int| 0 <= q < takes.len() implies (#[trigger] takes[q]).host
        < o.1.spec_hosts().len()
        && o.1.spec_plans()[q].spec_host_units()[takes[q].host as int].listed_in(list) by {
        assert(host_requirements_checked(raw, at.0, o.0.spec_hosts().len(), q, takes[q]));
        reveal(host_requirements_checked);
        lemma_plan_facts::<B, K>(o.1, at.1, at.2, q);
        assert(units_listed(o.0.spec_plans()[q], o.1.spec_plans()[q], list));
        reveal(units_listed);
    }
}

/// With nothing in flight, no slot is in use.
proof fn lemma_nothing_busy<B: Backend>()
    ensures
        crate::session::path::busy_ranges::<B>(Seq::empty(), Seq::empty()).len() == 0,
{
    crate::session::path::lemma_none_busy::<B>();
}

/// The slots of the path are right after its graphs were captured:
/// `slots_at_open::lemma_slots_fresh` for the sides after the capture. `s`: the sides before and
/// after, and the tokens. `t`: the plans' slots, the opened handles, their device numbers and
/// hosts, the depth, and how many hosts were opened.
proof fn lemma_slots_there<B: Backend>(
    of: SlotCountInputs,
    s: (Sides<B>, Sides<B>, SealedCommunicatorsView<B>),
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    needs: Seq<SlotNeed>,
    at: (Seq<AllocationRange>, Seq<usize>),
    made: Seq<AllocationRange>,
    t: (Seq<PlanTakes>, Seq<B>, HandleRows, nat, nat),
)
    requires
        sides_new(of.0.den(), s.0, s.2) && sides_new(of.0.den(), s.1, s.2) && s.1.arena()
            == s.0.arena() && s.1.sid() == s.0.sid(),
        s.1.devices().len() == s.0.devices().len() && forall|e: int|
            #![trigger s.0.devices()[e]]
            #![trigger s.1.devices()[e]]
            0 <= e < s.0.devices().len() ==> only_captured(
                s.0.devices()[e].view(),
                s.1.devices()[e].view(),
            ),
        handles_gave_memory(t.1, s.0.devices()) && rows_read(t.1, t.2),
        forall|e: int|
            0 <= e < s.0.devices().len() ==> (#[trigger] s.0.devices()[e]).view().sid == s.0.sid(),
        slots_made(of.0, s.0.devices(), free.0, s.0.arena().given(), at, needs)
            && at.0.is_prefix_of(made),
        free.1.len() == free.0.len() && forall|d: int|
            0 <= d < free.1.len() ==> (#[trigger] free.1[d]).stage@.len() == 0
                && free.1[d].reads@.len() == 0,
        needs_enough(of, needs, t.3, t.2.gpus@) && t.3 >= 1,
        forall|i: int, g: int|
            #![trigger needs[i], t.2.homes@[g]]
            0 <= i < needs.len() && 0 <= g < t.2.homes@.len() && !needs[i].slot.is_outbox
                && needs[i].slot.gpu == t.2.homes@[g].0 ==> needs[i].slot.host == t.2.homes@[g].1,
        of.0.plans@.len() > 1 && 0 <= of.1 < of.0.plans@.len() && plans_checked(
            of.0,
            of.1,
            t.4,
            t.0,
        ),
        host_cache_slots_fresh(s.0.devices(), free.0),
    ensures
        slots_right(
            of,
            s.1,
            (Seq::empty(), Seq::empty(), Seq::empty()),
            free.0,
            (Seq::empty(), Seq::empty(), Seq::empty()),
            (t.3, 0),
            made,
        ),
{
    let (d0, d1) = (s.0.devices(), s.1.devices());
    lemma_captured_views(s.0, s.1);
    lemma_slots_kept::<B>(of.0, (d0, d1), free.0, s.0.arena().given(), at, needs);
    reveal(handles_gave_memory);
    reveal(rows_read);
    assert(gpu_ids_of(d1) =~= t.2.gpus@) by {
        assert forall|e: int| 0 <= e < d1.len() implies gpu_ids_of(d1)[e] == t.2.gpus@[e] by {
            assert(handle_gave_memory(t.1[e].view(), d0[e].view()));
        }
    }
    assert(stages_home(d1, free.0)) by {
        reveal(stages_home);
        reveal(slots_made);
        assert forall|d: int, j: int|
            0 <= d < free.0.len() && 0 <= j < free.0[d].stage@.len() implies B::slot(
            &(#[trigger] free.0[d].stage@[j]).slot,
        ).range.device() == d1[d].view().host by {
            assert(handle_gave_memory(t.1[d].view(), d0[d].view()));
            assert(slot_is_new::<B>(d0, d, free.0[d].stage@[j].slot, false, needs));
            reveal(slot_is_new);
            assert(t.2.homes@[d].0 == t.2.gpus@[d]);
        }
    }
    let hosts = t.4;
    reveal(plans_checked);
    assert(host_requirements_checked(of.0, of.1, hosts, of.1, t.0[of.1]));
    reveal(host_requirements_checked);
    assert forall|x: u64, n: int| #[trigger] plan_slot_count(of.0, of.1, x, n, true) == 0 by {
        lemma_no_outbox((of.0, of.1), t.0[of.1].takes@, x, n);
    }
    assert(host_cache_slots_fresh(d1, free.0)) by {
        reveal(host_cache_slots_fresh);
        assert(free.0.len() == d0.len()) by {
            reveal(slots_made);
        }
        assert forall|d: int, j: int|
            0 <= d < free.0.len() && 0 <= j < free.0[d].kept@.len() implies {
            let (x, v, h) = (#[trigger]
                free.0[d].kept@[j],
                B::slot(&free.0[d].kept@[j].slot),
                d1[d].view(),
            );
            x.filled@ is None && x.sent@ is None && v.device == h.device && v.on == (
                h.sid,
                h.device,
                h.number,
            ) && v.range.device() == h.host && !v.one_copy
        } by {
            let _ = d0[d];
        }
    }
    lemma_slots_fresh(of, (s.1, s.2), free, needs, at, made, t.3);
}

/// The ghost lists of a path that was just opened.
spec fn notes_new(
    raw: DeploymentData,
    homes: SessionAllocations,
    shapes: TableShapesAndPages,
    pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
) -> PathNotes {
    PathNotes {
        lists: (Seq::empty(), Seq::empty(), Seq::empty()),
        placed: places_new(raw, homes),
        tables: initial_table_notes(shapes.0, shapes.1),
        pools: pools.0,
        stores: pools.1,
        seen: 0,
        handed: Seq::empty(),
        landed: Seq::empty(),
    }
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// The fields of a path to which nothing was submitted yet.
    spec fn is_new(
        &self,
        shapes: TableShapesAndPages,
        pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
    ) -> bool {
        &&& self.next == 0 && self.ends@.steps is None && self.ends@.copies is None
            && self.out@.len() == 0 && self.landed@.len() == 0
        &&& self.notes@ == notes_new(self.startup.served().raw(), self.homes, shapes, pools)
    }

    /// The view of a path that was just opened.
    proof fn lemma_view_new(
        &self,
        shapes: TableShapesAndPages,
        pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
    )
        requires
            self.is_new(shapes, pools),
        ensures
            ({
                let p = self@;
                &&& p.sides == self.sides && p.comms == self.comms@ && p.graphs == self.graphs
                    && p.replays == self.runs@ && p.writers == self.writers@
                &&& p.update == self.update && p.host == (self.startup.host_kernel(), self.units@)
                    && p.side_indices == self.side_indices
                &&& p.opened == (
                    self.startup.spec_opened_plans(),
                    startup_open_context(&self.startup),
                ) && p.homes == self.homes && p.names == self.names
                &&& p.placed == places_new(self.startup.served().raw(), self.homes) && p.tables
                    == initial_table_notes(shapes.0, shapes.1)
                &&& p.pools == pools.0 && p.stores == pools.1 && p.depth == self.depth && p.free
                    == self.free@
                &&& p.lists == (
                    Seq::<InvocationSubmission<'static>>::empty(),
                    Seq::<LoggedHostRead>::empty(),
                    Seq::<SubmittedInvocation>::empty(),
                )
                &&& p.in_flight == Seq::<InFlightSubmission<B>>::empty()
                &&& p.busy == Seq::<DevRange>::empty() && p.landed == Seq::<
                    ((nat, int), FinishedReadback<B>),
                >::empty()
                &&& p.ends.steps is None && p.ends.copies is None && p.finished_at_submission
                    == Seq::<nat>::empty() && p.finished_records == 0 && p.next == 0
            }),
    {
        reveal(PathParts::view);
        let p = self@;
        assert(self.out@ =~= Seq::<InFlightSubmission<B>>::empty() && self.landed@ =~= Seq::<
            FinishedReadback<B>,
        >::empty());
        assert(p.landed =~= Seq::<((nat, int), FinishedReadback<B>)>::empty());
        assert(p.busy =~= Seq::<DevRange>::empty()) by {
            lemma_nothing_busy::<B>();
        }
    }

    /// The path's block tables are those that it was given, sent to no GPU yet, and `open_gives`
    /// holds.
    proof fn lemma_table_new(
        &self,
        shapes: TableShapesAndPages,
        pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
        given: Seq<BlockTable>,
    )
        requires
            self.is_new(shapes, pools) && self.depth >= 1 && self.sides.live()
                && self.names.names().len() == 0 && !self.names.loaded(),
            self.table matches Some(t) && t.wf() && t.tables() == given,
            tables_fresh(given) && shapes == (table_shapes(given), table_pools(given)),
        ensures
            table_kept(self.table, self.sides.live(), self.notes@.tables),
            open_gives(self@, self.table(), shapes.0, shapes.1, self.depth as nat),
    {
        self.lemma_view_new(shapes, pools);
        lemma_tables_new(shapes.0, shapes.1);
        reveal(tables_fresh);
        let (s, tables) = (self.table->Some_0, self.notes@.tables);
        lemma_tables_of(s);
        assert forall|i: int| 0 <= i < tables.len() implies s.shapes()[i] == (
        #[trigger] tables[i]).shape && s.pools()[i] == tables[i].page_count && s.submitted()[i]
            == last_words(tables[i].notes.0) by {
            assert(tables[i].shape == shapes.0[i] && s.tables()[i] == given[i]);
            assert(given[i].wf() && !given[i].held());
        }
        assert forall|i: int| 0 <= i < tables.len() implies #[trigger] s.submitted()[i] is None by {
            assert(tables[i].notes.0.len() == 0 && s.submitted()[i] == last_words(
                tables[i].notes.0,
            ));
        }
        reveal(table_kept);
        reveal(open_gives);
    }

    /// **All groups hold for the new path**: each by its own lemma, joined here.
    proof fn lemma_opens(&self, x: PartsAtOpen)
        requires
            self.is_new(x.shapes, x.pools) && self.depth >= 1,
            opened_ok::<B, K>(
                self.startup.spec_opened_plans(),
                startup_open_context(&self.startup),
                self.startup.host_kernel(),
            ),
            self.startup.served().raw().den() == self.startup.served().d(),
            ({
                let (raw, load) = (
                    self.startup.served().raw(),
                    self.startup.opened_from().load_plan,
                );
                let (made, us, plans) = (
                    self.homes.at_open(),
                    self.update,
                    self.startup.spec_opened_plans().spec_plans(),
                );
                &&& self.sides.uses_copy_stream()
                    == self.startup.spec_opened_plans().spec_uses_copy_stream()
                &&& sides_new(raw.den(), self.sides, self.comms@) && reads_apart(
                    self.startup.spec_opened_plans(),
                    self.sides.devices(),
                )
                &&& indices_right(self.side_indices, self.sides) && ranges_given_by_handles(
                    raw,
                    self.sides.devices(),
                    made,
                )
                &&& allocation_ranges_checked((raw, load), us, x.shapes.0, self.homes, x.at.0)
                &&& slots_right(
                    (raw, load, x.shapes.0),
                    self.sides,
                    (Seq::empty(), Seq::empty(), Seq::empty()),
                    self.free@,
                    (Seq::empty(), Seq::empty(), Seq::empty()),
                    (self.depth as nat, 0),
                    made,
                )
                &&& pools_fit(raw, x.pools.0) && pools_sized(x.pools.0, x.pools.1) && pools_whole(
                    raw,
                    x.pools.0,
                )
                &&& self.names.wf() && self.names.sid() == self.sides.sid() && self.homes.follows(
                    self.names,
                ) && self.names.names().len() == 0
                &&& ranges_below(self.sides.arena().given(), self.names.start() - 1)
                &&& pages_tabled(raw, plans, x.pools, us, x.shapes.0) && reserved_pages_right(
                    self.startup.served().d(),
                    plans,
                    x.pools.0,
                    x.pools.1,
                )
                &&& tables_opened(raw, load, plans, us, x.shapes.0, x.shapes.1) && writers_right(
                    raw,
                    plans,
                    self.writers@,
                )
                &&& graphs_right::<B, K>(
                    raw,
                    self.sides.devices(),
                    self.graphs,
                    self.runs@,
                    self.startup.spec_opened_plans(),
                )
                &&& collectives_captured(raw, self.depth as nat, self.runs@)
            }),
        ensures
            path_state(self@, self.startup.served().d()),
    {
        let (raw, load, d) = (
            self.startup.served().raw(),
            self.startup.opened_from().load_plan,
            self.startup.served().d(),
        );
        let homes = self.homes;
        let host = (self.startup.host_kernel(), self.units@);
        self.lemma_view_new(x.shapes, x.pools);
        lemma_tables_new(x.shapes.0, x.shapes.1);
        lemma_rows_open(d, raw, self.sides, self.comms@, self.side_indices, homes.at_open());
        lemma_lists_open::<B, K>(
            d,
            host,
            (self.startup.spec_opened_plans(), startup_open_context(&self.startup)),
            self.sides,
            self.comms@,
        );
        reveal(allocation_ranges_checked);
        lemma_places_new(raw, homes);
        lemma_homes_open(d, raw, load, homes, places_new(raw, homes), x.pools);
        lemma_names_open(d, self.names, self.sides, self.comms@, self@.load, homes);
        lemma_each_open(
            (raw, load),
            self.startup.spec_opened_plans().spec_plans(),
            (self.update, self.writers@),
            (homes.allocation_ranges_of_plans(), homes.at_open()),
            x.shapes,
        );
        lemma_seen_open(d, self.sides);
        assert(coral_runtime_runner::runner::record::between::ready_for_record(self.sides, None, 0))
            by {
            reveal(sides_new);
            lemma_rests_open(self.sides);
        }
        lemma_ends_open(self.sides, self@.ends);
        assert(records_replayed(self.sides, self@.lists, self@.replays, 0)) by {
            reveal(records_replayed);
        }
        reveal(path_state);
    }

    /// **Opens a path on `opened`, the devices of `ready`'s own deployment**: it takes every home
    /// and slot from the one arena, puts the names above them, makes the sides, checks the homes
    /// against the plans, and captures each plan's graphs. Nothing is submitted: `load_weights`
    /// sends the first record.
    pub fn open(ready: ReadyPath<'a, L, R, F, B, K>, opened: OpenedDevices<B>) -> (r: Result<
        Self,
        PathOpenFailure,
    >)
        requires
            opened.d() == ready.spec_startup().served().d(),
        ensures
            r matches Ok(p) ==> p.inv() && open_gives(
                p.view(),
                p.table(),
                ready.shapes(),
                ready.table_page_counts(),
                ready.depth(),
            ) && {
                let (now, given) = (p.startup(), ready.spec_startup());
                &&& now.served() == given.served() && now.opened_from() == given.opened_from()
                    && now.spec_rule_index() == given.spec_rule_index()
                &&& now.step_rule() == given.step_rule() && now.host_kernel() == given.host_kernel()
                &&& now.spec_opened_plans().spec_checked_checkpoint()
                    == given.spec_opened_plans().spec_checked_checkpoint()
            },
            r matches Ok(p) ==> p.view().pools == ready.spec_cache_page_counts() && p.view().stores
                == ready.stores() && pools_on_tables(
                p.view().pools,
                p.view().stores,
                ready.table_page_counts(),
            ),
            r matches Ok(p) ==> ({
                let (now, given) = (
                    p.startup().spec_opened_plans().spec_plans(),
                    ready.spec_startup().spec_opened_plans().spec_plans(),
                );
                now.len() == given.len() && forall|q: int|
                    0 <= q < now.len() ==> (#[trigger] now[q]).spec_table_places()
                        == given[q].spec_table_places() && now[q].spec_plan_invocation_kind()
                        == given[q].spec_plan_invocation_kind()
            }),
            r matches Ok(p) ==> same_devices(opened.handles(), p.view().sides.devices())
                && p.view().sides.arena().limit() == ready.limit(),
            // Whatever was refused, these devices were closed, or the teardown reported a fault for
            // them.
            r matches Err(e) ==> closed_or_fault(opened.handles(), e.teardown),
    {
        proof {
            use_type_invariant(&ready);
        }
        begin(ready, opened)?.finish()
    }
}

/// **A startup whose devices are sides**, with all memory of the path: what `begin` returns and
/// `finish` takes.
struct Begun<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> {
    /// The verified startup, with its units moved into `units`.
    startup: VerifiedStartup<'a, L, R, F, B, K>,
    units: Vec<K::Unit>,
    /// What was checked, as `ReadyPath` has it.
    allocation_homes: Ragged<usize>,
    tables: Vec<BlockTable>,
    update: Ragged<UpdatePlan>,
    depth: usize,
    side_by_side_tokens: u64,
    max_copies_in_flight: usize,
    takes: Vec<PlanTakes>,
    writers: Vec<Option<PlanBlockWriter>>,
    /// By plan, what writes its blocks.
    covered: Vec<Option<BlockBuilder<L::Writer, L::Table>>>,
    /// Every kind of slot, with those for a table update on every GPU.
    slots: Vec<SlotNeed>,
    /// The sides, the names, the homes that have memory, and the slots.
    new: SidesAtOpen<B>,
    comms: SealedCommunicators<B>,
    handle_devices: HandleRows,
    /// The caches, each with the units of its store, the stores, and the opened devices.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read only by specifications"))]
    seen: Ghost<PathWithMemoryProof<B>>,
}

/// What `Begun` keeps for the proofs.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost, read only by proofs"))]
ghost struct PathWithMemoryProof<B: Backend> {
    pools: CachesAndStores,
    parts: OpenedParts<B>,
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> Begun<'a, L, R, F, B, K> {
    /// The plans, the load plan's number and the shapes of the tables, in the form that the counts
    /// use.
    spec fn plans(&self) -> SlotCountInputs {
        (
            self.startup.served().raw(),
            self.startup.opened_from().load_plan,
            table_shapes(self.tables@),
        )
    }

    /// The checks of the plans hold for the startup after its units were moved.
    #[verifier::opaque]
    spec fn checked(&self) -> bool {
        let ((raw, load, shapes), o, pools) = (
            self.plans(),
            self.startup.spec_opened_plans(),
            self.seen@.pools,
        );
        &&& raw.plans@.len() > 1 && 0 <= load < raw.plans@.len() && self.depth >= 1
            && range_indices_valid(raw, self.allocation_homes, self.new.list@.len())
        &&& plans_checked(raw, load, o.spec_hosts().len(), self.takes@) && writers_right(
            raw,
            o.spec_plans(),
            self.writers@,
        ) && leaves_found(raw, o.spec_plans(), self.takes@)
        &&& self.covered@.len() == raw.plans@.len() && sides_match_plans(
            raw.contracts@,
            o.spec_plans(),
            self.writers@,
            self.covered@,
        ) && sides_tied::<L::Ops, R>(self.startup.step_rule(), fixed_of(self.covered@))
        &&& tables_opened(raw, load, o.spec_plans(), self.update, shapes, table_pools(self.tables@))
        &&& tables_fresh(self.tables@) && pages_tabled(
            raw,
            o.spec_plans(),
            pools,
            self.update,
            shapes,
        ) && reserved_pages_right(self.startup.served().d(), o.spec_plans(), pools.0, pools.1)
        &&& pools_fit(raw, pools.0) && pools_sized(pools.0, pools.1) && pools_whole(raw, pools.0)
    }

    /// The devices are what the plans require, and the sides have the memory of the path.
    #[verifier::opaque]
    spec fn made(&self) -> bool {
        let (of, p) = (self.plans(), self.seen@.parts);
        &&& self.new.sides.uses_copy_stream()
            == self.startup.spec_opened_plans().spec_uses_copy_stream()
        &&& sides_made(of.0, p, self.slots@, self.new) && self.comms@ == p.comms@ && rows_read(
            p.devs@,
            self.handle_devices,
        )
        &&& needs_enough(of, self.slots@, self.depth as nat, self.handle_devices.gpus@)
            && stages_asked(self.slots@, self.handle_devices.homes@)
        &&& reads_apart(self.startup.spec_opened_plans(), p.devs@) && gpus_there(
            of.0,
            self.new.sides.devices(),
        )
        &&& forall|q: int|
            0 <= q < self.takes@.len() ==> lists_ready(
                of.0.plans@[q].frame,
                self.startup.spec_opened_plans().spec_plans()[q],
                p.devs@,
                self.units@,
                (#[trigger] self.takes@[q]).read_sources,
                self.takes@[q].host as int,
            )
    }

    /// **Makes the homes, the graphs, and the path.** From here on every failure goes through the
    /// teardown.
    fn finish(self) -> (r: Result<PathParts<'a, L, R, F, B, K>, PathOpenFailure>)
        requires
            self.checked() && self.made(),
        ensures
            r matches Ok(p) ==> p.inv() && open_gives(
                p.view(),
                p.table(),
                table_shapes(self.tables@),
                table_pools(self.tables@),
                self.depth as nat,
            ) && p.startup() == self.startup && p.view().pools == self.seen@.pools.0
                && p.view().stores == self.seen@.pools.1,
            r matches Ok(p) ==> same_devices(self.seen@.parts.devs@, p.view().sides.devices())
                && p.view().sides.arena() == self.new.sides.arena(),
            r matches Err(e) ==> closed_or_fault(self.seen@.parts.devs@, e.teardown),
    {
        let ghost (b, of, p, pools) = (self, self.plans(), self.seen@.parts, self.seen@.pools);
        let Begun {
            startup,
            units,
            allocation_homes: proposed,
            tables,
            update,
            depth,
            side_by_side_tokens,
            max_copies_in_flight: copies,
            takes,
            writers,
            covered,
            slots,
            new,
            comms,
            handle_devices,
            seen: _,
        } = self;
        startup.facts();
        let mut graphs: NestedLists<RunGraph<B>> = NestedLists::with_lists(
            handle_devices.gpus.len(),
        );
        let ghost (s0, at0) = (new.sides, (new.list@, new.first@));
        proof {
            reveal(Begun::made);
            reveal(sides_made);
            reveal(rows_read);
            reveal(handles_gave_memory);
            reveal(slots_made);
            lemma_no_graphs(graphs, s0.devices());
        }
        let SidesAtOpen { sides, names, list, first, free, order } = new;
        let (mut sides, mut names) = (sides, names);
        let ghost start0 = names.start();
        let ghost (given, shapes) = (tables@, (of.2, table_pools(tables@)));
        let from = CheckedPathParts {
            startup: &startup,
            of: &proposed,
            update: &update,
            takes: takes.as_slice(),
            slots: slots.as_slice(),
            shapes: Ghost(shapes),
        };
        assert(from.right() && range_indices_valid(of.0, proposed, list@.len())) by {
            reveal(Begun::checked);
            reveal(CheckedPathParts::right);
        }
        let made = match make::<L, R, F, B, K>(
            &from,
            &mut sides,
            &mut names,
            (list, first),
            &mut graphs,
            (depth, side_by_side_tokens),
            Ghost(comms@),
        ) {
            Ok(m) => m,
            Err(why) => {
                let ghost s1 = sides;
                let ended = teardown(sides, graphs, comms);
                proof {
                    if ended is Ok {
                        reveal(only_graphs);
                        lemma_sides_closed(p.devs@, s0.devices(), s1.devices(), ended->Ok_0);
                    }
                }
                return Err(PathOpenFailure { why, teardown: ended });
            },
        };
        names.kept();
        let none = no_slots::<B>(handle_devices.gpus.len());
        assert forall|q: int| 0 <= q < takes@.len() implies slots_have_ranges(
            (of.0, q),
            made.homes.at_open(),
            made.homes.of_plan(q),
            #[trigger] takes@[q].takes@,
        ) by {
            assert(from.takes@[q] == takes@[q]);
        }
        proof {
            reveal(allocation_ranges_checked);
            reveal(only_graphs);
            lemma_below_more(sides.arena().given(), start0 - 1, names.start() - 1);
            lemma_sides_captured(of.0.den(), s0, sides, comms@);
            lemma_hosts_stay(p.devs@, s0, sides);
            lemma_captured_views(s0, sides);
            lemma_reads_apart_stay(startup.spec_opened_plans(), p.devs@, sides.devices());
            reveal(Begun::checked);
            assert(plans_checked(
                of.0,
                of.1,
                startup.spec_opened_plans().spec_hosts().len(),
                takes@,
            ));
            reveal(stages_asked);
            assert(host_cache_slots_fresh(s0.devices(), free@)) by {
                reveal(host_cache_slots_fresh);
                reveal(kept_right);
                reveal(host_cache_slot_is_new);
            }
            lemma_slots_there(
                of,
                (s0, sides, comms@),
                (free@, none@),
                slots@,
                at0,
                made.homes.at_open(),
                (
                    takes@,
                    p.devs@,
                    handle_devices,
                    depth as nat,
                    startup.spec_opened_plans().spec_hosts().len(),
                ),
            );
        }
        let kept = Ghost(notes_new(of.0, made.homes, shapes, pools));
        assert(forall|i: int|
            0 <= i < tables@.len() ==> (#[trigger] tables@[i]).wf() && !tables@[i].held()) by {
            reveal(Begun::checked);
            reveal(tables_fresh);
        }
        let table_state = TableState::open(tables);
        let host_cache_slots_now = HostCacheSlotTable::opened::<B>(free.as_slice());
        let path = PathParts {
            startup,
            sides,
            comms,
            graphs,
            runs: made.runs,
            takes,
            writers,
            covered: CoveredPlans::of(covered),
            names,
            homes: made.homes,
            side_indices: made.side_indices,
            units,
            update,
            table: Some(table_state),
            depth,
            max_copies_in_flight: copies,
            free,
            out: Outs::new(),
            landed: Vec::new(),
            ends: Tracked(QueueEnds::none()),
            scratch_block: Vec::new(),
            scratch_facts: FactScratch::new(),
            scratch_slots: none,
            host_cache_slot_order: order,
            host_cache_slots: host_cache_slots_now,
            next: 0,
            notes: kept,
        };
        proof {
            reveal(Begun::checked);
            path.lemma_opens(PartsAtOpen { shapes, pools, at: at0 });
            path.lemma_table_new(shapes, pools, given);
            path.lemma_view_new(shapes, pools);
            lemma_gpus_stay(of.0, s0.devices(), path.sides.devices());
            reveal(only_graphs);
            lemma_sides_same(p.devs@, s0.devices(), path.sides.devices());
            let x = ReadyAtOpen {
                plans_and_host_count: (
                    of.0,
                    of.1,
                    path.startup.spec_opened_plans().spec_hosts().len(),
                ),
                opened: (path.startup.spec_opened_plans(), path.units@),
                handles_and_sides: (p.devs@, path.sides, path.side_indices),
                homes: path.homes,
            };
            lemma_plans_ready(x, path.takes@);
            assert(sides_right(path.view().opened, path.view().writers, path.covered)) by {
                reveal(PathParts::view);
            }
            assert(path_slots_valid(path@) && path@.free == path.free@) by {
                reveal(PathParts::view);
                reveal(path_state);
            }
            lemma_host_cache_table_at_start(path.host_cache_slots.by_gpu@, path@);
        }
        Ok(path)
    }
}

/// Every staging slot of the needs lies on its GPU's own host, as `check_stage_rows` checks.
#[verifier::opaque]
spec fn stages_asked(needs: Seq<SlotNeed>, homes: Seq<(u64, u64)>) -> bool {
    forall|i: int, g: int|
        #![trigger needs[i], homes[g]]
        0 <= i < needs.len() && 0 <= g < homes.len() && !needs[i].slot.is_outbox
            && needs[i].slot.gpu == homes[g].0 ==> needs[i].slot.host == homes[g].1
}

/// **The first half of `open`**: it moves the host units into the session's list, checks what only
/// the opened devices can say, and takes all memory from the arena. A refusal closes the devices.
fn begin<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(ready: ReadyPath<'a, L, R, F, B, K>, opened: OpenedDevices<B>) -> (r: Result<
    Begun<'a, L, R, F, B, K>,
    PathOpenFailure,
>)
    requires
        opened.d() == ready.spec_startup().served().d(),
    ensures
        r matches Ok(b) ==> {
            let (o, o0) = (b.startup, ready.spec_startup());
            &&& b.checked() && b.made() && b.tables == ready.tables && b.depth == ready.depth
                && b.seen@.pools == ready.pools@ && b.seen@.parts.devs@ == opened.handles()
            &&& b.new.sides.arena().limit() == ready.limit()
            &&& o.spec_rule_index() == o0.spec_rule_index()
                && o.spec_opened_plans().spec_plans().len()
                == o0.spec_opened_plans().spec_plans().len()
            &&& forall|q: int|
                0 <= q < o.spec_opened_plans().spec_plans().len() ==> (
                #[trigger] o.spec_opened_plans().spec_plans()[q]).spec_table_places()
                    == o0.spec_opened_plans().spec_plans()[q].spec_table_places()
                    && o.spec_opened_plans().spec_plans()[q].spec_plan_invocation_kind()
                    == o0.spec_opened_plans().spec_plans()[q].spec_plan_invocation_kind()
            &&& o.served() == o0.served() && o.opened_from() == o0.opened_from() && o.step_rule()
                == o0.step_rule() && o.host_kernel() == o0.host_kernel()
            &&& o.spec_opened_plans().spec_checked_checkpoint()
                == o0.spec_opened_plans().spec_checked_checkpoint()
        },
        r matches Err(e) ==> closed_or_fault(opened.handles(), e.teardown),
{
    proof {
        use_type_invariant(&ready);
    }
    let ghost (r0, shapes, of_pools) = (
        ready,
        table_shapes(ready.tables@),
        table_pools(ready.tables@),
    );
    ready.startup.facts();
    let mut units: Vec<K::Unit> = Vec::new();
    let startup = ready.startup.give_units(&mut units);
    startup.facts();
    let d = startup.deployment().data();
    let load = load_of(&startup);
    let ghost at = Ghost((startup_open_context(&startup), startup.host_kernel()));
    proof {
        lemma_opened_len::<B, K>(
            r0.startup.spec_opened_plans(),
            startup_open_context(&r0.startup),
            r0.startup.host_kernel(),
        );
        lemma_tables_moved(
            *d,
            load as int,
            (r0.startup.spec_opened_plans(), startup.spec_opened_plans()),
            units@,
            ready.writers@,
            ready.update,
            (shapes, of_pools),
        );
        lemma_tabled_moved(
            *d,
            (r0.startup.spec_opened_plans(), startup.spec_opened_plans()),
            units@,
            ready.pools@,
            ready.update,
            shapes,
        );
        lemma_units_there::<B, K>(
            *d,
            (r0.startup.spec_opened_plans(), startup.spec_opened_plans()),
            units@,
            ready.takes@,
            (load as int, at@.0, at@.1),
        );
        lemma_leaves_moved(
            *d,
            (r0.startup.spec_opened_plans(), startup.spec_opened_plans()),
            units@,
            ready.takes@,
        );
        lemma_sides_moved(
            d.contracts@,
            (r0.startup.spec_opened_plans().spec_plans(), startup.spec_opened_plans().spec_plans()),
            units@,
            ready.writers@,
            ready.covered@,
        );
        reveal(units_listed);
        lemma_reserved_pages_right_moved(
            d.den(),
            (r0.startup.spec_opened_plans().spec_plans(), startup.spec_opened_plans().spec_plans()),
            ready.pools@.0,
            ready.pools@.1,
        );
    }
    let parts = opened.into_parts();
    let ghost p = parts;
    let handle_devices = handle_rows::<B>(d, &parts);
    if let Err(why) = check_devices::<B, K>(
        d,
        startup.plans(),
        ready.takes.as_slice(),
        &handle_devices,
        Ghost((at@.0, at@.1, p.devs@, units@)),
    ) {
        return Err(refuse(d, parts, why));
    }
    let of = Ghost((*d, load as int, shapes));
    proof {
        lemma_tables_fit(
            *d,
            load as int,
            startup.spec_opened_plans().spec_plans(),
            ready.update,
            shapes,
            of_pools,
            ready.sizes@,
        );
        lemma_asks_listed(*d, p, handle_devices, ready.homes@, ready.slots@);
        assert(handle_devices.homes@.map_values(|x: (u64, u64)| x.0) =~= handle_devices.gpus@) by {
            reveal(rows_read);
        }
    }
    let slots = match with_table_slots(
        ready.slots,
        &ready.update,
        ready.sizes.as_slice(),
        ready.depth,
        handle_devices.homes.as_slice(),
        of,
    ) {
        Some(x) => x,
        None => return Err(refuse(d, parts, PathRefused::Depth)),
    };
    if let Err(why) = check_stage_rows(slots.as_slice(), handle_devices.homes.as_slice()) {
        return Err(refuse(d, parts, why));
    }
    proof {
        assert(forall|i: int|
            0 <= i < slots@.len() ==> need_placed(*d, (#[trigger] slots@[i]).slot)) by {
            reveal(needs_enough);
        }
        assert(stages_asked(slots@, handle_devices.homes@)) by {
            reveal(stages_asked);
        }
        lemma_takes_listed(
            *d,
            load as int,
            startup.spec_opened_plans().spec_hosts().len(),
            ready.takes@,
        );
    }
    let only = load_only_slots(
        slots.as_slice(),
        ready.takes.as_slice(),
        load,
        ready.sizes.as_slice(),
        of,
    );
    let (new, comms) = match build_sides_with_memory::<B>(
        d,
        parts,
        &handle_devices,
        (ready.homes.as_slice(), slots.as_slice(), only.as_slice()),
        ready.limit,
        ready.host_cache.as_slice(),
        startup.plans().uses_copy_stream(),
    ) {
        Ok(x) => x,
        // The arena closed the handles.
        Err((why, teardown)) => return Err(PathOpenFailure { why, teardown }),
    };
    let seen = Ghost(PathWithMemoryProof { pools: ready.pools@, parts: p });
    let b = Begun {
        startup,
        units,
        allocation_homes: ready.of,
        tables: ready.tables,
        update: ready.update,
        depth: ready.depth,
        side_by_side_tokens: ready.side_by_side_tokens,
        max_copies_in_flight: ready.max_copies_in_flight,
        takes: ready.takes,
        writers: ready.writers,
        covered: ready.covered,
        slots,
        new,
        comms,
        handle_devices,
        seen,
    };
    proof {
        lemma_proposed_more(*d, b.allocation_homes, r0.homes@.len(), b.new.list@.len());
        reveal(Begun::checked);
        assert(handles_gave_memory(p.devs@, b.new.sides.devices())) by {
            reveal(sides_made);
        }
        lemma_gpus_there(*d, p, b.new.sides.devices());
        reveal(Begun::made);
    }
    Ok(b)
}

} // verus!
