//! `pages_ready`: **the parts of a paged fact's source** (`sources::paged_ready`), from the
//! session's clauses.
//!
//! An entry fact about a value in a page pool reads the cached positions that its request had
//! before the record. Each part of its source is stated here in terms of plain values: the plans as
//! they were opened (`x.opened`), the blocks that the records were given (`block_stands`), what the
//! records took of the cells (`x.taken`), and the page table that each GPU holds when a token
//! record starts and ends (`tables_hold`).
//!
//! The load and an update of the page table have no batched request, state no paged fact and store
//! in no cache (`pages_checked`). A record that copies a page back has a batched request but no
//! table. A deployment with a page pool has no record of one request, since the check of its block
//! asks for a batch there.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::serving_names::{block_stands, given_block};
#[cfg(verus_keep_ghost)]
use super::serving_left::{
    lemma_reader_restores_none, lemma_reader_stores_none, lemma_stepless_reads_none,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::cache_slots::{
    device_tables, lemma_fact_den, lemma_part_copied, lemma_slots_checked, lemma_tables_placed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::cell_facts::{lemma_cells_copied, lemma_parts_inside};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::written::{
    cells::cells_of,
    placed_words::{cells_place, lemma_cells_placed},
};
use coral_runtime_execution::session::covers::JudgedTables;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::covers::judged;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::kept::entry_word_buffer;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::items::record_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::steps_tabled;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::pages::{
    finds_pages, lemma_page_rows, pages_opened, pool_read, stores_no_rows, tables_stated,
    takes_no_page,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::paged_store::{
    box_fits, earlier_store, lemma_entry_fact, older_left_alone, store_ready,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::pool_rows::{
    lemma_apart_no_row_stored, lemma_no_row_stored, lemma_rows_left, pool_pages, pools_held,
};
use coral_runtime_execution::session::sources::{PagedInvocation, PagedRun};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::sources::{
    earlier_ready, entry_judged, entry_tables, exit_counts, exit_judged, exit_tables,
    first_listed_page, no_row_stored, one_place, others_left, page_of, page_read, paged_entry,
    paged_ready, pages_at, record_batched_requests, rows_left, taken_upto,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::step_records::{lemma_name_ran, steps_in_turn};
use coral_runtime_execution::session::weights_sourced::RunUpToInvocation;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::weights_sourced::{lemma_fact_stays, weights_ready};
use coral_runtime_table_checks::staged_facts::apart_kv::KvIds;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::apart_kv::{kv_fact, lemma_kv_same};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::block_table::{
    page_at, pages_there, pages_in_table_below,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::values_in_memory::record_misses;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::cell_facts::no_new_step;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::device_table::buffer_holds_words;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::params_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::exit_lens::{
    device_of, exits_read_cache_lengths, first_page_table_matches, first_of_cells,
    lemma_entries_judged, lemma_exits_read_cache_lengths, lemma_finds_by, lemma_finds_from,
    lemma_lens_named, batched_request_bound,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::page_words::buffer_word;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::{
    cells_at, cells_say, lens_say, words_say, lens_judged, request_fits, CellWords,
};
use coral_runtime_table_checks::staged_facts::record_check::{InvocationCheckInputs, InvocationPlaces};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::{
    block_cells_say, block_checked, block_in, part_in_memory, parts_apart, parts_cover,
};
use coral_plan_verifier::staged_copy::StagedCopy;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::{
    apart_at, apart_in, apart_of, box_holds, boxes_hold, cells_everywhere, cells_opened,
    cells_placed, lemma_part_off_host, part_copy, part_of, places_opened, stands_before,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::step_write::store_of;
use coral_runtime_table_checks::staged_facts::table_words::SpecTableShape;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_words::{is_table, lemma_page_reads, table_read};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_of::{blocks_on, rows_apart, stores_on, writers_on};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{is_chain_to, lemma_chain_before};
use coral_runtime_session_tables::origins::CellContents;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::plan_reads_block_table;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{
    all_sourced, lemma_new_cell_apart, origins_ok, padded, older_steps_held, sourced, StoreCell,
    InvocationCellUse,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_plan_ir::data::{AssertData, DeploymentData, FrameData, PlanData, ViewData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{affines_den, linears_den};
use coral_plan_ir::ids::BufferIx;
use coral_plan_dataflow::entry_page::ReleasedPageCounts;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells::about;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells_kind::{exit_is, facts_are, is_page_fact, PageFacts};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    page_restore::{lemma_page_left, page_came, pages_came, pages_unit},
    sources::{cells_left, has_new, has_tables, lemma_cells_left, lemma_cells_untouched},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{store_served::names_no_number, unit_restore::record_header};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    restored_unit::by_number,
    kept_cells_kind::{lemma_exit_of, page_kept, plan_restores, plan_keeps},
    page_copies::{says_page, CopyAt},
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells_page::{
    lemma_cache_places, lemma_fact_places, page_exact, page_form, PageFact,
};
use coral_plan_dataflow::kept_covers::RowGuard;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_covers::{lemma_paged_word, lemma_same_paged, length_guard, paged};
use coral_plan_dataflow::kept_named::PageKey;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::{
    entry_placed, found_at, found_by_page, kept_placed, lemma_cells_load, lemma_one_places,
    named_by_cached_position, one_key, page_word, reads_pages,
};
#[cfg(verus_keep_ghost)]
use coral_math::blocks::closing_place;
use coral_plan_dataflow::kept_reads::ReadGuard;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_reads::reads_from;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::{leaves, on_host, same_cells, states};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::only_reads_pages::only_reads_pages;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::readers::only_reads;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins_left::{
    left_by, lemma_left_sourced, lemma_sourced_to, older_rows_left,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_whole::off_host;
use coral_plan_units::paged_read::TableAt;
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayout;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::proposals::keeps_apart;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::{
    all_plans_write_at_slots, lemma_paged_cell, names_slots, stores_cached_positions,
    cached_position_bytes,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, contract_of, invocation_args_ok, invocation_entry, invocation_exit,
    invocation_shape_ok, Deployment, PlanInvocation,
};
use coral_spec::model::graph::StepGraph;
use coral_spec::execution::memory::{Args, ItemKey, Mem, MemAssert};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_of, exit_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::entry;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_strict_inequality_converse};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What the parts take
/// What a record that took no cell says of the cells of a unit. Nothing reads it.
pub(super) open spec fn no_cells() -> spec_fn(int) -> int {
    |g: int| 0
}

/// No integer fact of an event of plan `p` names the slot of a write (`names_slots`).
#[verifier::opaque]
pub(super) open spec fn names_no_row(d: Deployment, p: int) -> bool {
    forall|u: int, j: int, i: int|
        0 <= u < d.plans[p].units.len() && 0 <= j < contract_of(d, p as nat, u).events.len() && 0
            <= i < contract_of(d, p as nat, u).events[j].int_pre.len() ==> !names_slots(
            #[trigger] contract_of(d, p as nat, u).events[j].int_pre[i],
        )
}

/// **What verified startup checks of the plans' pages**, for plan number `p`. If the plan reads
/// pages, a page of each store has as many cells as the cached positions of a page stand for in any
/// plan's facts. If the plan's records take no page (`takes_no_page`), it reads no page, and it
/// either stores into none or leaves alone all that any plan finds (`keeps_apart`). Each page table
/// that a plan reads by is one that an integer entry fact of it speaks of, so the table has one
/// home. Only a plan that copies names a page by its record's numbers.
#[verifier::opaque]
pub(super) open spec fn pages_checked<U>(x: Written<U>, p: int) -> bool {
    let (d, po) = (x.raw, x.opened[p]);
    &&& forall|q: int, f: int, key: PageKey, n: int, e: int|
        reads_pages(d, p) && 0 <= q < d.plans@.len() && 0 <= f < d.plans@[q].entry@.len() && paged(
            #[trigger] d.plans@[q].entry@[f],
        ) && #[trigger] found_by_page(d.plans@[q].entry@[f].den(), key)
            && #[trigger] named_by_cached_position(d.plans@[q].entry@[f].den(), n) && 0 <= e
            < po.spec_table_places().cells@.len() ==> (
        #[trigger] po.spec_table_places().cells@[e]).at.cells == n * key.rows
    &&& takes_no_page(po.spec_plan_invocation_kind()) ==> !reads_pages(d, p) && (keeps_apart(d, p)
        || names_no_row(d.den(), p))
    &&& forall|f: int, key: PageKey|
        0 <= f < d.plans@[p].entry@.len() && paged(#[trigger] d.plans@[p].entry@[f])
            && #[trigger] found_by_page(d.plans@[p].entry@[f].den(), key) ==> exists|g: int|
            entry_word_buffer(d, p, g, key.table)
    &&& po.spec_plan_invocation_kind() is Copies || names_no_number(d, p)
}

/// **It is what verified startup checked** (`pages_opened`, which `plans_right` keeps).
pub(super) proof fn lemma_pages_checked<U>(x: Written<U>, p: int)
    requires
        plans_right(x.raw, x.opened) && kept_placed(x.raw) && input_bounds_ok(x.raw),
        0 <= p < x.raw.plans@.len() && places_opened(x.raw, p, x.opened[p].spec_table_places()),
    ensures
        pages_checked(x, p),
{
    let (d, po) = (x.raw, x.opened[p]);
    reveal(plans_right);
    assert(pages_opened(d, p, x.opened[p].spec_params()));
    assert forall|q: int, f: int, key: PageKey, n: int, e: int|
        reads_pages(d, p) && 0 <= q < d.plans@.len() && 0 <= f < d.plans@[q].entry@.len() && paged(
            #[trigger] d.plans@[q].entry@[f],
        ) && #[trigger] found_by_page(d.plans@[q].entry@[f].den(), key)
            && #[trigger] named_by_cached_position(d.plans@[q].entry@[f].den(), n) && 0 <= e
            < po.spec_table_places().cells@.len() implies (
    #[trigger] po.spec_table_places().cells@[e]).at.cells == n * key.rows by {
        lemma_page_rows(d, p, po.spec_table_places(), (q, f), key, n);
    }
    if takes_no_page(po.spec_plan_invocation_kind()) && !keeps_apart(d, p) {
        assert(stores_no_rows(d, p));
        assert forall|u: int, j: int, i: int|
            0 <= u < d.den().plans[p].units.len() && 0 <= j < contract_of(
                d.den(),
                p as nat,
                u,
            ).events.len() && 0 <= i < contract_of(
                d.den(),
                p as nat,
                u,
            ).events[j].int_pre.len() implies !names_slots(
            #[trigger] contract_of(d.den(), p as nat, u).events[j].int_pre[i],
        ) by {
            assert(p < d.den().plans.len()) by {
                reveal(DeploymentData::den);
            }
            lemma_fact_den(d, p, (u, j, i));
            reveal(stores_no_rows);
            reveal(AssertData::den);
        }
        assert(names_no_row(d.den(), p)) by {
            reveal(names_no_row);
        }
    }
    assert forall|f: int, key: PageKey|
        0 <= f < d.plans@[p].entry@.len() && paged(#[trigger] d.plans@[p].entry@[f])
            && #[trigger] found_by_page(d.plans@[p].entry@[f].den(), key) implies exists|g: int|
        entry_word_buffer(d, p, g, key.table) by {
        assert(finds_pages(d, p, f, key));
        reveal(tables_stated);
    }
    reveal(pages_checked);
}

/// **Block table `e` on each GPU, by which token record `n` finds a page of the table's store, has
/// the words of the update that went before the record**: when the record starts, where each of its
/// units starts, and when it ends. `t`: the table as the plans were compared with it.
#[verifier::opaque]
pub(super) open spec fn tables_hold<U>(
    x: Written<U>,
    r: Run,
    t: SpecTableShape,
    e: int,
    k: nat,
) -> bool {
    let notes = x.tables[e].notes;
    &&& table_read(x.raw, t)
    &&& forall|i: int| 0 <= i < notes.0.len() ==> (#[trigger] notes.0[i]).update.width == t.width
    &&& forall|i: int, b: BufferIx|
        0 <= i < notes.0.len() && i < notes.1.len() && #[trigger] notes.1[i] <= k
            && x.kinds[notes.1[i] as int] is Tokens && #[trigger] is_table(t, b)
            && buffer_read_by_entry(x.raw, b) ==> {
            let st = r.invocations[notes.1[i] as int];
            &&& buffer_holds_words(invocation_entry(st), st.args, b, notes.0[i].update.after)
            &&& buffer_holds_words(invocation_exit(st), st.args, b, notes.0[i].update.after)
            &&& forall|u: int|
                0 <= u < st.units.len() ==> buffer_holds_words(
                    entry(#[trigger] st.units[u]),
                    st.args,
                    b,
                    notes.0[i].update.after,
                )
        }
}

/// An integer entry fact of some plan speaks of buffer `b`, so every plan has it, in one home.
pub(super) open spec fn buffer_read_by_entry(d: DeploymentData, b: BufferIx) -> bool {
    exists|p: int, g: int| 0 <= p < d.plans@.len() && #[trigger] entry_word_buffer(d, p, g, b.0)
}

/// **What the parts below read of the session, at finished record `k`, for one store of pages.**
/// `lw`: the run with its homes. A cache of another store has another one of these.
pub(super) ghost struct Paging<U> {
    /// What the clause about the records' bytes reads.
    pub(super) x: Written<U>,
    /// The run with its homes.
    pub(super) lw: RunUpToInvocation,
    /// The caches, with the units of their stores.
    pub(super) pools: Seq<(PagedCacheLayout, int)>,
    /// The block tables, one for each store of pages.
    pub(super) ts: Seq<SpecTableShape>,
    /// The store, by the number of its block table.
    pub(super) e: int,
}

/// **What holds of a session**, each clause as its giver states it.
#[verifier::opaque]
pub(super) open spec fn paging_base<U>(g: Paging<U>) -> bool {
    let (x, r, k, dx) = (g.x, g.lw.r, g.lw.last_record, g.x.raw);
    // The plans.
    &&& input_bounds_ok(dx) && kept_placed(dx) && plans_right(dx, x.opened)
    &&& forall|p: int|
        0 <= p < dx.plans@.len() ==> #[trigger] pages_checked(x, p) && places_opened(
            dx,
            p,
            x.opened[p].spec_table_places(),
        )
    // The records.
    &&& written_right(x) && k < x.next && k < r.invocations.len() && x.kinds.len()
        == r.invocations.len() && x.lists.2.len() == r.invocations.len()
    &&& forall|n: int|
        0 <= n < r.invocations.len() ==> (#[trigger] r.invocations[n]).plan == x.lists.2[n].plan
            && r.invocations[n].names == x.lists.2[n].names && r.invocations[n].plan
            < dx.plans@.len()
    &&& forall|n: int|
        0 <= n <= k ==> record_kind(#[trigger] x.kinds[n])
            == x.opened[r.invocations[n].plan as int].spec_plan_invocation_kind()
    &&& forall|n: int|
        0 <= n <= k && ((#[trigger] x.kinds[n]) is Tokens || x.kinds[n] is OneRequest) ==> exists|
            m: (InvocationCheckInputs, Seq<u8>),
        | #[trigger]
            block_stands(
                x,
                r,
                n,
                m.0,
                m.1,
            )
        // The steps, and what the records took.
    &&& steps_in_turn(r) && r.step_graph.steps.is_prefix_of(x.step_graph.steps) && all_sourced(
        padded(x.taken, k + 1 as int, no_cells()),
    )
    // The memory.
    &&& unfinished_physical(dx.den(), r, k) && weights_ready(dx, g.lw) && pools_held(
        dx.den(),
        r,
        g.pools,
    )
    // The block tables.
    &&& 0 <= g.e < g.ts.len() && x.tables.len() == g.ts.len() && rows_apart(g.ts)
    &&& forall|p: int| 0 <= p < dx.plans@.len() ==> steps_tabled(#[trigger] x.opened[p], g.ts)
    &&& tables_hold(x, r, g.ts[g.e], g.e, k)
}

/// What each record took of the cells, by the record's number, as the session's log has it.
pub(super) open spec fn log_of<U>(g: Paging<U>) -> Seq<InvocationCellUse> {
    padded(g.x.taken, g.lw.last_record + 1 as int, no_cells()).take((g.lw.last_record + 1) as int)
}

/// Which records leave their rows in the pages: all but those of a plan that only reads them.
pub(super) open spec fn leaves_of<U>(g: Paging<U>) -> spec_fn(int) -> bool {
    |n: int|
        0 <= n < g.lw.r.invocations.len() ==> !only_reads(
            g.x.raw,
            g.lw.r.invocations[n].plan as int,
        )
}

/// **What each record left in the pages**: the log, where the records of a plan that only reads the
/// pages are marked (`origins_left::left_by`).
pub(super) open spec fn left_of<U>(g: Paging<U>) -> Seq<InvocationCellUse> {
    left_by(log_of(g), leaves_of(g))
}

/// **No request has a step before a record's own that such a record ran.** `serving_left` proves it
/// from the stages of the steps.
#[verifier::opaque]
pub(super) open spec fn older_are_left<U>(g: Paging<U>) -> bool {
    forall|k: int|
        0 <= k < log_of(g).len() ==> #[trigger] older_rows_left(log_of(g), leaves_of(g), k)
}

/// **What the parts below read of a session**: `paging_base`, and that every older row was left in
/// the pages.
pub(super) open spec fn paging_right<U>(g: Paging<U>) -> bool {
    paging_base(g) && older_are_left(g)
}

/// Every record found its requests' older rows where the records before it left them.
proof fn lemma_left_sources<U>(g: Paging<U>)
    requires
        paging_right(g),
    ensures
        all_sourced(left_of(g)),
        left_of(g).len() == g.lw.last_record + 1,
{
    assert(all_sourced(log_of(g))) by {
        reveal(paging_base);
        lemma_sourced_to(
            padded(g.x.taken, g.lw.last_record + 1 as int, no_cells()),
            (g.lw.last_record + 1) as int,
        );
    }
    reveal(older_are_left);
    lemma_left_sourced(log_of(g), leaves_of(g));
}

/// If no plan only reads the pages, the log is as it was.
pub(super) proof fn lemma_all_leave<U>(g: Paging<U>)
    requires
        forall|n: int|
            0 <= n < g.lw.r.invocations.len() ==> !only_reads(
                g.x.raw,
                (#[trigger] g.lw.r.invocations[n]).plan as int,
            ),
    ensures
        left_of(g) == log_of(g),
{
    assert(left_of(g) =~= log_of(g));
}

/// Entry fact `of.1` of plan `of.0` is about cached positions in a page pool.
pub(super) open spec fn paged_there(d: DeploymentData, of: (int, int)) -> bool {
    0 <= of.0 < d.plans@.len() && 0 <= of.1 < d.plans@[of.0].entry@.len() && paged(
        d.plans@[of.0].entry@[of.1],
    )
}

/// Entry fact `f` of plan `q` finds its pages in the store's own block table, by whatever key.
pub(super) open spec fn found_here<U>(g: Paging<U>, q: int, f: int) -> bool {
    forall|key: PageKey| #[trigger]
        found_by_page(g.x.raw.plans@[q].entry@[f].den(), key) ==> is_table(
            g.ts[g.e],
            BufferIx(key.table),
        )
}

/// **Cache `c` is one of the store's**: it has the store's units, each paged entry fact of it finds
/// its pages in the store's block table, and an event that stores into it goes by that table alone.
#[verifier::opaque]
pub(super) open spec fn of_store<U>(g: Paging<U>, c: int) -> bool {
    let (d, cache) = (g.x.raw, g.pools[c].0);
    &&& 0 <= c < g.pools.len() && g.pools[c].1 == g.x.chain[g.e].1 && writers_on(
        d,
        cache,
        g.ts[g.e],
    )
    &&& forall|q: int, f: int|
        0 <= q < d.plans@.len() && 0 <= f < d.plans@[q].entry@.len() && paged(d.plans@[q].entry@[f])
            && stores_cached_positions(d.plans@[q].entry@[f].den(), cache)
            ==> #[trigger] found_here(g, q, f)
}

/// Record `n` as the source of a paged fact of the store reads it.
pub(super) open spec fn paged_at<U>(g: Paging<U>, n: int) -> PagedInvocation {
    let m = given_block(g.x, g.lw.r, n).0;
    PagedInvocation { tables: judged_at(m, g.e), taken: left_of(g)[n] }
}

/// The run and the store.
pub(super) open spec fn paged_run<U>(g: Paging<U>) -> PagedRun {
    PagedRun {
        records: Seq::new((g.lw.last_record + 1) as nat, |n: int| paged_at(g, n)),
        store: g.x.chain[g.e].0,
        units: g.x.chain[g.e].1,
        edge: g.x.edge,
    }
}

// ---------------------------------------------------------------- A record
/// **A record whose plan reads pages is a token record with the tables of the pages.** This is not
/// so of every record with a batched request: one that copies a page back has a batched request but
/// no table.
pub(super) proof fn lemma_token_record<U>(g: Paging<U>, n: int)
    requires
        paging_base(g),
        0 <= n <= g.lw.last_record,
        pool_read(g.x.raw),
        reads_pages(g.x.raw, g.lw.r.invocations[n].plan as int),
    ensures
        ({
            let (x, r) = (g.x, g.lw.r);
            let (m, block) = given_block(x, r, n);
            &&& x.kinds[n] is Tokens && block_stands(x, r, n, m, block) && 0 <= g.e < m.cells.len()
                && m.batch is Some
            &&& reads_pages(x.raw, r.invocations[n].plan as int) && n < x.taken.len()
            &&& padded(x.taken, g.lw.last_record + 1 as int, no_cells())[n] == x.taken[n]
        }),
{
    let (x, r, k) = (g.x, g.lw.r, g.lw.last_record);
    let q = r.invocations[n].plan as int;
    reveal(paging_base);
    assert(pages_checked(x, q));
    let l = padded(x.taken, k + 1 as int, no_cells());
    assert(record_kind(x.kinds[n]) == x.opened[q].spec_plan_invocation_kind());
    if !(x.kinds[n] is Tokens || x.kinds[n] is OneRequest) {
        assert(!reads_pages(x.raw, q)) by {
            reveal(pages_checked);
        }
    }
    let (m, block) = given_block(x, r, n);
    assert(exists|m: (InvocationCheckInputs, Seq<u8>)| #[trigger] block_stands(x, r, n, m.0, m.1));
    assert(block_stands(x, r, n, m, block));
    assert(x.lists.2[n].plan == q);
    lemma_steps_read_pages(x, n);
    reveal(block_stands);
    assert(m.cells == x.opened[q].spec_table_places().cells@ && stores_on(
        x.opened[q].spec_table_places().cells@,
        g.ts,
    ));
    assert(m.cells.len() > 0) by {
        reveal(reads_pages);
        let f = choose|f: int|
            0 <= f < x.raw.plans@[q].entry@.len() && paged(#[trigger] x.raw.plans@[q].entry@[f]);
        assert(coral_runtime_table_checks::staged_facts::exit_lens::paged_entries_read_stores(
            x.raw,
            q,
            x.opened[q].spec_table_places().cells@,
            x.opened[q].spec_table_places().requests_param,
        )) by {
            reveal(places_opened);
        }
        let h = lemma_entries_judged(
            x.raw,
            q,
            x.opened[q].spec_table_places().cells@,
            x.opened[q].spec_table_places().requests_param,
            f,
        );
    }
    assert(g.e < m.cells.len()) by {
        reveal(stores_on);
    }
    assert(m.batch is Some) by {
        reveal(block_checked);
    }
}

/// The last step of a batched request's chain has the batch index and its place in the chain for a
/// name, and the chain leads back from it.
proof fn lemma_last_named(
    step_graph: StepGraph,
    st: PlanInvocation,
    p: PagedInvocation,
    w: PagedRun,
    s: int,
)
    requires
        record_batched_requests(step_graph, st, p, w),
        0 <= s < p.taken.requests.len() && p.taken.requests[s].chain.len() > 0,
    ensures
        ({
            let chain = p.taken.requests[s].chain;
            let key = ItemKey { group: s, index: chain.len() - 1 };
            st.names.contains_key(key) && st.names[key] == chain[chain.len() - 1] && is_chain_to(
                step_graph,
                chain.last(),
                w.edge,
                chain,
            )
        }),
{
    reveal(record_batched_requests);
    let i = p.taken.requests[s].chain.len() - 1;
    assert(st.names.contains_key(ItemKey { group: s, index: i }));
}

/// `record_batched_requests` also holds in another step graph that has the chains of the record's
/// batched requests: the names, the store and the edge are the same.
proof fn lemma_rows_in_step_graph(
    step_graphs: (StepGraph, StepGraph),
    st0: PlanInvocation,
    st: PlanInvocation,
    p: PagedInvocation,
    w0: PagedRun,
    w: PagedRun,
)
    requires
        record_batched_requests(step_graphs.0, st0, p, w0),
        st0.names == st.names && w0.store == w.store && w0.units == w.units && w0.edge == w.edge,
        forall|s: int|
            0 <= s < p.taken.requests.len() && (#[trigger] p.taken.requests[s]).chain.len() > 0
                ==> is_chain_to(
                step_graphs.1,
                p.taken.requests[s].chain.last(),
                w.edge,
                p.taken.requests[s].chain,
            ),
    ensures
        record_batched_requests(step_graphs.1, st, p, w),
{
    reveal(record_batched_requests);
}

/// **The batched requests of a record, for the run's own graph**: what the record's block names is
/// what the record took (`cells_named`), and the chain of a step that the run has is the same in
/// the graph of the run as in the one where later steps are linked.
pub(super) proof fn lemma_rows_named<U>(g: Paging<U>, n: int)
    requires
        paging_base(g),
        0 <= n <= g.lw.last_record,
        pool_read(g.x.raw),
        reads_pages(g.x.raw, g.lw.r.invocations[n].plan as int),
    ensures
        record_batched_requests(
            g.lw.r.step_graph,
            g.lw.r.invocations[n],
            paged_at(g, n),
            paged_run(g),
        ),
        paged_at(g, n).taken.leaves || only_reads(g.x.raw, g.lw.r.invocations[n].plan as int),
{
    let (x, r) = (g.x, g.lw.r);
    let (m, block) = given_block(x, r, n);
    let (st, p, w) = (r.invocations[n], paged_at(g, n), paged_run(g));
    lemma_token_record(g, n);
    reveal(paging_base);
    let w0 = PagedRun {
        records: Seq::empty(),
        store: x.chain[g.e].0,
        units: x.chain[g.e].1,
        edge: x.edge,
    };
    assert(record_batched_requests(x.step_graph, bare(x.lists.2[n]), p, w0) && x.taken[n].leaves)
        by {
        reveal(block_stands);
        assert(cells_named(x, m, n));
        assert(x.chain[g.e].0 == w0.store);
        // Whether the record leaves its rows says nothing of which rows it ran.
        assert(p.taken == x.taken[n] || p.taken == x.taken[n].reading());
        reveal(record_batched_requests);
    }
    assert(bare(x.lists.2[n]).names == st.names);
    assert forall|s: int|
        0 <= s < p.taken.requests.len() && (#[trigger] p.taken.requests[s]).chain.len()
            > 0 implies is_chain_to(
        r.step_graph,
        p.taken.requests[s].chain.last(),
        w.edge,
        p.taken.requests[s].chain,
    ) by {
        let chain = p.taken.requests[s].chain;
        let key = ItemKey { group: s, index: chain.len() - 1 };
        lemma_last_named(x.step_graph, bare(x.lists.2[n]), p, w0, s);
        assert(st.names.contains_key(key) && st.names[key] == chain[chain.len() - 1]);
        lemma_name_ran(r, n, key);
        assert forall|i: int| 0 <= i < r.step_graph.steps.len() implies x.step_graph.steps[i]
            == r.step_graph.steps[i] by {}
        lemma_chain_before(r.step_graph, x.step_graph, chain.last(), w.edge, chain);
    }
    lemma_rows_in_step_graph((x.step_graph, r.step_graph), bare(x.lists.2[n]), st, p, w0, w);
}

/// **No record runs a step that a request of it had before**: the session noted it of the block
/// (`cells_named`).
pub(super) proof fn lemma_older_not_run<U>(g: Paging<U>, n: int, at: (int, int))
    requires
        paging_base(g),
        0 <= n <= g.lw.last_record,
        pool_read(g.x.raw),
        reads_pages(g.x.raw, g.lw.r.invocations[n].plan as int),
        0 <= at.0 < paged_at(g, n).taken.requests.len(),
        0 <= at.1 < paged_at(g, n).taken.requests[at.0].old,
    ensures
        !g.lw.r.invocations[n].steps.contains(paged_at(g, n).taken.requests[at.0].chain[at.1]),
{
    let (x, r, t) = (g.x, g.lw.r, paged_at(g, n).taken);
    let (m, block) = given_block(x, r, n);
    lemma_token_record(g, n);
    assert(t == x.taken[n] || t == x.taken[n].reading());
    reveal(block_stands);
    assert(cells_named(x, m, n));
    assert(!x.lists.2[n].steps.contains(x.taken[n].requests[at.0].chain[at.1]));
}

// ---------------------------------------------------------------- The guards of the facts
/// The cache fact with ids `ids` is over the record's tables of a store, `x.2`, on a chain of its
/// own.
proof fn lemma_ids_opened(d: DeploymentData, p: int, po: InvocationPlaces, ids: KvIds) -> (x: (
    KvIds,
    StagedCopy,
    int,
))
    requires
        places_opened(d, p, po),
        apart_in(d, p, ids),
    ensures
        0 <= x.2 < po.cells@.len(),
        cells_opened(d, p, po.cells@[x.2].at, x.0, x.1),
        x.0.lens == ids.lens && x.0.kind == ids.kind && x.0.first == ids.first && x.0.block
            == ids.block,
        po.cells@[x.2].blocks@.contains(ids.block),
{
    reveal(apart_in);
    let pd = d.plans@[p];
    let (u, j, i) = choose|u: int, j: int, i: int|
        0 <= u < pd.units@.len() && 0 <= j
            < d.contracts@[pd.units@[u].contract.0 as int].events@.len() && 0 <= i
            < d.contracts@[pd.units@[u].contract.0 as int].events@[j].int_pre@.len() && (
        #[trigger] d.contracts@[pd.units@[u].contract.0 as int].events@[j].int_pre@[i]).den()
            == kv_fact(ids);
    let a = d.contracts@[pd.units@[u].contract.0 as int].events@[j].int_pre@[i];
    lemma_kv_same(ids, ids);
    assert(names_slots(a.den()));
    assert(apart_at(d, p, po.cells@, po.requests_param, u, j, i)) by {
        reveal(places_opened);
        reveal(cells_everywhere);
    }
    reveal(apart_at);
    let e = choose|e: int|
        0 <= e < po.cells@.len() && apart_of(
            d,
            p,
            #[trigger] po.cells@[e],
            po.requests_param,
            (u, j, i),
        );
    reveal(apart_of);
    let (ids2, c) = choose|ids2: KvIds, c: StagedCopy|
        a.den() == kv_fact(ids2) && po.cells@[e].blocks@.contains(ids2.block)
            && #[trigger] cells_opened(d, p, po.cells@[e].at, ids2, c) && stands_before(
            (c.upload, 0usize),
            u,
            j,
        );
    lemma_kv_same(ids2, ids);
    (ids2, c, e)
}

/// Buffer `b` of frame `f` is listed, and lies on the device of buffer `l`.
spec fn on_one_device(f: FrameData, b: u64, l: u64) -> bool {
    b < f.buffers@.len() && f.buffers@[b as int].alloc < f.allocs@.len() && device_of(f, b)
        == device_of(f, l)
}

/// What verified startup found of an exit fact about kept pages: the cache fact whose tables it
/// reads, on the device of its cells, the store that has them, and how the fact counts its cached
/// positions.
ghost struct ExitRead {
    /// The cache fact.
    ids: KvIds,
    /// The chain of copies that brings its block.
    chain: StagedCopy,
    /// The place of its store among the plan's.
    store: int,
    /// The fact's length guard.
    len: RowGuard,
    /// Its block table.
    key: PageKey,
    /// Its table of the pages that have left.
    first: Option<ReleasedPageCounts>,
}

/// **An exit fact counts its cached positions by the lengths in a device's copy of its own store's
/// tables**, with its batch index bounded by the parameter that counts the batch. It finds its
/// pages in that store's block table, counted from its first pages, and its cells lie on that
/// device.
proof fn lemma_exit_guard(d: DeploymentData, p: int, po: InvocationPlaces, y: int) -> (o: ExitRead)
    requires
        places_opened(d, p, po),
        0 <= p < d.plans@.len() && 0 <= y < d.plans@[p].exit@.len(),
        paged(d.plans@[p].exit@[y]),
    ensures
        0 <= o.store < po.cells@.len() && cells_opened(d, p, po.cells@[o.store].at, o.ids, o.chain),
        po.requests_param == Some(o.len.reqs),
        only_reads_pages(d, p) || o.len.buffer == o.ids.lens.buf && o.len.at == o.ids.lens.at
            && o.len.kind.den() == o.ids.kind.den(),
        d.plans@[p].exit@[y] is Stores,
        d.plans@[p].exit@[y].den() matches MemAssert::Stores { view, .. } && view.guards.contains(
            length_guard(o.len),
        ) && o.len.row < view.bounds.len() && view.bounds[o.len.row as int]
            == batched_request_bound(o.len.reqs),
        found_at(d.plans@[p].exit@[y].den(), o.key, o.first) && first_page_table_matches(
            o.first,
            o.ids.first,
            o.ids.kind,
        ),
        po.cells@[o.store].blocks@.contains(BufferIx(o.key.table)),
        forall|c: int|
            0 <= c < d.plans@[p].exit@[y]->Stores_view.cells@.len() ==> #[trigger] on_one_device(
                d.plans@[p].frame,
                d.plans@[p].exit@[y]->Stores_view.cells@[c].buffer.0,
                o.ids.lens.buf,
            ),
{
    let a = d.plans@[p].exit@[y];
    assert(exits_read_cache_lengths(d, p, po.requests_param)) by {
        reveal(places_opened);
    }
    let (g, ids0) = lemma_exits_read_cache_lengths(d, p, po.requests_param, y);
    lemma_lens_named(d, p, a, g, ids0, po.requests_param);
    let (k, f) = choose|k: PageKey, f: Option<ReleasedPageCounts>| #[trigger]
        found_at(a.den(), k, f) && first_page_table_matches(f, ids0.first, ids0.kind) && k.table
            == ids0.block.0;
    let o = lemma_ids_opened(d, p, po, ids0);
    reveal(AssertData::den);
    reveal(ViewData::den);
    let v = a.den()->Stores_view;
    assert(v.guards == affines_den(a->Stores_view.guards@) && v.bounds == linears_den(
        a->Stores_view.bounds@,
    ));
    assert(v.bounds[g.row as int] == a->Stores_view.bounds@[g.row as int].den());
    assert(ids0.block == BufferIx(k.table));
    ExitRead { ids: o.0, chain: o.1, store: o.2, len: g, key: k, first: f }
}

/// The store among the plan's whose block table a buffer is one of, where the tables of the stores
/// lie apart.
proof fn lemma_store_by_block(
    po: InvocationPlaces,
    ts: Seq<SpecTableShape>,
    b: BufferIx,
    x: int,
    e: int,
)
    requires
        stores_on(po.cells@, ts) && rows_apart(ts),
        0 <= x < po.cells@.len() && 0 <= e < ts.len(),
        po.cells@[x].blocks@.contains(b) && is_table(ts[e], b),
    ensures
        x == e && po.cells@.len() == ts.len(),
{
    reveal(stores_on);
    reveal(blocks_on);
    let bs = po.cells@[x].blocks@;
    assert(blocks_on(bs, ts[x]));
    assert(bs[bs.index_of(b)] == b);
    reveal(rows_apart);
}

/// **The store whose page table is `b`, of the plan of record `n`, is the store of `g`**, and its
/// tables are the ones that the record's check judged.
pub(super) proof fn lemma_store_here<U>(g: Paging<U>, n: int, b: BufferIx, e: int)
    requires
        paging_right(g),
        0 <= n <= g.lw.last_record,
        pool_read(g.x.raw) && reads_pages(g.x.raw, g.lw.r.invocations[n].plan as int),
        is_table(g.ts[g.e], b),
        store_of(g.x.opened[g.lw.r.invocations[n].plan as int].spec_table_places(), e, b),
    ensures
        e == g.e && g.x.opened[g.lw.r.invocations[n].plan as int].spec_table_places().cells@[e].at
            == paged_at(g, n).tables.cells,
        g.x.lists.2[n].plan == g.lw.r.invocations[n].plan,
{
    let (x, r) = (g.x, g.lw.r);
    let po = x.opened[r.invocations[n].plan as int].spec_table_places();
    lemma_tables_match(g, n);
    lemma_token_record(g, n);
    let (made, block) = given_block(x, r, n);
    assert(x.lists.2[n].plan == r.invocations[n].plan && stores_on(po.cells@, g.ts) && rows_apart(
        g.ts,
    ) && 0 <= g.e < g.ts.len()) by {
        reveal(paging_base);
        reveal(block_stands);
    }
    if po.cells@.len() != 1 {
        lemma_store_by_block(po, g.ts, b, e, g.e);
    }
}

/// Two facts in the same cells find their pages in one table.
proof fn lemma_same_table(a: AssertData, b: AssertData, k: PageKey, h: PageKey)
    requires
        same_cells(a.den(), b.den()) && paged(a),
        found_by_page(a.den(), k) && found_by_page(b.den(), h),
    ensures
        k.table == h.table && k.width == h.width && k.kind.den() == h.kind.den(),
{
    reveal(AssertData::den);
    reveal(ViewData::den);
    let v = a.den()->Stores_view;
    let c = lemma_paged_word(a);
    assert(v.cells[c] == a->Stores_view.cells@[c].den());
    lemma_cells_load(a.den(), k, c, 0);
    lemma_cells_load(b.den(), h, c, 0);
    assert(page_word(k) == page_word(h));
    assert(page_word(k).index.terms[0] == page_word(h).index.terms[0]);
}

/// Every plan that reads pages states at its exit, in the same cells, a paged value that any plan's
/// entry reads.
proof fn lemma_stated_at(d: DeploymentData, q: int, f: int, p: int) -> (y: int)
    requires
        kept_placed(d),
        0 <= q < d.plans@.len() && 0 <= f < d.plans@[q].entry@.len() && paged(
            d.plans@[q].entry@[f],
        ),
        0 <= p < d.plans@.len() && reads_pages(d, p),
    ensures
        0 <= y < d.plans@[p].exit@.len() && same_cells(
            d.plans@[q].entry@[f].den(),
            d.plans@[p].exit@[y].den(),
        ),
{
    reveal(kept_placed);
    assert(entry_placed(d, q, f));
    reveal(entry_placed);
    assert(states(d, p, d.plans@[q].entry@[f]));
    reveal(states);
    choose|y: int|
        0 <= y < d.plans@[p].exit@.len() && same_cells(
            d.plans@[q].entry@[f].den(),
            #[trigger] d.plans@[p].exit@[y].den(),
        )
}

/// Facts in the same cells are paged alike, and lie in the same buffers.
proof fn lemma_paged_there(a: AssertData, b: AssertData)
    requires
        same_cells(a.den(), b.den()),
        paged(a),
    ensures
        a is Stores && b is Stores && paged(b),
        a->Stores_view.cells@.len() == b->Stores_view.cells@.len(),
        forall|c: int|
            0 <= c < a->Stores_view.cells@.len() ==> (#[trigger] a->Stores_view.cells@[c]).buffer
                == b->Stores_view.cells@[c].buffer,
{
    reveal(AssertData::den);
    reveal(ViewData::den);
    let (v, w) = (a->Stores_view, b->Stores_view);
    assert(v.den().cells == w.den().cells);
    assert forall|c: int| 0 <= c < v.cells@.len() implies (#[trigger] v.cells@[c]).buffer
        == w.cells@[c].buffer by {
        assert(v.den().cells[c] == v.cells@[c].den() && w.den().cells[c] == w.cells@[c].den());
    }
    lemma_same_paged(a, b);
}

/// What verified startup found of an entry fact about kept pages: its guard for the older cached
/// positions, its block table and its table of the pages that have left.
type EntryRead = (ReadGuard, PageKey, Option<ReleasedPageCounts>);

/// **A paged entry fact counts its cached positions by the tables of its record's block**: those of
/// store `on.1`, in whose block table (of all, `on.0`) the fact finds its pages. Its batch index is
/// bounded by the parameter that counts the batch.
proof fn lemma_entry_guard(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    f: int,
    on: (Seq<SpecTableShape>, int),
) -> (t: EntryRead)
    requires
        places_opened(d, q, po) && kept_placed(d),
        0 <= q < d.plans@.len() && 0 <= f < d.plans@[q].entry@.len() && paged(
            d.plans@[q].entry@[f],
        ),
        reads_pages(d, q),
        stores_on(po.cells@, on.0) && rows_apart(on.0) && 0 <= on.1 < on.0.len(),
        forall|key: PageKey| #[trigger]
            found_by_page(d.plans@[q].entry@[f].den(), key) ==> is_table(
                on.0[on.1],
                BufferIx(key.table),
            ),
    ensures
        on.1 < po.cells@.len() && reads_from(d.plans@[q].entry@[f].den(), t.0, t.2) && found_at(
            d.plans@[q].entry@[f].den(),
            t.1,
            t.2,
        ),
        lens_judged(t.0.len, po.cells@[on.1].at) && po.cells@[on.1].at.starts == (TableAt {
            buf: t.0.starts,
            at: t.0.starts_at,
        }),
        first_page_table_matches(t.2, first_of_cells(po.cells@[on.1].at), po.cells@[on.1].at.kind),
        po.requests_param == Some(t.0.len.reqs),
{
    let a = d.plans@[q].entry@[f];
    assert(coral_runtime_table_checks::staged_facts::exit_lens::paged_entries_read_stores(
        d,
        q,
        po.cells@,
        po.requests_param,
    )) by {
        reveal(places_opened);
    }
    let (e, h, w) = lemma_entries_judged(d, q, po.cells@, po.requests_param, f);
    let key = lemma_finds_from(a, w);
    // The store whose cells it reads by is the one whose block table it reads: no buffer is a copy
    // of two.
    assert(e == on.1 && po.cells@.len() == on.0.len()) by {
        reveal(stores_on);
        if po.cells@.len() != 1 {
            let k = lemma_finds_by(a, w, po.cells@[e].blocks@);
            assert(found_by_page(a.den(), k)) by {
                reveal(found_by_page);
            }
            lemma_store_by_block(po, on.0, BufferIx(k.table), e, on.1);
        }
    }
    (h, key, w)
}

/// The cells of a paged entry fact lie on a device that is no host.
proof fn lemma_paged_off_host(d: DeploymentData, q: int, po: InvocationPlaces, f: int)
    requires
        places_opened(d, q, po) && kept_placed(d),
        0 <= q < d.plans@.len() && 0 <= f < d.plans@[q].entry@.len() && paged(
            d.plans@[q].entry@[f],
        ),
        reads_pages(d, q),
    ensures
        off_host(d, q, d.plans@[q].entry@[f]),
{
    let a = d.plans@[q].entry@[f];
    let y = lemma_stated_at(d, q, f, q);
    let b = d.plans@[q].exit@[y];
    lemma_paged_there(a, b);
    let o = lemma_exit_guard(d, q, po, y);
    let (ids, c) = (o.ids, o.chain);
    assert(part_copy(d, q, c) && ids.lens.buf == c.dst.0) by {
        reveal(cells_opened);
        reveal(cells_placed);
    }
    lemma_part_off_host(d, q, c);
    let (v, w) = (a->Stores_view, b->Stores_view);
    assert forall|i: int| 0 <= i < v.cells@.len() implies !on_host(
        d,
        q,
        (#[trigger] v.cells@[i]).buffer.0,
    ) by {
        assert(v.cells@[i].buffer == w.cells@[i].buffer);
        assert(on_one_device(d.plans@[q].frame, w.cells@[i].buffer.0, ids.lens.buf));
    }
    let there = lemma_paged_word(a);
    assert(v.cells@.len() > 0);
    reveal(off_host);
}

// ---------------------------------------------------------------- The tables in memory
/// **The page table holds the pages that the record was checked with**, where the GPU's copy has
/// the words `words`.
pub(super) proof fn lemma_pages_at(
    m: Mem,
    args: Args,
    key: PageKey,
    k: int,
    j: JudgedTables,
    words: Seq<u32>,
    width: int,
)
    requires
        buffer_holds_words(m, args, BufferIx(key.table), words),
        pages_there(words, width, j.pages.units),
        key.width == width && key.kind is I32 && k * key.rows == j.cells.cells,
        exists|w: Option<CellWords>| cells_say(w, j.pages, j.batch, j.cells),
    ensures
        pages_at(m, args, key, k, j),
{
    reveal(pages_at);
    let w = choose|w: Option<CellWords>| cells_say(w, j.pages, j.batch, j.cells);
    let c = j.cells.cells as int;
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    assert forall|s: int, p: int|
        0 <= s < j.batch.requests@.len() && 0 <= p && (first_listed_page(j, s) + p) * j.cells.cells
            < j.batch.requests@[s].old + j.batch.requests@[s].count implies #[trigger] page_read(
        m,
        args,
        key,
        s,
        p,
    ) == Some(page_of(j, s, first_listed_page(j, s) + p)) by {
        let request = j.batch.requests@[s];
        assert(request_fits(j.pages, s, request, j.cells));
        reveal(request_fits);
        let (first, n) = (first_listed_page(j, s), j.pages.units@[s].len() as int);
        assert(p < n) by {
            lemma_mul_is_commutative(c, first + n);
            lemma_mul_strict_inequality_converse(first + p, first + n, c);
        }
        reveal(pages_in_table_below);
        assert(page_at(words, width, j.pages.units, s, p));
        reveal(buffer_holds_words);
        assert(buffer_word(m, args, BufferIx(key.table), key.kind, width * s + p) == Some(
            words[width * s + p] as int,
        ));
    }
    assert forall|s: int| 0 <= s < j.batch.requests@.len() implies {
        let (first, n) = (#[trigger] first_listed_page(j, s), j.pages.units@[s].len());
        &&& 0 <= first && j.batch.requests@[s].old + j.batch.requests@[s].count <= j.cells.cells * (
        first + n)
        &&& n > 0 ==> n <= key.width
    } by {
        let n = j.pages.units@[s].len() as int;
        assert(request_fits(j.pages, s, j.batch.requests@[s], j.cells));
        reveal(request_fits);
        reveal(pages_in_table_below);
        if n > 0 {
            assert(page_at(words, width, j.pages.units, s, n - 1));
        }
    }
}

/// The parameters of a token record count its batch.
proof fn lemma_batch_counted(m: InvocationCheckInputs, block: Seq<u8>, args: Args, p: u64)
    requires
        block_checked(block, m) && params_are(m.params, args),
        m.requests_param == Some(p),
    ensures
        m.batch is Some,
        args.ints.contains_key(coral_spec::execution::memory::ParamId(p as nat))
            && args.ints[coral_spec::execution::memory::ParamId(p as nat)]
            == m.batch->0.requests@.len(),
{
    reveal(block_checked);
    reveal(params_are);
}

/// **The record's tables of every store, `e`, in its inbox at its start and at its end**, are those
/// of its batch and the store's pages.
proof fn lemma_store_matches<U>(g: Paging<U>, n: int, e: int)
    requires
        paging_right(g),
        0 <= n <= g.lw.last_record,
        pool_read(g.x.raw) && reads_pages(g.x.raw, g.lw.r.invocations[n].plan as int),
        0 <= e < given_block(g.x, g.lw.r, n).0.cells.len(),
    ensures
        ({
            let (st, m) = (g.lw.r.invocations[n], given_block(g.x, g.lw.r, n).0);
            &&& m.cells == g.x.opened[st.plan as int].spec_table_places().cells@
            &&& cells_say(
                cells_at(invocation_entry(st), st.args, m.cells[e].at),
                m.pages[e],
                m.batch->0,
                m.cells[e].at,
            ) && cells_say(
                cells_at(invocation_exit(st), st.args, m.cells[e].at),
                m.pages[e],
                m.batch->0,
                m.cells[e].at,
            )
            &&& parts_apart(m.parts) && parts_cover(
                m.parts,
                given_block(g.x, g.lw.r, n).1.len() as int,
            )
            &&& cells_place(m.parts, m.cells[e].at) matches Some(w) && cells_say(
                Some(cells_of(given_block(g.x, g.lw.r, n).1, w)),
                m.pages[e],
                m.batch->0,
                m.cells[e].at,
            )
        }),
{
    let (x, r) = (g.x, g.lw.r);
    let st = r.invocations[n];
    let (m, block) = given_block(x, r, n);
    lemma_token_record(g, n);
    lemma_shape(g, n);
    reveal(block_stands);
    assert(x.lists.2[n].plan == st.plan) by {
        reveal(paging_base);
    }
    assert(block_in(invocation_entry(st), st.args, m.parts, block)) by {
        reveal(coral_runtime_execution::session::cache_slots::block_everywhere);
        assert(invocation_entry(st) == st.units[0].events[0].m0);
    }
    reveal(block_checked);
    reveal(block_cells_say);
    assert(cells_place(m.parts, m.cells[e].at) is Some);
    lemma_parts_inside(m.parts, block.len() as int);
    lemma_cells_placed(invocation_entry(st), st.args, m.parts, block, m.cells[e].at);
    lemma_cells_placed(invocation_exit(st), st.args, m.parts, block, m.cells[e].at);
}

/// **The record's tables of the store, in its inbox at its start and at its end**, are those of its
/// batch, and the parameter that bounds the batch index counts that batch.
proof fn lemma_tables_match<U>(g: Paging<U>, n: int)
    requires
        paging_right(g),
        0 <= n <= g.lw.last_record,
        pool_read(g.x.raw) && reads_pages(g.x.raw, g.lw.r.invocations[n].plan as int),
    ensures
        ({
            let (st, j) = (g.lw.r.invocations[n], paged_at(g, n).tables);
            let po = g.x.opened[st.plan as int].spec_table_places();
            &&& g.e < po.cells@.len() && po.cells@[g.e].at == j.cells
            &&& cells_say(
                cells_at(invocation_entry(st), st.args, j.cells),
                j.pages,
                j.batch,
                j.cells,
            ) && cells_say(
                cells_at(invocation_exit(st), st.args, j.cells),
                j.pages,
                j.batch,
                j.cells,
            )
            &&& po.requests_param matches Some(p) ==> judged(invocation_entry(st), st.args, j, p)
        }),
{
    let (x, r) = (g.x, g.lw.r);
    let st = r.invocations[n];
    let (m, block) = given_block(x, r, n);
    lemma_token_record(g, n);
    lemma_shape(g, n);
    reveal(block_stands);
    assert(x.lists.2[n].plan == st.plan) by {
        reveal(paging_base);
    }
    let po = x.opened[st.plan as int].spec_table_places();
    lemma_store_matches(g, n, g.e);
    if let Some(p) = po.requests_param {
        lemma_batch_counted(m, block, st.args, p);
        reveal(judged);
    }
}

/// A finished record has the units and events of its plan, at arguments that fit it.
proof fn lemma_shape<U>(g: Paging<U>, n: int)
    requires
        paging_right(g),
        0 <= n <= g.lw.last_record,
    ensures
        ({
            let (d, st) = (g.x.raw.den(), g.lw.r.invocations[n]);
            &&& st.plan < g.x.raw.plans@.len() && st.units.len()
                == d.plans[st.plan as int].units.len() && st.units.len() > 0
            &&& args_ok(d, st.plan, st.args) && st.units[0].events.len() > 0
            &&& forall|u: int|
                0 <= u < st.units.len() ==> (#[trigger] st.units[u]).events.len() == contract_of(
                    d,
                    st.plan,
                    u,
                ).events.len()
        }),
{
    let (d, r) = (g.x.raw.den(), g.lw.r);
    reveal(paging_base);
    lemma_finished_invocations(d, r, g.lw.last_record);
    assert(invocation_physical(d, r.invocations[n]));
    reveal(invocation_physical);
    assert(invocation_shape_ok(d, r.invocations[n]) && invocation_args_ok(d, r.invocations[n]));
    lemma_events_there(d, r, g.lw.last_record, n);
}

/// The first unit of a finished record has an event.
proof fn lemma_events_there(
    d: coral_spec::execution::plan_verifier::Deployment,
    r: Run,
    k: nat,
    n: int,
)
    requires
        unfinished_physical(d, r, k),
        0 <= n <= k,
        r.invocations[n].units.len() > 0,
    ensures
        r.invocations[n].units[0].events.len() > 0,
{
    lemma_finished_invocations(d, r, k);
    assert(invocation_physical(d, r.invocations[n]));
    reveal(invocation_physical);
}

/// **The store's block table, at the record's start, where each of its units starts and at its
/// end**, for each key by which an entry fact of a plan finds a page of the store. `at`: a plan's
/// entry fact, whose cached positions stand for `places` cells each; `n`: the record.
pub(super) proof fn lemma_table_there<U>(
    g: Paging<U>,
    n: int,
    at: (int, int),
    key: PageKey,
    places: int,
)
    requires
        paging_right(g),
        0 <= n <= g.lw.last_record,
        pool_read(g.x.raw) && reads_pages(g.x.raw, g.lw.r.invocations[n].plan as int),
        0 <= at.0 < g.x.raw.plans@.len() && 0 <= at.1 < g.x.raw.plans@[at.0].entry@.len() && paged(
            g.x.raw.plans@[at.0].entry@[at.1],
        ),
        found_by_page(g.x.raw.plans@[at.0].entry@[at.1].den(), key) && is_table(
            g.ts[g.e],
            BufferIx(key.table),
        ),
        named_by_cached_position(g.x.raw.plans@[at.0].entry@[at.1].den(), places),
    ensures
        pages_at(
            invocation_entry(g.lw.r.invocations[n]),
            g.lw.r.invocations[n].args,
            key,
            places,
            paged_at(g, n).tables,
        ),
        pages_at(
            invocation_exit(g.lw.r.invocations[n]),
            g.lw.r.invocations[n].args,
            key,
            places,
            paged_at(g, n).tables,
        ),
        forall|u: int|
            0 <= u < g.lw.r.invocations[n].units.len() ==> pages_at(
                entry(#[trigger] g.lw.r.invocations[n].units[u]),
                g.lw.r.invocations[n].args,
                key,
                places,
                paged_at(g, n).tables,
            ),
{
    let (x, r, dx) = (g.x, g.lw.r, g.x.raw);
    let (st, q) = (r.invocations[n], r.invocations[n].plan as int);
    let (m, block) = given_block(x, r, n);
    let j = paged_at(g, n).tables;
    lemma_token_record(g, n);
    lemma_tables_match(g, n);
    reveal(paging_base);
    assert(pages_checked(x, q) && x.opened[q].spec_table_places().cells@ == m.cells) by {
        reveal(block_stands);
    }
    assert(places * key.rows == j.cells.cells) by {
        reveal(pages_checked);
        assert(x.opened[q].spec_table_places().cells@[g.e].at == j.cells);
    }
    reveal(tables_hold);
    let t = g.ts[g.e];
    assert(coral_runtime_table_checks::staged_facts::table_words::plan_reads(dx, at.0, t)) by {
        reveal(table_read);
    }
    lemma_page_reads(dx, at.0, t, dx.plans@[at.0].entry@[at.1], key);
    assert(buffer_read_by_entry(dx, BufferIx(key.table))) by {
        assert(pages_checked(x, at.0));
        reveal(pages_checked);
        let f = choose|f: int| entry_word_buffer(dx, at.0, f, key.table);
        assert(entry_word_buffer(dx, at.0, f, BufferIx(key.table).0));
    }
    // The update of this store's table that went before the record.
    let notes = x.tables[g.e].notes;
    assert(table_words_noted(notes, n, m.pages[g.e].units)) by {
        reveal(block_stands);
        assert(plan_reads_block_table(m, g.e));
    }
    reveal(table_words_noted);
    let i = choose|i: int|
        0 <= i < notes.0.len() && i < notes.1.len() && #[trigger] notes.1[i] == n && pages_there(
            notes.0[i].update.after,
            notes.0[i].update.width,
            m.pages[g.e].units,
        );
    let words = notes.0[i].update.after;
    assert(is_table(t, BufferIx(key.table)));
    lemma_pages_at(invocation_entry(st), st.args, key, places, j, words, t.width);
    lemma_pages_at(invocation_exit(st), st.args, key, places, j, words, t.width);
    assert forall|u: int| 0 <= u < st.units.len() implies pages_at(
        entry(#[trigger] st.units[u]),
        st.args,
        key,
        places,
        j,
    ) by {
        lemma_pages_at(entry(st.units[u]), st.args, key, places, j, words, t.width);
    }
}

// ---------------------------------------------------------------- The parts
/// **The reader's own tables** (`entry_reads_cell_tables`).
proof fn lemma_entry_tables<U>(g: Paging<U>, n: int, f: int)
    requires
        paging_right(g),
        0 <= n <= g.lw.last_record,
        paged_entry(g.x.raw, g.lw.r, n, f),
        found_here(g, g.lw.r.invocations[n].plan as int, f),
    ensures
        entry_judged(
            g.lw.r.invocations[n],
            entry_of(g.x.raw.den(), g.lw.r, n)[f],
            paged_at(g, n).tables,
        ),
{
    let (x, r, dx) = (g.x, g.lw.r, g.x.raw);
    let (st, q) = (r.invocations[n], r.invocations[n].plan as int);
    let (a, j, po) = (
        dx.plans@[q].entry@[f],
        paged_at(g, n).tables,
        x.opened[q].spec_table_places(),
    );
    lemma_reads(dx, q, f);
    lemma_tables_match(g, n);
    lemma_token_record(g, n);
    lemma_entry_den(dx, r, n, f);
    assert(places_opened(dx, q, po) && kept_placed(dx) && stores_on(po.cells@, g.ts) && rows_apart(
        g.ts,
    ) && 0 <= g.e < g.ts.len()) by {
        reveal(paging_base);
        reveal(block_stands);
    }
    let t = lemma_entry_guard(dx, q, po, f, (g.ts, g.e));
    assert(entry_tables(invocation_entry(st), st.args, a.den(), j, t));
    assert forall|key: PageKey, w: Option<ReleasedPageCounts>, k: int| #[trigger]
        found_at(a.den(), key, w) && #[trigger] named_by_cached_position(
            a.den(),
            k,
        ) implies pages_at(invocation_entry(st), st.args, key, k, j) by {
        assert(found_by_page(a.den(), key)) by {
            reveal(found_by_page);
        }
        lemma_table_there(g, n, (q, f), key, k);
    }
    reveal(entry_judged);
}

/// A plan with a paged entry fact reads pages, and so some plan does.
pub(super) proof fn lemma_reads(d: DeploymentData, q: int, f: int)
    requires
        0 <= q < d.plans@.len() && 0 <= f < d.plans@[q].entry@.len() && paged(
            d.plans@[q].entry@[f],
        ),
    ensures
        reads_pages(d, q) && pool_read(d),
{
    reveal(reads_pages);
    reveal(pool_read);
}

/// Entry fact `f` of record `n` is its plan's.
pub(super) proof fn lemma_entry_den(dx: DeploymentData, r: Run, n: int, f: int)
    requires
        paged_entry(dx, r, n, f),
    ensures
        0 <= f < entry_of(dx.den(), r, n).len() && entry_of(dx.den(), r, n)[f]
            == dx.plans@[r.invocations[n].plan as int].entry@[f].den(),
{
    reveal(PlanData::den);
    assert(dx.den().plans[r.invocations[n].plan as int]
        == dx.plans@[r.invocations[n].plan as int].den());
}

/// Exit fact `y` of record `n` is its plan's.
proof fn lemma_exit_den(dx: DeploymentData, r: Run, n: int, y: int)
    requires
        r.invocations[n].plan < dx.plans@.len() && 0 <= y < exit_of(dx.den(), r, n).len(),
    ensures
        y < dx.plans@[r.invocations[n].plan as int].exit@.len() && exit_of(dx.den(), r, n)[y]
            == dx.plans@[r.invocations[n].plan as int].exit@[y].den(),
{
    reveal(PlanData::den);
    assert(dx.den().plans[r.invocations[n].plan as int]
        == dx.plans@[r.invocations[n].plan as int].den());
}

/// **A writer's tables** (`exit_judged`): the exit facts of record `m` in the cells of entry fact
/// `at.1` of a later record `at.0`.
proof fn lemma_exit_tables<U>(g: Paging<U>, of: (int, int), m: int, y: int)
    requires
        paging_right(g),
        0 <= m <= g.lw.last_record,
        paged_there(g.x.raw, of),
        0 <= y < exit_of(g.x.raw.den(), g.lw.r, m).len(),
        same_cells(g.x.raw.plans@[of.0].entry@[of.1].den(), exit_of(g.x.raw.den(), g.lw.r, m)[y]),
        reads_pages(g.x.raw, g.lw.r.invocations[m].plan as int) && paged_at(g, m).taken.leaves,
        found_here(g, of.0, of.1),
    ensures
        exit_judged(
            g.lw.r.invocations[m],
            g.x.raw.plans@[of.0].entry@[of.1].den(),
            exit_of(g.x.raw.den(), g.lw.r, m)[y],
            paged_at(g, m).tables,
        ),
{
    let (x, r, dx) = (g.x, g.lw.r, g.x.raw);
    let (st, p, q) = (r.invocations[m], r.invocations[m].plan as int, of.0);
    let (a, j, po) = (
        dx.plans@[q].entry@[of.1],
        paged_at(g, m).tables,
        x.opened[p].spec_table_places(),
    );
    lemma_reads(dx, q, of.1);
    lemma_tables_match(g, m);
    lemma_token_record(g, m);
    assert(p < dx.plans@.len()) by {
        reveal(paging_base);
    }
    lemma_exit_den(dx, r, m, y);
    let b = dx.plans@[p].exit@[y];
    lemma_paged_there(a, b);
    // The entry fact finds its pages by some key, and the exit fact by the same one.
    let k0 = choose|k0: PageKey| #[trigger] found_by_page(a.den(), k0);
    assert(found_by_page(a.den(), k0)) by {
        reveal(paging_base);
        reveal(kept_placed);
        assert(entry_placed(dx, q, of.1));
        reveal(entry_placed);
        let (k, w) = choose|k: PageKey, w: Option<ReleasedPageCounts>| #[trigger]
            found_at(a.den(), k, w);
        assert(found_by_page(a.den(), k)) by {
            reveal(found_by_page);
        }
    }
    // In both facts a cached position stands for the same number of places.
    let n = choose|n: int| #[trigger] one_key(dx, a, n);
    assert(one_key(dx, a, n) && named_by_cached_position(a.den(), n) && named_by_cached_position(
        b.den(),
        n,
    )) by {
        reveal(paging_base);
        reveal(kept_placed);
        assert(entry_placed(dx, of.0, of.1));
        reveal(entry_placed);
        reveal(one_key);
    }
    lemma_table_there(g, m, of, k0, n);
    // The record leaves its rows, so its plan writes into the pages and counts by its own table.
    assert(!only_reads(dx, p)) by {
        lemma_left_sources(g);
        assert(m < r.invocations.len()) by {
            reveal(paging_base);
        }
        if only_reads(dx, p) {
            assert(!leaves_of(g)(m));
            assert(left_of(g)[m] == log_of(g)[m].reading());
        }
    }
    lemma_exit_reads(g, m, y, (a, k0));
    assert forall|key: PageKey, w: Option<ReleasedPageCounts>, k: int| #[trigger]
        found_at(b.den(), key, w) && #[trigger] named_by_cached_position(b.den(), k) && k * key.rows
            == j.cells.cells implies pages_at(invocation_exit(st), st.args, key, k, j) by {
        assert(found_by_page(b.den(), key)) by {
            reveal(found_by_page);
        }
        lemma_same_table(a, b, k0, key);
        lemma_one_places(b.den(), n, k);
        lemma_same_kind(g, of, (p, y), k0, key);
        assert(k0.rows == key.rows) by {
            reveal(pages_at);
            reveal(named_by_cached_position);
            vstd::arithmetic::mul::lemma_mul_equality_converse(n, k0.rows as int, key.rows as int);
        }
        assert(key == k0);
    }
    reveal(exit_judged);
}

/// Two facts of the session's plans over the store's block table read the page word as the same
/// kind.
proof fn lemma_same_kind<U>(g: Paging<U>, at: (int, int), by: (int, int), k: PageKey, h: PageKey)
    requires
        paging_right(g),
        0 <= at.0 < g.x.raw.plans@.len() && 0 <= at.1 < g.x.raw.plans@[at.0].entry@.len() && paged(
            g.x.raw.plans@[at.0].entry@[at.1],
        ),
        0 <= by.0 < g.x.raw.plans@.len() && 0 <= by.1 < g.x.raw.plans@[by.0].exit@.len() && paged(
            g.x.raw.plans@[by.0].exit@[by.1],
        ),
        found_by_page(g.x.raw.plans@[at.0].entry@[at.1].den(), k) && found_by_page(
            g.x.raw.plans@[by.0].exit@[by.1].den(),
            h,
        ),
        k.table == h.table && is_table(g.ts[g.e], BufferIx(k.table)),
    ensures
        k.kind == h.kind,
{
    let (dx, t) = (g.x.raw, g.ts[g.e]);
    reveal(paging_base);
    reveal(tables_hold);
    assert(coral_runtime_table_checks::staged_facts::table_words::plan_reads(dx, at.0, t)
        && coral_runtime_table_checks::staged_facts::table_words::plan_reads(dx, by.0, t)) by {
        reveal(table_read);
    }
    lemma_page_reads(dx, at.0, t, dx.plans@[at.0].entry@[at.1], k);
    lemma_page_reads(dx, by.0, t, dx.plans@[by.0].exit@[by.1], h);
}

/// **The device's copy of the store's tables, where exit fact `y` of record `m` counts its rows,
/// holds what the record's check judged when the record ends.** `of`: an entry fact in the same
/// cells, of a value in this store, and its block table.
proof fn lemma_exit_reads<U>(g: Paging<U>, m: int, y: int, of: (AssertData, PageKey))
    requires
        paging_right(g),
        0 <= m <= g.lw.last_record,
        pool_read(g.x.raw) && reads_pages(g.x.raw, g.lw.r.invocations[m].plan as int),
        0 <= y < g.x.raw.plans@[g.lw.r.invocations[m].plan as int].exit@.len() && paged(
            g.x.raw.plans@[g.lw.r.invocations[m].plan as int].exit@[y],
        ),
        same_cells(of.0.den(), g.x.raw.plans@[g.lw.r.invocations[m].plan as int].exit@[y].den())
            && paged(of.0),
        found_by_page(of.0.den(), of.1) && is_table(g.ts[g.e], BufferIx(of.1.table)),
        !only_reads(g.x.raw, g.lw.r.invocations[m].plan as int),
    ensures
        exists|t: (RowGuard, PageKey, Option<ReleasedPageCounts>, JudgedTables)| #[trigger]
            exit_counts(
                g.lw.r.invocations[m],
                g.x.raw.plans@[g.lw.r.invocations[m].plan as int].exit@[y].den(),
                paged_at(g, m).tables,
                t,
            ),
{
    let (x, r, dx) = (g.x, g.lw.r, g.x.raw);
    let (st, p) = (r.invocations[m], r.invocations[m].plan as int);
    let (j, po) = (paged_at(g, m).tables, x.opened[p].spec_table_places());
    let b = dx.plans@[p].exit@[y];
    let (made, block) = given_block(x, r, m);
    lemma_token_record(g, m);
    lemma_tables_match(g, m);
    lemma_shape(g, m);
    assert(unfinished_physical(dx.den(), r, g.lw.last_record) && x.lists.2[m].plan == p
        && stores_on(po.cells@, g.ts) && rows_apart(g.ts) && 0 <= g.e < g.ts.len()) by {
        reveal(paging_base);
    }
    reveal(block_stands);
    let o = lemma_exit_guard(dx, p, po, y);
    let (ids, c, t) = (o.ids, o.chain, po.cells@[g.e].at);
    // Its tables are of the store whose block table it reads, which is the entry fact's.
    assert(o.store == g.e) by {
        assert(found_by_page(b.den(), o.key)) by {
            reveal(found_by_page);
        }
        lemma_same_table(of.0, b, of.1, o.key);
        lemma_store_by_block(po, g.ts, BufferIx(o.key.table), o.store, g.e);
    }
    lemma_store_matches(g, m, g.e);
    lemma_tables_placed(dx, p, t, ids, c);
    let there = JudgedTables {
        pages: made.pages[g.e],
        batch: j.batch,
        cells: device_tables(t, ids),
    };
    assert(part_of(po.parts@, c.inbox.0)) by {
        reveal(places_opened);
    }
    let (xm, at) = (
        invocation_exit(st),
        lemma_part_copied(dx, r, (g.lw.last_record, m), (po, block), c),
    );
    lemma_cells_copied(xm, st.args, made.parts, block, t, at, c.dst);
    lemma_batch_counted(made, block, st.args, o.len.reqs);
    assert(judged(invocation_exit(st), st.args, there, o.len.reqs)) by {
        reveal(judged);
    }
    assert(lens_judged(o.len, there.cells) && first_page_table_matches(
        o.first,
        first_of_cells(there.cells),
        there.cells.kind,
    )) by {
        reveal(cells_opened);
        reveal(cells_placed);
    }
    assert(exit_tables(st, j, o.len, there) && there.pages == j.pages);
    assert(exit_counts(st, b.den(), j, (o.len, o.key, o.first, there))) by {
        reveal(exit_counts);
    }
}

/// Record `m` has the pages of cache `c` in its pool's buffer, and what else of the session the two
/// lemmas below read of it.
pub(super) proof fn lemma_pool_at<U>(g: Paging<U>, c: int, m: int)
    requires
        paging_right(g),
        0 <= m <= g.lw.last_record && 0 <= c < g.pools.len(),
    ensures
        ({
            let (x, st, dx) = (g.x, g.lw.r.invocations[m], g.x.raw);
            &&& unfinished_physical(dx.den(), g.lw.r, g.lw.last_record) && input_bounds_ok(dx)
                && plans_right(dx, x.opened) && written_right(x)
            &&& m < x.kinds.len() && steps_tabled(x.opened[st.plan as int], g.ts) && rows_apart(
                g.ts,
            ) && 0 <= g.e < g.ts.len()
            &&& x.lists.2[m].plan == st.plan && st.plan < dx.plans@.len() && pages_checked(
                x,
                st.plan as int,
            )
            &&& record_kind(x.kinds[m]) == x.opened[st.plan as int].spec_plan_invocation_kind()
            &&& pool_pages(
                st.args,
                dx.den().plans[st.plan as int].frame,
                g.pools[c].0,
                g.pools[c].1,
            )
        }),
{
    reveal(paging_base);
    let r = g.lw.r;
    assert(pages_checked(g.x, r.invocations[m].plan as int));
    assert(record_kind(g.x.kinds[m])
        == g.x.opened[r.invocations[m].plan as int].spec_plan_invocation_kind());
    assert(pool_pages(
        r.invocations[m].args,
        g.x.raw.den().plans[r.invocations[m].plan as int].frame,
        g.pools[c].0,
        g.pools[c].1,
    )) by {
        reveal(pools_held);
    }
}

/// A page of a store has as many cells as the cached positions of a page stand for in any plan's
/// paged entry fact, `n` for each position. `at`: that plan and its fact; `e`: the store.
proof fn lemma_cells_of_key<U>(x: Written<U>, p: int, at: (int, int), key: PageKey, n: int, e: int)
    requires
        pages_checked(x, p) && reads_pages(x.raw, p),
        0 <= at.0 < x.raw.plans@.len() && 0 <= at.1 < x.raw.plans@[at.0].entry@.len(),
        paged(x.raw.plans@[at.0].entry@[at.1]) && found_by_page(
            x.raw.plans@[at.0].entry@[at.1].den(),
            key,
        ),
        named_by_cached_position(x.raw.plans@[at.0].entry@[at.1].den(), n) && 0 <= e
            < x.opened[p].spec_table_places().cells@.len(),
    ensures
        x.opened[p].spec_table_places().cells@[e].at.cells == n * key.rows,
{
    reveal(pages_checked);
}

/// **What a token record leaves of the cache**: every cached position whose cell belongs to none of
/// its new steps. `of`: a later paged entry fact.
proof fn lemma_tokens_left<U>(g: Paging<U>, c: int, m: int, key: PageKey, of: (int, int))
    requires
        paging_right(g),
        0 <= m <= g.lw.last_record && of_store(g, c),
        g.x.kinds[m] is Tokens || g.x.kinds[m] is OneRequest,
        all_plans_write_at_slots(g.x.raw, g.pools[c].0) && !by_number(
            g.x.raw,
            g.lw.r.invocations[m].plan as int,
            g.pools[c].0.layout.pool.0,
        ),
        paged_there(g.x.raw, of),
        found_by_page(g.x.raw.plans@[of.0].entry@[of.1].den(), key) && key.rows
            == g.pools[c].0.rows_per_page,
        named_by_cached_position(g.x.raw.plans@[of.0].entry@[of.1].den(), g.pools[c].0.places),
    ensures
        others_left(g.lw.r, m, g.pools[c].0, paged_at(g, m), g.x.chain[g.e].1),
{
    let (x, r, dx, k) = (g.x, g.lw.r, g.x.raw, g.lw.last_record);
    let (p, cache, rec) = (r.invocations[m].plan as int, g.pools[c].0, paged_at(g, m));
    let (units, t) = (g.pools[c].1, g.ts[g.e]);
    assert(0 <= c < g.pools.len() && units == x.chain[g.e].1 && writers_on(dx, cache, t)) by {
        reveal(of_store);
    }
    let (made, block) = given_block(x, r, m);
    lemma_reads(dx, of.0, of.1);
    lemma_pool_at(g, c, m);
    lemma_steps_read_pages(x, m);
    lemma_token_record(g, m);
    assert(places_opened(dx, p, x.opened[p].spec_table_places())) by {
        reveal(block_stands);
    }
    assert(block_checked(block, made)) by {
        reveal(block_stands);
    }
    let n = cache.places;
    assert(1 <= n) by {
        reveal(named_by_cached_position);
    }
    assert(rec.tables.cells.cells == n * cache.rows_per_page) by {
        lemma_tables_match(g, m);
        lemma_cells_of_key(x, p, of, key, n, g.e);
    }
    assert(rows_left(r, m, cache, rec, units)) by {
        reveal(block_stands);
        lemma_slots_checked(
            dx,
            r,
            (k, m),
            x.opened[p].spec_table_places(),
            (block, made),
            (n * cache.rows_per_page, g.e, g.ts),
            (made.pages[g.e], made.batch->0),
        );
        lemma_rows_left(dx, r, (k, m), cache, t, rec, units);
    }
    if rec.taken.requests.len() == 0 {
        lemma_rows_named(g, m);
        lemma_empty_left(r, m, cache, rec, units, r.step_graph, paged_run(g));
    }
}

/// An empty batch has no new step, so its record leaves every cached position as it was.
proof fn lemma_empty_left(
    r: Run,
    m: int,
    c: PagedCacheLayout,
    rec: PagedInvocation,
    units: int,
    step_graph: StepGraph,
    w: PagedRun,
)
    requires
        rows_left(r, m, c, rec, units),
        record_batched_requests(step_graph, r.invocations[m], rec, w) && rec.taken.requests.len()
            == 0,
    ensures
        no_row_stored(r, m, c, units),
{
    reveal(record_batched_requests);
    reveal(no_row_stored);
    reveal(rows_left);
    assert forall|v: int| 0 <= v < units * c.rows_per_page implies #[trigger] record_misses(
        r,
        m,
        cached_position_bytes(r.invocations[m].args, c, v),
    ) by {
        assert(no_new_step(
            rec.tables.pages,
            rec.tables.batch,
            c.places * c.rows_per_page,
            closing_place(c.places, v),
        )) by {
            reveal(no_new_step);
        }
    }
}

/// The plan of a record that runs no step states no fact that names the slot of a write, unless it
/// leaves alone what any plan finds. Verified startup checked this of it, at the fact `at`.
proof fn lemma_no_slots<U>(x: Written<U>, p: int, at: (int, int, int))
    requires
        pages_checked(x, p),
        takes_no_page(x.opened[p].spec_plan_invocation_kind()) && !keeps_apart(x.raw, p),
        0 <= at.0 < x.raw.den().plans[p].units.len(),
        0 <= at.1 < contract_of(x.raw.den(), p as nat, at.0).events.len(),
        0 <= at.2 < contract_of(x.raw.den(), p as nat, at.0).events[at.1].int_pre.len(),
    ensures
        !names_slots(contract_of(x.raw.den(), p as nat, at.0).events[at.1].int_pre[at.2]),
{
    assert(names_no_row(x.raw.den(), p)) by {
        reveal(pages_checked);
    }
    reveal(names_no_row);
}

/// **What the load, an update and a record that computes a value leave of the cache**: all of it.
/// They took no cell, and their plans state no fact that names the slot of a write.
///
/// `of`: a later paged entry fact of the cache. By it, a plan that only proposes is known to leave
/// the cache's positions alone.
proof fn lemma_none_left<U>(g: Paging<U>, c: int, m: int, of: (int, int))
    requires
        paging_right(g),
        0 <= m <= g.lw.last_record && of_store(g, c),
        !(g.x.kinds[m] is Tokens || g.x.kinds[m] is OneRequest),
        all_plans_write_at_slots(g.x.raw, g.pools[c].0) && pool_read(g.x.raw) && !by_number(
            g.x.raw,
            g.lw.r.invocations[m].plan as int,
            g.pools[c].0.layout.pool.0,
        ),
        paged_there(g.x.raw, of) && stores_cached_positions(
            g.x.raw.plans@[of.0].entry@[of.1].den(),
            g.pools[c].0,
        ),
    ensures
        no_row_stored(g.lw.r, m, g.pools[c].0, g.x.chain[g.e].1),
{
    let (x, r) = (g.x, g.lw.r);
    assert(0 <= c < g.pools.len() && g.pools[c].1 == x.chain[g.e].1) by {
        reveal(of_store);
    }
    lemma_shape(g, m);
    lemma_pool_at(g, c, m);
    let (d, p) = (x.raw.den(), r.invocations[m].plan);
    if keeps_apart(x.raw, p as int) {
        lemma_entry_off_host(g, of);
        lemma_apart_no_row_stored(x.raw, g.lw, m, of, g.pools[c].0, g.pools[c].1);
    } else {
        assert forall|u: int, j: int, i: int|
            0 <= u < r.invocations[m].units.len() && 0 <= j < contract_of(d, p, u).events.len() && 0
                <= i < contract_of(d, p, u).events[j].int_pre.len() implies !names_slots(
            #[trigger] contract_of(d, p, u).events[j].int_pre[i],
        ) by {
            lemma_no_slots(x, p as int, (u, j, i));
        }
        lemma_no_row_stored(x.raw, r, (g.lw.last_record, m), g.pools[c].0, g.pools[c].1);
    }
}

/// **What a record that brought a page back leaves of the cache**: every cell but that page's.
/// `of`: some plan's entry fact about the cache. `n`: a later record.
proof fn lemma_came_left<U>(g: Paging<U>, c: int, m: int, n: int, of: (int, int))
    requires
        paging_right(g),
        0 <= m < n <= g.lw.last_record && of_store(g, c),
        by_number(g.x.raw, g.lw.r.invocations[m].plan as int, g.pools[c].0.layout.pool.0),
        page_kept(g.x.raw, of.0, g.x.raw.plans@[of.0].entry@[of.1], g.pools[c].0),
        pages_came(
            g.x.raw,
            g.lw.r,
            paged_run(g),
            n,
            g.x.raw.plans@[of.0].entry@[of.1],
            g.pools[c].0,
        ),
    ensures
        cells_left(g.lw.r, m, g.pools[c].0, paged_run(g).records[m].taken, paged_run(g)),
        !reads_pages(g.x.raw, g.lw.r.invocations[m].plan as int),
{
    let (r, dx, w, cache, k) = (g.lw.r, g.x.raw, paged_run(g), g.pools[c].0, g.lw.last_record);
    let (p, a) = (r.invocations[m].plan as int, dx.plans@[of.0].entry@[of.1]);
    assert(0 <= c < g.pools.len() && g.pools[c].1 == g.x.chain[g.e].1) by {
        reveal(of_store);
    }
    lemma_pool_at(g, c, m);
    assert(k < r.invocations.len() && unfinished_physical(dx.den(), r, k)) by {
        reveal(paging_base);
    }
    assert(all_plans_write_at_slots(dx, cache) && plan_restores(dx, of.0, a, cache, p)) by {
        reveal(page_kept);
        assert(plan_keeps(dx, of.0, a, cache, p) || plan_restores(dx, of.0, a, cache, p));
        reveal(plan_keeps);
    }
    reveal(plan_restores);
    let b = choose|b: CopyAt| #[trigger] says_page(dx, p, a, cache, b);
    reveal(pages_came);
    let z = choose|z: int| #[trigger]
        page_came(record_header(r.invocations[m]), pages_unit(w, cache), b, w.records[m].taken, z);
    // Only a plan that copies names a page this way, and such a plan reads none.
    assert(!reads_pages(dx, p)) by {
        reveal(paging_base);
        reveal(pages_checked);
        reveal(names_no_number);
    }
    lemma_page_left(dx, r, (k, m), w, cache, (a, b, z), w.records[m].taken);
}

/// **What record `m` leaves of the cache: every cell that has none of its new steps**
/// (`cells_left`), whether it runs steps, loads, updates a table or brings a page back. If the
/// record has tables, a page has as many cells there as in the cache. `n`: record `m` itself, or a
/// later one, which is needed for a record that brings a page back. `of`: some plan's entry fact
/// about the cache.
pub(super) proof fn lemma_record_leaves_cells<U>(
    g: Paging<U>,
    m: int,
    n: int,
    of: (int, int),
    c: int,
)
    requires
        paging_right(g),
        0 <= m <= n <= g.lw.last_record && of_store(g, c),
        paged_there(g.x.raw, of) && page_kept(
            g.x.raw,
            of.0,
            g.x.raw.plans@[of.0].entry@[of.1],
            g.pools[c].0,
        ),
        pages_came(
            g.x.raw,
            g.lw.r,
            paged_run(g),
            n,
            g.x.raw.plans@[of.0].entry@[of.1],
            g.pools[c].0,
        ),
        stores_cached_positions(g.x.raw.plans@[of.0].entry@[of.1].den(), g.pools[c].0),
        m == n ==> !by_number(
            g.x.raw,
            g.lw.r.invocations[m].plan as int,
            g.pools[c].0.layout.pool.0,
        ),
    ensures
        cells_left(g.lw.r, m, g.pools[c].0, paged_run(g).records[m].taken, paged_run(g)),
        has_tables(g.x.raw, g.lw.r, paged_run(g), m) ==> paged_run(g).records[m].tables.cells.cells
            == g.pools[c].0.places * g.pools[c].0.rows_per_page,
{
    let (x, r, dx) = (g.x, g.lw.r, g.x.raw);
    let (w, cache) = (paged_run(g), g.pools[c].0);
    lemma_reads(dx, of.0, of.1);
    assert(0 <= c < g.pools.len() && found_here(g, of.0, of.1)) by {
        reveal(of_store);
    }
    assert(all_plans_write_at_slots(dx, cache)) by {
        reveal(page_kept);
    }
    assert(m < r.invocations.len() && x.kinds.len() == r.invocations.len() && kept_placed(dx)) by {
        reveal(paging_base);
    }
    let key = lemma_key(dx, of.0, of.1, cache);
    assert(w.records[m] == paged_at(g, m));
    if by_number(dx, r.invocations[m].plan as int, cache.layout.pool.0) {
        lemma_came_left(g, c, m, n, of);
    } else if only_reads(dx, r.invocations[m].plan as int) {
        lemma_reader_stores_none(g, c, m, of);
        lemma_cells_untouched(r, m, cache, w.records[m].taken, w);
        if has_tables(dx, r, w, m) {
            lemma_token_record(g, m);
            lemma_tokens_left(g, c, m, key, of);
        }
    } else if x.kinds[m] is Tokens || x.kinds[m] is OneRequest {
        lemma_tokens_left(g, c, m, key, of);
        lemma_pool_at(g, c, m);
        lemma_steps_read_pages(x, m);
        lemma_rows_named(g, m);
        lemma_cells_left(r, m, cache, w.records[m], w);
    } else {
        lemma_none_left(g, c, m, of);
        lemma_cells_untouched(r, m, cache, w.records[m].taken, w);
        lemma_stepless_reads_none(g, m);
    }
}

/// **The parts of a paged fact's source that are of the records before record `n`**
/// (`earlier_ready`): the fact is entry fact `of.1` of plan `of.0`, whose cached positions are
/// those of cache `c`, one of the store's. Record `n` need not run that plan: one that copies a
/// page reads the same positions by its own numbers.
pub(super) proof fn lemma_earlier_ready<U>(
    g: Paging<U>,
    n: int,
    of: (int, int),
    c: int,
    held: CellContents,
)
    requires
        paging_right(g),
        0 <= n <= g.lw.last_record && of_store(g, c),
        paged_there(g.x.raw, of) && page_kept(
            g.x.raw,
            of.0,
            g.x.raw.plans@[of.0].entry@[of.1],
            g.pools[c].0,
        ),
        pages_came(
            g.x.raw,
            g.lw.r,
            paged_run(g),
            n,
            g.x.raw.plans@[of.0].entry@[of.1],
            g.pools[c].0,
        ),
        stores_cached_positions(g.x.raw.plans@[of.0].entry@[of.1].den(), g.pools[c].0),
        origins_ok(left_of(g).take(n), n, held),
    ensures
        earlier_ready(
            g.x.raw,
            g.lw.r,
            paged_run(g),
            n,
            g.x.raw.plans@[of.0].entry@[of.1].den(),
            g.pools[c].0,
            held,
        ),
{
    let (x, r, dx, k) = (g.x, g.lw.r, g.x.raw, g.lw.last_record);
    let (w, cache) = (paged_run(g), g.pools[c].0);
    let (a, l) = (dx.plans@[of.0].entry@[of.1], left_of(g));
    lemma_left_sources(g);
    lemma_reads(dx, of.0, of.1);
    assert(0 <= c < g.pools.len() && found_here(g, of.0, of.1)) by {
        reveal(of_store);
    }
    assert(k < r.invocations.len() && kept_placed(dx) && weights_ready(dx, g.lw) && forall|m: int|
        0 <= m <= k ==> (#[trigger] r.invocations[m]).plan < dx.plans@.len()) by {
        reveal(paging_base);
    }
    assert(l.len() >= k + 1);
    assert(taken_upto(w.records, n) =~= l.take(n)) by {
        assert forall|i: int| 0 <= i < n implies taken_upto(w.records, n)[i] == l.take(n)[i] by {
            assert(w.records[i] == paged_at(g, i));
        }
    }
    assert(all_plans_write_at_slots(dx, cache)) by {
        reveal(page_kept);
    }
    // Every record: its batched requests, its tables and what it leaves.
    assert forall|m: int| 0 <= m < n && has_tables(dx, r, w, m) implies record_batched_requests(
        r.step_graph,
        #[trigger] r.invocations[m],
        w.records[m],
        w,
    ) by {
        assert(w.records[m] == paged_at(g, m));
        lemma_rows_named(g, m);
    }
    assert forall|m: int, y: int|
        0 <= m < n && has_tables(dx, r, w, m) && w.records[m].taken.leaves && 0 <= y < exit_of(
            dx.den(),
            r,
            m,
        ).len() && same_cells(a.den(), #[trigger] exit_of(dx.den(), r, m)[y]) implies exit_judged(
        r.invocations[m],
        a.den(),
        exit_of(dx.den(), r, m)[y],
        w.records[m].tables,
    ) by {
        assert(w.records[m] == paged_at(g, m));
        lemma_exit_tables(g, of, m, y);
    }
    assert forall|m: int| 0 <= m < n implies cells_left(
        r,
        m,
        cache,
        (#[trigger] w.records[m]).taken,
        w,
    ) && (has_tables(dx, r, w, m) ==> w.records[m].tables.cells.cells == cache.places
        * cache.rows_per_page) by {
        lemma_record_leaves_cells(g, m, n, of, c);
    }
    assert forall|m: int| 0 <= m < n && has_new(w.records[m].taken, w.store) implies reads_pages(
        dx,
        (#[trigger] r.invocations[m]).plan as int,
    ) || by_number(dx, r.invocations[m].plan as int, cache.layout.pool.0) by {
        assert(has_new((w.records[m]).taken, w.store));
        reveal(pages_came);
    }
    lemma_places_alike(g, of);
    reveal(earlier_ready);
}

/// **Every part of the source of one paged entry fact** (`paged_ready`): entry fact `at.1` of
/// record `at.0`, whose cached positions are those of cache `c`, one of the store's.
pub(super) proof fn lemma_paged_parts<U>(g: Paging<U>, at: (int, int), c: int) -> (held:
    CellContents)
    requires
        paging_right(g),
        0 <= at.0 <= g.lw.last_record && of_store(g, c),
        paged_entry(g.x.raw, g.lw.r, at.0, at.1),
        page_kept(
            g.x.raw,
            g.lw.r.invocations[at.0].plan as int,
            g.x.raw.plans@[g.lw.r.invocations[at.0].plan as int].entry@[at.1],
            g.pools[c].0,
        ),
        pages_came(
            g.x.raw,
            g.lw.r,
            paged_run(g),
            at.0,
            g.x.raw.plans@[g.lw.r.invocations[at.0].plan as int].entry@[at.1],
            g.pools[c].0,
        ),
        stores_cached_positions(entry_of(g.x.raw.den(), g.lw.r, at.0)[at.1], g.pools[c].0),
    ensures
        paged_ready(g.x.raw, g.lw.r, paged_run(g), at, g.pools[c].0, held),
{
    let (x, r, dx, k) = (g.x, g.lw.r, g.x.raw, g.lw.last_record);
    let (n, f) = at;
    let (q, w, cache) = (r.invocations[n].plan as int, paged_run(g), g.pools[c].0);
    let l = left_of(g);
    lemma_left_sources(g);
    lemma_reads(dx, q, f);
    lemma_entry_den(dx, r, n, f);
    assert(0 <= c < g.pools.len() && found_here(g, q, f)) by {
        reveal(of_store);
        assert(r.invocations[n].plan < dx.plans@.len()) by {
            reveal(paging_base);
        }
    }
    assert(k < r.invocations.len() && r.invocations[n].plan < dx.plans@.len()) by {
        reveal(paging_base);
    }
    // The cells that hold the reader's older cached positions.
    assert(l.len() >= k + 1);
    assert(sourced(l, n)) by {
        reveal(all_sourced);
    }
    reveal(sourced);
    let held = choose|held: CellContents| #[trigger]
        origins_ok(l.take(n), n, held) && forall|s: int| #[trigger] older_steps_held(held, l[n], s);
    assert(w.records[n] == paged_at(g, n) && older_steps_held(held, l[n], w.store));
    lemma_earlier_ready(g, n, (q, f), c, held);
    // And the record's own.
    assert(reads_pages(dx, q)) by {
        reveal(reads_pages);
    }
    lemma_token_record(g, n);
    lemma_rows_named(g, n);
    lemma_entry_tables(g, n, f);
    reveal(paged_ready);
    held
}

/// The cells of record `n`'s new steps were empty when it was linked, so none of them holds an
/// older step of its batched requests.
proof fn lemma_older_left_alone<U>(g: Paging<U>, n: int, store: int)
    requires
        paging_right(g),
        0 <= n <= g.lw.last_record,
    ensures
        older_left_alone(paged_at(g, n).taken, store),
{
    let l = left_of(g);
    let t = paged_at(g, n).taken;
    lemma_left_sources(g);
    assert(l.len() >= g.lw.last_record + 1 && t == l[n]);
    assert(sourced(l, n)) by {
        reveal(all_sourced);
    }
    assert forall|s: int, x: int, c: StoreCell|
        0 <= s < t.requests.len() && 0 <= x < t.requests[s].old && c.store == store
            && #[trigger] t.lies(s, x, c) implies !t.writes(c) by {
        if t.writes(c) {
            reveal(InvocationCellUse::writes);
            let (s1, x1) = choose|s1: int, x1: int|
                t.is_new_step(s1, x1) && #[trigger] t.lies(s1, x1, c);
            lemma_new_cell_apart(l, n, (s1, x1), (s, x), c);
        }
    }
    reveal(older_left_alone);
}

/// **What record `n` leaves of cache `c` of the store**: every cached position whose cell belongs
/// to none of its new steps, and all of them if its plan only reads the pages. No older step of one
/// of its batched requests lies in a new step's cell.
#[verifier::opaque]
pub(super) open spec fn leaves_older<U>(g: Paging<U>, n: int, c: PagedCacheLayout) -> bool {
    others_left(g.lw.r, n, c, paged_at(g, n), g.x.chain[g.e].1) && older_left_alone(
        paged_at(g, n).taken,
        g.x.chain[g.e].0,
    ) && (!paged_at(g, n).taken.leaves ==> no_row_stored(g.lw.r, n, c, g.x.chain[g.e].1))
}

/// **A record leaves what its own plan reads of older steps** in cache `c`. `at`: the record, and
/// an entry fact of its plan about the cache.
pub(super) proof fn lemma_own_left<U>(g: Paging<U>, at: (int, int), c: int)
    requires
        paging_right(g),
        0 <= at.0 <= g.lw.last_record && of_store(g, c),
        paged_entry(g.x.raw, g.lw.r, at.0, at.1),
        all_plans_write_at_slots(g.x.raw, g.pools[c].0),
        stores_cached_positions(entry_of(g.x.raw.den(), g.lw.r, at.0)[at.1], g.pools[c].0),
    ensures
        leaves_older(g, at.0, g.pools[c].0),
{
    let ((n, f), dx, r) = (at, g.x.raw, g.lw.r);
    let q = r.invocations[n].plan as int;
    assert(kept_placed(dx) && r.invocations[n].plan < dx.plans@.len()) by {
        reveal(paging_base);
        assert(n < r.invocations.len());
    }
    lemma_reads(dx, q, f);
    lemma_entry_den(dx, r, n, f);
    lemma_token_record(g, n);
    let key = lemma_key(dx, q, f, g.pools[c].0);
    lemma_reader_restores_none(g, n, g.pools[c].0.layout.pool.0);
    lemma_tokens_left(g, c, n, key, (q, f));
    lemma_older_left_alone(g, n, g.x.chain[g.e].0);
    lemma_rows_named(g, n);
    if !paged_at(g, n).taken.leaves {
        lemma_reader_stores_none(g, c, n, (q, f));
    }
    reveal(leaves_older);
}

/// **What the store of cells asks beside the parts, of the records before record `n`**
/// (`paged_store::earlier_store`), about entry fact `of.1` of plan `of.0`.
pub(super) proof fn lemma_earlier_store<U>(
    g: Paging<U>,
    n: int,
    of: (int, int),
    c: int,
    f: PageFacts,
)
    requires
        paging_right(g),
        0 <= n <= g.lw.last_record && of_store(g, c),
        paged_there(g.x.raw, of) && pages_came(
            g.x.raw,
            g.lw.r,
            paged_run(g),
            n,
            g.x.raw.plans@[of.0].entry@[of.1],
            g.pools[c].0,
        ),
        f.entry.c == g.pools[c].0 && facts_are(
            g.x.raw,
            g.x.raw.plans@[of.0].entry@[of.1],
            f.entry.c,
            f,
        ),
    ensures
        earlier_store(g.x.raw, g.lw.r, paged_run(g), n, f),
{
    let (r, dx, w, cache) = (g.lw.r, g.x.raw, paged_run(g), g.pools[c].0);
    let a = dx.plans@[of.0].entry@[of.1];
    lemma_reads(dx, of.0, of.1);
    assert(0 <= c < g.pools.len()) by {
        reveal(of_store);
    }
    lemma_pool_at(g, c, n);
    assert(r.invocations[n].args.base.contains_key(cache.layout.pool)) by {
        reveal(pool_pages);
    }
    assert forall|m: int| 0 <= m < n && #[trigger] has_tables(dx, r, w, m) implies (
    f.exits[r.invocations[m].plan as int] matches Some(h) ==> box_fits(h, w.records[m].tables)) by {
        assert(w.records[m] == paged_at(g, m));
        lemma_token_record(g, m);
        let p = r.invocations[m].plan as int;
        if let Some(h) = f.exits[p] {
            assert(p < dx.plans@.len()) by {
                reveal(paging_base);
            }
            lemma_exit_of(dx, p, a, cache, f);
            reveal(exit_is);
            let y = choose|y: int| #[trigger]
                about(dx, p, y, a, cache) && same_cells(a.den(), dx.plans@[p].exit@[y].den())
                    && is_page_fact(h, dx.plans@[p].exit@[y].den(), true);
            lemma_same_paged(a, dx.plans@[p].exit@[y]);
            lemma_box_fits(g, m, dx.plans@[p].exit@[y], h);
        }
    }
    assert forall|m: int| 0 <= m < n implies older_left_alone(
        (#[trigger] w.records[m]).taken,
        w.store,
    ) by {
        assert(w.records[m] == paged_at(g, m));
        lemma_older_left_alone(g, m, w.store);
    }
    assert forall|m: int| 0 <= m < n implies ((f.restores)(
        (#[trigger] r.invocations[m]).plan as int,
    ) matches Some(b) ==> exists|z: int| #[trigger]
        page_came(
            record_header(r.invocations[m]),
            pages_unit(w, cache),
            b,
            w.records[m].taken,
            z,
        )) by {
        assert(r.invocations[m].plan < dx.plans@.len()) by {
            reveal(paging_base);
        }
        lemma_exit_of(dx, r.invocations[m].plan as int, a, cache, f);
        reveal(pages_came);
    }
    reveal(earlier_store);
}

/// **What the store of cells asks beside the parts** (`paged_store::store_ready`), about the same
/// fact.
pub(super) proof fn lemma_store_ready<U>(g: Paging<U>, at: (int, int), c: int, f: PageFacts)
    requires
        paging_right(g),
        0 <= at.0 <= g.lw.last_record && of_store(g, c),
        paged_entry(g.x.raw, g.lw.r, at.0, at.1),
        pages_came(
            g.x.raw,
            g.lw.r,
            paged_run(g),
            at.0,
            g.x.raw.plans@[g.lw.r.invocations[at.0].plan as int].entry@[at.1],
            g.pools[c].0,
        ),
        f.entry.c == g.pools[c].0 && facts_are(
            g.x.raw,
            g.x.raw.plans@[g.lw.r.invocations[at.0].plan as int].entry@[at.1],
            f.entry.c,
            f,
        ),
    ensures
        store_ready(g.x.raw, g.lw.r, paged_run(g), at, f),
{
    let (r, dx, w) = (g.lw.r, g.x.raw, paged_run(g));
    let q = r.invocations[at.0].plan as int;
    let a = dx.plans@[q].entry@[at.1];
    assert(q < dx.plans@.len()) by {
        reveal(paging_base);
    }
    lemma_reads(dx, q, at.1);
    lemma_entry_fact(dx, a, f);
    lemma_earlier_store(g, at.0, (q, at.1), c, f);
    lemma_entry_den(dx, r, at.0, at.1);
    assert(w.records[at.0] == paged_at(g, at.0));
    lemma_token_record(g, at.0);
    lemma_box_fits(g, at.0, a, f.entry);
    reveal(store_ready);
}

/// **A fact of record `n`'s plan about kept pages speaks of as many positions as the record's
/// requests may have** where pages leave: verified startup read the bound off all of these facts.
proof fn lemma_box_fits<U>(g: Paging<U>, n: int, a: AssertData, f: PageFact)
    requires
        paging_right(g),
        0 <= n <= g.lw.last_record,
        pool_read(g.x.raw) && reads_pages(g.x.raw, g.lw.r.invocations[n].plan as int),
        ({
            let p = g.x.raw.plans@[g.lw.r.invocations[n].plan as int];
            p.entry@.contains(a) || p.exit@.contains(a)
        }),
        paged(a) && f.a == a.den() && page_form(f),
    ensures
        box_fits(f, paged_at(g, n).tables),
{
    let p = g.lw.r.invocations[n].plan as int;
    let (po, l) = (g.x.opened[p].spec_table_places(), g.x.raw.plans@[p]);
    lemma_token_record(g, n);
    lemma_tables_match(g, n);
    if let Some(x) = paged_at(g, n).tables.cells.window {
        assert(boxes_hold(g.x.raw, p, x.most as int)) by {
            reveal(paging_base);
            reveal(block_stands);
            reveal(places_opened);
            assert(po.cells@[g.e].at.window == Some(x));
        }
        reveal(boxes_hold);
        lemma_fact_places(f);
        if l.entry@.contains(a) {
            assert(box_holds(l.entry@[l.entry@.index_of(a)], x.most as int));
        } else {
            assert(box_holds(l.exit@[l.exit@.index_of(a)], x.most as int));
        }
        reveal(page_exact);
    }
}

/// The key by which a paged entry fact finds a page has as many cached positions a page as its
/// cache, and in the fact a cached position stands for as many places as in the cache.
pub(super) proof fn lemma_key(d: DeploymentData, q: int, f: int, c: PagedCacheLayout) -> (key:
    PageKey)
    requires
        kept_placed(d),
        0 <= q < d.plans@.len() && 0 <= f < d.plans@[q].entry@.len() && paged(
            d.plans@[q].entry@[f],
        ),
        stores_cached_positions(d.plans@[q].entry@[f].den(), c),
    ensures
        found_by_page(d.plans@[q].entry@[f].den(), key) && key.rows == c.rows_per_page
            && named_by_cached_position(d.plans@[q].entry@[f].den(), c.places),
{
    let a = d.plans@[q].entry@[f].den();
    reveal(kept_placed);
    assert(entry_placed(d, q, f));
    reveal(entry_placed);
    let (key, w) = choose|key: PageKey, w: Option<ReleasedPageCounts>| #[trigger]
        found_at(a, key, w);
    lemma_paged_cell(a, c);
    reveal(found_by_page);
    let n = choose|n: int| #[trigger] one_key(d, d.plans@[q].entry@[f], n);
    assert(named_by_cached_position(a, n)) by {
        reveal(one_key);
    }
    lemma_cache_places(a, c, n);
    key
}

/// A paged entry fact of a record finds its cached positions on a GPU. This also gives what the
/// lemmas about such facts ask of the session.
pub(super) proof fn lemma_entry_off_host<U>(g: Paging<U>, of: (int, int))
    requires
        paging_right(g),
        paged_there(g.x.raw, of),
    ensures
        off_host(g.x.raw, of.0, g.x.raw.plans@[of.0].entry@[of.1]),
        weights_ready(g.x.raw, g.lw),
{
    let (x, dx, q) = (g.x, g.x.raw, of.0);
    lemma_reads(dx, q, of.1);
    assert(places_opened(dx, q, x.opened[q].spec_table_places()) && kept_placed(dx)
        && weights_ready(dx, g.lw)) by {
        reveal(paging_base);
        assert(pages_checked(x, q));
    }
    lemma_paged_off_host(dx, q, x.opened[q].spec_table_places(), of.1);
}

/// **Every record places the cache's buffer alike** (`one_place`).
proof fn lemma_places_alike<U>(g: Paging<U>, of: (int, int))
    requires
        paging_right(g),
        paged_there(g.x.raw, of),
    ensures
        g.x.raw.plans@[of.0].entry@[of.1].den() matches MemAssert::Stores { view, .. } && forall|
            n: int,
            n2: int,
        |
            0 <= n <= g.lw.last_record && 0 <= n2 <= g.lw.last_record ==> #[trigger] one_place(
                view.cells,
                g.lw.r.invocations[n].args,
                g.lw.r.invocations[n2].args,
            ),
{
    let (x, r, dx) = (g.x, g.lw.r, g.x.raw);
    let a = dx.plans@[of.0].entry@[of.1];
    lemma_entry_off_host(g, of);
    reveal(AssertData::den);
    reveal(ViewData::den);
    let (v, vd) = (a.den()->Stores_view, a->Stores_view);
    assert forall|n: int, n2: int|
        0 <= n <= g.lw.last_record && 0 <= n2 <= g.lw.last_record implies #[trigger] one_place(
        v.cells,
        r.invocations[n].args,
        r.invocations[n2].args,
    ) by {
        lemma_fact_stays(dx, g.lw, of, n, n2);
        reveal(one_place);
        assert forall|c: int|
            0 <= c < v.cells.len() implies r.invocations[n].args.base.contains_key(
            (#[trigger] v.cells[c]).buffer,
        ) == r.invocations[n2].args.base.contains_key(v.cells[c].buffer)
            && r.invocations[n].args.base[v.cells[c].buffer]
            == r.invocations[n2].args.base[v.cells[c].buffer] by {
            assert(v.cells[c] == vd.cells@[c].den());
            assert(v.cells[c].buffer == coral_spec::execution::memory::BufferId(
                vd.cells@[c].buffer.0 as nat,
            ));
        }
    }
}

} // verus!
