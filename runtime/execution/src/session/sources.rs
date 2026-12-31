//! **Where each stored entry fact comes from**: the producer's `stored_entries_sourced`, joined
//! from its parts.
//!
//! The entry facts of a record say where its kept values lie and what they are. One earlier record
//! left each point of such a fact. For a row in a page pool, that is the record that computed the
//! row, perhaps with another plan and with the request at another batch index
//! (`paged_store::lemma_page_sourced`). For an output kept on the GPU for the next record, it is
//! the last record that wrote such outputs (`lemma_outputs_sourced`). `lemma_stored_sources` gives
//! the source of every stored entry fact of the finished records.
use coral_runtime_session_tables::origins::{CellContents, InvocationCellUse};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayout;
use super::covers::JudgedTables;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::entry_page::ReleasedPageCounts;
use coral_plan_dataflow::kept_cells_kind::PageFacts;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_covers::RowGuard;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::PageKey;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_reads::ReadGuard;
use coral_spec::model::graph::EdgeId;
#[cfg(verus_keep_ghost)]
use {
    super::covers::judged,
    super::paged_store::{full_cell, lemma_page_sourced, store_parts},
    coral_runtime_table_checks::staged_facts::exit_lens::{
        first_page_table_matches, first_of_cells, batched_request_bound,
    },
    coral_runtime_table_checks::staged_facts::record_cells::{
        cached_position_of_step, lens_judged,
    },
    super::values_in_memory::{
        FactPoint, came_from, cell_alike, held, lemma_points_held, lemma_same_place, place_of,
        points_held, record_misses,
    },
    super::weights_sourced::{lemma_fixed_agree, lemma_linear_one},
    coral_runtime_session_tables::origins::{StoreCell, origins_ok, older_steps_held},
    coral_runtime_session_tables::lineage::is_chain_to,
    coral_runtime_table_checks::staged_facts::cell_facts::no_new_step,
    coral_runtime_table_checks::staged_facts::record_params::param_is,
    coral_runtime_table_checks::staged_facts::rows_param::param_term,
    coral_plan_ir::data::DeploymentData,
    coral_plan_dataflow::kept_cache_writes::{stores_cached_positions, cached_position_bytes},
    coral_spec::model::graph::StepGraph,
    coral_runtime_table_checks::staged_facts::page_words::{buffer_word, lemma_buffer_word},
    coral_plan_ir::ids::BufferIx,
    coral_plan_dataflow::restored_unit::by_number,
    coral_plan_dataflow::kept_covers::{length_guard, paged},
    coral_plan_dataflow::kept_named::{
        entry_placed, found_at, kept_placed, lemma_page_index, named_by_cached_position, page_word,
        reads_pages,
    },
    coral_math::blocks::{closing_place, lemma_place_cell, lemma_place_page},
    coral_plan_dataflow::kept_reads::reads_from,
    coral_plan_dataflow::kept_stated::{same_cells, states},
    coral_plan_dataflow::kept_whole::{linear_of_point, term_of_point},
    coral_plan_units::paged_read::TableAt,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- One point
/// Every guard of entry fact `x` of record `k` has a value over the fact's box, and each point that
/// the guards admit came from an earlier record.
#[verifier::opaque]
pub open spec fn each_came(d: Deployment, r: Run, k: int, x: int) -> bool {
    let s = r.invocations[k];
    entry_of(d, r, k)[x] matches MemAssert::Stores { view, .. } && forall|pt: Point| #[trigger]
        in_box(s.args, pt, view.rank, view.bounds) ==> guards_defined(
            invocation_entry(s),
            s.args,
            pt,
            view.guards,
        ) && (guards_hold(invocation_entry(s), s.args, pt, view.guards) ==> exists|w: FactPoint|
         #[trigger]
            came_from(d, r, FactPoint { record: k, fact: x, at: pt }, w))
}

/// **An entry fact whose every point came from an earlier record has its source.**
pub proof fn lemma_each_came(d: Deployment, r: Run, k: int, x: int)
    requires
        each_came(d, r, k, x),
    ensures
        entry_sourced(d, r, k, x),
{
    reveal(each_came);
    let s = r.invocations[k];
    let m = invocation_entry(s);
    if let MemAssert::Stores { view, target } = entry_of(d, r, k)[x] {
        assert forall|pt: Point| #[trigger]
            in_box(s.args, pt, view.rank, view.bounds) implies guards_defined(
            m,
            s.args,
            pt,
            view.guards,
        ) && (guards_hold(m, s.args, pt, view.guards) ==> target_id(
            m,
            s.args,
            s.names,
            target,
            pt,
        ) is Some && held(
            d,
            r,
            k,
            place_of(m, s.args, view, pt),
            target_id(m, s.args, s.names, target, pt)->Some_0,
        )) by {
            if guards_hold(m, s.args, pt, view.guards) {
                let q = FactPoint { record: k, fact: x, at: pt };
                let w = choose|w: FactPoint| #[trigger] came_from(d, r, q, w);
                lemma_same_place(d, r, q, w);
            }
        }
        assert(points_held(d, r, k, entry_of(d, r, k)[x])) by {
            reveal(points_held);
        }
        lemma_points_held(d, r, k, x);
    }
}

// ---------------------------------------------------------------- A row in a page pool
/// Entry `p` of row `s` in the page table that `k` names.
// verus-lint: allow(no-new-open-spec): `buffer_word` at the entry's place
pub open spec fn page_read(m: Mem, args: Args, k: PageKey, s: int, p: int) -> Option<int> {
    buffer_word(m, args, BufferIx(k.table), k.kind, k.width * s + p)
}

/// The buffers of the cells `cs` have the same address in both records.
#[verifier::opaque]
pub open spec fn one_place(cs: Seq<Cell>, args1: Args, args0: Args) -> bool {
    forall|c: int|
        0 <= c < cs.len() ==> args1.base.contains_key((#[trigger] cs[c]).buffer)
            == args0.base.contains_key(cs[c].buffer) && args1.base[cs[c].buffer]
            == args0.base[cs[c].buffer]
}

// ---------------------------------------------------------------- What the session knows of a
// record's rows
/// Page `q` of batched request `s`, as the check judged it.
// verus-lint: allow(no-new-open-spec): one lookup, so that the form of the judged pages is named once
pub open spec fn page_of(j: JudgedTables, s: int, q: int) -> int {
    j.pages.page_at(s, q)
}

/// The first page that batched request `s` lists. It equals the number of its oldest pages that are
/// behind the window.
// verus-lint: allow(no-new-open-spec): one number of the judged tables
pub open spec fn first_listed_page(j: JudgedTables, s: int) -> int {
    j.pages.first_of(s)
}

/// The batched requests of a submitted invocation in one store of pages: what its check judged, and
/// the requests' chains with the pages that they took.
pub ghost struct PagedInvocation {
    /// The tables that the check judged.
    pub tables: JudgedTables,
    /// The chains, and the unit of each page.
    pub taken: InvocationCellUse,
}

/// The run and the store of pages that a statement is about.
pub ghost struct PagedRun {
    /// Each record's batched requests.
    pub records: Seq<PagedInvocation>,
    /// The store.
    pub store: int,
    /// The number of units of the store: pages that the pool's buffer holds in every record
    /// (`pool_rows::pool_pages`).
    pub units: int,
    /// The edge that a request's chain follows.
    pub edge: EdgeId,
}

/// **Named, from the record's build** (`frame_names`, `block_checked`): `p` belongs to record `st`
/// and store `w.store`. The chains and the judged batch have the same batched requests. For a page
/// that a batched request lists, its unit is the judged table's entry and a unit of the store. A
/// page before its first listed one has no unit and holds only older steps. Each chain that has
/// steps is one of the step graph's (a batched request without a request has none). Position `x` of
/// batched request `s` is named by step `x` of the chain.
#[verifier::opaque]
pub open spec fn record_batched_requests(
    step_graph: StepGraph,
    st: PlanInvocation,
    p: PagedInvocation,
    w: PagedRun,
) -> bool {
    let (t, j) = (p.taken, p.tables);
    let c = j.cells.cells as int;
    &&& c > 0 && (t.cells)(w.store) == c && t.requests.len() == j.batch.requests@.len()
    &&& forall|s: int|
        0 <= s < t.requests.len() ==> (#[trigger] t.requests[s]).old == j.batch.requests@[s].old
            && t.requests[s].chain.len() == j.batch.requests@[s].old + j.batch.requests@[s].count
            && (t.requests[s].chain.len() > 0 ==> is_chain_to(
            step_graph,
            t.requests[s].chain.last(),
            w.edge,
            t.requests[s].chain,
        ))
    &&& forall|s: int|
        0 <= s < t.requests.len() ==> #[trigger] first_listed_page(j, s) * c <= t.requests[s].old
    &&& forall|s: int, q: int|
        0 <= s < t.requests.len() && first_listed_page(j, s) <= q && q * c
            < t.requests[s].chain.len() ==> 0 <= #[trigger] page_of(j, s, q) < w.units && (t.unit)(
            w.store,
            s,
            q,
        ) == page_of(j, s, q)
    &&& forall|s: int, q: int|
        0 <= s < t.requests.len() && 0 <= q < first_listed_page(j, s) ==> #[trigger] (t.unit)(
            w.store,
            s,
            q,
        ) < 0
    &&& forall|s: int, x: int|
        0 <= s < t.requests.len() && 0 <= x < t.requests[s].chain.len()
            ==> #[trigger] st.names.contains_key(ItemKey { group: s, index: x })
            && st.names[ItemKey { group: s, index: x }] == t.requests[s].chain[x]
}

/// What `record_batched_requests` asks of batched request `s` if its request has steps.
#[verifier::opaque]
pub open spec fn row_with_steps(
    step_graph: StepGraph,
    st: PlanInvocation,
    p: PagedInvocation,
    w: PagedRun,
    s: int,
) -> bool {
    let (chain, j) = (p.taken.requests[s].chain, p.tables);
    &&& is_chain_to(step_graph, chain.last(), w.edge, chain)
    &&& first_listed_page(j, s) * j.cells.cells <= p.taken.requests[s].old
    &&& forall|q: int|
        first_listed_page(j, s) <= q && q * j.cells.cells < chain.len() ==> 0 <= #[trigger] page_of(
            j,
            s,
            q,
        ) < w.units && (p.taken.unit)(w.store, s, q) == page_of(j, s, q)
    &&& forall|q: int|
        0 <= q < first_listed_page(j, s) ==> #[trigger] (p.taken.unit)(w.store, s, q) < 0
    &&& forall|x: int|
        0 <= x < chain.len() ==> #[trigger] st.names.contains_key(ItemKey { group: s, index: x })
            && st.names[ItemKey { group: s, index: x }] == chain[x]
}

/// **`record_batched_requests`, from the batched requests that have a request.** For one without a
/// request, wherever it stands in the batch, there is nothing to show but that its first page is 0.
pub proof fn lemma_record_batched_requests(
    step_graph: StepGraph,
    st: PlanInvocation,
    p: PagedInvocation,
    w: PagedRun,
)
    requires
        p.tables.cells.cells > 0 && (p.taken.cells)(w.store) == p.tables.cells.cells,
        p.taken.requests.len() == p.tables.batch.requests@.len(),
        forall|s: int|
            0 <= s < p.taken.requests.len() ==> (#[trigger] p.taken.requests[s]).old
                == p.tables.batch.requests@[s].old && p.taken.requests[s].chain.len()
                == p.tables.batch.requests@[s].old + p.tables.batch.requests@[s].count,
        forall|s: int|
            0 <= s < p.taken.requests.len() && p.taken.requests[s].chain.len() > 0
                ==> #[trigger] row_with_steps(step_graph, st, p, w, s),
        forall|s: int|
            0 <= s < p.taken.requests.len() && p.taken.requests[s].chain.len() == 0
                ==> #[trigger] first_listed_page(p.tables, s) == 0,
    ensures
        record_batched_requests(step_graph, st, p, w),
{
    reveal(record_batched_requests);
    let (t, j) = (p.taken, p.tables);
    let c = j.cells.cells as int;
    assert forall|s: int|
        0 <= s < t.requests.len() && (#[trigger] t.requests[s]).chain.len() > 0 implies is_chain_to(
        step_graph,
        t.requests[s].chain.last(),
        w.edge,
        t.requests[s].chain,
    ) by {
        assert(row_with_steps(step_graph, st, p, w, s));
        reveal(row_with_steps);
    }
    assert forall|s: int| 0 <= s < t.requests.len() implies #[trigger] first_listed_page(j, s) * c
        <= t.requests[s].old by {
        if t.requests[s].chain.len() > 0 {
            assert(row_with_steps(step_graph, st, p, w, s));
            reveal(row_with_steps);
        } else {
            vstd::arithmetic::mul::lemma_mul_by_zero_is_zero(c);
        }
    }
    assert forall|s: int, q: int|
        0 <= s < t.requests.len() && first_listed_page(j, s) <= q && q * c
            < t.requests[s].chain.len() implies 0 <= #[trigger] page_of(j, s, q) < w.units && (
    t.unit)(w.store, s, q) == page_of(j, s, q) by {
        vstd::arithmetic::mul::lemma_mul_nonnegative(q, c);
        assert(row_with_steps(step_graph, st, p, w, s));
        reveal(row_with_steps);
    }
    assert forall|s: int, q: int|
        0 <= s < t.requests.len() && 0 <= q < first_listed_page(j, s) implies #[trigger] (t.unit)(
        w.store,
        s,
        q,
    ) < 0 by {
        assert(row_with_steps(step_graph, st, p, w, s));
        reveal(row_with_steps);
    }
    assert forall|s: int, x: int|
        0 <= s < t.requests.len() && 0 <= x
            < t.requests[s].chain.len() implies #[trigger] st.names.contains_key(
        ItemKey { group: s, index: x },
    ) && st.names[ItemKey { group: s, index: x }] == t.requests[s].chain[x] by {
        assert(row_with_steps(step_graph, st, p, w, s));
        reveal(row_with_steps);
    }
}

/// **Named, from the upload** (`on_device`): in memory `m`, the page table that `key` names holds
/// the unit of each page that a batched request of the record lists, the first listed one at the
/// row's entry 0, and a row of the table has an entry for each of them. A page of the store has as
/// many cells as its `key.rows` rows stand for, `k` each.
#[verifier::opaque]
pub open spec fn pages_at(m: Mem, args: Args, key: PageKey, k: int, j: JudgedTables) -> bool {
    &&& k * key.rows == j.cells.cells
    &&& forall|s: int|
        0 <= s < j.batch.requests@.len() ==> {
            let (first, n) = (#[trigger] first_listed_page(j, s), j.pages.units@[s].len());
            &&& 0 <= first && j.batch.requests@[s].old + j.batch.requests@[s].count <= j.cells.cells
                * (first + n)
            &&& n > 0 ==> n <= key.width
        }
    &&& forall|s: int, p: int|
        0 <= s < j.batch.requests@.len() && 0 <= p && (first_listed_page(j, s) + p) * j.cells.cells
            < j.batch.requests@[s].old + j.batch.requests@[s].count ==> #[trigger] page_read(
            m,
            args,
            key,
            s,
            p,
        ) == Some(page_of(j, s, first_listed_page(j, s) + p))
}

/// Entry fact `a` counts its rows with the judged tables `j` as they are in memory `m`: its guard
/// on older rows `t.0`, its page table `t.1`, and `t.2`, its table of the first page that each
/// batched request lists.
// verus-lint: allow(no-new-open-spec): the equations between a fact and the tables, read as stated
pub open spec fn entry_tables(
    m: Mem,
    args: Args,
    a: MemAssert,
    j: JudgedTables,
    t: (ReadGuard, PageKey, Option<ReleasedPageCounts>),
) -> bool {
    &&& reads_from(a, t.0, t.2) && found_at(a, t.1, t.2)
    &&& judged(m, args, j, t.0.len.reqs) && lens_judged(t.0.len, j.cells) && j.cells.starts == (
    TableAt { buf: t.0.starts, at: t.0.starts_at })
    &&& first_page_table_matches(t.2, first_of_cells(j.cells), j.cells.kind)
}

/// **Named, from verified startup and the check**: entry fact `a` of a record, about a paged value,
/// reads the tables that the record's check judged, as they are when the record starts.
#[verifier::opaque]
pub open spec fn entry_judged(st: PlanInvocation, a: MemAssert, j: JudgedTables) -> bool {
    &&& exists|t: (ReadGuard, PageKey, Option<ReleasedPageCounts>)| #[trigger]
        entry_tables(invocation_entry(st), st.args, a, j, t)
    &&& forall|key: PageKey, f: Option<ReleasedPageCounts>, k: int| #[trigger]
        found_at(a, key, f) && #[trigger] named_by_cached_position(a, k) ==> pages_at(
            invocation_entry(st),
            st.args,
            key,
            k,
            j,
        )
}

/// Tables `there` hold the batch that the record's check judged, as they are when the record ends,
/// and guard `g` reads its lengths in them. They may lie elsewhere than those that the check read,
/// since a device has its own copy of the record's block, or more than one. They may also be those
/// of another store of pages, since the lengths are the same for every store of the batch.
// verus-lint: allow(no-new-open-spec): two opaque facts, at one choice of the tables
pub open spec fn exit_tables(
    st: PlanInvocation,
    j: JudgedTables,
    g: RowGuard,
    there: JudgedTables,
) -> bool {
    judged(invocation_exit(st), st.args, there, g.reqs) && lens_judged(g, there.cells)
        && there.batch == j.batch
}

/// Exit fact `a` counts its rows with the tables `t.3`, which hold the record's batch at its end:
/// its length guard `t.0`, its page table `t.1`, and `t.2`, its table of the first page that each
/// batched request lists. They are the tables of the fact's own store, with the pages that the
/// record's check judged.
#[verifier::opaque]
pub open spec fn exit_counts(
    st: PlanInvocation,
    a: MemAssert,
    j: JudgedTables,
    t: (RowGuard, PageKey, Option<ReleasedPageCounts>, JudgedTables),
) -> bool {
    &&& a matches MemAssert::Stores { view, .. } && view.guards.contains(length_guard(t.0))
        && t.0.row < view.bounds.len() && view.bounds[t.0.row as int] == batched_request_bound(
        t.0.reqs,
    )
    &&& found_at(a, t.1, t.2)
    &&& exit_tables(st, j, t.0, t.3) && first_page_table_matches(
        t.2,
        first_of_cells(t.3.cells),
        t.3.cells.kind,
    )
    &&& t.3.pages == j.pages && (t.3.cells.window matches Some(x) ==> (j.cells.window matches Some(
        y,
    ) && x.most == y.most))
}

/// **Named, from verified startup and the check** (`exits_read_cache_lengths`): exit fact `a0` of a
/// record, in the cells of entry fact `a1` of a later one, reads tables that hold what the record's
/// check judged, as they are when the record ends.
#[verifier::opaque]
pub open spec fn exit_judged(
    st: PlanInvocation,
    a1: MemAssert,
    a0: MemAssert,
    j: JudgedTables,
) -> bool {
    &&& exists|t: (RowGuard, PageKey, Option<ReleasedPageCounts>, JudgedTables)| #[trigger]
        exit_counts(st, a0, j, t)
    &&& forall|key: PageKey, f: Option<ReleasedPageCounts>, k: int| #[trigger]
        found_at(a0, key, f) && #[trigger] named_by_cached_position(a0, k) && k * key.rows
            == j.cells.cells ==> pages_at(invocation_exit(st), st.args, key, k, j)
}

/// **Given by `pool_rows::lemma_rows_left`**: record `n` stores nothing into a row of cache `c` if
/// none of its new steps is in the row's cell. A row stands for `c.places` cells of the store, and
/// the last of them identifies it.
#[verifier::opaque]
pub open spec fn rows_left(
    r: Run,
    n: int,
    c: PagedCacheLayout,
    p: PagedInvocation,
    units: int,
) -> bool {
    forall|v: int|
        0 <= v < units * c.rows_per_page && #[trigger] no_new_step(
            p.tables.pages,
            p.tables.batch,
            c.places * c.rows_per_page,
            closing_place(c.places, v),
        ) ==> record_misses(r, n, cached_position_bytes(r.invocations[n].args, c, v))
}

/// **Record `n` stores nothing into any row of cache `c`**: it is a load or a table update.
#[verifier::opaque]
pub open spec fn no_row_stored(r: Run, n: int, c: PagedCacheLayout, units: int) -> bool {
    forall|v: int|
        0 <= v < units * c.rows_per_page ==> #[trigger] record_misses(
            r,
            n,
            cached_position_bytes(r.invocations[n].args, c, v),
        )
}

/// What record `n` leaves of cache `c` unchanged. If it took batched requests, every row in which
/// it has no new step. If it took none, it has no batch, and it leaves every row.
// verus-lint: allow(no-new-open-spec): a choice between two opaque facts
pub open spec fn others_left(
    r: Run,
    n: int,
    c: PagedCacheLayout,
    p: PagedInvocation,
    units: int,
) -> bool {
    if p.taken.requests.len() > 0 {
        rows_left(r, n, c, p, units) && p.tables.cells.cells == c.places * c.rows_per_page
    } else {
        no_row_stored(r, n, c, units)
    }
}

/// **Record `n` stores nothing into a cell of the store in which it has no new step.** This one
/// statement covers every record: one that serves has its new steps where its tables say, one that
/// restores a page has them in the cells of that page, and any other has none. A row of the cache
/// stands for one cell of the store, the last of its places (`full_cell`).
#[verifier::opaque]
pub open spec fn cells_left(
    r: Run,
    n: int,
    c: PagedCacheLayout,
    t: InvocationCellUse,
    w: PagedRun,
) -> bool {
    forall|at: StoreCell|
        at.store == w.store && 0 <= at.unit < w.units && 0 <= at.cell < c.rows_per_page
            && !#[trigger] t.writes(full_cell(c.places, at)) ==> record_misses(
            r,
            n,
            cached_position_bytes(r.invocations[n].args, c, c.rows_per_page * at.unit + at.cell),
        )
}

/// The record has a new step in a cell of store `g`. A record that restores a page of another store
/// has new steps too, but none in `g`.
#[verifier::opaque]
pub open spec fn has_new(t: InvocationCellUse, g: int) -> bool {
    exists|s: int, x: int, at: StoreCell|
        t.is_new_step(s, x) && at.store == g && #[trigger] t.lies(s, x, at)
}

/// Record `n` took batched requests and ran a plan that finds its pages by a table: it is a record
/// that serves.
// verus-lint: allow(no-new-open-spec): a length and an opaque fact of the plan
pub open spec fn has_tables(dx: DeploymentData, r: Run, w: PagedRun, n: int) -> bool {
    w.records[n].taken.requests.len() > 0 && reads_pages(dx, r.invocations[n].plan as int)
}

/// The chains and pages of the first `n` records.
// verus-lint: allow(no-new-open-spec): one field of each record
pub open spec fn taken_upto(l: Seq<PagedInvocation>, n: int) -> Seq<InvocationCellUse> {
    Seq::new(n as nat, |i: int| l[i].taken)
}

// ---------------------------------------------------------------- From the parts
/// If the record has no new step in a cell, the row for that cell belongs to none of its new steps.
pub proof fn lemma_no_step_there(
    step_graph: StepGraph,
    st: PlanInvocation,
    p: PagedInvocation,
    w: PagedRun,
    at: StoreCell,
)
    requires
        record_batched_requests(step_graph, st, p, w) && p.taken.leaves,
        !p.taken.writes(at),
        at.store == w.store,
        0 <= at.cell < p.tables.cells.cells,
    ensures
        no_new_step(
            p.tables.pages,
            p.tables.batch,
            p.tables.cells.cells as int,
            at.unit * p.tables.cells.cells + at.cell,
        ),
{
    reveal(record_batched_requests);
    reveal(no_new_step);
    let (t, j) = (p.taken, p.tables);
    let c = j.cells.cells as int;
    let v = at.unit * c + at.cell;
    assert forall|s: int, i: int|
        0 <= s < j.batch.requests@.len() && 0 <= i
            < j.batch.requests@[s].count implies #[trigger] cached_position_of_step(
        j.pages,
        s,
        j.batch.requests@[s],
        c,
        i,
    ) != v by {
        let request = t.requests[s];
        let x = request.old + i;
        lemma_page_of(j, x);
        // The pages before the first listed one hold only older steps, so a new step's page is one
        // that the batched request lists.
        assert(first_listed_page(j, s) * c <= request.old);
        lemma_listed_page(j, s, x);
        let e = page_of(j, s, x / c);
        assert(cached_position_of_step(j.pages, s, j.batch.requests@[s], c, i) == e * c + x % c);
        if e * c + x % c == v {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(v, c, e, x % c);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(v, c, at.unit, at.cell);
            assert(t.is_new_step(s, x) && t.lies(s, x, at));
            reveal(InvocationCellUse::writes);
        }
    }
}

/// **What the judged tables say of a record's cells, in the form that holds for every record**
/// (`cells_left`).
pub proof fn lemma_cells_left(r: Run, n: int, c: PagedCacheLayout, p: PagedInvocation, w: PagedRun)
    requires
        others_left(r, n, c, p, w.units) && p.taken.leaves,
        p.taken.requests.len() > 0 ==> record_batched_requests(
            r.step_graph,
            r.invocations[n],
            p,
            w,
        ),
    ensures
        cells_left(r, n, c, p.taken, w),
{
    assert forall|at: StoreCell|
        at.store == w.store && 0 <= at.unit < w.units && 0 <= at.cell < c.rows_per_page
            && !#[trigger] p.taken.writes(full_cell(c.places, at)) implies record_misses(
        r,
        n,
        cached_position_bytes(r.invocations[n].args, c, c.rows_per_page * at.unit + at.cell),
    ) by {
        lemma_cell_below(at, c.rows_per_page, w.units);
        if p.taken.requests.len() > 0 {
            let (k, full) = (c.places, full_cell(c.places, at));
            assert(k * c.rows_per_page > 0) by {
                reveal(record_batched_requests);
            }
            if k <= 0 {
                vstd::arithmetic::mul::lemma_mul_inequality(k, 0, c.rows_per_page);
            }
            lemma_place_page(k, c.rows_per_page, at.cell);
            lemma_place_cell(k, c.rows_per_page, at.cell, at.unit);
            vstd::arithmetic::div_mod::lemma_small_mod(at.cell as nat, c.rows_per_page as nat);
            vstd::arithmetic::div_mod::lemma_mod_bound(
                closing_place(k, at.cell),
                k * c.rows_per_page,
            );
            vstd::arithmetic::mul::lemma_mul_is_commutative(k * c.rows_per_page, at.unit);
            lemma_no_step_there(r.step_graph, r.invocations[n], p, w, full);
            reveal(rows_left);
        } else {
            reveal(no_row_stored);
        }
    }
    reveal(cells_left);
}

/// A record that stores into no row leaves every cell unchanged.
pub proof fn lemma_cells_untouched(
    r: Run,
    n: int,
    c: PagedCacheLayout,
    t: InvocationCellUse,
    w: PagedRun,
)
    requires
        no_row_stored(r, n, c, w.units),
    ensures
        cells_left(r, n, c, t, w),
{
    assert forall|at: StoreCell|
        at.store == w.store && 0 <= at.unit < w.units && 0 <= at.cell < c.rows_per_page
            && !#[trigger] t.writes(full_cell(c.places, at)) implies record_misses(
        r,
        n,
        cached_position_bytes(r.invocations[n].args, c, c.rows_per_page * at.unit + at.cell),
    ) by {
        lemma_cell_below(at, c.rows_per_page, w.units);
        reveal(no_row_stored);
    }
    reveal(cells_left);
}

/// The number of a cell is less than the number of cells in all units.
proof fn lemma_cell_below(at: StoreCell, cells: int, units: int)
    requires
        0 <= at.unit < units && 0 <= at.cell < cells,
    ensures
        0 <= cells * at.unit + at.cell < units * cells && cells * at.unit == at.unit * cells,
{
    vstd::arithmetic::mul::lemma_mul_is_commutative(cells, at.unit);
    vstd::arithmetic::mul::lemma_mul_nonnegative(at.unit, cells);
    vstd::arithmetic::mul::lemma_mul_inequality(at.unit + 1, units, cells);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(cells, at.unit, 1);
}

/// If position `x` of batched request `s` is not before its first listed page, it lies in a listed
/// page: entry `x / c - first` of the list.
pub(super) proof fn lemma_listed_page(j: JudgedTables, s: int, x: int)
    requires
        0 < j.cells.cells && first_listed_page(j, s) * j.cells.cells <= x,
    ensures
        ({
            let (c, first) = (j.cells.cells as int, first_listed_page(j, s));
            first <= x / c && (x - first * c) / c == x / c - first && c * first == first * c
        }),
{
    let (c, first) = (j.cells.cells as int, first_listed_page(j, s));
    vstd::arithmetic::div_mod::lemma_div_is_ordered(first * c, x, c);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(first, c);
    vstd::arithmetic::mul::lemma_mul_is_commutative(first, c);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x, c);
    vstd::arithmetic::div_mod::lemma_mod_bound(x, c);
    vstd::arithmetic::mul::lemma_mul_is_distributive_sub(c, x / c, first);
    vstd::arithmetic::mul::lemma_mul_is_commutative(c, x / c - first);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        x - first * c,
        c,
        x / c - first,
        x % c,
    );
}

/// Position `x` of a request lies in its page, which starts at or before it.
pub(super) proof fn lemma_page_of(j: JudgedTables, x: int)
    requires
        0 <= x,
        0 < j.cells.cells,
    ensures
        ({
            let c = j.cells.cells as int;
            0 <= x / c && (x / c) * c <= x && 0 <= x % c < c && x == (x / c) * c + x % c
        }),
{
    let c = j.cells.cells as int;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x, c);
    vstd::arithmetic::div_mod::lemma_mod_bound(x, c);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(x, c);
    vstd::arithmetic::mul::lemma_mul_is_commutative(c, x / c);
}

/// **What is known of the records before record `k`, for a value in the pages of store `w.store`**,
/// whichever plan reads it. `a1` is an entry fact about the value and `c` its cache. Nothing here
/// is about record `k`'s own tables, so it also holds for a record that finds its pages without
/// one.
#[verifier::opaque]
pub open spec fn earlier_ready(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    k: int,
    a1: MemAssert,
    c: PagedCacheLayout,
    held: CellContents,
) -> bool {
    let d = dx.den();
    &&& 0 <= k < w.records.len() && k
        < r.invocations.len()
    // The run's records ran plans of the deployment.
    &&& forall|n: int|
        0 <= n <= k ==> (#[trigger] r.invocations[n]).plan
            < dx.plans@.len()
    // A record that has a new step in this store ran a plan that finds its pages by a table, or one
    // whose parameters say which page it restores.
    &&& forall|n: int|
        0 <= n < k && has_new(w.records[n].taken, w.store) ==> reads_pages(
            dx,
            (#[trigger] r.invocations[n]).plan as int,
        ) || by_number(
            dx,
            r.invocations[n].plan as int,
            c.layout.pool.0,
        )
    // The batched requests of each record that has a table, as they were built, with as many cells
    // in a page as the cache's rows stand for.
    &&& forall|n: int|
        0 <= n < k && has_tables(dx, r, w, n) ==> record_batched_requests(
            r.step_graph,
            #[trigger] r.invocations[n],
            w.records[n],
            w,
        ) && w.records[n].tables.cells.cells == c.places
            * c.rows_per_page
    // The tables that the exit facts read are the judged ones, where the record leaves its rows.
    &&& forall|n: int, y: int|
        0 <= n < k && has_tables(dx, r, w, n) && w.records[n].taken.leaves && 0 <= y < exit_of(
            d,
            r,
            n,
        ).len() && same_cells(a1, #[trigger] exit_of(d, r, n)[y]) ==> exit_judged(
            r.invocations[n],
            a1,
            exit_of(d, r, n)[y],
            w.records[n].tables,
        )
    // Each held cell has its last writer.
    &&& origins_ok(
        taken_upto(w.records, k),
        k,
        held,
    )
    // The buffer of the cache has one address in every record.
    &&& a1 matches MemAssert::Stores { view, .. } && forall|n: int, n2: int|
        0 <= n <= k && 0 <= n2 <= k ==> #[trigger] one_place(
            view.cells,
            r.invocations[n].args,
            r.invocations[n2].args,
        )
    // No record stores into a cell that has none of its new steps.
    &&& stores_cached_positions(a1, c) && forall|n: int|
        0 <= n < k ==> cells_left(r, n, c, (#[trigger] w.records[n]).taken, w)
}

/// **Named, the parts of a paged fact's source.** Entry fact `x` of record `k` is about a value in
/// the pages of store `w.store`, and `c` is its cache. The parts are those of the earlier records
/// (`earlier_ready`), and the record's own: its batched requests, its tables, and that the
/// requests' older steps are in their cells.
#[verifier::opaque]
pub open spec fn paged_ready(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    at: (int, int),
    c: PagedCacheLayout,
    held: CellContents,
) -> bool {
    let (k, x) = at;
    let a1 = entry_of(dx.den(), r, k)[x];
    &&& earlier_ready(dx, r, w, k, a1, c, held) && 0 <= x < entry_of(dx.den(), r, k).len()
    &&& w.records[k].taken.requests.len() > 0 ==> reads_pages(dx, r.invocations[k].plan as int)
    &&& record_batched_requests(r.step_graph, r.invocations[k], w.records[k], w) && entry_judged(
        r.invocations[k],
        a1,
        w.records[k].tables,
    )
    &&& older_steps_held(held, w.records[k].taken, w.store)
}

/// The page word at a point is the page table's entry for the point's batched request and page.
pub proof fn lemma_page_value(key: PageKey, m: Mem, args: Args, q: Point)
    requires
        q.len() == 5,
    ensures
        word_value(m, args, q, page_word(key)) == page_read(m, args, key, q[2], q[3]),
{
    lemma_page_index(key, args, q);
    lemma_buffer_word(
        m,
        args,
        q,
        page_word(key).index,
        BufferIx(key.table),
        key.kind,
        key.width * q[2] + q[3],
    );
}

/// The plan of record `j` states at its exit the paged value of entry fact `of.1` of plan `of.0`.
pub(super) proof fn lemma_states(dx: DeploymentData, r: Run, of: (int, int), j: int) -> (y: int)
    requires
        kept_placed(dx),
        0 <= of.0 < dx.plans@.len() && r.invocations[j].plan < dx.plans@.len(),
        reads_pages(dx, r.invocations[j].plan as int),
        0 <= of.1 < dx.plans@[of.0].entry@.len(),
        paged(dx.plans@[of.0].entry@[of.1]),
    ensures
        0 <= y < exit_of(dx.den(), r, j).len(),
        same_cells(dx.plans@[of.0].entry@[of.1].den(), exit_of(dx.den(), r, j)[y]),
{
    reveal(coral_plan_ir::data::PlanData::den);
    reveal(kept_placed);
    reveal(entry_placed);
    let p = r.invocations[j].plan as int;
    assert(entry_placed(dx, of.0, of.1));
    assert(states(dx, p, dx.plans@[of.0].entry@[of.1]));
    reveal(states);
    choose|y: int|
        0 <= y < dx.plans@[p].exit@.len() && same_cells(
            dx.plans@[of.0].entry@[of.1].den(),
            #[trigger] dx.plans@[p].exit@[y].den(),
        )
}

// ---------------------------------------------------------------- Kept outputs
/// Entry `pt` of the kept outputs is the same value in both records: the later record's key names
/// the same step as the earlier one's, and no record between them stored into its bytes.
#[verifier::opaque]
pub(crate) open spec fn output_tied(
    d: Deployment,
    r: Run,
    reader: (int, int),
    writer: (int, int),
    pt: Point,
) -> bool {
    let (sk, sj) = (r.invocations[reader.0], r.invocations[writer.0]);
    entry_of(d, r, reader.0)[reader.1] matches MemAssert::Stores { target: t1, .. } && exit_of(
        d,
        r,
        writer.0,
    )[writer.1] matches MemAssert::Stores { view: v0, target: t0 } && {
        let one = target_id(invocation_entry(sk), sk.args, sk.names, t1, pt) == target_id(
            invocation_exit(sj),
            sj.args,
            sj.names,
            t0,
            pt,
        );
        &&& target_id(invocation_exit(sj), sj.args, sj.names, t0, pt) is Some && one
        &&& protected(
            r,
            writer.0,
            reader.0,
            cells_bytes(invocation_exit(sj), sj.args, pt, v0.cells),
        )
    }
}

/// **Named, from the session's list of kept outputs** (`last_picks`). `writer` is the last record
/// that wrote the kept outputs with its exit fact about them, and `reader` is a later record with
/// its entry fact about them. The two facts are about the same cells, and the cells and the lane
/// depend only on the point, not on the record. Both records have the buffers of the cells at the
/// same address, and the reader reads no entry past those that the writer wrote.
#[verifier::opaque]
pub(crate) open spec fn outputs_kept(
    d: Deployment,
    r: Run,
    reader: (int, int),
    writer: (int, int),
) -> bool {
    let (sk, sj) = (r.invocations[reader.0], r.invocations[writer.0]);
    let (a1, a0) = (entry_of(d, r, reader.0)[reader.1], exit_of(d, r, writer.0)[writer.1]);
    &&& 0 <= writer.0 < reader.0 && 0 <= writer.1 < exit_of(d, r, writer.0).len() && same_cells(
        a1,
        a0,
    )
    &&& args_ok(d, sk.plan, sk.args) && args_ok(d, sj.plan, sj.args)
    &&& a1 matches MemAssert::Stores { view: v1, .. } && a0 matches MemAssert::Stores {
        view: v0,
        ..
    } && {
        &&& v1.guards.len() == 0 && v0.guards.len() == 0 && linear_of_point(d, v1.lane, v1.rank)
        &&& forall|c: int|
            0 <= c < v1.cells.len() ==> term_of_point(d, (#[trigger] v1.cells[c]).offset, v1.rank)
        &&& one_place(v1.cells, sk.args, sj.args)
        &&& forall|pt: Point| #[trigger]
            in_box(sk.args, pt, v1.rank, v1.bounds) ==> in_box(sj.args, pt, v0.rank, v0.bounds)
                && output_tied(d, r, reader, writer, pt)
    }
}

/// One entry of the kept outputs: the writer's point is the reader's.
proof fn lemma_output_came(d: Deployment, r: Run, reader: (int, int), writer: (int, int), pt: Point)
    requires
        outputs_kept(d, r, reader, writer),
        entry_of(d, r, reader.0)[reader.1] matches MemAssert::Stores { view, .. } && in_box(
            r.invocations[reader.0].args,
            pt,
            view.rank,
            view.bounds,
        ),
    ensures
        came_from(
            d,
            r,
            FactPoint { record: reader.0, fact: reader.1, at: pt },
            FactPoint { record: writer.0, fact: writer.1, at: pt },
        ),
{
    reveal(outputs_kept);
    reveal(output_tied);
    let (sk, sj) = (r.invocations[reader.0], r.invocations[writer.0]);
    let (m1, m0) = (invocation_entry(sk), invocation_exit(sj));
    let (a1, a0) = (entry_of(d, r, reader.0)[reader.1], exit_of(d, r, writer.0)[writer.1]);
    lemma_fixed_agree(d, sk.plan, sk.args, sj.plan, sj.args);
    if let (MemAssert::Stores { view: v1, .. }, MemAssert::Stores { view: v0, .. }) = (a1, a0) {
        assert(output_tied(d, r, reader, writer, pt));
        lemma_linear_one(d, v1.lane, sk.args, sj.args, pt);
        assert forall|c: int| 0 <= c < v0.cells.len() implies cell_alike(
            #[trigger] v0.cells[c],
            m1,
            (sk.args, pt),
            m0,
            (sj.args, pt),
        ) by {
            assert(term_of_point(d, v1.cells[c].offset, v1.rank));
            lemma_linear_one(d, v1.cells[c].offset.linear, sk.args, sj.args, pt);
            reveal(one_place);
            reveal(cell_alike);
        }
        reveal(came_from);
    }
}

/// **The kept outputs have their source**: each entry came from the last record that wrote them.
pub(crate) proof fn lemma_outputs_sourced(
    d: Deployment,
    r: Run,
    reader: (int, int),
    writer: (int, int),
)
    requires
        outputs_kept(d, r, reader, writer),
    ensures
        entry_sourced(d, r, reader.0, reader.1),
{
    let (k, x) = reader;
    let sk = r.invocations[k];
    assert(each_came(d, r, k, x)) by {
        reveal(each_came);
        assert(entry_of(d, r, k)[x] matches MemAssert::Stores { view, .. } && view.guards.len()
            == 0) by {
            reveal(outputs_kept);
        }
        if let MemAssert::Stores { view, .. } = entry_of(d, r, k)[x] {
            assert forall|pt: Point| #[trigger]
                in_box(sk.args, pt, view.rank, view.bounds) implies guards_defined(
                invocation_entry(sk),
                sk.args,
                pt,
                view.guards,
            ) && (guards_hold(invocation_entry(sk), sk.args, pt, view.guards) ==> exists|
                w: FactPoint,
            | #[trigger]
                came_from(d, r, FactPoint { record: k, fact: x, at: pt }, w)) by {
                lemma_output_came(d, r, reader, writer, pt);
            }
        }
    }
    lemma_each_came(d, r, k, x);
}

/// **Where no output is kept, there is nothing to source**: the fact counts its entries by
/// parameter `p`, which is 0 in the record. This is so before any record wrote the kept outputs,
/// and after one that computed no output.
pub(crate) proof fn lemma_no_outputs_sourced(d: Deployment, r: Run, k: int, x: int, p: u64)
    requires
        entry_of(d, r, k)[x] matches MemAssert::Stores { view, .. } && view.bounds.len() > 0
            && view.bounds[0] == param_term(p as nat),
        param_is(r.invocations[k].args.ints, p, 0),
    ensures
        entry_sourced(d, r, k, x),
{
    let args = r.invocations[k].args;
    assert(each_came(d, r, k, x)) by {
        reveal(each_came);
        if let MemAssert::Stores { view, .. } = entry_of(d, r, k)[x] {
            assert forall|pt: Point| !#[trigger] in_box(args, pt, view.rank, view.bounds) by {
                reveal_with_fuel(sum_terms, 2);
                reveal_with_fuel(sum_strides, 1);
                let l = param_term(p as nat);
                assert(l.terms[0] == (1int, Var::Param(ParamId(p as nat))));
                assert(eval_linear(args, pt, view.bounds[0]) matches Some(n) ==> n == 0);
            }
        }
    }
    lemma_each_came(d, r, k, x);
}

// ---------------------------------------------------------------- Every record
/// What `paged_store::lemma_page_sourced` takes for one entry fact: the records' batched requests,
/// the numbers of the value's facts, and the step that each cell holds when the record takes its
/// pages.
pub ghost struct PagedFactSource {
    /// The records' batched requests in the fact's store.
    pub run: PagedRun,
    /// The numbers of the value's facts in every plan.
    pub facts: PageFacts,
    /// The step whose value each cell holds.
    pub held: CellContents,
}

/// Entry fact `x` of record `n` is about a value in a page pool.
// verus-lint: allow(no-new-open-spec): which of the two halves below a fact belongs to
pub open spec fn paged_entry(dx: DeploymentData, r: Run, n: int, x: int) -> bool {
    r.invocations[n].plan < dx.plans@.len() && 0 <= x
        < dx.plans@[r.invocations[n].plan as int].entry@.len() && paged(
        dx.plans@[r.invocations[n].plan as int].entry@[x],
    )
}

/// **Named, the paged half**: each entry fact of records 0 to `k` about a value in a page pool has
/// what its join takes (`paged_store::store_parts`).
#[verifier::opaque]
pub open spec fn pages_ready(dx: DeploymentData, r: Run, k: nat) -> bool {
    forall|n: int, x: int|
        0 <= n <= k && n < r.invocations.len() && #[trigger] paged_entry(dx, r, n, x) ==> exists|
            j: PagedFactSource,
        | #[trigger]
            store_parts(dx, r, j.run, (n, x), j.facts, j.held)
}

/// **Named, the other half**: each other stored entry fact of records 0 to `k` has its source. A
/// request's words and the weights' files arrive, a weight comes from the record that loaded it,
/// and the rows of a block come from the records of its request.
#[verifier::opaque]
pub open spec fn others_sourced(dx: DeploymentData, r: Run, k: nat) -> bool {
    forall|n: int, x: int|
        0 <= n <= k && n < r.invocations.len() && 0 <= x < entry_of(dx.den(), r, n).len() && (
        entry_of(dx.den(), r, n)[x] is Stores) && !paged_entry(dx, r, n, x)
            ==> #[trigger] entry_sourced(dx.den(), r, n, x)
}

/// **Every stored entry fact of records 0 to `k` has its source**, from the two halves.
pub proof fn lemma_stored_sources(dx: DeploymentData, r: Run, k: nat)
    requires
        pages_ready(dx, r, k),
        others_sourced(dx, r, k),
    ensures
        forall|n: int, x: int|
            0 <= n <= k && n < r.invocations.len() && 0 <= x < entry_of(dx.den(), r, n).len() && (
            entry_of(dx.den(), r, n)[x] is Stores) ==> #[trigger] entry_sourced(dx.den(), r, n, x),
{
    reveal(pages_ready);
    reveal(others_sourced);
    assert forall|n: int, x: int|
        0 <= n <= k && n < r.invocations.len() && 0 <= x < entry_of(dx.den(), r, n).len() && (
        entry_of(dx.den(), r, n)[x] is Stores) implies #[trigger] entry_sourced(
        dx.den(),
        r,
        n,
        x,
    ) by {
        if paged_entry(dx, r, n, x) {
            let j = choose|j: PagedFactSource| #[trigger]
                store_parts(dx, r, j.run, (n, x), j.facts, j.held);
            lemma_page_sourced(dx, r, j.run, (n, x), j.facts, j.held);
        }
    }
}

} // verus!
