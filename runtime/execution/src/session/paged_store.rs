//! **What a session gives for a value in its pages** (`store_given`), in the form that the join
//! over cells requires of every store: which pairs a record reads there, which it leaves, and that
//! it stores into no other cell.
//!
//! The history is that of this store alone, made of the batched requests that each record took
//! (`page_history`): a record reads the older positions of its batched requests and leaves the new
//! ones. A plan's fact about the value lists its pairs from words of the record's memory.
//! `record_words_match` says that those words are the lengths and pages of the batched requests,
//! and `lemma_list_rows` turns one list into the other, for an entry fact (the older positions) and
//! an exit fact (all of them) alike.
//!
//! A batched request may leave out its request's oldest pages, which no step reads any more. A
//! fact's list begins at the first page that the request lists, and a position in a freed page is
//! in no cell (`InvocationCellUse::lies`), so the two lists are still equal: a kernel reads no
//! position about which nothing is said.
//!
//! A value may be kept once in `k` positions (`positions_covered`). Then a page of the store has
//! `k` times as many cells as the value has rows there, and row `r` stands for cell
//! `closing_place(k, r)`, the last of its `k` (`full_cell`). The history of such a value is the
//! store's, read at those cells (`page_record`), so all values of the store share one list of
//! batched requests, whatever their `k`.
//!
//! The parts come from `sources::paged_ready`, except those of `store_ready`.
#[cfg(verus_keep_ghost)]
use super::covers::{
    judged, lemma_first_read, lemma_length_read, lemma_row_fits, lemma_rows_added, lemma_start_read,
};
#[cfg(verus_keep_ghost)]
use super::values_in_memory::record_misses;
#[cfg(verus_keep_ghost)]
use super::covers::JudgedTables;
#[cfg(verus_keep_ghost)]
use super::sources::{
    earlier_ready, entry_judged, entry_tables, exit_counts, exit_judged, first_listed_page,
    lemma_listed_page, lemma_page_of, lemma_page_value, lemma_states, one_place,
    page_of as judged_page, paged_ready, pages_at, record_batched_requests, taken_upto,
};
use super::sources::{PagedInvocation, PagedRun};
#[cfg(verus_keep_ghost)]
use super::page_restore::{lemma_page_restored, page_came, pages_unit};
#[cfg(verus_keep_ghost)]
use super::sources::{cells_left, has_new, has_tables};
use coral_runtime_table_checks::cell_join::PlanStore;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::exit::pair_valid_at_end;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::pages::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::cell_join::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::unit_restore::{lemma_restore_leaves, record_header, unit_store};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::exit_lens::{
    first_page_table_matches, first_of_cells, batched_request_bound,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::lens_judged;
use coral_runtime_session_tables::origins::CellContents;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{
    origins_ok, older_steps_held, StoreCell, InvocationCellUse,
};
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{
    lemma_block_after_first, lemma_place_in_page, lemma_place_once, lemma_place_page,
    lemma_rows_of_page, closing_place,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{AssertData, DeploymentData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells::*;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells_kind::*;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::page_copies::{device_page_form, says_page, CopyAt};
use coral_plan_dataflow::kept_cells_kind::PageFacts;
use coral_plan_dataflow::kept_cells_page::PageFact;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells_page::*;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::entry_page::{first_page, released_count_word, ReleasedPageCounts};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_covers::{
    bounds_plain, length_guard, lemma_guard_names, lemma_length_guard_counts, paged, RowGuard,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::{
    found_at, kept_placed, lemma_page_guard_first, lemma_page_guard_words, page_guard_at,
    reads_pages, PageKey,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_reads::{
    guards_from, lemma_old_guard_counts, lemma_read_names, old_guard, reads_from, ReadGuard,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::same_cells;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::{
    lemma_paged_cell, stores_cached_positions, cached_position_bytes, PagedCacheLayout,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{invocation_entry, invocation_exit};
use coral_spec::execution::plan_verifier::PlanInvocation;
use coral_spec::model::graph::StepGraph;
use coral_spec::execution::memory::{Args, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The store and its history
/// The store of a paged value whose facts have the numbers `f`: the store of `w`.
// verus-lint: allow(no-new-open-spec): three fields
pub open spec fn page_store(dx: DeploymentData, w: PagedRun, f: PageFacts) -> PlanStore {
    PlanStore { store: w.store, units: w.units, kind: page_kind(dx, f) }
}

/// Only store `g`.
// verus-lint: allow(no-new-open-spec): one equation
pub open spec fn only(g: int) -> spec_fn(int) -> bool {
    |x: int| x == g
}

/// The cell of the store for which row `c.cell` of a page stands, if a value has a row for `k`
/// cells: the last of them. If `k` is 1, the cell itself.
// verus-lint: allow(no-new-open-spec): one place of a page
pub open spec fn full_cell(k: int, c: StoreCell) -> StoreCell {
    StoreCell { cell: closing_place(k, c.cell), ..c }
}

/// The same step in that cell.
// verus-lint: allow(no-new-open-spec): a pair
pub open spec fn full_pair(k: int, p: CellStep) -> CellStep {
    (full_cell(k, p.0), p.1)
}

/// What a record that took `t` reads and leaves in store `g` of a value with a row for `k` cells:
/// the steps in the cells for which the rows stand. All its pairs are in one run, since nothing
/// here depends on which run read or left one. The session's own runs are different, each being
/// what one batched request writes into one unit, so `runs_apart` does not follow from this record.
// verus-lint: allow(no-new-open-spec): the record's two lists
pub open spec fn page_record(t: InvocationCellUse, g: int, k: int) -> InvocationCellAccess {
    InvocationCellAccess {
        run_reads: seq![ISet::new(|p: CellStep| p.0.store == g && old_pair(t, full_pair(k, p)))],
        runs: seq![ISet::new(|p: CellStep| p.0.store == g && new_pair(t, full_pair(k, p)))],
    }
}

/// **The history up to record `k` of a value with a row for `places` cells of the pages**, from the
/// batched requests that each record took. A write destroys only its own cell, and no record was
/// given up.
// verus-lint: allow(no-new-open-spec): one record of each
pub open spec fn page_history(w: PagedRun, k: int, places: int) -> CellHistory {
    CellHistory {
        records: Seq::new(
            (k + 1) as nat,
            |n: int| page_record(w.records[n].taken, w.store, places),
        ),
        gone: ISet::empty(),
        overwrite_rule: |c: StoreCell, d: StoreCell| c == d,
    }
}

/// What a record of the history reads and leaves at a pair.
proof fn lemma_record_pair(t: InvocationCellUse, g: int, k: int, p: CellStep)
    ensures
        page_record(t, g, k).reads(p) == (p.0.store == g && old_pair(t, full_pair(k, p))),
        page_record(t, g, k).leaves(p) == (p.0.store == g && new_pair(t, full_pair(k, p))),
{
    let rec = page_record(t, g, k);
    assert(rec.runs[0].contains(p) == (p.0.store == g && new_pair(t, full_pair(k, p))));
    assert(rec.run_reads[0].contains(p) == (p.0.store == g && old_pair(t, full_pair(k, p))));
    reveal(InvocationCellAccess::leaves);
    reveal(InvocationCellAccess::reads);
}

/// If each cell has a row, a record of the history lists what the record took.
pub(super) proof fn lemma_record_lists(t: InvocationCellUse, g: int)
    ensures
        lists_pages(page_record(t, g, 1), t, only(g)),
{
    let rec = page_record(t, g, 1);
    assert forall|p: CellStep| only(g)(p.0.store) implies #[trigger] rec.leaves(p) == new_pair(
        t,
        p,
    ) by {
        lemma_record_pair(t, g, 1, p);
        assert(full_pair(1, p) == p);
    }
    assert forall|p: CellStep| only(g)(p.0.store) implies #[trigger] rec.reads(p) == old_pair(
        t,
        p,
    ) by {
        lemma_record_pair(t, g, 1, p);
        assert(full_pair(1, p) == p);
    }
    reveal(lists_pages);
}

/// Different rows stand for different cells.
proof fn lemma_full_once(k: int, b: StoreCell, c: StoreCell)
    requires
        1 <= k,
        full_cell(k, b) == full_cell(k, c),
    ensures
        b == c,
{
    lemma_place_once(k, b.cell, c.cell);
}

/// A record overwrites a row of the store exactly if it has a new step in the cell for which the
/// row stands.
proof fn lemma_spoils_rows(
    t: InvocationCellUse,
    g: int,
    k: int,
    spoils: OverwriteRule,
    c: StoreCell,
)
    requires
        1 <= k && c.store == g,
        forall|b: StoreCell| #[trigger] spoils(b, c) ==> b == c,
    ensures
        cell_overwritten(page_record(t, g, k), spoils, c) == t.writes(full_cell(k, c)),
{
    let rec = page_record(t, g, k);
    reveal(cell_overwritten);
    reveal(InvocationCellUse::writes);
    reveal(new_pair);
    if cell_overwritten(rec, spoils, c) {
        let p = choose|p: CellStep| #[trigger] rec.leaves(p) && write_destroys_cell(spoils, p.0, c);
        lemma_record_pair(t, g, k, p);
        let (s, x) = choose|s: int, x: int|
            t.is_new_step(s, x) && #[trigger] at_pair(t, s, x, full_pair(k, p));
        assert(t.lies(s, x, full_cell(k, c)));
    }
    if t.writes(full_cell(k, c)) {
        let (s, x) = choose|s: int, x: int|
            t.is_new_step(s, x) && #[trigger] t.lies(s, x, full_cell(k, c));
        let p = (c, t.requests[s].chain[x]);
        assert(at_pair(t, s, x, full_pair(k, p)));
        lemma_record_pair(t, g, k, p);
        assert(rec.leaves(p) && write_destroys_cell(spoils, p.0, c));
    }
}

/// **If the reads of the pages' history find their writers, so do those of the value's history**: a
/// row that a record reads has the last writer of the cell for which it stands.
proof fn lemma_rows_found(w: PagedRun, k: int, places: int)
    requires
        0 <= k && 1 <= places,
        reads_found(page_history(w, k, 1), k),
    ensures
        reads_found(page_history(w, k, places), k),
{
    let (h1, h) = (page_history(w, k, 1), page_history(w, k, places));
    assert forall|p: CellStep| #[trigger] h.records[k].reads(p) implies exists|j: int| #[trigger]
        wrote_last(h, k, p, j) by {
        let q = full_pair(places, p);
        assert(full_pair(1, q) == q);
        lemma_record_pair(w.records[k].taken, w.store, places, p);
        lemma_record_pair(w.records[k].taken, w.store, 1, q);
        assert(h1.records[k].reads(q));
        reveal(reads_found);
        let j = choose|j: int| #[trigger] wrote_last(h1, k, q, j);
        reveal(wrote_last);
        lemma_record_pair(w.records[j].taken, w.store, places, p);
        lemma_record_pair(w.records[j].taken, w.store, 1, q);
        assert forall|m: int| j < m < k implies !cell_overwritten(
            #[trigger] h.records[m],
            h.overwrite_rule,
            p.0,
        ) by {
            assert(!cell_overwritten(h1.records[m], h1.overwrite_rule, q.0));
            lemma_spoils_rows(w.records[m].taken, w.store, places, h.overwrite_rule, p.0);
            lemma_spoils_rows(w.records[m].taken, w.store, 1, h1.overwrite_rule, q.0);
        }
        assert(wrote_last(h, k, p, j));
    }
    reveal(reads_found);
}

// ---------------------------------------------------------------- The words of a fact, and the
// rows
/// The number of positions in a page: the rows that the fact has there, times the positions for
/// which each stands.
// verus-lint: allow(no-new-open-spec): one product
pub open spec fn page_places(f: PageFact) -> int {
    positions_covered(f.n) * f.k.rows
}

/// A page fact in one memory of a record, and how many positions of each batched request it covers.
pub ghost struct FactWords {
    /// The fact.
    pub f: PageFact,
    /// The memory.
    pub m: Mem,
    /// The record's arguments.
    pub args: Args,
    /// How many positions of each batched request the fact covers.
    pub upto: spec_fn(int) -> int,
}

/// The words about batched request `s` agree with it: how many positions the fact covers, at most
/// as many as its box has; how many pages have been freed; and the unit of each page listed.
#[verifier::opaque]
pub open spec fn batched_request_words_match(x: FactWords, p: PagedInvocation, s: int) -> bool {
    let (n, first) = (p.taken.requests[s].chain.len(), first_listed_page(p.tables, s));
    &&& upto(x.m, x.args, x.f.n, s) == Some((x.upto)(s)) && 0 <= (x.upto)(s) <= n && (x.upto)(s)
        <= closing_place(positions_covered(x.f.n), x.f.most)
    &&& first_page(x.m, x.args, x.f.first, s) == Some(first) && 0 <= first && n <= page_places(x.f)
        * (first + x.f.k.width)
    &&& forall|q: int|
        0 <= q && page_places(x.f) * (first + q) < n ==> #[trigger] page_of(
            x.m,
            x.args,
            x.f.k,
            s,
            q,
        ) == Some(judged_page(p.tables, s, first + q))
}

/// **The words that a page fact reads agree with the record's batched requests.**
#[verifier::opaque]
pub open spec fn record_words_match(x: FactWords, p: PagedInvocation) -> bool {
    &&& x.args.ints.contains_key(ParamId(len_of(x.f.n).reqs as nat)) && requests(x.args, x.f.n)
        == p.taken.requests.len()
    &&& x.args.base.contains_key(x.f.c.layout.pool)
    &&& forall|s: int|
        0 <= s < p.taken.requests.len() ==> #[trigger] batched_request_words_match(x, p, s)
}

/// Some batched request has `p` among its first `upto` positions.
#[verifier::opaque]
pub open spec fn counted_pair(
    t: InvocationCellUse,
    upto: spec_fn(int) -> int,
    p: CellStep,
) -> bool {
    exists|s: int, x: int|
        0 <= s < t.requests.len() && 0 <= x < upto(s) && #[trigger] at_pair(t, s, x, p)
}

/// An invocation with the page fact about its batched requests, and the store in which they are.
pub ghost struct InvocationInStore {
    /// The run's steps.
    pub step_graph: StepGraph,
    /// The record.
    pub st: PlanInvocation,
    /// Its batched requests.
    pub p: PagedInvocation,
    /// The run and the store of its pages.
    pub w: PagedRun,
    /// The fact.
    pub x: FactWords,
    /// The store, as the plans see it.
    pub v: PlanStore,
}

/// The parts belong to one run and one cache, and the fact's words agree with the record's batched
/// requests.
// verus-lint: allow(no-new-open-spec): equations between the parts of one record
pub open spec fn one_record(e: InvocationInStore) -> bool {
    &&& record_words_match(e.x, e.p) && record_batched_requests(e.step_graph, e.st, e.p, e.w)
        && e.p.tables.cells.cells == page_places(e.x.f) && 1 <= positions_covered(e.x.f.n)
    &&& e.x.f.c.rows_per_page == e.x.f.k.rows && e.v.kind.cells == e.x.f.c && e.v.store == e.w.store
        && e.v.units == e.w.units
}

/// A pair of the fact's list is a position of a batched request, the one that names its kept row
/// `at.1`, in the cell where the request has it.
proof fn lemma_pair_row(e: InvocationInStore, at: (int, int), q: (int, ItemKey))
    requires
        one_record(e),
        page_pair(e.x.m, e.x.args, e.x.f.k, e.x.f.n, first_listed_position(e.x.f), at, q),
    ensures
        0 <= at.0 < e.p.taken.requests.len() && 0 <= closing_place(positions_covered(e.x.f.n), at.1)
            < (e.x.upto)(at.0),
        is_number(e.v, q.0) && e.st.names.contains_key(q.1),
        at_pair(
            e.p.taken,
            at.0,
            closing_place(positions_covered(e.x.f.n), at.1),
            full_pair(positions_covered(e.x.f.n), (cell_of(e.v, q.0), e.st.names[q.1])),
        ),
{
    let InvocationInStore { step_graph, st, p, w, x, v } = e;
    let ((s, i), t, r, k) = (at, p.taken, x.f.k.rows as int, positions_covered(x.f.n));
    let (y, first) = (closing_place(k, i), first_listed_page(p.tables, s));
    reveal(page_pair);
    reveal(record_words_match);
    assert(batched_request_words_match(x, p, s));
    reveal(batched_request_words_match);
    assert(k * r > 0 && r > 0) by {
        reveal(record_batched_requests);
        lemma_rows_of_page(k, r);
    }
    lemma_place_page(k, r, i);
    lemma_block_after_first(k, r, first, i);
    lemma_page_of(p.tables, y);
    vstd::arithmetic::mul::lemma_mul_is_commutative(k * r, i / r);
    let g = judged_page(p.tables, s, i / r);
    // Entry `i / r - first` of the request's list is page `i / r`, and it starts at or before the
    // position.
    assert(page_of(x.m, x.args, x.f.k, s, i / r - first) == Some(g)) by {
        assert((k * r) * (first + (i / r - first)) < p.taken.requests[s].chain.len());
    }
    reveal(record_batched_requests);
    assert((i / r) * (k * r) < t.requests[s].chain.len());
    assert(0 <= g < w.units && (t.unit)(w.store, s, i / r) == g);
    lemma_cell(v, StoreCell { store: v.store, unit: g, cell: i % r });
    assert(st.names.contains_key(ItemKey { group: s, index: y }));
    assert(t.lies(s, y, full_cell(k, cell_of(v, q.0))));
}

/// A page of the fact's table has rows, and as many cells as its rows stand for.
proof fn lemma_page_has_rows(e: InvocationInStore)
    requires
        one_record(e),
    ensures
        positions_covered(e.x.f.n) * (e.x.f.k.rows as int) > 0 && e.x.f.k.rows as int > 0,
{
    reveal(record_batched_requests);
    lemma_rows_of_page(positions_covered(e.x.f.n), e.x.f.k.rows as int);
}

/// A kept row whose position lies in a cell is on a page that its batched request lists: a page
/// that left has no unit.
proof fn lemma_row_page_listed(e: InvocationInStore, at: (int, int), y: CellStep)
    requires
        one_record(e),
        0 <= at.0 < e.p.taken.requests.len() && 0 <= at.1 && closing_place(
            positions_covered(e.x.f.n),
            at.1,
        ) < (e.x.upto)(at.0),
        at_pair(
            e.p.taken,
            at.0,
            closing_place(positions_covered(e.x.f.n), at.1),
            full_pair(positions_covered(e.x.f.n), y),
        ) && y.0.store == e.w.store,
    ensures
        0 <= first_listed_page(e.p.tables, at.0) <= at.1 / (e.x.f.k.rows as int)
            && e.x.f.k.rows as int * first_listed_page(e.p.tables, at.0) <= at.1,
{
    let InvocationInStore { step_graph, st, p, w, x, v } = e;
    let ((s, i), r, k, first) = (
        at,
        x.f.k.rows as int,
        positions_covered(x.f.n),
        first_listed_page(p.tables, at.0),
    );
    lemma_page_has_rows(e);
    lemma_place_page(k, r, i);
    assert(0 <= first) by {
        reveal(record_words_match);
        assert(batched_request_words_match(x, p, s));
        reveal(batched_request_words_match);
    }
    assert(p.taken.lies(s, closing_place(k, i), full_cell(k, y.0)));
    if i / r < first {
        reveal(record_batched_requests);
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(i, r);
        assert((p.taken.unit)(w.store, s, i / r) < 0);
    }
    lemma_block_after_first(k, r, first, i);
}

/// The table's word for a page that the batched request lists is the unit that the check judged.
proof fn lemma_listed_unit(e: InvocationInStore, at: (int, int))
    requires
        one_record(e),
        0 <= at.0 < e.p.taken.requests.len() && 0 <= at.1 && closing_place(
            positions_covered(e.x.f.n),
            at.1,
        ) < (e.x.upto)(at.0),
        0 <= first_listed_page(e.p.tables, at.0) <= at.1 / (e.x.f.k.rows as int),
    ensures
        ({
            let (g, first) = (at.1 / (e.x.f.k.rows as int), first_listed_page(e.p.tables, at.0));
            page_of(e.x.m, e.x.args, e.x.f.k, at.0, g - first) == Some(
                judged_page(e.p.tables, at.0, g),
            )
        }),
{
    let (x, p) = (e.x, e.p);
    let ((s, i), r, k, first) = (
        at,
        x.f.k.rows as int,
        positions_covered(x.f.n),
        first_listed_page(p.tables, at.0),
    );
    lemma_page_has_rows(e);
    lemma_place_page(k, r, i);
    vstd::arithmetic::mul::lemma_mul_nonnegative(k, i);
    lemma_page_of(p.tables, closing_place(k, i));
    vstd::arithmetic::mul::lemma_mul_is_commutative(k * r, i / r);
    reveal(record_words_match);
    assert(batched_request_words_match(x, p, s));
    reveal(batched_request_words_match);
    assert((k * r) * (first + (i / r - first)) < p.taken.requests[s].chain.len());
}

/// So the fact's list has the row, on that page.
proof fn lemma_pair_on_page(e: InvocationInStore, at: (int, int), q: (int, ItemKey))
    requires
        one_record(e),
        0 <= at.0 < e.p.taken.requests.len() && 0 <= at.1 && closing_place(
            positions_covered(e.x.f.n),
            at.1,
        ) < (e.x.upto)(at.0),
        0 <= first_listed_page(e.p.tables, at.0) <= at.1 / (e.x.f.k.rows as int)
            && e.x.f.k.rows as int * first_listed_page(e.p.tables, at.0) <= at.1,
        q.0 == e.x.f.k.rows as int * judged_page(e.p.tables, at.0, at.1 / (e.x.f.k.rows as int))
            + at.1 % (e.x.f.k.rows as int),
        q.1 == (ItemKey { group: at.0, index: closing_place(positions_covered(e.x.f.n), at.1) }),
    ensures
        page_pair(e.x.m, e.x.args, e.x.f.k, e.x.f.n, first_listed_position(e.x.f), at, q),
{
    let (x, p) = (e.x, e.p);
    let ((s, i), r, k, first) = (
        at,
        x.f.k.rows as int,
        positions_covered(x.f.n),
        first_listed_page(p.tables, at.0),
    );
    lemma_page_has_rows(e);
    lemma_listed_unit(e, at);
    lemma_block_after_first(k, r, first, i);
    assert(upto(x.m, x.args, x.f.n, s) == Some((x.upto)(s)) && s < requests(x.args, x.f.n)
        && first_listed_position(x.f)(x.m, x.args, s) == r * first) by {
        reveal(record_words_match);
        assert(batched_request_words_match(x, p, s));
        reveal(batched_request_words_match);
    }
    reveal(page_pair);
}

/// A pair of the fact's list and a kept row at one position are one: a position lies in one cell of
/// a store.
proof fn lemma_pair_is_row(e: InvocationInStore, at: (int, int), y: CellStep, q: (int, ItemKey))
    requires
        one_record(e),
        at_pair(
            e.p.taken,
            at.0,
            closing_place(positions_covered(e.x.f.n), at.1),
            full_pair(positions_covered(e.x.f.n), y),
        ) && y.0.store == e.w.store,
        page_pair(e.x.m, e.x.args, e.x.f.k, e.x.f.n, first_listed_position(e.x.f), at, q),
    ensures
        is_number(e.v, q.0) && e.st.names.contains_key(q.1) && y == (
            cell_of(e.v, q.0),
            e.st.names[q.1],
        ),
{
    lemma_pair_row(e, at, q);
    let (k, t, z) = (positions_covered(e.x.f.n), e.p.taken, (cell_of(e.v, q.0), e.st.names[q.1]));
    let j = closing_place(k, at.1);
    assert(t.lies(at.0, j, full_cell(k, y.0)) && t.lies(at.0, j, full_cell(k, z.0)) && z.0.store
        == y.0.store);
    assert(full_cell(k, y.0) == full_cell(k, z.0));
    lemma_full_once(k, y.0, z.0);
}

/// If the fact covers the position of a kept row, the row is on the fact's list, by the cell that
/// stands for the one where the batched request has it.
proof fn lemma_row_pair(e: InvocationInStore, at: (int, int), y: CellStep)
    requires
        one_record(e),
        0 <= at.0 < e.p.taken.requests.len() && 0 <= at.1 && closing_place(
            positions_covered(e.x.f.n),
            at.1,
        ) < (e.x.upto)(at.0),
        at_pair(
            e.p.taken,
            at.0,
            closing_place(positions_covered(e.x.f.n), at.1),
            full_pair(positions_covered(e.x.f.n), y),
        ) && y.0.store == e.w.store,
    ensures
        listed(e.v, e.st.names, pairs_of(e.x.f)(e.x.m, e.x.args), y),
{
    let (x, v) = (e.x, e.v);
    let ((s, i), r) = (at, x.f.k.rows as int);
    let q = (
        r * judged_page(e.p.tables, s, i / r) + i % r,
        ItemKey { group: s, index: closing_place(positions_covered(x.f.n), i) },
    );
    lemma_row_page_listed(e, at, y);
    lemma_pair_on_page(e, at, q);
    lemma_pair_is_row(e, at, y, q);
    assert(page_listed(x.m, x.args, x.f.k, x.f.n, first_listed_position(x.f), q)) by {
        reveal(page_listed);
    }
    assert(pairs_of(x.f)(x.m, x.args).contains(q));
    assert(stands_for(v, e.st.names, q, y));
    reveal(listed);
}

/// If a batched request has a position in the cell of a kept row, that is the position which names
/// a kept row.
proof fn lemma_closing_position(e: InvocationInStore, s: int, j: int, y: CellStep) -> (i: int)
    requires
        one_record(e),
        0 <= s < e.p.taken.requests.len() && 0 <= j,
        at_pair(e.p.taken, s, j, full_pair(positions_covered(e.x.f.n), y)) && y.0.store
            == e.w.store,
    ensures
        0 <= i && j == closing_place(positions_covered(e.x.f.n), i),
{
    let (r, k) = (e.x.f.k.rows as int, positions_covered(e.x.f.n));
    reveal(record_batched_requests);
    lemma_rows_of_page(k, r);
    assert(e.p.taken.lies(s, j, full_cell(k, y.0)));
    lemma_place_in_page(k, r, j, y.0.cell)
}

/// The record is one in which the fact states its list.
proof fn lemma_place_in_list(e: InvocationInStore)
    requires
        one_record(e),
    ensures
        place_of(e.x.f)(e.x.m, e.x.args),
{
    let InvocationInStore { step_graph, st, p, w, x, v } = e;
    reveal(record_words_match);
    assert forall|s: int| 0 <= s < requests(x.args, x.f.n) implies #[trigger] request_there(
        x.m,
        x.args,
        x.f,
        s,
    ) by {
        assert(batched_request_words_match(x, p, s));
        reveal(batched_request_words_match);
        reveal(record_batched_requests);
        let (first, k, r) = (
            first_listed_page(p.tables, s),
            positions_covered(x.f.n),
            x.f.k.rows as int,
        );
        assert forall|j: int| 0 <= j && closing_place(k, r * (j + first)) < (x.upto)(s) implies (
        #[trigger] page_of(x.m, x.args, x.f.k, s, j) matches Some(g) && 0 <= g) by {
            vstd::arithmetic::mul::lemma_mul_is_associative(k, r, first + j);
            vstd::arithmetic::mul::lemma_mul_is_commutative(k * r, first + j);
            assert((k * r) * (first + j) < p.taken.requests[s].chain.len());
            assert(0 <= judged_page(p.tables, s, first + j));
        }
        vstd::arithmetic::mul::lemma_mul_is_associative(k, r, first + x.f.k.width);
        reveal(request_there);
    }
    reveal(requests_there);
}

/// **The fact's list is that of the batched requests**: it has the positions that the fact covers,
/// each in the cell where its request has it, with the step of the request's own chain.
proof fn lemma_list_rows(e: InvocationInStore)
    requires
        one_record(e),
    ensures
        place_of(e.x.f)(e.x.m, e.x.args) && in_store(
            e.v,
            e.st.names,
            pairs_of(e.x.f)(e.x.m, e.x.args),
        ),
        forall|y: CellStep|
            y.0.store == e.w.store ==> #[trigger] listed(
                e.v,
                e.st.names,
                pairs_of(e.x.f)(e.x.m, e.x.args),
                y,
            ) == counted_pair(e.p.taken, e.x.upto, full_pair(positions_covered(e.x.f.n), y)),
{
    let InvocationInStore { step_graph, st, p, w, x, v } = e;
    let (l, k) = (pairs_of(x.f)(x.m, x.args), positions_covered(x.f.n));
    lemma_place_in_list(e);
    assert(in_store(v, st.names, l)) by {
        assert forall|q: (int, ItemKey)| #[trigger] l.contains(q) implies is_number(v, q.0)
            && st.names.contains_key(q.1) by {
            reveal(page_listed);
            let at = choose|at: (int, int)| #[trigger]
                page_pair(x.m, x.args, x.f.k, x.f.n, first_listed_position(e.x.f), at, q);
            lemma_pair_row(e, at, q);
        }
        reveal(in_store);
    }
    assert forall|y: CellStep| y.0.store == w.store implies #[trigger] listed(v, st.names, l, y)
        == counted_pair(p.taken, x.upto, full_pair(k, y)) by {
        if listed(v, st.names, l, y) {
            reveal(listed);
            let q = choose|q: (int, ItemKey)| #[trigger]
                l.contains(q) && stands_for(v, st.names, q, y);
            reveal(page_listed);
            let at = choose|at: (int, int)| #[trigger]
                page_pair(x.m, x.args, x.f.k, x.f.n, first_listed_position(e.x.f), at, q);
            lemma_pair_row(e, at, q);
            reveal(counted_pair);
        }
        if counted_pair(p.taken, x.upto, full_pair(k, y)) {
            reveal(counted_pair);
            let (s, j) = choose|s: int, j: int|
                0 <= s < p.taken.requests.len() && 0 <= j < (x.upto)(s) && #[trigger] at_pair(
                    p.taken,
                    s,
                    j,
                    full_pair(k, y),
                );
            let i = lemma_closing_position(e, s, j, y);
            lemma_row_pair(e, (s, i), y);
        }
    }
}

// ---------------------------------------------------------------- The words, from what the check
// judged
/// The number of older positions of each batched request.
// verus-lint: allow(no-new-open-spec): one number of a row
pub open spec fn older(p: PagedInvocation) -> spec_fn(int) -> int {
    |s: int| p.taken.requests[s].old as int
}

/// The number of all positions of each batched request.
// verus-lint: allow(no-new-open-spec): one number of a row
pub open spec fn every(p: PagedInvocation) -> spec_fn(int) -> int {
    |s: int| p.taken.requests[s].chain.len() as int
}

/// Entry `q` of the list of batched request `s`, as the fact reads it, is the unit that the check
/// found for the page `q` after the first one listed.
proof fn lemma_listed_page_matches(m: Mem, args: Args, f: PageFact, j: JudgedTables, s: int, q: int)
    requires
        pages_at(m, args, f.k, positions_covered(f.n), j),
        0 <= s < j.batch.requests@.len() && 0 <= q && page_places(f) * (first_listed_page(j, s) + q)
            < j.batch.requests@[s].old + j.batch.requests@[s].count,
    ensures
        page_of(m, args, f.k, s, q) == Some(judged_page(j, s, first_listed_page(j, s) + q)),
{
    reveal(pages_at);
    lemma_page_value(f.k, m, args, request_page_point(s, q));
    vstd::arithmetic::mul::lemma_mul_is_commutative(page_places(f), first_listed_page(j, s) + q);
}

/// Two tables of first pages are the same words.
// verus-lint: allow(no-new-open-spec): three equations
pub open spec fn one_first(f: Option<ReleasedPageCounts>, g: Option<ReleasedPageCounts>) -> bool {
    match (f, g) {
        (None, None) => true,
        (Some(x), Some(y)) => x.buffer == y.buffer && x.at == y.at && x.kind.den() == y.kind.den(),
        _ => false,
    }
}

/// **However a fact was found, it counts its pages with one table**: it has no guards except those
/// for its pages and its count.
pub proof fn lemma_first_is(
    a: MemAssert,
    k: PageKey,
    f: Option<ReleasedPageCounts>,
    g: PageFact,
    last: bool,
)
    requires
        found_at(a, k, f) && is_page_fact(g, a, last),
    ensures
        one_first(f, g.first),
{
    let up = page_guard_at(k, f, 1);
    lemma_page_guard_words(k, f, 1);
    lemma_page_guard_words(g.k, g.first, 1);
    lemma_page_guard_words(g.k, g.first, -1);
    match g.n {
        PositionsOf::Old(h) => lemma_old_guard_counts(h),
        PositionsOf::All(h) => lemma_length_guard_counts(h),
    }
    reveal(page_exact);
    let i = choose|i: int| 0 <= i < a->Stores_view.guards.len() && a->Stores_view.guards[i] == up;
    assert(a->Stores_view.guards[i] == page_guard_at(g.k, g.first, 1) || a->Stores_view.guards[i]
        == page_guard_at(g.k, g.first, -1));
    if let (Some(x), Some(y)) = (f, g.first) {
        lemma_page_guard_first(k, x, 1);
        lemma_page_guard_first(g.k, y, 1);
        lemma_page_guard_first(g.k, y, -1);
        assert(released_count_word(x, 2) == released_count_word(y, 2));
        assert(released_count_word(x, 2).index.constant == x.at && released_count_word(
            y,
            2,
        ).index.constant == y.at);
    }
}

/// The same table gives the same number for a batched request.
proof fn lemma_first_alike(
    m: Mem,
    args: Args,
    f: Option<ReleasedPageCounts>,
    g: Option<ReleasedPageCounts>,
    s: int,
)
    requires
        one_first(f, g),
    ensures
        first_page(m, args, f, s) == first_page(m, args, g, s),
{
    if let (Some(x), Some(y)) = (f, g) {
        assert(released_count_word(x, 0) == released_count_word(y, 0));
    }
}

/// An entry fact has one count: the one in its page fact is the one that `reads_from` found.
proof fn lemma_entry_count(a: MemAssert, f: PageFact, h: ReadGuard, w: Option<ReleasedPageCounts>)
    requires
        is_page_fact(f, a, false),
        reads_from(a, h, w),
    ensures
        f.n matches PositionsOf::Old(g) && g.len.row == 2 && g.len.reqs == h.len.reqs
            && g.len.buffer == h.len.buffer && g.len.at == h.len.at && g.len.kind.den()
            == h.len.kind.den() && g.starts == h.starts && g.starts_at == h.starts_at,
{
    reveal(counts_cached_positions);
    reveal(page_exact);
    reveal(reads_from);
    reveal(guards_from);
    lemma_page_guard_words(f.k, f.first, 1);
    lemma_page_guard_words(f.k, f.first, -1);
    lemma_old_guard_counts(h);
    if let PositionsOf::Old(g) = f.n {
        let i = choose|i: int|
            0 <= i < a->Stores_view.guards.len() && a->Stores_view.guards[i] == old_guard(h);
        assert(a->Stores_view.guards[i] == count_guard(f.n));
        lemma_read_names(h, g);
        reveal(bounds_plain);
        lemma_one_reqs(a, h.len, g.len);
    }
}

/// Two counts on one coordinate have one parameter for the number of requests.
proof fn lemma_one_reqs(a: MemAssert, g: RowGuard, h: RowGuard)
    requires
        a matches MemAssert::Stores { view, .. } && g.row < view.bounds.len()
            && view.bounds[g.row as int] == batched_request_bound(g.reqs)
            && view.bounds[h.row as int] == batched_request_bound(h.reqs),
        g.row == h.row,
    ensures
        g.reqs == h.reqs,
{
    assert(batched_request_bound(g.reqs).terms[0] == (1int, Var::Param(ParamId(g.reqs as nat))));
    assert(batched_request_bound(h.reqs).terms[0] == (1int, Var::Param(ParamId(h.reqs as nat))));
}

/// If the checked tables say that pages are freed, the fact's box covers at least as many positions
/// as they allow a request (`most`). The box is counted in rows, and each stands for
/// `positions_covered` positions. Tables without a window require nothing.
// verus-lint: allow(no-new-open-spec): what verified startup says of each fact, at one fact
pub open spec fn box_fits(f: PageFact, j: JudgedTables) -> bool {
    j.cells.window matches Some(x) ==> x.most <= positions_covered(f.n) * f.most
}

/// **What the checked tables say of a batched request, in the words of fact `f`**: how many pages
/// have been freed, that its row of the block table has an entry for each page after them, and that
/// the request is no longer than the fact's box. `on.0`: the tables that the fact reads, with the
/// batch and the pages of `on.1`, the tables of the fact's own store.
proof fn lemma_row_words(
    m: Mem,
    args: Args,
    f: PageFact,
    on: (JudgedTables, JudgedTables),
    at: (u64, Option<ReleasedPageCounts>, int),
)
    requires
        judged(m, args, on.1, at.0) && on.1.batch == on.0.batch && pages_at(
            m,
            args,
            f.k,
            positions_covered(f.n),
            on.0,
        ) && page_exact(f) && 1 <= positions_covered(f.n),
        first_page_table_matches(at.1, first_of_cells(on.1.cells), on.1.cells.kind) && one_first(
            at.1,
            f.first,
        ) && box_fits(f, on.1),
        0 <= at.2 < on.0.batch.requests@.len(),
        on.1.pages == on.0.pages,
    ensures
        ({
            let (s, n, first) = (
                at.2,
                on.0.batch.requests@[at.2].old + on.0.batch.requests@[at.2].count,
                first_listed_page(on.0, at.2),
            );
            &&& first_page(m, args, f.first, s) == Some(first) && 0 <= first
            &&& n <= page_places(f) * (first + f.k.width) && n <= closing_place(
                positions_covered(f.n),
                f.most,
            )
        }),
{
    let s = at.2;
    lemma_first_read(m, args, at.1, on.1, at.0, s);
    lemma_first_alike(m, args, at.1, f.first, s);
    lemma_row_fits(m, args, on.1, at.0, s);
    reveal(pages_at);
    reveal(page_exact);
    let (first, len) = (first_listed_page(on.0, s), on.0.pages.units@[s].len() as int);
    assert(0 <= first && len <= f.k.width);
    let (c, k) = (page_places(f), positions_covered(f.n));
    vstd::arithmetic::mul::lemma_mul_inequality(first + len, first + f.k.width, c);
    vstd::arithmetic::mul::lemma_mul_is_commutative(c, first + len);
    vstd::arithmetic::mul::lemma_mul_is_commutative(c, first + f.k.width);
    // The box is as long as the longest request, or as a row of the block table.
    if f.first is None {
        vstd::arithmetic::mul::lemma_mul_is_associative(k, f.k.rows as int, f.k.width as int);
    }
}

/// **The words that an entry fact reads are the older positions of the record's batched requests.**
proof fn lemma_entry_words_match(
    step_graph: StepGraph,
    st: PlanInvocation,
    p: PagedInvocation,
    w: PagedRun,
    a: MemAssert,
    f: PageFact,
)
    requires
        is_page_fact(f, a, false),
        record_batched_requests(step_graph, st, p, w) && entry_judged(st, a, p.tables) && box_fits(
            f,
            p.tables,
        ),
        st.args.base.contains_key(f.c.layout.pool),
    ensures
        record_words_match(
            FactWords { f, m: invocation_entry(st), args: st.args, upto: older(p) },
            p,
        ),
        p.tables.cells.cells == page_places(f),
{
    hide(eval_affine);
    let (j, m, x) = (
        p.tables,
        invocation_entry(st),
        FactWords { f, m: invocation_entry(st), args: st.args, upto: older(p) },
    );
    reveal(entry_judged);
    let t = choose|t: (ReadGuard, PageKey, Option<ReleasedPageCounts>)| #[trigger]
        entry_tables(m, st.args, a, j, t);
    lemma_entry_count(a, f, t.0, t.2);
    lemma_first_is(a, t.1, t.2, f, false);
    let g = f.n->Old_0;
    assert(pages_at(m, st.args, f.k, positions_covered(f.n), j)) by {
        reveal(fact_found);
    }
    assert(p.tables.cells.cells == page_places(f)) by {
        reveal(pages_at);
    }
    assert(1 <= positions_covered(f.n)) by {
        reveal(counts_cached_positions);
    }
    assert(p.taken.requests.len() == j.batch.requests@.len()) by {
        reveal(record_batched_requests);
    }
    assert forall|s: int|
        0 <= s < p.taken.requests.len() implies #[trigger] batched_request_words_match(x, p, s) by {
        let b = j.batch.requests@[s];
        assert(p.taken.requests[s].old == b.old && p.taken.requests[s].chain.len() == b.old
            + b.count) by {
            reveal(record_batched_requests);
        }
        lemma_length_read(m, st.args, request_page_point(s, 0), g.len, j);
        lemma_start_read(m, st.args, request_page_point(s, 0), g, j);
        lemma_rows_added(j.batch, s);
        lemma_row_words(m, st.args, f, (j, j), (t.0.len.reqs, t.2, s));
        assert forall|q: int|
            0 <= q && page_places(f) * (first_listed_page(j, s) + q)
                < p.taken.requests[s].chain.len() implies #[trigger] page_of(m, st.args, f.k, s, q)
            == Some(judged_page(j, s, first_listed_page(j, s) + q)) by {
            lemma_listed_page_matches(m, st.args, f, j, s, q);
        }
        reveal(batched_request_words_match);
    }
    assert(st.args.ints.contains_key(ParamId(g.len.reqs as nat)) && st.args.ints[ParamId(
        g.len.reqs as nat,
    )] == j.batch.requests@.len()) by {
        reveal(judged);
    }
    reveal(record_words_match);
}

/// An exit fact has one count: the one in its page fact is the one that names the lengths.
proof fn lemma_exit_count(e: MemAssert, g: PageFact, h: RowGuard)
    requires
        is_page_fact(g, e, true),
        e matches MemAssert::Stores { view, .. } && view.guards.contains(length_guard(h)) && h.row
            < view.bounds.len() && view.bounds[h.row as int] == batched_request_bound(h.reqs),
    ensures
        g.n matches PositionsOf::All(c) && c.row == 2 && c.reqs == h.reqs && c.buffer == h.buffer
            && c.at == h.at && c.kind.den() == h.kind.den(),
{
    let c = g.n->All_0;
    reveal(counts_cached_positions);
    reveal(page_exact);
    lemma_page_guard_words(g.k, g.first, 1);
    lemma_page_guard_words(g.k, g.first, -1);
    lemma_length_guard_counts(h);
    let i = choose|i: int|
        0 <= i < e->Stores_view.guards.len() && e->Stores_view.guards[i] == length_guard(h);
    assert(e->Stores_view.guards[i] == count_guard(g.n));
    lemma_guard_names(h, c);
    reveal(bounds_plain);
    lemma_one_reqs(e, h, c);
}

/// **The words that an exit fact reads are all positions of the record's batched requests.**
/// `ae.0`: the entry fact of a later record about the value.
proof fn lemma_exit_words_match(
    step_graph: StepGraph,
    st: PlanInvocation,
    p: PagedInvocation,
    w: PagedRun,
    ae: (MemAssert, MemAssert),
    g: PageFact,
)
    requires
        is_page_fact(g, ae.1, true),
        record_batched_requests(step_graph, st, p, w) && exit_judged(st, ae.0, ae.1, p.tables)
            && box_fits(g, p.tables),
        st.args.base.contains_key(g.c.layout.pool) && p.tables.cells.cells == page_places(g),
    ensures
        record_words_match(
            FactWords { f: g, m: invocation_exit(st), args: st.args, upto: every(p) },
            p,
        ),
{
    let (e, j, m) = (ae.1, p.tables, invocation_exit(st));
    let x = FactWords { f: g, m, args: st.args, upto: every(p) };
    reveal(exit_judged);
    let t = choose|t: (RowGuard, PageKey, Option<ReleasedPageCounts>, JudgedTables)| #[trigger]
        exit_counts(st, e, j, t);
    reveal(exit_counts);
    let there = t.3;
    lemma_exit_count(e, g, t.0);
    lemma_first_is(e, t.1, t.2, g, true);
    let c = g.n->All_0;
    assert(pages_at(m, st.args, g.k, positions_covered(g.n), j)) by {
        reveal(fact_found);
    }
    assert(1 <= positions_covered(g.n)) by {
        reveal(counts_cached_positions);
    }
    assert(judged(m, st.args, there, c.reqs) && lens_judged(c, there.cells) && there.batch
        == j.batch);
    assert(p.taken.requests.len() == j.batch.requests@.len()) by {
        reveal(record_batched_requests);
    }
    assert forall|s: int|
        0 <= s < p.taken.requests.len() implies #[trigger] batched_request_words_match(x, p, s) by {
        let b = j.batch.requests@[s];
        assert(p.taken.requests[s].old == b.old && p.taken.requests[s].chain.len() == b.old
            + b.count) by {
            reveal(record_batched_requests);
        }
        lemma_length_read(m, st.args, request_page_point(s, 0), c, there);
        lemma_row_words(m, st.args, g, (j, there), (t.0.reqs, t.2, s));
        assert forall|q: int|
            0 <= q && page_places(g) * (first_listed_page(j, s) + q)
                < p.taken.requests[s].chain.len() implies #[trigger] page_of(m, st.args, g.k, s, q)
            == Some(judged_page(j, s, first_listed_page(j, s) + q)) by {
            lemma_listed_page_matches(m, st.args, g, j, s, q);
        }
        reveal(batched_request_words_match);
    }
    assert(st.args.ints.contains_key(ParamId(c.reqs as nat)) && st.args.ints[ParamId(c.reqs as nat)]
        == j.batch.requests@.len()) by {
        reveal(judged);
    }
    reveal(record_words_match);
}

// ---------------------------------------------------------------- One record
/// **No cell of an older step is overwritten**: where a batched request of `t` has an older step in
/// store `g`, none has a new one. The session knows it of each record, since the cells of new steps
/// were empty when the record was linked (`origins::lemma_new_cell_apart`).
#[verifier::opaque]
pub open spec fn older_left_alone(t: InvocationCellUse, g: int) -> bool {
    forall|s: int, x: int, c: StoreCell|
        0 <= s < t.requests.len() && 0 <= x < t.requests[s].old && c.store == g
            && #[trigger] t.lies(s, x, c) ==> !t.writes(c)
}

/// **What the lists need besides `paged_ready`**, about a value of record `at.0`'s entry whose
/// facts have the numbers `f`: `earlier_store`, and that the box of the record's own entry fact
/// covers what its requests may have (`box_fits`).
#[verifier::opaque]
pub open spec fn store_ready(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    at: (int, int),
    f: PageFacts,
) -> bool {
    earlier_store(dx, r, w, at.0, f) && box_fits(f.entry, w.records[at.0].tables)
}

/// What is needed of the records before record `k`, and of record `k` the address of the pool. The
/// boxes of the earlier records' exit facts cover what their requests may have, and no earlier
/// record overwrote an older step that its exit fact still names.
#[verifier::opaque]
pub open spec fn earlier_store(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    k: int,
    f: PageFacts,
) -> bool {
    &&& r.invocations[k].args.base.contains_key(f.entry.c.layout.pool)
    &&& forall|n: int|
        0 <= n < k && #[trigger] has_tables(dx, r, w, n) && w.records[n].taken.leaves ==> (
        f.exits[r.invocations[n].plan as int] matches Some(g) ==> box_fits(g, w.records[n].tables))
    &&& forall|n: int|
        0 <= n < k ==> older_left_alone(
            (#[trigger] w.records[n]).taken,
            w.store,
        )
    // A record whose plan states by number which page it leaves restored that page.
    &&& forall|n: int|
        0 <= n < k ==> ((f.restores)((#[trigger] r.invocations[n]).plan as int) matches Some(b)
            ==> exists|p: int| #[trigger]
            page_came(
                record_header(r.invocations[n]),
                pages_unit(w, f.entry.c),
                b,
                w.records[n].taken,
                p,
            ))
}

/// A position that a batched request has at the record's end is in its cell then: an older step was
/// read and not overwritten, and a new one was left by the record.
proof fn lemma_counted_stands(
    t: InvocationCellUse,
    g: int,
    k: int,
    upto: spec_fn(int) -> int,
    spoils: OverwriteRule,
    z: CellStep,
)
    requires
        t.leaves && older_left_alone(t, g) && z.0.store == g && 1 <= k,
        counted_pair(t, upto, full_pair(k, z)),
        forall|s: int|
            0 <= s < t.requests.len() ==> #[trigger] upto(s) <= t.requests[s].chain.len(),
        forall|b: StoreCell| #[trigger] spoils(b, z.0) ==> b == z.0,
    ensures
        pair_valid_at_end(page_record(t, g, k), spoils, z),
{
    let (rec, y) = (page_record(t, g, k), full_pair(k, z));
    lemma_record_pair(t, g, k, z);
    lemma_spoils_rows(t, g, k, spoils, z.0);
    reveal(counted_pair);
    let (s, i) = choose|s: int, i: int|
        0 <= s < t.requests.len() && 0 <= i < upto(s) && #[trigger] at_pair(t, s, i, y);
    assert(upto(s) <= t.requests[s].chain.len());
    reveal(pair_valid_at_end);
    if i < t.requests[s].old {
        assert(old_pair(t, y)) by {
            reveal(old_pair);
        }
        assert(!t.writes(y.0)) by {
            reveal(older_left_alone);
            assert(t.lies(s, i, y.0));
        }
    } else {
        assert(new_pair(t, y)) by {
            reveal(new_pair);
            assert(t.is_new_step(s, i));
        }
    }
}

/// All premises about one entry fact, whose facts have the numbers `f`.
// verus-lint: allow(no-new-open-spec): six named premises
pub open spec fn store_parts(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    at: (int, int),
    f: PageFacts,
    held: CellContents,
) -> bool {
    let q = r.invocations[at.0].plan as int;
    let a = dx.plans@[q].entry@[at.1];
    &&& paged_ready(dx, r, w, at, f.entry.c, held) && store_ready(dx, r, w, at, f) && kept_placed(
        dx,
    )
    &&& paged(a) && page_kept(dx, q, a, f.entry.c) && facts_are(dx, a, f.entry.c, f)
}

/// **What the records before record `k` give of a paged value** that entry fact `of.1` of plan
/// `of.0` reads. That plan need not be the record's own.
#[verifier::opaque]
pub open spec fn earlier_parts(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    k: int,
    of: (int, int),
    f: PageFacts,
    held: CellContents,
) -> bool {
    let a = dx.plans@[of.0].entry@[of.1];
    &&& 0 <= of.0 < dx.plans@.len() && 0 <= of.1 < dx.plans@[of.0].entry@.len()
    &&& earlier_ready(dx, r, w, k, a.den(), f.entry.c, held) && earlier_store(dx, r, w, k, f)
        && kept_placed(dx)
    &&& paged(a) && page_kept(dx, of.0, a, f.entry.c) && facts_are(dx, a, f.entry.c, f)
}

/// `earlier_parts` for the record's own fact.
proof fn lemma_parts_earlier(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    at: (int, int),
    f: PageFacts,
    held: CellContents,
)
    requires
        store_parts(dx, r, w, at, f, held),
    ensures
        earlier_parts(dx, r, w, at.0, (r.invocations[at.0].plan as int, at.1), f, held),
{
    reveal(paged_ready);
    reveal(earlier_ready);
    reveal(store_ready);
    reveal(earlier_store);
    reveal(PlanData::den);
    reveal(earlier_parts);
}

/// What `facts_are` says of the entry fact itself.
pub proof fn lemma_entry_fact(dx: DeploymentData, a: AssertData, f: PageFacts)
    requires
        facts_are(dx, a, f.entry.c, f),
    ensures
        is_page_fact(f.entry, a.den(), false),
        stores_cached_positions(a.den(), f.entry.c) && f.entry.c.rows_per_page > 0
            && f.entry.c.rows_per_page == f.entry.k.rows,
        f.entry.c.places == positions_covered(f.entry.n) && 1 <= f.entry.c.places,
{
    reveal(facts_are);
    lemma_cache_places(a.den(), f.entry.c, positions_covered(f.entry.n));
    lemma_fact_cached_positions(f.entry);
}

/// If plan `p` states the value at its exit and not by number, it has an exit fact with the numbers
/// `f.exits[p]` about it.
proof fn lemma_exit_fact(dx: DeploymentData, a: AssertData, f: PageFacts, p: int, y0: int) -> (y:
    int)
    requires
        facts_are(dx, a, f.entry.c, f),
        0 <= p < dx.plans@.len() && (f.restores)(p) is None && 0 <= y0 < dx.plans@[p].exit@.len()
            && same_cells(a.den(), dx.plans@[p].exit@[y0].den()),
    ensures
        0 <= y < dx.plans@[p].exit@.len() && same_cells(a.den(), dx.plans@[p].exit@[y].den()),
        f.exits[p] matches Some(g) && is_page_fact(g, dx.plans@[p].exit@[y].den(), true) && g.c
            == f.entry.c,
{
    let c = f.entry.c;
    lemma_entry_fact(dx, a, f);
    lemma_paged_cell(a.den(), c);
    assert(about(dx, p, y0, a, c));
    lemma_exit_of(dx, p, a, c, f);
    reveal(exit_is);
    let g = f.exits[p]->Some_0;
    choose|y: int| #[trigger]
        about(dx, p, y, a, c) && same_cells(a.den(), dx.plans@[p].exit@[y].den()) && is_page_fact(
            g,
            dx.plans@[p].exit@[y].den(),
            true,
        )
}

/// Who reads the value: the record, the paged entry fact about the value, its numbers, and what the
/// cells hold before the record.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs make it"))]
ghost struct Reader {
    /// The record.
    k: int,
    /// The plan that reads the value from its pages, and its entry fact.
    of: (int, int),
    /// The numbers of the value's facts.
    f: PageFacts,
    /// What the cells hold.
    held: CellContents,
}

/// Every record up to `k` has the pool at the same address as record `k`.
proof fn lemma_pool_placed(dx: DeploymentData, r: Run, w: PagedRun, at: Reader, n: int)
    requires
        earlier_parts(dx, r, w, at.k, at.of, at.f, at.held),
        0 <= n <= at.k,
    ensures
        ({
            let (b, b0, b1) = (
                at.f.entry.c.layout.pool,
                r.invocations[n].args.base,
                r.invocations[at.k].args.base,
            );
            b0.contains_key(b) && b1.contains_key(b) && b0[b] == b1[b]
        }),
{
    let Reader { k, of, f, held } = at;
    let c = f.entry.c;
    reveal(earlier_parts);
    reveal(earlier_store);
    reveal(earlier_ready);
    let a1 = dx.plans@[of.0].entry@[of.1].den();
    lemma_paged_cell(a1, c);
    let cs = a1->Stores_view.cells;
    assert(one_place(cs, r.invocations[n].args, r.invocations[k].args));
    reveal(one_place);
    assert(cs[0].buffer == c.layout.pool);
}

/// **Record `k` reads exactly the pairs that its plan's entry fact states.**
proof fn lemma_reads_given(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    at: (int, int),
    f: PageFacts,
    held: CellContents,
)
    requires
        store_parts(dx, r, w, at, f, held),
    ensures
        reads_match_entry_fact(
            page_store(dx, w, f),
            r.invocations[at.0],
            page_record(w.records[at.0].taken, w.store, positions_covered(f.entry.n)),
        ),
{
    let (st, p) = (r.invocations[at.0], w.records[at.0]);
    let q = st.plan as int;
    let a = dx.plans@[q].entry@[at.1];
    let v = page_store(dx, w, f);
    lemma_entry_fact(dx, a, f);
    assert(0 <= at.0 < w.records.len()) by {
        reveal(paged_ready);
        reveal(earlier_ready);
    }
    lemma_parts_earlier(dx, r, w, at, f, held);
    lemma_pool_placed(dx, r, w, Reader { k: at.0, of: (q, at.1), f, held }, at.0);
    assert(q < dx.plans@.len() && 0 <= at.1 < dx.plans@[q].entry@.len() && record_batched_requests(
        r.step_graph,
        st,
        p,
        w,
    ) && entry_judged(st, a.den(), p.tables)) by {
        reveal(paged_ready);
        reveal(earlier_ready);
        reveal(PlanData::den);
    }
    assert(box_fits(f.entry, p.tables)) by {
        reveal(store_ready);
    }
    lemma_entry_words_match(r.step_graph, st, p, w, a.den(), f.entry);
    let x = FactWords { f: f.entry, m: invocation_entry(st), args: st.args, upto: older(p) };
    lemma_list_rows(InvocationInStore { step_graph: r.step_graph, st, p, w, x, v });
    assert(v.kind.starts == place_of(f.entry) && v.kind.reads == pairs_of(f.entry));
    let k = positions_covered(f.entry.n);
    let rec = page_record(p.taken, w.store, k);
    let l = (v.kind.reads)(invocation_entry(st), st.args);
    assert forall|y: CellStep| y.0.store == v.store implies #[trigger] rec.reads(y) == listed(
        v,
        st.names,
        l,
        y,
    ) by {
        let z = full_pair(k, y);
        lemma_record_pair(p.taken, w.store, k, y);
        assert(listed(v, st.names, l, y) == counted_pair(p.taken, x.upto, z));
        assert(old_pair(p.taken, z) == counted_pair(p.taken, x.upto, z)) by {
            reveal(old_pair);
            reveal(counted_pair);
            if old_pair(p.taken, z) {
                let (s, i) = choose|s: int, i: int|
                    0 <= s < p.taken.requests.len() && 0 <= i < p.taken.requests[s].old
                        && #[trigger] at_pair(p.taken, s, i, z);
                assert(i < (x.upto)(s));
            }
            if counted_pair(p.taken, x.upto, z) {
                let (s, i) = choose|s: int, i: int|
                    0 <= s < p.taken.requests.len() && 0 <= i < (x.upto)(s) && #[trigger] at_pair(
                        p.taken,
                        s,
                        i,
                        z,
                    );
                assert(i < p.taken.requests[s].old);
            }
        }
    }
    reveal(reads_match_entry_fact);
}

/// If a plan states a page of a value by number, the value has a row for each position.
pub(super) proof fn lemma_says_places(
    dx: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    k: CopyAt,
)
    requires
        says_page(dx, p, a, c, k),
    ensures
        c.places == 1,
{
    reveal(says_page);
    let y = choose|y: int| #[trigger] about(dx, p, y, a, c);
    assert(device_page_form(dx.plans@[p].exit@[y].den(), c, k));
    reveal(device_page_form);
}

/// **An earlier record that restored a page leaves what its plan states by the record's numbers**:
/// the steps of that page.
proof fn lemma_back_leaves(dx: DeploymentData, r: Run, w: PagedRun, at: Reader, n: int)
    requires
        earlier_parts(dx, r, w, at.k, at.of, at.f, at.held),
        0 <= n < at.k && (at.f.restores)(r.invocations[n].plan as int) is Some,
    ensures
        leaves_are(
            page_store(dx, w, at.f),
            r.invocations[n],
            page_record(w.records[n].taken, w.store, positions_covered(at.f.entry.n)),
            page_history(w, at.k, positions_covered(at.f.entry.n)).overwrite_rule,
        ),
{
    let Reader { k, of, f, held } = at;
    let (st, v, t) = (r.invocations[n], page_store(dx, w, f), w.records[n].taken);
    let b = (f.restores)(st.plan as int)->Some_0;
    lemma_pool_placed(dx, r, w, at, n);
    assert(earlier_store(dx, r, w, k, f)) by {
        reveal(earlier_parts);
    }
    assert(unit_store(v) == pages_unit(w, f.entry.c));
    reveal(earlier_store);
    let p = choose|p: int| #[trigger]
        page_came(record_header(st), pages_unit(w, f.entry.c), b, t, p);
    lemma_page_restored(record_header(st), unit_store(v), b, t, p);
    // A page that is restored by its record's numbers has a row for each position.
    let a = dx.plans@[of.0].entry@[of.1];
    assert(facts_are(dx, a, f.entry.c, f) && st.plan < dx.plans@.len()) by {
        reveal(earlier_parts);
        reveal(earlier_ready);
    }
    lemma_entry_fact(dx, a, f);
    lemma_exit_of(dx, st.plan as int, a, f.entry.c, f);
    lemma_says_places(dx, st.plan as int, a, f.entry.c, b);
    lemma_restore_leaves(
        v,
        st,
        b,
        page_record(t, w.store, 1),
        page_history(w, k, positions_covered(f.entry.n)).overwrite_rule,
    );
}

/// **An earlier record that serves requests leaves only pairs that its plan's exit fact states, and
/// each pair of the fact is in its cell at the record's end.** Its plan reads pages, so it has an
/// exit fact about the value.
proof fn lemma_rows_leave(dx: DeploymentData, r: Run, w: PagedRun, at: Reader, n: int)
    requires
        earlier_parts(dx, r, w, at.k, at.of, at.f, at.held),
        0 <= n < at.k && has_new(w.records[n].taken, w.store) && (at.f.restores)(
            r.invocations[n].plan as int,
        ) is None,
    ensures
        leaves_are(
            page_store(dx, w, at.f),
            r.invocations[n],
            page_record(w.records[n].taken, w.store, positions_covered(at.f.entry.n)),
            page_history(w, at.k, positions_covered(at.f.entry.n)).overwrite_rule,
        ),
{
    let Reader { k, of, f, held } = at;
    let (st, p, d) = (r.invocations[n], w.records[n], dx.den());
    let pl = st.plan as int;
    let a = dx.plans@[of.0].entry@[of.1];
    let v = page_store(dx, w, f);
    lemma_pool_placed(dx, r, w, at, n);
    assert(w.records[n].taken.requests.len() > 0 && p.taken.leaves) by {
        reveal(has_new);
    }
    assert(facts_are(dx, a, f.entry.c, f) && kept_placed(dx) && paged(a) && pl < dx.plans@.len())
        by {
        reveal(earlier_parts);
        reveal(earlier_ready);
    }
    lemma_exit_of(dx, pl, a, f.entry.c, f);
    let places = positions_covered(f.entry.n);
    assert(has_tables(dx, r, w, n) && record_batched_requests(r.step_graph, st, p, w)
        && p.tables.cells.cells == f.entry.c.places * f.entry.c.rows_per_page) by {
        reveal(earlier_parts);
        reveal(earlier_ready);
    }
    assert(0 <= of.0 < dx.plans@.len() && 0 <= of.1 < dx.plans@[of.0].entry@.len()) by {
        reveal(earlier_parts);
    }
    lemma_entry_fact(dx, a, f);
    let y0 = lemma_states(dx, r, of, n);
    assert(y0 < dx.plans@[pl].exit@.len() && same_cells(a.den(), dx.plans@[pl].exit@[y0].den()))
        by {
        reveal(PlanData::den);
    }
    let y = lemma_exit_fact(dx, a, f, pl, y0);
    let g = f.exits[pl]->Some_0;
    let e = dx.plans@[pl].exit@[y].den();
    assert(exit_of(d, r, n)[y] == e && y < exit_of(d, r, n).len()) by {
        reveal(PlanData::den);
    }
    assert(exit_judged(st, a.den(), e, p.tables)) by {
        reveal(earlier_parts);
        reveal(earlier_ready);
        assert(same_cells(a.den(), exit_of(d, r, n)[y]));
    }
    assert(box_fits(g, p.tables)) by {
        reveal(earlier_parts);
        reveal(earlier_store);
        assert(has_tables(dx, r, w, n));
    }
    lemma_fact_cached_positions(g);
    // One cache has one number of cells for each row, in every record.
    lemma_cache_places(e, g.c, positions_covered(g.n));
    assert(p.tables.cells.cells == page_places(g));
    lemma_exit_words_match(r.step_graph, st, p, w, (a.den(), e), g);
    let x = FactWords { f: g, m: invocation_exit(st), args: st.args, upto: every(p) };
    lemma_list_rows(InvocationInStore { step_graph: r.step_graph, st, p, w, x, v });
    assert((v.kind.ends)(pl) == place_of(g) && (v.kind.leaves)(pl) == pairs_of(g));
    let rec = page_record(p.taken, w.store, places);
    let l = (v.kind.leaves)(pl)(invocation_exit(st), st.args);
    assert forall|z: CellStep| z.0.store == v.store && #[trigger] rec.leaves(z) implies listed(
        v,
        st.names,
        l,
        z,
    ) by {
        let y = full_pair(places, z);
        lemma_record_pair(p.taken, w.store, places, z);
        reveal(new_pair);
        reveal(counted_pair);
        let (s, i) = choose|s: int, i: int|
            p.taken.is_new_step(s, i) && #[trigger] at_pair(p.taken, s, i, y);
        assert(0 <= i < (x.upto)(s));
        assert(counted_pair(p.taken, x.upto, y));
        assert(listed(v, st.names, l, z) == counted_pair(p.taken, x.upto, y));
    }
    let spoils = page_history(w, k, places).overwrite_rule;
    assert(older_left_alone(p.taken, w.store)) by {
        reveal(earlier_parts);
        reveal(earlier_store);
        assert(w.records[n].taken == p.taken);
    }
    assert forall|z: CellStep| #[trigger] listed(v, st.names, l, z) implies pair_valid_at_end(
        rec,
        spoils,
        z,
    ) by {
        assert(z.0.store == w.store) by {
            reveal(listed);
        }
        assert(counted_pair(p.taken, x.upto, full_pair(places, z)));
        lemma_counted_stands(p.taken, w.store, places, x.upto, spoils, z);
    }
    reveal(leaves_are);
}

/// **What an earlier record leaves in the pages, its plan states at its exit**, by an exit fact
/// about its batched requests or by number.
proof fn lemma_leaves_given(dx: DeploymentData, r: Run, w: PagedRun, at: Reader, n: int)
    requires
        earlier_parts(dx, r, w, at.k, at.of, at.f, at.held),
        0 <= n < at.k && leaves_some(
            page_store(dx, w, at.f),
            page_record(w.records[n].taken, w.store, positions_covered(at.f.entry.n)),
        ),
    ensures
        leaves_are(
            page_store(dx, w, at.f),
            r.invocations[n],
            page_record(w.records[n].taken, w.store, positions_covered(at.f.entry.n)),
            page_history(w, at.k, positions_covered(at.f.entry.n)).overwrite_rule,
        ),
{
    let Reader { k, of, f, held } = at;
    let (places, t) = (positions_covered(f.entry.n), w.records[n].taken);
    let rec = page_record(t, w.store, places);
    if (f.restores)(r.invocations[n].plan as int) is Some {
        lemma_back_leaves(dx, r, w, at, n);
    } else {
        // A record that leaves something in this store has a new step there.
        assert(has_new(t, w.store)) by {
            reveal(leaves_some);
            reveal(new_pair);
            reveal(has_new);
            let p = choose|p: CellStep| #[trigger] rec.leaves(p) && p.0.store == w.store;
            lemma_record_pair(t, w.store, places, p);
            assert(new_pair(t, full_pair(places, p)));
            let z = full_pair(places, p);
            let (s, x) = choose|s: int, x: int|
                t.is_new_step(s, x) && #[trigger] at_pair(t, s, x, z);
            assert(t.lies(s, x, z.0) && z.0.store == w.store);
        }
        lemma_rows_leave(dx, r, w, at, n);
    }
}

/// **An earlier record stores into no cell except those of its new steps.**
proof fn lemma_others_given(dx: DeploymentData, r: Run, w: PagedRun, at: Reader, n: int)
    requires
        earlier_parts(dx, r, w, at.k, at.of, at.f, at.held),
        0 <= n < at.k,
    ensures
        record_spares_other_cells(
            r,
            n,
            page_record(w.records[n].taken, w.store, positions_covered(at.f.entry.n)),
            page_history(w, at.k, positions_covered(at.f.entry.n)).overwrite_rule,
            places_of(page_store(dx, w, at.f), r.invocations[at.k].args),
        ),
{
    let Reader { k, of, f, held } = at;
    let (args, p) = (r.invocations[k].args, w.records[n]);
    let (a, c) = (dx.plans@[of.0].entry@[of.1], f.entry.c);
    let each = positions_covered(f.entry.n);
    let (v, rec, spoils) = (
        page_store(dx, w, f),
        page_record(p.taken, w.store, each),
        page_history(w, k, each).overwrite_rule,
    );
    let places = places_of(v, args);
    assert(facts_are(dx, a, c, f)) by {
        reveal(earlier_parts);
        reveal(earlier_ready);
    }
    lemma_entry_fact(dx, a, f);
    lemma_pool_placed(dx, r, w, at, n);
    assert(cells_left(r, n, c, p.taken, w)) by {
        reveal(earlier_parts);
        reveal(earlier_ready);
    }
    assert forall|cell: StoreCell| #[trigger]
        (places.has)(cell) && !cell_overwritten(rec, spoils, cell) implies protected(
        r,
        n - 1,
        n + 1,
        (places.bytes)(cell),
    ) by {
        let u = number_of(v, cell);
        lemma_cell(v, cell);
        lemma_spoils_rows(p.taken, w.store, each, spoils, cell);
        assert(!p.taken.writes(full_cell(c.places, cell)));
        assert(record_misses(r, n, cached_position_bytes(r.invocations[n].args, c, u))) by {
            reveal(cells_left);
        }
        assert(cached_position_bytes(r.invocations[n].args, c, u) == (places.bytes)(cell));
        reveal(record_misses);
        let fp = (places.bytes)(cell);
        assert forall|k2: int, e: int, i: int|
            #![trigger r.invocations[k2].units[e].events[i]]
            n - 1 < k2 < n + 1 && 0 <= e < r.invocations[k2].units.len() && 0 <= i
                < r.invocations[k2].units[e].events.len() implies r.invocations[k2].units[e].events[i].stores.disjoint(
        fp) by {
            assert(k2 == n);
        }
    }
    reveal(record_spares_other_cells);
}

// ---------------------------------------------------------------- The store, and the source of a
// paged fact
/// **The session gives what the join requires of a page store.**
pub proof fn lemma_page_store(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    at: (int, int),
    f: PageFacts,
    held: CellContents,
)
    requires
        store_parts(dx, r, w, at, f, held),
    ensures
        store_given(
            r,
            page_history(w, at.0, positions_covered(f.entry.n)),
            page_store(dx, w, f),
            at.0,
        ),
{
    let places = positions_covered(f.entry.n);
    let (k, h, h1) = (at.0, page_history(w, at.0, places), page_history(w, at.0, 1));
    let q = r.invocations[k].plan as int;
    let a = dx.plans@[q].entry@[at.1];
    let v = page_store(dx, w, f);
    lemma_entry_fact(dx, a, f);
    assert(0 <= k < r.invocations.len() && k < w.records.len() && origins_ok(
        taken_upto(w.records, k),
        k,
        held,
    ) && older_steps_held(held, w.records[k].taken, w.store)) by {
        reveal(paged_ready);
        reveal(earlier_ready);
    }
    assert forall|n: int| 0 <= n <= k implies lists_pages(
        #[trigger] h1.records[n],
        w.records[n].taken,
        only(w.store),
    ) by {
        lemma_record_lists(w.records[n].taken, w.store);
    }
    assert forall|p: CellStep| #[trigger] h1.records[k].reads(p) implies only(w.store)(
        p.0.store,
    ) by {
        lemma_record_pair(w.records[k].taken, w.store, 1, p);
    }
    lemma_pages_found(h1, k, taken_upto(w.records, k), w.records[k].taken, only(w.store), held);
    lemma_rows_found(w, k, places);
    lemma_reads_given(dx, r, w, at, f, held);
    lemma_parts_earlier(dx, r, w, at, f, held);
    assert forall|n: int| 0 <= n <= k implies store_placed(
        v,
        #[trigger] r.invocations[n],
        r.invocations[k].args,
    ) by {
        lemma_pool_placed(dx, r, w, Reader { k, of: (q, at.1), f, held }, n);
        reveal(store_placed);
    }
    assert forall|n: int| 0 <= n < k implies record_spares_other_cells(
        r,
        n,
        #[trigger] h.records[n],
        h.overwrite_rule,
        places_of(v, r.invocations[k].args),
    ) by {
        lemma_others_given(dx, r, w, Reader { k, of: (q, at.1), f, held }, n);
    }
    assert forall|n: int|
        0 <= n < k && !h.gone.contains(n) && leaves_some(v, h.records[n]) implies leaves_are(
        v,
        #[trigger] r.invocations[n],
        h.records[n],
        h.overwrite_rule,
    ) by {
        lemma_leaves_given(dx, r, w, Reader { k, of: (q, at.1), f, held }, n);
    }
    reveal(store_given);
}

/// At point `pt` fact `a` names a step that a batched request of `t` had before the record.
#[verifier::opaque]
pub open spec fn names_older(
    st: PlanInvocation,
    t: InvocationCellUse,
    a: MemAssert,
    pt: Point,
) -> bool {
    key_at(a, CellPoint { m: invocation_entry(st), args: st.args, pt }) matches Some(k)
        && st.names.contains_key(k) && exists|s: int, i: int|
        0 <= s < t.requests.len() && 0 <= i < t.requests[s].old && #[trigger] t.requests[s].chain[i]
            == st.names[k]
}

/// **An entry fact about a value in a page pool names older steps alone**: at each point of its box
/// its guards have values, and where they hold the step is one that the request had before the
/// record.
pub proof fn lemma_points_older(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    at: (int, int),
    f: PageFacts,
    held: CellContents,
)
    requires
        store_parts(dx, r, w, at, f, held),
    ensures
        ({
            let st = r.invocations[at.0];
            let a = dx.plans@[st.plan as int].entry@[at.1].den();
            a matches MemAssert::Stores { view, .. } && forall|pt: Point| #[trigger]
                in_box(st.args, pt, view.rank, view.bounds) ==> guards_defined(
                    invocation_entry(st),
                    st.args,
                    pt,
                    view.guards,
                ) && (guards_hold(invocation_entry(st), st.args, pt, view.guards) ==> names_older(
                    st,
                    w.records[at.0].taken,
                    a,
                    pt,
                ))
        }),
{
    let st = r.invocations[at.0];
    let (q, t, m) = (st.plan as int, w.records[at.0].taken, invocation_entry(st));
    let (a, v, k) = (dx.plans@[q].entry@[at.1], page_store(dx, w, f), positions_covered(f.entry.n));
    let rec = page_record(t, w.store, k);
    lemma_reads_given(dx, r, w, at, f, held);
    lemma_page_kept(dx, q, a, f);
    assert((v.kind.starts)(m, st.args)) by {
        reveal(reads_match_entry_fact);
    }
    assert(speaks_of(a.den(), v.kind.cells, v.kind.starts, v.kind.reads)) by {
        reveal(kept_in_cells);
    }
    assert(a.den() is Stores) by {
        reveal(speaks_of);
        reveal(speaks_within);
    }
    let view = a.den()->Stores_view;
    assert forall|pt: Point| #[trigger]
        in_box(st.args, pt, view.rank, view.bounds) implies guards_defined(
        m,
        st.args,
        pt,
        view.guards,
    ) && (guards_hold(m, st.args, pt, view.guards) ==> names_older(st, t, a.den(), pt)) by {
        let x1 = CellPoint { m, args: st.args, pt };
        assert(guards_defined(m, st.args, pt, view.guards)) by {
            reveal(speaks_of);
            reveal(speaks_within);
            assert(in_box(x1.args, x1.pt, view.rank, view.bounds));
        }
        if guards_hold(m, st.args, pt, view.guards) {
            assert(point_ok(m, st.args, view, pt));
            let u = lemma_point_read(dx, st, v, rec, a, x1);
            let k1 = key_at(a.den(), x1)->Some_0;
            let y = (cell_of(v, u), st.names[k1]);
            lemma_record_pair(t, w.store, k, y);
            reveal(old_pair);
            let (s, i) = choose|s: int, i: int|
                0 <= s < t.requests.len() && 0 <= i < t.requests[s].old && #[trigger] at_pair(
                    t,
                    s,
                    i,
                    full_pair(k, y),
                );
            assert(t.requests[s].chain[i] == st.names[k1]);
            reveal(names_older);
        }
    }
}

/// **An entry fact about a value in a page pool has its source, by the join over cells.**
pub proof fn lemma_page_sourced(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    at: (int, int),
    f: PageFacts,
    held: CellContents,
)
    requires
        store_parts(dx, r, w, at, f, held),
    ensures
        entry_sourced(dx.den(), r, at.0, at.1),
{
    let q = r.invocations[at.0].plan as int;
    let a = dx.plans@[q].entry@[at.1];
    lemma_page_store(dx, r, w, at, f, held);
    lemma_page_kept(dx, q, a, f);
    assert(forall|n: int| 0 <= n <= at.0 ==> (#[trigger] r.invocations[n]).plan < dx.plans@.len())
        by {
        reveal(paged_ready);
        reveal(earlier_ready);
    }
    assert(0 <= at.1 < dx.plans@[q].entry@.len()) by {
        reveal(paged_ready);
        reveal(earlier_ready);
        reveal(PlanData::den);
    }
    lemma_kept_sourced(
        dx,
        r,
        page_history(w, at.0, positions_covered(f.entry.n)),
        page_store(dx, w, f),
        at,
    );
}

/// **What the records before record `k` left in the pages, in the terms of the store**
/// (`copied_values_sourced::earlier_left`), for a record that finds its pages without a table. The
/// steps in the store's cells have their last writers there.
pub proof fn lemma_pages_before(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    k: int,
    of: (int, int),
    f: PageFacts,
    held: CellContents,
)
    requires
        earlier_parts(dx, r, w, k, of, f, held),
        0 < k && f.entry.c.places == 1,
    ensures
        earlier_left(r, page_history(w, k - 1, 1), page_store(dx, w, f), k),
        held_ok(page_history(w, k - 1, 1), contents_in_stores(held, only(w.store))),
{
    let (h, h1, v) = (page_history(w, k - 1, 1), page_history(w, k, 1), page_store(dx, w, f));
    assert(h.records.len() == k && forall|n: int|
        0 <= n < k ==> #[trigger] h.records[n] == page_record(w.records[n].taken, w.store, 1)
            && h1.records[n] == h.records[n]);
    assert(h.overwrite_rule =~= h1.overwrite_rule);
    assert(positions_covered(f.entry.n) == 1) by {
        let a = dx.plans@[of.0].entry@[of.1];
        assert(facts_are(dx, a, f.entry.c, f)) by {
            reveal(earlier_parts);
            reveal(earlier_ready);
        }
        lemma_entry_fact(dx, a, f);
    }
    assert(k < w.records.len() && k < r.invocations.len() && origins_ok(
        taken_upto(w.records, k),
        k,
        held,
    )) by {
        reveal(earlier_parts);
        reveal(earlier_ready);
    }
    assert forall|n: int| 0 <= n < k implies store_placed(
        v,
        #[trigger] r.invocations[n],
        r.invocations[k].args,
    ) by {
        lemma_pool_placed(dx, r, w, Reader { k, of, f, held }, n);
        reveal(store_placed);
    }
    assert forall|n: int| 0 <= n < k implies record_spares_other_cells(
        r,
        n,
        #[trigger] h.records[n],
        h.overwrite_rule,
        places_of(v, r.invocations[k].args),
    ) by {
        lemma_others_given(dx, r, w, Reader { k, of, f, held }, n);
    }
    assert forall|n: int|
        0 <= n < k && !h.gone.contains(n) && leaves_some(v, h.records[n]) implies leaves_are(
        v,
        #[trigger] r.invocations[n],
        h.records[n],
        h.overwrite_rule,
    ) by {
        lemma_leaves_given(dx, r, w, Reader { k, of, f, held }, n);
    }
    reveal(earlier_left);
    let l = taken_upto(w.records, k);
    assert forall|m: int| 0 <= m < h.records.len() implies lists_pages(
        #[trigger] h.records[m],
        l[m],
        only(w.store),
    ) && !h.gone.contains(m) by {
        lemma_record_lists(w.records[m].taken, w.store);
    }
    lemma_pages_held(h, l, only(w.store), held);
}

} // verus!
