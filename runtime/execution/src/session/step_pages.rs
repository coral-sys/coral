//! **A step names only the pages of a pool in which its batched requests have positions, and writes
//! only those of its new steps** (`lemma_reads_placed`, `lemma_writes_placed`). This is said of one
//! event, in whatever memory it starts from. It is the plan's side of
//! `concurrent_copies::steps_in_pages`.
//!
//! Both halves rest on the same record check. **What an event stores**: a slot of the event's own
//! names each write into row `v` of a cache (`kept_cache_writes::event_writes_at_slots`). A slot of
//! the checked table is the cell of a step that the record runs (`cell_facts::lemma_slot_is_new`),
//! and that cell lies in a page that the step's batched request lists
//! (`record_cells::request_fits`). **What an event loads**: a declared read finds its page by an
//! entry of the page table and ends below the length of that row (`pool_reads`). The table holds
//! the batched request's own list there (`sources::pages_at`), and a row without a request has
//! length 0. After the list the table keeps older words, which may name another request's page. No
//! read gets that far, since it ends at the length.
//!
//! So no event of the record names a page in which none of its batched requests has a position. The
//! plans say which bytes belong to a page: the rows of the pool's caches
//! (`kept_cache_writes::cached_position_bytes`), each of which lies in the bytes that the buffer
//! has for its page (`pool_reads::cached_positions_within`).
//!
//! **This is said of one memory, not of a finished record.** It asks only for the words of the
//! tables in that memory, and for nothing that ran before. A step that runs beside a copy has not
//! finished, so a statement about finished records would not apply to it. `lemma_placed_lies` says
//! the same in terms of what the session noted that the record took (`origins::InvocationCellUse`).
//!
//! It does not cover a store with a window (its reads end by another word), a read of closed blocks
//! (coral-runtime-session, `needs_proof/live_reads.rs`), a plan that copies and names its page by
//! its record's parameters, or the bytes that an event names in other buffers.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use {
    super::pool_rows::{lemma_row_in_pool, pool_pages},
    super::sources::{
        first_listed_page, lemma_page_of, page_of, page_read, pages_at, record_batched_requests,
    },
    coral_runtime_table_checks::staged_facts::apart_kv::{kv_fact, lemma_kv_token},
    coral_runtime_table_checks::staged_facts::cell_facts::{lemma_slot_is_new, no_new_step},
    coral_runtime_table_checks::staged_facts::page_words::{buffer_word, table_word},
    coral_runtime_table_checks::staged_facts::record_cells::{
        cached_position_of_step, cells_at, cells_say, lens_say, slot_words_say, words_say,
        lemma_cells_at, request_fits,
    },
    coral_math::blocks::{closing_place, lemma_place_page},
    coral_math::index::lemma_quotient_between,
    coral_plan_ir::data::{views_den, ViewData},
    coral_plan_analysis::ranges::params_in,
    coral_plan_analysis::rest_apart::{
        cells_all_in, event_rest_apart, lemma_rest_apart, AroundEvent,
    },
    coral_plan_analysis::tiles::run_listed,
    coral_theorems::execution::run::past_run::contract_reads,
    coral_plan_dataflow::cache_writers::event_off_cache,
    coral_plan_dataflow::pool_reads::{
        cell_loads, cells_elsewhere, event_reads_listed, lemma_pages_apart, lemma_read_page,
        lemma_cached_position_in_page, page_bytes, cached_positions_within, views_cells, word_at,
    },
    coral_plan_dataflow::kept_cache_writes::{
        event_writes_at_slots, names_at, names_slots, cached_position_bytes,
    },
    coral_spec::execution::plan_verifier::{args_ok, Deployment},
    coral_spec::execution::kernel_contract::{ints_hold, views_write_bytes},
    vstd::arithmetic::div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    vstd::arithmetic::mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_nonnegative,
    },
};
use super::covers::JudgedTables;
use super::sources::{PagedInvocation, PagedRun};
use coral_runtime_session_tables::origins::StoreCell;
use coral_spec::execution::plan_verifier::PlanInvocation;
use coral_spec::model::graph::StepGraph;
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::staged_facts::apart_kv::KvIds;
use coral_runtime_table_checks::staged_facts::record_cells::{CellTables, BatchPages};
use coral_plan_ir::data::{EventData, FrameData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_dataflow::kept_named::PageKey;
use coral_plan_dataflow::pool_reads::PoolRead;
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayout;
use coral_spec::execution::kernel_contract::AtomicEvent;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The statement
/// Position `x` of batched request `s` lies in page `p`, which the request lists. With `new`, it is
/// a step that the record runs. `c`: positions per page.
// verus-lint: allow(no-new-open-spec): the place of one position, by the record's own lists
pub open spec fn lies_in(
    u: BatchPages,
    b: Batch,
    c: int,
    new: bool,
    at: (int, int),
    p: int,
) -> bool {
    let (s, x) = at;
    &&& 0 <= s < b.requests@.len() && 0 <= x < b.requests@[s].old + b.requests@[s].count && (new
        ==> b.requests@[s].old <= x)
    &&& u.first_of(s) <= x / c < u.first_of(s) + u.units@[s].len() && u.page_at(s, x / c) == p
}

/// **The pages in which a position of the record's batched requests lies.** With `new`, only
/// positions of new steps count.
#[verifier::opaque]
pub open spec fn placed(u: BatchPages, b: Batch, c: int, new: bool) -> ISet<int> {
    ISet::new(|p: int| exists|at: (int, int)| #[trigger] lies_in(u, b, c, new, at, p))
}

/// **What the event loads of cache `c` lies in the record's own pages**: if a read of pool `b` may
/// load a byte of a row, the row's page holds one of the record's positions. `units`: the number of
/// pages of the store.
#[verifier::opaque]
pub open spec fn reads_placed(
    mem: (Mem, Args),
    e: AtomicEvent,
    b: BufferIx,
    c: PagedCacheLayout,
    units: int,
    j: JudgedTables,
) -> bool {
    forall|v: int, x: Addr|
        0 <= v < units * c.rows_per_page && #[trigger] cached_position_bytes(mem.1, c, v).contains(
            x,
        ) && views_cells(mem.0, mem.1, e.reads, b).contains(x) ==> placed(
            j.pages,
            j.batch,
            j.cells.cells as int,
            false,
        ).contains(v / c.rows_per_page)
}

/// **What the event stores into cache `c` lies in the pages of the record's new steps.**
#[verifier::opaque]
pub open spec fn writes_placed(
    mem: (Mem, Args),
    e: AtomicEvent,
    c: PagedCacheLayout,
    units: int,
    j: JudgedTables,
) -> bool {
    forall|v: int, x: Addr|
        0 <= v < units * c.rows_per_page && #[trigger] cached_position_bytes(mem.1, c, v).contains(
            x,
        ) && views_write_bytes(mem.0, mem.1, e.writes).contains(x) ==> placed(
            j.pages,
            j.batch,
            j.cells.cells as int,
            true,
        ).contains(v / c.rows_per_page)
}

// ---------------------------------------------------------------- What it loads
/// The read uses the tables of the store: its page table is the key's, its lengths and the places
/// of a page are those of `t`, and the store has no window.
// verus-lint: allow(no-new-open-spec): equations between two sets of numbers
pub open spec fn read_by(w: PoolRead, key: PageKey, t: CellTables) -> bool {
    &&& w.table.0 == key.table && w.width == key.width && w.kind == key.kind
    &&& w.lens == t.lens && w.lens_kind == t.kind && w.rows <= t.requests && w.places == t.cells
        && t.window is None
}

/// A byte of the pool that the event loads lies in a page with a position of one of the batched
/// requests.
proof fn lemma_read_placed(
    f: FrameData,
    e: AtomicEvent,
    w: PoolRead,
    mem: (Mem, Args),
    j: JudgedTables,
    by: (PageKey, int, CellTables),
    x: Addr,
) -> (u: int)
    requires
        event_reads_listed(f, e.reads, w) && params_in(mem.1, f.params@),
        views_cells(mem.0, mem.1, e.reads, w.pool).contains(x),
        pages_at(mem.0, mem.1, by.0, by.1, j) && cells_say(
            cells_at(mem.0, mem.1, by.2),
            j.pages,
            j.batch,
            by.2,
        ),
        read_by(w, by.0, by.2) && by.2.cells == j.cells.cells,
    ensures
        placed(j.pages, j.batch, j.cells.cells as int, false).contains(u) && page_bytes(
            mem.1,
            w,
            u,
        ).contains(x),
{
    let ((m, args), (key, k, t)) = (mem, by);
    let (s, q, u) = lemma_read_page(f, e.reads, w, m, args, x);
    let c = t.cells as int;
    // The length of the row, which is 0 if it has no request.
    assert(word_at(m, args, w.lens.buf, w.lens_kind, w.lens.at + s) == table_word(
        m,
        args,
        t.lens,
        t.kind,
        s,
    ));
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    reveal(slot_words_say);
    lemma_cells_at(mem.0, mem.1, by.2);
    assert(table_word(m, args, t.lens, t.kind, s) == Some(
        if s < j.batch.requests@.len() {
            j.batch.requests@[s].old + j.batch.requests@[s].count
        } else {
            0
        },
    ));
    lemma_mul_nonnegative(c, q);
    assert(s < j.batch.requests@.len());
    let n = j.batch.requests@[s].old + j.batch.requests@[s].count;
    assert(first_listed_page(j, s) == 0);
    let len = j.pages.units@[s].len() as int;
    assert(n <= c * len) by {
        assert(request_fits(j.pages, s, j.batch.requests@[s], t));
        reveal(request_fits);
    }
    if len <= q {
        lemma_mul_inequality(len, q, c);
        lemma_mul_is_commutative(len, c);
        lemma_mul_is_commutative(q, c);
    }
    lemma_mul_is_commutative(q, c);
    assert(page_read(m, args, key, s, q) == Some(page_of(j, s, q))) by {
        reveal(pages_at);
        assert((first_listed_page(j, s) + q) * j.cells.cells < n);
        assert(page_read(m, args, key, s, q) == Some(page_of(j, s, first_listed_page(j, s) + q)));
    }
    assert(word_at(m, args, w.table.0, w.kind, w.width * s + q) == page_read(m, args, key, s, q));
    // The first position of the page belongs to the batched request.
    assert((c * q) / c == q) by {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(c * q, c, q, 0);
    }
    assert(lies_in(j.pages, j.batch, c, false, (s, c * q), u));
    reveal(placed);
    u
}

// ---------------------------------------------------------------- What it stores
/// The fact `a` is a cache fact whose slot table is that of `it.1`, with `cells` cells per page,
/// and that table holds the checked tables `by` in this memory.
#[verifier::opaque]
pub open spec fn slot_table(
    a: MemAssert,
    mem: (Mem, Args),
    it: (KvIds, CellTables),
    cells: int,
    by: (BatchPages, Batch),
) -> bool {
    let (ids, t) = it;
    &&& a == kv_fact(ids) && t.slots == ids.slots && t.slot_kind == ids.slot_kind && t.cells
        == cells
    &&& mem.1.ints.contains_key(ParamId(ids.token_count_param.0 as nat)) && mem.1.ints[ParamId(
        ids.token_count_param.0 as nat,
    )] <= t.tokens
    &&& cells_say(cells_at(mem.0, mem.1, t), by.0, by.1, t)
}

/// **Each slot table by which the event stores is the checked one.** `cache_kept::slots_checked`
/// says this of a finished record, but it rests on the run having no races. A proof that a copy and
/// a step do not race has to show it from the step's own past instead.
#[verifier::opaque]
pub open spec fn slots_here(
    e: AtomicEvent,
    mem: (Mem, Args),
    cells: int,
    by: (BatchPages, Batch),
) -> bool {
    forall|i: int|
        0 <= i < e.int_pre.len() && names_slots(#[trigger] e.int_pre[i]) ==> exists|
            it: (KvIds, CellTables),
        | #[trigger]
            slot_table(e.int_pre[i], mem, it, cells, by)
}

/// The cell of a step that the record runs is in a page of the record's new steps.
proof fn lemma_new_cell_placed(mem: (Mem, Args), t: CellTables, by: (BatchPages, Batch), v: int)
    requires
        cells_say(cells_at(mem.0, mem.1, t), by.0, by.1, t) && !no_new_step(
            by.0,
            by.1,
            t.cells as int,
            v,
        ),
    ensures
        placed(by.0, by.1, t.cells as int, true).contains(v / t.cells as int),
{
    reveal(no_new_step);
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    reveal(slot_words_say);
    let ((u, b), c) = (by, t.cells as int);
    let (s, i) = choose|s: int, i: int|
        0 <= s < b.requests@.len() && 0 <= i < b.requests@[s].count
            && #[trigger] cached_position_of_step(u, s, b.requests@[s], c, i) == v;
    let (request, first, len) = (b.requests@[s], u.first_of(s), u.units@[s].len() as int);
    let x = request.old + i;
    let q = x / c;
    assert(request_fits(u, s, request, t));
    assert(c * first <= x && x < c * (first + len)) by {
        reveal(request_fits);
    }
    lemma_fundamental_div_mod(x, c);
    lemma_mod_bound(x, c);
    lemma_mul_is_commutative(c, first);
    lemma_mul_is_commutative(c, first + len);
    lemma_quotient_between(x, first, first + len, c);
    let p = u.page_at(s, q);
    assert(v == p * c + x % c);
    assert(v / c == p) by {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(v, c, p, x % c);
    }
    assert(lies_in(u, b, c, true, (s, x), p));
    reveal(placed);
}

/// If the event stores into a row of a cache, the row's page holds a new step.
proof fn lemma_write_placed(
    dq: (Deployment, nat),
    e: AtomicEvent,
    c: PagedCacheLayout,
    mem: (Mem, Args),
    by: (BatchPages, Batch),
    v: int,
    x: Addr,
)
    requires
        args_ok(dq.0, dq.1, mem.1) && ints_hold(e.int_pre, mem.0, mem.1) && event_writes_at_slots(
            dq.0,
            dq.1,
            e,
            c,
        ),
        slots_here(e, mem, c.places * c.rows_per_page, by) && 0 < c.rows_per_page && 1 <= c.places,
        0 <= v && cached_position_bytes(mem.1, c, v).subset_of(
            coral_spec::execution::plan_verifier::buffer_bytes(
                mem.1,
                dq.0.plans[dq.1 as int].frame,
                c.layout.pool,
            ),
        ),
        cached_position_bytes(mem.1, c, v).contains(x) && views_write_bytes(
            mem.0,
            mem.1,
            e.writes,
        ).contains(x),
    ensures
        placed(by.0, by.1, c.places * c.rows_per_page, true).contains(v / c.rows_per_page),
{
    let (m, args) = mem;
    let w = closing_place(c.places, v);
    let at = choose|at: (int, int)| #[trigger] names_at(e, m, args, at, w);
    assert(names_at(e, m, args, at, w)) by {
        reveal(event_writes_at_slots);
    }
    let it = choose|it: (KvIds, CellTables)| #[trigger]
        slot_table(e.int_pre[at.0], mem, it, c.places * c.rows_per_page, by);
    assert(slot_table(e.int_pre[at.0], mem, it, c.places * c.rows_per_page, by)) by {
        reveal(slots_here);
    }
    reveal(slot_table);
    lemma_kv_token(m, args, it.0, at.1, w);
    lemma_mul_nonnegative(c.places, v);
    assert(0 <= w);
    lemma_slot_is_new(m, args, by.0, by.1, it.1, at.1, w);
    lemma_new_cell_placed(mem, it.1, by, w);
    lemma_place_page(c.places, c.rows_per_page, v);
}

// ---------------------------------------------------------------- One event
/// **An event loads only from pages of its record's batched requests.** `f`: the frame of its plan.
/// `by`: the page table, the number of places that a row stands for, and the tables of the batched
/// requests where the event reads them.
pub proof fn lemma_reads_placed(
    f: FrameData,
    e: AtomicEvent,
    w: PoolRead,
    on: (PagedCacheLayout, int),
    mem: (Mem, Args),
    j: JudgedTables,
    by: (PageKey, int, CellTables),
)
    requires
        event_reads_listed(f, e.reads, w) && params_in(mem.1, f.params@),
        w.hi - w.lo <= w.page && cached_positions_within(w, on.0),
        pages_at(mem.0, mem.1, by.0, by.1, j) && cells_say(
            cells_at(mem.0, mem.1, by.2),
            j.pages,
            j.batch,
            by.2,
        ),
        read_by(w, by.0, by.2) && by.2.cells == j.cells.cells,
    ensures
        reads_placed(mem, e, w.pool, on.0, on.1, j),
{
    let (m, args) = mem;
    let c = on.0;
    reveal(reads_placed);
    assert forall|v: int, x: Addr|
        0 <= v < on.1 * c.rows_per_page && #[trigger] cached_position_bytes(args, c, v).contains(x)
            && views_cells(m, args, e.reads, w.pool).contains(x) implies placed(
        j.pages,
        j.batch,
        j.cells.cells as int,
        false,
    ).contains(v / c.rows_per_page) by {
        let u = lemma_read_placed(f, e, w, mem, j, by, x);
        lemma_cached_position_in_page(w, c, args, v, x);
        lemma_pages_apart(args, w, u, v / c.rows_per_page, x);
    }
}

/// **An event stores only into the pages of its record's new steps**: the slots by which it stores
/// are the record's.
pub proof fn lemma_writes_placed(
    dq: (Deployment, nat),
    e: AtomicEvent,
    on: (PagedCacheLayout, int),
    mem: (Mem, Args),
    j: JudgedTables,
)
    requires
        args_ok(dq.0, dq.1, mem.1) && ints_hold(e.int_pre, mem.0, mem.1) && event_writes_at_slots(
            dq.0,
            dq.1,
            e,
            on.0,
        ),
        pool_pages(mem.1, dq.0.plans[dq.1 as int].frame, on.0, on.1) && 0 < on.0.rows_per_page && 1
            <= on.0.places,
        j.cells.cells == on.0.places * on.0.rows_per_page && slots_here(
            e,
            mem,
            j.cells.cells as int,
            (j.pages, j.batch),
        ),
    ensures
        writes_placed(mem, e, on.0, on.1, j),
{
    let ((m, args), c) = (mem, on.0);
    reveal(writes_placed);
    assert forall|v: int, x: Addr|
        0 <= v < on.1 * c.rows_per_page && #[trigger] cached_position_bytes(args, c, v).contains(x)
            && views_write_bytes(m, args, e.writes).contains(x) implies placed(
        j.pages,
        j.batch,
        j.cells.cells as int,
        true,
    ).contains(v / c.rows_per_page) by {
        lemma_row_in_pool(args, dq.0.plans[dq.1 as int].frame, c, on.1, v);
        lemma_write_placed(dq, e, c, mem, (j.pages, j.batch), v, x);
    }
}

/// If no read of an event has a cell in the pool, the event loads no byte of it.
pub proof fn lemma_none_loaded(e: AtomicEvent, b: BufferIx, mem: (Mem, Args))
    requires
        forall|k: int| 0 <= k < e.reads.len() ==> cells_elsewhere(#[trigger] e.reads[k], b),
    ensures
        forall|x: Addr| !#[trigger] views_cells(mem.0, mem.1, e.reads, b).contains(x),
{
    let (m, args) = mem;
    reveal(views_cells);
    assert forall|x: Addr| !#[trigger] views_cells(m, args, e.reads, b).contains(x) by {
        if views_cells(m, args, e.reads, b).contains(x) {
            let (k, i, pt) = choose|k: int, i: int, pt: Point| #[trigger]
                cell_loads(m, args, e.reads, b, (k, i), pt, x);
            assert(cell_loads(m, args, e.reads, b, (k, i), pt, x));
            reveal(cells_elsewhere);
            assert(e.reads[k].cells[i].buffer != BufferId(b.0 as nat));
        }
    }
}

/// `reads_placed` holds for an event that reads nothing in the pool, whatever its record is.
pub proof fn lemma_reads_none(
    e: AtomicEvent,
    b: BufferIx,
    on: (PagedCacheLayout, int),
    mem: (Mem, Args),
    j: JudgedTables,
)
    requires
        forall|k: int| 0 <= k < e.reads.len() ==> cells_elsewhere(#[trigger] e.reads[k], b),
    ensures
        reads_placed(mem, e, b, on.0, on.1, j),
{
    lemma_none_loaded(e, b, mem);
    reveal(reads_placed);
}

/// An event that stores no byte of the pool's buffer stores into no page.
pub proof fn lemma_writes_none(
    dq: (Deployment, nat),
    e: AtomicEvent,
    on: (PagedCacheLayout, int),
    mem: (Mem, Args),
    j: JudgedTables,
)
    requires
        args_ok(dq.0, dq.1, mem.1) && ints_hold(e.int_pre, mem.0, mem.1) && event_off_cache(
            dq.0,
            dq.1,
            e,
            on.0,
        ),
        pool_pages(mem.1, dq.0.plans[dq.1 as int].frame, on.0, on.1),
    ensures
        writes_placed(mem, e, on.0, on.1, j),
{
    let ((m, args), c) = (mem, on.0);
    reveal(writes_placed);
    assert forall|v: int, x: Addr|
        0 <= v < on.1 * c.rows_per_page && #[trigger] cached_position_bytes(args, c, v).contains(
            x,
        ) implies !views_write_bytes(m, args, e.writes).contains(x) by {
        lemma_row_in_pool(args, dq.0.plans[dq.1 as int].frame, c, on.1, v);
        reveal(event_off_cache);
    }
}

/// An event that names no slot stores into no page either: a load, or a table update.
pub proof fn lemma_writes_no_slot(
    dq: (Deployment, nat),
    e: AtomicEvent,
    on: (PagedCacheLayout, int),
    mem: (Mem, Args),
    j: JudgedTables,
)
    requires
        args_ok(dq.0, dq.1, mem.1) && ints_hold(e.int_pre, mem.0, mem.1) && event_writes_at_slots(
            dq.0,
            dq.1,
            e,
            on.0,
        ),
        pool_pages(mem.1, dq.0.plans[dq.1 as int].frame, on.0, on.1),
        forall|i: int| 0 <= i < e.int_pre.len() ==> !names_slots(#[trigger] e.int_pre[i]),
    ensures
        writes_placed(mem, e, on.0, on.1, j),
        forall|v: int, x: Addr|
            0 <= v < on.1 * on.0.rows_per_page && #[trigger] cached_position_bytes(
                mem.1,
                on.0,
                v,
            ).contains(x) ==> !views_write_bytes(mem.0, mem.1, e.writes).contains(x),
{
    let ((m, args), c) = (mem, on.0);
    reveal(writes_placed);
    assert forall|v: int, x: Addr|
        0 <= v < on.1 * c.rows_per_page && #[trigger] cached_position_bytes(args, c, v).contains(
            x,
        ) implies !views_write_bytes(m, args, e.writes).contains(x) by {
        if views_write_bytes(m, args, e.writes).contains(x) {
            lemma_row_in_pool(args, dq.0.plans[dq.1 as int].frame, c, on.1, v);
            reveal(event_writes_at_slots);
            let w = closing_place(c.places, v);
            let at = choose|at: (int, int)| #[trigger] names_at(e, m, args, at, w);
            assert(names_slots(e.int_pre[at.0]));
        }
    }
}

/// A page that holds a new step is one of the record's pages.
proof fn lemma_new_placed(u: BatchPages, b: Batch, c: int, p: int)
    requires
        placed(u, b, c, true).contains(p),
    ensures
        placed(u, b, c, false).contains(p),
{
    reveal(placed);
    let at = choose|at: (int, int)| #[trigger] lies_in(u, b, c, true, at, p);
    assert(lies_in(u, b, c, false, at, p));
}

/// **If the event consults a byte of a pool's row, it may store the byte, or a declared read of it
/// loads the byte.** Everything else that it consults lies in other tiles (`rest_apart`). `m`: the
/// memories in which the event starts and ends, and its arguments.
pub proof fn lemma_consulted(
    dq: (Deployment, nat),
    at: (FrameData, EventData, BufferIx),
    on: (PagedCacheLayout, int),
    m: (Mem, Mem, Args),
    v: int,
    x: Addr,
)
    requires
        dq.0.plans[dq.1 as int].frame == at.0.den() && args_ok(dq.0, dq.1, m.2) && ints_hold(
            at.1.den().int_pre,
            m.0,
            m.2,
        ),
        on.0.layout.pool == BufferId(at.2.0 as nat) && pool_pages(m.2, at.0.den(), on.0, on.1),
        at.2.0 < at.0.buffers@.len() && exists|run: Seq<usize>| #[trigger]
            run_listed(at.0, run, at.2.0 as int) && event_rest_apart(at.0, at.1, run, at.2),
        0 <= v < on.1 * on.0.rows_per_page && cached_position_bytes(m.2, on.0, v).contains(x)
            && contract_reads(at.1.den(), m.2, m.0, m.1).contains(x),
    ensures
        views_write_bytes(m.0, m.2, at.1.den().writes).contains(x) || views_cells(
            m.0,
            m.2,
            at.1.den().reads,
            at.2,
        ).contains(x),
{
    let ((f, e, b), (c, units), (m0, m1, args)) = (at, on, m);
    let run = choose|run: Seq<usize>| #[trigger]
        run_listed(f, run, b.0 as int) && event_rest_apart(f, e, run, b);
    lemma_row_in_pool(args, f.den(), c, units, v);
    let o = AroundEvent { d: dq.0, q: dq.1, args, f, b, run };
    assert(o.has(x));
    if !views_write_bytes(m0, args, e.den().writes).contains(x) {
        let r = lemma_rest_apart(o, (m0, m1), e, x);
        let (k, pt) = r->Some_0;
        let w = e.reads@[k].den();
        assert(e.den().reads == views_den(e.reads@) && e.den().reads[k] == w) by {
            reveal(EventData::den);
        }
        let i = choose|i: int|
            0 <= i < w.cells.len() && #[trigger] cell_bytes(m0, args, pt, w.cells[i]).contains(x);
        assert(w.cells[i].buffer == BufferId(b.0 as nat)) by {
            reveal(cells_all_in);
            reveal(ViewData::den);
            assert(w.cells[i] == e.reads@[k].cells@[i].den());
        }
        assert(cell_loads(m0, args, e.den().reads, b, (k, i), pt, x));
        reveal(views_cells);
    }
}

/// `writes_placed` at one byte.
proof fn lemma_written_byte_placed(
    mem: (Mem, Args),
    e: AtomicEvent,
    on: (PagedCacheLayout, int),
    j: JudgedTables,
    v: int,
    x: Addr,
)
    requires
        writes_placed(mem, e, on.0, on.1, j) && 0 <= v < on.1 * on.0.rows_per_page,
        cached_position_bytes(mem.1, on.0, v).contains(x) && views_write_bytes(
            mem.0,
            mem.1,
            e.writes,
        ).contains(x),
    ensures
        placed(j.pages, j.batch, j.cells.cells as int, true).contains(v / on.0.rows_per_page),
{
    reveal(writes_placed);
}

/// `reads_placed` at one byte.
proof fn lemma_read_byte_placed(
    mem: (Mem, Args),
    e: AtomicEvent,
    b: BufferIx,
    on: (PagedCacheLayout, int),
    j: JudgedTables,
    v: int,
    x: Addr,
)
    requires
        reads_placed(mem, e, b, on.0, on.1, j) && 0 <= v < on.1 * on.0.rows_per_page,
        cached_position_bytes(mem.1, on.0, v).contains(x) && views_cells(
            mem.0,
            mem.1,
            e.reads,
            b,
        ).contains(x),
    ensures
        placed(j.pages, j.batch, j.cells.cells as int, false).contains(v / on.0.rows_per_page),
{
    reveal(reads_placed);
}

/// **If the event consults a byte of a page, the page is one of its record's, and if it may store
/// the byte, the page holds a new step.** `reads_placed` and `writes_placed` say what it loads and
/// what it stores there.
pub proof fn lemma_consults_placed(
    dq: (Deployment, nat),
    at: (FrameData, EventData, BufferIx),
    on: (PagedCacheLayout, int),
    m: (Mem, Mem, Args),
    j: JudgedTables,
    v: int,
    x: Addr,
)
    requires
        dq.0.plans[dq.1 as int].frame == at.0.den() && args_ok(dq.0, dq.1, m.2) && ints_hold(
            at.1.den().int_pre,
            m.0,
            m.2,
        ),
        on.0.layout.pool == BufferId(at.2.0 as nat) && pool_pages(m.2, at.0.den(), on.0, on.1),
        at.2.0 < at.0.buffers@.len() && exists|run: Seq<usize>| #[trigger]
            run_listed(at.0, run, at.2.0 as int) && event_rest_apart(at.0, at.1, run, at.2),
        reads_placed((m.0, m.2), at.1.den(), at.2, on.0, on.1, j) && writes_placed(
            (m.0, m.2),
            at.1.den(),
            on.0,
            on.1,
            j,
        ),
        0 <= v < on.1 * on.0.rows_per_page && cached_position_bytes(m.2, on.0, v).contains(x)
            && contract_reads(at.1.den(), m.2, m.0, m.1).contains(x),
    ensures
        placed(j.pages, j.batch, j.cells.cells as int, false).contains(v / on.0.rows_per_page),
        views_write_bytes(m.0, m.2, at.1.den().writes).contains(x) ==> placed(
            j.pages,
            j.batch,
            j.cells.cells as int,
            true,
        ).contains(v / on.0.rows_per_page),
{
    lemma_consulted(dq, at, on, m, v, x);
    let mem = (m.0, m.2);
    if views_write_bytes(m.0, m.2, at.1.den().writes).contains(x) {
        lemma_written_byte_placed(mem, at.1.den(), on, j, v, x);
        lemma_new_placed(j.pages, j.batch, j.cells.cells as int, v / on.0.rows_per_page);
    } else {
        lemma_read_byte_placed(mem, at.1.den(), at.2, on, j, v, x);
    }
}

// ---------------------------------------------------------------- In the session's words
/// **In such a page the session noted a position of the record's batched requests**
/// (`InvocationCellUse::lies`), and with `new` a position of a new step. So the bytes that an event
/// names are of pages that the session noted for the record.
pub proof fn lemma_placed_lies(
    step_graph: StepGraph,
    st: PlanInvocation,
    p: PagedInvocation,
    w: PagedRun,
    new: bool,
    u: int,
) -> (at: (int, int, StoreCell))
    requires
        record_batched_requests(step_graph, st, p, w),
        placed(p.tables.pages, p.tables.batch, p.tables.cells.cells as int, new).contains(u),
    ensures
        0 <= at.0 < p.taken.requests.len() && 0 <= at.1 < p.taken.requests[at.0].chain.len()
            && at.2.store == w.store && at.2.unit == u,
        p.taken.lies(at.0, at.1, at.2) && (new && p.taken.leaves ==> p.taken.is_new_step(
            at.0,
            at.1,
        )),
{
    let (t, j, c) = (p.taken, p.tables, p.tables.cells.cells as int);
    reveal(placed);
    let (s, x) = choose|at: (int, int)| #[trigger] lies_in(j.pages, j.batch, c, new, at, u);
    assert(lies_in(j.pages, j.batch, c, new, (s, x), u));
    reveal(record_batched_requests);
    assert(t.requests[s].old == j.batch.requests@[s].old);
    lemma_page_of(j, x);
    assert(first_listed_page(j, s) <= x / c && (x / c) * c < t.requests[s].chain.len());
    assert(0 <= page_of(j, s, x / c) < w.units && (t.unit)(w.store, s, x / c) == page_of(
        j,
        s,
        x / c,
    ));
    (s, x, StoreCell { store: w.store, unit: u, cell: x % c })
}

} // verus!
