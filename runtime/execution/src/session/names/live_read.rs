//! **Which step's value each cell of a paged read has** (`lemma_live_read`), in a run in which
//! every trusted fact held. A kernel of an earlier unit counts a request's closed blocks, and that
//! its number is right is that kernel's contract (`device_safe`). If the number were wrong, the
//! read's entry facts would be false, and nothing here speaks of such a read.
//!
//! **The lengths are the session's own.** The facts about a count speak of a table of lengths that
//! the plan names. Verified startup accepts the read only if that table and the table of starts are
//! those of the record's block (`pins::blocks_over`, decided by `words::blocks_are_read`), so the
//! count is of the request's real length (`lemma_batch_read`). It refuses a plan with a second,
//! shorter table.
//!
//! A batch token reads members of its request's chain, one for each position or one for each closed
//! block of positions (`own_pages::member_place`), through the request's row in the page table. If
//! the unit's entry facts and the record's tables hold, each point of the read's view is of the
//! request whose row it is, at a position below its length. It is in a page that the request lists,
//! although the table may keep older words after those. It is in the cell of that position, under
//! the name of the chain's step there.
//!
//! The cell has that step's value. For a step before the record, the last record that wrote the
//! cell left it (`origin_ok`): the one that ran the step, or one that restored the page from the
//! host's memory. For a new step, this record writes it.
//!
//! So no request reads a cell of another, except for a prefix that they share, whose steps are in
//! both chains.
//!
//! This holds as long as the record runs. A page that a record uses is not free until that record
//! is over (`PagePool::lemma_not_free`). The session shows that the record's own units overwrite no
//! older cell that it reads, since the cells of new steps were empty (`coral-runtime-session`,
//! `needs_proof/older_rows.rs`).
//!
//! That the read's cell is the store's row there is shown by `store_cells`, and the session joins
//! the two (`coral-runtime-session`, `needs_proof/live_writes.rs`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::pins::lemma_entry_word;
#[cfg(verus_keep_ghost)]
use crate::session::sources::{first_listed_page, page_of, record_batched_requests, taken_upto};
use crate::session::sources::PagedRun;
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::page_words::table_word;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_states::starts_say;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::{
    cells_at, cells_say, lens_say, words_say, lemma_cells_at, tokens_before,
};
use coral_runtime_table_checks::staged_facts::record_cells::{CellTables, BatchPages};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{
    origin_ok, origins_ok, older_steps_held, StoreCell, StepOrigin,
};
use coral_runtime_session_tables::origins::CellContents;
#[cfg(verus_keep_ghost)]
use coral_plan_units::own_pages::{in_own_pages, lemma_own_pages, member_place, page_places};
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::entry;
use coral_plan_units::read_points::ReadForm;
use coral_spec::execution::kernel_contract::Port;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::Run;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Invocation `k` of a run, its batched requests in one store of pages, and the step that each cell
/// had when the invocation was linked.
pub ghost struct InvocationCells {
    /// The run.
    pub r: Run,
    /// The run's records in the store.
    pub paged_run: PagedRun,
    /// The record.
    pub record: int,
    /// The step that each cell holds.
    pub held: CellContents,
}

impl InvocationCells {
    /// What the session knows of the record (`sources::paged_ready`): the chains are those of its
    /// names, the older steps are in their cells, and each cell with a step has a last writer.
    // verus-lint: allow(no-new-open-spec): three named facts of the session
    pub open spec fn ready(self) -> bool {
        let (r, w, k) = (self.r, self.paged_run, self.record);
        &&& record_batched_requests(r.step_graph, r.invocations[k], w.records[k], w)
        &&& older_steps_held(self.held, w.records[k].taken, w.store) && origins_ok(
            taken_upto(w.records, k),
            k,
            self.held,
        )
    }
}

/// The cell of store `w.store` for position `x` of batched request `s` of record `k`, in page `q`
/// of that request.
// verus-lint: allow(no-new-open-spec): a cell, named
pub open spec fn cell_there(w: PagedRun, k: int, s: int, x: int, q: int) -> StoreCell {
    StoreCell {
        store: w.store,
        unit: page_of(w.records[k].tables, s, q),
        cell: x % (w.records[k].tables.cells.cells as int),
    }
}

/// **Position `x` of batched request `s` of record `k`, read in page `q`, is that request's own**:
/// a step of its chain, under its name, in a page that the request lists, in the cell of that step.
/// The last earlier record of the run that wrote the cell left that step's value there, or the step
/// is the record's own, and a record that leaves its rows writes the cell for it.
#[verifier::opaque]
pub open spec fn reads_own_position(h: InvocationCells, at: (int, int, int)) -> bool {
    let InvocationCells { r, paged_run: w, record: k, held } = h;
    let (s, x, q) = at;
    let (t, j, c) = (w.records[k].taken, w.records[k].tables, cell_there(w, k, s, x, q));
    let names = r.invocations[k].names;
    &&& 0 <= s < t.requests.len() && 0 <= x < t.requests[s].chain.len()
    &&& 0 <= q < j.pages.units@[s].len() && c.unit == j.pages.units@[s][q] && c.unit < w.units
        && first_listed_page(j, s) == 0
    &&& t.lies(s, x, c) && names.contains_key(ItemKey { group: s, index: x }) && names[ItemKey {
        group: s,
        index: x,
    }] == t.requests[s].chain[x]
    &&& if x < t.requests[s].old {
        held(c) matches Some(p) && t.requests[s].chain[x] == StepId(p as nat) && exists|
            o: StepOrigin,
        | #[trigger]
            origin_ok(taken_upto(w.records, k), k, c, p, o)
    } else {
        t.leaves ==> t.is_new_step(s, x) && t.writes(c)
    }
}

/// The lengths and the starts that the read `f` finds in memory `m` are those of batch `b`, one for
/// each request. Entries past its last request have no batch token.
#[verifier::opaque]
pub open spec fn batch_read(m: Mem, args: Args, f: ReadForm, b: Batch) -> bool {
    forall|s: int|
        0 <= s < f.requests(args) ==> #[trigger] entry(m, args, f.lens, s) == Some(
            if s < b.requests@.len() {
                b.requests@[s].old + b.requests@[s].count
            } else {
                0
            },
        ) && entry(m, args, f.r.b, s) == Some(tokens_before(b, s)) && entry(m, args, f.r.b, s + 1)
            == Some(tokens_before(b, s + 1))
}

/// The read `f` counts by the batch of record `k`. Its requests list all their pages in the store,
/// as many as their lengths need, and a page of the read has as many positions as one of the store.
#[verifier::opaque]
pub open spec fn read_over(m: Mem, args: Args, f: ReadForm, w: PagedRun, k: int) -> bool {
    let j = w.records[k].tables;
    &&& batch_read(m, args, f, j.batch) && page_places(f) == j.cells.cells
    &&& forall|s: int|
        0 <= s < j.batch.requests@.len() ==> #[trigger] first_listed_page(j, s) == 0
            && j.batch.requests@[s].old + j.batch.requests@[s].count <= j.cells.cells
            * j.pages.units@[s].len()
}

/// If row tables have the batch's words, the read finds the batch's lengths and starts, whichever
/// store's pages the tables describe.
pub proof fn lemma_batch_read(
    m: Mem,
    args: Args,
    f: ReadForm,
    by: (BatchPages, Batch),
    t: CellTables,
)
    requires
        cells_say(cells_at(m, args, t), by.0, by.1, t),
        f.lens == t.lens && f.r.b == t.starts && t.kind is I32 && f.requests(args) <= t.requests,
    ensures
        batch_read(m, args, f, by.1),
{
    reveal(batch_read);
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    reveal(starts_say);
    by.1.lemma_batch();
    lemma_cells_at(m, args, t);
    assert forall|s: int| 0 <= s < f.requests(args) implies #[trigger] entry(m, args, f.lens, s)
        == Some(
        if s < by.1.requests@.len() {
            by.1.requests@[s].old + by.1.requests@[s].count
        } else {
            0
        },
    ) && entry(m, args, f.r.b, s) == Some(tokens_before(by.1, s)) && entry(m, args, f.r.b, s + 1)
        == Some(tokens_before(by.1, s + 1)) by {
        lemma_entry_word(m, args, f.lens, s);
        lemma_entry_word(m, args, f.r.b, s);
        lemma_entry_word(m, args, f.r.b, s + 1);
        assert(table_word(m, args, t.lens, t.kind, s) is Some);
        assert(table_word(m, args, t.starts, t.kind, s) == Some(tokens_before(by.1, s))
            && table_word(m, args, t.starts, t.kind, s + 1) == Some(tokens_before(by.1, s + 1)));
    }
}

/// **Every point of a paged read is a live cell of its own request**, where what is known of its
/// batch token holds (`ReadForm::held_at`). `at.2`: a point of the port's view.
pub proof fn lemma_live_read(
    h: InvocationCells,
    mem: (Mem, Args),
    f: ReadForm,
    at: (Port, Affine, Point),
)
    requires
        f.port(at.0, at.1) && f.held_at(mem.0, mem.1, at.2[0]) && point_ok(
            mem.0,
            mem.1,
            at.0.view,
            at.2,
        ),
        read_over(mem.0, mem.1, f, h.paged_run, h.record) && h.ready(),
    ensures
        at.2.len() == 6 && reads_own_position(h, (at.2[3], member_place(f, at.2[1]), at.2[4])),
{
    let InvocationCells { r, paged_run: w, record: k, held } = h;
    let ((m, args), pt) = (mem, at.2);
    lemma_own_pages(m, args, f, at.0, at.1, pt);
    let (s, x, q) = (pt[3], member_place(f, pt[1]), pt[4]);
    let (tk, j) = (w.records[k].taken, w.records[k].tables);
    let c = j.cells.cells as int;
    lemma_batch_row(m, args, f, w, k, (pt[0], s));
    assert(page_places(f) == c && c * q <= x) by {
        reveal(read_over);
    }
    let n = j.batch.requests@[s].old + j.batch.requests@[s].count;
    vstd::arithmetic::mul::lemma_mul_is_commutative(c, q);
    assert(tk.requests.len() == j.batch.requests@.len() && tk.requests[s].old
        == j.batch.requests@[s].old && tk.requests[s].chain.len() == n) by {
        reveal(record_batched_requests);
    }
    let len = j.pages.units@[s].len() as int;
    if len <= q {
        vstd::arithmetic::mul::lemma_mul_inequality(len, q, c);
        vstd::arithmetic::mul::lemma_mul_is_commutative(len, c);
    }
    let y = cell_there(w, k, s, x, q);
    assert(0 <= page_of(j, s, q) < w.units && (tk.unit)(w.store, s, q) == page_of(j, s, q) && (
    tk.cells)(w.store) == c) by {
        reveal(record_batched_requests);
    }
    assert(tk.lies(s, x, y));
    assert(0 <= s < tk.requests.len() && 0 <= x < tk.requests[s].chain.len());
    assert(r.invocations[k].names.contains_key(ItemKey { group: s, index: x })) by {
        reveal(record_batched_requests);
    }
    assert(r.invocations[k].names[ItemKey { group: s, index: x }] == tk.requests[s].chain[x]) by {
        reveal(record_batched_requests);
    }
    if x < tk.requests[s].old {
        reveal(older_steps_held);
        reveal(origins_ok);
    } else if tk.leaves {
        reveal(coral_runtime_session_tables::origins::InvocationCellUse::writes);
        assert(tk.is_new_step(s, x));
    }
    reveal(reads_own_position);
}

/// Batch token `at.0`, which the read assigns to request `at.1`, is one of batched request `at.1`.
/// Its length is the batch's, and the pages that the request lists have that many positions.
proof fn lemma_batch_row(m: Mem, args: Args, f: ReadForm, w: PagedRun, k: int, at: (int, int))
    requires
        read_over(m, args, f, w, k),
        f.request_of(m, args, at.0, at.1),
    ensures
        ({
            let (j, s) = (w.records[k].tables, at.1);
            let n = j.batch.requests@[s].old + j.batch.requests@[s].count;
            &&& 0 <= s < j.batch.requests@.len() && entry(m, args, f.lens, s) == Some(n as int)
            &&& first_listed_page(j, s) == 0 && n <= j.cells.cells * j.pages.units@[s].len()
        }),
{
    let (j, s) = (w.records[k].tables, at.1);
    reveal(read_over);
    reveal(batch_read);
    assert(entry(m, args, f.lens, s) is Some);
    assert(tokens_before(j.batch, s) < tokens_before(j.batch, s + 1));
    assert(first_listed_page(j, s) == 0);
}

} // verus!
