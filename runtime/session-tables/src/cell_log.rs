//! **What is in each cell of the pages** (`CellLog`), a value of the proof alone: no table at run
//! time says it.
//!
//! The pool says who owns a page (`coral-memory-pools`). This log says which step each cell of a
//! page holds a value of, and which records took part (`origins`). After a record went out
//! (`CellLog::goes`), its new steps are in their cells. Cells are emptied (`CellLog::emptied`) when
//! a page is given to another owner or steps are taken back.
//!
//! **The clause of a request slot** (`has_cells`): the cells of its list of pages hold the steps of
//! its chain, one after the other, and those after them hold nothing. It stays when other batched
//! requests run (`lemma_others_stay`), and after a record of the request itself it holds one record
//! further (`lemma_row_went`). Both need that a record writes only pages that belong to its own
//! batched requests, and that is for the pool to say.
//!
//! **In a store that is read a window back** the first pages of a list leave (`lemma_pages_leave`),
//! and the same clause holds for the steps after theirs (`window_cells`). No page leaves that a
//! later step reads: `lemma_row_reads`.
#[cfg(verus_keep_ghost)]
use crate::origins::{
    all_sourced, with_last_marked_copy, lemma_copied_into, lemma_copied_writes, lemma_last_copied,
    lemma_none_sourced, lemma_origins_less, lemma_padded, lemma_record_sourced,
    cells_updated_by_record, new_empty, no_steps_added, origins_ok, padded, older_steps_held,
};
#[cfg(verus_keep_ghost)]
use crate::origins::{StoreCell, BatchedRequestChain};
use crate::origins::{CellContents, InvocationCellUse};
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_math::index::{
    lemma_index_after_first, lemma_pages_read, lemma_place_of_pages, lemma_row_digits,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_mod_bound,
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

/// The step that each cell holds a value of, and what each record took, by its number.
pub ghost struct CellLog {
    /// By cell. `None`: a record may write it.
    pub held: CellContents,
    /// By record.
    pub taken: Seq<InvocationCellUse>,
    /// By record, the units of its batched requests' states: those that it reads, and those that it
    /// writes. The caller that reports a launch gives them (`RequestSlotPages`); the log itself
    /// says something only of cells.
    pub units: Seq<ISet<int>>,
}

/// What a batched request of a record lists in one store. In a store that is read a window back the
/// first pages of its request have left.
pub ghost struct BatchedRequestPages {
    /// The pages that it lists, from page `first` on.
    pub list: Seq<u32>,
    /// How many of the request's pages have left because they lie before the store's window. 0 in a
    /// store that keeps them all.
    pub first: nat,
    /// How many positions a step reads, its own among them. `None`: all, so no page ever leaves.
    pub back: Option<nat>,
}

/// One batched request of a record: its request's steps with the new ones, how many were there
/// before, and what it lists in each store.
pub ghost struct BatchedRequestWithPages {
    /// The steps, the record's own included.
    pub chain: Seq<StepId>,
    /// How many came before the record.
    pub old: nat,
    /// By store, its pages.
    pub stores: Seq<BatchedRequestPages>,
}

/// What a record of these batched requests takes: batched request `s` finds page `q` of store `g`
/// in its list, and lists no page after its last one, nor one that left. `sizes`: the cells of a
/// page, by store; 0 for a store that no step reads across steps, of which nothing is said. An
/// empty batch entry has no step and no page.
// verus-lint: allow(no-new-open-spec): a record as `origins` counts it, from its rows
pub open spec fn takes(
    requests: Seq<BatchedRequestWithPages>,
    sizes: Seq<nat>,
) -> InvocationCellUse {
    InvocationCellUse {
        requests: requests.map_values(
            |r: BatchedRequestWithPages| BatchedRequestChain { chain: r.chain, old: r.old },
        ),
        unit: |g: int, s: int, q: int| page_listed(requests, sizes, g, s, q),
        cells: |g: int|
            if 0 <= g < sizes.len() {
                sizes[g] as int
            } else {
                0
            },
        is_copy: false,
        leaves: true,
    }
}

/// Page `q` of store `g` in the list of batched request `s`, below 0 if the batched request does
/// not list it.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn page_listed(
    requests: Seq<BatchedRequestWithPages>,
    sizes: Seq<nat>,
    g: int,
    s: int,
    q: int,
) -> int {
    if 0 <= g < sizes.len() && 0 <= s < requests.len() && 0 <= q - requests[s].stores[g].first
        < requests[s].stores[g].list.len() {
        requests[s].stores[g].list[q - requests[s].stores[g].first] as int
    } else {
        -1
    }
}

/// Cell `c` of the list, counted from its first page's first.
// verus-lint: allow(no-new-open-spec): where a place of a list lies
pub open spec fn cell_of(g: int, list: Seq<u32>, c: int, size: int) -> StoreCell {
    StoreCell { store: g, unit: list[c / size] as int, cell: c % size }
}

/// **The clause of a request slot, or of pages that the prefix cache keeps**: in store `g` the
/// first `done` cells of the pages `list` hold the first `done` steps of `chain`, and the others
/// hold nothing.
#[verifier::opaque]
pub open spec fn has_cells(
    held: CellContents,
    g: int,
    size: int,
    list: Seq<u32>,
    chain: Seq<StepId>,
    done: int,
) -> bool {
    &&& 0 < size && 0 <= done <= chain.len() && done <= list.len() * size
    &&& forall|c: int|
        0 <= c < done ==> #[trigger] held(cell_of(g, list, c, size)) == Some(chain[c].0 as u64)
            && chain[c].0 <= u64::MAX
    &&& forall|c: int|
        done <= c < list.len() * size ==> (#[trigger] held(cell_of(g, list, c, size))) is None
}

/// **The clause after the first `first` pages left**: the list has the pages after them, and these
/// hold the steps after theirs. With `first` 0 it is `has_cells`.
// verus-lint: allow(no-new-open-spec): `has_cells` over the steps after those that left
pub open spec fn window_cells(
    held: CellContents,
    g: int,
    size: int,
    first: nat,
    list: Seq<u32>,
    chain: Seq<StepId>,
    done: int,
) -> bool {
    first * size <= done <= chain.len() && has_cells(
        held,
        g,
        size,
        list,
        chain.skip(first * size),
        done - first * size,
    )
}

/// Every new step of the record has a number that a cell can name.
#[verifier::opaque]
pub open spec fn numbers_fit(t: InvocationCellUse) -> bool {
    forall|s: int, x: int| #[trigger] t.is_new_step(s, x) ==> t.requests[s].chain[x].0 <= u64::MAX
}

/// **`after` is what the cells hold after record `t`**: each cell that one of its new steps lies in
/// holds that step, and every other cell what it held.
#[verifier::opaque]
pub open spec fn cells_filled_by_record(
    held: CellContents,
    after: CellContents,
    t: InvocationCellUse,
) -> bool {
    cells_updated_by_record(held, after, t) && forall|at: StoreCell|
        #![trigger after(at)]
        t.writes(at) ==> after(at) is Some
}

impl CellLog {
    /// Each held cell has a last writer among the records, and each record read what the ones
    /// before it had left.
    // verus-lint: allow(no-new-open-spec): two opaque sentences of `origins`
    pub open spec fn inv(self) -> bool {
        origins_ok(self.taken, self.taken.len() as int, self.held) && all_sourced(self.taken)
    }

    /// The empty log: no record went out, and no cell holds a step.
    // verus-lint: allow(no-new-open-spec): the empty log
    pub open spec fn new() -> CellLog {
        CellLog { held: |at: StoreCell| None, taken: Seq::empty(), units: Seq::empty() }
    }

    /// The log after the cells `gone` were emptied: a page was given to another owner, or steps
    /// were taken back.
    // verus-lint: allow(no-new-open-spec): the same log with fewer cells
    pub open spec fn emptied(self, gone: spec_fn(StoreCell) -> bool) -> CellLog {
        CellLog {
            held: |at: StoreCell|
                if gone(at) {
                    None
                } else {
                    (self.held)(at)
                },
            taken: self.taken,
            units: self.units,
        }
    }

    /// A new log is right.
    pub proof fn lemma_new()
        ensures
            CellLog::new().inv(),
    {
        lemma_none_sourced(CellLog::new().held);
    }

    /// Emptied cells leave the log right.
    pub proof fn lemma_emptied(self, gone: spec_fn(StoreCell) -> bool)
        requires
            self.inv(),
        ensures
            self.emptied(gone).inv(),
    {
        let after = self.emptied(gone).held;
        assert(no_steps_added(self.held, after)) by {
            reveal(no_steps_added);
        }
        lemma_origins_less(self.taken, self.taken.len() as int, self.held, after);
    }

    /// **Record `n` goes out and takes `t`**: if its older steps are in their cells and its new
    /// ones go to empty cells, there is a log after it, and that log is right. The records before
    /// it that the log does not have had no batched requests.
    pub proof fn goes(self, n: int, t: InvocationCellUse) -> (l: CellLog)
        requires
            self.inv(),
            self.taken.len() <= n,
            forall|g: int| #[trigger] older_steps_held(self.held, t, g),
            new_empty(self.held, t),
            numbers_fit(t),
        ensures
            l.inv() && l.taken == padded(self.taken, n, t.cells).push(t) && l.taken.len() == n + 1,
            cells_filled_by_record(self.held, l.held, t),
    {
        let before = padded(self.taken, n, t.cells);
        lemma_padded(self.taken, n, t.cells, self.held);
        let after = lemma_cells_after_record(self.held, t);
        assert(cells_updated_by_record(self.held, after, t)) by {
            reveal(cells_filled_by_record);
        }
        lemma_record_sourced(before, t, self.held, after);
        CellLog { held: after, taken: before.push(t), units: self.units }
    }
}

impl CellLog {
    /// **The last record copies**: the log says so of it, and all else as before.
    // verus-lint: allow(no-new-open-spec): one field of the last entry
    pub open spec fn last_copies(self) -> CellLog {
        CellLog { taken: with_last_marked_copy(self.taken), ..self }
    }

    /// Such a log is right.
    pub proof fn lemma_last_copies(self)
        requires
            self.inv() && self.taken.len() > 0,
        ensures
            self.last_copies().inv() && self.last_copies().taken.len() == self.taken.len(),
    {
        lemma_last_copied(self.taken, self.held);
    }
}

/// What the cells hold after a record that computes its steps, they also hold after one that copies
/// them.
pub proof fn lemma_went_copied(held: CellContents, after: CellContents, t: InvocationCellUse)
    requires
        cells_filled_by_record(held, after, t),
    ensures
        cells_filled_by_record(held, after, t.copied()),
{
    reveal(cells_filled_by_record);
    lemma_copied_into(held, after, t);
    lemma_copied_writes(t);
    assert forall|at: StoreCell| #![trigger after(at)] t.copied().writes(at) implies after(
        at,
    ) is Some by {
        assert(t.writes(at));
    }
}

/// The new step of `t` that lies in cell `at`.
proof fn lemma_new_in(t: InvocationCellUse, at: StoreCell) -> (w: (int, int))
    requires
        t.writes(at),
    ensures
        t.is_new_step(w.0, w.1) && t.lies(w.0, w.1, at),
{
    reveal(InvocationCellUse::writes);
    let (s, x) = choose|s: int, x: int| t.is_new_step(s, x) && #[trigger] t.lies(s, x, at);
    (s, x)
}

/// There are cells as they are after record `t`.
proof fn lemma_cells_after_record(held: CellContents, t: InvocationCellUse) -> (after: CellContents)
    requires
        numbers_fit(t),
    ensures
        cells_filled_by_record(held, after, t),
{
    let new_in = |at: StoreCell|
        choose|w: (int, int)| t.is_new_step(w.0, w.1) && #[trigger] t.lies(w.0, w.1, at);
    let after: CellContents = |at: StoreCell|
        if t.writes(at) {
            Some(t.requests[new_in(at).0].chain[new_in(at).1].0 as u64)
        } else {
            held(at)
        };
    reveal(cells_filled_by_record);
    reveal(cells_updated_by_record);
    reveal(numbers_fit);
    assert forall|at: StoreCell|
        #![trigger after(at)]
        t.writes(at) && after(at) is Some implies exists|s: int, x: int|
        t.is_new_step(s, x) && #[trigger] t.lies(s, x, at) && t.requests[s].chain[x] == StepId(
            after(at)->0 as nat,
        ) by {
        let v = lemma_new_in(t, at);
        assert(t.lies(v.0, v.1, at));
        let w = new_in(at);
        assert(t.is_new_step(w.0, w.1) && t.lies(w.0, w.1, at));
        assert(t.requests[w.0].chain[w.1] == StepId(after(at)->0 as nat));
    }
    after
}

/// What a written cell holds after the record: one of its new steps, which lies there.
proof fn lemma_written(
    held: CellContents,
    after: CellContents,
    t: InvocationCellUse,
    at: StoreCell,
) -> (w: (int, int))
    requires
        cells_filled_by_record(held, after, t) && t.writes(at),
    ensures
        t.is_new_step(w.0, w.1) && t.lies(w.0, w.1, at) && after(at) == Some(
            t.requests[w.0].chain[w.1].0 as u64,
        ),
{
    reveal(cells_filled_by_record);
    reveal(cells_updated_by_record);
    assert(after(at) is Some);
    let (s, x) = choose|s: int, x: int|
        t.is_new_step(s, x) && #[trigger] t.lies(s, x, at) && t.requests[s].chain[x] == StepId(
            after(at)->0 as nat,
        );
    (s, x)
}

/// Every other cell holds what it held.
proof fn lemma_not_written(
    held: CellContents,
    after: CellContents,
    t: InvocationCellUse,
    at: StoreCell,
)
    requires
        cells_filled_by_record(held, after, t) && !t.writes(at),
    ensures
        after(at) == held(at),
{
    reveal(cells_filled_by_record);
    reveal(cells_updated_by_record);
    assert(after(at) == after(at));
}

// ---------------------------------------------------------------- The rows of a record
/// Batched request `r` may go: in each store its older steps are in their cells, the others are
/// empty, and its pages have room for the new ones.
#[verifier::opaque]
pub open spec fn batched_request_ready(
    held: CellContents,
    r: BatchedRequestWithPages,
    sizes: Seq<nat>,
) -> bool {
    &&& r.stores.len() == sizes.len() && r.old <= r.chain.len()
    &&& forall|g: int|
        0 <= g < sizes.len() && 0 < sizes[g] ==> #[trigger] store_may_go(
            held,
            r,
            g,
            sizes[g] as int,
        )
}

/// **No page has left that a step from place `old` on reads**: `old` is the place after the last
/// step that was judged good, never one that a proposed token still holds.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn none_too_early(first: nat, old: int, back: Option<nat>, size: int) -> bool {
    match back {
        Some(b) => first <= gone(old, b as int, size),
        None => first == 0,
    }
}

/// What `batched_request_ready` asks of store `g`.
// verus-lint: allow(no-new-open-spec): two sentences on one store of a row
pub open spec fn store_may_go(
    held: CellContents,
    r: BatchedRequestWithPages,
    g: int,
    size: int,
) -> bool {
    &&& none_too_early(r.stores[g].first, r.old as int, r.stores[g].back, size)
    &&& window_cells(held, g, size, r.stores[g].first, r.stores[g].list, r.chain, r.old as int)
        && r.chain.len() - r.stores[g].first * size <= r.stores[g].list.len() * size
}

/// Page `u` of store `g` gets a new step of batched request `r`.
#[verifier::opaque]
pub open spec fn writes_page(r: BatchedRequestWithPages, g: int, size: int, u: u32) -> bool {
    exists|x: int|
        r.old <= x < r.chain.len() && #[trigger] r.stores[g].list[x / size - r.stores[g].first] == u
}

/// **No batched request writes a page that another one of the record has, and no page is twice in a
/// list.** The pool gives it: a page that a batched request writes is `Row` of its request slot,
/// and so nobody else holds it.
#[verifier::opaque]
pub open spec fn written_pages_exclusive(
    requests: Seq<BatchedRequestWithPages>,
    sizes: Seq<nat>,
) -> bool {
    &&& forall|s: int, g: int|
        0 <= s < requests.len() && 0 <= g < sizes.len() ==> (
        #[trigger] requests[s].stores[g].list).no_duplicates()
    &&& forall|s: int, r: int, g: int, u: u32|
        0 <= s < requests.len() && 0 <= r < requests.len() && s != r && 0 <= g < sizes.len() && 0
            < sizes[g] && #[trigger] writes_page(requests[s], g, sizes[g] as int, u) ==> !(
        #[trigger] requests[r].stores[g].list).contains(u)
}

/// Where position `x` of batched request `s` lies, if it lies in `at`.
proof fn lemma_lies(
    requests: Seq<BatchedRequestWithPages>,
    sizes: Seq<nat>,
    s: int,
    x: int,
    at: StoreCell,
)
    requires
        takes(requests, sizes).lies(s, x, at),
    ensures
        0 <= s < requests.len() && 0 <= at.store < sizes.len() && 0 < sizes[at.store],
        ({
            let (r, g, size) = (requests[s], at.store, sizes[at.store] as int);
            let c = x - r.stores[g].first * size;
            0 <= c < r.stores[g].list.len() * size && c / size == x / size - r.stores[g].first && 0
                <= c / size < r.stores[g].list.len() && at == cell_of(g, r.stores[g].list, c, size)
        }),
{
    let (r, g, size) = (requests[s], at.store, sizes[at.store] as int);
    lemma_index_after_first(x, r.stores[g].first, size);
    lemma_place_of_pages(x - r.stores[g].first * size, r.stores[g].list.len() as int, size);
}

/// Place `c` of the list of batched request `s` is the cell of its position.
proof fn lemma_in_its_cell(
    requests: Seq<BatchedRequestWithPages>,
    sizes: Seq<nat>,
    s: int,
    c: int,
    g: int,
)
    requires
        0 <= s < requests.len() && 0 <= g < sizes.len() && 0 < sizes[g],
        0 <= c < requests[s].stores[g].list.len() * sizes[g],
    ensures
        takes(requests, sizes).lies(
            s,
            c + requests[s].stores[g].first * sizes[g],
            cell_of(g, requests[s].stores[g].list, c, sizes[g] as int),
        ),
        0 <= c / (sizes[g] as int) < requests[s].stores[g].list.len(),
{
    let size = sizes[g] as int;
    lemma_mul_is_commutative(requests[s].stores[g].list.len() as int, size);
    lemma_row_digits(c, requests[s].stores[g].list.len() as int, size);
    lemma_index_after_first(
        c + requests[s].stores[g].first * size,
        requests[s].stores[g].first,
        size,
    );
}

/// **Batched requests that may go read what was left, and write empty cells**: what
/// [`CellLog::lemma_went`] asks.
pub proof fn lemma_rows_go(
    held: CellContents,
    requests: Seq<BatchedRequestWithPages>,
    sizes: Seq<nat>,
)
    requires
        forall|s: int|
            0 <= s < requests.len() ==> batched_request_ready(held, #[trigger] requests[s], sizes),
    ensures
        forall|g: int| #[trigger] older_steps_held(held, takes(requests, sizes), g),
        new_empty(held, takes(requests, sizes)),
{
    let t = takes(requests, sizes);
    assert forall|g: int| #[trigger] older_steps_held(held, t, g) by {
        reveal(older_steps_held);
        assert forall|s: int, x: int, at: StoreCell|
            0 <= s < t.requests.len() && 0 <= x < t.requests[s].old && at.store == g
                && #[trigger] t.lies(s, x, at) implies (held(at) matches Some(p)
            && t.requests[s].chain[x] == StepId(p as nat)) by {
            lemma_lies(requests, sizes, s, x, at);
            lemma_place(held, requests[s], sizes, g, x);
        }
    }
    assert(new_empty(held, t)) by {
        reveal(new_empty);
        assert forall|at: StoreCell| #[trigger] t.writes(at) implies held(at) is None by {
            let (s, x) = lemma_new_in(t, at);
            lemma_lies(requests, sizes, s, x, at);
            lemma_place(held, requests[s], sizes, at.store, x);
        }
    }
}

/// What the cell of position `x` of a batched request that may go holds: its step, or nothing if
/// the step is new.
proof fn lemma_place(
    held: CellContents,
    r: BatchedRequestWithPages,
    sizes: Seq<nat>,
    g: int,
    x: int,
)
    requires
        batched_request_ready(held, r, sizes) && 0 <= g < sizes.len() && 0 < sizes[g],
        0 <= x - r.stores[g].first * sizes[g] < r.stores[g].list.len() * sizes[g],
    ensures
        held(cell_of(g, r.stores[g].list, x - r.stores[g].first * sizes[g], sizes[g] as int))
            == if x < r.old {
            Some(r.chain[x].0 as u64)
        } else {
            None
        },
        x < r.old ==> r.chain[x].0 <= u64::MAX,
        r.old <= r.chain.len(),
{
    let size = sizes[g] as int;
    let (off, chain) = (r.stores[g].first * size, r.chain.skip(r.stores[g].first * size));
    assert(store_may_go(held, r, g, size)) by {
        reveal(batched_request_ready);
    }
    reveal(has_cells);
    lemma_mul_nonnegative(r.stores[g].first as int, size);
    if x < r.old {
        assert(chain[x - off] == r.chain[x]);
    }
    assert(held(cell_of(g, r.stores[g].list, x - off, size)) == held(
        cell_of(g, r.stores[g].list, x - off, size),
    ));
}

/// In a list without a repeated page, two positions in one cell are the same position.
proof fn lemma_one_place(list: Seq<u32>, g: int, size: int, x: int, y: int)
    requires
        0 < size,
        list.no_duplicates(),
        0 <= x < list.len() * size && 0 <= y < list.len() * size,
        cell_of(g, list, x, size) == cell_of(g, list, y, size),
    ensures
        x == y,
{
    lemma_mul_is_commutative(list.len() as int, size);
    lemma_row_digits(x, list.len() as int, size);
    lemma_mul_is_commutative(list.len() as int, size);
    lemma_row_digits(y, list.len() as int, size);
    assert(list[x / size] == list[y / size]);
}

/// **After its record the cells of a batched request hold its new steps too.**
pub proof fn lemma_row_went(
    held: CellContents,
    after: CellContents,
    requests: Seq<BatchedRequestWithPages>,
    sizes: Seq<nat>,
    s: int,
    g: int,
)
    requires
        cells_filled_by_record(held, after, takes(requests, sizes)),
        forall|r: int|
            0 <= r < requests.len() ==> batched_request_ready(held, #[trigger] requests[r], sizes),
        written_pages_exclusive(requests, sizes),
        numbers_fit(takes(requests, sizes)),
        0 <= s < requests.len() && 0 <= g < sizes.len() && 0 < sizes[g],
    ensures
        window_cells(
            after,
            g,
            sizes[g] as int,
            requests[s].stores[g].first,
            requests[s].stores[g].list,
            requests[s].chain,
            requests[s].chain.len() as int,
        ),
{
    let t = takes(requests, sizes);
    let (r, size) = (requests[s], sizes[g] as int);
    let (list, off) = (r.stores[g].list, r.stores[g].first * size);
    assert(batched_request_ready(held, r, sizes));
    assert(store_may_go(held, r, g, size)) by {
        reveal(batched_request_ready);
    }
    assert forall|c: int| 0 <= c < list.len() * size implies #[trigger] after(
        cell_of(g, list, c, size),
    ) == (if c + off < r.chain.len() {
        Some(r.chain[c + off].0 as u64)
    } else {
        None
    }) by {
        lemma_after(held, after, requests, sizes, s, g, c);
    }
    assert forall|c: int| 0 <= c < r.chain.len() - off implies (#[trigger] r.chain.skip(off)[c]).0
        <= u64::MAX by {
        if c + off < r.old {
            lemma_place(held, r, sizes, g, c + off);
        } else {
            reveal(numbers_fit);
            assert(t.is_new_step(s, c + off));
        }
    }
    reveal(has_cells);
}

/// What place `c` of the list of batched request `s` holds after the record.
proof fn lemma_after(
    held: CellContents,
    after: CellContents,
    requests: Seq<BatchedRequestWithPages>,
    sizes: Seq<nat>,
    s: int,
    g: int,
    c: int,
)
    requires
        cells_filled_by_record(held, after, takes(requests, sizes)),
        forall|r: int|
            0 <= r < requests.len() ==> batched_request_ready(held, #[trigger] requests[r], sizes),
        written_pages_exclusive(requests, sizes),
        0 <= s < requests.len() && 0 <= g < sizes.len() && 0 < sizes[g],
        0 <= c < requests[s].stores[g].list.len() * sizes[g],
    ensures
        ({
            let x = c + requests[s].stores[g].first * sizes[g];
            after(cell_of(g, requests[s].stores[g].list, c, sizes[g] as int)) == if x
                < requests[s].chain.len() {
                Some(requests[s].chain[x].0 as u64)
            } else {
                None
            }
        }),
{
    let t = takes(requests, sizes);
    let (r, size) = (requests[s], sizes[g] as int);
    let (list, x) = (r.stores[g].list, c + r.stores[g].first * size);
    let at = cell_of(g, list, c, size);
    lemma_in_its_cell(requests, sizes, s, c, g);
    lemma_place(held, r, sizes, g, x);
    if t.writes(at) {
        let (q, y) = lemma_written(held, after, t, at);
        lemma_lies(requests, sizes, q, y, at);
        assert(q == s) by {
            reveal(written_pages_exclusive);
            reveal(writes_page);
            if q != s {
                assert(requests[q].stores[g].list[y / size - requests[q].stores[g].first] == list[c
                    / size]);
                assert(writes_page(requests[q], g, size, list[c / size]));
                assert(list.contains(list[c / size]));
            }
        }
        assert(list.no_duplicates()) by {
            reveal(written_pages_exclusive);
        }
        lemma_one_place(list, g, size, c, y - r.stores[g].first * size);
        assert(y == x && t.is_new_step(s, x));
        assert(t.requests[s].chain == r.chain && t.requests[s].old == r.old);
        assert(after(at) == Some(r.chain[x].0 as u64));
    } else {
        lemma_not_written(held, after, t, at);
        if r.old <= x < r.chain.len() {
            reveal(InvocationCellUse::writes);
            assert(t.requests[s].chain == r.chain && t.requests[s].old == r.old);
            assert(t.is_new_step(s, x) && t.lies(s, x, at));
            assert(false);
        }
        assert(after(at) == held(at));
    }
}

/// A list of pages of store `g`, `size` cells each, which holds the first `done` steps of `chain`.
pub ghost struct PagedChain {
    /// The store.
    pub g: int,
    /// The cells of a page.
    pub size: int,
    /// The pages.
    pub list: Seq<u32>,
    /// The steps.
    pub chain: Seq<StepId>,
    /// How many of them are in their cells.
    pub done: int,
}

impl PagedChain {
    /// The cells hold what the list says.
    // verus-lint: allow(no-new-open-spec): `has_cells` of its parts
    pub open spec fn there(self, held: CellContents) -> bool {
        has_cells(held, self.g, self.size, self.list, self.chain, self.done)
    }
}

/// **A record leaves every list alone that has none of the pages that its batched requests write**:
/// the lists of the request slots that are not in it, and of what the prefix cache keeps.
pub proof fn lemma_others_stay(
    held: CellContents,
    after: CellContents,
    requests: Seq<BatchedRequestWithPages>,
    sizes: Seq<nat>,
    l: PagedChain,
)
    requires
        cells_filled_by_record(held, after, takes(requests, sizes)),
        0 <= l.g < sizes.len() && l.size == sizes[l.g] && l.there(held),
        forall|s: int, u: u32|
            0 <= s < requests.len() && #[trigger] writes_page(requests[s], l.g, l.size, u)
                ==> !l.list.contains(u),
    ensures
        l.there(after),
{
    let t = takes(requests, sizes);
    let PagedChain { g, size, list, .. } = l;
    reveal(has_cells);
    assert forall|c: int| 0 <= c < list.len() * size implies #[trigger] after(
        cell_of(g, list, c, size),
    ) == held(cell_of(g, list, c, size)) by {
        let at = cell_of(g, list, c, size);
        lemma_mul_is_commutative(list.len() as int, size);
        lemma_row_digits(c, list.len() as int, size);
        if t.writes(at) {
            let (q, y) = lemma_written(held, after, t, at);
            lemma_lies(requests, sizes, q, y, at);
            assert(requests[q].stores[g].list[y / size - requests[q].stores[g].first] == list[c
                / size]);
            assert(writes_page(requests[q], g, size, list[c / size])) by {
                reveal(writes_page);
            }
            assert(list.contains(list[c / size]));
        } else {
            lemma_not_written(held, after, t, at);
        }
    }
}

// ---------------------------------------------------------------- Cells that are emptied
/// The cells of page `u` of store `g`.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn of_page(g: int, u: u32) -> spec_fn(StoreCell) -> bool {
    |at: StoreCell| at.store == g && at.unit == u as int
}

/// The cells of the pages `list` after the first `done`.
#[verifier::opaque]
pub open spec fn list_cells_after(g: int, size: int, list: Seq<u32>, done: int) -> spec_fn(
    StoreCell,
) -> bool {
    |at: StoreCell|
        exists|c: int| done <= c < list.len() * size && at == #[trigger] cell_of(g, list, c, size)
}

/// Emptied cells of other pages leave a list as it was.
pub proof fn lemma_page_emptied(held: CellContents, u: u32, store: int, l: PagedChain)
    requires
        l.there(held),
        store != l.g || !l.list.contains(u),
    ensures
        l.there(
            |at: StoreCell|
                if of_page(store, u)(at) {
                    None
                } else {
                    held(at)
                },
        ),
{
    let PagedChain { g, size, list, .. } = l;
    reveal(has_cells);
    let after = |at: StoreCell|
        if of_page(store, u)(at) {
            None
        } else {
            held(at)
        };
    assert forall|c: int| 0 <= c < list.len() * size implies #[trigger] after(
        cell_of(g, list, c, size),
    ) == held(cell_of(g, list, c, size)) by {
        lemma_mul_is_commutative(list.len() as int, size);
        lemma_row_digits(c, list.len() as int, size);
        assert(list.contains(list[c / size]));
    }
}

/// **A page whose cells were emptied goes to the end of a list**: a request slot took it.
pub proof fn lemma_page_added(
    held: CellContents,
    u: u32,
    g: int,
    size: int,
    list: Seq<u32>,
    chain: Seq<StepId>,
    done: int,
)
    requires
        has_cells(held, g, size, list, chain, done),
        !list.contains(u),
    ensures
        has_cells(
            |at: StoreCell|
                if of_page(g, u)(at) {
                    None
                } else {
                    held(at)
                },
            g,
            size,
            list.push(u),
            chain,
            done,
        ),
{
    lemma_page_emptied(held, u, g, PagedChain { g, size, list, chain, done });
    reveal(has_cells);
    let after = |at: StoreCell|
        if of_page(g, u)(at) {
            None
        } else {
            held(at)
        };
    let more = list.push(u);
    lemma_mul_inequality(list.len() as int, more.len() as int, size);
    assert forall|c: int| 0 <= c < done implies (#[trigger] chain[c]).0 <= u64::MAX by {
        assert(held(cell_of(g, list, c, size)) == Some(chain[c].0 as u64));
    }
    assert forall|c: int| 0 <= c < more.len() * size implies #[trigger] after(
        cell_of(g, more, c, size),
    ) == (if c < done {
        Some(chain[c].0 as u64)
    } else {
        None
    }) by {
        lemma_mul_is_commutative(more.len() as int, size);
        lemma_row_digits(c, more.len() as int, size);
        if c / size < list.len() {
            assert(cell_of(g, more, c, size) == cell_of(g, list, c, size));
            lemma_place_of_pages(c, list.len() as int, size);
            assert(after(cell_of(g, list, c, size)) == held(cell_of(g, list, c, size))) by {
                assert(list.contains(list[c / size]));
            }
        } else {
            assert(more[c / size] == u);
            lemma_mul_inequality(list.len() as int, c / size, size);
            lemma_mul_is_commutative(size, c / size);
        }
    }
}

/// **Steps are taken back**: only the first `kept` stay, and the cells after them are emptied.
pub proof fn lemma_taken_back(
    held: CellContents,
    g: int,
    size: int,
    list: Seq<u32>,
    chain: Seq<StepId>,
    done: int,
    kept: int,
)
    requires
        has_cells(held, g, size, list, chain, done),
        list.no_duplicates(),
        0 <= kept <= done,
    ensures
        has_cells(
            |at: StoreCell|
                if list_cells_after(g, size, list, kept)(at) {
                    None
                } else {
                    held(at)
                },
            g,
            size,
            list,
            chain,
            kept,
        ),
{
    reveal(has_cells);
    reveal(list_cells_after);
    let after = |at: StoreCell|
        if list_cells_after(g, size, list, kept)(at) {
            None
        } else {
            held(at)
        };
    assert forall|c: int| 0 <= c < kept implies #[trigger] after(cell_of(g, list, c, size)) == held(
        cell_of(g, list, c, size),
    ) by {
        if list_cells_after(g, size, list, kept)(cell_of(g, list, c, size)) {
            let d = choose|d: int|
                kept <= d < list.len() * size && cell_of(g, list, c, size) == #[trigger] cell_of(
                    g,
                    list,
                    d,
                    size,
                );
            lemma_one_place(list, g, size, c, d);
        }
    }
    assert forall|c: int| kept <= c < list.len() * size implies (#[trigger] after(
        cell_of(g, list, c, size),
    )) is None by {
        assert(list_cells_after(g, size, list, kept)(cell_of(g, list, c, size)));
    }
}

/// **The first pages of a list, all full, have the first steps**: what the prefix cache keeps, and
/// what a request that finds them begins with.
pub proof fn lemma_first_pages(
    held: CellContents,
    g: int,
    size: int,
    list: Seq<u32>,
    chain: Seq<StepId>,
    done: int,
    n: int,
)
    requires
        has_cells(held, g, size, list, chain, done),
        0 <= n <= list.len() && n * size <= done,
    ensures
        has_cells(held, g, size, list.take(n), chain.take(n * size), n * size),
{
    reveal(has_cells);
    lemma_mul_nonnegative(n, size);
    assert forall|c: int| 0 <= c < n * size implies #[trigger] held(
        cell_of(g, list.take(n), c, size),
    ) == Some(chain.take(n * size)[c].0 as u64) && chain.take(n * size)[c].0 <= u64::MAX by {
        lemma_mul_is_commutative(n, size);
        lemma_row_digits(c, n, size);
        assert(cell_of(g, list.take(n), c, size) == cell_of(g, list, c, size));
    }
}

/// A chain that goes on with other steps says the same of the first ones.
pub proof fn lemma_chain_goes_on(
    held: CellContents,
    g: int,
    size: int,
    list: Seq<u32>,
    chain: Seq<StepId>,
    more: Seq<StepId>,
    done: int,
)
    requires
        has_cells(held, g, size, list, chain, done),
        done <= more.len() && forall|c: int| 0 <= c < done ==> #[trigger] more[c] == chain[c],
    ensures
        has_cells(held, g, size, list, more, done),
{
    reveal(has_cells);
}

/// A request slot without a page and without a step.
pub proof fn lemma_no_cells(held: CellContents, g: int, size: int, chain: Seq<StepId>)
    requires
        0 < size,
    ensures
        has_cells(held, g, size, Seq::empty(), chain, 0),
{
    reveal(has_cells);
}

// ---------------------------------------------------------------- A store that is read a window
// back
/// How many pages of a request with `old` steps are read by no later step, in a store whose steps
/// read `back` positions, their own among them.
// verus-lint: allow(no-new-open-spec): the number that the block says for a row
pub open spec fn gone(old: int, back: int, size: int) -> int {
    if old <= back {
        0
    } else {
        (old - back) / size
    }
}

/// **What a step reads is there, and it is the right step**: each position that step `x` of a
/// batched request that may go reads lies in the request's list. The cell of an older step holds
/// it; the cell of one of the record's own steps is empty until the record writes it.
pub proof fn lemma_row_reads(
    held: CellContents,
    r: BatchedRequestWithPages,
    sizes: Seq<nat>,
    g: int,
    x: int,
    y: int,
)
    requires
        batched_request_ready(held, r, sizes) && 0 <= g < sizes.len() && 0 < sizes[g],
        r.old <= x < r.chain.len(),
        0 <= y <= x && (r.stores[g].back matches Some(b) ==> x + 1 - b <= y),
    ensures
        ({
            let c = y - r.stores[g].first * sizes[g];
            0 <= c < r.stores[g].list.len() * sizes[g] && held(
                cell_of(g, r.stores[g].list, c, sizes[g] as int),
            ) == if y < r.old {
                Some(r.chain[y].0 as u64)
            } else {
                None
            }
        }),
{
    let size = sizes[g] as int;
    assert(store_may_go(held, r, g, size)) by {
        reveal(batched_request_ready);
    }
    if let Some(b) = r.stores[g].back {
        lemma_pages_read(r.old as int, b as int, size, x, y);
        lemma_mul_inequality(r.stores[g].first as int, gone(r.old as int, b as int, size), size);
    } else {
        lemma_mul_basics(size);
    }
    lemma_place(held, r, sizes, g, y);
}

/// A later place lets no fewer pages go.
pub proof fn lemma_gone_rises(old: int, now: int, back: int, size: int)
    requires
        0 < size && old <= now,
    ensures
        gone(old, back, size) <= gone(now, back, size),
{
    if back < old {
        vstd::arithmetic::div_mod::lemma_div_is_ordered(old - back, now - back, size);
    } else if back < now {
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(now - back, size);
    }
}

/// **The first `k` pages of a list leave**, all full: the others hold what they held.
pub proof fn lemma_pages_leave(held: CellContents, l: PagedChain, first: nat, k: nat)
    requires
        window_cells(held, l.g, l.size, first, l.list, l.chain, l.done),
        k <= l.list.len() && (first + k) * l.size <= l.done,
    ensures
        window_cells(held, l.g, l.size, first + k, l.list.skip(k as int), l.chain, l.done),
{
    let PagedChain { g, size, list, chain, done } = l;
    reveal(has_cells);
    let (off, less) = (first * size, k * size);
    lemma_mul_is_distributive_add_other_way(size, first as int, k as int);
    lemma_mul_nonnegative(first as int, size);
    lemma_mul_nonnegative(k as int, size);
    let (rest, tail) = (list.skip(k as int), chain.skip(off + less));
    lemma_mul_is_distributive_add_other_way(size, rest.len() as int, k as int);
    assert forall|c: int| 0 <= c < rest.len() * size implies #[trigger] cell_of(g, rest, c, size)
        == cell_of(g, list, c + less, size) by {
        lemma_mul_is_commutative(rest.len() as int, size);
        lemma_row_digits(c, rest.len() as int, size);
        lemma_index_after_first(c + less, k, size);
    }
    assert forall|c: int| 0 <= c < done - off - less implies #[trigger] held(
        cell_of(g, rest, c, size),
    ) == Some(tail[c].0 as u64) && tail[c].0 <= u64::MAX by {
        assert(tail[c] == chain.skip(off)[c + less]);
        assert(held(cell_of(g, list, c + less, size)) == Some(chain.skip(off)[c + less].0 as u64));
    }
    assert forall|c: int| done - off - less <= c < rest.len() * size implies (#[trigger] held(
        cell_of(g, rest, c, size),
    )) is None by {
        assert(held(cell_of(g, list, c + less, size)) is None);
    }
}

/// A list that no page has left is one with `first` 0.
pub proof fn lemma_none_left(
    held: CellContents,
    g: int,
    size: int,
    list: Seq<u32>,
    chain: Seq<StepId>,
    done: int,
)
    ensures
        has_cells(held, g, size, list, chain, done) <==> window_cells(
            held,
            g,
            size,
            0,
            list,
            chain,
            done,
        ),
{
    reveal(has_cells);
    assert(chain.skip(0) =~= chain);
}

/// `gone`, for the host: the number that the block gives for a batched request.
pub fn pages_gone(old: u64, back: u32, size: u32) -> (n: u64)
    requires
        size > 0,
    ensures
        n == gone(old as int, back as int, size as int),
{
    if old <= back as u64 {
        0
    } else {
        (old - back as u64) / size as u64
    }
}

/// **Pages that were kept one by one are a list again**: the page that has the next steps of the
/// same chain is put after the last page of the list. A request begins with such a list where the
/// prefix cache kept the last pages of a store.
pub proof fn lemma_page_joins(
    held: CellContents,
    g: int,
    size: int,
    first: nat,
    list: Seq<u32>,
    chain: Seq<StepId>,
    u: u32,
)
    requires
        window_cells(held, g, size, first, list, chain, (first + list.len()) * size),
        window_cells(
            held,
            g,
            size,
            first + list.len(),
            seq![u],
            chain,
            (first + list.len() + 1) * size,
        ),
    ensures
        window_cells(held, g, size, first, list.push(u), chain, (first + list.len() + 1) * size),
{
    reveal(has_cells);
    let (n, off) = (list.len() as int, first * size);
    let (more, mid, tail) = (list.push(u), (first + n) * size, chain.skip(first * size));
    let last = chain.skip(mid);
    lemma_mul_is_distributive_add_other_way(size, first as int, n);
    lemma_mul_is_distributive_add_other_way(size, first + n, 1);
    lemma_mul_is_distributive_add_other_way(size, n, 1);
    lemma_mul_nonnegative(first as int, size);
    lemma_mul_nonnegative(n, size);
    assert forall|c: int| 0 <= c < n * size + size implies #[trigger] held(
        cell_of(g, more, c, size),
    ) == Some(tail[c].0 as u64) && tail[c].0 <= u64::MAX by {
        lemma_mul_is_commutative(n + 1, size);
        lemma_row_digits(c, n + 1, size);
        if c < n * size {
            lemma_mul_is_commutative(n, size);
            lemma_row_digits(c, n, size);
            assert(cell_of(g, more, c, size) == cell_of(g, list, c, size));
            assert(held(cell_of(g, list, c, size)) == Some(tail[c].0 as u64));
        } else {
            let d = c - n * size;
            lemma_index_after_first(c, n as nat, size);
            vstd::arithmetic::div_mod::lemma_basic_div(d, size);
            assert(cell_of(g, more, c, size) == cell_of(g, seq![u], d, size));
            assert(last[d] == tail[c]);
            assert(held(cell_of(g, seq![u], d, size)) == Some(last[d].0 as u64));
        }
    }
}

} // verus!
