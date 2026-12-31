//! **Which record wrote each held cell** of the session's memory: its last writer.
//!
//! A cell (store, unit, cell in the unit) that holds a step has an origin: the record that wrote
//! it, a batched request of that record and a position of the request's chain, such that this
//! position is one of the record's new steps, the request lists the cell's unit for the position's
//! page, and the chain has the step there. No later record has a new step in that cell. So for a
//! later record that reads the cell it is known, without a search, which record's exit fact speaks
//! of its bytes, also after the unit was freed and given to another request.
//!
//! This speaks of tables only, not of bytes. A cell gets its step when its record is linked, after
//! everything that could refuse the record has passed; from there only the device can fail, which
//! ends the session. So a refused record, or a client that leaves before its record is submitted,
//! leaves no step in a cell and nothing to say here.
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// A cell of the session's memory: the store, the unit and the cell in the unit.
pub ghost struct StoreCell {
    /// The store.
    pub store: int,
    /// The unit.
    pub unit: int,
    /// The cell in the unit.
    pub cell: int,
}

/// One batched request of a record's batch: its request's chain, the record's steps included, and
/// how many came before them.
pub ghost struct BatchedRequestChain {
    /// The chain.
    pub chain: Seq<StepId>,
    /// The number of older steps.
    pub old: nat,
}

/// What a submitted invocation took of the tables: its batched requests, and which unit each lists
/// for each page of a store.
pub ghost struct InvocationCellUse {
    /// The batched requests, by batch index.
    pub requests: Seq<BatchedRequestChain>,
    /// `unit(store, batch index, page)`. Below 0: the batched request does not list the page, for
    /// example because the page left the store's window.
    pub unit: spec_fn(int, int, int) -> int,
    /// The cells of a unit, by store.
    pub cells: spec_fn(int) -> int,
    /// The record copies: its batched requests say what it brings or reads, and no step ran.
    pub is_copy: bool,
    /// The record leaves its new steps in the pages. That is so of its plan, not of its batch: a
    /// plan that only reads pages leaves none, whatever rows the record ran.
    pub leaves: bool,
}

impl InvocationCellUse {
    /// The same batched requests, taken by a record that copies.
    // verus-lint: allow(no-new-open-spec): one field of an entry
    pub open spec fn copied(self) -> InvocationCellUse {
        InvocationCellUse { is_copy: true, ..self }
    }

    /// The same batched requests, taken by a record that leaves none of their steps in the pages.
    // verus-lint: allow(no-new-open-spec): one field of an entry
    pub open spec fn reading(self) -> InvocationCellUse {
        InvocationCellUse { leaves: false, ..self }
    }

    /// Position `x` of batched request `s` lies in cell `at`: its page's unit, and its place in the
    /// page. In a page that left the store's window it lies nowhere.
    // verus-lint: allow(no-new-open-spec): the cell of a position, which the join and the coverage child read
    pub open spec fn lies(self, s: int, x: int, at: StoreCell) -> bool {
        let c = (self.cells)(at.store);
        c > 0 && (self.unit)(at.store, s, x / c) == at.unit && at.unit >= 0 && x % c == at.cell
    }

    /// Position `x` of batched request `s` is one of the record's new steps, which it leaves in its
    /// cell.
    // verus-lint: allow(no-new-open-spec): the range of a record's new steps, which the join and the coverage child read
    pub open spec fn is_new_step(self, s: int, x: int) -> bool {
        self.leaves && 0 <= s < self.requests.len() && self.requests[s].old <= x
            < self.requests[s].chain.len()
    }

    /// The record has a new step in cell `at`.
    #[verifier::opaque]
    pub open spec fn writes(self, at: StoreCell) -> bool {
        exists|s: int, x: int| self.is_new_step(s, x) && #[trigger] self.lies(s, x, at)
    }
}

/// Where a cell's step was written: the record, its batched request, and the position in the
/// request's chain.
pub ghost struct StepOrigin {
    /// The record.
    pub record: int,
    /// The batch index of the batched request.
    pub batch_index: int,
    /// The position in the chain of the batched request.
    pub at: int,
}

/// Which step each cell holds a value of.
pub type CellContents = spec_fn(StoreCell) -> Option<u64>;

// ---------------------------------------------------------------- The statement
/// `o` is the origin of cell `at`, which holds step `p`, among the first `n` records of `l`: record
/// `o.record` wrote it as a new step, and no record since has a new step there.
#[verifier::opaque]
pub open spec fn origin_ok(
    l: Seq<InvocationCellUse>,
    n: int,
    at: StoreCell,
    p: u64,
    o: StepOrigin,
) -> bool {
    &&& 0 <= o.record < n <= l.len()
    &&& l[o.record].is_new_step(o.batch_index, o.at) && l[o.record].lies(o.batch_index, o.at, at)
    &&& l[o.record].requests[o.batch_index].chain[o.at] == StepId(p as nat)
    &&& forall|m: int| o.record < m < n ==> !(#[trigger] l[m]).writes(at)
}

/// **Every held cell has an origin** among the first `n` records.
#[verifier::opaque]
pub open spec fn origins_ok(l: Seq<InvocationCellUse>, n: int, held: CellContents) -> bool {
    forall|at: StoreCell|
        #![trigger held(at)]
        held(at) matches Some(p) ==> exists|o: StepOrigin| #[trigger] origin_ok(l, n, at, p, o)
}

/// The cell of each step that a request had before record `t` holds that step, in store `g`.
#[verifier::opaque]
pub open spec fn older_steps_held(held: CellContents, t: InvocationCellUse, g: int) -> bool {
    forall|s: int, x: int, at: StoreCell|
        0 <= s < t.requests.len() && 0 <= x < t.requests[s].old && at.store == g
            && #[trigger] t.lies(s, x, at) ==> (held(at) matches Some(p) && t.requests[s].chain[x]
            == StepId(p as nat))
}

/// Every cell in which record `t` has a new step holds none before.
#[verifier::opaque]
pub open spec fn new_empty(held: CellContents, t: InvocationCellUse) -> bool {
    forall|at: StoreCell| #[trigger] t.writes(at) ==> held(at) is None
}

/// **Record `k` of `l` read what the records before it had left**: when it was linked, the cells
/// held `held`, where each step had its last writer among those records, and the older steps of the
/// record's requests were in their cells. The cells of its new steps were empty, so none of them is
/// a cell that a batched request of the record reads (`lemma_new_cell_apart`).
#[verifier::opaque]
pub open spec fn sourced(l: Seq<InvocationCellUse>, k: int) -> bool {
    exists|held: CellContents| #[trigger]
        origins_ok(l.take(k), k, held) && (forall|g: int| #[trigger]
            older_steps_held(held, l[k], g)) && new_empty(held, l[k])
}

/// Every record of `l` read what the records before it had left (`sourced`).
#[verifier::opaque]
pub open spec fn all_sourced(l: Seq<InvocationCellUse>) -> bool {
    forall|k: int| 0 <= k < l.len() ==> #[trigger] sourced(l, k)
}

/// What a record without a batched request takes, such as the load or an update of the block table.
/// `cells`: as in the session's other records.
// verus-lint: allow(no-new-open-spec): a record without rows, which the session's list and its reader both name
pub open spec fn nothing_taken(cells: spec_fn(int) -> int) -> InvocationCellUse {
    InvocationCellUse {
        requests: Seq::empty(),
        unit: |g: int, s: int, q: int| 0,
        cells,
        is_copy: false,
        leaves: true,
    }
}

/// `l`, filled up to number `n` with records without a batched request: so an entry's place in the
/// list is its record's number.
// verus-lint: allow(no-new-open-spec): the list that the session keeps, by record number
pub open spec fn padded(l: Seq<InvocationCellUse>, n: int, cells: spec_fn(int) -> int) -> Seq<
    InvocationCellUse,
> {
    if l.len() < n {
        l + Seq::new((n - l.len()) as nat, |i: int| nothing_taken(cells))
    } else {
        l
    }
}

// ---------------------------------------------------------------- What keeps it
/// `after` has no step in a cell that `before` did not have there: cells were freed, or units
/// taken, split and joined.
#[verifier::opaque]
pub open spec fn no_steps_added(before: CellContents, after: CellContents) -> bool {
    forall|at: StoreCell| #![trigger after(at)] after(at) is Some ==> after(at) == before(at)
}

/// Record `t` was linked: each cell that one of its new steps lies in holds that step, and every
/// other cell what it held.
#[verifier::opaque]
pub open spec fn cells_updated_by_record(
    before: CellContents,
    after: CellContents,
    t: InvocationCellUse,
) -> bool {
    &&& forall|at: StoreCell| #![trigger after(at)] !t.writes(at) ==> after(at) == before(at)
    &&& forall|at: StoreCell|
        #![trigger after(at)]
        t.writes(at) && after(at) is Some ==> exists|s: int, x: int|
            t.is_new_step(s, x) && #[trigger] t.lies(s, x, at) && t.requests[s].chain[x] == StepId(
                after(at)->0 as nat,
            )
}

/// In a new session's empty list every record is `sourced`.
pub proof fn lemma_none_sourced(held: CellContents)
    requires
        forall|at: StoreCell| (#[trigger] held(at)) is None,
    ensures
        origins_ok(Seq::<InvocationCellUse>::empty(), 0, held),
        all_sourced(Seq::<InvocationCellUse>::empty()),
{
    lemma_origins_start(Seq::empty(), held);
    reveal(all_sourced);
}

/// Nothing is held at the start, so nothing needs an origin.
pub proof fn lemma_origins_start(l: Seq<InvocationCellUse>, held: CellContents)
    requires
        forall|at: StoreCell| (#[trigger] held(at)) is None,
    ensures
        origins_ok(l, 0, held),
{
    reveal(origins_ok);
}

/// After units were freed, taken, split or joined, every held cell still has its origin.
pub proof fn lemma_origins_less(
    l: Seq<InvocationCellUse>,
    n: int,
    before: CellContents,
    after: CellContents,
)
    requires
        origins_ok(l, n, before),
        no_steps_added(before, after),
    ensures
        origins_ok(l, n, after),
{
    reveal(origins_ok);
    reveal(no_steps_added);
    assert forall|at: StoreCell| #![trigger after(at)] after(at) is Some implies exists|
        o: StepOrigin,
    | #[trigger]
        origin_ok(l, n, at, after(at)->0, o) by {
        assert(after(at) == before(at));
    }
}

/// **One more record**: its new steps' cells have it as their origin, and the others keep theirs.
pub proof fn lemma_origins_linked(
    l: Seq<InvocationCellUse>,
    t: InvocationCellUse,
    before: CellContents,
    after: CellContents,
)
    requires
        origins_ok(l, l.len() as int, before),
        cells_updated_by_record(before, after, t),
    ensures
        origins_ok(l.push(t), l.len() as int + 1, after),
{
    reveal(origins_ok);
    reveal(origin_ok);
    reveal(cells_updated_by_record);
    let (n, k) = (l.len() as int, l.push(t));
    assert(k[n] == t);
    assert forall|at: StoreCell| #![trigger after(at)] after(at) is Some implies exists|
        o: StepOrigin,
    | #[trigger]
        origin_ok(k, n + 1, at, after(at)->0, o) by {
        let p = after(at)->0;
        if t.writes(at) {
            let (s, x) = choose|s: int, x: int|
                t.is_new_step(s, x) && #[trigger] t.lies(s, x, at) && t.requests[s].chain[x]
                    == StepId(p as nat);
            assert(origin_ok(k, n + 1, at, p, StepOrigin { record: n, batch_index: s, at: x }));
        } else {
            assert(before(at) == Some(p));
            let o = choose|o: StepOrigin| #[trigger] origin_ok(l, n, at, p, o);
            assert(k[o.record] == l[o.record]);
            assert forall|m: int| o.record < m < n + 1 implies !(#[trigger] k[m]).writes(at) by {
                if m < n {
                    assert(k[m] == l[m]);
                }
            }
            assert(origin_ok(k, n + 1, at, p, o));
        }
    }
}

/// Records without a batched request leave every origin as it is.
pub proof fn lemma_origins_longer(
    l: Seq<InvocationCellUse>,
    m: Seq<InvocationCellUse>,
    held: CellContents,
)
    requires
        origins_ok(l, l.len() as int, held),
        l.is_prefix_of(m),
        forall|n: int| l.len() <= n < m.len() ==> (#[trigger] m[n]).requests.len() == 0,
    ensures
        origins_ok(m, m.len() as int, held),
{
    reveal(origins_ok);
    reveal(origin_ok);
    let (n, k) = (l.len() as int, m.len() as int);
    assert forall|at: StoreCell| #![trigger held(at)] held(at) is Some implies exists|o: StepOrigin|
     #[trigger]
        origin_ok(m, k, at, held(at)->0, o) by {
        let p = held(at)->0;
        let o = choose|o: StepOrigin| #[trigger] origin_ok(l, n, at, p, o);
        assert(m[o.record] == l[o.record]);
        assert forall|r: int| o.record < r < k implies !(#[trigger] m[r]).writes(at) by {
            if r < n {
                assert(m[r] == l[r]);
            } else {
                reveal(InvocationCellUse::writes);
            }
        }
        assert(origin_ok(m, k, at, p, o));
    }
}

/// A record that is `sourced` stays so when the list grows.
proof fn lemma_sourced_kept(l: Seq<InvocationCellUse>, m: Seq<InvocationCellUse>, k: int)
    requires
        sourced(l, k),
        l.is_prefix_of(m),
        0 <= k < l.len(),
    ensures
        sourced(m, k),
{
    reveal(sourced);
    assert(m.take(k) =~= l.take(k));
    assert(m[k] == l[k]);
}

/// **Records without a batched request, up to number `n`**, change nothing.
pub proof fn lemma_padded(
    l: Seq<InvocationCellUse>,
    n: int,
    cells: spec_fn(int) -> int,
    held: CellContents,
)
    requires
        origins_ok(l, l.len() as int, held),
        all_sourced(l),
    ensures
        origins_ok(padded(l, n, cells), padded(l, n, cells).len() as int, held),
        all_sourced(padded(l, n, cells)),
{
    let m = padded(l, n, cells);
    assert(l.is_prefix_of(m)) by {
        assert(m.take(l.len() as int) =~= l);
    }
    lemma_origins_longer(l, m, held);
    reveal(all_sourced);
    assert forall|k: int| 0 <= k < m.len() implies #[trigger] sourced(m, k) by {
        if k < l.len() {
            assert(sourced(l, k));
            lemma_sourced_kept(l, m, k);
        } else {
            assert(l.is_prefix_of(m.take(k))) by {
                assert(m.take(k).take(l.len() as int) =~= l);
            }
            lemma_origins_longer(l, m.take(k), held);
            assert forall|g: int| #[trigger] older_steps_held(held, m[k], g) by {
                reveal(older_steps_held);
            }
            assert(new_empty(held, m[k])) by {
                reveal(new_empty);
                reveal(InvocationCellUse::writes);
            }
            reveal(sourced);
        }
    }
}

/// **One more record, which has batched requests**: it read what the records before had left, and
/// afterwards the cells hold its steps.
pub proof fn lemma_record_sourced(
    l: Seq<InvocationCellUse>,
    t: InvocationCellUse,
    before: CellContents,
    after: CellContents,
)
    requires
        origins_ok(l, l.len() as int, before),
        all_sourced(l),
        forall|g: int| #[trigger] older_steps_held(before, t, g),
        new_empty(before, t),
        cells_updated_by_record(before, after, t),
    ensures
        origins_ok(l.push(t), l.len() as int + 1, after),
        all_sourced(l.push(t)),
{
    lemma_origins_linked(l, t, before, after);
    let m = l.push(t);
    reveal(all_sourced);
    assert forall|k: int| 0 <= k < m.len() implies #[trigger] sourced(m, k) by {
        if k < l.len() {
            assert(sourced(l, k));
            lemma_sourced_kept(l, m, k);
        } else {
            assert(m.take(k) =~= l);
            assert(m[k] == t);
            reveal(sourced);
        }
    }
}

/// The list `l` whose last record copies.
// verus-lint: allow(no-new-open-spec): one field of the last entry
pub open spec fn with_last_marked_copy(l: Seq<InvocationCellUse>) -> Seq<InvocationCellUse> {
    l.update(l.len() - 1, l.last().copied())
}

/// **Marking a record as one that copies moves none of its steps**: it writes the same cells.
pub proof fn lemma_copied_writes(t: InvocationCellUse)
    ensures
        forall|at: StoreCell| #[trigger] t.copied().writes(at) == t.writes(at),
{
    reveal(InvocationCellUse::writes);
    let c = t.copied();
    assert forall|at: StoreCell| #[trigger] c.writes(at) == t.writes(at) by {
        if t.writes(at) {
            let (s, x) = choose|s: int, x: int| t.is_new_step(s, x) && #[trigger] t.lies(s, x, at);
            assert(c.is_new_step(s, x) && c.lies(s, x, at));
        }
        if c.writes(at) {
            let (s, x) = choose|s: int, x: int| c.is_new_step(s, x) && #[trigger] c.lies(s, x, at);
            assert(t.is_new_step(s, x) && t.lies(s, x, at));
        }
    }
}

/// Marking the last record as one that copies leaves the origins of the cells the same.
proof fn lemma_copied_origins(l: Seq<InvocationCellUse>, held: CellContents)
    requires
        l.len() > 0 && origins_ok(l, l.len() as int, held),
    ensures
        origins_ok(with_last_marked_copy(l), l.len() as int, held),
{
    let (m, n) = (with_last_marked_copy(l), l.len() as int);
    reveal(origins_ok);
    reveal(origin_ok);
    lemma_copied_writes(l.last());
    assert forall|at: StoreCell| #![trigger held(at)] held(at) is Some implies exists|o: StepOrigin|
     #[trigger]
        origin_ok(m, n, at, held(at)->0, o) by {
        let p = held(at)->0;
        let o = choose|o: StepOrigin| #[trigger] origin_ok(l, n, at, p, o);
        assert(m[o.record] == l[o.record] || m[o.record] == l[o.record].copied());
        assert(m[o.record].is_new_step(o.batch_index, o.at) && m[o.record].lies(
            o.batch_index,
            o.at,
            at,
        ));
        assert forall|r: int| o.record < r < n implies !(#[trigger] m[r]).writes(at) by {
            assert(!l[r].writes(at));
        }
        assert(origin_ok(m, n, at, p, o));
    }
}

/// Marking the last record as one that copies leaves every record `sourced`, and every held cell
/// with an origin.
pub proof fn lemma_last_copied(l: Seq<InvocationCellUse>, held: CellContents)
    requires
        l.len() > 0 && origins_ok(l, l.len() as int, held) && all_sourced(l),
    ensures
        origins_ok(with_last_marked_copy(l), l.len() as int, held) && all_sourced(
            with_last_marked_copy(l),
        ),
{
    let (m, n) = (with_last_marked_copy(l), l.len() as int);
    lemma_copied_origins(l, held);
    lemma_copied_writes(l.last());
    reveal(all_sourced);
    assert forall|k: int| 0 <= k < m.len() implies #[trigger] sourced(m, k) by {
        assert(sourced(l, k));
        assert(m.take(k) =~= l.take(k));
        reveal(sourced);
        let was = choose|was: CellContents| #[trigger]
            origins_ok(l.take(k), k, was) && (forall|g: int| #[trigger]
                older_steps_held(was, l[k], g)) && new_empty(was, l[k]);
        assert forall|g: int| #[trigger] older_steps_held(was, m[k], g) by {
            assert(older_steps_held(was, l[k], g));
            reveal(older_steps_held);
            assert forall|s: int, x: int, at: StoreCell|
                0 <= s < m[k].requests.len() && 0 <= x < m[k].requests[s].old && at.store == g
                    && #[trigger] m[k].lies(s, x, at) implies (was(at) matches Some(p)
                && m[k].requests[s].chain[x] == StepId(p as nat)) by {
                assert(l[k].lies(s, x, at));
            }
        }
        assert(new_empty(was, m[k])) by {
            reveal(new_empty);
            assert(forall|at: StoreCell| #[trigger] m[k].writes(at) == l[k].writes(at));
        }
        assert(origins_ok(m.take(k), k, was));
    }
}

/// After a record that copies, the cells hold what they would hold after a record that runs the
/// same steps.
pub proof fn lemma_copied_into(before: CellContents, after: CellContents, t: InvocationCellUse)
    requires
        cells_updated_by_record(before, after, t),
    ensures
        cells_updated_by_record(before, after, t.copied()),
{
    reveal(cells_updated_by_record);
    let c = t.copied();
    lemma_copied_writes(t);
    assert forall|at: StoreCell| #![trigger after(at)] !c.writes(at) implies after(at) == before(
        at,
    ) by {
        assert(!t.writes(at));
    }
    assert forall|at: StoreCell|
        #![trigger after(at)]
        c.writes(at) && after(at) is Some implies exists|s: int, x: int|
        c.is_new_step(s, x) && #[trigger] c.lies(s, x, at) && c.requests[s].chain[x] == StepId(
            after(at)->0 as nat,
        ) by {
        assert(t.writes(at));
        let (s, x) = choose|s: int, x: int|
            t.is_new_step(s, x) && #[trigger] t.lies(s, x, at) && t.requests[s].chain[x] == StepId(
                after(at)->0 as nat,
            );
        assert(c.lies(s, x, at) && c.is_new_step(s, x));
    }
}

// ---------------------------------------------------------------- What a reader gets
/// **A new step of a record is in no cell that holds an older step of one of its batched
/// requests**: the older step was there when the record was linked, and the new one's cell was
/// empty.
pub proof fn lemma_new_cell_apart(
    l: Seq<InvocationCellUse>,
    k: int,
    new: (int, int),
    old: (int, int),
    at: StoreCell,
)
    requires
        sourced(l, k),
        l[k].is_new_step(new.0, new.1) && l[k].lies(new.0, new.1, at),
        0 <= old.0 < l[k].requests.len() && 0 <= old.1 < l[k].requests[old.0].old,
    ensures
        !l[k].lies(old.0, old.1, at),
{
    reveal(sourced);
    reveal(new_empty);
    reveal(older_steps_held);
    let held = choose|held: CellContents| #[trigger]
        origins_ok(l.take(k), k, held) && (forall|g: int| #[trigger]
            older_steps_held(held, l[k], g)) && new_empty(held, l[k]);
    assert(l[k].writes(at)) by {
        reveal(InvocationCellUse::writes);
    }
    assert(older_steps_held(held, l[k], at.store));
}

/// Control: two batched requests that both list unit 5 of a store with 4 cells a unit. Request 0
/// has an older step in cell 0 of it, and the one new step of request 1 goes to the same cell. No
/// memory before the record allows it.
proof fn test_new_step_over_an_older_one(
    l: Seq<InvocationCellUse>,
    k: int,
    a: StepId,
    b: StepId,
    c: StepId,
)
    requires
        0 <= k < l.len(),
        l[k] == (InvocationCellUse {
            requests: seq![
                BatchedRequestChain { chain: seq![a, b], old: 1 },
                BatchedRequestChain { chain: seq![c], old: 0 },
            ],
            unit: |g: int, s: int, q: int| 5,
            cells: |g: int| 4,
            is_copy: false,
            leaves: true,
        }),
    ensures
        !sourced(l, k),
{
    let at = StoreCell { store: 0, unit: 5, cell: 0 };
    assert(0int / 4 == 0 && 0int % 4 == 0);
    if sourced(l, k) {
        assert(l[k].is_new_step(1, 0) && l[k].lies(1, 0, at) && l[k].lies(0, 0, at));
        lemma_new_cell_apart(l, k, (1, 0), (0, 0), at);
    }
}

/// **A reader's cell**: where the cell of position `x` of batched request `s` of a new record `t`
/// holds the step that its chain has there, that cell has an origin among the records before.
pub proof fn lemma_origin_of(
    l: Seq<InvocationCellUse>,
    held: CellContents,
    t: InvocationCellUse,
    s: int,
    x: int,
    at: StoreCell,
) -> (o: StepOrigin)
    requires
        origins_ok(l, l.len() as int, held),
        t.lies(s, x, at),
        held(at) matches Some(p) && t.requests[s].chain[x] == StepId(p as nat),
    ensures
        0 <= o.record < l.len(),
        l[o.record].is_new_step(o.batch_index, o.at),
        l[o.record].lies(o.batch_index, o.at, at),
        l[o.record].requests[o.batch_index].chain[o.at] == t.requests[s].chain[x],
        forall|m: int| o.record < m < l.len() ==> !(#[trigger] l[m]).writes(at),
{
    reveal(origins_ok);
    reveal(origin_ok);
    let p = held(at)->0;
    choose|o: StepOrigin| #[trigger] origin_ok(l, l.len() as int, at, p, o)
}

/// If position `x` of two batched requests lies in the same cell, both list the cell's unit for the
/// same page: the reader's entry for the page is the writer's.
pub proof fn lemma_same_page(
    a: InvocationCellUse,
    b: InvocationCellUse,
    r: int,
    s: int,
    x: int,
    at: StoreCell,
)
    requires
        a.lies(r, x, at),
        b.lies(s, x, at),
        (a.cells)(at.store) == (b.cells)(at.store),
    ensures
        (a.unit)(at.store, r, x / (a.cells)(at.store)) == (b.unit)(
            at.store,
            s,
            x / (b.cells)(at.store),
        ),
{
}

} // verus!
