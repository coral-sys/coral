//! **A pinned attention that stores the step's rows itself**: what is asked of such a kernel, and
//! that its call then stands where our own store and the reading call stand.
//!
//! The kernel takes the queries, the step's keys and values, the pool, and the three tables; it
//! gives the rows and the pool, in the pool's place. It is given no slots: it finds the place of a
//! row from its request's list of pages, length and first row.
//!
//! **Two hypotheses, each proved of no kernel**, and never an assumption in code:
//! - `kernel_stores`, of the pool that comes back. An element that lies at no row's place is the
//!   one that was there, to the bit. One at the place of a row holds, read as a float, the number
//!   that the kernel was given for that row. Of a row whose number is not known nothing is said
//!   there, but that it is written to its own place alone. Rows that are no request's, and requests
//!   without rows, write nothing.
//! - `kernel_attends_behind`: what `kernel_attends` says, with the pool that comes back as the pool
//!   that is read.
//!
//! **A number below the smallest normal one may be 0 in the pool of a chip.** That is a rounding,
//! as at every operator here: the exact reading has the number itself, never 0 in its place, and
//! what a chip makes of it is claimed nowhere. In the other reading a float is not known, so there
//! the first hypothesis says nothing of the new places. Of the old places it says the same in both.
//!
//! What each may rest on is said by the places of the lists. That these facts are the launch's own,
//! which speak of slots, is `lemma_places_from_slots`. With them the pool that comes back is,
//! element by element, what our own store leaves (`lemma_stands_behind`).
//!
//! **Why the second asks more than the first** (`no_place_was_there`): the kernel goes request by
//! request. Where one writes a position that another has from an earlier step, the pool is still
//! right, but the other may have been read before the write. `lemma_a_shared_position` says what
//! the second hypothesis would claim there: that the reader saw the writer's new row. A chip showed
//! the opposite (three wrong rows of 38 questions, one page shared). So without that premise the
//! hypothesis is false.
#[cfg(verus_keep_ghost)]
use crate::calls::{
    believed::{is_listed, is_listed_with, lemma_listed_with, listing_of},
    PinnedCall, PinnedKernel,
};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
use crate::meaning::ops::HloValue;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{attended::stands_behind, attention::*, rows::cell, store::*};
use crate::proofs::attention::PagedSizes;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod_converse, lemma_mod_bound};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The call
/// What one chip gives the kernel, in the kernel's order: the queries `[rows, heads, dim]`, the
/// step's keys and its values `[rows, 1, dim]`, the pool `[pages, page, 1, 2, dim]` in integers,
/// and the tables `[requests, listed]`, `[requests]` and `[requests + 1]`.
pub ghost struct StoringCall {
    /// The kernel's sizes.
    pub z: PagedSizes,
    /// The operands.
    pub xs: Seq<HloValue>,
    /// The chip.
    pub chip: int,
}

impl StoringCall {
    /// The call that only reads, over `pool`, by the same tables.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn over(self, pool: HloValue) -> PagedCall {
        PagedCall {
            z: self.z,
            xs: seq![self.xs[0], pool, self.xs[4], self.xs[5], self.xs[6]],
            chip: self.chip,
        }
    }

    /// The same over the pool as it is given.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn before(self) -> PagedCall {
        self.over(self.xs[3])
    }

    /// And over the pool that kernel `k` gives back.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn behind(self, w: RunStart, k: PinnedKernel) -> PagedCall {
        self.over(HloValue { ty: self.xs[3].ty, at: (w.kernels)(k, self.xs, 1) })
    }

    /// Element `i` of the pool that comes back.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn left(self, w: RunStart, k: PinnedKernel, i: HloIndex) -> HloNum {
        (w.kernels)(k, self.xs, 1)(self.chip, i)
    }

    /// Number `e` of head `h` of what the kernel gives row `t`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn given(self, w: RunStart, k: PinnedKernel, t: int, h: int, e: int) -> HloNum {
        (w.kernels)(k, self.xs, 0)(self.chip, seq![t, h, e])
    }

    /// The place of position `j` of request `r`: its page, and where in the page.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn place(self, r: int, j: int) -> (int, int) {
        (self.before().listed(r, j / self.z.page), j % self.z.page)
    }

    /// The place of row `t` of request `r`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn place_of_row(self, t: int, r: int) -> (int, int) {
        self.place(r, self.before().position(t, r))
    }

    /// How many positions request `r` has from earlier steps.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn had(self, r: int) -> int {
        self.before().position(self.before().start(r), r)
    }

    /// Number `e` of row `t`'s key (`half` 0) or value (1), as the kernel is given it.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn new_number(self, half: int, t: int, e: int) -> HloNum {
        (self.xs[1 + half].at)(self.chip, seq![t, 0, e])
    }

    /// Element `i` of the pool is at the place of row `t` of request `r`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn is_at(self, t: int, r: int, i: HloIndex) -> bool {
        self.before().is_row_of(t, r) && self.place_of_row(t, r) == (i[0], i[1])
    }

    /// No two rows of the step have one place.
    #[verifier::opaque]
    pub open spec fn no_place_twice(self) -> bool {
        forall|t: int, r: int, u: int, s: int|
            #![trigger self.place_of_row(t, r), self.place_of_row(u, s)]
            self.before().is_row_of(t, r) && self.before().is_row_of(u, s) && t != u
                ==> self.place_of_row(t, r) != self.place_of_row(u, s)
    }

    /// No row's place is that of a position which a request **with rows** had before the step. Of a
    /// request without rows nothing is read.
    #[verifier::opaque]
    pub open spec fn no_place_was_there(self) -> bool {
        forall|t: int, r: int, s: int, j: int|
            #![trigger self.place_of_row(t, r), self.place(s, j)]
            self.before().is_row_of(t, r) && 0 <= s < self.z.requests && self.before().start(s)
                < self.before().start(s + 1) && 0 <= j < self.had(s) ==> self.place_of_row(t, r)
                != self.place(s, j)
    }

    /// The operands are of the types that the pinned call has.
    #[verifier::opaque]
    pub open spec fn typed(self, call: PinnedCall) -> bool {
        &&& self.xs.len() == call.inputs@.len()
        &&& forall|i: int|
            0 <= i < self.xs.len() ==> (#[trigger] self.xs[i]).ty == call.inputs@[i].spec()
    }
}

/// **The kernel is one that stores and attends**, by its role, and takes the arrays of an attention
/// of these sizes, with the operator's own scale. So nothing is ever believed of another kernel
/// that has seven such operands (`lemma_of_another_role_nothing_is_said`). It reads no type of a
/// result: which these are is asked where the call is written.
#[verifier::opaque]
pub open spec fn is_storing(call: PinnedCall, z: PagedSizes) -> bool {
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    &&& call.role is AttendPaged
    &&& 0 < z.heads && 0 < z.dim && 0 < z.page
    &&& shapes == seq![
        seq![z.rows, z.heads, z.dim],
        seq![z.rows, 1, z.dim],
        seq![z.rows, 1, z.dim],
        seq![z.pages, z.page, 1, 2, z.dim],
        seq![z.requests, z.listed],
        seq![z.requests],
        seq![z.requests + 1],
    ]
    &&& call.inputs@[1].spec().element == Element::Bf16 && call.inputs@[2].spec().element
        == Element::Bf16 && call.inputs@[3].spec().element == Element::U16
    &&& call.constants@.len() == 1 && call.constants@[0].0@ == "score_scale_squared"@
        && call.constants@[0].1 * z.dim == call.constants@[0].2 && 0 < call.constants@[0].2
}

// ---------------------------------------------------------------- What is believed
/// What is asked before anything is said of element `i` = `[page, position, 0, half, number]` of
/// the pool that comes back: the call is a listed kernel's, on a chip of the run, with tables as
/// the contract asks, and no two rows have one place.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn may_store(
    x: StoringCall,
    w: RunStart,
    call: PinnedCall,
    live: int,
    i: HloIndex,
) -> bool {
    &&& is_listed_with(call.kernel(), x.z.dim) && is_storing(call, x.z)
    &&& x.typed(call) && 0 <= x.chip < w.chips
    &&& x.before().tables_right(live) && x.no_place_twice() && inside(x.xs[3].ty.shape, i)
}

/// **The half that the bytes of a launch rest on**: where no row of a request has the place, the
/// element is the one that was there, to the bit. So the kernel writes at the rows' places alone,
/// and for a row that is no request's, or a request without rows, nowhere.
#[verifier::opaque]
pub open spec fn kernel_keeps_the_rest(w: RunStart, call: PinnedCall) -> bool {
    forall|x: StoringCall, live: int, i: HloIndex|
        #![trigger x.before().tables_right(live), x.left(w, call.kernel(), i)]
        may_store(x, w, call, live, i) && (forall|t: int, r: int| !#[trigger] x.is_at(t, r, i))
            ==> x.left(w, call.kernel(), i) == (x.xs[3].at)(x.chip, i)
}

/// **The half about numbers**: at the place of a row the element holds, read as a float, the number
/// that the kernel was given for that row, if it is known.
#[verifier::opaque]
pub open spec fn kernel_stores_numbers(w: RunStart, call: PinnedCall) -> bool {
    forall|x: StoringCall, live: int, i: HloIndex, t: int, r: int|
        #![trigger x.before().tables_right(live), x.left(w, call.kernel(), i), x.is_at(t, r, i)]
        may_store(x, w, call, live, i) && x.is_at(t, r, i) ==> (x.new_number(
            i[3],
            t,
            i[4],
        ) matches HloNum::Real(n) ==> x.left(w, call.kernel(), i) == HloNum::Held(Element::Bf16, n))
}

/// **Believed of the pinned kernel `call`, in both readings, that of the exact reals and the one
/// that knows no float: it stores the step's rows and nothing else.** Two halves, so that a proof
/// about bytes can take the first alone. The second says something only where a number is known, so
/// in the reading that knows no float it says nothing.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn kernel_stores(w: RunStart, call: PinnedCall) -> bool {
    kernel_keeps_the_rest(w, call) && kernel_stores_numbers(w, call)
}

/// **Believed of it beside that**: [`kernel_attends`], over the pool that comes back. It needs one
/// premise more, that no row is stored where a request of the step had a position already.
#[verifier::opaque]
pub open spec fn kernel_attends_behind(w: RunStart, call: PinnedCall) -> bool {
    forall|x: StoringCall, live: int, t: int, r: int, h: int, e: int|
        #![trigger x.before().tables_right(live), x.before().is_row_of(t, r), x.given(w, call.kernel(), t, h, e)]
        w.exact && is_listed_with(call.kernel(), x.z.dim) && is_storing(call, x.z) && x.typed(call)
            && 0 <= x.chip < w.chips && x.before().tables_right(live) && x.no_place_twice()
            && x.no_place_was_there() && x.before().is_row_of(t, r) && x.before().query_known(t)
            && x.behind(w, call.kernel()).request_whole(w, r) && 0 <= h < x.z.heads && 0 <= e
            < x.z.dim ==> x.given(w, call.kernel(), t, h, e) == HloNum::Real(
            x.behind(w, call.kernel()).attended(w, t, r)->0[h * x.z.dim + e],
        )
}

// ---------------------------------------------------------------- The premises are the launch's
/// **The call is the step's**: what the reading call behind our own store would be given, but for
/// the pool. `y` has the slots and the pool before the step; its keys and values are, row by row,
/// the integers that the kernel left at the row's place. That these are the numbers of the rows is
/// `lemma_a_new_row_reads_back`.
#[verifier::opaque]
pub open spec fn of_one_step(
    x: StoringCall,
    y: ReadAfterStore,
    w: RunStart,
    k: PinnedKernel,
) -> bool {
    &&& y.call == x.behind(w, k)
    &&& y.t.element is U16 && y.t.shape.len() == 5
    &&& y.t.shape[0] == x.z.pages && y.t.shape[1] == x.z.page && y.t.shape[2] == 2 && y.t.shape[3]
        == 1 && y.t.shape[4] == x.z.dim
    &&& forall|i: PoolElement|
        inside(y.t.shape, i.index()) ==> #[trigger] ((y.from.pool)(w).at)(x.chip, i.index()) == (
        x.xs[3].at)(x.chip, seq![i.page, i.position, i.head, i.half, i.number])
    &&& forall|t: int, r: int, half: int, e: int|
        #![trigger x.before().is_row_of(t, r), left_for(y, w, half, t, e)]
        x.before().is_row_of(t, r) && 0 <= half < 2 && 0 <= e < x.z.dim ==> left_for(
            y,
            w,
            half,
            t,
            e,
        ) == x.left(w, k, seq![x.place_of_row(t, r).0, x.place_of_row(t, r).1, 0, half, e])
}

/// **The two are of one step by their tables and places**: `y`'s call is the one behind `x`, and
/// the pool that is stored into has the kernel's pages. It is what the places rest on, whatever
/// stands at one.
#[verifier::opaque]
pub open spec fn same_places(
    x: StoringCall,
    y: ReadAfterStore,
    w: RunStart,
    k: PinnedKernel,
) -> bool {
    &&& y.call == x.behind(w, k) && y.t.shape.len() == 5
    &&& y.t.shape[0] == x.z.pages && y.t.shape[1] == x.z.page
}

/// Of one step they are of one.
proof fn lemma_one_step_places(x: StoringCall, y: ReadAfterStore, w: RunStart, k: PinnedKernel)
    requires
        of_one_step(x, y, w, k),
    ensures
        same_places(x, y, w, k),
{
    reveal(of_one_step);
    reveal(same_places);
}

/// Integer `e` of the key (`half` 0) or the value (1) that our store is given for row `t`.
// verus-lint: allow(no-new-open-spec): a name for a trigger of the condition above
pub open spec fn left_for(y: ReadAfterStore, w: RunStart, half: int, t: int, e: int) -> HloNum {
    cell(
        if half == 0 {
            (y.from.keys)(w)
        } else {
            (y.from.values)(w)
        },
        y.call.chip,
        t,
        e,
    )
}

/// The facts of the launch about its slots and tables. The last is `starts[s] == n` of the
/// attention's own part (`rows_by_request`): **every live row is one of a live request**.
#[verifier::opaque]
pub open spec fn launch_says(y: ReadAfterStore, w: RunStart) -> bool {
    &&& slots_asked((y.from.slots)(w), y.call.chip, y.live, y.t.shape[0] * y.t.shape[1])
    &&& slots_asked_everywhere((y.from.slots)(w), w.chips, y.t.shape[0] * y.t.shape[1])
    &&& y.one_step(w) && y.call.tables_right(y.live) && y.own_placed(w) && y.old_kept(w)
    &&& y.call.start(y.served) == y.live
}

/// Two calls that differ in the pool alone have one word of each table.
pub(crate) proof fn lemma_same_tables(x: StoringCall, a: HloValue, b: HloValue, live: int)
    ensures
        forall|table: int, i: HloIndex|
            2 <= table < 5 ==> #[trigger] x.over(a).entry(table, i) == x.over(b).entry(table, i),
        x.over(a).tables_right(live) ==> x.over(b).tables_right(live),
{
    let (c, d) = (x.over(a), x.over(b));
    assert forall|table: int, i: HloIndex| 2 <= table < 5 implies #[trigger] c.entry(table, i)
        == d.entry(table, i) by {
        assert(c.xs[table] == d.xs[table]);
    }
    if c.tables_right(live) {
        reveal(PagedCall::tables_right);
        assert(d.tables_known()) by {
            reveal(PagedCall::tables_known);
            assert forall|table: int, i: HloIndex|
                2 <= table < 5 && inside(d.xs[table].ty.shape, i) implies (#[trigger] (
            d.xs[table].at)(d.chip, i)) is Int by {
                assert(c.xs[table] == d.xs[table]);
                assert((c.xs[table].at)(c.chip, i) is Int);
            }
        }
        assert(d.rows_by_request(live)) by {
            reveal(PagedCall::rows_by_request);
            assert forall|r: int| 0 <= r < d.z.requests implies 0 <= #[trigger] d.start(r)
                <= d.start(r + 1) by {
                assert(0 <= c.start(r) <= c.start(r + 1));
            }
            assert(c.start(0) == d.start(0) && c.start(c.z.requests) == d.start(d.z.requests));
        }
        assert(d.lengths_right()) by {
            reveal(PagedCall::lengths_right);
            assert forall|r: int| 0 <= r < d.z.requests implies d.start(r + 1) - d.start(r) <= (
            #[trigger] d.len(r)) <= d.z.listed * d.z.page by {
                assert(c.len(r) == d.len(r) && c.start(r) == d.start(r));
            }
        }
        assert(d.pages_right()) by {
            reveal(PagedCall::pages_right);
            assert forall|r: int, p: int| 0 <= r < d.z.requests && 0 <= p < d.z.listed implies 0
                <= #[trigger] d.listed(r, p) < d.z.pages by {
                assert(c.listed(r, p) == d.listed(r, p));
            }
        }
    }
}

/// A row of a request is a live one of a live request, and its slot is its place's number.
pub(crate) proof fn lemma_slot_is_place(
    x: StoringCall,
    y: ReadAfterStore,
    w: RunStart,
    k: PinnedKernel,
    (t, r): (int, int),
)
    requires
        same_places(x, y, w, k) && launch_says(y, w),
        x.before().is_row_of(t, r),
    ensures
        0 <= t < y.live && 0 <= r < y.served && y.live <= x.z.rows && y.rows == x.z.rows,
        y.call.is_row_of(t, r) && y.call.position(t, r) == x.before().position(t, r),
        y.slot(w, t) == x.place_of_row(t, r).0 * x.z.page + x.place_of_row(t, r).1,
{
    let c = y.call;
    reveal(same_places);
    reveal(launch_says);
    reveal(ReadAfterStore::one_step);
    lemma_same_tables(x, x.xs[3], c.xs[1], y.live);
    assert(c == x.over(c.xs[1]));
    assert(c.start(r) == x.before().start(r) && c.start(r + 1) == x.before().start(r + 1));
    assert(c.len(r) == x.before().len(r));
    assert(c.rows_by_request(y.live)) by {
        reveal(PagedCall::tables_right);
    }
    lemma_starts_in_order(c, y.live, r);
    assert(y.live <= c.z.rows) by {
        reveal(PagedCall::rows_by_request);
    }
    if y.served <= r {
        lemma_no_rows_behind(c, y.live, y.served, r);
    }
    reveal(ReadAfterStore::own_placed);
    let j = c.position(t, r);
    assert(c.listed(r, j / x.z.page) == x.before().listed(r, j / x.z.page));
    assert(y.slot(w, t) == y.pool_row(r, j)) by {
        assert(c.is_row_of(t, r));
        assert(0 <= t < y.live && 0 <= r < y.served);
        reveal(ReadAfterStore::own_placed);
        assert(y.own_placed(w));
        assert(y.call.is_row_of(t, r));
    }
}

/// Behind the live requests every first row is the number of live rows.
proof fn lemma_no_rows_behind(c: PagedCall, live: int, served: int, r: int)
    requires
        c.rows_by_request(live),
        0 <= served <= r < c.z.requests,
        c.start(served) == live,
    ensures
        c.start(r) == live && c.start(r + 1) == live,
    decreases r - served,
{
    if served < r {
        lemma_no_rows_behind(c, live, served, r - 1);
    }
    lemma_starts_in_order(c, live, r);
}

/// **What the two hypotheses ask of the places is what the launch asks of the slots.** The first
/// from: no two rows have one slot. The second from: no slot is a position that a live request had.
/// Both rest on it that a row's slot is its place, and on the last line of [`launch_says`].
pub proof fn lemma_places_from_slots(
    x: StoringCall,
    y: ReadAfterStore,
    w: RunStart,
    k: PinnedKernel,
)
    requires
        of_one_step(x, y, w, k) && launch_says(y, w),
        0 < x.z.page,
    ensures
        x.before().tables_right(y.live) && x.no_place_twice() && x.no_place_was_there(),
{
    lemma_one_step_places(x, y, w, k);
    lemma_places_by_slots(x, y, w, k);
}

/// The same, of whatever stands at the places.
pub(crate) proof fn lemma_places_by_slots(
    x: StoringCall,
    y: ReadAfterStore,
    w: RunStart,
    k: PinnedKernel,
)
    requires
        same_places(x, y, w, k) && launch_says(y, w),
        0 < x.z.page,
    ensures
        x.before().tables_right(y.live) && x.no_place_twice() && x.no_place_was_there(),
{
    let (b, c, slots) = (x.before(), y.call, (y.from.slots)(w));
    assert(c == x.over(c.xs[1])) by {
        reveal(same_places);
    }
    lemma_same_tables(x, c.xs[1], x.xs[3], y.live);
    assert(c.tables_right(y.live)) by {
        reveal(launch_says);
    }
    assert(x.no_place_twice()) by {
        reveal(StoringCall::no_place_twice);
        assert forall|t: int, r: int, u: int, s: int|
            #![trigger x.place_of_row(t, r), x.place_of_row(u, s)]
            b.is_row_of(t, r) && b.is_row_of(u, s) && t != u implies x.place_of_row(t, r)
            != x.place_of_row(u, s) by {
            lemma_slot_is_place(x, y, w, k, (t, r));
            lemma_slot_is_place(x, y, w, k, (u, s));
            lemma_row_is_placed(x, y.live, (t, r));
            lemma_row_is_placed(x, y.live, (u, s));
            reveal(launch_says);
            reveal(slots_asked);
            reveal(slots_apart);
            assert(y.slot(w, t) == slot_of(slots, c.chip, t));
            assert(y.slot(w, u) == slot_of(slots, c.chip, u));
        }
    }
    assert(x.no_place_was_there()) by {
        reveal(StoringCall::no_place_was_there);
        assert forall|t: int, r: int, s: int, j: int|
            #![trigger x.place_of_row(t, r), x.place(s, j)]
            b.is_row_of(t, r) && 0 <= s < x.z.requests && b.start(s) < b.start(s + 1) && 0 <= j
                < x.had(s) implies x.place_of_row(t, r) != x.place(s, j) by {
            lemma_slot_is_place(x, y, w, k, (t, r));
            lemma_slot_is_place(x, y, w, k, (b.start(s), s));
            lemma_row_is_placed(x, y.live, (t, r));
            reveal(launch_says);
            reveal(ReadAfterStore::old_kept);
            assert(y.had(s) == x.had(s)) by {
                assert(c.start(s) == b.start(s));
            }
            assert(c.listed(s, j / x.z.page) == b.listed(s, j / x.z.page));
            assert(y.pool_row(s, j) == x.place(s, j).0 * x.z.page + x.place(s, j).1);
        }
    }
}

/// A row's place is one of the pool.
pub(crate) proof fn lemma_row_is_placed(x: StoringCall, live: int, (t, r): (int, int))
    requires
        x.before().tables_right(live) && x.before().is_row_of(t, r) && 0 < x.z.page,
    ensures
        0 <= x.place_of_row(t, r).0 < x.z.pages && 0 <= x.place_of_row(t, r).1 < x.z.page,
        0 <= x.place_of_row(t, r).0 * x.z.page + x.place_of_row(t, r).1,
{
    let (c, z) = (x.before(), x.z);
    let j = c.position(t, r);
    reveal(PagedCall::tables_right);
    reveal(PagedCall::lengths_right);
    reveal(PagedCall::pages_right);
    assert(0 <= j < z.listed * z.page) by {
        assert(c.start(r + 1) - c.start(r) <= c.len(r));
    }
    lemma_mod_bound(j, z.page);
    vstd::arithmetic::mul::lemma_mul_is_commutative(z.listed, z.page);
    vstd::arithmetic::div_mod::lemma_multiply_divide_lt(j, z.page, z.listed);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(j, z.page);
    vstd::arithmetic::mul::lemma_mul_nonnegative(x.place_of_row(t, r).0, z.page);
}

// ---------------------------------------------------------------- One pool
/// One element: the kernel leaves there what our own store does.
pub(crate) proof fn lemma_one_element(
    x: StoringCall,
    y: ReadAfterStore,
    w: RunStart,
    call: PinnedCall,
    left: HloMeaning,
    i: PoolElement,
)
    requires
        kernel_stores(w, call) && is_listed_with(call.kernel(), x.z.dim),
        is_storing(call, x.z) && x.typed(call),
        0 <= x.chip < w.chips,
        of_one_step(x, y, w, call.kernel()) && launch_says(y, w),
        stores(y.t, y.rows, y.from, left),
        inside(y.t.shape, i.index()),
    ensures
        (left(w).at)(x.chip, i.index()) == x.left(
            w,
            call.kernel(),
            seq![i.page, i.position, i.head, i.half, i.number],
        ),
{
    let (k, z, slots) = (call.kernel(), x.z, (y.from.slots)(w));
    let at = seq![i.page, i.position, i.head, i.half, i.number];
    assert(0 < z.page) by {
        reveal(is_storing);
    }
    lemma_one_step_places(x, y, w, k);
    lemma_places_by_slots(x, y, w, k);
    lemma_inside_both(x, y, w, call, i);
    assert(may_store(x, w, call, y.live, at));
    assert(y.call.chip == x.chip) by {
        reveal(of_one_step);
    }
    assert(stored_at(y.t, y.rows, y.from, left, w, x.chip, i)) by {
        reveal(stores);
        reveal(launch_says);
    }
    let here = HloNum::Int(i.slot(y.t));
    if exists|t: int, r: int| #[trigger] x.is_at(t, r, at) {
        let (t, r) = choose|t: int, r: int| #[trigger] x.is_at(t, r, at);
        lemma_slot_is_place(x, y, w, k, (t, r));
        assert(index_at(slots, x.chip, t) == here) by {
            reveal(launch_says);
            reveal(slots_asked);
            reveal(slots_known);
            reveal(of_one_step);
            reveal(ReadAfterStore::one_step);
            assert(y.slot(w, t) == slot_of(slots, x.chip, t));
        }
        reveal(stored_at);
        reveal(of_one_step);
        vstd::arithmetic::mul::lemma_mul_basics(y.t.shape[4] as int);
        assert(i.in_row(y.t) == i.number);
        assert(at =~= seq![x.place_of_row(t, r).0, x.place_of_row(t, r).1, 0, i.half, i.number]);
        assert(left_for(y, w, i.half, t, i.number) == x.left(w, k, at));
    } else {
        assert forall|t: int| 0 <= t < y.rows implies #[trigger] index_at(slots, x.chip, t)
            != here by {
            if index_at(slots, x.chip, t) == here {
                lemma_slot_has_a_row(x, y, w, k, (i, t));
                let (u, r) = choose|u: int, r: int| #[trigger]
                    x.before().is_row_of(u, r) && x.place_of_row(u, r) == (i.page, i.position);
                assert(x.is_at(u, r, at));
            }
        }
        assert(x.left(w, k, at) == (x.xs[3].at)(x.chip, at)) by {
            reveal(kernel_keeps_the_rest);
            assert(x.before().tables_right(y.live));
        }
        reveal(stored_at);
        reveal(of_one_step);
    }
}

/// The element's index in the kernel's order lies in the kernel's pool.
proof fn lemma_inside_both(
    x: StoringCall,
    y: ReadAfterStore,
    w: RunStart,
    call: PinnedCall,
    i: PoolElement,
)
    requires
        is_storing(call, x.z) && x.typed(call) && of_one_step(x, y, w, call.kernel()),
        inside(y.t.shape, i.index()),
    ensures
        inside(x.xs[3].ty.shape, seq![i.page, i.position, i.head, i.half, i.number]),
        i.head == 0 && (i.half == 0 || i.half == 1) && 0 <= i.number < x.z.dim,
        0 <= i.position < x.z.page && 0 <= i.page < x.z.pages,
{
    let (at, z) = (seq![i.page, i.position, i.head, i.half, i.number], x.z);
    reveal(of_one_step);
    reveal(inside);
    assert(i.index()[0] == i.page && i.index()[1] == i.position && i.index()[2] == i.half
        && i.index()[3] == i.head && i.index()[4] == i.number);
    let s = x.xs[3].ty.shape;
    assert(s.len() == 5 && s[0] == z.pages && s[1] == z.page && s[2] == 1 && s[3] == 2 && s[4]
        == z.dim) by {
        reveal(is_storing);
        reveal(StoringCall::typed);
        let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
        let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
        assert(shapes.len() == 7);
        assert(shapes[3] == seq![z.pages, z.page, 1, 2, z.dim]);
        assert(shapes[3] == of(s));
        assert(of(s).len() == 5);
        assert(of(s)[0] == z.pages && of(s)[1] == z.page && of(s)[2] == 1 && of(s)[3] == 2 && of(
            s,
        )[4] == z.dim);
    }
    assert forall|d: int| 0 <= d < at.len() implies 0 <= #[trigger] at[d] < s[d] by {
        assert(d == 0 || d == 1 || d == 2 || d == 3 || d == 4);
    }
}

/// A slot that is not negative is that of a live row, and this one's place is the element's.
pub(crate) proof fn lemma_slot_has_a_row(
    x: StoringCall,
    y: ReadAfterStore,
    w: RunStart,
    k: PinnedKernel,
    (i, t): (PoolElement, int),
)
    requires
        same_places(x, y, w, k) && launch_says(y, w) && 0 < x.z.page,
        0 <= i.position < x.z.page && 0 <= i.page,
        0 <= t < y.rows,
        index_at((y.from.slots)(w), x.chip, t) == HloNum::Int(i.slot(y.t)),
    ensures
        exists|u: int, r: int| #[trigger]
            x.before().is_row_of(u, r) && x.place_of_row(u, r) == (i.page, i.position),
{
    let (b, z, slots) = (x.before(), x.z, (y.from.slots)(w));
    assert(y.call.chip == x.chip && y.t.shape[1] == z.page) by {
        reveal(same_places);
    }
    vstd::arithmetic::mul::lemma_mul_nonnegative(i.page, z.page);
    assert(t < y.live) by {
        reveal(launch_says);
        reveal(slots_asked);
        reveal(none_past);
        reveal(ReadAfterStore::one_step);
        assert(slot_of(slots, x.chip, t) == i.slot(y.t));
    }
    lemma_places_by_slots(x, y, w, k);
    assert(b.rows_by_request(y.live) && b.start(z.requests) == y.live) by {
        reveal(PagedCall::tables_right);
        reveal(PagedCall::rows_by_request);
    }
    assert(0 <= z.requests) by {
        reveal(launch_says);
        reveal(ReadAfterStore::one_step);
        reveal(same_places);
    }
    let r = lemma_whose_row(b, y.live, t, z.requests);
    lemma_slot_is_place(x, y, w, k, (t, r));
    lemma_row_is_placed(x, y.live, (t, r));
    let at = x.place_of_row(t, r);
    let n = at.0 * z.page + at.1;
    assert(y.slot(w, t) == slot_of(slots, x.chip, t) && n == i.page * z.page + i.position);
    lemma_fundamental_div_mod_converse(n, z.page, at.0, at.1);
    lemma_fundamental_div_mod_converse(n, z.page, i.page, i.position);
    assert(b.is_row_of(t, r) && at == (i.page, i.position));
}

/// A live row is one of some request: of the first `many` requests, if it stands before the next.
pub(crate) proof fn lemma_whose_row(c: PagedCall, live: int, t: int, many: int) -> (r: int)
    requires
        c.rows_by_request(live),
        0 <= many <= c.z.requests,
        0 <= t < c.start(many),
    ensures
        c.is_row_of(t, r),
    decreases many,
{
    reveal(PagedCall::rows_by_request);
    if many == 0 {
        assert(c.start(0) == 0);
        0
    } else if c.start(many - 1) <= t {
        many - 1
    } else {
        lemma_whose_row(c, live, t, many - 1)
    }
}

/// **The call stands where our own store and the reading call behind it stand.** `left` is what our
/// store would leave of the same arrays, by its proved promise `stores`; the pool that the kernel
/// gives back is that one, element by element. So what is proved behind our store holds here: every
/// position is read as the contract has it (`lemma_reads_as_extended`).
pub proof fn lemma_stands_behind(
    x: StoringCall,
    y: ReadAfterStore,
    w: RunStart,
    call: PinnedCall,
    left: HloMeaning,
)
    requires
        kernel_stores(w, call) && is_listed_with(call.kernel(), x.z.dim),
        is_storing(call, x.z) && x.typed(call),
        0 <= x.chip < w.chips,
        of_one_step(x, y, w, call.kernel()) && launch_says(y, w),
        stores(y.t, y.rows, y.from, left),
    ensures
        stands_behind(y, w, left),
{
    assert(y.reads(w, left)) by {
        reveal(ReadAfterStore::reads);
        assert forall|i: PoolElement| inside(y.t.shape, i.index()) implies #[trigger] (left(w).at)(
            y.call.chip,
            i.index(),
        ) == (y.call.xs[1].at)(y.call.chip, seq![i.page, i.position, i.head, i.half, i.number]) by {
            lemma_one_element(x, y, w, call, left, i);
            reveal(of_one_step);
        }
        reveal(of_one_step);
    }
    reveal(launch_says);
    reveal(stands_behind);
}

// ---------------------------------------------------------------- Why the premise is needed
/// **A position that one request had and another writes**: over the pool that comes back, the first
/// is said to see the second's new number there. The kernel may have read the pool before that
/// write. So [`kernel_attends_behind`] without `no_place_was_there` says of such a step what no
/// kernel that goes request by request does.
pub proof fn lemma_a_shared_position(
    x: StoringCall,
    w: RunStart,
    call: PinnedCall,
    live: int,
    (t, r): (int, int),
    (s, half, j, e): (int, int, int, int),
)
    requires
        kernel_stores(w, call) && is_listed_with(call.kernel(), x.z.dim),
        is_storing(call, x.z) && x.typed(call),
        0 <= x.chip < w.chips,
        x.before().tables_right(live) && x.no_place_twice(),
        x.before().is_row_of(t, r) && x.place_of_row(t, r) == x.place(s, j),
        0 <= half < 2 && 0 <= e < x.z.dim,
        inside(x.xs[3].ty.shape, seq![x.place(s, j).0, x.place(s, j).1, 0, half, e]),
        x.new_number(half, t, e) is Real,
    ensures
        x.behind(w, call.kernel()).kept(w, s, half, j, e) == x.new_number(half, t, e),
{
    let (k, at) = (call.kernel(), seq![x.place(s, j).0, x.place(s, j).1, 0, half, e]);
    assert(x.is_at(t, r, at) && at[3] == half && at[4] == e);
    assert(may_store(x, w, call, live, at));
    assert(x.left(w, k, at) == HloNum::Held(Element::Bf16, x.new_number(half, t, e)->Real_0)) by {
        reveal(kernel_stores_numbers);
        assert(x.before().tables_right(live));
    }
    lemma_same_tables(x, x.xs[3], x.behind(w, k).xs[1], live);
    assert(x.behind(w, k).listed(s, j / x.z.page) == x.before().listed(s, j / x.z.page));
    reveal(rebitten);
}

/// **A new row is read back as the number that the kernel was given for it**, at the row's own
/// position: the step's own part of what the attention sees.
pub proof fn lemma_a_new_row_reads_back(
    x: StoringCall,
    w: RunStart,
    call: PinnedCall,
    live: int,
    (t, r): (int, int),
    (half, e): (int, int),
)
    requires
        kernel_stores(w, call) && is_listed_with(call.kernel(), x.z.dim),
        is_storing(call, x.z) && x.typed(call),
        0 <= x.chip < w.chips,
        x.before().tables_right(live) && x.no_place_twice(),
        x.before().is_row_of(t, r) && 0 <= half < 2 && 0 <= e < x.z.dim,
        inside(x.xs[3].ty.shape, seq![x.place_of_row(t, r).0, x.place_of_row(t, r).1, 0, half, e]),
        x.new_number(half, t, e) is Real,
    ensures
        x.behind(w, call.kernel()).kept(w, r, half, x.before().position(t, r), e) == x.new_number(
            half,
            t,
            e,
        ),
{
    let j = x.before().position(t, r);
    lemma_a_shared_position(x, w, call, live, (t, r), (r, half, j, e));
}

// ---------------------------------------------------------------- Of no other kernel
/// Of a call of another role, whatever its operands are, both hypotheses hold in every run: so they
/// say nothing of it, and nothing follows from them.
pub proof fn lemma_of_another_role_nothing_is_said(w: RunStart, call: PinnedCall)
    requires
        !(call.role is AttendPaged),
    ensures
        kernel_stores(w, call) && kernel_attends_behind(w, call),
{
    assert forall|z: PagedSizes| !#[trigger] is_storing(call, z) by {
        reveal(is_storing);
    }
    reveal(kernel_keeps_the_rest);
    reveal(kernel_stores_numbers);
    reveal(kernel_attends_behind);
}

/// **Of a kernel that is not listed nothing is said**, whatever its role and its operands are: all
/// three statements hold of it in every run, so nothing follows from them.
pub proof fn lemma_of_an_unlisted_kernel_nothing_is_said(w: RunStart, call: PinnedCall)
    requires
        !is_listed(call.kernel()),
    ensures
        kernel_attends(w, call) && kernel_stores(w, call) && kernel_attends_behind(w, call),
{
    assert forall|head: int| !#[trigger] is_listed_with(call.kernel(), head) by {
        if is_listed_with(call.kernel(), head) {
            lemma_listed_with(call.kernel(), head);
        }
    }
    reveal(kernel_attends);
    reveal(kernel_keeps_the_rest);
    reveal(kernel_stores_numbers);
    reveal(kernel_attends_behind);
}

/// The list has another head length than `head` beside the kernel's digest, or does not have it.
// verus-lint: allow(no-new-open-spec): the premise of the lemma below, which a reader has to see
pub open spec fn listed_for_others(k: PinnedKernel, head: int) -> bool {
    listing_of(k) matches Some(own) ==> own.divisor != head
}

/// **Nor of one that is called with heads of another length than the listed one**, whatever its
/// digest is.
pub proof fn lemma_of_other_heads_nothing_is_said(w: RunStart, call: PinnedCall)
    requires
        forall|z: PagedSizes| #[trigger]
            is_attention(call, z) ==> listed_for_others(call.kernel(), z.dim),
        forall|z: PagedSizes| #[trigger]
            is_storing(call, z) ==> listed_for_others(call.kernel(), z.dim),
    ensures
        kernel_attends(w, call) && kernel_stores(w, call) && kernel_attends_behind(w, call),
{
    reveal(kernel_attends);
    reveal(kernel_keeps_the_rest);
    reveal(kernel_stores_numbers);
    reveal(kernel_attends_behind);
}

// ---------------------------------------------------------------- Both can be kept
/// The sizes that the types of `call` give.
// verus-lint: allow(no-new-open-spec): the sizes by name, which each proof about a call unfolds
pub open spec fn storing_sizes(call: PinnedCall) -> PagedSizes {
    let of = |i: int| call.inputs@[i].spec().shape;
    PagedSizes {
        rows: of(0)[0] as int,
        heads: of(0)[1] as int,
        dim: of(0)[2] as int,
        pages: of(3)[0] as int,
        page: of(3)[1] as int,
        requests: of(4)[0] as int,
        listed: of(4)[1] as int,
    }
}

/// The sizes of a storing kernel are those of its types.
pub(crate) proof fn lemma_storing_sizes(call: PinnedCall, z: PagedSizes)
    requires
        is_storing(call, z),
    ensures
        z == storing_sizes(call),
{
    reveal(is_storing);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    assert(shapes.len() == 7);
    let (q, p, l) = (
        call.inputs@[0].spec().shape,
        call.inputs@[3].spec().shape,
        call.inputs@[4].spec().shape,
    );
    assert(shapes[0] == of(q) && shapes[3] == of(p) && shapes[4] == of(l));
    assert(of(q) == seq![z.rows, z.heads, z.dim]);
    assert(of(p) == seq![z.pages, z.page, 1, 2, z.dim]);
    assert(of(l) == seq![z.requests, z.listed]);
    assert(of(q).len() == 3 && of(p).len() == 5 && of(l).len() == 2);
    assert(of(q)[0] == q[0] as int && of(q)[1] == q[1] as int && of(q)[2] == q[2] as int);
    assert(of(p)[0] == p[0] as int && of(p)[1] == p[1] as int);
    assert(of(l)[0] == l[0] as int && of(l)[1] == l[1] as int);
}

} // verus!
