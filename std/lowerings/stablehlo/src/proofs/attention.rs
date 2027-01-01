//! **A call of the pinned attention** (`CallRole::AttendPagedRead`): what is asked of the kernel,
//! and what the emitter owes around it. Nothing is proved here of a kernel.
//!
//! **The kernel is a hypothesis** (`kernel_attends`): over the exact reals, each row's result is
//! `coral/attention` of the row's own query over the positions of its own request up to its own,
//! read from the pages that the request's table names. Nobody proves it of a kernel. It stands in
//! the words of each theorem that rests on it, and never as an assumption in code.
//!
//! It is asked only where the launch's tables are as the contract asks (`tables_right`). Of rows
//! past the live ones it asks nothing, whatever stands there. It speaks of a row only if every key
//! and value of the row's request is a number (`request_whole`), those behind the row too: a value
//! that is no number, stored by a later row of the same prompt, does reach the earlier rows.
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::is_listed_with, PinnedCall, PinnedKernel};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
use crate::ir::Ty;
use crate::meaning::ops::HloValue;
use crate::proofs::store::StoreArrays;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    rows::{cell, real_of},
    store::*,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention::attention_exact;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The sizes of a kernel, as its operands' types have them on one chip. It has one key head.
pub ghost struct PagedSizes {
    /// Rows of a step.
    pub rows: int,
    /// Query heads.
    pub heads: int,
    /// Numbers of a head.
    pub dim: int,
    /// Pages of the pool.
    pub pages: int,
    /// Positions of a page.
    pub page: int,
    /// Requests of a step.
    pub requests: int,
    /// Pages that the table lists of a request.
    pub listed: int,
}

/// What one chip gives the kernel, in the kernel's order: the queries `[rows, heads, dim]`, the
/// pool `[pages, page, 1, 2, dim]` in integers, and the tables `[requests, listed]`, `[requests]`
/// and `[requests + 1]`.
pub ghost struct PagedCall {
    /// The kernel's sizes.
    pub z: PagedSizes,
    /// The operands.
    pub xs: Seq<HloValue>,
    /// The chip.
    pub chip: int,
}

impl PagedCall {
    /// A table's integer.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn entry(self, table: int, i: HloIndex) -> int {
        (self.xs[table].at)(self.chip, i)->Int_0
    }

    /// Entry `p` of request `r`'s list of pages.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn listed(self, r: int, p: int) -> int {
        self.entry(2, seq![r, p])
    }

    /// The positions of request `r`, this step's rows among them.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn len(self, r: int) -> int {
        self.entry(3, seq![r])
    }

    /// The first row of request `r`; its rows end where the next one's begin.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn start(self, r: int) -> int {
        self.entry(4, seq![r])
    }

    /// Row `t` is one of request `r`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn is_row_of(self, t: int, r: int) -> bool {
        0 <= r < self.z.requests && self.start(r) <= t < self.start(r + 1)
    }

    /// The position of row `t` of request `r`: its last row is at the last position.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn position(self, t: int, r: int) -> int {
        self.len(r) - self.start(r + 1) + t
    }

    /// Number `e` of the key (`half` 0) or the value (1) at position `j` of request `r`: the bits
    /// that the pool has at the page that the request's list names.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn kept(self, w: RunStart, r: int, half: int, j: int, e: int) -> HloNum {
        let at = seq![self.listed(r, j / self.z.page), j % self.z.page, 0, half, e];
        rebitten(w.decode, (self.xs[1].at)(self.chip, at), Element::U16, Element::Bf16)
    }

    /// The keys or the values that row `t` sees, one tensor a position, from the first to its own.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn sees(self, w: RunStart, t: int, r: int, half: int) -> Seq<Tensor> {
        Seq::new(
            (self.position(t, r) + 1) as nat,
            |j: int| Seq::new(self.z.dim as nat, |e: int| real_of(self.kept(w, r, half, j, e))),
        )
    }

    /// Number `x` of row `t`'s query, its heads one behind the other.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn asked(self, t: int, x: int) -> HloNum {
        (self.xs[0].at)(self.chip, seq![t, x / self.z.dim, x % self.z.dim])
    }

    /// Row `t`'s query.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn query(self, t: int) -> Tensor {
        Seq::new((self.z.heads * self.z.dim) as nat, |x: int| real_of(self.asked(t, x)))
    }

    /// Number `e` of head `h` of what kernel `k` gives row `t`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn given(self, w: RunStart, k: PinnedKernel, t: int, h: int, e: int) -> HloNum {
        (w.kernels)(k, self.xs, 0)(self.chip, seq![t, h, e])
    }

    /// The query is numbers.
    #[verifier::opaque]
    pub open spec fn query_known(self, t: int) -> bool {
        forall|x: int| 0 <= x < self.z.heads * self.z.dim ==> (#[trigger] self.asked(t, x)) is Real
    }

    /// **Every key and value of request `r` is a number**, up to its last position.
    #[verifier::opaque]
    pub open spec fn request_whole(self, w: RunStart, r: int) -> bool {
        forall|half: int, j: int, e: int|
            0 <= half < 2 && 0 <= j < self.len(r) && 0 <= e < self.z.dim ==> (#[trigger] self.kept(
                w,
                r,
                half,
                j,
                e,
            )) is Real
    }

    /// The tables are integers.
    #[verifier::opaque]
    pub open spec fn tables_known(self) -> bool {
        forall|table: int, i: HloIndex|
            2 <= table < 5 && inside(self.xs[table].ty.shape, i) ==> (#[trigger] (
            self.xs[table].at)(self.chip, i)) is Int
    }

    /// `rows_by_request` of the contract: the rows of the requests stand one behind the other, and
    /// all are live ones.
    #[verifier::opaque]
    pub open spec fn rows_by_request(self, live: int) -> bool {
        &&& self.start(0) == 0 && self.start(self.z.requests) == live
        &&& 0 <= live <= self.z.rows
        &&& forall|r: int|
            0 <= r < self.z.requests ==> 0 <= #[trigger] self.start(r) <= self.start(r + 1)
    }

    /// `lengths` of the contract: a request is no longer than its list of pages, and has a position
    /// for each of its rows.
    #[verifier::opaque]
    pub open spec fn lengths_right(self) -> bool {
        forall|r: int|
            0 <= r < self.z.requests ==> self.start(r + 1) - self.start(r) <= (#[trigger] self.len(
                r,
            )) <= self.z.listed * self.z.page
    }

    /// Each page that is listed is one of the pool.
    #[verifier::opaque]
    pub open spec fn pages_right(self) -> bool {
        forall|r: int, p: int|
            0 <= r < self.z.requests && 0 <= p < self.z.listed ==> 0 <= #[trigger] self.listed(r, p)
                < self.z.pages
    }

    /// **What the kernel may rest on**: the contract's facts about the tables, `live` of the rows
    /// being the step's.
    #[verifier::opaque]
    pub open spec fn tables_right(self, live: int) -> bool {
        &&& self.tables_known()
        &&& self.rows_by_request(live)
        &&& self.lengths_right() && self.pages_right()
    }

    /// **What row `t` of request `r` is to get**: the operator's exact value, one place an item and
    /// one key head.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn attended(self, w: RunStart, t: int, r: int) -> Option<Tensor> {
        attention_exact(
            seq![1, self.z.heads as nat, 1, self.z.dim as nat, 1, 0, 0, 0],
            seq![seq![self.query(t)], self.sees(w, t, r, 0), self.sees(w, t, r, 1)],
        )
    }
}

/// The operands are of the kernel's types, and the kernel is an attention of these sizes with the
/// operator's own scale: a score is divided by the root of a head's length.
#[verifier::opaque]
pub open spec fn is_attention(call: PinnedCall, z: PagedSizes) -> bool {
    let shapes = Seq::new(call.inputs@.len(), |i: int| call.inputs@[i].spec().shape);
    &&& call.role is AttendPagedRead
    &&& 0 < z.heads && 0 < z.dim && 0 < z.page
    &&& shapes.map_values(|s: Seq<u64>| s.map_values(|n: u64| n as int)) == seq![
        seq![z.rows, z.heads, z.dim],
        seq![z.pages, z.page, 1, 2, z.dim],
        seq![z.requests, z.listed],
        seq![z.requests],
        seq![z.requests + 1],
    ]
    &&& call.constants@.len() == 1 && call.constants@[0].0@ == "score_scale_squared"@
        && call.constants@[0].1 * z.dim == call.constants@[0].2 && 0 < call.constants@[0].2
}

/// **What is believed of the pinned kernel `call`, if it is one of the listed ones**
/// and has their heads (`is_listed_with`), in run `w`: for each row that is one of a request's,
/// with a query and a request of numbers, its result is the operator's value for that row, on every
/// chip. The result's number `[t, h, e]` is number `h * dim + e` of the row.
///
/// Nothing is asked in the reading that says nothing of floats, since the kernel gives floats
/// alone.
#[verifier::opaque]
pub open spec fn kernel_attends(w: RunStart, call: PinnedCall) -> bool {
    forall|x: PagedCall, live: int, t: int, r: int, h: int, e: int|
        #![trigger x.tables_right(live), x.is_row_of(t, r), x.given(w, call.kernel(), t, h, e)]
        w.exact && is_listed_with(call.kernel(), x.z.dim) && is_attention(call, x.z) && 0 <= x.chip
            < w.chips && x.xs.len() == call.inputs@.len() && (forall|i: int|
            0 <= i < x.xs.len() ==> (#[trigger] x.xs[i]).ty == call.inputs@[i].spec())
            && x.tables_right(live) && x.is_row_of(t, r) && x.query_known(t) && x.request_whole(
            w,
            r,
        ) && 0 <= h < x.z.heads && 0 <= e < x.z.dim ==> x.given(w, call.kernel(), t, h, e)
            == HloNum::Real(x.attended(w, t, r)->0[h * x.z.dim + e])
}

// ---------------------------------------------------------------- Behind the step's own store
/// **A step that stores its rows and then reads the pool**, on one chip: the call, whose pool is
/// the one that the store left, and what the store was given. The contract reads the pool as it was
/// before the step and has the step's own rows from the body (`Operand::Extended`).
pub ghost struct ReadAfterStore {
    /// The call; its pool is the one with the rows stored.
    pub call: PagedCall,
    /// The type of the pool that is stored into, `[pages, page, 2, 1, dim]`.
    pub t: Ty,
    /// The pool before the step, the slots, and the keys and the values that the step computed.
    pub from: StoreArrays,
    /// The rows that the store has a slot for.
    pub rows: u64,
    /// The live rows.
    pub live: int,
    /// The live requests.
    pub served: int,
}

impl ReadAfterStore {
    /// How many positions request `r` has from earlier steps: the members that the port shows.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn had(self, r: int) -> int {
        self.call.position(self.call.start(r), r)
    }

    /// The row of the pool in which the tables have position `j` of request `r`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn pool_row(self, r: int, j: int) -> int {
        self.call.listed(r, j / self.call.z.page) * self.call.z.page + j % self.call.z.page
    }

    /// The slot that row `t` is stored at.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn slot(self, w: RunStart, t: int) -> int {
        slot_of((self.from.slots)(w), self.call.chip, t)
    }

    /// The store and the call are of one step: the live requests are among those that the tables
    /// have (`s <= REQS`), and the store has a slot for each of the kernel's rows.
    #[verifier::opaque]
    pub open spec fn one_step(self, w: RunStart) -> bool {
        &&& 0 <= self.served <= self.call.z.requests
        &&& self.rows == self.call.z.rows && (self.from.slots)(w).ty.shape == seq![self.rows]
    }

    /// `all_placed` of the contract: each row is stored where the table of its request says.
    #[verifier::opaque]
    pub open spec fn own_placed(self, w: RunStart) -> bool {
        forall|t: int, r: int|
            0 <= t < self.live && 0 <= r < self.served && #[trigger] self.call.is_row_of(t, r)
                ==> self.slot(w, t) == self.pool_row(r, self.call.position(t, r))
    }

    /// `none_overwritten` of the contract, **the free slots**: no row of the step is stored at a
    /// row of the pool that ANY request of the step has from an earlier step.
    #[verifier::opaque]
    pub open spec fn old_kept(self, w: RunStart) -> bool {
        forall|t: int, r: int, j: int|
            0 <= t < self.live && 0 <= r < self.served && 0 <= j < self.had(r) && 0
                <= #[trigger] self.slot(w, t) ==> self.slot(w, t) != #[trigger] self.pool_row(r, j)
    }

    /// The call's pool is `left`, the two sizes of a half and of its one head exchanged.
    #[verifier::opaque]
    pub open spec fn reads(self, w: RunStart, left: HloMeaning) -> bool {
        let z = self.call.z;
        &&& self.t.element is U16 && self.t.shape.len() == 5
        &&& self.t.shape[0] == z.pages && self.t.shape[1] == z.page && self.t.shape[2] == 2
            && self.t.shape[3] == 1 && self.t.shape[4] == z.dim
        &&& forall|x: PoolElement|
            inside(self.t.shape, x.index()) ==> #[trigger] (left(w).at)(self.call.chip, x.index())
                == (self.call.xs[1].at)(
                self.call.chip,
                seq![x.page, x.position, x.head, x.half, x.number],
            )
    }

    /// Number `e` of the key (`half` 0) or the value (1) at position `j` of request `r`, **as the
    /// contract has it**: an old one from the pool before the step; from there on that of the row
    /// which stands there in the step, `Extended`'s item `t + 1 - count + j` for each row `t`.
    #[verifier::opaque]
    pub open spec fn member(self, w: RunStart, r: int, half: int, j: int, e: int) -> HloNum {
        let c = self.call;
        let bits = if j < self.had(r) {
            ((self.from.pool)(w).at)(
                c.chip,
                seq![c.listed(r, j / c.z.page), j % c.z.page, half, 0, e],
            )
        } else {
            cell(
                if half == 0 {
                    (self.from.keys)(w)
                } else {
                    (self.from.values)(w)
                },
                c.chip,
                c.start(r) + (j - self.had(r)),
                e,
            )
        };
        rebitten(w.decode, bits, Element::U16, Element::Bf16)
    }

    /// **To be shown**: what the kernel reads behind the store is what the contract has, for every
    /// position of every live request. `left` is what `pool_left` gives, by its promise `stores`.
    #[verifier::opaque]
    pub open spec fn reads_as_extended(self, w: RunStart, left: HloMeaning) -> bool {
        stores(self.t, self.rows, self.from, left) && self.reads(w, left) && slots_asked(
            (self.from.slots)(w),
            self.call.chip,
            self.live,
            self.t.shape[0] * self.t.shape[1],
        ) && slots_asked_everywhere(
            (self.from.slots)(w),
            w.chips,
            self.t.shape[0] * self.t.shape[1],
        ) && self.one_step(w) && self.call.tables_right(self.live) && self.own_placed(w)
            && self.old_kept(w) ==> forall|r: int, half: int, j: int, e: int|
            0 <= r < self.served && 0 <= half < 2 && 0 <= j < self.call.len(r) && 0 <= e
                < self.call.z.dim ==> #[trigger] self.call.kept(w, r, half, j, e) == self.member(
                w,
                r,
                half,
                j,
                e,
            )
    }
}

/// The element of the stored pool that the tables have for number `e` at position `j` of request
/// `r`.
// verus-lint: allow(no-new-open-spec): a name for the proofs below, which each unfolds
spec fn element_at(x: ReadAfterStore, r: int, half: int, j: int, e: int) -> PoolElement {
    let z = x.call.z;
    PoolElement {
        page: x.call.listed(r, j / z.page),
        position: j % z.page,
        half,
        head: 0,
        number: e,
    }
}

/// What one position asks: it lies on a page of the pool, and the store is as it promises.
// verus-lint: allow(no-new-open-spec): the shared premise of the two proofs below
spec fn at_a_place(
    x: ReadAfterStore,
    w: RunStart,
    left: HloMeaning,
    (r, half, j, e): (int, int, int, int),
) -> bool {
    let z = x.call.z;
    &&& stores(x.t, x.rows, x.from, left) && x.reads(w, left)
    &&& slots_asked((x.from.slots)(w), x.call.chip, x.live, x.t.shape[0] * x.t.shape[1])
    &&& slots_asked_everywhere((x.from.slots)(w), w.chips, x.t.shape[0] * x.t.shape[1])
    &&& (x.from.slots)(w).ty.shape == seq![x.rows] && 0 <= x.live <= x.rows
    &&& 0 <= half < 2 && 0 <= j && 0 <= e < z.dim && 0 < z.page
    &&& 0 <= x.call.listed(r, j / z.page) < z.pages
}

/// The kernel reads that element of what the store left, and the store says what it is.
proof fn lemma_kept_is_left(
    x: ReadAfterStore,
    w: RunStart,
    left: HloMeaning,
    (r, half, j, e): (int, int, int, int),
)
    requires
        at_a_place(x, w, left, (r, half, j, e)),
    ensures
        ({
            let c = element_at(x, r, half, j, e);
            &&& x.call.kept(w, r, half, j, e) == rebitten(
                w.decode,
                (left(w).at)(x.call.chip, c.index()),
                Element::U16,
                Element::Bf16,
            )
            &&& c.slot(x.t) == x.pool_row(r, j) && 0 <= x.pool_row(r, j) && c.in_row(x.t) == e
            &&& stored_at(x.t, x.rows, x.from, left, w, x.call.chip, c)
        }),
{
    let (z, c) = (x.call.z, element_at(x, r, half, j, e));
    reveal(ReadAfterStore::reads);
    vstd::arithmetic::div_mod::lemma_mod_bound(j, z.page);
    assert(inside(x.t.shape, c.index())) by {
        reveal(inside);
    }
    vstd::arithmetic::mul::lemma_mul_nonnegative(c.page, z.page);
    vstd::arithmetic::mul::lemma_mul_basics(z.dim);
    reveal(stores);
}

/// **An old row is read as it was before the step**: no row of the step has its slot.
proof fn lemma_reads_old(
    x: ReadAfterStore,
    w: RunStart,
    left: HloMeaning,
    (r, half, j, e): (int, int, int, int),
)
    requires
        at_a_place(x, w, left, (r, half, j, e)),
        x.old_kept(w),
        0 <= r < x.served,
        j < x.had(r),
    ensures
        x.call.kept(w, r, half, j, e) == x.member(w, r, half, j, e),
{
    reveal(ReadAfterStore::member);
    let (slots, c, el) = ((x.from.slots)(w), x.call.chip, element_at(x, r, half, j, e));
    lemma_kept_is_left(x, w, left, (r, half, j, e));
    assert forall|q: int| 0 <= q < x.rows implies #[trigger] index_at(slots, c, q) != HloNum::Int(
        el.slot(x.t),
    ) by {
        reveal(slots_asked);
        reveal(slots_known);
        reveal(none_past);
        reveal(ReadAfterStore::old_kept);
        assert(x.slot(w, q) == slot_of(slots, c, q));
        assert(x.pool_row(r, j) == el.slot(x.t));
    }
    reveal(stored_at);
}

/// **An own row is read as the step stored it**: it lies where the table has its position.
proof fn lemma_reads_own(
    x: ReadAfterStore,
    w: RunStart,
    left: HloMeaning,
    (r, half, j, e): (int, int, int, int),
)
    requires
        at_a_place(x, w, left, (r, half, j, e)),
        x.own_placed(w),
        0 <= r < x.served,
        x.had(r) <= j,
        x.call.is_row_of(x.call.start(r) + (j - x.had(r)), r),
        0 <= x.call.start(r) + (j - x.had(r)) < x.live,
    ensures
        x.call.kept(w, r, half, j, e) == x.member(w, r, half, j, e),
{
    reveal(ReadAfterStore::member);
    let (slots, c, el) = ((x.from.slots)(w), x.call.chip, element_at(x, r, half, j, e));
    let q = x.call.start(r) + (j - x.had(r));
    lemma_kept_is_left(x, w, left, (r, half, j, e));
    assert(x.call.position(q, r) == j);
    assert(index_at(slots, c, q) == HloNum::Int(el.slot(x.t))) by {
        reveal(slots_asked);
        reveal(slots_known);
        reveal(ReadAfterStore::own_placed);
        assert(x.slot(w, q) == x.pool_row(r, x.call.position(q, r)));
    }
    reveal(stored_at);
}

/// The rows of each request end within the live ones, since those of the next begin there.
pub(crate) proof fn lemma_starts_in_order(c: PagedCall, live: int, r: int)
    requires
        c.rows_by_request(live),
        0 <= r < c.z.requests,
    ensures
        0 <= c.start(r) <= c.start(r + 1) <= live,
    decreases c.z.requests - r,
{
    reveal(PagedCall::rows_by_request);
    if r + 1 < c.z.requests {
        lemma_starts_in_order(c, live, r + 1);
    }
}

/// One position of a request, whichever of the two it is.
proof fn lemma_reads_one(
    x: ReadAfterStore,
    w: RunStart,
    left: HloMeaning,
    (r, half, j, e): (int, int, int, int),
)
    requires
        stores(x.t, x.rows, x.from, left) && x.reads(w, left),
        slots_asked((x.from.slots)(w), x.call.chip, x.live, x.t.shape[0] * x.t.shape[1]),
        slots_asked_everywhere((x.from.slots)(w), w.chips, x.t.shape[0] * x.t.shape[1]),
        x.one_step(w) && x.call.tables_right(x.live) && x.own_placed(w) && x.old_kept(w),
        0 <= r < x.served && 0 <= half < 2 && 0 <= j < x.call.len(r) && 0 <= e < x.call.z.dim,
    ensures
        x.call.kept(w, r, half, j, e) == x.member(w, r, half, j, e),
{
    reveal(ReadAfterStore::member);
    let (c, z) = (x.call, x.call.z);
    reveal(ReadAfterStore::one_step);
    reveal(PagedCall::tables_right);
    lemma_starts_in_order(c, x.live, r);
    assert(x.live <= z.rows) by {
        reveal(PagedCall::rows_by_request);
    }
    assert(j < z.listed * z.page) by {
        reveal(PagedCall::lengths_right);
    }
    assert(0 <= z.page) by {
        reveal(ReadAfterStore::reads);
    }
    if z.page == 0 {
        vstd::arithmetic::mul::lemma_mul_basics(z.listed);
    }
    vstd::arithmetic::mul::lemma_mul_is_commutative(z.listed, z.page);
    vstd::arithmetic::div_mod::lemma_multiply_divide_lt(j, z.page, z.listed);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(j, z.page);
    assert(0 <= c.listed(r, j / z.page) < z.pages) by {
        reveal(PagedCall::pages_right);
    }
    if j < x.had(r) {
        lemma_reads_old(x, w, left, (r, half, j, e));
    } else {
        lemma_reads_own(x, w, left, (r, half, j, e));
    }
}

/// **Behind the step's own store the kernel reads what the contract has**, at every position of
/// every live request.
pub proof fn lemma_reads_as_extended(x: ReadAfterStore, w: RunStart, left: HloMeaning)
    ensures
        x.reads_as_extended(w, left),
{
    reveal(ReadAfterStore::member);
    reveal(ReadAfterStore::reads_as_extended);
    if stores(x.t, x.rows, x.from, left) && x.reads(w, left) && slots_asked(
        (x.from.slots)(w),
        x.call.chip,
        x.live,
        x.t.shape[0] * x.t.shape[1],
    ) && slots_asked_everywhere((x.from.slots)(w), w.chips, x.t.shape[0] * x.t.shape[1])
        && x.one_step(w) && x.call.tables_right(x.live) && x.own_placed(w) && x.old_kept(w) {
        assert forall|r: int, half: int, j: int, e: int|
            0 <= r < x.served && 0 <= half < 2 && 0 <= j < x.call.len(r) && 0 <= e
                < x.call.z.dim implies #[trigger] x.call.kept(w, r, half, j, e) == x.member(
            w,
            r,
            half,
            j,
            e,
        ) by {
            lemma_reads_one(x, w, left, (r, half, j, e));
        }
    }
}

} // verus!
