//! **What a step's tables give to whoever stores by them and reads behind them**, whichever kernel
//! does it (`lemma_step_says`): the tables are right (`tables_right`), each row's slot is its
//! request's place (`own_placed`), and no row goes where a request had one (`old_kept`). It is
//! asked of the contract ([`super::step`]) and of where the program has the arrays, of no
//! attention.
//!
//! It holds in both readings, that of the exact reals and that which knows no float: a table is of
//! integers.
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::{lemma_param, param_sum};
#[cfg(verus_keep_ghost)]
use super::said::word;
#[cfg(verus_keep_ghost)]
use super::step::*;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, HloMeaning, RunStart, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::*, attention::*, attention_stores::launch_says, module::input, store::*,
    stored::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
};
use crate::checked::attended::step::TablesSeen;
use crate::proofs::array_places::ArrayIn;
use crate::proofs::stored::PoolStore;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The numbers of the tables
/// Where the first rows begin and end. `rows_stand` is opened here and in [`lemma_one_on`] alone:
/// each first row that it speaks of names the next one.
pub(crate) proof fn lemma_row_ends(t: TablesSeen, m: Mem, args: Args)
    requires
        rows_stand(t, m, args),
    ensures
        t.first(m, args, 0) == Some(0int),
        t.first(m, args, t.on(args)) == Some(t.live(args)),
        t.first(m, args, t.requests as int) == Some(t.live(args)),
{
    reveal(rows_stand);
}

/// One request on.
pub(crate) proof fn lemma_one_on(t: TablesSeen, m: Mem, args: Args, r: int)
    requires
        rows_stand(t, m, args) && 0 <= r < t.requests,
    ensures
        t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
        0 <= t.first(m, args, r)->0 <= t.first(m, args, r + 1)->0,
{
    reveal(rows_stand);
    assert(t.first(m, args, r) is Some);
}

/// The first rows never fall.
pub(crate) proof fn lemma_rise(t: TablesSeen, m: Mem, args: Args, a: int, b: int)
    requires
        rows_stand(t, m, args) && 0 <= a <= b <= t.requests,
    ensures
        t.first(m, args, a) is Some && t.first(m, args, b) is Some,
        0 <= t.first(m, args, a)->0 <= t.first(m, args, b)->0,
    decreases b - a,
{
    if a < b {
        lemma_rise(t, m, args, a, b - 1);
        lemma_one_on(t, m, args, b - 1);
    } else if a < t.requests {
        lemma_one_on(t, m, args, a);
    } else if 0 < a {
        lemma_one_on(t, m, args, a - 1);
    } else {
        lemma_row_ends(t, m, args);
    }
}

/// **Each live row is one of a live request.**
pub(crate) proof fn lemma_has_request(t: TablesSeen, m: Mem, args: Args, i: int, k: int) -> (q: int)
    requires
        rows_stand(t, m, args) && 0 <= k <= t.requests && 0 <= i < t.first(m, args, k)->0,
    ensures
        0 <= q < k && t.first(m, args, q)->0 <= i < t.first(m, args, q + 1)->0,
    decreases k,
{
    if k == 0 {
        lemma_row_ends(t, m, args);
        0
    } else if t.first(m, args, k - 1)->0 <= i {
        k - 1
    } else {
        lemma_has_request(t, m, args, i, k - 1)
    }
}

/// The place of an index of one number, and of two.
pub(crate) proof fn lemma_flat_two(a: u64, b: u64, i: int, j: int)
    ensures
        flat(seq![a], seq![i]) == i,
        flat(seq![a, b], seq![i, j]) == i * b + j,
{
    reveal_with_fuel(flat, 3);
    assert(seq![a, b].drop_last() =~= seq![a] && seq![i, j].drop_last() =~= seq![i]);
    assert(seq![a].drop_last() =~= Seq::<u64>::empty());
    assert(seq![i].drop_last() =~= Seq::<int>::empty());
}

/// Entry `p` of the list of request `q` is one of the table's words.
pub(crate) proof fn lemma_entry_below(t: TablesSeen, q: int, p: int)
    requires
        0 <= q < t.requests && 0 <= p < t.listed,
    ensures
        0 <= q * t.listed + p < t.requests * t.listed,
{
    lemma_mul_inequality(q + 1, t.requests as int, t.listed as int);
    lemma_mul_is_distributive_add_other_way(t.listed as int, q, 1);
    lemma_mul_inequality(0, q, t.listed as int);
}

// ---------------------------------------------------------------- What a call may rest on
/// The call's tables have the numbers of memory, and its sizes are the tables'.
#[verifier::opaque]
pub(crate) open spec fn call_has(t: TablesSeen, c: PagedCall, m: Mem, args: Args) -> bool {
    &&& c.z.requests == t.requests && c.z.listed == t.listed && c.z.page == t.page
    &&& forall|q: int| 0 <= q <= t.requests ==> #[trigger] c.start(q) == t.first(m, args, q)->0
    &&& forall|q: int| 0 <= q < t.requests ==> #[trigger] c.len(q) == t.len(m, args, q)->0
    &&& forall|q: int, p: int|
        0 <= q < t.requests && 0 <= p < t.listed ==> #[trigger] c.listed(q, p) == t.listing(
            m,
            args,
            q * t.listed + p,
        )->0
}

/// The rows of the requests stand one behind the other.
pub(crate) proof fn lemma_call_rows(t: TablesSeen, c: PagedCall, m: Mem, args: Args)
    requires
        call_has(t, c, m, args) && rows_stand(t, m, args) && t.live(args) <= c.z.rows,
    ensures
        c.rows_by_request(t.live(args)),
{
    reveal(call_has);
    lemma_rise(t, m, args, 0, t.requests as int);
    assert forall|r: int| 0 <= r < c.z.requests implies 0 <= #[trigger] c.start(r) <= c.start(
        r + 1,
    ) by {
        lemma_rise(t, m, args, r, r + 1);
    }
    lemma_row_ends(t, m, args);
    reveal(PagedCall::rows_by_request);
}

/// No request is longer than its list of pages, or shorter than its rows here; one past the live
/// ones has none.
pub(crate) proof fn lemma_call_lengths(t: TablesSeen, c: PagedCall, m: Mem, args: Args)
    requires
        call_has(t, c, m, args) && rows_stand(t, m, args) && lengths_stand(t, m, args),
        0 <= t.on(args) <= t.requests,
    ensures
        c.lengths_right(),
{
    let on = t.on(args);
    reveal(call_has);
    assert(t.first(m, args, on) == t.first(m, args, t.requests as int)) by {
        lemma_row_ends(t, m, args);
    }
    assert forall|r: int| 0 <= r < c.z.requests implies c.start(r + 1) - c.start(r) <= (
    #[trigger] c.len(r)) <= c.z.listed * c.z.page by {
        assert(t.len(m, args, r) is Some && t.len(m, args, r)->0 >= 0 && t.len(m, args, r)->0
            <= t.listed * t.page) by {
            reveal(lengths_stand);
        }
        assert(c.start(r + 1) == t.first(m, args, r + 1)->0);
        if r < on {
            assert(0 <= t.had(m, args, r)) by {
                reveal(lengths_stand);
            }
        } else {
            lemma_rise(t, m, args, on, r);
            lemma_rise(t, m, args, r, r + 1);
            lemma_rise(t, m, args, r + 1, t.requests as int);
        }
    }
    reveal(PagedCall::lengths_right);
}

/// Each page that is listed is one of the pool.
pub(crate) proof fn lemma_call_pages(t: TablesSeen, c: PagedCall, m: Mem, args: Args)
    requires
        call_has(t, c, m, args) && pages_stand(t, m, args),
        TablesSeen::number(t.pages, args) <= c.z.pages,
    ensures
        c.pages_right(),
{
    reveal(call_has);
    assert forall|r: int, p: int| 0 <= r < c.z.requests && 0 <= p < c.z.listed implies 0
        <= #[trigger] c.listed(r, p) < c.z.pages by {
        lemma_entry_below(t, r, p);
        reveal(pages_stand);
        assert(t.listing(m, args, r * t.listed + p) is Some);
    }
    reveal(PagedCall::pages_right);
}

/// The slots that the store is given are those of memory.
#[verifier::opaque]
pub(crate) open spec fn slots_are(
    t: TablesSeen,
    y: ReadAfterStore,
    w: RunStart,
    m: Mem,
    args: Args,
) -> bool {
    &&& y.live == t.live(args) && y.served == t.on(args)
    &&& forall|x: int|
        0 <= x < t.live(args) ==> #[trigger] y.slot(w, x) == t.slot(m, args, x)->0 && t.slot(
            m,
            args,
            x,
        ) is Some
}

/// The row of the pool that the call's tables have for a position is the one of memory's.
pub(crate) proof fn lemma_pool_row(
    t: TablesSeen,
    y: ReadAfterStore,
    m: Mem,
    args: Args,
    (q, j): (int, int),
)
    requires
        call_has(t, y.call, m, args) && 0 < t.page,
        0 <= q < t.requests && 0 <= j < t.listed * t.page,
    ensures
        y.pool_row(q, j) == t.row_at(m, args, q, j),
{
    reveal(call_has);
    lemma_position(t, j);
    let p = j / t.page as int;
    assert(y.call.listed(q, p) == t.listing(m, args, q * t.listed + p)->0);
    lemma_mul_is_commutative(t.page as int, t.listing(m, args, q * t.listed + p)->0);
}

/// How long request `q` is, and how long it was.
pub(crate) proof fn lemma_call_had(t: TablesSeen, y: ReadAfterStore, m: Mem, args: Args, q: int)
    requires
        call_has(t, y.call, m, args) && rows_stand(t, m, args) && lengths_stand(t, m, args),
        0 <= q < t.requests,
    ensures
        y.had(q) == t.had(m, args, q) && y.had(q) <= y.call.len(q) <= t.listed * t.page,
        y.call.len(q) == t.len(m, args, q)->0 && q < t.on(args) ==> 0 <= y.had(q),
        y.call.start(q) == t.first(m, args, q)->0 && y.call.start(q + 1) == t.first(
            m,
            args,
            q + 1,
        )->0,
{
    reveal(call_has);
    lemma_rise(t, m, args, q, q + 1);
    reveal(lengths_stand);
    assert(t.len(m, args, q) is Some);
    assert(q < t.on(args) ==> 0 <= t.had(m, args, q));
}

/// Each row is stored where the table of its request says.
pub(crate) proof fn lemma_own_placed(
    t: TablesSeen,
    y: ReadAfterStore,
    w: RunStart,
    m: Mem,
    args: Args,
)
    requires
        call_has(t, y.call, m, args) && slots_are(t, y, w, m, args) && 0 < t.page,
        rows_stand(t, m, args) && lengths_stand(t, m, args) && rows_placed(t, m, args),
        t.on(args) <= t.requests,
    ensures
        y.own_placed(w),
{
    reveal(slots_are);
    assert forall|x: int, q: int|
        0 <= x < y.live && 0 <= q < y.served && #[trigger] y.call.is_row_of(x, q) implies y.slot(
        w,
        x,
    ) == y.pool_row(q, y.call.position(x, q)) by {
        let j = y.call.position(x, q);
        lemma_call_had(t, y, m, args, q);
        assert(0 <= y.had(q));
        assert(0 <= j < t.listed * t.page);
        lemma_pool_row(t, y, m, args, (q, j));
        assert(y.slot(w, x) == t.slot(m, args, x)->0);
        assert(t.slot(m, args, x) == Some(t.row_at(m, args, q, j))) by {
            assert(t.first(m, args, q) is Some) by {
                lemma_rise(t, m, args, q, q);
            }
            reveal(rows_placed);
        }
    }
    reveal(ReadAfterStore::own_placed);
}

/// And none over a position that a request has from before.
pub(crate) proof fn lemma_old_kept(
    t: TablesSeen,
    y: ReadAfterStore,
    w: RunStart,
    m: Mem,
    args: Args,
)
    requires
        call_has(t, y.call, m, args) && slots_are(t, y, w, m, args) && 0 < t.page,
        rows_stand(t, m, args) && lengths_stand(t, m, args) && old_ones_stay(t, m, args),
        t.on(args) <= t.requests,
    ensures
        y.old_kept(w),
{
    reveal(slots_are);
    assert forall|x: int, q: int, j: int|
        0 <= x < y.live && 0 <= q < y.served && 0 <= j < y.had(q) && 0 <= #[trigger] y.slot(
            w,
            x,
        ) implies y.slot(w, x) != #[trigger] y.pool_row(q, j) by {
        lemma_call_had(t, y, m, args, q);
        lemma_pool_row(t, y, m, args, (q, j));
        assert(y.slot(w, x) == t.slot(m, args, x)->0);
        reveal(old_ones_stay);
    }
    reveal(ReadAfterStore::old_kept);
}

// ---------------------------------------------------------------- Where the program has them
/// A table of the launch as the program takes it: its argument, its value and its shape.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct TableIn {
    /// The argument.
    pub take: int,
    /// The value.
    pub value: int,
    /// Where the array begins.
    pub at: ArrayIn,
    /// Its shape.
    pub shape: Seq<u64>,
}

impl TableIn {
    /// Its type.
    pub(crate) open spec fn ty(self) -> Ty {
        Ty { element: self.at.element, shape: self.shape }
    }

    /// The value in a run.
    pub(crate) open spec fn m(self) -> HloMeaning {
        input(self.value, self.ty())
    }
}

/// **The program has the table there**, whole on chip `c`.
#[verifier::opaque]
pub(crate) open spec fn table_there(p: Program, k: KernelContract, a: TableIn, c: int) -> bool {
    &&& !float_format(a.at.element) && is_argument(p, (a.take, a.value), a.ty(), c)
    &&& points_to(launch_of(k), p.takes[a.take].slot, a.at)
}

/// Its element is the number that memory has there, where memory has one.
pub(crate) proof fn lemma_table_word(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    run: (Args, Mem, bool, RunsOwn),
    (a, c): (TableIn, int),
    i: HloIndex,
)
    requires
        table_there(p, k, a, c) && launched(p, k, run.0, run.1) && inside(a.shape, i),
        word(a.at, run.1, run.0, flat(a.shape, i)) is Some,
    ensures
        ((a.m())(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)).at)(c, i) == HloNum::Int(
            word(a.at, run.1, run.0, flat(a.shape, i))->0,
        ),
{
    let (args, m, l) = (run.0, run.1, launch_of(k));
    reveal(table_there);
    assert(0 <= a.take < p.takes.len()) by {
        reveal(is_argument);
    }
    assert(taken_at(p, l, args, m, a.take) is Some) by {
        reveal(placed);
    }
    lemma_points_to(l, p.takes[a.take].slot, a.at, args, m);
    lemma_argument_at(p, rd, k, run, (a.take, a.value), (a.ty(), c), i);
}

/// **A step's tables, and the store by its slots**, on one chip.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct StepTables {
    /// The tables as the contract names them.
    pub t: TablesSeen,
    /// Each request's pages.
    pub pages: TableIn,
    /// Each request's length.
    pub lens: TableIn,
    /// Each request's first row.
    pub starts: TableIn,
    /// The store by the table of the slots. Of its pool and its result nothing is asked here.
    pub store: PoolStore,
    /// Pages of the pool.
    pub many: int,
    /// The chip.
    pub chip: int,
}

/// What the contract says of them, of one launch.
pub(crate) open spec fn step_is(x: StepTables, m: Mem, args: Args) -> bool {
    &&& x.t.has_numbers(args) && step_fits(x.t, m, args)
    &&& 0 <= x.t.on(args) <= x.t.requests && x.t.live(args) <= x.store.at.rows
    &&& TablesSeen::number(x.t.pages, args) <= x.many
}

/// **The program has the step's tables there, and the contract asks of them what a step needs.**
#[verifier::opaque]
pub(crate) open spec fn step_there(p: Program, k: KernelContract, x: StepTables) -> bool {
    let t = x.t;
    &&& table_there(p, k, x.pages, x.chip) && x.pages.at == t.table.array() && x.pages.shape
        == seq![t.requests, t.listed]
    &&& table_there(p, k, x.lens, x.chip) && x.lens.at == t.lens.array() && x.lens.shape == seq![
        t.requests,
    ]
    &&& table_there(p, k, x.starts, x.chip) && x.starts.at == t.starts.array() && x.starts.shape
        == seq![(t.requests + 1) as u64]
    &&& 0 < t.requests < u64::MAX && 0 < t.listed && 0 < t.page
    &&& forall|m: Mem, args: Args| #[trigger]
        ints_hold(k.events[0].int_pre, m, args) ==> step_is(x, m, args)
    &&& k.items.words.len() == 0 && k.items.linear == param_sum(t.rows)
    &&& table_lies(p, k, x.store) && slots_said(k, x.store.at) && launch_fits(k, x.store.at)
    &&& x.store.at.table == t.slots.array() && x.store.chip == x.chip
}

/// **`y` reads behind a store of this step**, in the run `w` with the numbers `args`: its call has
/// the step's tables and its sizes, and its store the step's slots. Of the pool, and of what is
/// stored, nothing is asked.
#[verifier::opaque]
pub(crate) open spec fn reads_step(
    x: StepTables,
    y: ReadAfterStore,
    w: RunStart,
    args: Args,
) -> bool {
    let (z, xs) = (y.call.z, y.call.xs);
    &&& z.requests == x.t.requests && z.listed == x.t.listed && z.page == x.t.page
    &&& z.pages == x.many && z.rows == x.store.at.rows && y.rows == x.store.at.rows
    &&& xs[2] == (x.pages.m())(w) && xs[3] == (x.lens.m())(w) && xs[4] == (x.starts.m())(w)
    &&& y.call.chip == x.chip && y.from.slots == x.store.kept.slots
    &&& y.live == x.t.live(args) && y.served == x.t.on(args)
    &&& y.t.shape[0] * y.t.shape[1] == x.store.at.places()
}

/// The live rows are the contract's items.
pub(crate) proof fn lemma_live_is(p: Program, k: KernelContract, x: StepTables, args: Args, m: Mem)
    requires
        step_there(p, k, x) && launched(p, k, args, m),
    ensures
        live_rows(k, m, args) == x.t.live(args),
{
    lemma_step_is(p, k, x, (args, m));
}

/// The launch says it of this step.
proof fn lemma_step_is(p: Program, k: KernelContract, x: StepTables, (args, m): (Args, Mem))
    requires
        step_there(p, k, x) && launched(p, k, args, m),
    ensures
        step_is(x, m, args) && live_rows(k, m, args) == x.t.live(args),
{
    reveal(step_there);
    assert(step_is(x, m, args));
    // The first rows never fall, from 0 to as many as are live: so that is no negative number.
    lemma_row_ends(x.t, m, args);
    lemma_rise(x.t, m, args, 0, x.t.requests as int);
    lemma_param(x.t.rows, args, Seq::empty());
    reveal_with_fuel(sum_words, 1);
}

/// What chip `c` has of a table at row `q` and column `e`.
spec fn entry_two(x: HloValue, c: int, q: int, e: int) -> HloNum {
    (x.at)(c, seq![q, e])
}

/// The three tables of call `c` have, element by element, the numbers of memory.
#[verifier::opaque]
spec fn tables_read(t: TablesSeen, c: PagedCall, m: Mem, args: Args) -> bool {
    &&& c.z.requests == t.requests && c.z.listed == t.listed && c.z.page == t.page
    &&& c.xs[2].ty.shape == seq![t.requests, t.listed] && c.xs[3].ty.shape == seq![t.requests]
    &&& c.xs[4].ty.shape == seq![(t.requests + 1) as u64]
    &&& forall|q: int|
        0 <= q <= t.requests ==> (#[trigger] (c.xs[4].at)(c.chip, seq![q])) == HloNum::Int(
            t.first(m, args, q)->0,
        )
    &&& forall|q: int|
        0 <= q < t.requests ==> (#[trigger] (c.xs[3].at)(c.chip, seq![q])) == HloNum::Int(
            t.len(m, args, q)->0,
        )
    &&& forall|q: int, e: int|
        0 <= q < t.requests && 0 <= e < t.listed ==> #[trigger] entry_two(c.xs[2], c.chip, q, e)
            == HloNum::Int(t.listing(m, args, q * t.listed + e)->0)
}

/// So they are, for a call that has the step's tables.
proof fn lemma_step_reads(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    x: StepTables,
    run: (Args, Mem, bool, RunsOwn),
    y: ReadAfterStore,
)
    requires
        step_there(p, k, x) && launched(p, k, run.0, run.1),
        reads_step(x, y, world(p, rd, launch_of(k), run.0, run.1, run.2, run.3), run.0),
    ensures
        tables_read(x.t, y.call, run.1, run.0),
{
    let (t, c, args, m) = (x.t, y.call, run.0, run.1);
    let w = world(p, rd, launch_of(k), args, m, run.2, run.3);
    lemma_step_is(p, k, x, (args, m));
    reveal(step_there);
    reveal(reads_step);
    assert forall|q: int| 0 <= q <= t.requests implies (#[trigger] (c.xs[4].at)(c.chip, seq![q]))
        == HloNum::Int(t.first(m, args, q)->0) by {
        lemma_flat_two((t.requests + 1) as u64, 0, q, 0);
        lemma_rise(t, m, args, q, q);
        assert(inside(x.starts.shape, seq![q])) by {
            reveal(inside);
        }
        lemma_table_word(p, rd, k, run, (x.starts, x.chip), seq![q]);
    }
    assert forall|q: int| 0 <= q < t.requests implies (#[trigger] (c.xs[3].at)(c.chip, seq![q]))
        == HloNum::Int(t.len(m, args, q)->0) by {
        lemma_flat_two(t.requests, 0, q, 0);
        assert(t.len(m, args, q) is Some) by {
            reveal(lengths_stand);
        }
        assert(inside(x.lens.shape, seq![q])) by {
            reveal(inside);
        }
        lemma_table_word(p, rd, k, run, (x.lens, x.chip), seq![q]);
    }
    assert forall|q: int, e: int|
        0 <= q < t.requests && 0 <= e < t.listed implies #[trigger] entry_two(c.xs[2], c.chip, q, e)
        == HloNum::Int(t.listing(m, args, q * t.listed + e)->0) by {
        lemma_flat_two(t.requests, t.listed, q, e);
        lemma_entry_below(t, q, e);
        assert(t.listing(m, args, q * t.listed + e) is Some) by {
            reveal(pages_stand);
        }
        assert(inside(x.pages.shape, seq![q, e])) by {
            reveal(inside);
        }
        lemma_table_word(p, rd, k, run, (x.pages, x.chip), seq![q, e]);
    }
    reveal(tables_read);
}

/// Then the call's own words for its rows, lengths and pages are memory's.
proof fn lemma_read_has(t: TablesSeen, c: PagedCall, m: Mem, args: Args)
    requires
        tables_read(t, c, m, args),
    ensures
        call_has(t, c, m, args),
{
    reveal(tables_read);
    reveal(call_has);
    assert forall|q: int, e: int|
        0 <= q < t.requests && 0 <= e < t.listed implies #[trigger] c.listed(q, e) == t.listing(
        m,
        args,
        q * t.listed + e,
    )->0 by {
        assert(entry_two(c.xs[2], c.chip, q, e) is Int);
    }
}

/// And they are integers throughout.
proof fn lemma_read_known(t: TablesSeen, c: PagedCall, m: Mem, args: Args)
    requires
        tables_read(t, c, m, args) && 0 < t.requests < u64::MAX,
    ensures
        c.tables_known(),
{
    reveal(tables_read);
    reveal(PagedCall::tables_known);
    assert forall|n: int, i: HloIndex| 2 <= n < 5 && inside(c.xs[n].ty.shape, i) implies (
    #[trigger] (c.xs[n].at)(c.chip, i)) is Int by {
        reveal(inside);
        if n == 2 {
            assert(c.xs[2].ty.shape == seq![t.requests, t.listed]);
            assert(i =~= seq![i[0], i[1]]);
            assert(entry_two(c.xs[2], c.chip, i[0], i[1]) is Int);
        } else {
            assert(i =~= seq![i[0]]);
            assert((c.xs[n].at)(c.chip, seq![i[0]]) is Int);
        }
    }
}

/// The tables of the call have the numbers of memory, and are integers throughout.
proof fn lemma_step_has(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    x: StepTables,
    run: (Args, Mem, bool, RunsOwn),
    y: ReadAfterStore,
)
    requires
        step_there(p, k, x) && launched(p, k, run.0, run.1),
        reads_step(x, y, world(p, rd, launch_of(k), run.0, run.1, run.2, run.3), run.0),
    ensures
        call_has(x.t, y.call, run.1, run.0) && y.call.tables_known(),
{
    lemma_step_reads(p, rd, k, x, run, y);
    lemma_read_has(x.t, y.call, run.1, run.0);
    assert(0 < x.t.requests < u64::MAX) by {
        reveal(step_there);
    }
    lemma_read_known(x.t, y.call, run.1, run.0);
}

/// The slots are as many as the store has rows.
pub(crate) proof fn lemma_first_words(s: PoolStore, w: RunStart)
    requires
        s.at.typed(),
        s.kept.slots == first_words(
            input(s.table.1, Ty { element: s.at.table.element, shape: seq![s.at.words] }),
            s.at.table.element,
            s.at.words,
            s.at.rows,
        ),
    ensures
        (s.kept.slots)(w).ty.shape == seq![s.at.rows],
{
}

/// The slots are those of memory, and what a store asks of them is said.
proof fn lemma_step_slots(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    x: StepTables,
    run: (Args, Mem, bool, RunsOwn),
    y: ReadAfterStore,
)
    requires
        step_there(p, k, x) && launched(p, k, run.0, run.1),
        reads_step(x, y, world(p, rd, launch_of(k), run.0, run.1, run.2, run.3), run.0),
    ensures
        ({
            let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
            let places = y.t.shape[0] * y.t.shape[1];
            &&& slots_are(x.t, y, w, run.1, run.0)
            &&& (y.from.slots)(w).ty.shape == seq![y.rows]
            &&& slots_asked((y.from.slots)(w), y.call.chip, y.live, places)
            &&& slots_asked_everywhere((y.from.slots)(w), w.chips, places)
        }),
{
    let (t, args, m) = (x.t, run.0, run.1);
    let w = world(p, rd, launch_of(k), args, m, run.2, run.3);
    lemma_step_is(p, k, x, (args, m));
    assert(table_lies(p, k, x.store) && slots_said(k, x.store.at) && launch_fits(k, x.store.at)
        && x.store.at.table == t.slots.array() && x.store.chip == x.chip) by {
        reveal(step_there);
    }
    reveal(reads_step);
    lemma_table_asked(p, rd, k, x.store, run);
    lemma_table_asked_everywhere(p, rd, k, x.store, run);
    assert(w.chips == p.chips) by {
        reveal(world);
    }
    assert((y.from.slots)(w).ty.shape == seq![y.rows]) by {
        reveal(table_lies);
        lemma_first_words(x.store, w);
    }
    assert forall|r: int| 0 <= r < t.live(args) implies #[trigger] y.slot(w, r) == t.slot(
        m,
        args,
        r,
    )->0 && t.slot(m, args, r) is Some by {
        lemma_slots_are(p, rd, k, x.store, run, r);
        assert(t.slot(m, args, r) is Some) by {
            reveal(old_ones_stay);
        }
    }
    reveal(slots_are);
}

/// **What the launch says of a step's slots and tables**, of any call that has the step's tables
/// and any store by its slots, in either reading.
pub(crate) proof fn lemma_step_says(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    x: StepTables,
    run: (Args, Mem, bool, RunsOwn),
    y: ReadAfterStore,
)
    requires
        step_there(p, k, x) && launched(p, k, run.0, run.1),
        reads_step(x, y, world(p, rd, launch_of(k), run.0, run.1, run.2, run.3), run.0),
    ensures
        launch_says(y, world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)),
{
    let (t, c, args, m) = (x.t, y.call, run.0, run.1);
    let w = world(p, rd, launch_of(k), args, m, run.2, run.3);
    lemma_step_is(p, k, x, (args, m));
    lemma_step_has(p, rd, k, x, run, y);
    lemma_step_slots(p, rd, k, x, run, y);
    assert(0 < t.page) by {
        reveal(step_there);
    }
    assert(y.live == t.live(args) && y.served == t.on(args) && c.z.rows == x.store.at.rows
        && c.z.pages == x.many && y.rows == x.store.at.rows && c.z.requests == t.requests) by {
        reveal(reads_step);
    }
    lemma_call_rows(t, c, m, args);
    lemma_call_lengths(t, c, m, args);
    lemma_call_pages(t, c, m, args);
    lemma_own_placed(t, y, w, m, args);
    lemma_old_kept(t, y, w, m, args);
    assert(c.tables_right(y.live)) by {
        reveal(PagedCall::tables_right);
    }
    assert(c.start(y.served) == y.live) by {
        lemma_row_ends(t, m, args);
        reveal(call_has);
    }
    assert(y.one_step(w)) by {
        reveal(ReadAfterStore::one_step);
    }
    reveal(launch_says);
}

} // verus!
