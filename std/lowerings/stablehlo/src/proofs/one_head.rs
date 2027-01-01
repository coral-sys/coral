//! **A pool with several key heads, looked at as one with a single one** (`as_one_head`): a
//! position's key is its heads one behind the other, so `[pages, page, 2, G, D]` has the same
//! elements in the same order as `[pages, page, 2, 1, G * D]`. A contract knows a key as one row of
//! numbers. So what is shown of an attention node behind a step's own store
//! ([`crate::proofs::attention`]), which is said of a pool with one key head, holds for a pool with
//! several, looked at so: here is what a store leaves (`lemma_stores_as_one`), what the call reads
//! (`lemma_one_view_reads`), and what a request has (`lemma_one_member`).
//!
//! The heads come back in one place: number `e` of a key is number `e % D` of its head `e / D`.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::{lemma_index_of, lemma_place_of},
    attended::*,
    attention::*,
    attention_windowed::*,
    indices::lemma_split_row,
    member_list::*,
    rows::*,
    store::*,
    windowed_behind::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod_converse, lemma_mod_bound,
        lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
        lemma_mul_strictly_positive,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The pool
/// The type of the pool `t` with all key heads of a position as one.
// verus-lint: allow(no-new-open-spec): a type by name
pub open spec fn as_one_head(t: Ty) -> Ty {
    Ty {
        element: t.element,
        shape: seq![t.shape[0], t.shape[1], 2, 1, (t.shape[3] * t.shape[4]) as u64],
    }
}

/// The same element by its key head.
// verus-lint: allow(no-new-open-spec): an index by name
pub open spec fn by_key_head(t: Ty, x: PoolElement) -> PoolElement {
    PoolElement { head: x.number / t.shape[4] as int, number: x.number % t.shape[4] as int, ..x }
}

/// **One element, by either index**: it has one place in memory, one slot and one place in its row.
pub(crate) proof fn lemma_one_place(t: Ty, x: PoolElement)
    requires
        is_pool(t) && inside(as_one_head(t).shape, x.index()),
    ensures
        inside(t.shape, by_key_head(t, x).index()),
        flat(t.shape, by_key_head(t, x).index()) == flat(as_one_head(t).shape, x.index()),
        unflat(t.shape, flat(as_one_head(t).shape, x.index())) == by_key_head(t, x).index(),
        by_key_head(t, x).slot(t) == x.slot(as_one_head(t)),
        by_key_head(t, x).in_row(t) == x.number && x.in_row(as_one_head(t)) == x.number,
{
    reveal(is_pool);
    let (own, one, y) = (t.shape, as_one_head(t).shape, by_key_head(t, x));
    let (heads, dim) = (own[3], own[4]);
    let i = x.index();
    assert(0 <= x.head < 1 && 0 <= x.number < heads * dim && 0 <= x.page < own[0] && 0 <= x.position
        < own[1] && 0 <= x.half < 2) by {
        reveal(inside);
        assert(i[0] < one[0] && i[1] < one[1] && i[2] < one[2] && i[3] < one[3] && i[4] < one[4]);
    }
    lemma_split_row(heads, dim, x.number);
    assert(inside(own, y.index())) by {
        reveal(inside);
    }
    let front = (x.page * own[1] + x.position) * 2 + x.half;
    lemma_flat_five(own, y.index());
    lemma_flat_five(one, i);
    assert(flat(own, y.index()) == (front * heads + y.head) * dim + y.number);
    assert(flat(one, i) == (front * 1 + 0) * (heads * dim) + x.number);
    lemma_mul_is_distributive_add_other_way(dim as int, front * heads, y.head);
    lemma_mul_is_associative(front, heads as int, dim as int);
    lemma_mul_basics(front);
    lemma_mul_basics(heads * dim);
    lemma_place_of(own, y.index());
}

/// The two have as many elements.
pub(crate) proof fn lemma_one_volume(t: Ty)
    requires
        is_pool(t),
    ensures
        volume(as_one_head(t).shape) == volume(t.shape),
{
    reveal(is_pool);
    let (own, one) = (t.shape, as_one_head(t).shape);
    lemma_volume_five(own);
    lemma_volume_five(one);
    let front = own[0] * own[1] * 2;
    lemma_mul_basics(front);
    lemma_mul_is_associative(front, own[3] as int, own[4] as int);
}

/// How many elements a shape of five numbers has.
proof fn lemma_volume_five(s: Seq<u64>)
    requires
        s.len() == 5,
    ensures
        volume(s) == s[0] * s[1] * s[2] * s[3] * s[4],
{
    let (a, b, c, d) = (
        s.drop_last(),
        s.drop_last().drop_last(),
        s.drop_last().drop_last().drop_last(),
        s.drop_last().drop_last().drop_last().drop_last(),
    );
    assert(volume(s) == volume(a) * s[4]);
    assert(volume(a) == volume(b) * s[3]);
    assert(volume(b) == volume(c) * s[2]);
    assert(volume(c) == volume(d) * s[1]);
    assert(volume(d) == volume(d.drop_last()) * s[0]);
    assert(volume(d.drop_last()) == 1);
    lemma_mul_basics(s[0] as int);
}

/// What the reshaped pool has at an index is what the pool has at the same element.
pub(crate) proof fn lemma_seen_as_one(t: Ty, pool: HloMeaning, w: RunStart, c: int, x: PoolElement)
    requires
        is_pool(t) && typed_as(pool, t) && inside(as_one_head(t).shape, x.index()),
        w.exact || t.element is U16 || t.element is U32,
    ensures
        (means::reshape(pool, as_one_head(t))(w).at)(c, x.index()) == (pool(w).at)(
            c,
            by_key_head(t, x).index(),
        ),
{
    lemma_one_place(t, x);
    reveal(typed_as);
}

/// The arrays of a store, its pool looked at so.
// verus-lint: allow(no-new-open-spec): the arrays by name
pub open spec fn kept_as_one(t: Ty, a: StoreArrays) -> StoreArrays {
    StoreArrays { pool: means::reshape(a.pool, as_one_head(t)), ..a }
}

/// It is a pool too, and its rows are as long.
pub(crate) proof fn lemma_is_pool_as_one(t: Ty)
    requires
        is_pool(t),
    ensures
        is_pool(as_one_head(t)),
        as_one_head(t).shape[3] * as_one_head(t).shape[4] == t.shape[3] * t.shape[4],
{
    reveal(is_pool);
    lemma_mul_basics(t.shape[3] * t.shape[4]);
}

/// **A store into the pool is that store into it looked at as one with one key head.**
pub(crate) proof fn lemma_stores_as_one(t: Ty, rows: u64, a: StoreArrays, left: HloMeaning)
    requires
        is_pool(t) && typed_as(a.pool, t) && typed_as(left, t),
        stores(t, rows, a, left),
    ensures
        stores(as_one_head(t), rows, kept_as_one(t, a), means::reshape(left, as_one_head(t))),
{
    let (one, b, out) = (as_one_head(t), kept_as_one(t, a), means::reshape(left, as_one_head(t)));
    let places = t.shape[0] * t.shape[1];
    assert(t.element is U16 || t.element is U32) by {
        reveal(is_pool);
    }
    reveal(stores);
    assert forall|w: RunStart, c: int, live: int, x: PoolElement| #[trigger]
        slots_asked((b.slots)(w), c, live, one.shape[0] * one.shape[1]) && slots_asked_everywhere(
            (b.slots)(w),
            w.chips,
            one.shape[0] * one.shape[1],
        ) && inside(one.shape, x.index()) implies #[trigger] stored_at(
        one,
        rows,
        b,
        out,
        w,
        c,
        x,
    ) by {
        let y = by_key_head(t, x);
        assert(slots_asked((a.slots)(w), c, live, places));
        lemma_one_place(t, x);
        lemma_seen_as_one(t, a.pool, w, c, x);
        lemma_seen_as_one(t, left, w, c, x);
        assert(stored_at(t, rows, a, left, w, c, y));
        assert(y.half == x.half);
        reveal(stored_at);
    }
}

// ---------------------------------------------------------------- The call
/// The pool in the order of a kernel with one key head, where a half and its head are exchanged.
// verus-lint: allow(no-new-open-spec): a type by name
pub open spec fn one_in_order(t: Ty) -> Ty {
    let s = as_one_head(t).shape;
    Ty { element: t.element, shape: seq![s[0], s[1], 1, 2, s[4]] }
}

/// **The call as a contract sees it**: a key and a value are one head of `kv_heads * dim` numbers,
/// and the pool is `left`. The tables, the rows and the chip are the call's own. No kernel is asked
/// of it: it says what is read, and [`WindowedCall`] what comes of it.
// verus-lint: allow(no-new-open-spec): the call by name
pub open spec fn one_view(x: WindowedCall, t: Ty, left: HloMeaning, w: RunStart) -> PagedCall {
    let (c, one) = (x.call, means::reshape(left, as_one_head(t)));
    PagedCall {
        z: PagedSizes { dim: x.kv_heads * c.z.dim, ..c.z },
        xs: seq![c.xs[0], means::reshape(one, one_in_order(t))(w), c.xs[2], c.xs[3], c.xs[4]],
        chip: c.chip,
    }
}

/// The store and the call as the contract sees them, of the same step.
// verus-lint: allow(no-new-open-spec): the read by name
pub open spec fn one_read(b: WindowedBehind, left: HloMeaning, w: RunStart) -> ReadAfterStore {
    ReadAfterStore {
        call: one_view(b.x, b.y.t, left, w),
        t: as_one_head(b.y.t),
        from: kept_as_one(b.y.t, b.y.from),
        ..b.y
    }
}

/// It reads the pool that is left, looked at so.
pub(crate) proof fn lemma_one_view_reads(b: WindowedBehind, left: HloMeaning, w: RunStart)
    requires
        b.one_call() && is_pool(b.y.t) && typed_as(left, b.y.t),
    ensures
        one_read(b, left, w).reads(w, means::reshape(left, as_one_head(b.y.t))),
{
    let (y, one) = (one_read(b, left, w), means::reshape(left, as_one_head(b.y.t)));
    let s = y.t.shape;
    reveal(WindowedBehind::one_call);
    assert(s[4] == b.x.kv_heads * b.x.call.z.dim) by {
        reveal(is_pool);
    }
    reveal(ReadAfterStore::reads);
    assert forall|x: PoolElement| inside(s, x.index()) implies #[trigger] (one(w).at)(
        y.call.chip,
        x.index(),
    ) == (y.call.xs[1].at)(y.call.chip, seq![x.page, x.position, x.head, x.half, x.number]) by {
        lemma_half_place(s[0], s[1], s[4], x.index());
    }
}

/// The tables of two calls are the same, whatever the calls read by them.
// verus-lint: allow(no-new-open-spec): the shared premise of the proofs below
pub open spec fn same_tables(c: PagedCall, d: PagedCall) -> bool {
    &&& c.chip == d.chip && c.xs[2] == d.xs[2] && c.xs[3] == d.xs[3] && c.xs[4] == d.xs[4]
    &&& c.z.rows == d.z.rows && c.z.pages == d.z.pages && c.z.page == d.z.page
    &&& c.z.requests == d.z.requests && c.z.listed == d.z.listed
}

/// So what the contract asks of the ones it asks of the others.
pub(crate) proof fn lemma_same_tables(c: PagedCall, d: PagedCall, live: int)
    requires
        same_tables(c, d) && c.tables_right(live),
    ensures
        d.tables_right(live),
{
    reveal(PagedCall::tables_right);
    assert(d.tables_known()) by {
        reveal(PagedCall::tables_known);
        assert forall|k: int, i: HloIndex| 2 <= k < 5 && inside(d.xs[k].ty.shape, i) implies (
        #[trigger] (d.xs[k].at)(d.chip, i)) is Int by {
            assert(c.xs[k] == d.xs[k]);
            assert((c.xs[k].at)(c.chip, i) is Int);
        }
    }
    assert(d.rows_by_request(live)) by {
        reveal(PagedCall::rows_by_request);
        assert forall|r: int| 0 <= r < d.z.requests implies 0 <= #[trigger] d.start(r) <= d.start(
            r + 1,
        ) by {
            assert(c.start(r) == d.start(r));
        }
        assert(c.start(0) == d.start(0) && c.start(c.z.requests) == d.start(d.z.requests));
    }
    assert(d.lengths_right()) by {
        reveal(PagedCall::lengths_right);
        assert forall|r: int| 0 <= r < d.z.requests implies d.start(r + 1) - d.start(r) <= (
        #[trigger] d.len(r)) <= d.z.listed * d.z.page by {
            assert(c.len(r) == d.len(r));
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

/// **The call stands behind the step's store by its heads**, if it does so as the contract sees it:
/// the slots and the tables are one, and the store and the pool that it read are given beside it.
pub(crate) proof fn lemma_stands_by_heads(b: WindowedBehind, w: RunStart, left: HloMeaning)
    requires
        b.one_call() && b.reads(w, left) && stores(b.y.t, b.y.rows, b.y.from, left),
        stands_behind(one_read(b, left, w), w, means::reshape(left, as_one_head(b.y.t))),
    ensures
        windowed_stands_behind(b, w, left),
{
    let (y, o) = (b.y, one_read(b, left, w));
    assert(y.call == b.x.call) by {
        reveal(WindowedBehind::one_call);
    }
    assert(same_tables(o.call, y.call));
    reveal(stands_behind);
    lemma_same_tables(o.call, y.call, y.live);
    assert(y.one_step(w)) by {
        reveal(ReadAfterStore::one_step);
    }
    assert(y.own_placed(w)) by {
        reveal(ReadAfterStore::own_placed);
        assert forall|t: int, r: int|
            0 <= t < y.live && 0 <= r < y.served && #[trigger] y.call.is_row_of(
                t,
                r,
            ) implies y.slot(w, t) == y.pool_row(r, y.call.position(t, r)) by {
            assert(o.call.is_row_of(t, r));
            assert(o.slot(w, t) == o.pool_row(r, o.call.position(t, r)));
        }
    }
    assert(y.old_kept(w)) by {
        reveal(ReadAfterStore::old_kept);
        assert forall|t: int, r: int, j: int|
            0 <= t < y.live && 0 <= r < y.served && 0 <= j < y.had(r) && 0 <= #[trigger] y.slot(
                w,
                t,
            ) implies y.slot(w, t) != #[trigger] y.pool_row(r, j) by {
            assert(o.had(r) == y.had(r));
            assert(o.slot(w, t) != o.pool_row(r, j));
        }
    }
    reveal(windowed_stands_behind);
}

// ---------------------------------------------------------------- What a request has
/// A listed position of a request lies on a page of the pool.
proof fn lemma_position_on_page(c: PagedCall, live: int, r: int, j: int)
    requires
        c.tables_right(live) && 0 <= r < c.z.requests && 0 <= j < c.len(r) && 0 < c.z.page,
    ensures
        0 <= c.listed(r, j / c.z.page) < c.z.pages && 0 <= j % c.z.page < c.z.page,
{
    let z = c.z;
    reveal(PagedCall::tables_right);
    assert(j < z.listed * z.page) by {
        reveal(PagedCall::lengths_right);
    }
    lemma_mod_bound(j, z.page);
    lemma_mul_is_commutative(z.listed, z.page);
    lemma_multiply_divide_lt(j, z.page, z.listed);
    lemma_div_pos_is_pos(j, z.page);
    reveal(PagedCall::pages_right);
}

/// **Number `e` of a key or a value is one number, by either view**: number `e % dim` of its head
/// `e / dim`.
pub(crate) proof fn lemma_one_member(
    b: WindowedBehind,
    w: RunStart,
    left: HloMeaning,
    (r, half): (int, int),
    j: int,
    e: int,
)
    requires
        windowed_stands_behind(b, w, left) && is_pool(b.y.t) && typed_as(b.y.from.pool, b.y.t),
        0 <= r < b.y.served && 0 <= half < 2 && 0 <= j < b.x.call.len(r),
        0 <= e < b.x.kv_heads * b.x.call.z.dim,
    ensures
        one_read(b, left, w).member(w, r, half, j, e) == b.member(
            w,
            (r, half),
            j,
            (e / b.x.call.z.dim, e % b.x.call.z.dim),
        ),
{
    reveal(ReadAfterStore::member);
    let (c, y, o, t) = (b.x.call, b.y, one_read(b, left, w), b.y.t);
    reveal(windowed_stands_behind);
    reveal(WindowedBehind::one_call);
    lemma_split_row(t.shape[3], t.shape[4], e);
    assert(o.had(r) == y.had(r));
    if j < y.had(r) {
        assert(r < c.z.requests) by {
            reveal(ReadAfterStore::one_step);
        }
        lemma_position_on_page(c, y.live, r, j);
        let x = PoolElement {
            page: c.listed(r, j / c.z.page),
            position: j % c.z.page,
            half,
            head: 0,
            number: e,
        };
        assert(inside(as_one_head(t).shape, x.index())) by {
            reveal(inside);
            reveal(is_pool);
        }
        lemma_seen_as_one(t, y.from.pool, w, c.chip, x);
        assert(o.call.listed(r, j / c.z.page) == x.page);
    }
}

/// **A request that is whole as the contract sees it is whole by its heads.**
pub(crate) proof fn lemma_whole_by_heads(b: WindowedBehind, w: RunStart, left: HloMeaning, r: int)
    requires
        windowed_stands_behind(b, w, left) && is_pool(b.y.t) && typed_as(b.y.from.pool, b.y.t),
        stands_behind(one_read(b, left, w), w, means::reshape(left, as_one_head(b.y.t))),
        0 <= r < b.y.served && one_read(b, left, w).call.request_whole(w, r),
    ensures
        b.x.request_whole(w, r),
{
    reveal(ReadAfterStore::member);
    let (x, o, one) = (b.x, one_read(b, left, w), means::reshape(left, as_one_head(b.y.t)));
    let dim = x.call.z.dim;
    assert(0 < dim && 0 < x.kv_heads) by {
        reveal(windowed_stands_behind);
        reveal(WindowedBehind::one_call);
    }
    lemma_reads_as_extended(o, w, one);
    assert forall|half: int, j: int, g: int, e: int|
        0 <= half < 2 && 0 <= j < x.call.len(r) && 0 <= g < x.kv_heads && 0 <= e < dim implies (
    #[trigger] x.kept(w, (r, half), j, (g, e))) is Real by {
        let n = g * dim + e;
        lemma_number_of_head(x.kv_heads, dim, (g, e));
        assert(o.call.len(r) == x.call.len(r));
        assert(o.call.kept(w, r, half, j, n) is Real) by {
            reveal(PagedCall::request_whole);
        }
        assert(o.call.kept(w, r, half, j, n) == o.member(w, r, half, j, n)) by {
            reveal(stands_behind);
            reveal(ReadAfterStore::reads_as_extended);
        }
        lemma_one_member(b, w, left, (r, half), j, n);
        lemma_windowed_reads(b, w, left, (r, half), j, (g, e));
    }
    reveal(WindowedCall::request_whole);
}

/// The place of a head's number in its row.
proof fn lemma_number_of_head(heads: int, dim: int, (g, e): (int, int))
    requires
        0 <= g < heads && 0 <= e < dim,
    ensures
        0 <= g * dim + e < heads * dim,
        (g * dim + e) / dim == g && (g * dim + e) % dim == e,
{
    lemma_fundamental_div_mod_converse(g * dim + e, dim, g, e);
    lemma_mul_nonnegative(g, dim);
    vstd::arithmetic::mul::lemma_mul_inequality(g + 1, heads, dim);
    lemma_mul_is_distributive_add_other_way(dim, g, 1);
    lemma_mul_basics(dim);
}

/// **A row takes what the contract has of the positions that it sees**: the heads of each key and
/// value one behind the other.
pub(crate) proof fn lemma_taken_by_heads(
    b: WindowedBehind,
    w: RunStart,
    left: HloMeaning,
    q: HloMeaning,
    (t, r): (int, int),
)
    requires
        windowed_stands_behind(b, w, left) && is_pool(b.y.t) && typed_as(b.y.from.pool, b.y.t),
        0 <= r < b.y.served && b.x.call.is_row_of(t, r) && 0 <= b.x.window,
    ensures
        windowed_taken_by(b, w, q, (t, r)) == taken_from(
            one_read(b, left, w),
            w,
            q,
            (t, r),
            b.x.sees_from(t, r),
        ),
{
    reveal(ReadAfterStore::member);
    let (x, o) = (b.x, one_read(b, left, w));
    let (dim, wide) = (x.call.z.dim, x.kv_heads * x.call.z.dim);
    let (from, n) = (x.sees_from(t, r), x.call.position(t, r) + 1);
    assert(x.call.tables_right(b.y.live) && 0 < dim && 0 < x.kv_heads) by {
        reveal(windowed_stands_behind);
        reveal(WindowedBehind::one_call);
    }
    lemma_place_of_row(x.call, b.y.live, t, r);
    lemma_mul_strictly_positive(x.kv_heads, dim);
    assert(o.call.position(t, r) == x.call.position(t, r));
    assert forall|half: int| 0 <= half < 2 implies #[trigger] seen_by(b, w, (t, r), half)
        == list_of(members_from(o, w, (r, half), (from, n))) by {
        reveal(list_of);
        let l = members_from(o, w, (r, half), (from, n));
        let (mine, theirs) = (seen_by(b, w, (t, r), half), list_of(l));
        assert(0 <= from < n && mine.len() == n - from && theirs.len() == n - from);
        assert forall|j: int| 0 <= j < n - from implies #[trigger] mine[j] == theirs[j] by {
            assert(l[j].len() == wide as nat);
            assert(mine[j].len() == wide as nat && theirs[j].len() == wide as nat);
            assert forall|e: int| 0 <= e < wide implies #[trigger] mine[j][e] == theirs[j][e] by {
                lemma_one_member(b, w, left, (r, half), from + j, e);
                assert(l[j].get(e) == o.member(w, r, half, from + j, e));
            }
            assert(mine[j] =~= theirs[j]);
        }
        assert(mine =~= theirs);
    }
    assert(windowed_taken_by(b, w, q, (t, r)) =~= taken_from(o, w, q, (t, r), from));
}

} // verus!
