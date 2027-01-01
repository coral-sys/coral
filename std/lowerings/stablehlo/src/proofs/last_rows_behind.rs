//! **What a read of a request's last rows finds behind the step's own store** (`lemma_row_behind`):
//! where the request had the position before the step, the row that was there, to the bit; from
//! there on the step's own row of that position, as far as it brings the number.
//!
//! It joins two statements that know nothing of each other: what a store of whole rows leaves
//! ([`super::row_store`]) and what a text reads ([`super::last_rows`]). Between them stand the two
//! facts that a contract has of a step's slots (`own_placed`, `old_kept`): each row is stored where
//! its request's list says, and none where a request had a position.
//!
//! It is of a store with a place for every row (`block` 1). Of a store with one place a block it is
//! not said which entries a row sees.
#[cfg(verus_keep_ghost)]
use super::{array_places::lemma_index_of, attended::*, attention::*, last_rows::*, rows::cell};
#[cfg(verus_keep_ghost)]
use super::{row_store::*, store::*};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_div_basics, lemma_fundamental_div_mod_converse, lemma_mod_bound};
use vstd::prelude::*;

verus! {

/// **Number `e` of the row at position `j` of request `r`** behind the step's store: the pool's own
/// from before the step, or that of the step's row whose position it is.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn row_behind(
    y: ReadAfterStore,
    (k, a): (RowPool, RowArrays),
    w: RunStart,
    (r, j, e): (int, int, int),
) -> HloNum {
    let c = y.call.chip;
    if j < y.had(r) || !k.brings(e) {
        ((a.pool)(w).at)(c, in_line(k.t.shape, k.wide, line_of(y.call, r, j), e))
    } else {
        cell((a.new)(w), c, y.call.start(r) + (j - y.had(r)), e - k.first)
    }
}

/// The store is the step's: it has a place for each row, as many positions as the lists have pages
/// for, and goes by the slots of which the contract speaks.
#[verifier::opaque]
pub open spec fn stores_the_step(
    y: ReadAfterStore,
    (k, a): (RowPool, RowArrays),
    w: RunStart,
) -> bool {
    &&& k.fits() && k.block == 1 && k.places == y.call.z.pages * y.call.z.page && 0 < y.call.z.page
    &&& (a.slots)(w) == (y.from.slots)(w) && y.one_step(w) && y.live <= y.rows
    &&& k.asked((a.slots)(w), w.chips, (y.call.chip, y.live))
    &&& y.call.tables_right(y.live) && y.own_placed(w) && y.old_kept(w)
}

/// Number `e` of a line of the pool, by the index that has it.
pub(crate) proof fn lemma_in_line(k: RowPool, line: int, e: int)
    requires
        k.fits() && 0 <= line < k.places && 0 <= e < k.wide,
    ensures
        inside(k.t.shape, in_line(k.t.shape, k.wide, line, e)),
        k.place(in_line(k.t.shape, k.wide, line, e)) == line,
        k.number(in_line(k.t.shape, k.wide, line, e)) == e,
{
    reveal(RowPool::fits);
    lemma_line_inside(line, e, k.places, k.wide);
    lemma_index_of(k.t.shape, line * k.wide + e);
    lemma_fundamental_div_mod_converse(line * k.wide + e, k.wide, line, e);
}

/// With a place for every row, the row at a slot stands at that very place.
proof fn lemma_each_its_place(s: int)
    ensures
        closed_place(s, 1) == if s >= 0 {
            s
        } else {
            -1
        },
{
    lemma_div_basics(s);
    lemma_mod_bound(s, 1);
}

/// A position of a request up to its last row: which line of the pool, and that it is one.
proof fn lemma_line_of_position(y: ReadAfterStore, r: int, j: int)
    requires
        y.call.tables_right(y.live) && 0 < y.call.z.page,
        0 <= r < y.call.z.requests && 0 <= j < y.call.len(r),
    ensures
        line_of(y.call, r, j) == y.pool_row(r, j),
        0 <= line_of(y.call, r, j) < y.call.z.pages * y.call.z.page,
{
    let x = y.call;
    assert(j < x.z.listed * x.z.page) by {
        reveal(PagedCall::tables_right);
        reveal(PagedCall::lengths_right);
    }
    lemma_on_its_page(j, x.z.listed, x.z.page);
    let q = j / x.z.page;
    assert(0 <= x.listed(r, q) < x.z.pages) by {
        reveal(PagedCall::tables_right);
        reveal(PagedCall::pages_right);
    }
    lemma_line_inside(x.listed(r, q), j % x.z.page, x.z.pages, x.z.page);
}

/// Which rows of the step stand at a line: the one whose slot it is.
proof fn lemma_stored_there(
    y: ReadAfterStore,
    (k, a): (RowPool, RowArrays),
    w: RunStart,
    (u, line): (int, int),
)
    requires
        stores_the_step(y, (k, a), w) && 0 <= u < y.rows && 0 <= line,
    ensures
        is_stored_at(k, (a.slots)(w), y.call.chip, (u, line)) <==> u < y.live && y.slot(w, u)
            == line,
{
    let (slots, c) = ((a.slots)(w), y.call.chip);
    reveal(stores_the_step);
    reveal(ReadAfterStore::one_step);
    assert(slots.ty.shape[0] == y.rows);
    assert(index_at(slots, c, u) is Int && (y.live <= u ==> slot_of(slots, c, u) < 0)) by {
        reveal(slots_asked);
        reveal(slots_known);
        reveal(none_past);
    }
    lemma_each_its_place(slot_of(slots, c, u));
}

/// **What stands behind the store at a position that a row of the step sees.**
pub proof fn lemma_row_behind(
    y: ReadAfterStore,
    (k, a): (RowPool, RowArrays),
    out: HloMeaning,
    w: RunStart,
    (t, r): (int, int),
    (j, e): (int, int),
)
    requires
        stores_rows(k, y.rows, a, out) && stores_the_step(y, (k, a), w),
        y.call.is_row_of(t, r) && 0 <= r < y.served,
        0 <= j <= y.call.position(t, r) && 0 <= e < k.wide,
    ensures
        (out(w).at)(y.call.chip, in_line(k.t.shape, k.wide, line_of(y.call, r, j), e))
            == row_behind(y, (k, a), w, (r, j, e)),
{
    let (x, c, line) = (y.call, y.call.chip, line_of(y.call, r, j));
    let i = in_line(k.t.shape, k.wide, line, e);
    assert(k.fits() && k.places == x.z.pages * x.z.page && 0 < x.z.page && x.tables_right(y.live)
        && y.served <= x.z.requests) by {
        reveal(stores_the_step);
        reveal(ReadAfterStore::one_step);
    }
    lemma_place_of_row(x, y.live, t, r);
    lemma_line_of_position(y, r, j);
    lemma_in_line(k, line, e);
    assert(row_left_at(k, y.rows, a, out, (w, c), i)) by {
        reveal(stores_the_step);
        reveal(stores_rows);
        assert(k.asked((a.slots)(w), w.chips, (c, y.live)));
    }
    if j < y.had(r) {
        assert forall|u: int| 0 <= u < y.rows implies !#[trigger] is_stored_at(
            k,
            (a.slots)(w),
            c,
            (u, line),
        ) by {
            lemma_stored_there(y, (k, a), w, (u, line));
            if u < y.live && y.slot(w, u) == line {
                reveal(stores_the_step);
                reveal(ReadAfterStore::old_kept);
                assert(y.slot(w, u) != y.pool_row(r, j));
            }
        }
        reveal(row_left_at);
    } else if k.brings(e) {
        let u = x.start(r) + (j - y.had(r));
        assert(x.is_row_of(u, r) && x.position(u, r) == j && 0 <= u < y.live && y.live <= y.rows)
            by {
            lemma_live_row(x, y.live, r);
            reveal(stores_the_step);
        }
        assert(y.slot(w, u) == line) by {
            reveal(stores_the_step);
            reveal(ReadAfterStore::own_placed);
        }
        lemma_stored_there(y, (k, a), w, (u, line));
        reveal(row_left_at);
        assert(is_stored_at(k, (a.slots)(w), c, (u, line)));
    } else {
        reveal(row_left_at);
    }
}

/// The rows of a request are live ones, from the first on.
pub(crate) proof fn lemma_live_row(x: PagedCall, live: int, r: int)
    requires
        x.tables_right(live) && 0 <= r < x.z.requests && x.start(r) < x.start(r + 1),
    ensures
        0 <= x.start(r) && x.start(r + 1) <= live,
{
    lemma_place_of_row(x, live, x.start(r), r);
    lemma_place_of_row(x, live, x.start(r + 1) - 1, r);
    reveal(PagedCall::tables_right);
    lemma_ends_live(x, live, r + 1);
}

/// No request begins behind the live rows.
proof fn lemma_ends_live(x: PagedCall, live: int, r: int)
    requires
        x.rows_by_request(live) && 0 <= r <= x.z.requests,
    ensures
        x.start(r) <= live,
    decreases x.z.requests - r,
{
    reveal(PagedCall::rows_by_request);
    if r < x.z.requests {
        lemma_ends_live(x, live, r + 1);
        assert(x.start(r) <= x.start(r + 1));
    }
}

/// **The last rows that a text reads behind the store**: each is the request's own of its position,
/// the old ones as they were and then the step's, up to the row itself.
pub proof fn lemma_last_rows_behind(
    y: ReadAfterStore,
    (k, a): (RowPool, RowArrays),
    out: HloMeaning,
    w: RunStart,
    (t, r): (int, int),
    places: int,
)
    requires
        stores_rows(k, y.rows, a, out) && stores_the_step(y, (k, a), w) && 0 < places,
        out(w).ty.shape == k.t.shape && y.call.is_row_of(t, r) && 0 <= r < y.served,
    ensures
        ({
            let (n, own) = (rows_there(y.call, (t, r), places), y.call.position(t, r));
            let rows = last_rows_of(y.call, (out(w), k.wide), (t, r), places);
            &&& rows.len() == n && 0 < n <= places
            &&& forall|m: int, e: int|
                0 <= m < n && 0 <= e < k.wide ==> #[trigger] rows[m].get(e) == row_behind(
                    y,
                    (k, a),
                    w,
                    (r, own - (n - 1) + m, e),
                )
        }),
{
    let (n, own) = (rows_there(y.call, (t, r), places), y.call.position(t, r));
    let rows = last_rows_of(y.call, (out(w), k.wide), (t, r), places);
    assert(y.call.tables_right(y.live)) by {
        reveal(stores_the_step);
    }
    lemma_place_of_row(y.call, y.live, t, r);
    assert forall|m: int, e: int| 0 <= m < n && 0 <= e < k.wide implies #[trigger] rows[m].get(e)
        == row_behind(y, (k, a), w, (r, own - (n - 1) + m, e)) by {
        lemma_row_behind(y, (k, a), out, w, (t, r), (own - (n - 1) + m, e));
    }
}

} // verus!
