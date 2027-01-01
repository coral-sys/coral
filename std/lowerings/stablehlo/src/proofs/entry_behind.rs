//! **What a read of a request's entries finds behind the step's own store of them**
//! (`lemma_entry_behind`, `lemma_entries_behind`): DeepSeek-V4 keeps one entry for each closed
//! block of a request, makes those of the blocks that the step closes, and reads them in the same
//! launch. So a row finds the entry of a block that was closed before the step as it was, to the
//! bit, and of a block that a row of the step closes the one that was made for that row, for every
//! block that is closed at the row's own position.
//!
//! All is counted in the step's positions: entry `m` is that of positions `m * block` up to
//! `(m + 1) * block - 1`, and the row at the last of them closes it. So the facts that a contract
//! has of the step's slots (`own_placed`, `old_kept`) are those of any store, for pages of `page`
//! entries, which are `page * block` positions.
//!
//! **The stored rows are not the step's**: the host names the rows that close a block, and the text
//! makes an entry for each of these ([`EntriesAfterStore::which`]). What is found is the made row
//! that the list has for the closing row, whatever its number in the list.
//!
//! How many numbers an entry has, which of them a store brings and how the array is laid out are
//! the store's own words ([`RowPool`]), so an entry may be stored in parts.
#[cfg(verus_keep_ghost)]
use super::{attended::*, first_entries::*, last_rows::*, last_rows_behind::*, rows::cell, store::*};
#[cfg(verus_keep_ghost)]
use super::row_store::*;
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
use crate::proofs::{
    attention::ReadAfterStore,
    row_store::{RowArrays, RowPool},
};
#[cfg(verus_keep_ghost)]
use crate::proofs::attention::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
        lemma_mod_bound,
    },
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// A store of entries and a read of them in one launch.
pub ghost struct EntriesAfterStore {
    /// The step: the requests' tables, a page of them being `page * block` positions, and the slot
    /// of each row among the positions.
    pub steps: ReadAfterStore,
    /// Entries of a page.
    pub page: int,
    /// The pool, with one place a block.
    pub k: RowPool,
    /// What the store reads. Its slots are those of the made rows, which the list names.
    pub a: RowArrays,
    /// How many rows are made.
    pub made: u64,
    /// `[made]`: which row of the step each is made for, -1 for none.
    pub which: HloMeaning,
}

impl EntriesAfterStore {
    /// The line of the pool at which entry `m` of request `r` stands.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn line(self, r: int, m: int) -> int {
        entry_line((self.steps.call.xs[2], self.steps.call.chip), self.page, (r, m))
    }

    /// The position of the row that closes block `m`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn closes_at(self, m: int) -> int {
        (m + 1) * self.k.block - 1
    }

    /// Block `m` of request `r` is closed at row `t`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn is_closed(self, (t, r): (int, int), m: int) -> bool {
        0 <= m && self.closes_at(m) <= self.steps.call.position(t, r)
    }

    /// Made row `q` is that of row `t` of the step.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn is_made_for(self, w: RunStart, (q, t): (int, int)) -> bool {
        0 <= q < self.made && index_at((self.which)(w), self.steps.call.chip, q) == HloNum::Int(t)
    }

    /// Each made row goes by the slot of the row that the list names for it; where it names none,
    /// nothing is stored.
    #[verifier::opaque]
    pub open spec fn goes_by_which(self, w: RunStart) -> bool {
        let (y, c) = (self.steps, self.steps.call.chip);
        forall|q: int|
            0 <= q < self.made ==> {
                let t = #[trigger] index_at((self.which)(w), c, q);
                &&& t is Int
                &&& if t->Int_0 >= 0 {
                    t->Int_0 < y.live && slot_of((self.a.slots)(w), c, q) == y.slot(w, t->Int_0)
                } else {
                    slot_of((self.a.slots)(w), c, q) < 0
                }
            }
    }

    /// The list names every row of the step that closes a block.
    #[verifier::opaque]
    pub open spec fn names_the_closing(self, w: RunStart) -> bool {
        forall|t: int|
            0 <= t < self.steps.live && closed_place(#[trigger] self.steps.slot(w, t), self.k.block)
                >= 0 ==> exists|q: int| #[trigger] self.is_made_for(w, (q, t))
    }

    /// **The store is the step's**: pages of whole blocks, as many places as the lists have pages
    /// for, the slots as the contract says them, and the list as the host gives it.
    #[verifier::opaque]
    pub open spec fn stores_the_step(self, w: RunStart) -> bool {
        let y = self.steps;
        &&& self.k.fits() && 0 < self.page && y.call.z.page == self.page * self.k.block
        &&& self.k.places == y.call.z.pages * self.page && y.one_step(w) && y.live <= y.rows
        &&& y.call.tables_right(y.live) && y.own_placed(w) && y.old_kept(w)
        &&& exists|n: int| #[trigger] self.k.asked((self.a.slots)(w), w.chips, (y.call.chip, n))
        &&& (self.a.slots)(w).ty.shape == seq![self.made]
        &&& self.goes_by_which(w) && self.names_the_closing(w)
    }

    /// **What `found` has to be as number `e` of entry `m` of request `r`**: the pool's own from
    /// before the step, if the block was closed then or the store does not bring the number; else
    /// that of the row made for the step's row that closes the block, and there is one.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn is_entry(
        self,
        w: RunStart,
        (r, m, e): (int, int, int),
        found: HloNum,
    ) -> bool {
        let (y, c, j) = (self.steps, self.steps.call.chip, self.closes_at(m));
        if j < y.had(r) || !self.k.brings(e) {
            found == ((self.a.pool)(w).at)(
                c,
                in_line(self.k.t.shape, self.k.wide, self.line(r, m), e),
            )
        } else {
            let t = y.call.start(r) + (j - y.had(r));
            &&& exists|q: int| #[trigger] self.is_made_for(w, (q, t))
            &&& forall|q: int| #[trigger]
                self.is_made_for(w, (q, t)) ==> found == cell(
                    (self.a.new)(w),
                    c,
                    q,
                    e - self.k.first,
                )
        }
    }
}

// ---------------------------------------------------------------- Blocks and positions
/// The slot of a block's last position, in a pool of positions, is the last of the block's place
/// in the pool with one place a block.
proof fn lemma_closing_slot(u: EntriesAfterStore, (r, m): (int, int))
    requires
        0 < u.page && 0 < u.k.block && u.steps.call.z.page == u.page * u.k.block,
        u.steps.call.tables_right(u.steps.live) && 0 <= r < u.steps.call.z.requests,
        0 <= m && u.closes_at(m) < u.steps.call.len(r),
    ensures
        0 <= u.line(r, m) < u.steps.call.z.pages * u.page && 0 <= u.closes_at(m),
        u.steps.pool_row(r, u.closes_at(m)) == u.line(r, m) * u.k.block + (u.k.block - 1),
{
    let (x, page, block, j) = (u.steps.call, u.page, u.k.block, u.closes_at(m));
    let (a, s, all) = (m / page, m % page, page * block);
    lemma_fundamental_div_mod(m, page);
    lemma_mod_bound(m, page);
    lemma_div_pos_is_pos(m, page);
    lemma_mul_is_commutative(page, a);
    // The position lies as far into its page of positions as the entry into its own.
    lemma_mul_is_distributive_add_other_way(block, m, 1);
    lemma_mul_basics(block);
    lemma_mul_is_distributive_add_other_way(block, a * page, s);
    lemma_mul_is_associative(a, page, block);
    let inner = s * block + (block - 1);
    lemma_line_inside(s, block - 1, page, block);
    assert(j == a * all + inner && 0 <= inner < all);
    lemma_fundamental_div_mod_converse(j, all, a, inner);
    lemma_mul_nonnegative(a, all);
    // The list names the page for both.
    assert(j < x.z.listed * all) by {
        reveal(PagedCall::tables_right);
        reveal(PagedCall::lengths_right);
    }
    lemma_on_its_page(j, x.z.listed, all);
    let on = x.listed(r, a);
    assert(0 <= on < x.z.pages) by {
        reveal(PagedCall::tables_right);
        reveal(PagedCall::pages_right);
    }
    lemma_line_inside(on, s, x.z.pages, page);
    lemma_mul_is_distributive_add_other_way(block, on * page, s);
    lemma_mul_is_associative(on, page, block);
}

/// A slot is the last of a block just where its place is that block's.
proof fn lemma_closed_place(s: int, block: int, p: int)
    requires
        0 < block && 0 <= p,
    ensures
        closed_place(s, block) == p <==> s == p * block + (block - 1),
{
    lemma_mul_nonnegative(p, block);
    if s == p * block + (block - 1) {
        lemma_fundamental_div_mod_converse(s, block, p, block - 1);
    }
    lemma_fundamental_div_mod(s, block);
    lemma_mul_is_commutative(block, s / block);
}

/// Which made rows are stored at the place of a block: those for the row at whose slot it closes.
proof fn lemma_made_there(u: EntriesAfterStore, w: RunStart, (q, p): (int, int))
    requires
        u.stores_the_step(w) && 0 <= q < u.made && 0 <= p,
    ensures
        ({
            let (y, c) = (u.steps, u.steps.call.chip);
            let t = index_at((u.which)(w), c, q)->Int_0;
            is_stored_at(u.k, (u.a.slots)(w), c, (q, p)) ==> 0 <= t < y.live && u.is_made_for(
                w,
                (q, t),
            ) && y.slot(w, t) == p * u.k.block + (u.k.block - 1)
        }),
{
    let (y, c, slots) = (u.steps, u.steps.call.chip, (u.a.slots)(w));
    reveal(EntriesAfterStore::stores_the_step);
    reveal(EntriesAfterStore::goes_by_which);
    assert(0 < u.k.block) by {
        reveal(RowPool::fits);
    }
    let named = index_at((u.which)(w), c, q);
    assert(named is Int);
    lemma_closed_place(slot_of(slots, c, q), u.k.block, p);
}

// ---------------------------------------------------------------- What is found
/// **An entry of a block that is closed at a row of the step**, as the store leaves the pool.
pub proof fn lemma_entry_behind(
    u: EntriesAfterStore,
    out: HloMeaning,
    w: RunStart,
    (t, r): (int, int),
    (m, e): (int, int),
)
    requires
        stores_rows(u.k, u.made, u.a, out) && u.stores_the_step(w),
        u.steps.call.is_row_of(t, r) && 0 <= r < u.steps.served,
        u.is_closed((t, r), m) && 0 <= e < u.k.wide,
    ensures
        u.is_entry(
            w,
            (r, m, e),
            (out(w).at)(u.steps.call.chip, in_line(u.k.t.shape, u.k.wide, u.line(r, m), e)),
        ),
{
    let (y, x, k, c) = (u.steps, u.steps.call, u.k, u.steps.call.chip);
    let (j, line, slots) = (u.closes_at(m), u.line(r, m), (u.a.slots)(w));
    let i = in_line(k.t.shape, k.wide, line, e);
    reveal(EntriesAfterStore::stores_the_step);
    reveal(ReadAfterStore::one_step);
    assert(0 < k.block) by {
        reveal(RowPool::fits);
    }
    lemma_place_of_row(x, y.live, t, r);
    lemma_closing_slot(u, (r, m));
    lemma_in_line(k, line, e);
    assert(row_left_at(k, u.made, u.a, out, (w, c), i)) by {
        let n = choose|n: int| #[trigger] k.asked(slots, w.chips, (c, n));
        reveal(stores_rows);
        assert(k.asked((u.a.slots)(w), w.chips, (c, n)));
    }
    if j < y.had(r) {
        // No row of the step stands where a request had a position.
        assert forall|q: int| 0 <= q < u.made implies !#[trigger] is_stored_at(
            k,
            slots,
            c,
            (q, line),
        ) by {
            lemma_made_there(u, w, (q, line));
            if is_stored_at(k, slots, c, (q, line)) {
                let s = index_at((u.which)(w), c, q)->Int_0;
                assert(y.slot(w, s) == y.pool_row(r, j) && 0 <= y.slot(w, s)) by {
                    lemma_mul_nonnegative(line, k.block);
                }
                reveal(ReadAfterStore::old_kept);
            }
        }
        reveal(row_left_at);
    } else if k.brings(e) {
        let s = x.start(r) + (j - y.had(r));
        lemma_live_row(x, y.live, r);
        assert(x.is_row_of(s, r) && x.position(s, r) == j && 0 <= s < y.live);
        assert(y.slot(w, s) == line * k.block + (k.block - 1)) by {
            reveal(ReadAfterStore::own_placed);
        }
        lemma_closed_place(y.slot(w, s), k.block, line);
        assert(exists|q: int| #[trigger] u.is_made_for(w, (q, s))) by {
            reveal(EntriesAfterStore::names_the_closing);
        }
        assert forall|q: int| #[trigger] u.is_made_for(w, (q, s)) implies (out(w).at)(c, i) == cell(
            (u.a.new)(w),
            c,
            q,
            e - k.first,
        ) by {
            lemma_stored_for(u, w, (q, s), line);
            reveal(row_left_at);
        }
    } else {
        reveal(row_left_at);
    }
}

/// The row made for a row of the step is stored at the place of that row's slot.
proof fn lemma_stored_for(u: EntriesAfterStore, w: RunStart, (q, t): (int, int), p: int)
    requires
        u.stores_the_step(w) && u.is_made_for(w, (q, t)) && 0 <= t && 0 <= p,
        closed_place(u.steps.slot(w, t), u.k.block) == p,
    ensures
        is_stored_at(u.k, (u.a.slots)(w), u.steps.call.chip, (q, p)),
{
    let (c, slots) = (u.steps.call.chip, (u.a.slots)(w));
    reveal(EntriesAfterStore::stores_the_step);
    reveal(EntriesAfterStore::goes_by_which);
    assert(index_at((u.which)(w), c, q) == HloNum::Int(t));
    assert(index_at(slots, c, q) is Int) by {
        let n = choose|n: int| #[trigger] u.k.asked(slots, w.chips, (c, n));
        lemma_slot_is_known(u, w, q, n);
    }
}

/// Every made row has a slot that is a whole number.
proof fn lemma_slot_is_known(u: EntriesAfterStore, w: RunStart, q: int, n: int)
    requires
        u.k.asked((u.a.slots)(w), w.chips, (u.steps.call.chip, n)) && 0 <= q < u.made,
        (u.a.slots)(w).ty.shape == seq![u.made],
    ensures
        index_at((u.a.slots)(w), u.steps.call.chip, q) is Int,
{
    reveal(slots_asked);
    reveal(slots_known);
}

/// **The entries that a row reads behind the store**: each of a block that is closed at the row is
/// the request's own, the old ones as they were and then those that the step made.
pub proof fn lemma_entries_behind(
    u: EntriesAfterStore,
    out: HloMeaning,
    w: RunStart,
    (t, r): (int, int),
    (from, to): (int, int),
)
    requires
        stores_rows(u.k, u.made, u.a, out) && u.stores_the_step(w),
        out(w).ty.shape == u.k.t.shape,
        u.steps.call.is_row_of(t, r) && 0 <= r < u.steps.served,
        0 <= from <= to && to * u.k.block <= u.steps.call.position(t, r) + 1,
    ensures
        ({
            let x = u.steps.call;
            let found = entries_of((out(w), u.k.wide), (x.xs[2], u.page, x.chip), r, (from, to));
            &&& found.len() == to - from
            &&& forall|m: int, e: int|
                0 <= m < to - from && 0 <= e < u.k.wide ==> u.is_entry(
                    w,
                    (r, from + m, e),
                    #[trigger] found[m].get(e),
                )
        }),
{
    reveal(entries_of);
    let x = u.steps.call;
    let found = entries_of((out(w), u.k.wide), (x.xs[2], u.page, x.chip), r, (from, to));
    assert(0 < u.k.block) by {
        reveal(EntriesAfterStore::stores_the_step);
        reveal(RowPool::fits);
    }
    assert forall|m: int, e: int| 0 <= m < to - from && 0 <= e < u.k.wide implies u.is_entry(
        w,
        (r, from + m, e),
        #[trigger] found[m].get(e),
    ) by {
        lemma_mul_inequality(from + m + 1, to, u.k.block);
        lemma_entry_behind(u, out, w, (t, r), (from + m, e));
    }
}

} // verus!
