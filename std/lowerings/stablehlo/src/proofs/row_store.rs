//! **A store of whole rows of numbers, one a position, into a pool of any shape** (`stores_rows`):
//! DeepSeek-V4's raw rows, its coded rows, and an entry for each closed block.
//!
//! A pool has room for `wide` numbers at each position, one position behind the other. A row of the
//! step brings `many` of them, from number `first` of its position on. So:
//! - **a row stands where its slot says, and only there**; every other number of the pool is the
//!   one that was there, to the bit. That is said too of the numbers of its own position that it
//!   does not bring, as the bytes behind a coded row, which no contract names;
//! - **an entry of a block has a place only for the row that closes the block** (`closed_place`):
//!   of blocks of `block` positions the row at slot `s` has place `s / block` if `s` is the last of
//!   its block, and none otherwise. With blocks of one position each row has its slot;
//! - the pool's own shape does not matter: a number is found by its place in the row-major order.
//!   So two positions may share a line of the array, as the turned numbers do.
//!
//! What it asks of the slots is what every store asks ([`super::store`]: `slots_asked`), of as many
//! positions as the blocks have. It is said of whole numbers, so it holds in both readings.
//!
//! **It leaves nothing open** (`lemma_one_store`): two arrays that both are what it says are one at
//! every number, in each run whose slots are as asked.
#[cfg(verus_keep_ghost)]
use super::{rows::cell, store::*};
use crate::ir::Ty;
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::array_places::lemma_place_of;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{lemma_mul_inequality, lemma_mul_is_commutative},
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// A pool of rows, and which numbers of a position a store brings.
pub ghost struct RowPool {
    /// The type of the pool.
    pub t: Ty,
    /// How many positions it has.
    pub places: int,
    /// Numbers that a position has room for.
    pub wide: int,
    /// The first of them that a row brings.
    pub first: int,
    /// How many it brings.
    pub many: int,
    /// How many of the step's positions one of the pool's stands for: a block's, or 1.
    pub block: int,
}

/// What a store of rows reads.
pub ghost struct RowArrays {
    /// The pool as it was.
    pub pool: HloMeaning,
    /// The slot of each row, among the positions of the step's requests.
    pub slots: HloMeaning,
    /// What each row brings.
    pub new: HloMeaning,
}

/// **The place of the row at slot `s` in a pool with one position a block**: that of the block that
/// the row closes; -1, no place, if it closes none or has no slot.
// verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
pub open spec fn closed_place(s: int, block: int) -> int {
    if s >= 0 && s % block == block - 1 {
        s / block
    } else {
        -1
    }
}

impl RowPool {
    /// Whole numbers, positions that fill the pool, and a part of each that a row brings.
    #[verifier::opaque]
    pub open spec fn fits(self) -> bool {
        &&& 0 < self.wide && 0 < self.block && 0 < self.places
        &&& self.places * self.wide == volume(self.t.shape)
        &&& 0 <= self.first && 0 < self.many && self.first + self.many <= self.wide
    }

    /// The position that has element `i` of the pool.
    // verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
    pub open spec fn place(self, i: HloIndex) -> int {
        flat(self.t.shape, i) / self.wide
    }

    /// Which number of that position it is.
    // verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
    pub open spec fn number(self, i: HloIndex) -> int {
        flat(self.t.shape, i) % self.wide
    }

    /// A row brings this number of its position.
    // verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
    pub open spec fn brings(self, e: int) -> bool {
        self.first <= e < self.first + self.many
    }

    /// The slots of the step's rows are as a store asks them, on chip `c` and on every chip.
    // verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
    pub open spec fn asked(self, slots: HloValue, chips: nat, (c, live): (int, int)) -> bool {
        &&& slots_asked(slots, c, live, self.places * self.block)
        &&& slots_asked_everywhere(slots, chips, self.places * self.block)
    }
}

/// Row `r` is stored at position `p` of the pool, on chip `c`.
// verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
pub open spec fn is_stored_at(k: RowPool, slots: HloValue, c: int, (r, p): (int, int)) -> bool {
    index_at(slots, c, r) matches HloNum::Int(s) && closed_place(s, k.block) == p
}

/// Element `i` of the pool that chip `c` is left with: **the row's number, if a row is stored at
/// its position and brings it; else the number that was there**.
#[verifier::opaque]
pub open spec fn row_left_at(
    k: RowPool,
    rows: u64,
    a: RowArrays,
    out: HloMeaning,
    (w, c): (RunStart, int),
    i: HloIndex,
) -> bool {
    let left = (out(w).at)(c, i);
    let (p, e) = (k.place(i), k.number(i));
    &&& k.brings(e) ==> forall|r: int|
        0 <= r < rows && #[trigger] is_stored_at(k, (a.slots)(w), c, (r, p)) ==> left == cell(
            (a.new)(w),
            c,
            r,
            e - k.first,
        )
    &&& !k.brings(e) || (forall|r: int|
        0 <= r < rows ==> !#[trigger] is_stored_at(k, (a.slots)(w), c, (r, p))) ==> left == ((
    a.pool)(w).at)(c, i)
}

/// **`out` is the pool with the rows stored**, in both readings, in each run in which the slots of
/// every chip are as asked.
#[verifier::opaque]
pub open spec fn stores_rows(k: RowPool, rows: u64, a: RowArrays, out: HloMeaning) -> bool {
    forall|w: RunStart, c: int, live: int, i: HloIndex| #[trigger]
        k.asked((a.slots)(w), w.chips, (c, live)) && inside(k.t.shape, i)
            ==> #[trigger] row_left_at(k, rows, a, out, (w, c), i)
}

// ---------------------------------------------------------------- It says one array
/// **Two arrays that are what the store says are one**, at every number of every run whose slots
/// are as asked: the statement leaves nothing open.
pub proof fn lemma_one_store(
    k: RowPool,
    rows: u64,
    a: RowArrays,
    (x, y): (HloMeaning, HloMeaning),
    (w, c, live): (RunStart, int, int),
    i: HloIndex,
)
    requires
        stores_rows(k, rows, a, x) && stores_rows(k, rows, a, y),
        k.asked((a.slots)(w), w.chips, (c, live)) && inside(k.t.shape, i),
    ensures
        (x(w).at)(c, i) == (y(w).at)(c, i),
{
    assert(row_left_at(k, rows, a, x, (w, c), i) && row_left_at(k, rows, a, y, (w, c), i)) by {
        reveal(stores_rows);
    }
    reveal(row_left_at);
    let p = k.place(i);
    if exists|r: int| 0 <= r < rows && #[trigger] is_stored_at(k, (a.slots)(w), c, (r, p)) {
        let r = choose|r: int| 0 <= r < rows && #[trigger] is_stored_at(k, (a.slots)(w), c, (r, p));
        assert(is_stored_at(k, (a.slots)(w), c, (r, p)));
    }
}

/// Each element of the pool is one of a position.
pub proof fn lemma_place_in_pool(k: RowPool, i: HloIndex)
    requires
        k.fits() && inside(k.t.shape, i),
    ensures
        0 <= k.place(i) < k.places && 0 <= k.number(i) < k.wide,
        flat(k.t.shape, i) == k.place(i) * k.wide + k.number(i),
{
    reveal(RowPool::fits);
    let x = flat(k.t.shape, i);
    lemma_place_of(k.t.shape, i);
    lemma_mul_is_commutative(k.places, k.wide);
    lemma_multiply_divide_lt(x, k.wide, k.places);
    lemma_div_pos_is_pos(x, k.wide);
    lemma_mod_bound(x, k.wide);
    lemma_fundamental_div_mod(x, k.wide);
    lemma_mul_is_commutative(k.wide, x / k.wide);
}

// ---------------------------------------------------------------- Rows that close a block
/// **No two rows close one block**, and a row's place is one of the pool: from what is asked of the
/// slots.
pub proof fn lemma_places_apart(
    k: RowPool,
    slots: HloValue,
    (c, live): (int, int),
    (r, q): (int, int),
)
    requires
        k.fits() && slots_asked(slots, c, live, k.places * k.block),
        0 <= r < slots.ty.shape[0] && 0 <= q < slots.ty.shape[0],
    ensures
        index_at(slots, c, r) is Int,
        -1 <= closed_place(slot_of(slots, c, r), k.block) < k.places,
        r != q && closed_place(slot_of(slots, c, r), k.block) >= 0 ==> closed_place(
            slot_of(slots, c, r),
            k.block,
        ) != closed_place(slot_of(slots, c, q), k.block),
{
    reveal(RowPool::fits);
    reveal(slots_asked);
    reveal(slots_known);
    reveal(slots_in_pool);
    reveal(slots_apart);
    reveal(none_past);
    let (s, u, b) = (slot_of(slots, c, r), slot_of(slots, c, q), k.block);
    assert(index_at(slots, c, r) is Int && index_at(slots, c, q) is Int);
    if s >= 0 {
        assert(r < live && s < k.places * b);
        lemma_mul_is_commutative(k.places, b);
        lemma_multiply_divide_lt(s, b, k.places);
        lemma_div_pos_is_pos(s, b);
        lemma_fundamental_div_mod(s, b);
    }
    if r != q && closed_place(s, b) >= 0 && closed_place(s, b) == closed_place(u, b) {
        // One place, so one slot, and two live rows have two.
        lemma_div_pos_is_pos(u, b);
        lemma_fundamental_div_mod(u, b);
        assert(s == u && r < live && q < live);
        if r < q {
            assert(slot_of(slots, c, r) != slot_of(slots, c, q));
        } else {
            assert(slot_of(slots, c, q) != slot_of(slots, c, r));
        }
    }
}

} // verus!
