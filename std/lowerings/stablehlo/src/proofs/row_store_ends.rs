//! **Which entry a row ends, as a text works it out of the row's slot** (`ended_by`): of blocks of
//! `block` positions the one whose last position the slot is, else -1. That is the place of the
//! slot in a pool with one position a block (`closed_place`), so the list says the places
//! (`lemma_ended_says_places`).
//!
//! And **a store by that list is the store by the slots** (`lemma_stores_ended`): the text stores
//! row `r` at place `ends[r]` of the pool, and the contract speaks of the slot. The slots are any
//! list of them, also one with a row for each entry of a table that names some rows of the step.
#[cfg(verus_keep_ghost)]
use super::{row_store::*, row_store_calls::*, store::*};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Number, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
        lemma_mod_bound,
    },
    mul::{
        lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_is_distributive_sub_other_way,
        lemma_mul_nonnegative, lemma_mul_strictly_positive,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the calls make
/// One number everywhere.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn all_of(n: i64, t: Ty) -> HloMeaning {
    means::constant(Number::Int(n), t)
}

/// The place behind each slot.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn behind_by(slots: HloMeaning, t: Ty) -> HloMeaning {
    means::binary(BinaryOperation::Add, slots, all_of(1, t), t)
}

/// How many whole blocks stand before that.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn blocks_by(slots: HloMeaning, t: Ty, block: i64) -> HloMeaning {
    means::binary(BinaryOperation::Divide, behind_by(slots, t), all_of(block, t), t)
}

/// Whether they end just there, and there is one.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn ends_by(slots: HloMeaning, t: Ty, block: i64) -> HloMeaning {
    let (flags, blocks) = (Ty { element: Element::Bool, ..t }, blocks_by(slots, t, block));
    let back = means::binary(BinaryOperation::Multiply, blocks, all_of(block, t), t);
    means::binary(
        BinaryOperation::And,
        means::compare(Order::Eq, back, behind_by(slots, t), flags),
        means::compare(Order::Gt, blocks, all_of(0, t), flags),
        flags,
    )
}

/// **The entry that each row ends**, or -1.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn ended_by(slots: HloMeaning, t: Ty, block: i64) -> HloMeaning {
    means::select(
        ends_by(slots, t, block),
        means::binary(BinaryOperation::Subtract, blocks_by(slots, t, block), all_of(1, t), t),
        all_of(-1i64, t),
        t,
    )
}

// ---------------------------------------------------------------- What they come to
/// The whole blocks before the place behind slot `s`, by the rounding towards 0 that the text has.
proof fn lemma_blocks_before(s: int, block: int)
    requires
        0 < block,
    ensures
        ({
            let (a, q) = (s + 1, towards_zero(s + 1, block));
            &&& a >= 0 ==> 0 <= q <= a && 0 <= q * block <= a
            &&& a < 0 ==> a <= q <= 0 && a <= q * block <= 0
            &&& (q * block == a && q > 0) == (closed_place(s, block) >= 0)
            &&& q * block == a && q > 0 ==> closed_place(s, block) == q - 1
        }),
{
    let a = s + 1;
    let whole = vstd::math::abs(a) as int;
    let n = whole / block;
    assert(vstd::math::abs(block) as int == block);
    lemma_fundamental_div_mod(whole, block);
    lemma_mod_bound(whole, block);
    lemma_div_pos_is_pos(whole, block);
    lemma_mul_is_commutative(block, n);
    vstd::arithmetic::div_mod::lemma_div_is_ordered_by_denominator(whole, 1, block);
    vstd::arithmetic::div_mod::lemma_div_basics(whole);
    vstd::arithmetic::mul::lemma_mul_unary_negation(n, block);
    if a >= 0 {
        if n > 0 && n * block == a {
            lemma_mul_is_distributive_add_other_way(block, n, -1);
            lemma_mul_basics(block);
            assert(s == (n - 1) * block + (block - 1));
            lemma_fundamental_div_mod_converse(s, block, n - 1, block - 1);
        }
        if s >= 0 {
            lemma_fundamental_div_mod(s, block);
            lemma_div_pos_is_pos(s, block);
            if s % block == block - 1 {
                let m = s / block;
                lemma_mul_is_commutative(block, m);
                lemma_mul_is_distributive_add_other_way(block, m, 1);
                lemma_mul_basics(block);
                assert(a == (m + 1) * block + 0);
                lemma_fundamental_div_mod_converse(a, block, m + 1, 0);
            }
        }
    }
}

/// The slots of the list are integers of its type, and one more is too.
#[verifier::opaque]
pub open spec fn in_their_type(slots: HloValue, c: int) -> bool {
    let e = slots.ty.element;
    &&& e is I32 || e is I64
    &&& forall|r: int|
        0 <= r < slots.ty.shape[0] ==> (#[trigger] index_at(slots, c, r)) is Int && range(e).0
            <= slot_of(slots, c, r) < range(e).1
}

/// The place behind row `r`'s slot, and how many whole blocks stand before that.
proof fn lemma_blocks_there(
    (slots, t, block): (HloMeaning, Ty, i64),
    (w, c, r): (RunStart, int, int),
)
    requires
        slots(w).ty == t && in_their_type(slots(w), c),
        0 <= r < t.shape[0] && 0 < block <= range(t.element).1,
    ensures
        ({
            let s = slot_of(slots(w), c, r);
            &&& index_at(behind_by(slots, t)(w), c, r) == HloNum::Int(s + 1)
            &&& index_at(blocks_by(slots, t, block)(w), c, r) == HloNum::Int(
                towards_zero(s + 1, block as int),
            )
        }),
{
    reveal(in_their_type);
    let s = slot_of(slots(w), c, r);
    assert(index_at(slots(w), c, r) == HloNum::Int(s));
    lemma_blocks_before(s, block as int);
    reveal(number);
    reveal(two);
    reveal(two_integers);
    assert(index_at(behind_by(slots, t)(w), c, r) == HloNum::Int(s + 1));
}

/// Whether the blocks end just there.
proof fn lemma_ends_there((slots, t, block): (HloMeaning, Ty, i64), (w, c, r): (RunStart, int, int))
    requires
        slots(w).ty == t && in_their_type(slots(w), c),
        0 <= r < t.shape[0] && 0 < block <= range(t.element).1,
    ensures
        ({
            let s = slot_of(slots(w), c, r);
            let q = towards_zero(s + 1, block as int);
            index_at(ends_by(slots, t, block)(w), c, r) == truth(q * block == s + 1 && q > 0)
        }),
{
    let s = slot_of(slots(w), c, r);
    let q = towards_zero(s + 1, block as int);
    lemma_blocks_there((slots, t, block), (w, c, r));
    lemma_blocks_before(s, block as int);
    assert(range(t.element).0 <= s && s + 1 <= range(t.element).1 && !float_format(t.element)) by {
        reveal(in_their_type);
        assert(index_at(slots(w), c, r) is Int);
    }
    reveal(number);
    reveal(two);
    reveal(two_integers);
    reveal(compared);
    assert(1u64 & 1u64 == 1u64 && 1u64 & 0u64 == 0u64 && 0u64 & 1u64 == 0u64 && 0u64 & 0u64 == 0u64)
        by (bit_vector);
}

/// **Row `r`'s word is the place of its slot.**
proof fn lemma_ended((slots, t, block): (HloMeaning, Ty, i64), (w, c, r): (RunStart, int, int))
    requires
        slots(w).ty == t && in_their_type(slots(w), c),
        0 <= r < t.shape[0] && 0 < block <= range(t.element).1,
    ensures
        index_at(ended_by(slots, t, block)(w), c, r) == HloNum::Int(
            closed_place(slot_of(slots(w), c, r), block as int),
        ),
{
    let s = slot_of(slots(w), c, r);
    lemma_blocks_there((slots, t, block), (w, c, r));
    lemma_ends_there((slots, t, block), (w, c, r));
    lemma_blocks_before(s, block as int);
    assert(range(t.element).0 < -1 && s + 1 <= range(t.element).1 && !float_format(t.element)) by {
        reveal(in_their_type);
        assert(index_at(slots(w), c, r) is Int);
    }
    reveal(number);
    reveal(two);
    reveal(two_integers);
    reveal(select);
}

/// **The list says the places of the slots.**
pub proof fn lemma_ended_says_places(
    k: RowPool,
    (slots, t): (HloMeaning, Ty),
    (w, c): (RunStart, int),
)
    requires
        slots(w).ty == t && t.shape.len() == 1 && in_their_type(slots(w), c),
        0 < k.block <= range(t.element).1 && k.block <= i64::MAX,
    ensures
        says_places(k, slots(w), ended_by(slots, t, k.block as i64)(w), c),
{
    let ends = ended_by(slots, t, k.block as i64);
    assert(ends(w).ty == t) by {
        reveal(select);
    }
    assert(t.element is I32 || t.element is I64) by {
        reveal(in_their_type);
    }
    assert forall|r: int| 0 <= r < t.shape[0] implies #[trigger] index_at(ends(w), c, r)
        == HloNum::Int(closed_place(slot_of(slots(w), c, r), k.block)) by {
        lemma_ended((slots, t, k.block as i64), (w, c, r));
    }
    reveal(says_places);
}

// ---------------------------------------------------------------- What the contract says of it
/// **A row ends a block by the count of closed blocks just where its slot has a place.** `last` is
/// the row's position in its request and `closed` how many blocks are closed there; its slot is as
/// far into page `on` of the pool as the position is into its own page, and a page is `whole`
/// blocks. The contract says of a closing row that `last + 1 <= block * closed`.
pub proof fn lemma_closes_by_count(
    (slot, last, closed): (int, int, int),
    (on, page): (int, int),
    (block, whole): (int, int),
)
    requires
        0 < block && 0 < whole && page == whole * block,
        0 <= last && 0 <= on && slot == on * page + last % page,
        block * closed <= last + 1 < block * closed + block,
    ensures
        (last + 1 <= block * closed) == (closed_place(slot, block) >= 0),
{
    let (q, r) = (last / block, last % block);
    lemma_fundamental_div_mod(last, block);
    lemma_mod_bound(last, block);
    lemma_mul_is_commutative(block, q);
    assert(0 < page) by {
        lemma_mul_strictly_positive(whole, block);
    }
    lemma_fundamental_div_mod(last, page);
    lemma_mod_bound(last, page);
    lemma_mul_is_commutative(page, last / page);
    // The slot is some pages before or behind the position, and so some blocks.
    let apart = on - last / page;
    lemma_mul_is_distributive_sub_other_way(page, on, last / page);
    assert(slot == last + apart * page);
    lemma_mul_is_associative(apart, whole, block);
    lemma_mul_is_distributive_add_other_way(block, q, apart * whole);
    assert(slot == (q + apart * whole) * block + r);
    lemma_fundamental_div_mod_converse(slot, block, q + apart * whole, r);
    assert(0 <= slot) by {
        lemma_mul_nonnegative(on, page);
    }
    lemma_div_pos_is_pos(slot, block);
    // And how many blocks are closed is the quotient of the count of positions.
    let rest = last + 1 - block * closed;
    lemma_mul_is_commutative(block, closed);
    lemma_fundamental_div_mod_converse(last + 1, block, closed, rest);
    if r == block - 1 {
        lemma_mul_is_distributive_add_other_way(block, q, 1);
        lemma_mul_basics(block);
        lemma_fundamental_div_mod_converse(last + 1, block, q + 1, 0);
    } else {
        lemma_fundamental_div_mod_converse(last + 1, block, q, r + 1);
    }
}

// ---------------------------------------------------------------- A store by the list
/// **A store by the places is the store by the slots**: `one` is the pool with a position for each
/// place, and `k` the same pool as the contract has it, with one for each block.
pub proof fn lemma_stores_ended(
    k: RowPool,
    rows: u64,
    (a, ends): (RowArrays, HloMeaning),
    out: HloMeaning,
)
    requires
        k.fits(),
        stores_rows(RowPool { block: 1, ..k }, rows, RowArrays { slots: ends, ..a }, out),
        forall|w: RunStart| (#[trigger] (a.slots)(w)).ty.shape == seq![rows],
        forall|w: RunStart, c: int, live: int| #[trigger]
            k.asked((a.slots)(w), w.chips, (c, live)) ==> says_places(k, (a.slots)(w), ends(w), c)
                && says_places_everywhere(k, (a.slots)(w), ends(w), w.chips),
    ensures
        stores_rows(k, rows, a, out),
{
    let (one, b) = (RowPool { block: 1, ..k }, RowArrays { slots: ends, ..a });
    assert forall|w: RunStart, c: int, live: int, i: HloIndex| #[trigger]
        k.asked((a.slots)(w), w.chips, (c, live)) && inside(
            k.t.shape,
            i,
        ) implies #[trigger] row_left_at(k, rows, a, out, (w, c), i) by {
        let slots = (a.slots)(w);
        let n = live_of(live, rows as int);
        assert(slots.ty.shape == seq![rows]);
        lemma_ends_asked(k, (slots, ends(w)), (c, live));
        lemma_ends_asked_everywhere(k, (slots, ends(w)), w.chips);
        assert(k.places * 1 == k.places);
        assert(one.asked((b.slots)(w), w.chips, (c, n)));
        assert(row_left_at(one, rows, b, out, (w, c), i)) by {
            reveal(stores_rows);
        }
        lemma_place_in_pool(k, i);
        let p = k.place(i);
        assert forall|r: int| 0 <= r < rows implies #[trigger] is_stored_at(k, slots, c, (r, p))
            == is_stored_at(one, ends(w), c, (r, p)) by {
            lemma_one_place(k, (slots, ends(w)), (c, live), (r, p));
        }
        reveal(row_left_at);
        assert forall|r: int| 0 <= r < rows implies #[trigger] is_stored_at(one, ends(w), c, (r, p))
            == is_stored_at(k, slots, c, (r, p)) by {
            lemma_one_place(k, (slots, ends(w)), (c, live), (r, p));
        }
    }
    reveal(stores_rows);
}

/// A row is stored at a place by its slot just where it is by its word of the list.
proof fn lemma_one_place(
    k: RowPool,
    (slots, ends): (HloValue, HloValue),
    (c, live): (int, int),
    (r, p): (int, int),
)
    requires
        k.fits() && says_places(k, slots, ends, c),
        slots_asked(slots, c, live, k.places * k.block),
        0 <= r < slots.ty.shape[0] && 0 <= p,
    ensures
        is_stored_at(k, slots, c, (r, p)) == is_stored_at(
            RowPool { block: 1, ..k },
            ends,
            c,
            (r, p),
        ),
{
    lemma_places_apart(k, slots, (c, live), (r, r));
    reveal(says_places);
    assert(index_at(slots, c, r) is Int);
}

} // verus!
