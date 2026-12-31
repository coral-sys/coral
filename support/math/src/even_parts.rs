//! **A sequence of equal items cut into parts of equally many items**, where the last part has what
//! is left. Proved: a part is exactly as long as its items (`lemma_items_at`),
//! and in which part a place lies (`lemma_place_in_part`).
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound},
    mul::{
        lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_is_distributive_sub_other_way,
    },
};
#[cfg(verus_keep_ghost)]
use coral_collections::parts::part_end;
use vstd::prelude::*;

verus! {

/// How many items part `part` has, when `count` items are cut into parts of `each`.
// verus-lint: allow(no-new-open-spec): the last part has what is left
pub open spec fn items_of(part: int, each: int, count: int) -> int {
    if (part + 1) * each <= count {
        each
    } else {
        count - part * each
    }
}

/// A part of `each` items, of `one` places each, has at least one place and is no longer than the
/// buffer of all `count` items.
pub proof fn lemma_part_size(each: int, one: int, count: int)
    requires
        1 <= each <= count,
        one >= 1,
    ensures
        1 <= each * one <= count * one,
{
    lemma_mul_inequality(1, each, one);
    lemma_mul_inequality(each, count, one);
}

/// **A part `p` that begins inside the buffer of all items has at least one item, and is as long as
/// its items.** Parts have `each` items, and an item has `one` places.
pub proof fn lemma_items_at(p: int, each: int, one: int, count: int)
    requires
        1 <= each <= count,
        one >= 1,
        0 <= p,
        p * (each * one) < count * one,
    ensures
        p * each < count,
        1 <= items_of(p, each, count) <= each,
        part_end(p, each * one, count * one) - p * (each * one) == items_of(p, each, count) * one,
{
    lemma_mul_is_associative(p, each, one);
    lemma_mul_is_associative(p + 1, each, one);
    lemma_mul_is_distributive_add_other_way(each, p, 1);
    if p * each >= count {
        lemma_mul_inequality(count, p * each, one);
    }
    if (p + 1) * each <= count {
        lemma_mul_inequality((p + 1) * each, count, one);
        lemma_mul_is_distributive_add_other_way(one, p * each, each);
    } else {
        lemma_mul_inequality(count + 1, (p + 1) * each, one);
        lemma_mul_is_distributive_add_other_way(one, count, 1);
        lemma_mul_is_distributive_sub_other_way(one, count, p * each);
    }
}

/// **Place `y` of `len` lies in part `y / size`, `y % size` places after its start.**
pub proof fn lemma_place_in_part(y: int, size: int, len: int)
    requires
        0 <= y < len,
        size >= 1,
    ensures
        0 <= y / size && 0 <= y % size,
        y / size * size + y % size == y && y / size * size <= y < part_end(y / size, size, len)
            <= len,
{
    lemma_fundamental_div_mod(y, size);
    lemma_mod_bound(y, size);
    lemma_div_pos_is_pos(y, size);
    lemma_mul_is_commutative(size, y / size);
    lemma_mul_is_distributive_add_other_way(size, y / size, 1);
}

} // verus!
