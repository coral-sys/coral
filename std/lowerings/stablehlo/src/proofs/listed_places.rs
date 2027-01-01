//! **The places of the rows that a list names** ([`crate::emit::ended_places`]): of each entry of
//! the list the slot of the row that it names, and of that slot the block that it ends. An entry
//! that names no row has no place.
#[cfg(verus_keep_ghost)]
use super::{row_store::*, row_store_calls::*, row_store_ends::*, rows_table::*, store::*};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Number, Order};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops, ops::*, RunStart};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the calls make
/// The slots of the rows that the list names, in the slots' type `t`, `[entries]`; -1 for an entry
/// that names none. The list is `[entries]` in i32.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn listed_by((slots, which): (HloMeaning, HloMeaning), t: Ty) -> HloMeaning {
    let index = Ty { element: Element::I32, shape: t.shape };
    means::select(
        means::compare(
            Order::Ge,
            which,
            all_of(0, index),
            Ty { element: Element::Bool, shape: t.shape },
        ),
        means::take_rows(slots, which, t),
        all_of(-1i64, t),
        t,
    )
}

/// **The blocks that these rows end**, or -1.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn ended_places_by(
    (slots, which): (HloMeaning, HloMeaning),
    t: Ty,
    block: i64,
) -> HloMeaning {
    ended_by(listed_by((slots, which), t), t, block)
}

// ---------------------------------------------------------------- What they come to
/// What a list and the slots of all rows owe on chip `c`: the slots are integers of their type, and
/// so is one more; each entry names a row or is below 0.
// verus-lint: allow(no-new-open-spec): the shared premise of the lemmas below
pub open spec fn can_list((slots, which): (HloValue, HloValue), t: Ty, c: int) -> bool {
    &&& in_their_type(slots, c) && slots.ty.shape.len() == 1 && slots.ty.element == t.element
    &&& which.ty == (Ty { element: Element::I32, shape: t.shape }) && t.shape.len() == 1
    &&& slots.ty.shape[0] > 0 && names_rows_once(which, c, slots.ty.shape[0] as int)
}

/// The first step gives each entry the slot of its row.
pub proof fn lemma_listed((slots, which): (HloMeaning, HloMeaning), t: Ty, (w, c): (RunStart, int))
    requires
        can_list((slots(w), which(w)), t, c),
    ensures
        ({
            let listed = listed_by((slots, which), t)(w);
            &&& listed.ty == t && in_their_type(listed, c)
            &&& has_named_slots(listed, (slots(w), which(w)), c)
        }),
{
    let (s, n, listed) = (slots(w), which(w), listed_by((slots, which), t)(w));
    reveal(select);
    assert(listed.ty == t);
    assert(t.element is I32 || t.element is I64) by {
        reveal(in_their_type);
    }
    assert forall|k: int| 0 <= k < n.ty.shape[0] implies #[trigger] index_at(listed, c, k) == (
    if named_row(n, c, k) < 0 {
        HloNum::Int(-1)
    } else {
        index_at(s, c, named_row(n, c, k))
    }) && index_at(listed, c, k) is Int && range(t.element).0 <= slot_of(listed, c, k) < range(
        t.element,
    ).1 by {
        reveal(names_rows_once);
        reveal(in_their_type);
        let r = named_row(n, c, k);
        assert(index_at(n, c, k) == HloNum::Int(r) && r < s.ty.shape[0]);
        reveal(number);
        reveal(compared);
        if r >= 0 {
            assert(seq![k].take(1) =~= seq![k] && seq![r] + seq![k].skip(1) =~= seq![r]);
            assert(index_at(s, c, r) is Int);
        }
    }
    reveal(has_named_slots);
    reveal(in_their_type);
}

/// The places are a list of the type that the slots have.
pub proof fn lemma_ended_type(
    (slots, which): (HloMeaning, HloMeaning),
    (t, block): (Ty, i64),
    w: RunStart,
)
    ensures
        ended_places_by((slots, which), t, block)(w).ty == t,
{
    reveal(select);
}

/// **Each entry has the place of the block that its row ends**, and none where it names no row or
/// the row ends none.
pub proof fn lemma_ended_place(
    (slots, which): (HloMeaning, HloMeaning),
    (t, block): (Ty, i64),
    (w, c): (RunStart, int),
    k: int,
)
    requires
        can_list((slots(w), which(w)), t, c),
        0 < block <= range(t.element).1 && 0 <= k < t.shape[0],
    ensures
        ({
            let (ends, r) = (
                ended_places_by((slots, which), t, block)(w),
                named_row(which(w), c, k),
            );
            let place = if r < 0 {
                -1
            } else {
                closed_place(slot_of(slots(w), c, r), block as int)
            };
            &&& ends.ty == t
            &&& index_at(ends, c, k) matches HloNum::Int(n) && if place < 0 {
                n < 0
            } else {
                n == place
            }
        }),
{
    let listed = listed_by((slots, which), t);
    lemma_listed((slots, which), t, (w, c));
    let one = RowPool { t, places: 1, wide: 1, first: 0, many: 1, block: block as int };
    lemma_ended_says_places(one, (listed, t), (w, c));
    reveal(says_places);
    reveal(has_named_slots);
    reveal(names_rows_once);
    reveal(select);
    let r = named_row(which(w), c, k);
    assert(index_at(listed(w), c, k) == if r < 0 {
        HloNum::Int(-1)
    } else {
        index_at(slots(w), c, r)
    });
    if r >= 0 {
        reveal(in_their_type);
        assert(index_at(slots(w), c, r) is Int);
    }
}

/// **They are slots as a store asks them**, of as many positions as the pool has blocks, if the
/// slots of all rows are.
pub proof fn lemma_ended_places_asked(
    (slots, which): (HloMeaning, HloMeaning),
    (t, block): (Ty, i64),
    (w, c, live): (RunStart, int, int),
    places: int,
)
    requires
        can_list((slots(w), which(w)), t, c),
        0 < block <= range(t.element).1 && 0 < places <= u64::MAX,
        slots_asked(slots(w), c, live, places * block),
    ensures
        slots_asked(ended_places_by((slots, which), t, block)(w), c, t.shape[0] as int, places),
{
    let listed = listed_by((slots, which), t);
    let k = RowPool {
        t: Ty { element: Element::U8, shape: seq![places as u64] },
        places,
        wide: 1,
        first: 0,
        many: 1,
        block: block as int,
    };
    lemma_listed((slots, which), t, (w, c));
    vstd::arithmetic::mul::lemma_mul_strictly_positive(places, block as int);
    lemma_listed_asked((slots(w), which(w), listed(w)), (c, live), places * block);
    lemma_ended_says_places(k, (listed, t), (w, c));
    assert(k.fits()) by {
        reveal(RowPool::fits);
        assert(k.t.shape.drop_last() =~= Seq::<u64>::empty());
        reveal_with_fuel(volume, 2);
        vstd::arithmetic::mul::lemma_mul_basics(places);
    }
    lemma_ends_asked(
        k,
        (listed(w), ended_places_by((slots, which), t, block)(w)),
        (c, t.shape[0] as int),
    );
}

} // verus!
