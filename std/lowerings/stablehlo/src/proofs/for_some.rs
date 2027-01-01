//! **A value that the text makes for some items alone** (`gathered`): it has a row for each entry
//! of a list, and entry `k` of the list, `which`, says for which item row `k` is.
//!
//! The contract speaks of every item all the same. So the node has the value that the contract asks
//! for, of EVERY item ([`crate::proofs::exact_rows`]), and what the program made is held against
//! it: row `k` is that value's row `which[k]`. An entry of the list that names no item says
//! nothing.
//!
//! That goes from node to node (`lemma_made_for_some`): an operator of operands that are gathered
//! by one list gives a value that is gathered by it. Nothing here asks which items the list has.
//! Whoever reads such a value for an item has to show that the item is in it (`lists_items`).
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::{HloIndex, HloValue};
#[cfg(verus_keep_ghost)]
use crate::proofs::{exact_rows::*, joins::*, rounding::row::lowers_within, rows::*, within_rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The list
/// Entry `k` of the list on chip `c` is item `i`.
#[verifier::opaque]
pub open spec fn entry_is(which: HloMeaning, w: RunStart, c: int, (k, i): (int, int)) -> bool {
    (which(w).at)(c, seq![k]) == HloNum::Int(i)
}

/// **Row `k` of `v` is row `which[k]` of `all`**, on each chip, for each of `rows` entries that
/// names one of `items` items, wherever that row's numbers are known.
#[verifier::opaque]
pub open spec fn gathered(
    v: HloMeaning,
    all: HloMeaning,
    which: HloMeaning,
    (rows, items): (int, int),
) -> bool {
    forall|w: RunStart, c: int, k: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= k < rows && 0 <= i < items && #[trigger] entry_is(
            which,
            w,
            c,
            (k, i),
        ) && is_row(all(w), c, i) ==> is_row(v(w), c, k) && row_of(v(w), c, k) == row_of(
            all(w),
            c,
            i,
        )
}

/// The same of an operand, whatever kind it is: to row `k` `x` is what `all` is to item `which[k]`.
#[verifier::opaque]
pub open spec fn operand_gathered(
    x: OperandMeaning,
    all: OperandMeaning,
    which: HloMeaning,
    (rows, items): (int, int),
) -> bool {
    forall|w: RunStart, c: int, k: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= k < rows && 0 <= i < items && #[trigger] entry_is(
            which,
            w,
            c,
            (k, i),
        ) && tensors_at(all, w, c, i) is Some ==> tensors_at(x, w, c, k) == tensors_at(all, w, c, i)
}

/// Each operand is.
#[verifier::opaque]
pub open spec fn all_gathered(
    xs: Seq<OperandMeaning>,
    all: Seq<OperandMeaning>,
    which: HloMeaning,
    (rows, items): (int, int),
) -> bool {
    xs.len() == all.len() && forall|a: int|
        0 <= a < xs.len() ==> operand_gathered(#[trigger] xs[a], all[a], which, (rows, items))
}

// ---------------------------------------------------------------- From node to node
/// What the operands are to an item that the list names, they are to its entry.
proof fn lemma_operands_there(
    (xs, all): (Seq<OperandMeaning>, Seq<OperandMeaning>),
    which: HloMeaning,
    (rows, items): (int, int),
    (w, c): (RunStart, int),
    (k, i): (int, int),
)
    requires
        all_gathered(xs, all, which, (rows, items)) && all_known(all, w, c, i),
        w.exact && 0 <= c < w.chips && 0 <= k < rows && 0 <= i < items,
        entry_is(which, w, c, (k, i)),
    ensures
        all_known(xs, w, c, k) && tensors_of(xs, w, c, k) == tensors_of(all, w, c, i),
{
    reveal(tensors_at);
    reveal(all_gathered);
    reveal(operand_gathered);
    assert forall|a: int| 0 <= a < xs.len() implies tensors_at(#[trigger] xs[a], w, c, k)
        == tensors_at(all[a], w, c, i) && tensors_at(xs[a], w, c, k) is Some by {
        assert(tensors_at(all[a], w, c, i) is Some) by {
            reveal(all_known);
        }
        assert(operand_gathered(xs[a], all[a], which, (rows, items)));
    }
    assert(all_known(xs, w, c, k)) by {
        reveal(all_known);
    }
    assert(tensors_of(xs, w, c, k) =~= tensors_of(all, w, c, i));
}

/// **An operator of gathered operands gives a gathered value.** `v` is the operator of `xs` for
/// each of `rows` rows, and `xs` are gathered from `all`; so `v` is from the operator's value of
/// `all`, for every item.
pub(crate) proof fn lemma_made_for_some<A: OpSpec>(
    words: Seq<nat>,
    (xs, all): (Seq<OperandMeaning>, Seq<OperandMeaning>),
    which: HloMeaning,
    (rows, items): (int, u64),
    length: nat,
    v: HloMeaning,
)
    requires
        lowers::<A>(words, rows, xs, v),
        all_gathered(xs, all, which, (rows, items as int)),
        is_long::<A>(words, length) && 0 < length <= u64::MAX,
    ensures
        gathered(
            v,
            exact_rows::<A>(words, all, rows_of(items, length)),
            which,
            (rows, items as int),
        ),
{
    let full = exact_rows::<A>(words, all, rows_of(items, length));
    assert forall|w: RunStart, c: int, k: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= k < rows && 0 <= i < items && #[trigger] entry_is(
            which,
            w,
            c,
            (k, i),
        ) && is_row(full(w), c, i) implies is_row(v(w), c, k) && row_of(v(w), c, k) == row_of(
        full(w),
        c,
        i,
    ) by {
        lemma_made_of_known::<A>(words, all, items, length, w, c, i);
        lemma_operands_there((xs, all), which, (rows, items as int), (w, c), (k, i));
        reveal(lowers);
        assert(lowers_at::<A>(words, xs, v, w, c, k));
        reveal(lowers_at);
    }
    reveal(gathered);
}

/// The same of an operator that rounds its row, for each row that is within the limit.
pub(crate) proof fn lemma_rounded_for_some<A: OpSpec>(
    words: Seq<nat>,
    (xs, all): (Seq<OperandMeaning>, Seq<OperandMeaning>),
    which: HloMeaning,
    (rows, items): (int, u64),
    length: nat,
    v: HloMeaning,
)
    requires
        lowers_within::<A>(words, rows, xs, v),
        all_gathered(xs, all, which, (rows, items as int)),
        is_long::<A>(words, length) && 0 < length <= u64::MAX,
    ensures
        gathered(
            v,
            exact_within::<A>(words, all, rows_of(items, length)),
            which,
            (rows, items as int),
        ),
{
    let full = exact_within::<A>(words, all, rows_of(items, length));
    assert forall|w: RunStart, c: int, k: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= k < rows && 0 <= i < items && #[trigger] entry_is(
            which,
            w,
            c,
            (k, i),
        ) && is_row(full(w), c, i) implies is_row(v(w), c, k) && row_of(v(w), c, k) == row_of(
        full(w),
        c,
        i,
    ) by {
        lemma_within_of_known::<A>(words, all, items, length, w, c, i);
        lemma_operands_there((xs, all), which, (rows, items as int), (w, c), (k, i));
        reveal(lowers_within);
        assert(lowers_at::<A>(words, xs, v, w, c, k));
        reveal(lowers_at);
    }
    reveal(gathered);
}

// ---------------------------------------------------------------- From all chips' parts
/// **The list is one on all chips of the run.** A join takes of each chip the row that the chip
/// made by its own copy of the list.
#[verifier::opaque]
pub(crate) open spec fn one_list(which: HloMeaning, w: RunStart) -> bool {
    forall|c: int, d: int, k: int|
        #![trigger (which(w).at)(c, seq![k]), (which(w).at)(d, seq![k])]
        0 <= c < w.chips && 0 <= d < w.chips ==> (which(w).at)(c, seq![k]) == (which(w).at)(
            d,
            seq![k],
        )
}

/// `x` in each run whose list is one on all chips, and nothing in another.
pub(crate) open spec fn where_one_list(x: HloMeaning, which: HloMeaning) -> HloMeaning {
    |w: RunStart|
        if one_list(which, w) {
            x(w)
        } else {
            HloValue {
                ty: Ty { element: Element::F32, shape: Seq::empty() },
                at: |c: int, i: HloIndex| HloNum::Unknown,
            }
        }
}

/// **An operator of all chips' gathered parts gives a gathered value.** `v` is the operator of what
/// the chips have as `own`, for each of `rows` rows, and `own` is gathered from `x`; so `v` is from
/// the operator's value of all chips' `x`, for every item, in a run whose list is one on all chips.
pub(crate) proof fn lemma_joined_for_some<A: OpSpec>(
    (words, chips): (Seq<nat>, int),
    (own, x): (HloMeaning, HloMeaning),
    which: HloMeaning,
    (rows, items): (int, u64),
    length: nat,
    v: HloMeaning,
)
    requires
        joins::<A>(words, chips, rows, own, v),
        gathered(own, x, which, (rows, items as int)),
        is_long::<A>(words, length) && 0 < length <= u64::MAX,
    ensures
        gathered(
            v,
            exact_join::<A>(words, chips, where_one_list(x, which), rows_of(items, length)),
            which,
            (rows, items as int),
        ),
{
    let given = where_one_list(x, which);
    let full = exact_join::<A>(words, chips, given, rows_of(items, length));
    assert forall|w: RunStart, c: int, k: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= k < rows && 0 <= i < items && #[trigger] entry_is(
            which,
            w,
            c,
            (k, i),
        ) && is_row(full(w), c, i) implies is_row(v(w), c, k) && row_of(v(w), c, k) == row_of(
        full(w),
        c,
        i,
    ) by {
        lemma_joined_of_known::<A>(words, chips, given, (items, length), w, (c, i));
        assert(is_row(given(w), c, i)) by {
            reveal(parts_known);
        }
        assert(one_list(which, w)) by {
            reveal(is_row);
        }
        assert forall|p: int| 0 <= p < w.chips implies #[trigger] is_row(own(w), p, k) && row_of(
            own(w),
            p,
            k,
        ) == row_of(given(w), p, i) by {
            assert(is_row(given(w), p, i)) by {
                reveal(parts_known);
            }
            assert(entry_is(which, w, p, (k, i))) by {
                reveal(entry_is);
                reveal(one_list);
                assert((which(w).at)(p, seq![k]) == (which(w).at)(c, seq![k]));
            }
            reveal(gathered);
        }
        assert(parts_known(own, w, k)) by {
            reveal(parts_known);
        }
        assert(parts_of(own, w, k) =~= parts_of(given, w, i)) by {
            assert forall|p: int| 0 <= p < w.chips implies parts_of(own, w, k)[p] == parts_of(
                given,
                w,
                i,
            )[p] by {
                assert(is_row(own(w), p, k));
            }
        }
        assert(joins_at::<A>(words, own, v, w, c, k)) by {
            reveal(joins);
        }
        reveal(joins_at);
    }
    reveal(gathered);
}

/// An array that is the same for all rows is gathered from itself.
pub(crate) proof fn lemma_flat_gathered(m: HloMeaning, which: HloMeaning, of: (int, int))
    ensures
        operand_gathered(OperandMeaning::Flat(m), OperandMeaning::Flat(m), which, of),
{
    reveal(tensors_at);
    reveal(operand_gathered);
    reveal(tensor_of);
}

/// The rows of a gathered value are a gathered operand.
pub(crate) proof fn lemma_rows_gathered(
    v: HloMeaning,
    all: HloMeaning,
    which: HloMeaning,
    of: (int, int),
)
    requires
        gathered(v, all, which, of),
    ensures
        operand_gathered(OperandMeaning::Rows(v), OperandMeaning::Rows(all), which, of),
{
    reveal(tensors_at);
    reveal(gathered);
    reveal(operand_gathered);
    reveal(tensor_of);
}

/// **Rows that the text takes by the list are gathered from all of them.** `v` has the type of
/// `all`, but for the number of its rows.
pub(crate) proof fn lemma_taken_gathered(
    all: HloMeaning,
    which: HloMeaning,
    (from, to, list): (Ty, Ty, Ty),
    of: (int, int),
)
    requires
        from.shape.len() == 2 && to.shape.len() == 2 && from.element == to.element,
        typed_as(all, from) && typed_as(which, list) && list.shape == seq![to.shape[0]],
        from.shape[1] == to.shape[1] && of.1 <= from.shape[0],
    ensures
        gathered(|w: RunStart| ops::take_rows(w, all(w), which(w), to), all, which, of),
{
    let v = |w: RunStart| ops::take_rows(w, all(w), which(w), to);
    assert forall|w: RunStart, c: int, k: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= k < of.0 && 0 <= i < of.1 && #[trigger] entry_is(
            which,
            w,
            c,
            (k, i),
        ) && is_row(all(w), c, i) implies is_row(v(w), c, k) && row_of(v(w), c, k) == row_of(
        all(w),
        c,
        i,
    ) by {
        reveal(typed_as);
        reveal(entry_is);
        assert(all(w).ty == from && which(w).ty == list);
        assert(v(w).ty == to);
        assert forall|e: int|
            #![trigger cell(v(w), c, k, e)]
            #![trigger cell(all(w), c, i, e)]
            0 <= e < to.shape[1] implies cell(v(w), c, k, e) == cell(all(w), c, i, e) by {
            assert(seq![k, e].take(1) =~= seq![k]);
            assert(seq![i] + seq![k, e].skip(1) =~= seq![i, e]);
            assert((which(w).at)(c, seq![k, e].take(1)) == HloNum::Int(i));
            assert(ops::clamped(i, from.shape[0] as int) == i);
        }
        assert(is_row(v(w), c, k)) by {
            reveal(is_row);
            assert forall|e: int| 0 <= e < to.shape[1] implies is_known(
                to.element,
                #[trigger] cell(v(w), c, k, e),
            ) by {
                assert(is_known(from.element, cell(all(w), c, i, e)));
            }
        }
        reveal(is_row);
        reveal(row_of);
        assert(row_of(v(w), c, k) =~= row_of(all(w), c, i));
    }
    reveal(gathered);
}

// ---------------------------------------------------------------- Which items a list has
/// **The list has every item that is live, and what a store does by it is what the contract says.**
/// `slots` are the places of the store's rows, one for each entry of the list; `slot_of` those of
/// the items by the contract. An entry whose place is below 0 is stored nowhere.
#[verifier::opaque]
pub open spec fn lists_items(
    which: Seq<int>,
    items: int,
    live: spec_fn(int) -> bool,
    slot_of: spec_fn(int) -> int,
    slots: Seq<int>,
) -> bool {
    &&& slots.len() == which.len()
    &&& forall|t: int|
        0 <= t < items && #[trigger] live(t) ==> exists|k: int|
            0 <= k < which.len() && #[trigger] which[k] == t && slots[k] == slot_of(t)
    &&& forall|k: int|
        0 <= k < which.len() ==> #[trigger] slots[k] < 0 || (0 <= which[k] < items && live(which[k])
            && slots[k] == slot_of(which[k]))
}

/// **The host's list**, as the contract's facts say it: `nth` has a number for each item that is
/// live, and at that number stands the item; and an entry that nobody uses is -1. Which items are
/// live is said by whoever stores them.
#[verifier::opaque]
pub open spec fn list_said(
    which: Seq<int>,
    nth: Seq<int>,
    live: spec_fn(int) -> bool,
    items: int,
) -> bool {
    &&& items <= nth.len()
    &&& forall|t: int|
        0 <= t < items && #[trigger] live(t) ==> 0 <= nth[t] < which.len() && which[nth[t]] == t
    &&& forall|k: int| 0 <= k < which.len() ==> -1 <= #[trigger] which[k] < items
}

/// The slots of the list's entries: each has that of its item, and an entry that nobody uses has
/// none.
// verus-lint: allow(no-new-open-spec): the words of a condition, which the store's rule unfolds
pub open spec fn listed_slots(which: Seq<int>, slots: Seq<int>) -> Seq<int> {
    Seq::new(
        which.len(),
        |k: int|
            if which[k] < 0 {
                -1
            } else {
                slots[which[k]]
            },
    )
}

/// **So the host's list has every item that is stored**, if it names no other one that has a slot.
pub proof fn lemma_list_lists(
    which: Seq<int>,
    nth: Seq<int>,
    live: spec_fn(int) -> bool,
    slots: Seq<int>,
    items: int,
)
    requires
        list_said(which, nth, live, items),
        forall|k: int|
            0 <= k < which.len() && 0 <= #[trigger] which[k] ==> slots[which[k]] < 0 || live(
                which[k],
            ),
    ensures
        lists_items(which, items, live, |t: int| slots[t], listed_slots(which, slots)),
{
    reveal(list_said);
    reveal(lists_items);
    let (slot_of, own) = (|t: int| slots[t], listed_slots(which, slots));
    assert forall|t: int| 0 <= t < items && #[trigger] live(t) implies exists|k: int|
        0 <= k < which.len() && #[trigger] which[k] == t && own[k] == slot_of(t) by {
        let k = nth[t];
        assert(which[k] == t && own[k] == slot_of(t));
    }
    assert forall|k: int| 0 <= k < which.len() implies #[trigger] own[k] < 0 || (0 <= which[k]
        < items && live(which[k]) && own[k] == slot_of(which[k])) by {
        assert(-1 <= which[k] < items);
    }
}

/// A store of all rows is the case where the list is each item in its order.
pub proof fn lemma_all_listed(items: int, live: spec_fn(int) -> bool, slot_of: spec_fn(int) -> int)
    requires
        0 <= items,
        forall|t: int| 0 <= t < items && !#[trigger] live(t) ==> slot_of(t) < 0,
    ensures
        lists_items(
            Seq::new(items as nat, |t: int| t),
            items,
            live,
            slot_of,
            Seq::new(items as nat, |t: int| slot_of(t)),
        ),
{
    reveal(lists_items);
    let which = Seq::new(items as nat, |t: int| t);
    let slots = Seq::new(items as nat, |t: int| slot_of(t));
    assert forall|t: int| 0 <= t < items && #[trigger] live(t) implies exists|k: int|
        0 <= k < which.len() && #[trigger] which[k] == t && slots[k] == slot_of(t) by {
        assert(which[t] == t && slots[t] == slot_of(t));
    }
    assert forall|k: int| 0 <= k < which.len() implies #[trigger] slots[k] < 0 || (0 <= which[k]
        < items && live(which[k]) && slots[k] == slot_of(which[k])) by {
        assert(which[k] == k);
        if !live(k) {
            assert(slot_of(k) < 0);
        }
    }
}

} // verus!
