//! **What a sort by integers that are not known may do, and what not** (`meaning::ops::sorted`).
//! All operands of one sort go together; two sorts by the same keys may not agree, for a chip need
//! not put a row in the same order twice.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    cases::{as_they_are, lemma_as_they_are},
    rows::*,
    sorting::*,
};
use vstd::prelude::*;

verus! {

/// One row of two.
spec fn row_of_two(element: Element) -> Ty {
    Ty { element, shape: seq![1, 2] }
}

/// Two integers of which nothing is known, as the keys of a row that is not finite.
spec fn unknown_keys() -> HloMeaning {
    |w: RunStart|
        HloValue { ty: row_of_two(Element::U32), at: |c: int, i: HloIndex| HloNum::Unknown }
}

/// The numbers 0 and 1.
spec fn numbered() -> HloMeaning {
    means::iota(1, row_of_two(Element::I32))
}

/// Sort 1 turns a line of two around, and every other leaves its line.
spec fn one_turns() -> RunsOwn {
    RunsOwn {
        orders: |at: int, c: int, i: HloIndex, n: nat|
            if at == 1 && n == 2 {
                seq![1int, 0]
            } else {
                (as_they_are().orders)(at, c, i, n)
            },
        integers: as_they_are().integers,
        numbers: as_they_are().numbers,
    }
}

/// A run on one chip that has this of its own.
spec fn run_with(own: RunsOwn) -> RunStart {
    RunStart {
        chips: 1,
        inputs: Seq::empty(),
        exact: true,
        decode: |e: Element, n: int| HloNum::Unknown,
        kernels: arbitrary(),
        own,
    }
}

/// A run can have them.
proof fn lemma_one_turns()
    ensures
        is_own(one_turns()),
{
    reveal(is_order);
    lemma_as_they_are();
    reveal(are_orders);
    assert forall|at: int, c: int, i: HloIndex, n: nat|
        is_order(#[trigger] (one_turns().orders)(at, c, i, n), n) by {
        assert(is_order((as_they_are().orders)(at, c, i, n), n));
    }
}

/// What stands first after sort `at` by the unknown keys.
proof fn lemma_first(at: int)
    ensures
        cell(
            means::sorted(at, unknown_keys(), numbered(), row_of_two(Element::I32))(
                run_with(one_turns()),
            ),
            0,
            0,
            0,
        ) == HloNum::Int(
            if at == 1 {
                1
            } else {
                0
            },
        ),
{
    let (w, i) = (run_with(one_turns()), seq![0int, 0]);
    let keys = unknown_keys()(w);
    let ks = line(keys, 0, i);
    let o = (one_turns().orders)(at, 0, i.drop_last(), 2);
    assert(!comparable(ks)) by {
        reveal(comparable);
        reveal(compared_keys);
        reveal(compared);
        assert(compared_keys(crate::ir::Order::Eq, ks[0], ks[0]) is Unknown);
    }
    assert(comes_from(w, at, keys, 0, i) == Some(o[0]));
    assert(i.drop_last().push(o[0]) =~= seq![0int, o[0]]);
    reveal(converted);
    reveal(sorted);
}

/// **Two sorts by the same keys may choose differently.** An order that was made of the keys alone
/// would have them agree, and a program that sorts twice would be proved to have the same experts
/// both times; a chip owes that to nobody.
proof fn two_sorts_may_differ()
    ensures
        exists|w: RunStart|
            is_own(w.own) && #[trigger] means::sorted(
                0,
                unknown_keys(),
                numbered(),
                row_of_two(Element::I32),
            )(w) != means::sorted(1, unknown_keys(), numbered(), row_of_two(Element::I32))(w),
{
    let w = run_with(one_turns());
    lemma_one_turns();
    lemma_first(0);
    lemma_first(1);
    assert(means::sorted(0, unknown_keys(), numbered(), row_of_two(Element::I32))(w)
        != means::sorted(1, unknown_keys(), numbered(), row_of_two(Element::I32))(w));
}

/// **All operands of one sort go together**: one order for both, whatever the keys are.
proof fn one_sort_moves_all_alike(w: RunStart, at: int, keys: HloValue, x: HloValue, y: HloValue)
    requires
        is_own(w.own),
        keys.ty == row_of_two(Element::U32),
        x.ty == row_of_two(Element::I32) && y.ty == row_of_two(Element::I32),
    ensures
        exists|o: Seq<int>| #[trigger]
            is_order(o, 2) && forall|j: int|
                0 <= j < 2 ==> #[trigger] cell(sorted(w, at, keys, x, x.ty), 0, 0, j) == cell(
                    x,
                    0,
                    0,
                    o[j],
                ) && cell(sorted(w, at, keys, y, y.ty), 0, 0, j) == cell(y, 0, 0, o[j]),
{
    reveal(is_order);
    lemma_puts_in_order(w, at, keys, 0, seq![0int]);
    let o = order_of(w, at, keys, 0, seq![0int]);
    assert forall|j: int| 0 <= j < 2 implies #[trigger] cell(sorted(w, at, keys, x, x.ty), 0, 0, j)
        == cell(x, 0, 0, o[j]) && cell(sorted(w, at, keys, y, y.ty), 0, 0, j) == cell(
        y,
        0,
        0,
        o[j],
    ) by {
        let i = seq![0int, j];
        assert(seq![0int].push(j) =~= i);
        assert(comes_from(w, at, keys, 0, seq![0int].push(j)) == Some(o[j]));
        assert(i.drop_last().push(o[j]) =~= seq![0int, o[j]]);
        reveal(sorted);
    }
}

} // verus!
