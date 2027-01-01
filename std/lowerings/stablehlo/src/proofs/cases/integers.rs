//! **What a lowering owes is not empty where an operand is integers** (`proofs::rows::lowers`): a
//! lookup by the number of a row. The right row is the operator's value, for every table; the row
//! beside it is not.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{indices::lemma_two, rows::*};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    copy::{lookup_exact, table_row, Lookup},
    examples::example_lookup,
    places::{lemma_by_row_at, lemma_by_row_len},
};
use vstd::prelude::*;

verus! {

/// The number of a row, one an item, for one item.
spec fn named(n: i64) -> HloMeaning {
    means::constant(Number::Int(n), Ty { element: Element::I32, shape: seq![1, 1] })
}

/// A table of two rows of two numbers.
spec fn table_type() -> Ty {
    Ty { element: Element::F32, shape: seq![2, 2] }
}

/// The table `[[1, 2], [3, 4]]`.
spec fn counted() -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: table_type(),
            at: |c: int, i: HloIndex| HloNum::Real((1 + 2 * i[0] + i[1]) as real),
        }
}

/// The program: row `n` of the table, taken by an array of one integer.
spec fn taken(table: HloMeaning, n: i64) -> HloMeaning {
    let at = means::reshape(named(n), Ty { element: Element::I32, shape: seq![1] });
    means::take_rows(table, at, Ty { element: Element::F32, shape: seq![1, 2] })
}

/// The words of the lookup: one place, two rows, two numbers a row.
spec fn lookup_words() -> Seq<nat> {
    seq![1, 2, 2]
}

/// What the lookup is given: row 1 is asked for.
spec fn asked(table: HloMeaning) -> Seq<OperandMeaning> {
    seq![OperandMeaning::Rows(named(1)), OperandMeaning::Flat(table)]
}

/// The program's numbers are row `n`'s.
proof fn lemma_taken(table: HloMeaning, n: i64, w: RunStart, c: int, e: int)
    requires
        w.exact,
        0 <= n < 2,
        0 <= e < 2,
        table(w).ty == table_type(),
    ensures
        cell(taken(table, n)(w), c, 0, e) == (table(w).at)(c, seq![n as int, e]),
{
    let i = seq![0int, e];
    reveal(number);
    assert(i.take(1) =~= seq![0int]);
    assert(seq![n as int] + i.skip(1) =~= seq![n as int, e]);
}

/// The row's number is known, though it is an integer, and is 1.
proof fn lemma_named(w: RunStart, c: int)
    requires
        w.exact,
    ensures
        tensor_of(OperandMeaning::Rows(named(1)), w, c, 0) == Some(seq![1real]),
{
    let v = named(1)(w);
    reveal(number);
    assert(is_row(v, c, 0)) by {
        reveal(is_row);
    }
    assert(row_of(v, c, 0) =~= seq![1real]) by {
        reveal(row_of);
    }
    reveal(tensor_of);
}

/// Number `e` of row 1 of a known table is number `2 + e` of its tensor.
proof fn lemma_second_row(table: HloMeaning, w: RunStart, c: int, e: int)
    requires
        table(w).ty == table_type(),
        is_flat(table(w), c),
        0 <= e < 2,
    ensures
        flat_of(table(w), c).len() == 4,
        (table(w).at)(c, seq![1, e]) == HloNum::Real(flat_of(table(w), c)[2 + e]),
{
    lemma_two(2, 2, 1, e);
    reveal(flat_of);
    reveal(is_flat);
    assert(is_known(Element::F32, (table(w).at)(c, unflat(seq![2u64, 2u64], 2 + e))));
}

/// The operator's value, where it has one: row 1.
proof fn lemma_asked(table: HloMeaning, w: RunStart, c: int, want: Seq<real>)
    requires
        w.exact,
        table(w).ty == table_type(),
        all_known(asked(table), w, c, 0),
        lookup_exact(lookup_words(), tensors_of(asked(table), w, c, 0)) == Some(want),
    ensures
        is_flat(table(w), c),
        want.len() == 2,
        forall|e: int| 0 <= e < 2 ==> #[trigger] want[e] == flat_of(table(w), c)[2 + e],
{
    reveal(tensors_at);
    let ins = tensors_of(asked(table), w, c, 0);
    let t = flat_of(table(w), c);
    lemma_named(w, c);
    assert(tensor_of(asked(table)[1], w, c, 0) == Some(t) && is_flat(table(w), c)) by {
        reveal(all_known);
        reveal(tensor_of);
        assert(tensor_of(asked(table)[1], w, c, 0) is Some);
    }
    assert(ins[0][0] == seq![1real] && ins[1][0] == t);
    lemma_second_row(table, w, c, 0);
    reveal(lookup_exact);
    assert(1real.floor() == 1);
    let f = |p: nat| table_row(ins[1][0], 2, 2, ins[0][0][p as int]);
    lemma_row(t, 2, 2, 1);
    lemma_by_row_len(1, 2, f);
    assert(row(t, 2, 1) == f(0));
    assert forall|e: int| 0 <= e < 2 implies #[trigger] want[e] == t[2 + e] by {
        lemma_by_row_at(1, 2, f, 0, e as nat);
    }
}

/// **The right row is the lookup**, of every table.
proof fn a_lookup_by_an_integer_is_right(table: HloMeaning)
    requires
        typed_as(table, table_type()),
    ensures
        lowers::<Lookup>(lookup_words(), 1, asked(table), taken(table, 1)),
{
    reveal(tensors_at);
    let (out, xs) = (taken(table, 1), asked(table));
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < 1 implies #[trigger] lowers_at::<Lookup>(
        lookup_words(),
        xs,
        out,
        w,
        c,
        i,
    ) by {
        reveal(lowers_at);
        let value = lookup_exact(lookup_words(), tensors_of(xs, w, c, 0));
        if all_known(xs, w, c, 0) && value is Some {
            let want = value->0;
            assert(table(w).ty == table_type()) by {
                reveal(typed_as);
            }
            lemma_asked(table, w, c, want);
            assert forall|e: int| 0 <= e < 2 implies #[trigger] cell(out(w), c, 0, e)
                == HloNum::Real(want[e]) by {
                lemma_taken(table, 1, w, c, e);
                lemma_second_row(table, w, c, e);
            }
            assert(is_row(out(w), c, 0)) by {
                reveal(is_row);
            }
            assert(row_of(out(w), c, 0) =~= want) by {
                reveal(row_of);
            }
        }
    }
}

/// **The row beside it is not**: the statement refuses it by the run on one chip.
proof fn a_lookup_one_row_beside_is_refused()
    ensures
        !lowers::<Lookup>(lookup_words(), 1, asked(counted()), taken(counted(), 0)),
{
    reveal(tensors_at);
    let (table, out) = (counted(), taken(counted(), 0));
    let (xs, numbers) = (asked(table), seq![1real, 2real, 3real, 4real]);
    let w = RunStart {
        chips: 1,
        inputs: Seq::empty(),
        exact: true,
        decode: |e: Element, n: int| HloNum::Unknown,
        kernels: arbitrary(),
        own: arbitrary(),
    };
    lemma_two(2, 2, 0, 0);
    lemma_two(2, 2, 0, 1);
    lemma_two(2, 2, 1, 0);
    lemma_two(2, 2, 1, 1);
    assert(is_flat(table(w), 0)) by {
        reveal(is_flat);
    }
    assert(flat_of(table(w), 0) =~= numbers) by {
        reveal(flat_of);
    }
    lemma_named(w, 0);
    assert(tensor_of(xs[1], w, 0, 0) == Some(numbers)) by {
        reveal(tensor_of);
    }
    assert(all_known(xs, w, 0, 0)) by {
        reveal(all_known);
        assert forall|a: int| 0 <= a < xs.len() implies (#[trigger] tensor_of(
            xs[a],
            w,
            0,
            0,
        )) is Some by {
            assert(a == 0 || a == 1);
        }
    }
    assert(tensors_of(xs, w, 0, 0) =~= seq![seq![seq![1real]], seq![numbers]]);
    example_lookup();
    lemma_taken(table, 0, w, 0, 0);
    if lowers::<Lookup>(lookup_words(), 1, xs, out) {
        reveal(lowers);
        assert(lowers_at::<Lookup>(lookup_words(), xs, out, w, 0, 0));
        reveal(lowers_at);
        assert(row_of(out(w), 0, 0)[0] == 1real) by {
            reveal(row_of);
        }
        assert(seq![3real, 4real][0] == 3real);
        assert(false);
    }
}

} // verus!
