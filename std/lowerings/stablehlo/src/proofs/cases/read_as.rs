//! **A table that a chip keeps as integers** (`proofs::read_as`), as the embedding: its row is
//! taken as integers and read in the table's format. The right row, read so, is the lookup of the
//! numbers. The neighbour's row is not, and neither is the right one read in the other format of 16
//! bits.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{across::read_as, indices::lemma_two, lookup::*, read_as::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{copy::Lookup, examples::example_lookup};
use vstd::prelude::*;

verus! {

/// A type of two numbers a row.
spec fn pairs(element: Element, rows: u64) -> Ty {
    Ty { element, shape: seq![rows, 2] }
}

/// The table, kept as integers: number `e` of row `r` has the bits `2 r + e + 1`.
spec fn kept() -> HloMeaning {
    |w: RunStart|
        made(w, pairs(Element::U16, 2), |c: int, i: HloIndex| HloNum::Int(2 * i[0] + i[1] + 1))
}

/// The number of a row, one an item, for one item.
spec fn the_row(n: i64) -> HloMeaning {
    means::constant(Number::Int(n), Ty { element: Element::I32, shape: seq![1, 1] })
}

/// Row `n` of the table, taken as integers.
spec fn row_taken(n: i64) -> HloMeaning {
    let at = means::reshape(the_row(n), Ty { element: Element::I32, shape: seq![1] });
    means::take_rows(kept(), at, pairs(Element::U16, 1))
}

/// The run: in bf16 the bits `n` are the number `n`, in the other format `n + 100`.
spec fn run_read() -> RunStart {
    RunStart {
        chips: 1,
        inputs: Seq::empty(),
        exact: true,
        decode: |e: Element, n: int|
            HloNum::Real(
                if e is Bf16 {
                    n as real
                } else {
                    n as real + 100real
                },
            ),
        kernels: arbitrary(),
        own: arbitrary(),
    }
}

/// What the lookup is given: row 1 is asked for, and the table is read in bf16.
spec fn given_read() -> Seq<OperandMeaning> {
    seq![
        OperandMeaning::Rows(the_row(1)),
        OperandMeaning::Flat(read_as(kept(), pairs(Element::Bf16, 2))),
    ]
}

/// The lookup's words: one place, two rows, two numbers a row.
spec fn words_read() -> Seq<nat> {
    seq![1, 2, 2]
}

/// Row `n` as it is read.
proof fn lemma_taken_read(n: i64, element: Element, e: int)
    requires
        0 <= n < 2,
        0 <= e < 2,
        element is Bf16 || element is F16,
    ensures
        cell(row_taken(n)(run_read()), 0, 0, e) == HloNum::Int(2 * n + e + 1),
        cell(read_as(row_taken(n), pairs(element, 1))(run_read()), 0, 0, e) == (run_read().decode)(
            element,
            2 * n + e + 1,
        ),
{
    let i = seq![0int, e];
    reveal(number);
    reveal(rebitten);
    assert(i.take(1) =~= seq![0int]);
    assert(seq![n as int] + i.skip(1) =~= seq![n as int, e]);
}

/// The table is known as it is read, and so is the row's number: the operator's own example.
proof fn lemma_given_read()
    ensures
        all_known(given_read(), run_read(), 0, 0),
        tensors_of(given_read(), run_read(), 0, 0) == seq![
            seq![seq![1real]],
            seq![seq![1real, 2real, 3real, 4real]],
        ],
{
    reveal(tensors_at);
    let (w, xs) = (run_read(), given_read());
    let (v, t) = (the_row(1)(w), read_as(kept(), pairs(Element::Bf16, 2))(w));
    reveal(number);
    assert(is_row(v, 0, 0)) by {
        reveal(is_row);
    }
    assert(row_of(v, 0, 0) =~= seq![1real]) by {
        reveal(row_of);
    }
    lemma_two(2, 2, 0, 0);
    lemma_two(2, 2, 0, 1);
    lemma_two(2, 2, 1, 0);
    lemma_two(2, 2, 1, 1);
    let s = seq![2u64, 2u64];
    assert forall|x: int| 0 <= x < 4 implies (#[trigger] (t.at)(0, unflat(s, x))) == HloNum::Real(
        x as real + 1real,
    ) by {
        reveal(rebitten);
        assert(x == 0 || x == 1 || x == 2 || x == 3);
    }
    assert(is_flat(t, 0)) by {
        reveal(is_flat);
    }
    assert(flat_of(t, 0) =~= seq![1real, 2real, 3real, 4real]) by {
        reveal(flat_of);
    }
    reveal(tensor_of);
    assert(all_known(xs, w, 0, 0)) by {
        reveal(all_known);
        assert forall|a: int| 0 <= a < xs.len() implies (#[trigger] tensors_at(
            xs[a],
            w,
            0,
            0,
        )) is Some by {
            assert(a == 0 || a == 1);
        }
    }
    assert(tensors_of(xs, w, 0, 0) =~= seq![
        seq![seq![1real]],
        seq![seq![1real, 2real, 3real, 4real]],
    ]);
}

/// What is the lookup has the number 3 first.
proof fn lemma_has_three(out: HloMeaning)
    requires
        lowers_at::<Lookup>(words_read(), given_read(), out, run_read(), 0, 0),
    ensures
        real_of(cell(out(run_read()), 0, 0, 0)) == 3real,
{
    lemma_given_read();
    example_lookup();
    reveal(lowers_at);
    let row = row_of(out(run_read()), 0, 0);
    assert(row == seq![3real, 4real]);
    assert(row[0] == 3real);
    reveal(row_of);
}

/// **The right row, read in the table's format, is the lookup**, though it travels as integers.
proof fn a_row_kept_as_integers_is_the_lookup()
    ensures
        lowers_at::<Lookup>(
            words_read(),
            given_read(),
            read_as(row_taken(1), pairs(Element::Bf16, 1)),
            run_read(),
            0,
            0,
        ),
{
    let s = LookupSizes { rows: 1, places: 1, entries: 2, width: 2 };
    let v = (the_row(1), kept(), row_taken(1));
    let one = Ty { element: Element::I32, shape: seq![1, 1] };
    reveal(number);
    assert(typed_as(v.0, one) && typed_as(v.1, pairs(Element::U16, 2)) && typed_as(
        v.2,
        pairs(Element::U16, 1),
    )) by {
        reveal(typed_as);
    }
    assert(looks_up(v.2, v.0, v.1, s)) by {
        reveal(looks_up);
        assert forall|w: RunStart, c: int, i: int, p: int, q: int|
            #![trigger cell((v.2)(w), c, i, p * s.width + q), cell((v.0)(w), c, i, p)]
            0 <= i < 1 && 0 <= p < 1 && 0 <= q < 2 implies cell((v.2)(w), c, i, p * s.width + q)
            == entry_or_zero((v.1)(w), c, 2, 1, q) by {
            let at = seq![0int, q];
            assert(at.take(1) =~= seq![0int]);
            assert(seq![1int] + at.skip(1) =~= seq![1int, q]);
            assert(p * s.width + q == q);
        }
    }
    assert(names_rows_of((v.0)(run_read()), 2, 0, 0)) by {
        reveal(names_rows_of);
    }
    assert(crate::proofs::norm::rows_of(1, 1, 2) == seq![1u64, 2u64]);
    lemma_read_looked_up(
        words_read(),
        s,
        v,
        one,
        (pairs(Element::U16, 2), pairs(Element::U16, 1)),
        (pairs(Element::Bf16, 2), pairs(Element::Bf16, 1)),
        (run_read(), 0, 0),
    );
}

/// **The neighbour's row is refused.**
proof fn the_neighbours_row_is_refused()
    ensures
        !lowers_at::<Lookup>(
            words_read(),
            given_read(),
            read_as(row_taken(0), pairs(Element::Bf16, 1)),
            run_read(),
            0,
            0,
        ),
{
    lemma_taken_read(0, Element::Bf16, 0);
    if lowers_at::<Lookup>(
        words_read(),
        given_read(),
        read_as(row_taken(0), pairs(Element::Bf16, 1)),
        run_read(),
        0,
        0,
    ) {
        lemma_has_three(read_as(row_taken(0), pairs(Element::Bf16, 1)));
    }
}

/// **The right row read in the other format is refused.**
proof fn the_other_format_is_refused()
    ensures
        !lowers_at::<Lookup>(
            words_read(),
            given_read(),
            read_as(row_taken(1), pairs(Element::F16, 1)),
            run_read(),
            0,
            0,
        ),
{
    lemma_taken_read(1, Element::F16, 0);
    if lowers_at::<Lookup>(
        words_read(),
        given_read(),
        read_as(row_taken(1), pairs(Element::F16, 1)),
        run_read(),
        0,
        0,
    ) {
        lemma_has_three(read_as(row_taken(1), pairs(Element::F16, 1)));
    }
}

} // verus!
