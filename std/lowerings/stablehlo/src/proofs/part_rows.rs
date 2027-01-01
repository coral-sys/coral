//! `coral/lookup-rows` where each chip looks up in its own run of a table's rows: chip `c` has the
//! rows from `c * entries` on, and gives zeros for a row that another chip has.
//!
//! The program counts each number from the chip's first row and looks that up in the chip's rows.
//! **It is said of numbers that name a row of the whole table alone.** A difference that runs over
//! the integer's range is not known (`num::whole`), and only for such numbers is there none.
#[cfg(verus_keep_ghost)]
use crate::builder::part_of;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{lookup::*, norm::rows_of, read_as::names_rows_of, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_index_digits;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    copy::{lemma_whole, lookup_exact, table_row, Lookup},
    lookup_rows::{lookup_rows_exact, LookupRows},
    places::{by_row, lemma_by_row_at, lemma_by_row_len, lemma_each_is_one},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_nonnegative};
use vstd::prelude::*;

verus! {

/// The words of the operator on chip `c`: its first row is the last of them.
pub(crate) open spec fn words_of_part(s: LookupSizes, c: int) -> Seq<nat> {
    seq![s.places as nat, s.entries as nat, s.width as nat, (c * s.entries) as nat]
}

/// **At each place of a row of `out` stands the row of the whole table that the number there
/// names, where the chip has it, and zeros where another chip does**: `table` is what each of
/// `chips` chips has, `s.entries` rows.
#[verifier::opaque]
pub(crate) open spec fn looks_up_in_part(
    out: HloMeaning,
    numbers: HloMeaning,
    table: HloMeaning,
    s: LookupSizes,
    chips: int,
) -> bool {
    forall|w: RunStart, c: int, i: int, p: int, q: int|
        #![trigger cell(out(w), c, i, p * s.width + q), cell(numbers(w), c, i, p)]
        (w.exact || !float_format(out(w).ty.element)) && w.chips == chips && 0 <= c < chips && 0
            <= i < s.rows && 0 <= p < s.places && 0 <= q < s.width && cell(
            numbers(w),
            c,
            i,
            p,
        ) is Int && 0 <= cell(numbers(w), c, i, p)->Int_0 < s.entries * chips ==> cell(
            out(w),
            c,
            i,
            p * s.width + q,
        ) == entry_or_zero(
            table(w),
            c,
            s.entries as int,
            cell(numbers(w), c, i, p)->Int_0 - c * s.entries,
            q,
        )
}

// ---------------------------------------------------------------- The numbers of a chip's own rows
/// `y` has each number of `x` that names a row of the whole table, counted from the first row that
/// the chip has: of `parts` chips each has `own` rows.
#[verifier::opaque]
pub(crate) open spec fn is_from_part(y: HloMeaning, x: HloMeaning, own: int, parts: int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.chips == parts && 0 <= c < parts && (x(w).at)(c, i) is Int && 0 <= (x(w).at)(c, i)->Int_0
            < own * parts ==> #[trigger] (y(w).at)(c, i) == HloNum::Int(
            (x(w).at)(c, i)->Int_0 - c * own,
        )
}

/// The calls that count so; `part` is the chip's number in the element type of `x`.
pub(crate) open spec fn from_part(x: HloMeaning, to: Ty, own: u64, part: HloMeaning) -> HloMeaning {
    let first = means::binary(
        BinaryOperation::Multiply,
        means::broadcast(Seq::<usize>::empty(), part, to),
        means::constant(Number::Int(own as i64), to),
        to,
    );
    means::binary(BinaryOperation::Subtract, x, first, to)
}

/// A chip's first row, and what is left of a number behind it, fit in an i32.
proof fn lemma_first_row(c: int, own: int, parts: int, n: int)
    requires
        0 <= c < parts && 0 <= own && own * parts <= 0x4000_0000 && 0 <= n < own * parts,
    ensures
        0 <= c * own <= 0x4000_0000,
        -0x4000_0000 <= n - c * own <= 0x4000_0000,
{
    lemma_mul_nonnegative(c, own);
    lemma_mul_inequality(c, parts, own);
    lemma_mul_is_commutative(parts, own);
}

/// **Those calls count from the chip's first row.**
pub(crate) proof fn lemma_from_part(x: HloMeaning, to: Ty, own: u64, parts: u64, part: HloMeaning)
    requires
        to.element is I32 || to.element is I64,
        own * parts <= 0x4000_0000 && parts <= 0x4000_0000 && own <= 0x4000_0000,
        if to.element is I32 {
            part == part_of(1)
        } else {
            part == means::convert(part_of(1), Ty { element: to.element, shape: Seq::empty() })
        },
    ensures
        is_from_part(from_part(x, to, own, part), x, own as int, parts as int),
{
    let y = from_part(x, to, own, part);
    reveal(is_from_part);
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.chips == parts && 0 <= c < parts && (x(w).at)(c, i) is Int && 0 <= (x(w).at)(c, i)->Int_0
            < own * parts implies #[trigger] (y(w).at)(c, i) == HloNum::Int(
        (x(w).at)(c, i)->Int_0 - c * own,
    ) by {
        let n = (x(w).at)(c, i)->Int_0;
        lemma_first_row(c, own as int, parts as int, n);
        reveal(number);
        reveal(converted);
        reveal(two);
        reveal(two_integers);
        vstd::arithmetic::div_mod::lemma_div_basics(c);
        assert(vstd::math::abs(c) == c && vstd::math::abs(1) == 1);
        assert(towards_zero(c, 1) == c);
        let nowhere = Seq::<int>::empty();
        assert(Seq::new(Seq::<usize>::empty().len(), |d: int| i[Seq::<usize>::empty()[d] as int])
            =~= nowhere);
        assert((part(w).at)(c, nowhere) == HloNum::Int(c));
    }
}

/// `y` has each number of `x` from -1 on, counted from the chip's first row: also -1 itself and one
/// behind the last row of all, which a list of a row's choices can have (`is_from_part` is of the
/// whole table's rows alone).
#[verifier::opaque]
pub(crate) open spec fn all_from_part(y: HloMeaning, x: HloMeaning, own: int, parts: int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.chips == parts && 0 <= c < parts && (x(w).at)(c, i) is Int && -1 <= (x(w).at)(c, i)->Int_0
            < 0x8000_0000 ==> #[trigger] (y(w).at)(c, i) == HloNum::Int(
            (x(w).at)(c, i)->Int_0 - c * own,
        )
}

/// **The same calls count so for all of these.**
pub(crate) proof fn lemma_all_from_part(
    x: HloMeaning,
    to: Ty,
    own: u64,
    parts: u64,
    part: HloMeaning,
)
    requires
        to.element is I32 || to.element is I64,
        own * parts <= 0x4000_0000 && parts <= 0x4000_0000 && own <= 0x4000_0000,
        if to.element is I32 {
            part == part_of(1)
        } else {
            part == means::convert(part_of(1), Ty { element: to.element, shape: Seq::empty() })
        },
    ensures
        all_from_part(from_part(x, to, own, part), x, own as int, parts as int),
{
    let y = from_part(x, to, own, part);
    reveal(all_from_part);
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.chips == parts && 0 <= c < parts && (x(w).at)(c, i) is Int && -1 <= (x(w).at)(c, i)->Int_0
            < 0x8000_0000 implies #[trigger] (y(w).at)(c, i) == HloNum::Int(
        (x(w).at)(c, i)->Int_0 - c * own,
    ) by {
        lemma_mul_nonnegative(c, own as int);
        lemma_mul_inequality(c, parts as int, own as int);
        lemma_mul_is_commutative(parts as int, own as int);
        reveal(number);
        reveal(converted);
        reveal(two);
        reveal(two_integers);
        vstd::arithmetic::div_mod::lemma_div_basics(c);
        assert(vstd::math::abs(c) == c && vstd::math::abs(1) == 1);
        assert(towards_zero(c, 1) == c);
        let nowhere = Seq::<int>::empty();
        assert(Seq::new(Seq::<usize>::empty().len(), |d: int| i[Seq::<usize>::empty()[d] as int])
            =~= nowhere);
        assert((part(w).at)(c, nowhere) == HloNum::Int(c));
    }
}

/// **A lookup of such numbers in the chip's rows is a lookup in the whole table.**
pub(crate) proof fn lemma_in_part(
    out: HloMeaning,
    moved: HloMeaning,
    numbers: HloMeaning,
    table: HloMeaning,
    s: LookupSizes,
    chips: int,
)
    requires
        looks_up(out, moved, table, s),
        is_from_part(moved, numbers, s.entries as int, chips),
    ensures
        looks_up_in_part(out, numbers, table, s, chips),
{
    reveal(looks_up_in_part);
    assert forall|w: RunStart, c: int, i: int, p: int, q: int|
        #![trigger cell(out(w), c, i, p * s.width + q), cell(numbers(w), c, i, p)]
        (w.exact || !float_format(out(w).ty.element)) && w.chips == chips && 0 <= c < chips && 0
            <= i < s.rows && 0 <= p < s.places && 0 <= q < s.width && cell(
            numbers(w),
            c,
            i,
            p,
        ) is Int && 0 <= cell(numbers(w), c, i, p)->Int_0 < s.entries * chips implies cell(
        out(w),
        c,
        i,
        p * s.width + q,
    ) == entry_or_zero(
        table(w),
        c,
        s.entries as int,
        cell(numbers(w), c, i, p)->Int_0 - c * s.entries,
        q,
    ) by {
        reveal(is_from_part);
        assert(cell(moved(w), c, i, p) == HloNum::Int(
            cell(numbers(w), c, i, p)->Int_0 - c * s.entries,
        ));
        reveal(looks_up);
    }
}

// ---------------------------------------------------------------- The operator's value
/// The operator on whole numbers is `coral/lookup` on the same counted from the first row.
proof fn lemma_as_a_lookup(s: LookupSizes, from: nat, x: Tensor, y: Tensor, t: Tensor)
    requires
        x.len() == s.places && y.len() == s.places,
        forall|p: int|
            0 <= p < s.places ==> #[trigger] x[p] == x[p].floor() as real && y[p] == (x[p].floor()
                - from) as real,
    ensures
        ({
            let words = seq![s.places as nat, s.entries as nat, s.width as nat];
            LookupRows::exact(words.push(from), seq![seq![x], seq![t]]) == Lookup::exact(
                words,
                seq![seq![y], seq![t]],
            )
        }),
{
    let (places, entries, width) = (s.places as nat, s.entries as nat, s.width as nat);
    let (one, other) = (seq![seq![x], seq![t]], seq![seq![y], seq![t]]);
    reveal(lookup_rows_exact);
    reveal(lookup_exact);
    lemma_each_is_one(one, 2);
    lemma_each_is_one(other, 2);
    let f = |p: nat| table_row(t, entries, width, x[p as int] - from as real);
    let g = |p: nat| table_row(t, entries, width, y[p as int]);
    assert forall|p: int| 0 <= p < places implies y[p] == y[p].floor() as real && x[p]
        - from as real == y[p] by {
        lemma_whole(y[p], x[p].floor() - from);
    }
    lemma_by_row_len(places, width, f);
    lemma_by_row_len(places, width, g);
    assert forall|e: int| 0 <= e < places * width implies by_row(places, width, f)[e] == by_row(
        places,
        width,
        g,
    )[e] by {
        lemma_index_digits(e as nat, places, width);
        let (p, q) = ((e / width as int) as nat, (e % width as int) as nat);
        lemma_by_row_at(places, width, f, p, q);
        lemma_by_row_at(places, width, g, p, q);
        assert(f(p) == g(p));
    }
    assert(by_row(places, width, f) =~= by_row(places, width, g));
    let words = seq![places, entries, width];
    assert(LookupRows::exact(words.push(from), one) == lookup_rows_exact(words.push(from), one));
    assert(lookup_rows_exact(words.push(from), one) == if t.len() == entries * width {
        Some(by_row(places, width, f))
    } else {
        None
    });
    assert(lookup_exact(words, other) == if t.len() == entries * width {
        Some(by_row(places, width, g))
    } else {
        None
    });
}

/// The numbers counted from the first row of chip `c`, as a value.
spec fn counted(numbers: HloMeaning, first: int) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: numbers(w).ty,
            at: |c: int, i: HloIndex| HloNum::Int((numbers(w).at)(c, i)->Int_0 - first),
        }
}

/// **What is looked up so is the operator's value on the chip**, for an item whose numbers name
/// rows of the whole table. `v`: the numbers, the chip's rows and the result; `to` the types of the
/// first two.
pub(crate) proof fn lemma_part_at(
    s: LookupSizes,
    v: (HloMeaning, HloMeaning, HloMeaning),
    to: (Ty, Ty),
    chips: int,
    of: (RunStart, int, int),
)
    requires
        s.places * s.width <= u64::MAX,
        looks_up_in_part(v.2, v.0, v.1, s, chips),
        typed_as(v.0, to.0) && to.0.shape == seq![s.rows, s.places] && !float_format(to.0.element),
        typed_as(v.1, to.1) && to.1.shape == seq![s.entries, s.width],
        typed_as(v.2, Ty { element: to.1.element, shape: rows_of(s.rows, s.places, s.width) }),
        of.0.exact && of.0.chips == chips && 0 <= of.1 < chips && 0 <= of.2 < s.rows,
        names_rows_of((v.0)(of.0), s.entries * chips, of.1, of.2),
    ensures
        lowers_at::<LookupRows>(
            words_of_part(s, of.1),
            seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(v.1)],
            v.2,
            of.0,
            of.1,
            of.2,
        ),
{
    reveal(tensors_at);
    let (numbers, table, out) = v;
    let (w, c, i) = of;
    let first = c * s.entries;
    lemma_mul_nonnegative(c, s.entries as int);
    let moved = counted(numbers, first);
    let words = seq![s.places as nat, s.entries as nat, s.width as nat];
    let (given, own) = (
        seq![OperandMeaning::Rows(numbers), OperandMeaning::Flat(table)],
        seq![OperandMeaning::Rows(moved), OperandMeaning::Flat(table)],
    );
    reveal(typed_as);
    assert(looks_up_at((moved, table, out), s, of)) by {
        reveal(looks_up_at);
        assert forall|p: int, q: int|
            #![trigger cell(out(w), c, i, p * s.width + q), cell(moved(w), c, i, p)]
            0 <= p < s.places && 0 <= q < s.width implies cell(out(w), c, i, p * s.width + q)
            == entry_or_zero(table(w), c, s.entries as int, cell(moved(w), c, i, p)->Int_0, q) by {
            assert(cell(numbers(w), c, i, p) is Int && 0 <= cell(numbers(w), c, i, p)->Int_0
                < s.entries * chips) by {
                reveal(names_rows_of);
            }
            reveal(looks_up_in_part);
        }
    }
    lemma_lookup_at(words, s, (moved, table, out), to, of);
    reveal(lowers_at);
    if all_known(given, w, c, i) {
        reveal(all_known);
        reveal(tensor_of);
        assert(tensor_of(given[0], w, c, i) is Some && tensor_of(given[1], w, c, i) is Some);
        assert(is_row(moved(w), c, i)) by {
            reveal(is_row);
        }
        assert(all_known(own, w, c, i)) by {
            assert forall|a: int| 0 <= a < own.len() implies tensors_at(
                #[trigger] own[a],
                w,
                c,
                i,
            ) is Some by {
                assert(a == 0 || a == 1);
                assert(tensor_of(own[a], w, c, i) is Some);
            }
        }
        let (x, y, t) = (row_of(numbers(w), c, i), row_of(moved(w), c, i), flat_of(table(w), c));
        assert(tensors_of(given, w, c, i) =~= seq![seq![x], seq![t]]);
        assert(tensors_of(own, w, c, i) =~= seq![seq![y], seq![t]]);
        assert forall|p: int| 0 <= p < s.places implies #[trigger] x[p] == x[p].floor() as real
            && y[p] == (x[p].floor() - first) as real by {
            reveal(is_row);
            reveal(row_of);
            let n = cell(numbers(w), c, i, p);
            assert(is_known(numbers(w).ty.element, n));
            lemma_whole(x[p], n->Int_0);
            assert(cell(moved(w), c, i, p) == HloNum::Int(n->Int_0 - first));
        }
        assert(x.len() == s.places && y.len() == s.places) by {
            reveal(row_of);
        }
        lemma_as_a_lookup(s, first as nat, x, y, t);
        assert(words_of_part(s, c) =~= words.push(first as nat));
    }
}

} // verus!
