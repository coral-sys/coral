//! `coral/lookup`: the row of a table at each number of a row, and zeros where the number is none
//! of the table's rows.
//!
//! The lowering asks of each number whether it is inside (`tells_inside`), takes a row for it in
//! any case and puts zeros in its place where it is not. A gather takes a number outside to the
//! nearest row, and a number of 64 bits that no i32 has gives a row that is not known: neither is
//! used, so nothing has to rule such a number out. `looks_up` says it of single elements, in both
//! readings: the table may hold numbers or the bits of numbers.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Number, Order, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    indices::*, moves::lines_shape, norm::*, outputs::*, picked::lemma_row_taken, rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, lemma_row};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    copy::{lemma_whole, lookup_exact, table_row, Lookup},
    places::{by_row, lemma_by_row_at, lemma_by_row_len},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The sizes of a lookup.
pub ghost struct LookupSizes {
    /// The rows, one an item.
    pub rows: u64,
    /// The numbers of a row.
    pub places: u64,
    /// The rows of the table.
    pub entries: u64,
    /// The numbers of a row of the table.
    pub width: u64,
}

/// What stands for number `n` at `q`: that element of the table's row `n`, whatever it is, or the
/// element 0 where the table has no such row.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn entry_or_zero(table: HloValue, c: int, entries: int, n: int, q: int) -> HloNum {
    if 0 <= n < entries {
        (table.at)(c, seq![n, q])
    } else {
        number(Number::Int(0), table.ty.element)
    }
}

/// **At each place of a row of `out` stands the row of the table that the number there names, and
/// zeros where it names none**, on every chip. Of a table of integers it is said in both readings,
/// so also of the bits of numbers.
#[verifier::opaque]
pub open spec fn looks_up(
    out: HloMeaning,
    numbers: HloMeaning,
    table: HloMeaning,
    s: LookupSizes,
) -> bool {
    forall|w: RunStart, c: int, i: int, p: int, q: int|
        #![trigger cell(out(w), c, i, p * s.width + q), cell(numbers(w), c, i, p)]
        (w.exact || !float_format(out(w).ty.element)) && 0 <= c < w.chips && 0 <= i < s.rows && 0
            <= p < s.places && 0 <= q < s.width ==> (cell(numbers(w), c, i, p) matches HloNum::Int(
            n,
        ) ==> cell(out(w), c, i, p * s.width + q) == entry_or_zero(
            table(w),
            c,
            s.entries as int,
            n,
            q,
        ))
}

// ---------------------------------------------------------------- Whether a number is inside
/// `on` is 1 where the integer of `x` is one of `0 .. end`, and 0 where it is another.
#[verifier::opaque]
pub open spec fn tells_inside(on: HloMeaning, x: HloMeaning, end: int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        (x(w).at)(c, i) matches HloNum::Int(n) ==> #[trigger] (on(w).at)(c, i) == truth(
            0 <= n < end,
        )
}

/// Two truth values are both 1 where both are true.
proof fn lemma_both_true(a: bool, b: bool)
    ensures
        two(BinaryOperation::And, Element::Bool, truth(a), truth(b)) == truth(a && b),
{
    reveal(two);
    reveal(two_integers);
    assert(1u64 & 1u64 == 1 && 1u64 & 0u64 == 0 && 0u64 & 1u64 == 0 && 0u64 & 0u64 == 0)
        by (bit_vector);
    assert(pattern(Element::Bool, 0) == 0 && pattern(Element::Bool, 1) == 1);
}

/// The calls that tell it.
pub(crate) proof fn lemma_tells_inside(x: HloMeaning, to: Ty, end: u64)
    requires
        to.element is I32 || to.element is I64,
        end <= i32::MAX,
    ensures
        ({
            let on = Ty { element: Element::Bool, shape: to.shape };
            let from_0 = means::compare(Order::Ge, x, means::constant(Number::Int(0), to), on);
            let below = means::compare(
                Order::Lt,
                x,
                means::constant(Number::Int(end as i64), to),
                on,
            );
            tells_inside(means::binary(BinaryOperation::And, from_0, below, on), x, end as int)
        }),
{
    let on = Ty { element: Element::Bool, shape: to.shape };
    let from_0 = means::compare(Order::Ge, x, means::constant(Number::Int(0), to), on);
    let below = means::compare(Order::Lt, x, means::constant(Number::Int(end as i64), to), on);
    let both = means::binary(BinaryOperation::And, from_0, below, on);
    assert forall|w: RunStart, c: int, i: HloIndex| (x(w).at)(c, i) is Int implies #[trigger] (both(
        w,
    ).at)(c, i) == truth(0 <= (x(w).at)(c, i)->Int_0 < end) by {
        let n = (x(w).at)(c, i)->Int_0;
        assert((from_0(w).at)(c, i) == truth(n >= 0) && (below(w).at)(c, i) == truth(n < end)) by {
            reveal(number);
            reveal(compared);
        }
        lemma_both_true(n >= 0, n < end);
    }
    reveal(tells_inside);
}

// ---------------------------------------------------------------- The calls
/// The values of a lookup, in their order.
pub ghost struct LookupValues {
    /// The rows of numbers, as they are given.
    pub numbers: HloMeaning,
    /// The table.
    pub table: HloMeaning,
    /// All numbers, one behind the other.
    pub each: HloMeaning,
    /// Whether each is inside.
    pub inside: HloMeaning,
    /// The numbers as i32.
    pub at: HloMeaning,
    /// The rows with zeros, one a number.
    pub lines: HloMeaning,
    /// These as rows of the items.
    pub out: HloMeaning,
}

/// Row `a` of the lines is what the number there names.
proof fn lemma_line_looked_up(
    v: LookupValues,
    all: u64,
    s: LookupSizes,
    to: (Ty, Ty),
    of: (RunStart, int, int),
    n: int,
    q: int,
)
    requires
        of.0.exact || !float_format(to.1.element),
        s.entries <= i32::MAX && 0 <= q < s.width,
        typed_as(v.each, to.0) && to.0.shape.len() == 1 && (to.0.element is I32
            || to.0.element is I64),
        typed_as(v.table, to.1) && to.1.shape == seq![s.entries, s.width],
        typed_as(v.at, Ty { element: Element::I32, shape: to.0.shape }),
        tells_inside(v.inside, v.each, s.entries as int),
        if to.0.element is I32 {
            v.at == v.each
        } else {
            v.at == means::convert(v.each, Ty { element: Element::I32, shape: to.0.shape })
        },
        ({
            let ty = Ty { element: to.1.element, shape: seq![all, s.width] };
            v.lines == means::select(
                means::broadcast(
                    seq![0usize],
                    v.inside,
                    Ty { element: Element::Bool, shape: seq![all, s.width] },
                ),
                means::take_rows(v.table, v.at, ty),
                means::constant(Number::Int(0), ty),
                ty,
            )
        }),
        ((v.each)(of.0).at)(of.1, seq![of.2]) == HloNum::Int(n),
    ensures
        cell((v.lines)(of.0), of.1, of.2, q) == entry_or_zero(
            (v.table)(of.0),
            of.1,
            s.entries as int,
            n,
            q,
        ),
{
    let (w, c, a) = of;
    let index = seq![a, q];
    let dims = seq![0usize];
    reveal(typed_as);
    reveal(select);
    assert(Seq::new(dims.len(), |d: int| index[dims[d] as int]) =~= seq![a]);
    assert(((v.inside)(w).at)(c, seq![a]) == truth(0 <= n < s.entries)) by {
        reveal(tells_inside);
    }
    assert((v.table)(w).ty == to.1 && (v.at)(w).ty.shape == to.0.shape);
    if 0 <= n < s.entries {
        assert(((v.at)(w).at)(c, seq![a]) == HloNum::Int(n)) by {
            reveal(converted);
        }
        let ty = Ty { element: to.1.element, shape: seq![all, s.width] };
        lemma_row_taken(w, (v.table)(w), (v.at)(w), ty, c, a, seq![q]);
        assert(seq![a] + seq![q] =~= index);
        assert(seq![n] + seq![q] =~= seq![n, q]);
    }
}

/// **What the calls of a lookup make is the table's rows at the numbers.**
pub(crate) proof fn lemma_looked_up(v: LookupValues, s: LookupSizes, to: (Ty, Ty))
    requires
        s.rows * s.places <= u64::MAX && s.places * s.width <= u64::MAX,
        s.entries <= i32::MAX,
        typed_as(v.numbers, to.0) && to.0.shape == seq![s.rows, s.places],
        to.0.element is I32 || to.0.element is I64,
        typed_as(v.table, to.1) && to.1.shape == seq![s.entries, s.width],
        ({
            let all = (s.rows * s.places) as u64;
            let one = Ty { element: to.0.element, shape: seq![all] };
            let ty = Ty { element: to.1.element, shape: seq![all, s.width] };
            &&& typed_as(v.each, one) && v.each == means::reshape(v.numbers, one)
            &&& tells_inside(v.inside, v.each, s.entries as int)
            &&& typed_as(v.at, Ty { element: Element::I32, shape: seq![all] })
            &&& if to.0.element is I32 {
                v.at == v.each
            } else {
                v.at == means::convert(v.each, Ty { element: Element::I32, shape: seq![all] })
            }
            &&& typed_as(v.lines, ty) && v.lines == means::select(
                means::broadcast(
                    seq![0usize],
                    v.inside,
                    Ty { element: Element::Bool, shape: seq![all, s.width] },
                ),
                means::take_rows(v.table, v.at, ty),
                means::constant(Number::Int(0), ty),
                ty,
            )
        }),
        ({
            let out = Ty { element: to.1.element, shape: rows_of(s.rows, s.places, s.width) };
            typed_as(v.out, out) && regrouped(
                v.out,
                v.lines,
                lines_shape(s.rows, s.places, s.width),
                out,
            )
        }),
    ensures
        looks_up(v.out, v.numbers, v.table, s),
{
    let all = (s.rows * s.places) as u64;
    reveal(looks_up);
    assert forall|w: RunStart, c: int, i: int, p: int, q: int|
        #![trigger cell((v.out)(w), c, i, p * s.width + q), cell((v.numbers)(w), c, i, p)]
        (w.exact || !float_format((v.out)(w).ty.element)) && 0 <= c < w.chips && 0 <= i < s.rows
            && 0 <= p < s.places && 0 <= q < s.width && cell(
            (v.numbers)(w),
            c,
            i,
            p,
        ) is Int implies cell((v.out)(w), c, i, p * s.width + q) == entry_or_zero(
        (v.table)(w),
        c,
        s.entries as int,
        cell((v.numbers)(w), c, i, p)->Int_0,
        q,
    ) by {
        let n = cell((v.numbers)(w), c, i, p)->Int_0;
        let a = i * s.places + p;
        assert((v.numbers)(w).ty == to.0 && (v.out)(w).ty.element == to.1.element && (v.lines)(
            w,
        ).ty.element == to.1.element) by {
            reveal(typed_as);
        }
        lemma_two(s.rows, s.places, i, p);
        lemma_flat_of_one(all, a);
        assert(((v.each)(w).at)(c, seq![a]) == HloNum::Int(n));
        lemma_line_looked_up(
            v,
            all,
            s,
            (Ty { element: to.0.element, shape: seq![all] }, to.1),
            (w, c, a),
            n,
            q,
        );
        reveal(typed_as);
        lemma_regrouped(
            LinedRows { rows: s.rows, places: s.places, width: s.width },
            v.out,
            v.lines,
            RowPlace { w, c, i, p },
            q,
        );
    }
}

/// The place of an index of one dimension.
pub(crate) proof fn lemma_flat_of_one(all: u64, a: int)
    ensures
        flat(seq![all], seq![a]) == a,
{
    reveal_with_fuel(flat, 2);
    assert(seq![all].drop_last() =~= Seq::<u64>::empty());
    assert(seq![a].drop_last() =~= Seq::<int>::empty());
}

// ---------------------------------------------------------------- The operator's value
/// Element `q` of place `p` of the operator's value, for the integer `n` there.
proof fn lemma_exact_at(words: Seq<nat>, ins: Seq<Seq<Tensor>>, p: int, q: int, n: int)
    requires
        lookup_exact(words, ins) is Some,
        0 <= p < words[0] && 0 <= q < words[2],
        ins[0][0][p] == n as real,
    ensures
        lookup_exact(words, ins)->0.len() == words[0] * words[2],
        ins[1][0].len() == words[1] * words[2],
        lookup_exact(words, ins)->0[p * words[2] + q] == if 0 <= n < words[1] {
            ins[1][0][n * words[2] + q]
        } else {
            0real
        },
{
    reveal(lookup_exact);
    let (places, entries, width) = (words[0], words[1], words[2]);
    let f = |p: nat| table_row(ins[1][0], entries, width, ins[0][0][p as int]);
    assert(lookup_exact(words, ins) == Some(by_row(places, width, f)));
    lemma_by_row_len(places, width, f);
    lemma_by_row_at(places, width, f, p as nat, q as nat);
    lemma_whole(ins[0][0][p], n);
    if 0 <= n < entries {
        lemma_row(ins[1][0], entries, width, n as nat);
    }
}

/// `looks_up` for item `i` on chip `c` of one run, of numbers alone.
#[verifier::opaque]
pub open spec fn looks_up_at(
    v: (HloMeaning, HloMeaning, HloMeaning),
    s: LookupSizes,
    of: (RunStart, int, int),
) -> bool {
    let (w, c, i) = of;
    forall|p: int, q: int|
        #![trigger cell((v.2)(w), c, i, p * s.width + q), cell((v.0)(w), c, i, p)]
        0 <= p < s.places && 0 <= q < s.width ==> (cell((v.0)(w), c, i, p) matches HloNum::Int(n)
            ==> cell((v.2)(w), c, i, p * s.width + q) == entry_or_zero(
            (v.1)(w),
            c,
            s.entries as int,
            n,
            q,
        ))
}

/// **The rows at the numbers are the operator's value** for one item of one run, of known numbers.
pub(crate) proof fn lemma_lookup_at(
    words: Seq<nat>,
    s: LookupSizes,
    v: (HloMeaning, HloMeaning, HloMeaning),
    to: (Ty, Ty),
    of: (RunStart, int, int),
)
    requires
        words == seq![s.places as nat, s.entries as nat, s.width as nat],
        s.places * s.width <= u64::MAX,
        looks_up_at(v, s, of),
        (v.0)(of.0).ty == to.0 && to.0.shape == seq![s.rows, s.places] && !float_format(
            to.0.element,
        ),
        (v.1)(of.0).ty == to.1 && to.1.shape == seq![s.entries, s.width],
        (v.2)(of.0).ty == (Ty { element: to.1.element, shape: rows_of(s.rows, s.places, s.width) }),
    ensures
        lowers_at::<Lookup>(
            words,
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
    let xs = seq![OperandMeaning::Rows(numbers), OperandMeaning::Flat(table)];
    reveal(lowers_at);
    let ins = tensors_of(xs, w, c, i);
    if all_known(xs, w, c, i) && lookup_exact(words, ins) is Some {
        assert(is_row(numbers(w), c, i) && is_flat(table(w), c) && ins[0][0] == row_of(
            numbers(w),
            c,
            i,
        ) && ins[1][0] == flat_of(table(w), c)) by {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], w, c, i) is Some && tensor_of(xs[1], w, c, i) is Some);
        }
        assert(numbers(w).ty == to.0 && table(w).ty == to.1 && out(w).ty == (Ty {
            element: to.1.element,
            shape: rows_of(s.rows, s.places, s.width),
        })) by {
            reveal(typed_as);
        }
        let want = lookup_exact(words, ins)->0;
        assert forall|e: int| 0 <= e < s.places * s.width implies is_known(
            out(w).ty.element,
            #[trigger] cell(out(w), c, i, e),
        ) && real_of(cell(out(w), c, i, e)) == want[e] by {
            lemma_index_digits(e as nat, s.places as nat, s.width as nat);
            let (p, q) = (e / s.width as int, e % s.width as int);
            let x = cell(numbers(w), c, i, p);
            assert(x is Int && ins[0][0][p] == x->Int_0 as real) by {
                reveal(is_row);
                reveal(row_of);
            }
            let n = x->Int_0;
            lemma_exact_at(words, ins, p, q, n);
            assert(cell(out(w), c, i, p * s.width + q) == entry_or_zero(
                table(w),
                c,
                s.entries as int,
                n,
                q,
            )) by {
                reveal(looks_up_at);
            }
            if 0 <= n < s.entries {
                lemma_two(s.entries, s.width, n, q);
                reveal(is_flat);
                reveal(flat_of);
                assert(is_known(
                    to.1.element,
                    (table(w).at)(c, unflat(to.1.shape, n * s.width + q)),
                ));
            } else {
                reveal(number);
            }
        }
        lemma_lookup_len(words, ins);
        assert(is_row(out(w), c, i)) by {
            reveal(is_row);
        }
        assert(row_of(out(w), c, i) =~= want) by {
            reveal(row_of);
        }
    }
}

/// **The rows at the numbers are the operator's value**: of known numbers.
pub(crate) proof fn lemma_lookup(
    words: Seq<nat>,
    s: LookupSizes,
    v: (HloMeaning, HloMeaning, HloMeaning),
    to: (Ty, Ty),
)
    requires
        words == seq![s.places as nat, s.entries as nat, s.width as nat],
        s.places * s.width <= u64::MAX,
        looks_up(v.2, v.0, v.1, s),
        typed_as(v.0, to.0) && to.0.shape == seq![s.rows, s.places] && !float_format(to.0.element),
        typed_as(v.1, to.1) && to.1.shape == seq![s.entries, s.width],
        typed_as(v.2, Ty { element: to.1.element, shape: rows_of(s.rows, s.places, s.width) }),
    ensures
        lowers::<Lookup>(
            words,
            s.rows as int,
            seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(v.1)],
            v.2,
        ),
{
    let (numbers, table, out) = v;
    let xs = seq![OperandMeaning::Rows(numbers), OperandMeaning::Flat(table)];
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < s.rows implies #[trigger] lowers_at::<Lookup>(
        words,
        xs,
        out,
        w,
        c,
        i,
    ) by {
        reveal(typed_as);
        assert(looks_up_at(v, s, (w, c, i))) by {
            reveal(looks_up);
            reveal(looks_up_at);
        }
        lemma_lookup_at(words, s, v, to, (w, c, i));
    }
}

/// The length of the operator's value.
proof fn lemma_lookup_len(words: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        lookup_exact(words, ins) is Some,
    ensures
        lookup_exact(words, ins)->0.len() == words[0] * words[2],
{
    reveal(lookup_exact);
    coral_op_dense::places::lemma_by_row_lens();
}

} // verus!
