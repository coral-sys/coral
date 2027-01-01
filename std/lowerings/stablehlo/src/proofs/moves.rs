//! **Operators that move numbers and compute none**: `coral/slice`, `coral/repeat-slice` and
//! `coral/concat`.
//!
//! `moved_on` says it of single elements, one chip at a time: each element of the result is that
//! element of an operand, whatever it is, a number, the bits of one or an integer. `picks` says the
//! same of the operator's exact value. From these two follows, for all three operators alike, that
//! the result is the operator's value (`lemma_moves`).
//!
//! `lowers` speaks of known numbers alone, floats and integers, each as the number that it is.
//! `moves` says the same of bits, but only of those that the program itself made of floats. The
//! emitter's texts move most rows as the integers that memory has, and of these neither says which
//! numbers they stand for: `moved_on` says which element each is, and [`super::read_as`] what they
//! are read as.
#[cfg(verus_keep_ghost)]
use crate::builder::{sliced_from, together};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{indices::*, norm::*, outputs::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits, lemma_row, lemma_split_digits, row};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    copy::{
        columns_of, concat_exact, lemma_repeat_slice, pieces_at, repeat_slice_exact, slice_exact,
        width_upto, Concat, RepeatSlice, Slice,
    },
    places::{by_row, lemma_by_row_at, lemma_by_row_len},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// Which operand element `e` of a result is taken from, and which element of its row.
pub type Origin = spec_fn(int) -> (int, int);

// ---------------------------------------------------------------- What moving means
/// **On chip `c` each of the `count` elements of a row of `out` is the element of the same item
/// that `from` names**, whatever it is. Of integers it is said in both readings, so also of the
/// bits of a number.
#[verifier::opaque]
pub open spec fn moved_on(
    out: HloMeaning,
    xs: Seq<HloMeaning>,
    c: int,
    rows: int,
    count: int,
    from: Origin,
) -> bool {
    forall|w: RunStart, i: int, e: int|
        (w.exact || !float_format(out(w).ty.element)) && 0 <= c < w.chips && 0 <= i < rows && 0 <= e
            < count ==> #[trigger] cell(out(w), c, i, e) == cell(xs[from(e).0](w), c, i, from(e).1)
}

/// `moved_on` for every chip.
#[verifier::opaque]
pub open spec fn moved(
    out: HloMeaning,
    xs: Seq<HloMeaning>,
    rows: int,
    count: int,
    from: Origin,
) -> bool {
    forall|c: int| #[trigger] moved_on(out, xs, c, rows, count, from)
}

/// Operands of one tensor each, as an operator takes them.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each operator's proof names
pub open spec fn alone(ts: Seq<Tensor>) -> Seq<Seq<Tensor>> {
    Seq::new(ts.len(), |a: int| seq![ts[a]])
}

/// Element `e` of `t` is the one of the operands `ts` that `from` names.
#[verifier::opaque]
pub open spec fn picked_at(t: Tensor, ts: Seq<Tensor>, from: Origin, e: int) -> bool {
    &&& 0 <= from(e).0 < ts.len() && 0 <= from(e).1 < ts[from(e).0].len()
    &&& t[e] == ts[from(e).0][from(e).1]
}

/// `t` has `count` elements, each the one of the operands `ts` that `from` names.
#[verifier::opaque]
pub open spec fn picked(t: Tensor, ts: Seq<Tensor>, count: nat, from: Origin) -> bool {
    t.len() == count && forall|e: int| 0 <= e < count ==> #[trigger] picked_at(t, ts, from, e)
}

/// **Operator `A` with these words picks**: wherever it has a value on `many` operands, that value
/// has `count` elements, and element `e` is the one that `from` names.
#[verifier::opaque]
pub open spec fn picks<A: OpSpec>(words: Seq<nat>, many: nat, count: nat, from: Origin) -> bool {
    forall|ts: Seq<Tensor>|
        ts.len() == many && (#[trigger] A::exact(words, alone(ts))) is Some ==> picked(
            A::exact(words, alone(ts))->0,
            ts,
            count,
            from,
        )
}

/// Item `i`'s row of `out` on chip `c` holds the exact value of operator `A` on the operands
/// `given`, each a value and the chip that has it: where these hold numbers of a format, as floats
/// or as their bits, `out` holds the operator's value of them in the same way.
#[verifier::opaque]
pub open spec fn moves_at<A: OpSpec>(
    words: Seq<nat>,
    given: Seq<(HloMeaning, int)>,
    out: HloMeaning,
    w: RunStart,
    c: int,
    i: int,
) -> bool {
    forall|f: Element, ts: Seq<Tensor>|
        #![trigger has_row(out(w), c, i, f, A::exact(words, alone(ts))->0)]
        ts.len() == given.len() && (forall|a: int|
            0 <= a < given.len() ==> has_row((#[trigger] given[a]).0(w), given[a].1, i, f, ts[a]))
            && A::exact(words, alone(ts)) is Some ==> has_row(
            out(w),
            c,
            i,
            f,
            A::exact(words, alone(ts))->0,
        )
}

/// Each operand on chip `c`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each operator's proof names
pub open spec fn all_on(xs: Seq<HloMeaning>, c: int) -> Seq<(HloMeaning, int)> {
    Seq::new(xs.len(), |a: int| (xs[a], c))
}

/// **`out` is operator `A` with these words of `xs`, for each of `rows` items on each chip**, of
/// numbers and of the bits that the program made of numbers.
#[verifier::opaque]
pub open spec fn moves<A: OpSpec>(
    words: Seq<nat>,
    rows: int,
    xs: Seq<HloMeaning>,
    out: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows ==> #[trigger] moves_at::<A>(
            words,
            all_on(xs, c),
            out,
            w,
            c,
            i,
        )
}

/// The operands as an operator's statement has them.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each operator's proof names
pub open spec fn as_rows(xs: Seq<HloMeaning>) -> Seq<OperandMeaning> {
    Seq::new(xs.len(), |a: int| OperandMeaning::Rows(xs[a]))
}

/// **A result of moved elements is the operator's value on one chip**, of known numbers and of
/// bits. The words may be this chip's own.
pub proof fn lemma_moves_on<A: OpSpec>(
    words: Seq<nat>,
    xs: Seq<HloMeaning>,
    out: HloMeaning,
    at: (RunStart, int, int),
    rows: int,
    from: Origin,
)
    requires
        at.0.exact && 0 <= at.1 < at.0.chips && 0 <= at.2 < rows,
        out(at.0).ty.shape.len() == 2,
        moved_on(out, xs, at.1, rows, out(at.0).ty.shape[1] as int, from),
        picks::<A>(words, xs.len(), out(at.0).ty.shape[1] as nat, from),
        forall|a: int|
            0 <= a < xs.len() ==> (#[trigger] xs[a](at.0)).ty.element == out(at.0).ty.element,
    ensures
        lowers_at::<A>(words, as_rows(xs), out, at.0, at.1, at.2),
        moves_at::<A>(words, all_on(xs, at.1), out, at.0, at.1, at.2),
{
    reveal(tensors_at);
    let (w, c, i) = at;
    let count = out(w).ty.shape[1] as int;
    reveal(moved_on);
    reveal(picks);
    reveal(picked);
    let given = as_rows(xs);
    if all_known(given, w, c, i) && A::exact(words, tensors_of(given, w, c, i)) is Some {
        let ts = Seq::new(xs.len(), |a: int| tensor_of(given[a], w, c, i)->0);
        assert forall|a: int| 0 <= a < xs.len() implies (#[trigger] tensor_of(
            given[a],
            w,
            c,
            i,
        )) is Some by {
            reveal(all_known);
        }
        assert(tensors_of(given, w, c, i) =~= alone(ts));
        let t = A::exact(words, alone(ts))->0;
        assert forall|e: int| 0 <= e < count implies is_known(
            out(w).ty.element,
            #[trigger] cell(out(w), c, i, e),
        ) && real_of(cell(out(w), c, i, e)) == t[e] by {
            let (a, q) = from(e);
            assert(picked_at(t, ts, from, e));
            reveal(picked_at);
            assert(t[e] == ts[a][q]);
            assert(tensor_of(given[a], w, c, i) is Some) by {
                reveal(all_known);
            }
            reveal(tensor_of);
            reveal(is_row);
            reveal(row_of);
            assert(is_known(xs[a](w).ty.element, cell(xs[a](w), c, i, q)));
        }
        assert(is_row(out(w), c, i)) by {
            reveal(is_row);
        }
        assert(row_of(out(w), c, i) =~= t) by {
            reveal(row_of);
        }
    }
    assert(lowers_at::<A>(words, given, out, w, c, i)) by {
        reveal(lowers_at);
    }
    let on = all_on(xs, c);
    assert forall|f: Element, ts: Seq<Tensor>|
        #![trigger has_row(out(w), c, i, f, A::exact(words, alone(ts))->0)]
        ts.len() == on.len() && (forall|a: int|
            0 <= a < on.len() ==> has_row((#[trigger] on[a]).0(w), on[a].1, i, f, ts[a]))
            && A::exact(words, alone(ts)) is Some implies has_row(
        out(w),
        c,
        i,
        f,
        A::exact(words, alone(ts))->0,
    ) by {
        let t = A::exact(words, alone(ts))->0;
        reveal(has_row);
        assert forall|e: int| 0 <= e < t.len() implies is_number(
            #[trigger] cell(out(w), c, i, e),
            out(w).ty.element,
            f,
            t[e],
        ) by {
            let (a, q) = from(e);
            assert(picked_at(t, ts, from, e));
            reveal(picked_at);
            assert(t[e] == ts[a][q]);
            assert(has_row(on[a].0(w), on[a].1, i, f, ts[a]));
            assert(is_number(cell(xs[a](w), c, i, q), xs[a](w).ty.element, f, ts[a][q]));
        }
    }
    reveal(moves_at);
}

/// **A result of moved elements is the operator's value**, on every chip.
pub proof fn lemma_moves<A: OpSpec>(
    words: Seq<nat>,
    rows: int,
    xs: Seq<HloMeaning>,
    out: HloMeaning,
    to: Ty,
    from: Origin,
)
    requires
        typed_as(out, to) && to.shape.len() == 2,
        moved(out, xs, rows, to.shape[1] as int, from),
        picks::<A>(words, xs.len(), to.shape[1] as nat, from),
        forall|a: int, w: RunStart|
            0 <= a < xs.len() ==> (#[trigger] xs[a](w)).ty.element == to.element,
    ensures
        lowers::<A>(words, rows, as_rows(xs), out),
        moves::<A>(words, rows, xs, out),
{
    reveal(lowers);
    reveal(moves);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows implies #[trigger] lowers_at::<A>(
        words,
        as_rows(xs),
        out,
        w,
        c,
        i,
    ) by {
        lemma_moves_there::<A>(words, rows, xs, out, to, from, (w, c, i));
    }
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows implies #[trigger] moves_at::<A>(
        words,
        all_on(xs, c),
        out,
        w,
        c,
        i,
    ) by {
        lemma_moves_there::<A>(words, rows, xs, out, to, from, (w, c, i));
    }
}

/// The same for one item on one chip of one run.
proof fn lemma_moves_there<A: OpSpec>(
    words: Seq<nat>,
    rows: int,
    xs: Seq<HloMeaning>,
    out: HloMeaning,
    to: Ty,
    from: Origin,
    at: (RunStart, int, int),
)
    requires
        at.0.exact && 0 <= at.1 < at.0.chips && 0 <= at.2 < rows,
        typed_as(out, to) && to.shape.len() == 2,
        moved(out, xs, rows, to.shape[1] as int, from),
        picks::<A>(words, xs.len(), to.shape[1] as nat, from),
        forall|a: int, w: RunStart|
            0 <= a < xs.len() ==> (#[trigger] xs[a](w)).ty.element == to.element,
    ensures
        lowers_at::<A>(words, as_rows(xs), out, at.0, at.1, at.2),
        moves_at::<A>(words, all_on(xs, at.1), out, at.0, at.1, at.2),
{
    assert(out(at.0).ty == to) by {
        reveal(typed_as);
    }
    assert(moved_on(out, xs, at.1, rows, to.shape[1] as int, from)) by {
        reveal(moved);
    }
    lemma_moves_on::<A>(words, xs, out, at, rows, from);
}

// ---------------------------------------------------------------- slice
/// Columns `first ..` of each of a row's lines of `columns`, `some` of them: element `e` is column
/// `first + e % some` of line `e / some`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn run_from(columns: int, first: int, some: int) -> Origin {
    |e: int| (0, (e / some) * columns + (first + e % some))
}

/// `coral/slice` picks its run.
pub proof fn lemma_slice_picks(words: Seq<nat>)
    requires
        words.len() == 4,
        words[2] + words[3] <= words[1],
    ensures
        picks::<Slice>(
            words,
            1,
            words[0] * words[3],
            run_from(words[1] as int, words[2] as int, words[3] as int),
        ),
{
    let (lines, columns, first, some) = (words[0], words[1], words[2], words[3]);
    let from = run_from(columns as int, first as int, some as int);
    reveal(picks);
    assert forall|ts: Seq<Tensor>|
        ts.len() == 1 && (#[trigger] Slice::exact(words, alone(ts))) is Some implies picked(
        Slice::exact(words, alone(ts))->0,
        ts,
        lines * some,
        from,
    ) by {
        let ins = alone(ts);
        let f = |r: nat| columns_of(row(ins[0][0], columns, r), first, some);
        let t = by_row(lines, some, f);
        assert(slice_exact(words, ins) == Some(t));
        assert(ins[0][0] == ts[0]);
        lemma_by_row_len(lines, some, f);
        assert forall|e: int| 0 <= e < lines * some implies #[trigger] picked_at(
            t,
            ts,
            from,
            e,
        ) by {
            reveal(picked_at);
            lemma_index_digits(e as nat, lines, some);
            let (p, q) = ((e / some as int) as nat, (e % some as int) as nat);
            lemma_by_row_at(lines, some, f, p, q);
            lemma_row(ts[0], lines, columns, p);
            lemma_digits(p, lines, first + q, columns);
            assert(f(p)[q as int] == row(ts[0], columns, p)[(first + q) as int]);
        }
        reveal(picked);
    }
}

/// The values of a slice, in their order.
pub ghost struct SliceValues {
    /// The rows, as they are given.
    pub x: HloMeaning,
    /// The rows as lines.
    pub lines: HloMeaning,
    /// The columns taken.
    pub part: HloMeaning,
    /// These as rows.
    pub out: HloMeaning,
}

/// Columns of lines, as the builder takes them.
pub(crate) proof fn lemma_columns(
    part: HloMeaning,
    lines: HloMeaning,
    to: Ty,
    first: u64,
    at: RowPlace,
    q: int,
)
    requires
        part == means::slice(sliced_from(2, 1, first), lines, to),
        at.w.exact || !float_format(to.element),
    ensures
        cell(part(at.w), at.c, at.p, q) == cell(lines(at.w), at.c, at.p, first + q),
{
    let i = seq![at.p, q];
    let from = sliced_from(2, 1, first);
    assert(from =~= seq![0u64, first]);
    assert(Seq::new(i.len(), |d: int| i[d] + from[d]) =~= seq![at.p, first + q]);
}

/// **What the calls of a slice make are the rows' elements from column `first` on**, on every chip.
pub(crate) proof fn lemma_sliced(
    v: SliceValues,
    given: LinedRows,
    first: u64,
    some: u64,
    element: Element,
)
    requires
        first + some <= given.width,
        given.rows * given.places <= u64::MAX,
        given.places * given.width <= u64::MAX && given.places * some <= u64::MAX,
        typed_as(v.x, Ty { element, shape: rows_of(given.rows, given.places, given.width) }),
        typed_as(
            v.lines,
            Ty { element, shape: lines_shape(given.rows, given.places, given.width) },
        ),
        typed_as(v.part, Ty { element, shape: lines_shape(given.rows, given.places, some) }),
        typed_as(v.out, Ty { element, shape: rows_of(given.rows, given.places, some) }),
        regrouped(
            v.lines,
            v.x,
            rows_of(given.rows, given.places, given.width),
            Ty { element, shape: lines_shape(given.rows, given.places, given.width) },
        ),
        v.part == means::slice(
            sliced_from(2, 1, first),
            v.lines,
            Ty { element, shape: lines_shape(given.rows, given.places, some) },
        ),
        regrouped(
            v.out,
            v.part,
            lines_shape(given.rows, given.places, some),
            Ty { element, shape: rows_of(given.rows, given.places, some) },
        ),
    ensures
        moved(
            v.out,
            seq![v.x],
            given.rows as int,
            given.places * some,
            run_from(given.width as int, first as int, some as int),
        ),
{
    let (rows, lines, columns) = (given.rows, given.places, given.width);
    let from = run_from(columns as int, first as int, some as int);
    let taken = LinedRows { rows, places: lines, width: some };
    reveal(moved);
    reveal(moved_on);
    assert forall|c: int, w: RunStart, i: int, e: int|
        (w.exact || !float_format((v.out)(w).ty.element)) && 0 <= c < w.chips && 0 <= i < rows && 0
            <= e < lines * some implies #[trigger] cell((v.out)(w), c, i, e) == cell(
        seq![v.x][from(e).0](w),
        c,
        i,
        from(e).1,
    ) by {
        reveal(typed_as);
        lemma_split_row(lines, some, e);
        let (p, q) = (e / some as int, e % some as int);
        let at = RowPlace { w, c, i, p };
        assert((v.x)(w).ty.element == element && (v.out)(w).ty.element == element);
        assert((v.lines)(w).ty.element == element && (v.part)(w).ty.element == element);
        lemma_regrouped(taken, v.out, v.part, at, q);
        lemma_columns(
            v.part,
            v.lines,
            Ty { element, shape: lines_shape(rows, lines, some) },
            first,
            RowPlace { w, c, i, p: i * lines + p },
            q,
        );
        lemma_regrouped(given, v.x, v.lines, at, first + q);
    }
    assert forall|c: int| #[trigger]
        moved_on(v.out, seq![v.x], c, rows as int, lines * some, from) by {}
}

/// The rows of `places * width` numbers as lines.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each operator's proof names
pub open spec fn lines_shape(rows: u64, places: u64, width: u64) -> Seq<u64> {
    seq![(rows * places) as u64, width]
}

// ---------------------------------------------------------------- repeat-slice
/// The run of `length` elements from `start` on, again and again.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn run_again(start: int, length: int) -> Origin {
    |e: int| (0, start + e % length)
}

/// `coral/repeat-slice` picks its run again and again.
pub proof fn lemma_repeat_picks(words: Seq<nat>)
    requires
        words.len() == 4,
        words[1] + words[2] <= words[0],
    ensures
        picks::<RepeatSlice>(
            words,
            1,
            words[3] * words[2],
            run_again(words[1] as int, words[2] as int),
        ),
{
    let (width, start, length, times) = (words[0], words[1], words[2], words[3]);
    let from = run_again(start as int, length as int);
    reveal(picks);
    reveal(picked);
    assert forall|ts: Seq<Tensor>|
        ts.len() == 1 && (#[trigger] RepeatSlice::exact(words, alone(ts))) is Some implies picked(
        RepeatSlice::exact(words, alone(ts))->0,
        ts,
        times * length,
        from,
    ) by {
        let ins = alone(ts);
        assert(repeat_slice_exact(words, ins) is Some);
        assert(ins[0][0] == ts[0]);
        let t = repeat_slice_exact(words, ins)->0;
        lemma_by_row_len(times, length, |r: nat| columns_of(ins[0][0], start, length));
        assert forall|e: int| 0 <= e < times * length implies #[trigger] picked_at(
            t,
            ts,
            from,
            e,
        ) by {
            reveal(picked_at);
            lemma_index_digits(e as nat, times, length);
            vstd::arithmetic::mul::lemma_mul_is_commutative(times as int, length as int);
            lemma_repeat_slice(words, ins, e as nat);
        }
    }
}

/// The shape of a run repeated for each row.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each operator's proof names
pub open spec fn copies_shape(rows: u64, copies: u64, length: u64) -> Seq<u64> {
    seq![rows, copies, length]
}

/// The place of an index of three dimensions, and what element of a row it is.
pub proof fn lemma_three(rows: u64, a: u64, b: u64, i: int, p: int, q: int)
    requires
        0 <= i < rows && 0 <= p < a && 0 <= q < b,
        a * b <= u64::MAX,
    ensures
        0 <= p * b + q < a * b,
        unflat(seq![rows, a, b], flat(seq![rows, (a * b) as u64], seq![i, p * b + q])) == seq![
            i,
            p,
            q,
        ],
        volume(seq![rows, a, b]) == rows * a * b,
        flat(seq![rows, a, b], seq![i, p, q]) == flat(
            seq![rows, (a * b) as u64],
            seq![i, p * b + q],
        ),
{
    let s = seq![rows, a, b];
    let k = i * (a * b) + (p * b + q);
    lemma_digits(p as nat, a as nat, q as nat, b as nat);
    lemma_two(rows, (a * b) as u64, i, p * b + q);
    lemma_two(rows, a, i, p);
    vstd::arithmetic::mul::lemma_mul_is_associative(i, a as int, b as int);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(b as int, i * a, p);
    assert(k == (i * a + p) * b + q);
    lemma_split_digits((i * a + p) as nat, q as nat, b as nat);
    assert(s.drop_last() =~= seq![rows, a]);
    reveal_with_fuel(unflat, 2);
    reveal_with_fuel(volume, 2);
    reveal_with_fuel(flat, 2);
    assert(seq![i, p, q].drop_last() =~= seq![i, p]);
    assert(unflat(s, k) =~= seq![i, p].push(q));
    assert(seq![i, p].push(q) =~= seq![i, p, q]);
}

/// The values of a repeated slice, in their order.
pub ghost struct RepeatValues {
    /// The rows, as they are given.
    pub x: HloMeaning,
    /// The run of each.
    pub part: HloMeaning,
    /// The run repeated.
    pub all: HloMeaning,
    /// These as rows.
    pub out: HloMeaning,
}

/// **What the calls of a repeated slice make is the run again and again**, on every chip.
pub(crate) proof fn lemma_repeated(
    v: RepeatValues,
    rows: u64,
    words: (u64, u64, u64, u64),
    element: Element,
)
    requires
        words.1 + words.2 <= words.0 && words.3 * words.2 <= u64::MAX,
        typed_as(v.x, Ty { element, shape: seq![rows, words.0] }),
        typed_as(v.out, Ty { element, shape: rows_of(rows, words.3, words.2) }),
        typed_as(v.all, Ty { element, shape: copies_shape(rows, words.3, words.2) }),
        v.part == means::slice(
            sliced_from(2, 1, words.1),
            v.x,
            Ty { element, shape: seq![rows, words.2] },
        ),
        v.all == means::broadcast(
            seq![0usize, 2usize],
            v.part,
            Ty { element, shape: copies_shape(rows, words.3, words.2) },
        ),
        v.out == means::reshape(v.all, Ty { element, shape: rows_of(rows, words.3, words.2) }),
    ensures
        moved(
            v.out,
            seq![v.x],
            rows as int,
            words.3 * words.2,
            run_again(words.1 as int, words.2 as int),
        ),
{
    let (width, start, length, copies) = words;
    let from = run_again(start as int, length as int);
    reveal(moved);
    reveal(moved_on);
    assert forall|c: int, w: RunStart, i: int, e: int|
        (w.exact || !float_format((v.out)(w).ty.element)) && 0 <= c < w.chips && 0 <= i < rows && 0
            <= e < copies * length implies #[trigger] cell((v.out)(w), c, i, e) == cell(
        seq![v.x][from(e).0](w),
        c,
        i,
        from(e).1,
    ) by {
        reveal(typed_as);
        lemma_split_row(copies, length, e);
        let (p, q) = (e / length as int, e % length as int);
        assert((v.out)(w).ty.element == element);
        assert((v.all)(w).ty.shape == copies_shape(rows, copies, length));
        lemma_three(rows, copies, length, i, p, q);
        let at = seq![i, p, q];
        let dims = seq![0usize, 2usize];
        assert(cell((v.out)(w), c, i, e) == ((v.all)(w).at)(c, at));
        assert(Seq::new(dims.len(), |d: int| at[dims[d] as int]) =~= seq![i, q]);
        assert(((v.all)(w).at)(c, at) == cell((v.part)(w), c, i, q));
        lemma_columns(
            v.part,
            v.x,
            Ty { element, shape: seq![rows, length] },
            start,
            RowPlace { w, c, i, p: i },
            q,
        );
    }
    assert forall|c: int| #[trigger]
        moved_on(v.out, seq![v.x], c, rows as int, copies * length, from) by {}
}

// ---------------------------------------------------------------- concat
/// Element `q` of rows of these widths laid one behind the other: which row it is of, and which of
/// its elements.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn piece_of(widths: Seq<nat>, q: int) -> (int, int)
    decreases widths.len(),
{
    if widths.len() == 0 || q < widths[0] {
        (0, q)
    } else {
        let next = piece_of(widths.drop_first(), q - widths[0]);
        (next.0 + 1, next.1)
    }
}

/// At each place the operands' rows, one behind the other: `width` is what the widths add up to.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn one_behind_the_other(widths: Seq<nat>, width: int) -> Origin {
    |e: int|
        {
            let (k, q) = piece_of(widths, e % width);
            (k, (e / width) * widths[k] + q)
        }
}

/// Rows laid one behind the other, element by element.
proof fn lemma_piece(ts: Seq<Tensor>, widths: Seq<nat>, q: int)
    requires
        ts.len() == widths.len(),
        forall|k: int| 0 <= k < ts.len() ==> (#[trigger] ts[k]).len() == widths[k],
        0 <= q < ts.flatten().len(),
    ensures
        ({
            let (k, r) = piece_of(widths, q);
            0 <= k < ts.len() && 0 <= r < widths[k] && ts.flatten()[q] == ts[k][r]
        }),
    decreases ts.len(),
{
    assert(ts.len() > 0);
    let (first, rest) = (ts.first(), ts.drop_first());
    assert(ts.flatten() == first.add(rest.flatten()));
    assert(first.len() == widths[0]);
    if q >= widths[0] {
        let less = widths.drop_first();
        assert forall|k: int| 0 <= k < rest.len() implies (#[trigger] rest[k]).len() == less[k] by {
            assert(rest[k] == ts[k + 1]);
        }
        lemma_piece(rest, less, q - widths[0]);
        let (k, r) = piece_of(less, q - widths[0]);
        assert(rest[k] == ts[k + 1] && less[k] == widths[k + 1]);
    }
}

/// The same of a concatenation's operands.
proof fn lemma_behind(parts: Seq<HloValue>, widths: Seq<nat>, c: int, a: int, q: int)
    requires
        parts.len() == widths.len(),
        forall|k: int|
            0 <= k < parts.len() ==> (#[trigger] parts[k]).ty.shape.len() == 2
                && parts[k].ty.shape[1] == widths[k],
        0 <= q,
        0 <= piece_of(widths, q).0 < parts.len(),
    ensures
        behind(parts, 1, c, seq![a, q]) == cell(
            parts[piece_of(widths, q).0],
            c,
            a,
            piece_of(widths, q).1,
        ),
    decreases parts.len(),
{
    let i = seq![a, q];
    if q >= widths[0] {
        let (rest, less) = (parts.drop_first(), widths.drop_first());
        assert forall|k: int| 0 <= k < rest.len() implies (#[trigger] rest[k]).ty.shape.len() == 2
            && rest[k].ty.shape[1] == less[k] by {
            assert(rest[k] == parts[k + 1]);
        }
        assert(piece_of(less, q - widths[0]).0 >= 0) by {
            lemma_piece_from_0(less, q - widths[0]);
        }
        lemma_behind(rest, less, c, a, q - widths[0]);
        assert(i.update(1, q - parts[0].ty.shape[1]) =~= seq![a, q - widths[0]]);
        let (k, r) = piece_of(less, q - widths[0]);
        assert(rest[k] == parts[k + 1]);
    }
}

/// No piece comes before the first.
proof fn lemma_piece_from_0(widths: Seq<nat>, q: int)
    ensures
        piece_of(widths, q).0 >= 0,
    decreases widths.len(),
{
    if widths.len() != 0 && q >= widths[0] {
        lemma_piece_from_0(widths.drop_first(), q - widths[0]);
    }
}

/// The length of rows laid one behind the other.
proof fn lemma_flat_length(words: Seq<nat>, ts: Seq<Tensor>)
    requires
        ts.len() < words.len(),
        forall|k: int| 0 <= k < ts.len() ==> (#[trigger] ts[k]).len() == words[k + 1],
    ensures
        ts.flatten().len() == width_upto(words, ts.len()),
    decreases ts.len(),
{
    if ts.len() > 0 {
        let less = ts.drop_last();
        assert forall|k: int| 0 <= k < less.len() implies (#[trigger] less[k]).len() == words[k
            + 1] by {
            assert(less[k] == ts[k]);
        }
        lemma_flat_length(words, less);
        less.lemma_flatten_push(ts.last());
        assert(less.push(ts.last()) =~= ts);
    }
}

/// The widths of the operands.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn widths_of(words: Seq<nat>) -> Seq<nat> {
    words.drop_first()
}

/// `coral/concat` picks the operands' rows one behind the other.
pub proof fn lemma_concat_picks(words: Seq<nat>)
    requires
        words.len() >= 1,
    ensures
        ({
            let many = (words.len() - 1) as nat;
            let width = width_upto(words, many);
            picks::<Concat>(
                words,
                many,
                words[0] * width,
                one_behind_the_other(widths_of(words), width as int),
            )
        }),
{
    let (places, widths, many) = (words[0], widths_of(words), (words.len() - 1) as nat);
    let width = width_upto(words, many);
    let from = one_behind_the_other(widths, width as int);
    reveal(picks);
    assert forall|ts: Seq<Tensor>|
        ts.len() == many && (#[trigger] Concat::exact(words, alone(ts))) is Some implies picked(
        Concat::exact(words, alone(ts))->0,
        ts,
        places * width,
        from,
    ) by {
        lemma_concat_picked(words, ts);
    }
}

/// The same for operands on which it has a value.
proof fn lemma_concat_picked(words: Seq<nat>, ts: Seq<Tensor>)
    requires
        words.len() == ts.len() + 1,
        concat_exact(words, alone(ts)) is Some,
    ensures
        ({
            let width = width_upto(words, ts.len());
            picked(
                concat_exact(words, alone(ts))->0,
                ts,
                words[0] * width,
                one_behind_the_other(widths_of(words), width as int),
            )
        }),
{
    let (places, widths, many) = (words[0], widths_of(words), ts.len());
    let width = width_upto(words, many);
    let from = one_behind_the_other(widths, width as int);
    reveal(concat_exact);
    let ins = alone(ts);
    let f = |p: nat| pieces_at(words, ins, p).flatten();
    let t = by_row(places, width, f);
    assert((words.len() - 1) as nat == many);
    assert(concat_exact(words, ins) == Some(t));
    lemma_by_row_len(places, width, f);
    assert forall|e: int| 0 <= e < places * width implies #[trigger] picked_at(t, ts, from, e) by {
        reveal(picked_at);
        lemma_index_digits(e as nat, places, width);
        let (p, q) = ((e / width as int) as nat, (e % width as int) as nat);
        lemma_by_row_at(places, width, f, p, q);
        let pieces = pieces_at(words, ins, p);
        assert forall|k: int| 0 <= k < many implies (#[trigger] pieces[k]).len() == words[k + 1]
            && pieces[k] == row(ts[k], words[k + 1], p) && ts[k].len() == places * words[k + 1] by {
            assert(ins[k][0] == ts[k]);
            lemma_row(ts[k], places, words[k + 1], p);
        }
        lemma_flat_length(words, pieces);
        lemma_piece(pieces, widths, q as int);
        let (k, r) = piece_of(widths, q as int);
        assert(widths[k] == words[k + 1]);
        assert(pieces[k] == row(ts[k], words[k + 1], p));
        lemma_row(ts[k], places, words[k + 1], p);
        lemma_digits(p, places, r as nat, words[k + 1]);
    }
    reveal(picked);
}

/// The operands of a concatenation are as long together as the words say.
pub proof fn lemma_together(tys: Seq<Ty>, words: Seq<nat>)
    requires
        tys.len() < words.len(),
        forall|k: int| 0 <= k < tys.len() ==> (#[trigger] tys[k]).shape[1] == words[k + 1],
    ensures
        together(tys, 1) == width_upto(words, tys.len()),
    decreases tys.len(),
{
    if tys.len() > 0 {
        let less = tys.drop_last();
        assert forall|k: int| 0 <= k < less.len() implies (#[trigger] less[k]).shape[1] == words[k
            + 1] by {
            assert(less[k] == tys[k]);
        }
        lemma_together(less, words);
    }
}

/// The values of a join of rows, in their order.
pub ghost struct ConcatValues {
    /// The operands' rows, as they are given.
    pub xs: Seq<HloMeaning>,
    /// Each as lines, one a place.
    pub parts: Seq<HloMeaning>,
    /// The lines one behind the other.
    pub joined: HloMeaning,
    /// These as rows.
    pub out: HloMeaning,
}

/// Operand `k` is rows, and the same as lines.
#[verifier::opaque]
pub(crate) open spec fn lined(
    x: HloMeaning,
    part: HloMeaning,
    rows: u64,
    places: u64,
    width: u64,
    element: Element,
) -> bool {
    &&& places * width <= u64::MAX
    &&& typed_as(x, Ty { element, shape: rows_of(rows, places, width) })
    &&& typed_as(part, Ty { element, shape: lines_shape(rows, places, width) })
    &&& regrouped(
        part,
        x,
        rows_of(rows, places, width),
        Ty { element, shape: lines_shape(rows, places, width) },
    )
}

/// **What the calls of a join make are the operands' rows one behind the other**, on every chip.
pub(crate) proof fn lemma_joined(
    v: ConcatValues,
    words: Seq<u64>,
    rows: u64,
    width: u64,
    element: Element,
)
    requires
        words.len() == v.xs.len() + 1 && v.parts.len() == v.xs.len(),
        rows * words[0] <= u64::MAX && words[0] * width <= u64::MAX,
        width == width_upto(words.map_values(|n: u64| n as nat), v.xs.len()),
        forall|k: int|
            0 <= k < v.xs.len() ==> lined(
                #[trigger] v.xs[k],
                v.parts[k],
                rows,
                words[0],
                words[k + 1],
                element,
            ),
        v.joined == means::concatenate(
            1,
            v.parts,
            Ty { element, shape: lines_shape(rows, words[0], width) },
        ),
        typed_as(v.joined, Ty { element, shape: lines_shape(rows, words[0], width) }),
        typed_as(v.out, Ty { element, shape: rows_of(rows, words[0], width) }),
        regrouped(
            v.out,
            v.joined,
            lines_shape(rows, words[0], width),
            Ty { element, shape: rows_of(rows, words[0], width) },
        ),
    ensures
        moved(
            v.out,
            v.xs,
            rows as int,
            words[0] * width,
            one_behind_the_other(widths_of(words.map_values(|n: u64| n as nat)), width as int),
        ),
{
    let (places, ws) = (words[0], words.map_values(|n: u64| n as nat));
    let widths = widths_of(ws);
    let from = one_behind_the_other(widths, width as int);
    reveal(moved);
    reveal(moved_on);
    assert forall|c: int, w: RunStart, i: int, e: int|
        (w.exact || !float_format((v.out)(w).ty.element)) && 0 <= c < w.chips && 0 <= i < rows && 0
            <= e < places * width implies #[trigger] cell((v.out)(w), c, i, e) == cell(
        v.xs[from(e).0](w),
        c,
        i,
        from(e).1,
    ) by {
        reveal(typed_as);
        lemma_split_row(places, width, e);
        let (p, q) = (e / width as int, e % width as int);
        let at = RowPlace { w, c, i, p };
        assert((v.out)(w).ty.element == element && (v.joined)(w).ty.element == element);
        lemma_regrouped(LinedRows { rows, places, width }, v.out, v.joined, at, q);
        let a = i * places + p;
        let parts = means::all_in(v.parts, w);
        assert forall|k: int| 0 <= k < parts.len() implies (#[trigger] parts[k]).ty.shape.len() == 2
            && parts[k].ty.shape[1] == widths[k] by {
            assert(lined(v.xs[k], v.parts[k], rows, places, words[k + 1], element));
            reveal(lined);
            assert(v.parts[k](w).ty.shape == lines_shape(rows, places, words[k + 1]));
        }
        lemma_piece_inside(ws, widths, q);
        let (k, r) = piece_of(widths, q);
        lemma_behind(parts, widths, c, a, q);
        assert(cell((v.joined)(w), c, a, q) == cell(v.parts[k](w), c, a, r));
        assert(lined(v.xs[k], v.parts[k], rows, places, words[k + 1], element));
        reveal(lined);
        lemma_regrouped(
            LinedRows { rows, places, width: words[k + 1] },
            v.xs[k],
            v.parts[k],
            at,
            r,
        );
    }
    assert forall|c: int| #[trigger]
        moved_on(v.out, v.xs, c, rows as int, places * width, from) by {}
}

/// An element below the sum of the widths is one of a piece.
pub(crate) proof fn lemma_piece_inside(words: Seq<nat>, widths: Seq<nat>, q: int)
    requires
        words.len() >= 1 && widths == words.drop_first(),
        0 <= q < width_upto(words, widths.len()),
    ensures
        0 <= piece_of(widths, q).0 < widths.len(),
        0 <= piece_of(widths, q).1 < widths[piece_of(widths, q).0],
{
    let ts = Seq::new(widths.len(), |k: int| Seq::new(widths[k], |j: int| 0real));
    lemma_flat_length(words, ts);
    lemma_piece(ts, widths, q);
}

} // verus!
