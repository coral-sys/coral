//! `coral/rotate`: what the lowering in [`crate::emit::dense`] makes of each head is the head
//! turned by its row's angles, over the exact reals.
//!
//! An item's row is `places` times `heads` heads of `dim` numbers, and the lowering computes on
//! them as an array of three dimensions: the lines of all rows, the heads, the numbers. Its three
//! steps are said number by number: a side times the angles (`times_angles`), the head with its
//! halves changed over (`crossed`), and the two sides added (`lemma_rotated`).
#[cfg(verus_keep_ghost)]
use crate::builder::sliced_from;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Ty, UnaryOperation};
use crate::meaning::{HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::*, indices::*, moves::*, norm::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_digits, lemma_index_digits, lemma_row, row},
    vector::turned,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    places::{by_row, lemma_by_row_at},
    rotate::{rotate_exact, turned_heads, Rotate},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_associative, lemma_mul_ordering};
use vstd::prelude::*;

verus! {

/// Rows of heads: each of the `rows` rows is `places` times `heads` heads of `dim` numbers.
pub ghost struct HeadRows {
    /// The rows, one an item.
    pub rows: u64,
    /// The places of a row.
    pub places: u64,
    /// The heads of a place.
    pub heads: u64,
    /// The numbers of a head.
    pub dim: u64,
}

/// One head on one chip of a run: head `h` of place `p` of item `i`.
pub ghost struct HeadPlace {
    /// What the program started from.
    pub w: RunStart,
    /// The chip.
    pub c: int,
    /// The item.
    pub i: int,
    /// The place.
    pub p: int,
    /// The head.
    pub h: int,
}

/// The heads of all rows as an array of f32.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
pub open spec fn heads_ty(s: HeadRows) -> Ty {
    Ty { element: Element::F32, shape: seq![(s.rows * s.places) as u64, s.heads, s.dim] }
}

/// Half of each head.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
pub open spec fn halves_ty(s: HeadRows) -> Ty {
    Ty {
        element: Element::F32,
        shape: seq![(s.rows * s.places) as u64, s.heads, (s.dim as int / 2) as u64],
    }
}

/// The shape of the rows.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
pub open spec fn head_rows_shape(s: HeadRows) -> Seq<u64> {
    seq![s.rows, (s.places * (s.heads * s.dim)) as u64]
}

/// The place is one of the rows', and `q` is a number of a head.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
pub open spec fn in_heads(s: HeadRows, at: HeadPlace, q: int) -> bool {
    &&& at.w.exact
    &&& 0 <= at.i < s.rows && 0 <= at.p < s.places && 0 <= at.h < s.heads && 0 <= q < s.dim
}

/// Where number `q` of the head stands in the array of heads.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
pub open spec fn head_index(s: HeadRows, at: HeadPlace, q: int) -> HloIndex {
    seq![at.i * s.places + at.p, at.h, q]
}

/// Which number of the item's row it is.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
pub open spec fn in_row(s: HeadRows, at: HeadPlace, q: int) -> int {
    at.p * (s.heads * s.dim) + (at.h * s.dim + q)
}

/// Number `q` of the head, in the array of heads.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
pub open spec fn head_cell(m: HloMeaning, s: HeadRows, at: HeadPlace, q: int) -> HloNum {
    (m(at.w).at)(at.c, head_index(s, at, q))
}

/// The sizes multiply out within 64 bits.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
pub open spec fn heads_count(s: HeadRows) -> bool {
    &&& s.rows * s.places <= u64::MAX && s.places * (s.heads * s.dim) <= u64::MAX
    &&& s.places * s.dim <= u64::MAX && s.dim as int % 2 == 0
}

/// A head's numbers lie in its row.
pub(crate) proof fn lemma_in_row(s: HeadRows, at: HeadPlace, q: int)
    requires
        heads_count(s) && in_heads(s, at, q),
    ensures
        s.heads * s.dim <= u64::MAX,
        0 <= at.h * s.dim + q < s.heads * s.dim,
        0 <= in_row(s, at, q) < s.places * (s.heads * s.dim),
        0 <= at.p * s.dim + q < s.places * s.dim,
{
    let per = s.heads * s.dim;
    lemma_digits(at.h as nat, s.heads as nat, q as nat, s.dim as nat);
    lemma_digits(at.p as nat, s.places as nat, (at.h * s.dim + q) as nat, per as nat);
    lemma_digits(at.p as nat, s.places as nat, q as nat, s.dim as nat);
    lemma_mul_ordering(s.places as int, per);
}

/// Number `q` of a head, in the rows and in the array of heads.
proof fn lemma_heads_of_rows(
    s: HeadRows,
    in_rows: HloMeaning,
    heads: HloMeaning,
    to: (Ty, Ty),
    at: HeadPlace,
    q: int,
)
    requires
        heads_count(s) && in_heads(s, at, q),
        typed_as(in_rows, to.0) && to.0.shape == head_rows_shape(s),
        typed_as(heads, to.1) && to.1.shape == heads_ty(s).shape,
    ensures
        heads == means::reshape(in_rows, to.1) ==> head_cell(heads, s, at, q) == cell(
            in_rows(at.w),
            at.c,
            at.i,
            in_row(s, at, q),
        ),
        in_rows == means::reshape(heads, to.0) ==> cell(in_rows(at.w), at.c, at.i, in_row(s, at, q))
            == head_cell(heads, s, at, q),
{
    reveal(typed_as);
    lemma_in_row(s, at, q);
    let (all, per) = ((s.rows * s.places) as u64, (s.heads * s.dim) as u64);
    let (a, r) = (at.i * s.places + at.p, at.h * s.dim + q);
    lemma_line_place(s.rows, s.places, per, at.i, at.p, r);
    lemma_three(all, s.heads, s.dim, a, at.h, q);
    assert(in_rows(at.w).ty.shape == head_rows_shape(s));
    assert(heads(at.w).ty.shape == heads_ty(s).shape);
    assert(rows_of(s.rows, s.places, per) == head_rows_shape(s));
}

// ---------------------------------------------------------------- A side times the angles
/// **`out` is `side` with each number times the row's factor for it**, the same for all heads of a
/// place.
#[verifier::opaque]
pub open spec fn times_angles(
    out: HloMeaning,
    side: HloMeaning,
    factors: HloMeaning,
    s: HeadRows,
) -> bool {
    forall|at: HeadPlace, q: int|
        in_heads(s, at, q) && head_cell(side, s, at, q) is Real && is_known(
            factors(at.w).ty.element,
            cell(factors(at.w), at.c, at.i, at.p * s.dim + q),
        ) ==> #[trigger] head_cell(out, s, at, q) == HloNum::Real(
            real_of(head_cell(side, s, at, q)) * real_of(
                cell(factors(at.w), at.c, at.i, at.p * s.dim + q),
            ),
        )
}

/// The values of one side, in their order.
pub ghost struct SideValues {
    /// The side.
    pub side: HloMeaning,
    /// The factors, as they are given.
    pub factors: HloMeaning,
    /// The factors in f32.
    pub same: HloMeaning,
    /// The same as lines, one a place.
    pub lines: HloMeaning,
    /// The product.
    pub out: HloMeaning,
}

/// What the calls for one side make.
pub(crate) proof fn lemma_times_angles(v: SideValues, s: HeadRows, given: Ty)
    requires
        heads_count(s),
        typed_as(v.factors, given) && given.shape == rows_of(s.rows, s.places, s.dim),
        typed_as(v.same, Ty { element: Element::F32, shape: given.shape }),
        typed_as(v.lines, lines_of((s.rows * s.places) as u64, s.dim)),
        same_numbers(v.same, v.factors),
        regrouped(v.lines, v.same, given.shape, lines_of((s.rows * s.places) as u64, s.dim)),
        v.out == means::binary(
            BinaryOperation::Multiply,
            v.side,
            means::broadcast(seq![0usize, 2usize], v.lines, heads_ty(s)),
            heads_ty(s),
        ),
    ensures
        times_angles(v.out, v.side, v.factors, s),
{
    reveal(times_angles);
    assert forall|at: HeadPlace, q: int|
        in_heads(s, at, q) && head_cell(v.side, s, at, q) is Real && is_known(
            (v.factors)(at.w).ty.element,
            cell((v.factors)(at.w), at.c, at.i, at.p * s.dim + q),
        ) implies #[trigger] head_cell(v.out, s, at, q) == HloNum::Real(
        real_of(head_cell(v.side, s, at, q)) * real_of(
            cell((v.factors)(at.w), at.c, at.i, at.p * s.dim + q),
        ),
    ) by {
        reveal(typed_as);
        let (index, dims) = (head_index(s, at, q), seq![0usize, 2usize]);
        let a = at.i * s.places + at.p;
        assert(Seq::new(dims.len(), |d: int| index[dims[d] as int]) =~= seq![a, q]);
        assert((v.same)(at.w).ty.shape == rows_of(s.rows, s.places, s.dim));
        assert((v.lines)(at.w).ty == lines_of((s.rows * s.places) as u64, s.dim));
        lemma_regrouped(
            LinedRows { rows: s.rows, places: s.places, width: s.dim },
            v.same,
            v.lines,
            RowPlace { w: at.w, c: at.c, i: at.i, p: at.p },
            q,
        );
        let factor = cell((v.factors)(at.w), at.c, at.i, at.p * s.dim + q);
        assert(cell((v.same)(at.w), at.c, at.i, at.p * s.dim + q) == HloNum::Real(real_of(factor)))
            by {
            reveal(same_numbers);
        }
        assert(cell((v.lines)(at.w), at.c, a, q) == HloNum::Real(real_of(factor)));
        reveal(two);
        reveal(two_reals);
    }
}

// ---------------------------------------------------------------- The halves changed over
/// The number of a head that comes to place `q` when its halves change over.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
pub open spec fn other_half(dim: int, q: int) -> int {
    if q < dim / 2 {
        q + dim / 2
    } else {
        q - dim / 2
    }
}

/// It, negated where it comes to the front.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
pub open spec fn signed(dim: int, q: int, x: real) -> real {
    if q < dim / 2 {
        -x
    } else {
        x
    }
}

/// **`out` is each head of `x` with its halves changed over**, the one that comes to the front
/// negated.
#[verifier::opaque]
pub open spec fn crossed(out: HloMeaning, x: HloMeaning, s: HeadRows) -> bool {
    forall|at: HeadPlace, q: int|
        in_heads(s, at, q) && head_cell(x, s, at, other_half(s.dim as int, q)) is Real
            ==> #[trigger] head_cell(out, s, at, q) == HloNum::Real(
            signed(s.dim as int, q, real_of(head_cell(x, s, at, other_half(s.dim as int, q)))),
        )
}

/// What the lowering makes of the heads `x` for the sines.
// verus-lint: allow(no-new-open-spec): the calls of the lowering in one term, which its proof unfolds
pub(crate) open spec fn crossed_calls(x: HloMeaning, s: HeadRows) -> HloMeaning {
    let half = (s.dim as int / 2) as u64;
    let front = means::slice(sliced_from(3, 2, 0), x, halves_ty(s));
    let back = means::slice(sliced_from(3, 2, half), x, halves_ty(s));
    let minus = means::unary(UnaryOperation::Negate, back, halves_ty(s));
    means::concatenate(2, seq![minus, front], heads_ty(s))
}

/// Its calls change the halves over.
pub(crate) proof fn lemma_crossed(x: HloMeaning, s: HeadRows)
    requires
        s.dim as int % 2 == 0,
    ensures
        crossed(crossed_calls(x, s), x, s),
{
    reveal(crossed);
    let half = (s.dim as int / 2) as u64;
    let front = means::slice(sliced_from(3, 2, 0), x, halves_ty(s));
    let back = means::slice(sliced_from(3, 2, half), x, halves_ty(s));
    let minus = means::unary(UnaryOperation::Negate, back, halves_ty(s));
    let out = crossed_calls(x, s);
    assert forall|at: HeadPlace, q: int|
        in_heads(s, at, q) && head_cell(
            x,
            s,
            at,
            other_half(s.dim as int, q),
        ) is Real implies #[trigger] head_cell(out, s, at, q) == HloNum::Real(
        signed(s.dim as int, q, real_of(head_cell(x, s, at, other_half(s.dim as int, q)))),
    ) by {
        let (w, c) = (at.w, at.c);
        let parts = means::all_in(seq![minus, front], w);
        let index = head_index(s, at, q);
        assert(parts.len() == 2 && parts[0] == minus(w) && parts[1] == front(w));
        assert(parts[0].ty.shape[2] == half && parts[1].ty.shape[2] == half);
        reveal_with_fuel(behind, 3);
        if q < half {
            assert(behind(parts, 2, c, index) == (minus(w).at)(c, index));
            let from = sliced_from(3, 2, half);
            assert(from =~= seq![0u64, 0u64, half]);
            assert(Seq::new(index.len(), |d: int| index[d] + from[d]) =~= head_index(
                s,
                at,
                q + half,
            ));
            reveal(one);
        } else {
            let less = head_index(s, at, q - half);
            assert(index.update(2, index[2] - parts[0].ty.shape[2]) =~= less);
            assert(parts.drop_first()[0] == front(w));
            assert(behind(parts, 2, c, index) == (front(w).at)(c, less));
            let from = sliced_from(3, 2, 0);
            assert(from =~= seq![0u64, 0u64, 0u64]);
            assert(Seq::new(less.len(), |d: int| less[d] + from[d]) =~= less);
        }
    }
}

// ---------------------------------------------------------------- The operator's value
/// Number `q` of a head of the operator's value.
proof fn lemma_turned(words: Seq<nat>, ins: Seq<Seq<Tensor>>, s: HeadRows, at: HeadPlace, q: int)
    requires
        words.len() == 4 && words[0] == s.places && words[1] == s.heads && words[2] == s.dim,
        rotate_exact(words, ins) is Some,
        heads_count(s) && in_heads(s, at, q),
    ensures
        ({
            let (x, c, n) = (ins[0][0], ins[1][0], ins[2][0]);
            let k = at.p * s.dim + q;
            rotate_exact(words, ins)->0[in_row(s, at, q)] == x[in_row(s, at, q)] * c[k] + signed(
                s.dim as int,
                q,
                x[in_row(s, at, other_half(s.dim as int, q))],
            ) * n[k]
        }),
{
    let (places, heads, dim) = (words[0], words[1], words[2]);
    let per = heads * dim;
    let (x, c, n) = (ins[0][0], ins[1][0], ins[2][0]);
    let (p, h) = (at.p as nat, at.h as nat);
    lemma_in_row(s, at, q);
    let of = |k: int, width: nat, p: nat| row(ins[k][0], width, p);
    let f = |p: nat| turned_heads(of(0, heads * dim, p), of(1, dim, p), of(2, dim, p), heads, dim);
    assert(rotate_exact(words, ins) == Some(by_row(places, per, f)));
    let r = at.h * s.dim + q;
    lemma_by_row_at(places, per, f, p, r as nat);
    lemma_row(x, places, per, p);
    lemma_row(c, places, dim, p);
    lemma_row(n, places, dim, p);
    let (mine, cos, sin) = (row(x, per, p), row(c, dim, p), row(n, dim, p));
    let g = |h: nat| turned(row(mine, dim, h), cos, sin);
    assert(turned_heads(mine, cos, sin, heads, dim) == by_row(heads, dim, g));
    lemma_by_row_at(heads, dim, g, h, q as nat);
    lemma_row(mine, heads, dim, h);
    let head = row(mine, dim, h);
    let o = other_half(s.dim as int, q);
    lemma_digits(h, heads, o as nat, dim);
    assert(head[q] == mine[h * dim + q] && head[o] == mine[h * dim + o]);
    assert(mine[h * dim + q] == x[in_row(s, at, q)]);
    assert(mine[h * dim + o] == x[in_row(s, at, o)]);
    assert(cos[q] == c[p * dim + q] && sin[q] == n[p * dim + q]);
}

/// The values of the lowering that its proof speaks of, in their order.
pub ghost struct RotateValues {
    /// The rows, as they are given.
    pub x: HloMeaning,
    /// The cosines.
    pub cosines: HloMeaning,
    /// The sines.
    pub sines: HloMeaning,
    /// The rows in f32.
    pub same: HloMeaning,
    /// The same as heads.
    pub heads: HloMeaning,
    /// The heads with their halves changed over.
    pub across: HloMeaning,
    /// The heads times the cosines.
    pub first: HloMeaning,
    /// The others times the sines.
    pub second: HloMeaning,
    /// The sum in the format that it is stored in.
    pub stored: HloMeaning,
    /// The same as rows.
    pub out: HloMeaning,
}

/// What is asked of them.
#[verifier::opaque]
pub(crate) open spec fn rotates(
    v: RotateValues,
    s: HeadRows,
    given: (Ty, Ty, Ty),
    e: Element,
) -> bool {
    &&& heads_count(s) && float_format(e)
    &&& typed_as(v.x, given.0) && given.0.shape == head_rows_shape(s)
    &&& typed_as(v.cosines, given.1) && given.1.shape == rows_of(s.rows, s.places, s.dim)
    &&& typed_as(v.sines, given.2) && given.2.shape == rows_of(s.rows, s.places, s.dim)
    &&& typed_as(v.same, Ty { element: Element::F32, shape: head_rows_shape(s) })
    &&& same_numbers(v.same, v.x)
    &&& typed_as(v.heads, heads_ty(s)) && v.heads == means::reshape(v.same, heads_ty(s))
    &&& crossed(v.across, v.heads, s)
    &&& times_angles(v.first, v.heads, v.cosines, s)
    &&& times_angles(v.second, v.across, v.sines, s)
    &&& same_numbers(v.stored, means::binary(BinaryOperation::Add, v.first, v.second, heads_ty(s)))
    &&& typed_as(v.stored, Ty { element: e, shape: heads_ty(s).shape })
    &&& typed_as(v.out, Ty { element: e, shape: head_rows_shape(s) })
    &&& v.out == means::reshape(v.stored, Ty { element: e, shape: head_rows_shape(s) })
}

/// One number of the result.
proof fn lemma_one_turned(
    v: RotateValues,
    s: HeadRows,
    given: (Ty, Ty, Ty),
    e: Element,
    at: HeadPlace,
    q: int,
)
    requires
        rotates(v, s, given, e),
        in_heads(s, at, q),
        is_row((v.x)(at.w), at.c, at.i),
        is_row((v.cosines)(at.w), at.c, at.i),
        is_row((v.sines)(at.w), at.c, at.i),
    ensures
        ({
            let (x, c, n) = (
                row_of((v.x)(at.w), at.c, at.i),
                row_of((v.cosines)(at.w), at.c, at.i),
                row_of((v.sines)(at.w), at.c, at.i),
            );
            let k = at.p * s.dim + q;
            cell((v.out)(at.w), at.c, at.i, in_row(s, at, q)) == HloNum::Real(
                x[in_row(s, at, q)] * c[k] + signed(
                    s.dim as int,
                    q,
                    x[in_row(s, at, other_half(s.dim as int, q))],
                ) * n[k],
            )
        }),
{
    reveal(rotates);
    let o = other_half(s.dim as int, q);
    let same_ty = Ty { element: Element::F32, shape: head_rows_shape(s) };
    let (x, c, n) = (
        row_of((v.x)(at.w), at.c, at.i),
        row_of((v.cosines)(at.w), at.c, at.i),
        row_of((v.sines)(at.w), at.c, at.i),
    );
    let k = at.p * s.dim + q;
    lemma_in_row(s, at, q);
    lemma_in_row(s, at, o);
    lemma_heads_of_rows(s, v.same, v.heads, (same_ty, heads_ty(s)), at, q);
    lemma_heads_of_rows(s, v.same, v.heads, (same_ty, heads_ty(s)), at, o);
    assert forall|j: int| #![auto] j == q || j == o implies head_cell(v.heads, s, at, j)
        == HloNum::Real(x[in_row(s, at, j)]) by {
        let r = in_row(s, at, j);
        assert(is_known((v.x)(at.w).ty.element, cell((v.x)(at.w), at.c, at.i, r)) && real_of(
            cell((v.x)(at.w), at.c, at.i, r),
        ) == x[r]) by {
            reveal(typed_as);
            reveal(is_row);
            reveal(row_of);
        }
        reveal(same_numbers);
        assert(((v.same)(at.w).at)(at.c, seq![at.i, r]) == HloNum::Real(x[r]));
    }
    let (cosine, sine) = (
        cell((v.cosines)(at.w), at.c, at.i, k),
        cell((v.sines)(at.w), at.c, at.i, k),
    );
    assert(is_known((v.cosines)(at.w).ty.element, cosine) && real_of(cosine) == c[k] && is_known(
        (v.sines)(at.w).ty.element,
        sine,
    ) && real_of(sine) == n[k]) by {
        reveal(typed_as);
        reveal(is_row);
        reveal(row_of);
    }
    let turned_x = signed(s.dim as int, q, x[in_row(s, at, o)]);
    assert(head_cell(v.across, s, at, q) == HloNum::Real(turned_x)) by {
        reveal(crossed);
    }
    let (left, right) = (x[in_row(s, at, q)] * c[k], turned_x * n[k]);
    assert(head_cell(v.first, s, at, q) == HloNum::Real(left) && head_cell(v.second, s, at, q)
        == HloNum::Real(right)) by {
        reveal(times_angles);
    }
    let sum = means::binary(BinaryOperation::Add, v.first, v.second, heads_ty(s));
    assert(head_cell(sum, s, at, q) == HloNum::Real(left + right)) by {
        reveal(two);
        reveal(two_reals);
    }
    assert(head_cell(v.stored, s, at, q) == head_cell(sum, s, at, q)) by {
        reveal(same_numbers);
    }
    lemma_heads_of_rows(
        s,
        v.out,
        v.stored,
        (Ty { element: e, shape: head_rows_shape(s) }, Ty { element: e, shape: heads_ty(s).shape }),
        at,
        q,
    );
}

/// **The whole of it is the operator's value**, for each item on each chip.
pub(crate) proof fn lemma_rotated(
    words: Seq<nat>,
    s: HeadRows,
    v: RotateValues,
    given: (Ty, Ty, Ty),
    e: Element,
)
    requires
        words.len() == 4 && words[0] == s.places && words[1] == s.heads && words[2] == s.dim,
        rotates(v, s, given, e),
    ensures
        lowers::<Rotate>(words, s.rows as int, as_rows(seq![v.x, v.cosines, v.sines]), v.out),
{
    reveal(tensors_at);
    let xs = as_rows(seq![v.x, v.cosines, v.sines]);
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < s.rows implies #[trigger] lowers_at::<Rotate>(
        words,
        xs,
        v.out,
        w,
        c,
        i,
    ) by {
        reveal(lowers_at);
        let ins = tensors_of(xs, w, c, i);
        if all_known(xs, w, c, i) && rotate_exact(words, ins) is Some {
            assert(is_row((v.x)(w), c, i) && is_row((v.cosines)(w), c, i) && is_row(
                (v.sines)(w),
                c,
                i,
            ) && ins[0][0] == row_of((v.x)(w), c, i) && ins[1][0] == row_of((v.cosines)(w), c, i)
                && ins[2][0] == row_of((v.sines)(w), c, i)) by {
                reveal(all_known);
                reveal(tensor_of);
                assert(tensor_of(xs[0], w, c, i) is Some);
                assert(tensor_of(xs[1], w, c, i) is Some);
                assert(tensor_of(xs[2], w, c, i) is Some);
            }
            lemma_row_turned(words, s, v, given, e, (w, c, i));
        }
    }
}

/// The row of one item.
proof fn lemma_row_turned(
    words: Seq<nat>,
    s: HeadRows,
    v: RotateValues,
    given: (Ty, Ty, Ty),
    e: Element,
    of: (RunStart, int, int),
)
    requires
        words.len() == 4 && words[0] == s.places && words[1] == s.heads && words[2] == s.dim,
        rotates(v, s, given, e),
        of.0.exact && 0 <= of.2 < s.rows,
        is_row((v.x)(of.0), of.1, of.2),
        is_row((v.cosines)(of.0), of.1, of.2),
        is_row((v.sines)(of.0), of.1, of.2),
        rotate_exact(words, row_inputs(v, of)) is Some,
    ensures
        is_row((v.out)(of.0), of.1, of.2),
        row_of((v.out)(of.0), of.1, of.2) == rotate_exact(words, row_inputs(v, of))->0,
{
    let (w, c, i) = of;
    let ins = row_inputs(v, of);
    let want = rotate_exact(words, ins)->0;
    let per = s.heads * s.dim;
    let count = s.places * per;
    assert(want.len() == count) by {
        coral_op_dense::places::lemma_by_row_lens();
    }
    assert(ins[0][0] == row_of((v.x)(w), c, i) && ins[1][0] == row_of((v.cosines)(w), c, i)
        && ins[2][0] == row_of((v.sines)(w), c, i)) by {
        reveal(tensor_of);
        reveal(tensors_at);
    }
    assert((v.out)(w).ty.shape == head_rows_shape(s) && heads_count(s) && float_format(
        (v.out)(w).ty.element,
    )) by {
        reveal(rotates);
        reveal(typed_as);
    }
    assert forall|k: int| 0 <= k < count implies #[trigger] cell((v.out)(w), c, i, k)
        == HloNum::Real(want[k]) by {
        lemma_index_digits(k as nat, s.places as nat, per as nat);
        let (p, r) = (k / per, k % per);
        lemma_index_digits(r as nat, s.heads as nat, s.dim as nat);
        let (h, q) = (r / s.dim as int, r % s.dim as int);
        let at = HeadPlace { w, c, i, p, h };
        assert(in_row(s, at, q) == k);
        lemma_one_turned(v, s, given, e, at, q);
        lemma_turned(words, ins, s, at, q);
    }
    assert(is_row((v.out)(w), c, i)) by {
        reveal(is_row);
    }
    assert(row_of((v.out)(w), c, i) =~= want) by {
        reveal(row_of);
    }
}

/// The operands of one item.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
pub open spec fn row_inputs(v: RotateValues, of: (RunStart, int, int)) -> Seq<Seq<Tensor>> {
    tensors_of(as_rows(seq![v.x, v.cosines, v.sines]), of.0, of.1, of.2)
}

/// What the sizes of the lowering multiply out to.
pub(crate) proof fn lemma_head_sizes(places: u64, heads: u64, dim: u64)
    ensures
        volume(seq![places, heads, dim]) == places * (heads * dim),
        volume([places, heads, dim]@) == places * (heads * dim),
{
    let s = seq![places, heads, dim];
    lemma_sizes(places, heads);
    reveal_with_fuel(volume, 2);
    assert([places, heads, dim]@ =~= s);
    assert(s.drop_last() =~= seq![places, heads]);
    lemma_mul_is_associative(places as int, heads as int, dim as int);
}

} // verus!
