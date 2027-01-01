//! **Arrays of whole numbers, element by element**: what one operation gives where its operands'
//! elements are known, for a proof that goes over a program of plain operations on i32 (the list of
//! tiles, [`super::tile_calls`]). Each lemma is of one element, or of one sum. None asks whether
//! the run is of exact numbers: no float is here.
#[cfg(verus_keep_ghost)]
use super::tile_list::entry;
#[cfg(verus_keep_ghost)]
use crate::builder::lengths_left;
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    fronts::{lines::*, sums::*},
    indices::{lemma_along, lemma_length_of_line},
    places_by_counts::{lemma_sum_in_front, total},
    rows::cell,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::sum_among;
use vstd::prelude::*;

verus! {

/// One more than the greatest i32.
pub(crate) open spec fn past_i32() -> int {
    0x8000_0000
}

/// An i32.
pub(crate) open spec fn fits(n: int) -> bool {
    -past_i32() <= n < past_i32()
}

// ---------------------------------------------------------------- Two numbers
/// Sum, difference and product, where they fit.
pub(crate) proof fn lemma_two_whole(a: int, b: int)
    ensures
        fits(a + b) ==> two(BinaryOperation::Add, Element::I32, HloNum::Int(a), HloNum::Int(b))
            == HloNum::Int(a + b),
        fits(a - b) ==> two(BinaryOperation::Subtract, Element::I32, HloNum::Int(a), HloNum::Int(b))
            == HloNum::Int(a - b),
        fits(a * b) ==> two(BinaryOperation::Multiply, Element::I32, HloNum::Int(a), HloNum::Int(b))
            == HloNum::Int(a * b),
{
    reveal(two);
    reveal(two_integers);
}

/// How often `b` goes into `a`.
pub(crate) proof fn lemma_two_parts(a: int, b: int)
    requires
        0 <= a < past_i32() && 0 < b,
    ensures
        two(BinaryOperation::Divide, Element::I32, HloNum::Int(a), HloNum::Int(b)) == HloNum::Int(
            a / b,
        ),
{
    reveal(two);
    reveal(two_integers);
    assert(vstd::math::abs(a) == a && vstd::math::abs(b) == b);
    assert(towards_zero(a, b) == a / b);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(a, b);
    vstd::arithmetic::div_mod::lemma_div_is_ordered_by_denominator(a, 1, b);
    vstd::arithmetic::div_mod::lemma_div_basics(a);
}

/// The greater and the less of two.
pub(crate) proof fn lemma_two_ends(a: int, b: int)
    ensures
        two(BinaryOperation::Maximum, Element::I32, HloNum::Int(a), HloNum::Int(b)) == HloNum::Int(
            if a >= b {
                a
            } else {
                b
            },
        ),
        two(BinaryOperation::Minimum, Element::I32, HloNum::Int(a), HloNum::Int(b)) == HloNum::Int(
            if a <= b {
                a
            } else {
                b
            },
        ),
{
    reveal(two);
    reveal(two_integers);
}

/// Truths: both, one of two, and not.
pub(crate) proof fn lemma_two_truths(p: bool, q: bool)
    ensures
        two(BinaryOperation::And, Element::Bool, truth(p), truth(q)) == truth(p && q),
        two(BinaryOperation::Or, Element::Bool, truth(p), truth(q)) == truth(p || q),
        one(UnaryOperation::Not, Element::Bool, truth(p)) == truth(!p),
{
    assert(1u64 & 1u64 == 1 && 1u64 & 0u64 == 0 && 0u64 & 1u64 == 0 && 0u64 & 0u64 == 0)
        by (bit_vector);
    assert(1u64 | 1u64 == 1 && 1u64 | 0u64 == 1 && 0u64 | 1u64 == 1 && 0u64 | 0u64 == 0)
        by (bit_vector);
    let e = Element::Bool;
    let (a, b) = (truth(p)->Int_0, truth(q)->Int_0);
    assert(truth(p) == HloNum::Int(a) && truth(q) == HloNum::Int(b));
    assert(pattern(e, a) == a && pattern(e, b) == b);
    assert((a as u64 & b as u64) as int == truth(p && q)->Int_0);
    assert((a as u64 | b as u64) as int == truth(p || q)->Int_0);
    assert(of_pattern(e, 0) == HloNum::Int(0) && of_pattern(e, 1) == HloNum::Int(1));
    reveal(two);
    reveal(two_integers);
    reveal(one);
}

// ---------------------------------------------------------------- Elements that are made or moved
/// The same number everywhere, and each element's place along a dimension.
pub(crate) proof fn lemma_made(n: i64, to: Ty, w: RunStart, c: int, i: HloIndex)
    requires
        to.element is I32 && fits(n as int),
    ensures
        (means::constant(Number::Int(n), to)(w).at)(c, i) == HloNum::Int(n as int),
        fits(i[0]) ==> (means::iota(0, to)(w).at)(c, i) == HloNum::Int(i[0]),
        fits(i[1]) ==> (means::iota(1, to)(w).at)(c, i) == HloNum::Int(i[1]),
{
    reveal(number);
    reveal(converted);
}

/// A line along the rows or along the columns of a table, and one number along a line.
pub(crate) proof fn lemma_laid_out(x: HloMeaning, to: Ty, w: RunStart, c: int, i: int, j: int)
    requires
        to.element is I32,
    ensures
        cell(means::broadcast(seq![0usize], x, to)(w), c, i, j) == entry(x(w), c, i),
        cell(means::broadcast(seq![1usize], x, to)(w), c, i, j) == entry(x(w), c, j),
        entry(means::broadcast(Seq::<usize>::empty(), x, to)(w), c, i) == (x(w).at)(
            c,
            Seq::<int>::empty(),
        ),
{
    let at = seq![i, j];
    assert(Seq::new(1, |d: int| at[seq![0usize][d] as int]) =~= seq![i]);
    assert(Seq::new(1, |d: int| at[seq![1usize][d] as int]) =~= seq![j]);
    let (one, none) = (seq![i], Seq::<usize>::empty());
    assert(Seq::new(none.len(), |d: int| one[none[d] as int]) =~= Seq::<int>::empty());
}

/// The calls of `put`: `n` where `on` is true.
pub(crate) open spec fn put_by(on: HloMeaning, n: i64, x: HloMeaning, to: Ty) -> HloMeaning {
    means::select(on, means::constant(Number::Int(n), to), x, to)
}

/// Its element: `x` is read where `on` is not true alone.
pub(crate) proof fn lemma_put(
    (on, x): (HloMeaning, HloMeaning),
    n: i64,
    to: Ty,
    w: RunStart,
    (c, i): (int, HloIndex),
    (p, k): (bool, int),
)
    requires
        to.element is I32 && fits(n as int),
        (on(w).at)(c, i) == truth(p),
        !p ==> (x(w).at)(c, i) == HloNum::Int(k),
    ensures
        put_by(on, n, x, to)(w).ty == to,
        (put_by(on, n, x, to)(w).at)(c, i) == HloNum::Int(
            if p {
                n as int
            } else {
                k
            },
        ),
{
    reveal(select);
    reveal(number);
}

// ---------------------------------------------------------------- Sums
/// What is left of a table's lengths, and of a line's.
pub(crate) proof fn lemma_left(n: u64, m: u64)
    ensures
        lengths_left(seq![n, m], seq![0usize]) == seq![m],
        lengths_left(seq![n, m], seq![1usize]) == seq![n],
        lengths_left(seq![n], seq![0usize]) == Seq::<u64>::empty(),
{
    reveal_with_fuel(left_of, 3);
    let (first, second) = (seq![0usize], seq![1usize]);
    assert(first[0] == 0usize && second[0] == 1usize);
    assert(first.contains(0usize) && !first.contains(1usize));
    assert(second.contains(1usize) && !second.contains(0usize));
    assert(lengths_left(seq![n, m], first) =~= seq![m]);
    assert(lengths_left(seq![n, m], second) =~= seq![n]);
    assert(lengths_left(seq![n], first) =~= Seq::<u64>::empty());
}

/// The calls of `sum_where`: of a table, over dimension `dim`, where `on` is true.
pub(crate) open spec fn sum_where_by(
    (on, x): (HloMeaning, HloMeaning),
    dim: usize,
    (n, m): (u64, u64),
    left: u64,
) -> HloMeaning {
    let truths = long_of(Element::Bool, n, m);
    means::reduce(
        Fold::Add,
        seq![dim],
        put_by(means::unary(UnaryOperation::Not, on, truths), 0, x, long_of(Element::I32, n, m)),
        short_of(Element::I32, left),
    )
}

/// One of its terms.
proof fn lemma_term_where(
    (on, x): (HloMeaning, HloMeaning),
    (n, m): (u64, u64),
    w: RunStart,
    (c, i, j): (int, int, int),
    (p, k): (bool, int),
)
    requires
        cell(on(w), c, i, j) == truth(p),
        p ==> cell(x(w), c, i, j) == HloNum::Int(k),
    ensures
        ({
            let off = means::unary(UnaryOperation::Not, on, long_of(Element::Bool, n, m));
            let y = put_by(off, 0, x, long_of(Element::I32, n, m))(w);
            y.ty == long_of(Element::I32, n, m) && cell(y, c, i, j) == HloNum::Int(
                if p {
                    k
                } else {
                    0
                },
            )
        }),
{
    let off = means::unary(UnaryOperation::Not, on, long_of(Element::Bool, n, m));
    lemma_two_truths(p, p);
    lemma_put((off, x), 0, long_of(Element::I32, n, m), w, (c, seq![i, j]), (!p, k));
}

/// **The sum along row `i` is that of the numbers that count.**
pub(crate) proof fn lemma_row_sum(
    (on, x): (HloMeaning, HloMeaning),
    (n, m): (u64, u64),
    w: RunStart,
    (c, i): (int, int),
    p: spec_fn(int) -> bool,
    f: spec_fn(int) -> int,
)
    requires
        forall|j: int| 0 <= j < m ==> #[trigger] cell(on(w), c, i, j) == truth(p(j)),
        forall|j: int| 0 <= j < m && p(j) ==> #[trigger] cell(x(w), c, i, j) == HloNum::Int(f(j)),
        forall|j: int| 0 <= j < m ==> 0 <= #[trigger] f(j),
        sum_among(p, f, m as int) < past_i32(),
    ensures
        entry(sum_where_by((on, x), 1, (n, m), n)(w), c, i) == HloNum::Int(
            sum_among(p, f, m as int),
        ),
{
    let off = means::unary(UnaryOperation::Not, on, long_of(Element::Bool, n, m));
    let y = put_by(off, 0, x, long_of(Element::I32, n, m))(w);
    let dims = seq![1usize];
    let sizes = lengths(y.ty.shape, dims);
    let g = |k: int| (y.at)(c, woven(y.ty.shape.len(), dims, unflat(sizes, k), seq![i]));
    lemma_length_of_line(n, m);
    assert(y.ty == long_of(Element::I32, n, m)) by {
        reveal(select);
    }
    assert forall|k: int| 0 <= k < m implies #[trigger] g(k) == HloNum::Int(
        if p(k) {
            f(k)
        } else {
            0
        },
    ) by {
        lemma_along(m, k, i);
        assert(cell(on(w), c, i, k) == truth(p(k)));
        assert(p(k) ==> cell(x(w), c, i, k) == HloNum::Int(f(k)));
        lemma_term_where((on, x), (n, m), w, (c, i, k), (p(k), f(k)));
    }
    lemma_folded_ints(Element::I32, g, p, f, m as int);
    reveal(reduce);
}

/// **And the sum down column `j`.**
pub(crate) proof fn lemma_column_sum(
    (on, x): (HloMeaning, HloMeaning),
    (n, m): (u64, u64),
    w: RunStart,
    (c, j): (int, int),
    p: spec_fn(int) -> bool,
    f: spec_fn(int) -> int,
)
    requires
        forall|i: int| 0 <= i < n ==> #[trigger] cell(on(w), c, i, j) == truth(p(i)),
        forall|i: int| 0 <= i < n && p(i) ==> #[trigger] cell(x(w), c, i, j) == HloNum::Int(f(i)),
        forall|i: int| 0 <= i < n ==> 0 <= #[trigger] f(i),
        sum_among(p, f, n as int) < past_i32(),
    ensures
        entry(sum_where_by((on, x), 0, (n, m), m)(w), c, j) == HloNum::Int(
            sum_among(p, f, n as int),
        ),
{
    let off = means::unary(UnaryOperation::Not, on, long_of(Element::Bool, n, m));
    let y = put_by(off, 0, x, long_of(Element::I32, n, m))(w);
    let dims = seq![0usize];
    let sizes = lengths(y.ty.shape, dims);
    let g = |k: int| (y.at)(c, woven(y.ty.shape.len(), dims, unflat(sizes, k), seq![j]));
    assert(y.ty == long_of(Element::I32, n, m)) by {
        reveal(select);
    }
    assert(sizes =~= seq![n]);
    assert(volume(seq![n]) == n) by {
        reveal_with_fuel(volume, 2);
        assert(seq![n].drop_last() =~= Seq::<u64>::empty());
    }
    assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == HloNum::Int(
        if p(k) {
            f(k)
        } else {
            0
        },
    ) by {
        lemma_one_index(n, k);
        lemma_down(k, j);
        assert(cell(on(w), c, k, j) == truth(p(k)));
        assert(p(k) ==> cell(x(w), c, k, j) == HloNum::Int(f(k)));
        lemma_term_where((on, x), (n, m), w, (c, k, j), (p(k), f(k)));
    }
    lemma_folded_ints(Element::I32, g, p, f, n as int);
    reveal(reduce);
}

/// A line of numbers added up to one.
pub(crate) proof fn lemma_line_total(
    x: HloMeaning,
    n: u64,
    w: RunStart,
    c: int,
    f: spec_fn(int) -> int,
)
    requires
        x(w).ty.shape == seq![n],
        forall|k: int| 0 <= k < n ==> #[trigger] entry(x(w), c, k) == HloNum::Int(f(k)),
        forall|k: int| 0 <= k < n ==> 0 <= #[trigger] f(k),
        total(f, n as int) < past_i32(),
    ensures
        ({
            let to = Ty { element: Element::I32, shape: Seq::empty() };
            (means::reduce(Fold::Add, seq![0usize], x, to)(w).at)(c, Seq::<int>::empty())
                == HloNum::Int(total(f, n as int))
        }),
{
    let (y, dims, all) = (x(w), seq![0usize], |k: int| true);
    let sizes = lengths(y.ty.shape, dims);
    let g = |k: int|
        (y.at)(c, woven(y.ty.shape.len(), dims, unflat(sizes, k), Seq::<int>::empty()));
    assert(sizes =~= seq![n]);
    assert(volume(seq![n]) == n) by {
        reveal_with_fuel(volume, 2);
        assert(seq![n].drop_last() =~= Seq::<u64>::empty());
    }
    assert(dims[0] == 0usize && dims.contains(0usize) && dims.index_of(0usize) == 0);
    assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == HloNum::Int(
        if all(k) {
            f(k)
        } else {
            0
        },
    ) by {
        lemma_one_index(n, k);
        assert(woven(1, dims, seq![k], Seq::<int>::empty()) =~= seq![k]);
        assert(entry(y, c, k) == HloNum::Int(f(k)));
    }
    lemma_sum_in_front(all, f, n as int, n as int);
    lemma_folded_ints(Element::I32, g, all, f, n as int);
    reveal(reduce);
}

/// A sum of which just one counts, or none.
pub(crate) proof fn lemma_just_one(p: spec_fn(int) -> bool, f: spec_fn(int) -> int, n: int, o: int)
    requires
        forall|k: int| 0 <= k < n ==> (#[trigger] p(k) ==> k == o),
        0 <= o < n ==> p(o),
    ensures
        sum_among(p, f, n) == if 0 <= o < n {
            f(o)
        } else {
            0
        },
    decreases n,
{
    if 0 < n {
        assert(p(n - 1) ==> n - 1 == o);
        lemma_just_one(p, f, n - 1, o);
    }
}

} // verus!
