//! **What the folds and products of a front read**: a fold of integers is their sum, the last of
//! three dimensions folded away, and a product of runs or of a line with a square.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{experts::places::lemma_last_of_three, indices::*, rows::cell};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::sum_among;
use vstd::prelude::*;

verus! {

/// The element of a value of three dimensions.
pub(crate) open spec fn deep(v: HloValue, c: int, i: int, j: int, k: int) -> HloNum {
    (v.at)(c, seq![i, j, k])
}

/// **A fold of integers by addition is the sum of those that count**, where the sum of all fits the
/// type.
pub(crate) proof fn lemma_folded_ints(
    e: Element,
    g: spec_fn(int) -> HloNum,
    p: spec_fn(int) -> bool,
    f: spec_fn(int) -> int,
    n: int,
)
    requires
        e is I32 || e is U32 || e is I64,
        0 <= n,
        forall|k: int| 0 <= k < n ==> 0 <= #[trigger] f(k),
        forall|k: int|
            0 <= k < n ==> #[trigger] g(k) == HloNum::Int(
                if p(k) {
                    f(k)
                } else {
                    0
                },
            ),
        sum_among(p, f, n) <= range(e).1,
    ensures
        folded(Fold::Add, e, g, n) == HloNum::Int(sum_among(p, f, n)),
        0 <= sum_among(p, f, n),
    decreases n,
{
    if n == 0 {
        reveal(neutral);
    } else {
        assert(f(n - 1) >= 0);
        assert(g(n - 1) == HloNum::Int(
            if p(n - 1) {
                f(n - 1)
            } else {
                0
            },
        ));
        lemma_folded_ints(e, g, p, f, n - 1);
        if n > 1 {
            reveal(two);
            reveal(two_integers);
        } else {
            assert(sum_among(p, f, 0) == 0);
        }
    }
}

/// Folds of the same elements are the same.
pub(crate) proof fn lemma_same_fold(
    e: Element,
    g: spec_fn(int) -> HloNum,
    h: spec_fn(int) -> HloNum,
    n: int,
)
    requires
        forall|k: int| 0 <= k < n ==> #[trigger] g(k) == h(k),
    ensures
        folded(Fold::Add, e, g, n) == folded(Fold::Add, e, h, n),
    decreases n,
{
    if n > 0 {
        assert(g(n - 1) == h(n - 1) && g(0) == h(0));
        if n > 1 {
            lemma_same_fold(e, g, h, n - 1);
        }
    }
}

/// An index of one dimension.
pub(crate) proof fn lemma_one_index(n: u64, k: int)
    requires
        0 <= k < n,
    ensures
        unflat(seq![n], k) == seq![k],
        volume(seq![n]) == n,
{
    reveal_with_fuel(unflat, 2);
    reveal_with_fuel(volume, 2);
    assert(seq![n].drop_last() =~= Seq::<u64>::empty());
    vstd::arithmetic::div_mod::lemma_small_mod(k as nat, n as nat);
    assert(unflat(seq![n], k) =~= seq![k]);
}

/// The last of three dimensions, added up.
pub(crate) proof fn lemma_last_added(
    x: HloMeaning,
    to: Ty,
    size: (u64, u64, u64),
    w: RunStart,
    at: (int, int, int),
)
    requires
        x(w).ty.shape == seq![size.0, size.1, size.2],
        w.exact || !float_format(to.element),
    ensures
        (means::reduce(Fold::Add, seq![2usize], x, to)(w).at)(at.0, seq![at.1, at.2]) == folded(
            Fold::Add,
            to.element,
            |k: int| deep(x(w), at.0, at.1, at.2, k),
            size.2 as int,
        ),
{
    let (c, i, j) = at;
    let (v, n) = (x(w), size.2);
    let dims = seq![2usize];
    let sizes = lengths(v.ty.shape, dims);
    assert(sizes =~= seq![n]);
    assert(volume(seq![n]) == n) by {
        reveal_with_fuel(volume, 2);
        assert(seq![n].drop_last() =~= Seq::<u64>::empty());
    }
    let g = |k: int| (v.at)(c, woven(v.ty.shape.len(), dims, unflat(sizes, k), seq![i, j]));
    let h = |k: int| deep(v, c, i, j, k);
    assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == h(k) by {
        lemma_one_index(n, k);
        lemma_last_of_three(i, j, k);
    }
    lemma_same_fold(to.element, g, h, n as int);
    reveal(reduce);
}

/// Folding away the first of two dimensions reads down the column.
pub(crate) proof fn lemma_down(k: int, t: int)
    ensures
        left_of(2, seq![0usize]) == seq![1int],
        woven(2, seq![0usize], seq![k], seq![t]) == seq![k, t],
{
    let dims = seq![0usize];
    reveal_with_fuel(left_of, 3);
    assert(dims[0] == 0usize);
    assert(dims.contains(0usize) && !dims.contains(1usize));
    assert(left_of(1, dims) =~= Seq::<int>::empty());
    let left = left_of(2, dims);
    assert(left =~= seq![1int]);
    assert(left.len() == 1);
    assert(left[0] == 1int);
    assert(left.contains(1int));
    assert(dims.index_of(0usize) == 0);
    assert(left.index_of(1int) == 0);
    assert(woven(2, dims, seq![k], seq![t]) =~= seq![k, t]);
}

/// One term of a product.
pub(crate) open spec fn term(x: HloNum, y: HloNum) -> HloNum {
    two(BinaryOperation::Multiply, Element::F32, x, y)
}

/// The runs of a row, each with each column of a square.
pub(crate) proof fn lemma_runs_product(
    of: (HloMeaning, HloMeaning),
    to: Ty,
    size: (u64, u64, u64),
    w: RunStart,
    at: (int, int, int, int),
)
    requires
        w.exact && to.element is F32,
        of.0(w).ty.shape == seq![size.0, size.1, size.2],
        of.1(w).ty.shape == seq![size.2, size.2],
    ensures
        deep(
            means::dot((Seq::empty(), Seq::empty()), (seq![2usize], seq![0usize]), of.0, of.1, to)(
                w,
            ),
            at.0,
            at.1,
            at.2,
            at.3,
        ) == folded(
            Fold::Add,
            Element::F32,
            |k: int| term(deep(of.0(w), at.0, at.1, at.2, k), cell(of.1(w), at.0, k, at.3)),
            size.2 as int,
        ),
{
    let (c, i, j, t) = at;
    let (vx, vy, inner) = (of.0(w), of.1(w), size.2);
    let ix = seq![i, j, t];
    let none = Seq::<usize>::empty();
    let (dx, dy) = (none + seq![2usize], none + seq![0usize]);
    let sizes = lengths(vx.ty.shape, seq![2usize]);
    let (rx, ry) = (vx.ty.shape.len(), vy.ty.shape.len());
    let n = none.len() as int;
    let left = n + left_of(rx, dx).len();
    let g = |k: int|
        two(
            BinaryOperation::Multiply,
            Element::F32,
            (vx.at)(c, woven(rx, dx, ix.take(n) + unflat(sizes, k), ix.subrange(n, left))),
            (vy.at)(c, woven(ry, dy, ix.take(n) + unflat(sizes, k), ix.skip(left))),
        );
    let h = |k: int| term(deep(vx, c, i, j, k), cell(vy, c, k, t));
    assert(dx =~= seq![2usize] && dy =~= seq![0usize]);
    assert(sizes =~= seq![inner]);
    lemma_last_of_three(i, j, 0);
    assert(left == 2);
    assert(ix.subrange(n, left) =~= seq![i, j] && ix.skip(left) =~= seq![t]);
    assert(volume(seq![inner]) == inner) by {
        reveal_with_fuel(volume, 2);
        assert(seq![inner].drop_last() =~= Seq::<u64>::empty());
    }
    assert forall|k: int| 0 <= k < inner implies #[trigger] g(k) == h(k) by {
        lemma_one_index(inner, k);
        assert(ix.take(n) + unflat(sizes, k) =~= seq![k]);
        lemma_last_of_three(i, j, k);
        lemma_down(k, t);
    }
    lemma_same_fold(Element::F32, g, h, inner as int);
    reveal(dot);
}

/// A line with each column of a square.
pub(crate) proof fn lemma_line_product(
    of: (HloMeaning, HloMeaning),
    to: Ty,
    size: (u64, u64),
    w: RunStart,
    at: (int, int, int),
)
    requires
        w.exact && to.element is F32,
        of.0(w).ty.shape == seq![size.0, size.1],
        of.1(w).ty.shape == seq![size.1, size.1],
    ensures
        cell(
            means::dot((Seq::empty(), Seq::empty()), (seq![1usize], seq![0usize]), of.0, of.1, to)(
                w,
            ),
            at.0,
            at.1,
            at.2,
        ) == folded(
            Fold::Add,
            Element::F32,
            |k: int| term(cell(of.0(w), at.0, at.1, k), cell(of.1(w), at.0, k, at.2)),
            size.1 as int,
        ),
{
    let (c, i, t) = at;
    let (vx, vy, inner) = (of.0(w), of.1(w), size.1);
    let ix = seq![i, t];
    let none = Seq::<usize>::empty();
    let (dx, dy) = (none + seq![1usize], none + seq![0usize]);
    let sizes = lengths(vx.ty.shape, seq![1usize]);
    let (rx, ry) = (vx.ty.shape.len(), vy.ty.shape.len());
    let n = none.len() as int;
    let left = n + left_of(rx, dx).len();
    let g = |k: int|
        two(
            BinaryOperation::Multiply,
            Element::F32,
            (vx.at)(c, woven(rx, dx, ix.take(n) + unflat(sizes, k), ix.subrange(n, left))),
            (vy.at)(c, woven(ry, dy, ix.take(n) + unflat(sizes, k), ix.skip(left))),
        );
    let h = |k: int| term(cell(vx, c, i, k), cell(vy, c, k, t));
    assert(dx =~= seq![1usize] && dy =~= seq![0usize]);
    lemma_length_of_line(size.0, inner);
    assert(sizes == seq![inner]);
    assert(left == 1) by {
        crate::proofs::norm::lemma_one_line_left(size.0, inner);
        assert(crate::builder::lengths_left(vx.ty.shape, dx).len() == 1);
    }
    assert(ix.subrange(n, left) =~= seq![i] && ix.skip(left) =~= seq![t]);
    assert forall|k: int| 0 <= k < inner implies #[trigger] g(k) == h(k) by {
        lemma_one_index(inner, k);
        assert(ix.take(n) + unflat(sizes, k) =~= seq![k]);
        lemma_along(inner, k, i);
        lemma_down(k, t);
    }
    lemma_same_fold(Element::F32, g, h, inner as int);
    reveal(dot);
}

/// A value of three dimensions made of one of two, by its first two or its outer two.
pub(crate) proof fn lemma_spread(x: HloMeaning, to: Ty, w: RunStart, at: (int, int, int, int))
    requires
        w.exact || !float_format(to.element),
    ensures
        deep(means::broadcast(seq![0usize, 1usize], x, to)(w), at.0, at.1, at.2, at.3) == cell(
            x(w),
            at.0,
            at.1,
            at.2,
        ),
        deep(means::broadcast(seq![0usize, 2usize], x, to)(w), at.0, at.1, at.2, at.3) == cell(
            x(w),
            at.0,
            at.1,
            at.3,
        ),
{
    let i = seq![at.1, at.2, at.3];
    assert(Seq::new(2, |d: int| i[seq![0usize, 1usize][d] as int]) =~= seq![at.1, at.2]);
    assert(Seq::new(2, |d: int| i[seq![0usize, 2usize][d] as int]) =~= seq![at.1, at.3]);
}

/// And one of two dimensions made of a line.
pub(crate) proof fn lemma_spread_line(x: HloMeaning, to: Ty, w: RunStart, at: (int, int, int))
    requires
        w.exact || !float_format(to.element),
    ensures
        cell(means::broadcast(seq![0usize], x, to)(w), at.0, at.1, at.2) == (x(w).at)(
            at.0,
            seq![at.1],
        ),
{
    let i = seq![at.1, at.2];
    assert(Seq::new(1, |d: int| i[seq![0usize][d] as int]) =~= seq![at.1]);
}

} // verus!
