//! **Which numbers each fold of the attention over blocks reads** (`emit/blocks.rs`): its three
//! reductions along one dimension, and its two products of one group's rows with that group's kept
//! rows. A place of a result has the group first; what is folded away is one dimension each time.
#[cfg(verus_keep_ghost)]
use crate::builder::lengths_left;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_small_mod;
use vstd::prelude::*;

verus! {

/// One length is its own volume, and one index counts itself.
pub(crate) proof fn lemma_one_length(n: u64, k: int)
    requires
        0 <= k < n,
    ensures
        volume(seq![n]) == n,
        unflat(seq![n], k) == seq![k],
{
    reveal_with_fuel(volume, 2);
    reveal_with_fuel(unflat, 2);
    assert(seq![n].drop_last() =~= Seq::<u64>::empty());
    lemma_small_mod(k as nat, n as nat);
    assert(unflat(seq![n], k) =~= seq![k]);
}

/// The same of no index at all.
pub(crate) proof fn lemma_volume_of_one(n: u64)
    ensures
        volume(seq![n]) == n,
{
    reveal_with_fuel(volume, 2);
    assert(seq![n].drop_last() =~= Seq::<u64>::empty());
}

/// What is left of three dimensions without the middle one, and without the last.
proof fn lemma_left_of_three()
    ensures
        left_of(3, seq![1usize]) == seq![0int, 2],
        left_of(3, seq![2usize]) == seq![0int, 1],
{
    let (mid, last) = (seq![1usize], seq![2usize]);
    reveal_with_fuel(left_of, 4);
    assert(mid[0] == 1usize && last[0] == 2usize);
    assert(mid.contains(1usize) && !mid.contains(0usize) && !mid.contains(2usize));
    assert(last.contains(2usize) && !last.contains(0usize) && !last.contains(1usize));
    assert(left_of(3, mid) =~= seq![0int, 2]);
    assert(left_of(3, last) =~= seq![0int, 1]);
}

/// And of four without the last.
proof fn lemma_left_of_four()
    ensures
        left_of(4, seq![3usize]) == seq![0int, 1, 2],
{
    let last = seq![3usize];
    reveal_with_fuel(left_of, 5);
    assert(last[0] == 3usize);
    assert(last.contains(3usize) && !last.contains(0usize) && !last.contains(1usize)
        && !last.contains(2usize));
    assert(left_of(4, last) =~= seq![0int, 1, 2]);
}

/// Where a thing stands in a list that has it once.
proof fn lemma_stands_at<A>(s: Seq<A>, j: int)
    requires
        0 <= j < s.len(),
        forall|i: int| 0 <= i < s.len() && i != j ==> s[i] != s[j],
    ensures
        s.contains(s[j]) && s.index_of(s[j]) == j,
{
    assert(s.contains(s[j]));
    let at = s.index_of(s[j]);
    assert(0 <= at < s.len() && s[at] == s[j]);
}

/// The index with `k` in the middle of three.
proof fn lemma_middle_of_three(m: int, k: int, x: int)
    ensures
        woven(3, seq![1usize], seq![k], seq![m, x]) == seq![m, k, x],
{
    let (dims, left) = (seq![1usize], seq![0int, 2]);
    lemma_left_of_three();
    lemma_stands_at(dims, 0);
    lemma_stands_at(left, 0);
    lemma_stands_at(left, 1);
    assert(!dims.contains(0usize) && !dims.contains(2usize));
    assert(woven(3, dims, seq![k], seq![m, x]) =~= seq![m, k, x]);
}

/// With `k` behind two.
proof fn lemma_last_of_three(m: int, b: int, k: int)
    ensures
        woven(3, seq![2usize], seq![k], seq![m, b]) == seq![m, b, k],
{
    let (dims, left) = (seq![2usize], seq![0int, 1]);
    lemma_left_of_three();
    lemma_stands_at(dims, 0);
    lemma_stands_at(left, 0);
    lemma_stands_at(left, 1);
    assert(!dims.contains(0usize) && !dims.contains(1usize));
    assert(woven(3, dims, seq![k], seq![m, b]) =~= seq![m, b, k]);
}

/// With `k` behind three.
proof fn lemma_last_of_four(m: int, b: int, h: int, k: int)
    ensures
        woven(4, seq![3usize], seq![k], seq![m, b, h]) == seq![m, b, h, k],
{
    let (dims, left) = (seq![3usize], seq![0int, 1, 2]);
    lemma_left_of_four();
    lemma_stands_at(dims, 0);
    lemma_stands_at(left, 0);
    lemma_stands_at(left, 1);
    lemma_stands_at(left, 2);
    assert(!dims.contains(0usize) && !dims.contains(1usize) && !dims.contains(2usize));
    assert(woven(4, dims, seq![k], seq![m, b, h]) =~= seq![m, b, h, k]);
}

/// Folds of the same numbers are the same.
pub(crate) proof fn lemma_same_fold(
    f: Fold,
    e: Element,
    g: spec_fn(int) -> HloNum,
    h: spec_fn(int) -> HloNum,
    n: int,
)
    requires
        forall|k: int| 0 <= k < n ==> #[trigger] g(k) == h(k),
    ensures
        folded(f, e, g, n) == folded(f, e, h, n),
    decreases n,
{
    if n > 1 {
        lemma_same_fold(f, e, g, h, n - 1);
        assert(g(n - 1) == h(n - 1));
    } else if n == 1 {
        assert(g(0) == h(0));
    }
}

/// **A fold along the middle of three dimensions.**
pub(crate) proof fn lemma_fold_middle(
    f: Fold,
    (w, c): (RunStart, int),
    v: HloValue,
    to: Ty,
    (m, x): (int, int),
)
    requires
        v.ty.shape.len() == 3,
        w.exact || !float_format(to.element),
    ensures
        (reduce(w, f, seq![1usize], v, to).at)(c, seq![m, x]) == folded(
            f,
            to.element,
            |k: int| (v.at)(c, seq![m, k, x]),
            v.ty.shape[1] as int,
        ),
{
    let (dims, n) = (seq![1usize], v.ty.shape[1]);
    let sizes = lengths(v.ty.shape, dims);
    assert(sizes =~= seq![n]);
    lemma_volume_of_one(n);
    let g = |k: int| (v.at)(c, woven(v.ty.shape.len(), dims, unflat(sizes, k), seq![m, x]));
    let h = |k: int| (v.at)(c, seq![m, k, x]);
    assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == h(k) by {
        lemma_one_length(n, k);
        lemma_middle_of_three(m, k, x);
    }
    lemma_same_fold(f, to.element, g, h, n as int);
    reveal(reduce);
}

/// **A fold along the last of three.**
pub(crate) proof fn lemma_fold_last_of_three(
    f: Fold,
    (w, c): (RunStart, int),
    v: HloValue,
    to: Ty,
    (m, b): (int, int),
)
    requires
        v.ty.shape.len() == 3,
        w.exact || !float_format(to.element),
    ensures
        (reduce(w, f, seq![2usize], v, to).at)(c, seq![m, b]) == folded(
            f,
            to.element,
            |k: int| (v.at)(c, seq![m, b, k]),
            v.ty.shape[2] as int,
        ),
{
    let (dims, n) = (seq![2usize], v.ty.shape[2]);
    let sizes = lengths(v.ty.shape, dims);
    assert(sizes =~= seq![n]);
    lemma_volume_of_one(n);
    let g = |k: int| (v.at)(c, woven(v.ty.shape.len(), dims, unflat(sizes, k), seq![m, b]));
    let h = |k: int| (v.at)(c, seq![m, b, k]);
    assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == h(k) by {
        lemma_one_length(n, k);
        lemma_last_of_three(m, b, k);
    }
    lemma_same_fold(f, to.element, g, h, n as int);
    reveal(reduce);
}

/// **A fold along the last of four.**
pub(crate) proof fn lemma_fold_last_of_four(
    f: Fold,
    (w, c): (RunStart, int),
    v: HloValue,
    to: Ty,
    (m, b, h): (int, int, int),
)
    requires
        v.ty.shape.len() == 4,
        w.exact || !float_format(to.element),
    ensures
        (reduce(w, f, seq![3usize], v, to).at)(c, seq![m, b, h]) == folded(
            f,
            to.element,
            |k: int| (v.at)(c, seq![m, b, h, k]),
            v.ty.shape[3] as int,
        ),
{
    let (dims, n) = (seq![3usize], v.ty.shape[3]);
    let sizes = lengths(v.ty.shape, dims);
    assert(sizes =~= seq![n]);
    lemma_volume_of_one(n);
    let g = |k: int| (v.at)(c, woven(v.ty.shape.len(), dims, unflat(sizes, k), seq![m, b, h]));
    let own = |k: int| (v.at)(c, seq![m, b, h, k]);
    assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == own(k) by {
        lemma_one_length(n, k);
        lemma_last_of_four(m, b, h, k);
    }
    lemma_same_fold(f, to.element, g, own, n as int);
    reveal(reduce);
}

// ---------------------------------------------------------------- The two products
/// What is left of four dimensions without the first and the last.
proof fn lemma_left_of_the_rows()
    ensures
        left_of(4, seq![0usize, 3]) == seq![1int, 2],
{
    let used = seq![0usize, 3];
    reveal_with_fuel(left_of, 5);
    assert(used[0] == 0usize && used[1] == 3usize);
    assert(used.contains(0usize) && used.contains(3usize) && !used.contains(1usize)
        && !used.contains(2usize));
    assert(left_of(4, used) =~= seq![1int, 2]);
}

/// Of three without the first and one more.
proof fn lemma_left_of_the_keys()
    ensures
        left_of(3, seq![0usize, 2]) == seq![1int],
        left_of(3, seq![0usize, 1]) == seq![2int],
{
    let (a, b) = (seq![0usize, 2], seq![0usize, 1]);
    reveal_with_fuel(left_of, 4);
    assert(a[0] == 0usize && a[1] == 2usize && b[0] == 0usize && b[1] == 1usize);
    assert(a.contains(0usize) && a.contains(2usize) && !a.contains(1usize));
    assert(b.contains(0usize) && b.contains(1usize) && !b.contains(2usize));
    assert(left_of(3, a) =~= seq![1int]);
    assert(left_of(3, b) =~= seq![2int]);
}

/// A row's number `x`, for the group and the two dimensions between.
proof fn lemma_of_the_rows(m: int, b: int, h: int, x: int)
    ensures
        woven(4, seq![0usize, 3], seq![m, x], seq![b, h]) == seq![m, b, h, x],
{
    let (dims, left) = (seq![0usize, 3], seq![1int, 2]);
    lemma_left_of_the_rows();
    lemma_stands_at(dims, 0);
    lemma_stands_at(dims, 1);
    lemma_stands_at(left, 0);
    lemma_stands_at(left, 1);
    assert(!dims.contains(1usize) && !dims.contains(2usize));
    assert(woven(4, dims, seq![m, x], seq![b, h]) =~= seq![m, b, h, x]);
}

/// A kept row's number: folded along its width, and along the places.
pub(crate) proof fn lemma_of_the_keys(m: int, k: int, x: int)
    ensures
        woven(3, seq![0usize, 2], seq![m, x], seq![k]) == seq![m, k, x],
        woven(3, seq![0usize, 1], seq![m, k], seq![x]) == seq![m, k, x],
{
    let (a, b) = (seq![0usize, 2], seq![0usize, 1]);
    lemma_left_of_the_keys();
    lemma_stands_at(a, 0);
    lemma_stands_at(a, 1);
    lemma_stands_at(b, 0);
    lemma_stands_at(b, 1);
    lemma_stands_at(seq![1int], 0);
    lemma_stands_at(seq![2int], 0);
    assert(!a.contains(1usize) && !b.contains(2usize));
    assert(woven(3, a, seq![m, x], seq![k]) =~= seq![m, k, x]);
    assert(woven(3, b, seq![m, k], seq![x]) =~= seq![m, k, x]);
}

/// **The scores**: number `[m, b, h, k]` of the product of `[M, B, h, width]` and `[M, K, width]`
/// is the sum over the width of the row's numbers times those of place `k`, in one group.
pub(crate) proof fn lemma_scores_at(
    (w, c): (RunStart, int),
    (x, y): (HloValue, HloValue),
    to: Ty,
    (m, b, h, k): (int, int, int, int),
)
    requires
        w.exact || !float_format(to.element),
        x.ty.shape.len() == 4 && y.ty.shape.len() == 3,
    ensures
        (dot(w, (seq![0usize], seq![0usize]), (seq![3usize], seq![2usize]), x, y, to).at)(
            c,
            seq![m, b, h, k],
        ) == folded(
            Fold::Add,
            to.element,
            |e: int|
                two(
                    BinaryOperation::Multiply,
                    to.element,
                    (x.at)(c, seq![m, b, h, e]),
                    (y.at)(c, seq![m, k, e]),
                ),
            x.ty.shape[3] as int,
        ),
{
    let i = seq![m, b, h, k];
    let (dx, dy) = (seq![0usize] + seq![3usize], seq![0usize] + seq![2usize]);
    let (n, sizes) = (x.ty.shape[3], lengths(x.ty.shape, seq![3usize]));
    assert(dx =~= seq![0usize, 3] && dy =~= seq![0usize, 2] && sizes =~= seq![n]);
    lemma_left_of_the_rows();
    lemma_volume_of_one(n);
    assert(i.take(1) =~= seq![m] && i.subrange(1, 3) =~= seq![b, h] && i.skip(3) =~= seq![k]);
    let g = |e: int|
        two(
            BinaryOperation::Multiply,
            to.element,
            (x.at)(c, woven(4, dx, i.take(1) + unflat(sizes, e), i.subrange(1, 3))),
            (y.at)(c, woven(3, dy, i.take(1) + unflat(sizes, e), i.skip(3))),
        );
    let own = |e: int|
        two(
            BinaryOperation::Multiply,
            to.element,
            (x.at)(c, seq![m, b, h, e]),
            (y.at)(c, seq![m, k, e]),
        );
    assert forall|e: int| 0 <= e < n implies #[trigger] g(e) == own(e) by {
        lemma_one_length(n, e);
        assert(seq![m] + seq![e] =~= seq![m, e]);
        lemma_of_the_rows(m, b, h, e);
        lemma_of_the_keys(m, k, e);
    }
    lemma_same_fold(Fold::Add, to.element, g, own, n as int);
    reveal(dot);
}

/// **What is added to a row's sum**: number `[m, b, h, e]` of the product of the weights
/// `[M, B, h, K]` and `[M, K, width]` is the sum over the places of the weight times the place's
/// number `e`.
pub(crate) proof fn lemma_added_at(
    (w, c): (RunStart, int),
    (x, y): (HloValue, HloValue),
    to: Ty,
    (m, b, h, e): (int, int, int, int),
)
    requires
        w.exact || !float_format(to.element),
        x.ty.shape.len() == 4 && y.ty.shape.len() == 3,
    ensures
        (dot(w, (seq![0usize], seq![0usize]), (seq![3usize], seq![1usize]), x, y, to).at)(
            c,
            seq![m, b, h, e],
        ) == folded(
            Fold::Add,
            to.element,
            |k: int|
                two(
                    BinaryOperation::Multiply,
                    to.element,
                    (x.at)(c, seq![m, b, h, k]),
                    (y.at)(c, seq![m, k, e]),
                ),
            x.ty.shape[3] as int,
        ),
{
    let i = seq![m, b, h, e];
    let (dx, dy) = (seq![0usize] + seq![3usize], seq![0usize] + seq![1usize]);
    let (n, sizes) = (x.ty.shape[3], lengths(x.ty.shape, seq![3usize]));
    assert(dx =~= seq![0usize, 3] && dy =~= seq![0usize, 1] && sizes =~= seq![n]);
    lemma_left_of_the_rows();
    lemma_volume_of_one(n);
    assert(i.take(1) =~= seq![m] && i.subrange(1, 3) =~= seq![b, h] && i.skip(3) =~= seq![e]);
    let g = |k: int|
        two(
            BinaryOperation::Multiply,
            to.element,
            (x.at)(c, woven(4, dx, i.take(1) + unflat(sizes, k), i.subrange(1, 3))),
            (y.at)(c, woven(3, dy, i.take(1) + unflat(sizes, k), i.skip(3))),
        );
    let own = |k: int|
        two(
            BinaryOperation::Multiply,
            to.element,
            (x.at)(c, seq![m, b, h, k]),
            (y.at)(c, seq![m, k, e]),
        );
    assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == own(k) by {
        lemma_one_length(n, k);
        assert(seq![m] + seq![k] =~= seq![m, k]);
        lemma_of_the_rows(m, b, h, k);
        lemma_of_the_keys(m, k, e);
    }
    lemma_same_fold(Fold::Add, to.element, g, own, n as int);
    reveal(dot);
}

// ---------------------------------------------------------------- What stays of the lengths
/// The lengths of what the three folds leave.
pub(crate) proof fn lemma_lengths_folded(a: u64, b: u64, c: u64, d: u64)
    ensures
        lengths_left(seq![a, b, c], seq![1usize]) == seq![a, c],
        lengths_left(seq![a, b, c], seq![2usize]) == seq![a, b],
        lengths_left(seq![a, b, c, d], seq![3usize]) == seq![a, b, c],
{
    lemma_left_of_three();
    lemma_left_of_four();
    assert(lengths_left(seq![a, b, c], seq![1usize]) =~= seq![a, c]);
    assert(lengths_left(seq![a, b, c], seq![2usize]) =~= seq![a, b]);
    assert(lengths_left(seq![a, b, c, d], seq![3usize]) =~= seq![a, b, c]);
}

/// The lengths of the two products, as the builder puts them together.
pub(crate) proof fn lemma_lengths_multiplied(m: u64, b: u64, h: u64, k: u64, e: u64)
    ensures
        lengths(seq![m, b, h, e], seq![0usize]) + lengths_left(
            seq![m, b, h, e],
            seq![0usize] + seq![3usize],
        ) + lengths_left(seq![m, k, e], seq![0usize] + seq![2usize]) == seq![m, b, h, k],
        lengths(seq![m, b, h, k], seq![0usize]) + lengths_left(
            seq![m, b, h, k],
            seq![0usize] + seq![3usize],
        ) + lengths_left(seq![m, k, e], seq![0usize] + seq![1usize]) == seq![m, b, h, e],
{
    lemma_left_of_the_rows();
    lemma_left_of_the_keys();
    assert(seq![0usize] + seq![3usize] =~= seq![0usize, 3]);
    assert(seq![0usize] + seq![2usize] =~= seq![0usize, 2]);
    assert(seq![0usize] + seq![1usize] =~= seq![0usize, 1]);
    assert(lengths(seq![m, b, h, e], seq![0usize]) + lengths_left(seq![m, b, h, e], seq![0usize, 3])
        + lengths_left(seq![m, k, e], seq![0usize, 2]) =~= seq![m, b, h, k]);
    assert(lengths(seq![m, b, h, k], seq![0usize]) + lengths_left(seq![m, b, h, k], seq![0usize, 3])
        + lengths_left(seq![m, k, e], seq![0usize, 1]) =~= seq![m, b, h, e]);
}

/// One dimension, as the text gives it to the builder and as it stands in these words.
pub(crate) proof fn lemma_one_dimension()
    ensures
        [0usize]@ == seq![0usize] && [1usize]@ == seq![1usize],
        [2usize]@ == seq![2usize] && [3usize]@ == seq![3usize],
{
    assert([0usize]@ =~= seq![0usize] && [1usize]@ =~= seq![1usize]);
    assert([2usize]@ =~= seq![2usize] && [3usize]@ =~= seq![3usize]);
}

} // verus!
