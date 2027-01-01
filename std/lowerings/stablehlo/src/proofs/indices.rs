//! **Indices of values with two dimensions**, and folds: what every operator with several places an
//! item needs. An item's row of `places * width` numbers is `places` lines of `width` in the array
//! that an operator computes on.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Fold, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::rows::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits, lemma_split_digits};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_empty, lemma_sum_range_last, sum_range};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_small_mod,
    mul::{lemma_mul_is_associative, lemma_mul_is_distributive_add_other_way},
};
use vstd::prelude::*;

verus! {

/// The place of `[i, e]` among `rows` of `length`, and back.
pub proof fn lemma_two(rows: u64, length: u64, i: int, e: int)
    requires
        0 <= i < rows,
        0 <= e < length,
    ensures
        flat(seq![rows, length], seq![i, e]) == i * length + e,
        unflat(seq![rows, length], i * length + e) == seq![i, e],
        volume(seq![rows, length]) == rows * length,
        0 <= i * length + e < rows * length,
{
    let s = seq![rows, length];
    reveal_with_fuel(flat, 3);
    reveal_with_fuel(unflat, 3);
    reveal_with_fuel(volume, 3);
    assert(s.drop_last() =~= seq![rows]);
    assert(seq![rows].drop_last() =~= Seq::<u64>::empty());
    assert(seq![i, e].drop_last() =~= seq![i]);
    assert(seq![i].drop_last() =~= Seq::<int>::empty());
    lemma_split_digits(i as nat, e as nat, length as nat);
    lemma_digits(i as nat, rows as nat, e as nat, length as nat);
    lemma_small_mod(i as nat, rows as nat);
    assert(unflat(s, i * length + e) =~= seq![i, e]);
}

/// Element `q` of place `p` of item `i` is element `[i * places + p, q]` of the lines.
pub proof fn lemma_line_place(rows: u64, places: u64, width: u64, i: int, p: int, q: int)
    requires
        0 <= i < rows,
        0 <= p < places,
        0 <= q < width,
        rows * places <= u64::MAX,
        places * width <= u64::MAX,
    ensures
        0 <= i * places + p < rows * places,
        0 <= p * width + q < places * width,
        flat(seq![rows, (places * width) as u64], seq![i, p * width + q]) == flat(
            seq![(rows * places) as u64, width],
            seq![i * places + p, q],
        ),
        unflat(
            seq![rows, (places * width) as u64],
            flat(seq![(rows * places) as u64, width], seq![i * places + p, q]),
        ) == seq![i, p * width + q],
        unflat(
            seq![(rows * places) as u64, width],
            flat(seq![rows, (places * width) as u64], seq![i, p * width + q]),
        ) == seq![i * places + p, q],
{
    lemma_digits(p as nat, places as nat, q as nat, width as nat);
    lemma_digits(i as nat, rows as nat, p as nat, places as nat);
    lemma_two(rows, (places * width) as u64, i, p * width + q);
    lemma_two((rows * places) as u64, width, i * places + p, q);
    lemma_mul_is_associative(i, places as int, width as int);
    lemma_mul_is_distributive_add_other_way(width as int, i * places, p);
}

/// The place and the element in it of an item's element `e`.
pub proof fn lemma_split_row(places: u64, width: u64, e: int)
    requires
        0 <= e < places * width,
    ensures
        width > 0,
        0 <= (e / width as int) < places,
        0 <= (e % width as int) < width,
        e == (e / width as int) * width + e % width as int,
{
    lemma_index_digits(e as nat, places as nat, width as nat);
}

/// Folding away dimension 1 of two reads along the line.
pub proof fn lemma_along(width: u64, k: int, a: int)
    requires
        0 <= k < width,
    ensures
        woven(2, seq![1usize], unflat(seq![width], k), seq![a]) == seq![a, k],
{
    let dims = seq![1usize];
    reveal_with_fuel(left_of, 3);
    reveal_with_fuel(unflat, 2);
    assert(seq![width].drop_last() =~= Seq::<u64>::empty());
    assert(dims[0] == 1usize);
    assert(dims.contains(1usize) && !dims.contains(0usize));
    let left = left_of(2, dims);
    assert(left_of(0, dims) =~= Seq::<int>::empty());
    assert(left_of(1, dims) =~= seq![0int]);
    assert(left == left_of(1, dims));
    assert(left[0] == 0int && left.contains(0int));
    assert(dims.index_of(1usize) == 0);
    assert(left.index_of(0int) == 0);
    assert(unflat(seq![width], k) =~= seq![k]) by {
        lemma_small_mod(k as nat, width as nat);
    }
    assert(woven(2, dims, seq![k], seq![a]) =~= seq![a, k]);
}

/// The lengths of dimension 1 of two.
pub proof fn lemma_length_of_line(rows: u64, width: u64)
    ensures
        lengths(seq![rows, width], seq![1usize]) == seq![width],
        volume(seq![width]) == width,
{
    reveal_with_fuel(volume, 2);
    assert(lengths(seq![rows, width], seq![1usize]) =~= seq![width]);
    assert(seq![width].drop_last() =~= Seq::<u64>::empty());
}

/// **A fold of known numbers by addition is their sum.**
pub proof fn lemma_folded_sum(
    e: Element,
    g: spec_fn(int) -> HloNum,
    f: spec_fn(int) -> real,
    n: int,
)
    requires
        float_format(e),
        0 <= n,
        forall|k: int| 0 <= k < n ==> #[trigger] g(k) == HloNum::Real(f(k)),
    ensures
        folded(Fold::Add, e, g, n) == HloNum::Real(sum_range(f, 0, n)),
    decreases n,
{
    reveal(neutral);
    reveal(two);
    reveal(two_reals);
    if n == 0 {
        lemma_sum_range_empty(f, 0, 0);
    } else {
        lemma_sum_range_last(f, 0, n);
        assert(g(n - 1) == HloNum::Real(f(n - 1)));
        if n == 1 {
            lemma_sum_range_empty(f, 0, 0);
        } else {
            lemma_folded_sum(e, g, f, n - 1);
        }
    }
}

} // verus!
