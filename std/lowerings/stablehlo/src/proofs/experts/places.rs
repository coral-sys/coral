//! **Indices of values with three dimensions**: the place of one, and which of them a product or a
//! fold over some of the dimensions reads.
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::indices::lemma_two;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_split_digits};
use vstd::prelude::*;

verus! {

/// The place of `[i, j, k]` in an array of three dimensions, and back.
pub(crate) proof fn lemma_three(s: (u64, u64, u64), at: (int, int, int))
    requires
        0 <= at.0 < s.0,
        0 <= at.1 < s.1,
        0 <= at.2 < s.2,
    ensures
        flat(seq![s.0, s.1, s.2], seq![at.0, at.1, at.2]) == (at.0 * s.1 + at.1) * s.2 + at.2,
        unflat(seq![s.0, s.1, s.2], (at.0 * s.1 + at.1) * s.2 + at.2) == seq![at.0, at.1, at.2],
        0 <= (at.0 * s.1 + at.1) * s.2 + at.2 < volume(seq![s.0, s.1, s.2]),
{
    let (shape, i) = (seq![s.0, s.1, s.2], seq![at.0, at.1, at.2]);
    let q = at.0 * s.1 + at.1;
    assert(shape.drop_last() =~= seq![s.0, s.1]);
    assert(i.drop_last() =~= seq![at.0, at.1]);
    lemma_two(s.0, s.1, at.0, at.1);
    lemma_split_digits(q as nat, at.2 as nat, s.2 as nat);
    lemma_digits(q as nat, (s.0 * s.1) as nat, at.2 as nat, s.2 as nat);
    assert(unflat(shape, q * s.2 + at.2) =~= i);
}

/// Folding away the last of three dimensions.
pub(crate) proof fn lemma_last_of_three(a: int, b: int, k: int)
    ensures
        left_of(3, seq![2usize]) == seq![0int, 1int],
        woven(3, seq![2usize], seq![k], seq![a, b]) == seq![a, b, k],
{
    let dims = seq![2usize];
    reveal_with_fuel(left_of, 4);
    assert(dims[0] == 2usize);
    assert(dims.contains(2usize) && !dims.contains(0usize) && !dims.contains(1usize));
    assert(left_of(1, dims) =~= seq![0int]);
    let left = left_of(3, dims);
    assert(left =~= seq![0int, 1int]);
    assert(left[0] == 0int && left[1] == 1int && left.contains(0int) && left.contains(1int));
    assert(dims.index_of(2usize) == 0);
    assert(left.index_of(0int) == 0 && left.index_of(1int) == 1);
    assert(woven(3, dims, seq![k], seq![a, b]) =~= seq![a, b, k]);
}

/// Folding away the middle one.
pub(crate) proof fn lemma_middle_of_three(a: int, b: int, k: int)
    ensures
        left_of(3, seq![1usize]) == seq![0int, 2int],
        woven(3, seq![1usize], seq![k], seq![a, b]) == seq![a, k, b],
{
    let dims = seq![1usize];
    reveal_with_fuel(left_of, 4);
    assert(dims[0] == 1usize);
    assert(dims.contains(1usize) && !dims.contains(0usize) && !dims.contains(2usize));
    assert(left_of(1, dims) =~= seq![0int]);
    let left = left_of(3, dims);
    assert(left =~= seq![0int, 2int]);
    assert(left[0] == 0int && left[1] == 2int && left.contains(0int) && left.contains(2int));
    assert(dims.index_of(1usize) == 0);
    assert(left.index_of(0int) == 0 && left.index_of(2int) == 1);
    assert(woven(3, dims, seq![k], seq![a, b]) =~= seq![a, k, b]);
}

/// Folding away the last two.
pub(crate) proof fn lemma_last_two_of_three(a: int, j: int, k: int)
    ensures
        left_of(3, seq![1usize, 2usize]) == seq![0int],
        woven(3, seq![1usize, 2usize], seq![j, k], seq![a]) == seq![a, j, k],
{
    let dims = seq![1usize, 2usize];
    reveal_with_fuel(left_of, 4);
    assert(dims[0] == 1usize && dims[1] == 2usize);
    assert(dims.contains(1usize) && dims.contains(2usize) && !dims.contains(0usize));
    let left = left_of(3, dims);
    assert(left =~= seq![0int]);
    assert(left.len() == 1);
    assert(left[0] == 0int);
    assert(left.contains(0int));
    assert(dims.index_of(1usize) == 0 && dims.index_of(2usize) == 1);
    assert(left.index_of(0int) == 0);
    assert(woven(3, dims, seq![j, k], seq![a]) =~= seq![a, j, k]);
}

/// Folding away the first and the last.
pub(crate) proof fn lemma_outer_two_of_three(b: int, j: int, k: int)
    ensures
        left_of(3, seq![0usize, 2usize]) == seq![1int],
        woven(3, seq![0usize, 2usize], seq![j, k], seq![b]) == seq![j, b, k],
{
    let dims = seq![0usize, 2usize];
    reveal_with_fuel(left_of, 4);
    assert(dims[0] == 0usize && dims[1] == 2usize);
    assert(dims.contains(0usize) && dims.contains(2usize) && !dims.contains(1usize));
    let left = left_of(3, dims);
    assert(left =~= seq![1int]);
    assert(left.len() == 1);
    assert(left[0] == 1int);
    assert(left.contains(1int));
    assert(dims.index_of(0usize) == 0 && dims.index_of(2usize) == 1);
    assert(left.index_of(1int) == 0);
    assert(woven(3, dims, seq![j, k], seq![b]) =~= seq![j, b, k]);
}

} // verus!
