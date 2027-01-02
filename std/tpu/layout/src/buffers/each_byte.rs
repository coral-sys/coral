//! **Each byte of a chip's array is one byte of one element** (`lemma_each_byte`). So two arrays
//! that have the same bytes in every element are one.
#[cfg(verus_keep_ghost)]
use super::even::*;
#[cfg(verus_keep_ghost)]
use super::part::lemma_shape_some;
#[cfg(verus_keep_ghost)]
use super::places::*;
#[cfg(verus_keep_ghost)]
use super::target::{lemma_part_len, lemma_shape};
#[cfg(verus_keep_ghost)]
use super::products::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{flat, inside, unflat, volume, width};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod;
use vstd::prelude::*;

verus! {

/// **Byte `o` of a chip's array of stretch `k` is byte `r.1` of the element at place `r.0`.**
pub proof fn lemma_each_byte(b: BufferLayout, k: int, o: int) -> (r: (Seq<int>, int))
    requires
        all_fit(b) && 0 <= k < b.stretches@.len(),
        0 <= o < array_bytes(b.stretches@[k]),
    ensures
        inside(shape_in(b, k), r.0) && 0 <= r.1 < width(b.stretches@[k].element),
        width(b.stretches@[k].element) * flat(shape_in(b, k), r.0) + r.1 == o,
{
    let (l, s) = (b.stretches@[k], shape_in(b, k));
    let n = width(l.element) as int;
    lemma_part_len(b, k, 0, Seq::empty());
    lemma_shape_some(l);
    lemma_shape(l);
    lemma_shape_in(b, k);
    lemma_width(l.element);
    lemma_fundamental_div_mod(o, n);
    let (q, at) = (o / n, o % n);
    assert(0 <= at < n && o == n * q + at);
    lemma_digit_below(q, volume(s), at, n);
    lemma_unflat(s, q);
    (unflat(s, q), at)
}

/// **By numbers**: of an array of 2 rows of 4 numbers of two bytes, as in
/// `across::cut_by_rows`, byte 13 is byte 1 of one element, and no byte 16 is asked of it.
pub proof fn example_byte_13(b: BufferLayout) -> (r: (Seq<int>, int))
    requires
        super::across::cut_by_rows(b),
    ensures
        inside(shape_in(b, 0), r.0) && r.1 == 1 && flat(shape_in(b, 0), r.0) == 6,
{
    super::across::lemma_rows(b, 0, 1, 2);
    lemma_shape(b.stretches@[0]);
    lemma_shape_in(b, 0);
    assert(volume(shape(b.stretches@[0])) == 8) by {
        reveal_with_fuel(volume, 3);
        let s = seq![2u64, 4];
        assert(s.drop_last() =~= seq![2u64]);
        assert(s.drop_last().drop_last() =~= Seq::<u64>::empty());
    }
    lemma_each_byte(b, 0, 13)
}

} // verus!
