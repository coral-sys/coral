//! **Two stretches of a buffer share no byte** (`lemma_stretches_apart`): an element of the one
//! has no byte that an element of the other has. So a program that gives one stretch of a store
//! leaves the others as they were.
#[cfg(verus_keep_ghost)]
use super::buffer::*;
#[cfg(verus_keep_ghost)]
use super::even::*;
#[cfg(verus_keep_ghost)]
use super::cell::*;
#[cfg(verus_keep_ghost)]
use super::part::*;
#[cfg(verus_keep_ghost)]
use super::places::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{inside, width};
use vstd::prelude::*;

verus! {

/// Byte `at` of the element at place `y` of chip `c` stands, in its block, where stretch `k` does.
proof fn lemma_in_its_stretch(b: BufferLayout, k: int, (c, y, at): (int, Seq<int>, int))
    requires
        all_fit(b) && 0 <= k < b.stretches@.len(),
        0 <= c < CHIPS && inside(shape_in(b, k), y),
        0 <= at < width(b.stretches@[k].element),
    ensures
        begins(b, k) <= (byte_of(b, k, c, y) + at) % block_bytes(b) < begins(b, k + 1),
{
    let l = b.stretches@[k];
    let (w, n) = (wide(l), cell_at(l, c, y));
    lemma_shape_in(b, k);
    lemma_each(b, k);
    lemma_width(l.element);
    lemma_back(l, c, y);
    lemma_cell_in(b, k, n, 0);
    lemma_cell_in(b, k, n, at);
    lemma_byte_in(b, k, w * n + at);
    reveal(byte_of);
}

/// **One byte is of one stretch.**
pub proof fn lemma_stretches_apart(
    b: BufferLayout,
    k: int,
    d: (int, Seq<int>, int),
    m: int,
    e: (int, Seq<int>, int),
)
    requires
        all_fit(b) && 0 <= k < b.stretches@.len() && 0 <= m < b.stretches@.len(),
        0 <= d.0 < CHIPS && inside(shape_in(b, k), d.1),
        0 <= d.2 < width(b.stretches@[k].element),
        0 <= e.0 < CHIPS && inside(shape_in(b, m), e.1),
        0 <= e.2 < width(b.stretches@[m].element),
        byte_of(b, k, d.0, d.1) + d.2 == byte_of(b, m, e.0, e.1) + e.2,
    ensures
        k == m,
{
    lemma_in_its_stretch(b, k, d);
    lemma_in_its_stretch(b, m, e);
    if k < m {
        lemma_begins(b, k, m);
    } else if m < k {
        lemma_begins(b, m, k);
    }
}

} // verus!
