//! **Where a buffer lies on a chip as on the one device, each byte has one place in both**
//! (`lemma_same_place`): what is byte `o` of the chip's array is byte `o` of the buffer. It is
//! read off the meaning alone: of every content the chip has all bytes as they are.
#[cfg(verus_keep_ghost)]
use super::across::lemma_across;
#[cfg(verus_keep_ghost)]
use super::buffer::lemma_as_long;
#[cfg(verus_keep_ghost)]
use super::each_byte::lemma_each_byte;
#[cfg(verus_keep_ghost)]
use super::even::*;
#[cfg(verus_keep_ghost)]
use super::target::lemma_part_len;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{flat, inside, width};
use vstd::prelude::*;

verus! {

/// A buffer whose layout fits has a stretch and a byte.
pub proof fn lemma_some_bytes(b: BufferLayout)
    requires
        all_fit(b),
    ensures
        0 < b.stretches@.len() && 0 < all_bytes(b),
{
    lemma_as_long(b, all_bytes(b));
}

/// **Byte `o` of the buffer is byte `r.1` of the element at place `r.0`**, in the chip's array and
/// in the buffer.
pub proof fn lemma_same_place(b: BufferLayout, c: int, o: int) -> (r: (Seq<int>, int))
    requires
        all_fit(b) && 0 <= c < CHIPS,
        forall|w: Seq<u8>| w.len() == all_bytes(b) ==> #[trigger] part_in(b, 0, c, w) == w,
        0 <= o < all_bytes(b),
    ensures
        inside(shape_in(b, 0), r.0) && 0 <= r.1 < width(b.stretches@[0].element),
        width(b.stretches@[0].element) * flat(shape_in(b, 0), r.0) + r.1 == o,
        byte_of(b, 0, c, r.0) + r.1 == o,
{
    // A content that has 1 at this byte alone: where the chip has it, there it lies.
    let w = Seq::new(
        all_bytes(b) as nat,
        |i: int|
            if i == o {
                1u8
            } else {
                0u8
            },
    );
    lemma_some_bytes(b);
    lemma_part_len(b, 0, c, w);
    assert(part_in(b, 0, c, w) == w);
    let (y, at) = lemma_each_byte(b, 0, o);
    lemma_across(b, 0, c, y, at, w);
    assert(w[o] == 1u8);
    assert(w[byte_of(b, 0, c, y) + at] == 1u8);
    (y, at)
}

} // verus!
