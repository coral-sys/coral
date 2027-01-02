//! **From the chips to a whole buffer** (`lemma_some_whole`): arrays that say the same wherever
//! two chips have one cell are the parts of some whole buffer. It serves for bytes that the chips
//! hold and no program wrote: one value of the one device's buffer explains all of them.
#[cfg(verus_keep_ghost)]
use super::across::*;
#[cfg(verus_keep_ghost)]
use super::buffer::*;
#[cfg(verus_keep_ghost)]
use super::even::*;
#[cfg(verus_keep_ghost)]
use super::cell::*;
#[cfg(verus_keep_ghost)]
use super::length::lemma_no_less_than_none;
#[cfg(verus_keep_ghost)]
use super::part::*;
#[cfg(verus_keep_ghost)]
use super::places::*;
#[cfg(verus_keep_ghost)]
use super::target::lemma_part_len;
#[cfg(verus_keep_ghost)]
use super::products::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{flat, inside, unflat, width, Element};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;
use vstd::prelude::*;

verus! {

/// Byte `at` of the element at place `y` of a chip's array `x` of stretch `k`.
#[verifier::opaque]
pub open spec fn byte_there(b: BufferLayout, k: int, x: Seq<u8>, y: Seq<int>, at: int) -> u8 {
    x[width(b.stretches@[k].element) * flat(shape_in(b, k), y) + at]
}

/// **Wherever two chips have one cell, they have the same bytes there.** It is asked of one place
/// on both chips, for a cell stands at one place on every chip that has it (`lemma_back`).
/// `arrays[k].chips[c]` is chip `c`'s of stretch `k`.
#[verifier::opaque]
pub open spec fn copies_alike(b: BufferLayout, arrays: Seq<StretchArrays>) -> bool {
    forall|k: int, c: int, d: int, y: Seq<int>, at: int|
        0 <= k < b.stretches@.len() && 0 <= c < CHIPS && 0 <= d < CHIPS && inside(shape_in(b, k), y)
            && 0 <= at < width(b.stretches@[k].element) && byte_of(b, k, c, y) == byte_of(
            b,
            k,
            d,
            y,
        ) ==> #[trigger] byte_there(b, k, arrays[k].chips[c].bytes, y, at) == #[trigger] byte_there(
            b,
            k,
            arrays[k].chips[d].bytes,
            y,
            at,
        )
}

/// There is an array for each stretch and chip, each as long as its layout says.
#[verifier::opaque]
pub open spec fn as_long_as_parts(b: BufferLayout, arrays: Seq<StretchArrays>) -> bool {
    &&& arrays.len() == b.stretches@.len()
    &&& forall|k: int| 0 <= k < arrays.len() ==> (#[trigger] arrays[k]).chips.len() == CHIPS
    &&& forall|k: int, c: int|
        0 <= k < arrays.len() && 0 <= c < CHIPS ==> (#[trigger] arrays[k].chips[c]).bytes.len()
            == array_bytes(b.stretches@[k])
}

/// What the chips have for byte `n` of the buffer: the byte of the first chip that has it.
spec fn from_chips(b: BufferLayout, arrays: Seq<StretchArrays>, n: int) -> u8 {
    let (k, m) = (stretch_of(b, n), place_in_stretch(b, n));
    let l = b.stretches@[k];
    let cell = m / wide(l);
    byte_there(
        b,
        k,
        arrays[k].chips[first_with(l, cell)].bytes,
        place_in_array(l, cell),
        m % wide(l),
    )
}

/// At the address of a place the chips have what each chip has there that has the cell.
proof fn lemma_from_chips(
    b: BufferLayout,
    arrays: Seq<StretchArrays>,
    k: int,
    c: int,
    y: Seq<int>,
    at: int,
)
    requires
        all_fit(b) && copies_alike(b, arrays),
        0 <= k < b.stretches@.len() && 0 <= c < CHIPS && inside(shape_in(b, k), y),
        0 <= at < width(b.stretches@[k].element),
    ensures
        from_chips(b, arrays, byte_of(b, k, c, y) + at) == byte_there(
            b,
            k,
            arrays[k].chips[c].bytes,
            y,
            at,
        ),
{
    let l = b.stretches@[k];
    let (w, n) = (wide(l), cell_at(l, c, y));
    let (m, a) = (w * n + at, byte_of(b, k, c, y) + at);
    lemma_shape_in(b, k);
    lemma_each(b, k);
    lemma_back(l, c, y);
    lemma_cell_in(b, k, n, 0);
    lemma_cell_in(b, k, n, at);
    reveal(byte_of);
    assert(has_byte(b, k, m) && byte_in(b, k, m) == a);
    lemma_byte_in(b, k, m);
    // That byte is one of one stretch alone, and of one element of it.
    let r = lemma_one_stretch(b, a);
    assert(r.0 == k && r.1 == m);
    lemma_turned(w, n);
    lemma_fundamental_div_mod_converse(m, w, n, at);
    // The chip that is asked has the cell at the same place.
    let d = lemma_somewhere(l, n);
    lemma_there(l, d, n);
    assert(byte_of(b, k, d, y) == byte_of(b, k, c, y));
    reveal(copies_alike);
    assert(byte_there(b, k, arrays[k].chips[d].bytes, y, at) == byte_there(
        b,
        k,
        arrays[k].chips[c].bytes,
        y,
        at,
    ));
}

/// **Arrays that say the same wherever two chips have one cell are the parts of some whole
/// buffer.**
///
/// It holds for any eight arrays of a matrix cut by its rows, for no two chips have one cell
/// (`example_any_rows`). It refuses eight arrays of a buffer that each chip has whole, where one
/// chip has another byte (`example_two_copies_apart`): no whole buffer has both.
pub proof fn lemma_some_whole(b: BufferLayout, arrays: Seq<StretchArrays>) -> (whole: Seq<u8>)
    requires
        all_fit(b) && as_long_as_parts(b, arrays) && copies_alike(b, arrays),
    ensures
        whole.len() == all_bytes(b),
        forall|k: int, c: int|
            0 <= k < b.stretches@.len() && 0 <= c < CHIPS ==> (#[trigger] arrays[k].chips[c]).bytes
                == part_in(b, k, c, whole),
{
    reveal(as_long_as_parts);
    lemma_no_less_than_none(b);
    let whole = Seq::new(all_bytes(b) as nat, |n: int| from_chips(b, arrays, n));
    assert forall|k: int, c: int| 0 <= k < b.stretches@.len() && 0 <= c < CHIPS implies (
    #[trigger] arrays[k].chips[c]).bytes == part_in(b, k, c, whole) by {
        let (l, x, p) = (b.stretches@[k], arrays[k].chips[c].bytes, part_in(b, k, c, whole));
        let w = wide(l);
        lemma_shape_in(b, k);
        lemma_part_len(b, k, c, whole);
        assert forall|i: int| 0 <= i < x.len() implies x[i] == p[i] by {
            lemma_byte(l, c, i);
            lemma_shape_some(l);
            let (y, at) = (unflat(shape(l), i / w), i % w);
            lemma_unflat(shape(l), i / w);
            lemma_across(b, k, c, y, at, whole);
            lemma_from_chips(b, arrays, k, c, y, at);
            reveal(byte_there);
        }
        assert(x =~= p);
    }
    whole
}

// ---------------------------------------------------------------- By numbers
/// **Right: any eight arrays of a matrix cut by its rows** are the parts of some matrix.
pub proof fn example_any_rows(b: BufferLayout, arrays: Seq<StretchArrays>) -> (whole: Seq<u8>)
    requires
        cut_by_rows(b) && as_long_as_parts(b, arrays),
    ensures
        whole.len() == 128,
        forall|c: int|
            0 <= c < 8 ==> (#[trigger] arrays[0].chips[c]).bytes == part_in(b, 0, c, whole),
{
    lemma_rows(b, 0, 0, 0);
    assert(b.stretches@.len() == 1) by {
        reveal(cut_by_rows);
    }
    assert(copies_alike(b, arrays)) by {
        reveal(copies_alike);
        assert forall|k: int, c: int, d: int, y: Seq<int>, at: int|
            0 <= k < 1 && 0 <= c < CHIPS && 0 <= d < CHIPS && inside(shape_in(b, k), y) && 0 <= at
                < width(b.stretches@[k].element) && byte_of(b, k, c, y) == byte_of(
                b,
                k,
                d,
                y,
            ) implies #[trigger] byte_there(b, k, arrays[k].chips[c].bytes, y, at)
            == #[trigger] byte_there(b, k, arrays[k].chips[d].bytes, y, at) by {
            lemma_inside(shape_in(b, 0), y);
            assert(0 <= y[0] < 2 && 0 <= y[1] < 4);
            assert(y =~= seq![y[0], y[1]]);
            lemma_rows(b, c, y[0], y[1]);
            lemma_rows(b, d, y[0], y[1]);
        }
    }
    lemma_some_whole(b, arrays)
}

/// Four numbers of 16 bits that each chip has whole.
#[verifier::opaque]
pub open spec fn whole_on_each(b: BufferLayout) -> bool {
    &&& b.blocks == 1 && b.stretches@.len() == 1
    &&& b.stretches@[0].element is U16 && b.stretches@[0].chip == 0
    &&& b.stretches@[0].digits@ == seq![1u64, 4]
    &&& b.stretches@[0].array@ == seq![Some(1usize)]
}

/// **Wrong: two chips that have one cell and not one byte there.** Each chip has the whole, and
/// chip 3 begins with 0 where chip 4 begins with 1. They are not alike, and no whole buffer has
/// both as its parts.
pub proof fn example_two_copies_apart(b: BufferLayout, arrays: Seq<StretchArrays>, whole: Seq<u8>)
    requires
        whole_on_each(b) && arrays.len() == 1 && arrays[0].chips.len() == CHIPS,
        arrays[0].chips[3].bytes[0] == 0 && arrays[0].chips[4].bytes[0] == 1,
    ensures
        !copies_alike(b, arrays),
        !(arrays[0].chips[3].bytes == part_in(b, 0, 3, whole) && arrays[0].chips[4].bytes
            == part_in(b, 0, 4, whole)),
{
    reveal(whole_on_each);
    lemma_shape_in(b, 0);
    let (l, y) = (b.stretches@[0], seq![0int]);
    reveal(width);
    assert(fits(l)) by {
        reveal(fits);
        assert(all_some(seq![1u64, 4]));
        assert(is_chip(l, 0) && stands(l, 0, 1));
        assert forall|d: int| 0 <= d < 2 implies #[trigger] placed(l, d) by {}
    }
    lemma_share(l, 3);
    lemma_share(l, 4);
    lemma_alike_in(b, 0, 3, 4, whole);
    assert(!copies_alike(b, arrays)) by {
        assert(shape(l) =~= seq![4u64]);
        lemma_inside(shape(l), y);
        lemma_one_part(l, 3, 4, y);
        assert(byte_of(b, 0, 3, y) == byte_of(b, 0, 4, y)) by {
            reveal(byte_of);
        }
        lemma_flat_zeros(shape(l), y);
        assert(byte_there(b, 0, arrays[0].chips[3].bytes, y, 0) != byte_there(
            b,
            0,
            arrays[0].chips[4].bytes,
            y,
            0,
        )) by {
            reveal(byte_there);
        }
        reveal(copies_alike);
    }
}

} // verus!
