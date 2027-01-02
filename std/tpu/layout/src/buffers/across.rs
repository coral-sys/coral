//! **One byte, on a chip and in the buffer** (`lemma_across`): what a chip's array has at a place
//! is what the whole buffer has at the address of that place (`byte_of`). So a fact about the
//! bytes on the chips is a fact about the buffer of the one device, and back.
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
use super::steps::*;
#[cfg(verus_keep_ghost)]
use super::products::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{flat, inside, volume, width, Element};
use vstd::prelude::*;

verus! {

/// **Byte `at` of the element at place `y` of a chip's array is the buffer's byte
/// `byte_of(b, k, c, y) + at`.** An array stands row by row, the last dimension fastest, so that
/// element begins at its number in flat order times its width. Both bytes are there.
///
/// It holds for a matrix cut by its rows (`example_a_matrix_cut_by_rows`). It refuses a byte of
/// the neighbour's part (`example_the_neighbours_byte`).
pub proof fn lemma_across(b: BufferLayout, k: int, c: int, y: Seq<int>, at: int, bytes: Seq<u8>)
    requires
        all_fit(b) && 0 <= k < b.stretches@.len(),
        0 <= c < CHIPS && inside(shape_in(b, k), y),
        0 <= at < width(b.stretches@[k].element),
    ensures
        ({
            let here = width(b.stretches@[k].element) * flat(shape_in(b, k), y) + at;
            &&& 0 <= here < part_in(b, k, c, bytes).len()
            &&& 0 <= byte_of(b, k, c, y) && byte_of(b, k, c, y) + at < all_bytes(b)
            &&& part_in(b, k, c, bytes)[here] == bytes[byte_of(b, k, c, y) + at]
        }),
{
    let l = b.stretches@[k];
    let (w, n) = (wide(l), cell_at(l, c, y));
    lemma_shape_in(b, k);
    lemma_each(b, k);
    lemma_width(l.element);
    lemma_back(l, c, y);
    lemma_part_byte(l, c, stretch(b, k, bytes), y, at);
    lemma_stretch(b, k, bytes);
    lemma_cell_in(b, k, n, 0);
    lemma_cell_in(b, k, n, at);
    lemma_byte_in(b, k, w * n);
    lemma_byte_in(b, k, w * n + at);
    reveal(byte_of);
    reveal(part);
}

// ---------------------------------------------------------------- By numbers
/// 16 rows of 4 numbers of 16 bits, cut by rows: each chip has two rows.
#[verifier::opaque]
pub open spec fn cut_by_rows(b: BufferLayout) -> bool {
    &&& b.blocks == 1 && b.stretches@.len() == 1
    &&& b.stretches@[0].element is U16 && b.stretches@[0].chip == 0
    &&& b.stretches@[0].digits@ == seq![8u64, 2, 4]
    &&& b.stretches@[0].array@ == seq![Some(1usize), Some(2usize)]
}

/// Where row `i` and column `j` of a chip's two rows lie.
pub(crate) proof fn lemma_rows(b: BufferLayout, c: int, i: int, j: int)
    requires
        cut_by_rows(b) && 0 <= c < 8 && 0 <= i < 2 && 0 <= j < 4,
    ensures
        all_fit(b) && all_bytes(b) == 128,
        shape_in(b, 0) == seq![2u64, 4] && inside(shape_in(b, 0), seq![i, j]),
        width(b.stretches@[0].element) == 2 && flat(shape_in(b, 0), seq![i, j]) == 4 * i + j,
        byte_of(b, 0, c, seq![i, j]) == 2 * (8 * c + 4 * i + j),
{
    reveal(cut_by_rows);
    lemma_shape_in(b, 0);
    let (l, y) = (b.stretches@[0], seq![i, j]);
    let s = seq![8u64, 2, 4];
    reveal(width);
    assert(fits(l)) by {
        reveal(fits);
        assert(all_some(s));
        assert(is_chip(l, 0) && stands(l, 0, 1) && stands(l, 1, 2));
        assert forall|d: int| 0 <= d < s.len() implies #[trigger] placed(l, d) by {}
    }
    assert(cells(l) == 64) by {
        assert(s.drop_last() =~= seq![8u64, 2] && s.drop_last().drop_last() =~= seq![8u64]);
        assert(s.drop_last().drop_last().drop_last() =~= Seq::<u64>::empty());
        reveal_with_fuel(volume, 4);
    }
    assert(all_fit(b)) by {
        reveal(all_fit);
    }
    lemma_each(b, 0);
    assert(begins(b, 0) == 0 && begins(b, 1) == 128);
    assert(shape(l) =~= seq![2u64, 4]);
    lemma_inside(shape(l), y);
    assert(flat(shape(l), y) == 4 * i + j) by {
        let (t, z) = (shape(l).drop_last(), y.drop_last());
        assert(t =~= seq![2u64] && z =~= seq![i]);
        lemma_flat_last(shape(l), y);
        lemma_flat_last(t, z);
        lemma_flat_last(t.drop_last(), z.drop_last());
        assert(flat(t, z) == i);
    }
    assert(cell_at(l, c, y) == 8 * c + 4 * i + j) by {
        lemma_stepped(l, c, y);
        lemma_share(l, c);
        let (t, u) = (s.drop_last(), s.drop_last().drop_last());
        assert(t =~= seq![8u64, 2] && u =~= seq![8u64]);
        assert(weight(s, 2) == 1 && weight(t, 1) == 1 && weight(u, 0) == 1);
        assert(weight(s, 1) == weight(t, 1) * 4 && weight(t, 0) == weight(u, 0) * 2);
        assert(weight(s, 0) == weight(t, 0) * 4);
        let st = steps(l);
        assert(st[0] == 8 && st[1] == 2 && chip_step(l) == 16);
        assert(stepped(st, y, 0) == 0 && stepped(st, y, 1) == stepped(st, y, 0) + i * st[0]);
        assert(stepped(st, y, 2) == stepped(st, y, 1) + j * st[1]);
        assert(share(l, c) * chip_step(l) == c * 16);
        let (a, b) = (st[0], st[1]);
        assert(i * a == 8 * i && j * b == 2 * j) by {
            lemma_turned(i, a);
            lemma_turned(j, b);
            assert(a * i == 8 * i) by {
                lemma_equal_times(a, 8, i);
            }
            assert(b * j == 2 * j) by {
                lemma_equal_times(b, 2, j);
            }
        }
        assert(stepped(st, y, 2) == 8 * i + 2 * j);
        let (w, n) = (wide(l), cell_at(l, c, y));
        assert(w == 2 && y.len() == 2);
        assert(w * n == c * 16 + 8 * i + 2 * j);
        assert(w * n == 2 * n) by {
            lemma_equal_times(w, 2, n);
        }
    }
    let n = cell_at(l, c, y);
    lemma_cell_in(b, 0, n, 0);
    assert(cells(l) / 1 == 64 && n / 64 == 0 && n % 64 == n);
    assert((n / 64) * block_bytes(b) == 0) by {
        lemma_equal_times(n / 64, 0, block_bytes(b));
    }
    assert(byte_in(b, 0, 2 * n) == 2 * n);
    reveal(byte_of);
}

/// **Right: a matrix cut by its rows.** Chip 3 has rows 6 and 7. The second byte of its second
/// row's third number, byte 13 of its array, is byte 61 of the buffer.
pub proof fn example_a_matrix_cut_by_rows(b: BufferLayout, bytes: Seq<u8>)
    requires
        cut_by_rows(b) && bytes.len() == 128,
    ensures
        part_in(b, 0, 3, bytes)[13] == bytes[61],
{
    lemma_rows(b, 3, 1, 2);
    lemma_across(b, 0, 3, seq![1, 2], 1, bytes);
}

/// **Wrong: the same byte of the neighbour's array.** Where each byte of the buffer is its own
/// number, chip 3 has 61 there and chip 4 has 77, so who takes chip 4's for it is refused.
pub proof fn example_the_neighbours_byte(b: BufferLayout, bytes: Seq<u8>)
    requires
        cut_by_rows(b) && bytes.len() == 128,
        forall|i: int| 0 <= i < 128 ==> #[trigger] bytes[i] == i,
    ensures
        part_in(b, 0, 3, bytes)[13] == 61 && part_in(b, 0, 4, bytes)[13] == 77,
        part_in(b, 0, 3, bytes)[13] != part_in(b, 0, 4, bytes)[13],
{
    lemma_rows(b, 3, 1, 2);
    lemma_across(b, 0, 3, seq![1, 2], 1, bytes);
    lemma_rows(b, 4, 1, 2);
    lemma_across(b, 0, 4, seq![1, 2], 1, bytes);
}

} // verus!
