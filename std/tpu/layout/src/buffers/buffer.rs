//! **Blocks and stretches**: each byte of a buffer is one byte of one stretch
//! (`lemma_one_stretch`), and the two forms of agreement for a whole buffer
//! (`lemma_all_by_element`).
#[cfg(verus_keep_ghost)]
use super::part::*;
#[cfg(verus_keep_ghost)]
use super::places::*;
#[cfg(verus_keep_ghost)]
use super::products::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse};
use vstd::prelude::*;

verus! {

/// What a stretch has in each block.
pub proof fn lemma_each(b: BufferLayout, k: int)
    requires
        all_fit(b),
        0 <= k < b.stretches@.len(),
    ensures
        fits(b.stretches@[k]),
        0 < b.blocks,
        0 < cells(b.stretches@[k]) / (b.blocks as int),
        0 < bytes_each(b.stretches@[k], b.blocks as int),
        cells(b.stretches@[k]) == b.blocks * (cells(b.stretches@[k]) / (b.blocks as int)),
        buffer_bytes(b.stretches@[k]) == b.blocks * bytes_each(b.stretches@[k], b.blocks as int),
        begins(b, k + 1) == begins(b, k) + bytes_each(b.stretches@[k], b.blocks as int),
{
    lemma_width(b.stretches@[k].element);
    reveal(all_fit);
    let (l, n) = (b.stretches@[k], b.blocks as int);
    let (w, all, each) = (wide(l), cells(l), cells(l) / n);
    lemma_buffer_some(l);
    lemma_fundamental_div_mod(all, n);
    assert(0 < w);
    lemma_factor(w, all);
    lemma_factor(n, each);
    lemma_signs(w, each);
    lemma_reorder(w, n, each);
}

/// **What `as_long_as` gives**: each byte of the buffer is one of some stretch.
pub proof fn lemma_as_long(b: BufferLayout, bytes: int)
    requires
        as_long_as(b, bytes),
    ensures
        all_fit(b),
        all_bytes(b) == bytes,
        0 < b.stretches@.len(),
        0 < bytes,
        forall|n: int| 0 <= n < bytes ==> #[trigger] is_in_some_stretch(b, n),
{
    reveal(all_fit);
    lemma_each(b, 0);
    lemma_begins(b, 1, b.stretches@.len() as int);
    let (whole, blocks) = (block_bytes(b), b.blocks as int);
    assert(begins(b, 0) == 0);
    lemma_signs(blocks, whole);
    assert forall|n: int| 0 <= n < bytes implies #[trigger] is_in_some_stretch(b, n) by {
        let r = lemma_one_stretch(b, n);
        assert(has_byte(b, r.0, r.1));
    }
}

/// Stretches stand in their order.
pub proof fn lemma_begins(b: BufferLayout, j: int, k: int)
    requires
        all_fit(b),
        0 <= j <= k <= b.stretches@.len(),
    ensures
        0 <= begins(b, j) <= begins(b, k),
        j < k ==> begins(b, j + 1) <= begins(b, k),
    decreases k,
{
    if 0 < k {
        lemma_each(b, k - 1);
        if j < k {
            lemma_begins(b, j, k - 1);
        } else {
            lemma_begins(b, k - 1, k - 1);
        }
    }
}

/// Block `q` and byte `r` of the stretch there, as one byte of the stretch and one of the buffer.
pub proof fn lemma_at(b: BufferLayout, k: int, q: int, r: int)
    requires
        all_fit(b),
        0 <= k < b.stretches@.len(),
        0 <= q < b.blocks,
        0 <= r < bytes_each(b.stretches@[k], b.blocks as int),
    ensures
        has_byte(b, k, q * bytes_each(b.stretches@[k], b.blocks as int) + r),
        byte_in(b, k, q * bytes_each(b.stretches@[k], b.blocks as int) + r) == q * block_bytes(b)
            + begins(b, k) + r,
        0 <= q * block_bytes(b) + begins(b, k) + r < all_bytes(b),
{
    reveal(byte_in);
    let (each, whole, n) = (
        bytes_each(b.stretches@[k], b.blocks as int),
        block_bytes(b),
        b.blocks as int,
    );
    let (m, s) = (q * each + r, begins(b, k) + r);
    lemma_each(b, k);
    lemma_begins(b, k, b.stretches@.len() as int);
    assert(0 <= s < whole);
    lemma_digit_below(q, n, r, each);
    lemma_fundamental_div_mod_converse(m, each, q, r);
    lemma_digit_below(q, n, s, whole);
}

/// A byte of a stretch is a byte of the buffer, in the block of the same number.
pub proof fn lemma_byte_in(b: BufferLayout, k: int, m: int)
    requires
        all_fit(b),
        has_byte(b, k, m),
    ensures
        0 <= byte_in(b, k, m) < all_bytes(b),
        byte_in(b, k, m) / block_bytes(b) == m / bytes_each(b.stretches@[k], b.blocks as int),
        byte_in(b, k, m) % block_bytes(b) == begins(b, k) + m % bytes_each(
            b.stretches@[k],
            b.blocks as int,
        ),
        begins(b, k) <= byte_in(b, k, m) % block_bytes(b) < begins(b, k + 1),
{
    let (each, whole, n) = (
        bytes_each(b.stretches@[k], b.blocks as int),
        block_bytes(b),
        b.blocks as int,
    );
    lemma_each(b, k);
    lemma_begins(b, k, b.stretches@.len() as int);
    lemma_fundamental_div_mod(m, each);
    let (q, r) = (m / each, m % each);
    lemma_digit_below(q, n, r, each);
    lemma_at(b, k, q, r);
    let s = begins(b, k) + r;
    lemma_turned(q, whole);
    lemma_fundamental_div_mod_converse(q * whole + s, whole, q, s);
}

/// **Each byte of the buffer is one byte of one stretch**, and of no other.
pub proof fn lemma_one_stretch(b: BufferLayout, n: int) -> (r: (int, int))
    requires
        all_fit(b),
        0 <= n < all_bytes(b),
    ensures
        r.0 == stretch_of(b, n) && r.1 == place_in_stretch(b, n),
        has_byte(b, r.0, r.1) && byte_in(b, r.0, r.1) == n,
        forall|k: int, m: int| #[trigger]
            has_byte(b, k, m) && byte_in(b, k, m) == n ==> k == r.0 && m == r.1,
{
    let (whole, blocks) = (block_bytes(b), b.blocks as int);
    reveal(all_fit);
    lemma_begins(b, 0, b.stretches@.len() as int);
    lemma_factor(blocks, whole);
    lemma_fundamental_div_mod(n, whole);
    let (q, s) = (n / whole, n % whole);
    lemma_digit_below(q, blocks, s, whole);
    let k = stretch_of(b, n);
    lemma_stretch_with(b, s, b.stretches@.len() as int);
    let each = bytes_each(b.stretches@[k], blocks);
    lemma_each(b, k);
    lemma_at(b, k, q, s - begins(b, k));
    let m = q * each + (s - begins(b, k));
    assert forall|j: int, p: int| #[trigger] has_byte(b, j, p) && byte_in(b, j, p) == n implies j
        == k && p == m by {
        lemma_byte_in(b, j, p);
        if j < k {
            lemma_begins(b, j, k);
        } else if k < j {
            lemma_begins(b, k, j);
        }
        assert(j == k);
        lemma_fundamental_div_mod(p, each);
        lemma_turned(each, q);
    }
    (k, m)
}

/// The stretch among the first `m` that has byte `s` of a block.
pub closed spec fn stretch_with(b: BufferLayout, s: int, m: int) -> int
    decreases m,
{
    if m <= 1 || begins(b, m - 1) <= s {
        m - 1
    } else {
        stretch_with(b, s, m - 1)
    }
}

/// The stretch that has byte `n` of the buffer.
pub closed spec fn stretch_of(b: BufferLayout, n: int) -> int {
    stretch_with(b, n % block_bytes(b), b.stretches@.len() as int)
}

/// Which byte of that stretch it is, counted over all blocks.
pub closed spec fn place_in_stretch(b: BufferLayout, n: int) -> int {
    let k = stretch_of(b, n);
    (n / block_bytes(b)) * bytes_each(b.stretches@[k], b.blocks as int) + (n % block_bytes(b)
        - begins(b, k))
}

/// That stretch has the byte.
proof fn lemma_stretch_with(b: BufferLayout, s: int, m: int)
    requires
        0 <= m <= b.stretches@.len(),
        0 <= s < begins(b, m),
    ensures
        0 <= stretch_with(b, s, m) < b.stretches@.len(),
        begins(b, stretch_with(b, s, m)) <= s < begins(b, stretch_with(b, s, m) + 1),
    decreases m,
{
    if 1 < m && s < begins(b, m - 1) {
        lemma_stretch_with(b, s, m - 1);
    }
}

/// **The bytes of an element stand together**: cell `n` of stretch `k` begins at block times the
/// bytes of a block, and the stretch's first byte, and its number in the block times its width.
pub proof fn lemma_cell_in(b: BufferLayout, k: int, n: int, j: int)
    requires
        all_fit(b),
        0 <= k < b.stretches@.len(),
        0 <= n < cells(b.stretches@[k]),
        0 <= j < wide(b.stretches@[k]),
    ensures
        has_byte(b, k, wide(b.stretches@[k]) * n + j),
        byte_in(b, k, wide(b.stretches@[k]) * n + j) == (n / (cells(b.stretches@[k]) / (
        b.blocks as int))) * block_bytes(b) + begins(b, k) + wide(b.stretches@[k]) * (n % (cells(
            b.stretches@[k],
        ) / (b.blocks as int))) + j,
{
    let (l, blocks) = (b.stretches@[k], b.blocks as int);
    let (w, each) = (wide(l), cells(l) / blocks);
    lemma_each(b, k);
    lemma_fundamental_div_mod(n, each);
    let (q, r) = (n / each, n % each);
    lemma_digit_below(q, blocks, r, each);
    lemma_digit_below(r, each, j, w);
    lemma_times_sum(w, each * q, r);
    lemma_reorder(q, w, each);
    lemma_at(b, k, q, w * r + j);
}

/// A stretch has the bytes that its layout says.
pub proof fn lemma_stretch(b: BufferLayout, k: int, bytes: Seq<u8>)
    requires
        all_fit(b),
        0 <= k < b.stretches@.len(),
    ensures
        fits(b.stretches@[k]),
        stretch(b, k, bytes).len() == buffer_bytes(b.stretches@[k]),
        forall|m: int|
            0 <= m < buffer_bytes(b.stretches@[k]) ==> #[trigger] stretch(b, k, bytes)[m]
                == bytes[byte_in(b, k, m)],
        forall|m: int|
            0 <= m < buffer_bytes(b.stretches@[k]) ==> 0 <= #[trigger] byte_in(b, k, m) < all_bytes(
                b,
            ),
{
    lemma_each(b, k);
    lemma_buffer_some(b.stretches@[k]);
    assert forall|m: int| 0 <= m < buffer_bytes(b.stretches@[k]) implies 0 <= #[trigger] byte_in(
        b,
        k,
        m,
    ) < all_bytes(b) by {
        lemma_byte_in(b, k, m);
    }
    reveal(stretch);
}

/// With one block a stretch is a run of the buffer's bytes.
pub proof fn lemma_one_block(b: BufferLayout, k: int, bytes: Seq<u8>)
    requires
        all_fit(b),
        b.blocks == 1,
        0 <= k < b.stretches@.len(),
        bytes.len() == all_bytes(b),
    ensures
        0 <= begins(b, k) <= begins(b, k + 1) <= bytes.len(),
        stretch(b, k, bytes) == bytes.subrange(begins(b, k), begins(b, k + 1)),
{
    lemma_stretch(b, k, bytes);
    lemma_each(b, k);
    lemma_begins(b, k, b.stretches@.len() as int);
    let run = bytes.subrange(begins(b, k), begins(b, k + 1));
    assert forall|m: int| 0 <= m < run.len() implies stretch(b, k, bytes)[m]
        == #[trigger] run[m] by {
        lemma_at(b, k, 0, m);
    }
    assert(stretch(b, k, bytes) =~= run);
}

/// **A part of zeros is zeros**, whichever stretch.
pub proof fn lemma_zeros_in(b: BufferLayout, k: int, c: int)
    requires
        all_fit(b),
        0 <= k < b.stretches@.len(),
        0 <= c < CHIPS,
    ensures
        part_in(b, k, c, zeros(all_bytes(b))) == zeros(array_bytes(b.stretches@[k])),
{
    lemma_stretch(b, k, zeros(all_bytes(b)));
    assert(stretch(b, k, zeros(all_bytes(b))) =~= zeros(buffer_bytes(b.stretches@[k])));
    lemma_zeros(b.stretches@[k], c);
}

/// **Bytes that are all 0 are `zeros`**, and the zeros of a whole buffer are as many as it has.
pub proof fn lemma_are_zeros(b: BufferLayout, bytes: Seq<u8>)
    requires
        all_fit(b),
        forall|i: int| 0 <= i < bytes.len() ==> #[trigger] bytes[i] == 0,
    ensures
        bytes == zeros(bytes.len() as int),
        zeros(all_bytes(b)).len() == all_bytes(b),
{
    assert(bytes =~= zeros(bytes.len() as int));
    lemma_begins(b, 0, b.stretches@.len() as int);
    let whole = block_bytes(b);
    lemma_signs(b.blocks as int, whole);
}

/// **A part has no byte that the buffer does not have**: where none of these is over `most`, none
/// of the part is.
pub proof fn lemma_at_most(b: BufferLayout, k: int, c: int, bytes: Seq<u8>, most: u8)
    requires
        all_fit(b),
        0 <= k < b.stretches@.len(),
        0 <= c < CHIPS,
        bytes.len() == all_bytes(b),
        forall|i: int| 0 <= i < bytes.len() ==> #[trigger] bytes[i] <= most,
    ensures
        forall|i: int|
            0 <= i < part_in(b, k, c, bytes).len() ==> #[trigger] part_in(b, k, c, bytes)[i]
                <= most,
{
    reveal(part);
    let l = b.stretches@[k];
    lemma_stretch(b, k, bytes);
    lemma_array_some(l);
    assert forall|i: int| 0 <= i < part_in(b, k, c, bytes).len() implies #[trigger] part_in(
        b,
        k,
        c,
        bytes,
    )[i] <= most by {
        lemma_byte(l, c, i);
        let m = byte_at(l, c, i);
        assert(has_byte(b, k, m));
        lemma_byte_in(b, k, m);
        let whole = stretch(b, k, bytes);
        assert(part(l, c, whole)[i] == whole[m]);
    }
}

/// **Chips with one part have the same bytes** of that stretch.
pub proof fn lemma_alike_in(b: BufferLayout, k: int, c: int, d: int, bytes: Seq<u8>)
    requires
        share(b.stretches@[k], c) == share(b.stretches@[k], d),
    ensures
        part_in(b, k, c, bytes) == part_in(b, k, d, bytes),
{
    lemma_alike(b.stretches@[k], c, d, stretch(b, k, bytes));
}

/// **Both forms of agreement, for the whole buffer**: it agrees exactly if each stretch does, and a
/// stretch does exactly if each chip has the right element at each place.
pub proof fn lemma_all_by_element(b: BufferLayout, bytes: Seq<u8>, arrays: Seq<StretchArrays>)
    requires
        all_fit(b),
        bytes.len() == all_bytes(b),
        arrays.len() == b.stretches@.len(),
    ensures
        all_agree(b, bytes, arrays) <==> forall|k: int|
            0 <= k < b.stretches@.len() ==> by_element(
                b.stretches@[k],
                stretch(b, k, bytes),
                (#[trigger] arrays[k]).chips,
            ),
{
    reveal(all_agree);
    assert forall|k: int| 0 <= k < b.stretches@.len() implies agree(
        b.stretches@[k],
        stretch(b, k, bytes),
        (#[trigger] arrays[k]).chips,
    ) == by_element(b.stretches@[k], stretch(b, k, bytes), arrays[k].chips) by {
        lemma_stretch(b, k, bytes);
        lemma_by_element(b.stretches@[k], stretch(b, k, bytes), arrays[k].chips);
    }
}

} // verus!
