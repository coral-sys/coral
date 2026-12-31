//! **An FP4 matrix with its scales, in the form that the H100's FP4 product reads**, made on the
//! host from a checkpoint's bytes. Each expert has two arrays:
//!
//! - [`codes_into`] writes its codes, two a byte, laid out in tiles, with each code's sign apart
//!   from its size (`crate::humming::tiles`). A minus zero becomes zero.
//! - [`scales_into`] writes its scales, one byte for each block of codes of a row: block after
//!   block, with the rows in the order in which the kernel's eight lanes take them. Each scale is
//!   less by one number, the same for the whole model (`scale_less`). A byte that is no scale
//!   becomes 0, which is no scale either.
#[cfg(verus_keep_ghost)]
use crate::humming::card_scales::{lane, lemma_lane, scale_from, scale_less};
#[cfg(verus_keep_ghost)]
use crate::humming::tiles::{
    column_from, joined_code, lemma_scaled, lemma_sixteen, lemma_sixteen_at, lemma_sixteen_inside,
    lemma_sixteens, lemma_whole, row_from, sign_from, sign_step, size_from, size_step, under,
    upper_row, whole_tiles,
};
use crate::experts::SCALES;
use crate::humming::tiles::upper_row_of;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_block, lemma_index_digits, lemma_split_digits};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse},
    mul::{lemma_mul_is_commutative, lemma_mul_nonnegative},
};
use vstd::prelude::*;

verus! {

/// Code `e` of codes that are stored two in a byte, the low half first.
// verus-lint: allow(no-new-open-spec): one half of a byte
// verus-lint: allow(bytes): the source is host bytes
pub open spec fn half(b: Seq<u8>, e: int) -> int {
    if e % 2 == 0 {
        b[e / 2] as int % 16
    } else {
        b[e / 2] as int / 16
    }
}

/// Stored code `p` of the tiled form of the matrices in `b`, which stand one after another and have
/// `n` rows of `k` codes each.
// verus-lint: allow(no-new-open-spec): what the function below is for
// verus-lint: allow(bytes): the source is host bytes
pub open spec fn tiled(b: Seq<u8>, n: nat, k: nat, p: int) -> int {
    let (m, q) = (p / (n * k) as int * (n * k), p % (n * k) as int);
    joined_code(half(b, m + size_from(n, k, q)), half(b, m + sign_from(n, k, q)))
}

/// Byte `y` of the tiled form: two stored codes.
// verus-lint: allow(no-new-open-spec): what the function below is for
// verus-lint: allow(bytes): the source is host bytes
pub open spec fn tiled_byte(b: Seq<u8>, n: nat, k: nat, y: int) -> int {
    tiled(b, n, k, 2 * y) + 16 * tiled(b, n, k, 2 * y + 1)
}

/// `r` are the four bytes of a stored word that are made from four bytes `f` of the file. The first
/// two bytes of `f` have the codes `c .. c + 4`, the other two the codes `c + 16 .. c + 20`.
#[verifier::opaque]
// verus-lint: allow(bytes): the source is host bytes
spec fn is_word_of(r: Seq<u8>, f: Seq<u8>) -> bool {
    let (a0, a1, b0, b1) = (f[0] as int, f[1] as int, f[2] as int, f[3] as int);
    &&& r.len() == 4
    &&& r[0] == joined_code(a0 % 16, a0 % 16) + 16 * joined_code(a0 / 16, b0 % 16)
    &&& r[1] == joined_code(a1 % 16, a0 / 16) + 16 * joined_code(a1 / 16, b0 / 16)
    &&& r[2] == joined_code(b0 % 16, a1 % 16) + 16 * joined_code(b0 / 16, b1 % 16)
    &&& r[3] == joined_code(b1 % 16, a1 / 16) + 16 * joined_code(b1 / 16, b1 / 16)
}

/// The byte of `v` that begins at bit `at`; bit 0 is the lowest.
#[inline(always)]
fn byte(v: u64, at: u64) -> (r: u8)
    requires
        at < 64,
    ensures
        r == (v >> at) as u8,
{
    let low = (v >> at) & 0xff;
    assert(low < 256 && low as u8 == (v >> at) as u8) by (bit_vector)
        requires
            low == (v >> at) & 0xff,
    ;
    low as u8
}

/// The bits of two stored words, made from the eight bytes of the file that they come from, four
/// for each. The size bits stay where they are. The sign bits move to the positions of the stored
/// form, and that of a minus zero is dropped.
#[inline(always)]
fn laid(x: u64) -> (r: u64)
    ensures
        half_laid(x, r, (0, 8, 16, 24)),
        half_laid(x, r, (32, 40, 48, 56)),
{
    let below = x & ((x << 1) | (x << 2) | (x << 3)) & 0x8888_8888_8888_8888;
    let bytes = (below & 0xff00_00ff_ff00_00ff) | ((below & 0x0000_ff00_0000_ff00) << 8) | ((below
        >> 8) & 0x0000_ff00_0000_ff00);
    let signs = (bytes & 0xf00f_f00f_f00f_f00f) | ((bytes & 0x00f0_00f0_00f0_00f0) << 4) | ((bytes
        >> 4) & 0x00f0_00f0_00f0_00f0);
    let r = (x & 0x7777_7777_7777_7777) | signs;
    proof {
        lemma_laid_low(x, (below, bytes, signs), r);
        lemma_laid_high(x, (below, bytes, signs), r);
    }
    r
}

/// The bytes of `r` at the four bit positions are the stored word made from the bytes of `x` at the
/// same positions.
spec fn half_laid(x: u64, r: u64, at: (u64, u64, u64, u64)) -> bool {
    is_word_of(
        seq![(r >> at.0) as u8, (r >> at.1) as u8, (r >> at.2) as u8, (r >> at.3) as u8],
        seq![(x >> at.0) as u8, (x >> at.1) as u8, (x >> at.2) as u8, (x >> at.3) as u8],
    )
}

/// The intermediate values of [`laid`] and its result.
spec fn laid_by(x: u64, step: (u64, u64, u64), r: u64) -> bool {
    &&& step.0 == x & ((x << 1) | (x << 2) | (x << 3)) & 0x8888_8888_8888_8888
    &&& step.1 == (step.0 & 0xff00_00ff_ff00_00ff) | ((step.0 & 0x0000_ff00_0000_ff00) << 8) | ((
    step.0 >> 8) & 0x0000_ff00_0000_ff00)
    &&& step.2 == (step.1 & 0xf00f_f00f_f00f_f00f) | ((step.1 & 0x00f0_00f0_00f0_00f0) << 4) | ((
    step.1 >> 4) & 0x00f0_00f0_00f0_00f0)
    &&& r == (x & 0x7777_7777_7777_7777) | step.2
}

/// The byte with the size bits of `f` and the sign bits of the codes `low` and `high`; a minus zero
/// gives no sign bit.
spec fn signed(f: u8, low: u8, high: u8) -> u8 {
    (f & 0x77) | (if low > 8 {
        8u8
    } else {
        0u8
    }) | (if high > 8 {
        0x80u8
    } else {
        0u8
    })
}

/// Such a byte is two stored codes.
proof fn lemma_signed(f: u8, low: u8, high: u8)
    ensures
        signed(f, low, high) == joined_code(f as int % 16, low as int) + 16 * joined_code(
            f as int / 16,
            high as int,
        ),
{
    let (a, b) = (
        if low > 8 {
            8u8
        } else {
            0u8
        },
        if high > 8 {
            0x80u8
        } else {
            0u8
        },
    );
    assert((f & 0x77) | a | b == add(add(f % 16 % 8, a), add(mul(16, f / 16 % 8), b)))
        by (bit_vector)
        requires
            a == 0 || a == 8,
            b == 0 || b == 0x80,
    ;
}

/// Four bytes with the sizes and signs that `f` gives them are a stored word.
proof fn lemma_word_signed(f: (u8, u8, u8, u8), r: (u8, u8, u8, u8))
    requires
        r.0 == signed(f.0, f.0 & 15, f.2 & 15),
        r.1 == signed(f.1, f.0 >> 4, f.2 >> 4),
        r.2 == signed(f.2, f.1 & 15, f.3 & 15),
        r.3 == signed(f.3, f.1 >> 4, f.3 >> 4),
    ensures
        is_word_of(seq![r.0, r.1, r.2, r.3], seq![f.0, f.1, f.2, f.3]),
{
    reveal(is_word_of);
    lemma_nibbles(f.0);
    lemma_nibbles(f.1);
    lemma_nibbles(f.2);
    lemma_nibbles(f.3);
    lemma_signed(f.0, f.0 & 15, f.2 & 15);
    lemma_signed(f.1, f.0 >> 4, f.2 >> 4);
    lemma_signed(f.2, f.1 & 15, f.3 & 15);
    lemma_signed(f.3, f.1 >> 4, f.3 >> 4);
}

/// The two codes of a byte, taken by bit operations.
proof fn lemma_nibbles(f: u8)
    ensures
        f & 15 == f as int % 16,
        f >> 4 == f as int / 16,
{
    assert(f & 15 == f % 16 && f >> 4 == f / 16) by (bit_vector);
}

/// The first of the two words that [`laid`] makes is right.
proof fn lemma_laid_low(x: u64, step: (u64, u64, u64), r: u64)
    requires
        laid_by(x, step, r),
    ensures
        half_laid(x, r, (0, 8, 16, 24)),
{
    let (below, bytes, signs) = step;
    let (f0, f1, f2, f3) = (
        (x >> 0u64) as u8,
        (x >> 8u64) as u8,
        (x >> 16u64) as u8,
        (x >> 24u64) as u8,
    );
    let (r0, r1, r2, r3) = (
        (r >> 0u64) as u8,
        (r >> 8u64) as u8,
        (r >> 16u64) as u8,
        (r >> 24u64) as u8,
    );
    assert({
        &&& r0 == (f0 & 0x77) | (if f0 & 15 > 8 {
            8u8
        } else {
            0u8
        }) | (if f2 & 15 > 8 {
            0x80u8
        } else {
            0u8
        })
        &&& r1 == (f1 & 0x77) | (if f0 >> 4 > 8 {
            8u8
        } else {
            0u8
        }) | (if f2 >> 4 > 8 {
            0x80u8
        } else {
            0u8
        })
        &&& r2 == (f2 & 0x77) | (if f1 & 15 > 8 {
            8u8
        } else {
            0u8
        }) | (if f3 & 15 > 8 {
            0x80u8
        } else {
            0u8
        })
        &&& r3 == (f3 & 0x77) | (if f1 >> 4 > 8 {
            8u8
        } else {
            0u8
        }) | (if f3 >> 4 > 8 {
            0x80u8
        } else {
            0u8
        })
    }) by (bit_vector)
        requires
            below == x & ((x << 1) | (x << 2) | (x << 3)) & 0x8888_8888_8888_8888,
            bytes == (below & 0xff00_00ff_ff00_00ff) | ((below & 0x0000_ff00_0000_ff00) << 8) | ((
            below >> 8) & 0x0000_ff00_0000_ff00),
            signs == (bytes & 0xf00f_f00f_f00f_f00f) | ((bytes & 0x00f0_00f0_00f0_00f0) << 4) | ((
            bytes >> 4) & 0x00f0_00f0_00f0_00f0),
            r == (x & 0x7777_7777_7777_7777) | signs,
            f0 == (x >> 0u64) as u8 && f1 == (x >> 8u64) as u8 && f2 == (x >> 16u64) as u8 && f3
                == (x >> 24u64) as u8,
            r0 == (r >> 0u64) as u8 && r1 == (r >> 8u64) as u8 && r2 == (r >> 16u64) as u8 && r3
                == (r >> 24u64) as u8,
    ;
    lemma_word_signed((f0, f1, f2, f3), (r0, r1, r2, r3));
}

/// The second of the two words that [`laid`] makes is right.
proof fn lemma_laid_high(x: u64, step: (u64, u64, u64), r: u64)
    requires
        laid_by(x, step, r),
    ensures
        half_laid(x, r, (32, 40, 48, 56)),
{
    let (below, bytes, signs) = step;
    let (y, u) = (x >> 32, r >> 32);
    let of_high = (below >> 32, bytes >> 32, signs >> 32);
    // No bit crosses from one half to the other, so the high half is what the same steps make of
    // the high half alone.
    assert({
        &&& below >> 32 == y & ((y << 1) | (y << 2) | (y << 3)) & 0x8888_8888_8888_8888
        &&& bytes >> 32 == ((below >> 32) & 0xff00_00ff_ff00_00ff) | (((below >> 32)
            & 0x0000_ff00_0000_ff00) << 8) | (((below >> 32) >> 8) & 0x0000_ff00_0000_ff00)
        &&& signs >> 32 == ((bytes >> 32) & 0xf00f_f00f_f00f_f00f) | (((bytes >> 32)
            & 0x00f0_00f0_00f0_00f0) << 4) | (((bytes >> 32) >> 4) & 0x00f0_00f0_00f0_00f0)
        &&& u == (y & 0x7777_7777_7777_7777) | (signs >> 32)
        &&& x >> 32 == y >> 0 && x >> 40 == y >> 8 && x >> 48 == y >> 16 && x >> 56 == y >> 24
        &&& r >> 32 == u >> 0 && r >> 40 == u >> 8 && r >> 48 == u >> 16 && r >> 56 == u >> 24
    }) by (bit_vector)
        requires
            y == x >> 32 && u == r >> 32,
            below == x & ((x << 1) | (x << 2) | (x << 3)) & 0x8888_8888_8888_8888,
            bytes == (below & 0xff00_00ff_ff00_00ff) | ((below & 0x0000_ff00_0000_ff00) << 8) | ((
            below >> 8) & 0x0000_ff00_0000_ff00),
            signs == (bytes & 0xf00f_f00f_f00f_f00f) | ((bytes & 0x00f0_00f0_00f0_00f0) << 4) | ((
            bytes >> 4) & 0x00f0_00f0_00f0_00f0),
            r == (x & 0x7777_7777_7777_7777) | signs,
    ;
    lemma_laid_low(y, of_high, u);
}

/// Two stored words: one from the bytes `c`, `c + 1`, `c + 8` and `c + 9` of `a`, and one from the
/// same bytes of `b`.
#[inline(always)]
fn two_words(a: &[u8], b: &[u8], c: usize) -> (r: [u8; 8])
    requires
        c + 10 <= a@.len(),
        c + 10 <= b@.len(),
    ensures
        is_word_of(r@.subrange(0, 4), bytes_at(a@, c as int)),
        is_word_of(r@.subrange(4, 8), bytes_at(b@, c as int)),
{
    let (a0, a1, a2, a3) = (a[c] as u64, a[c + 1] as u64, a[c + 8] as u64, a[c + 9] as u64);
    let (b0, b1, b2, b3) = (b[c] as u64, b[c + 1] as u64, b[c + 8] as u64, b[c + 9] as u64);
    let x = a0 | (a1 << 8) | (a2 << 16) | (a3 << 24) | (b0 << 32) | (b1 << 40) | (b2 << 48) | (b3
        << 56);
    let v = laid(x);
    let r = [
        byte(v, 0),
        byte(v, 8),
        byte(v, 16),
        byte(v, 24),
        byte(v, 32),
        byte(v, 40),
        byte(v, 48),
        byte(v, 56),
    ];
    proof {
        assert({
            &&& (x >> 0u64) as u8 == a0 as u8 && (x >> 8u64) as u8 == a1 as u8 && (x >> 16u64) as u8
                == a2 as u8 && (x >> 24u64) as u8 == a3 as u8
            &&& (x >> 32u64) as u8 == b0 as u8 && (x >> 40u64) as u8 == b1 as u8 && (x
                >> 48u64) as u8 == b2 as u8 && (x >> 56u64) as u8 == b3 as u8
        }) by (bit_vector)
            requires
                a0 < 256 && a1 < 256 && a2 < 256 && a3 < 256 && b0 < 256 && b1 < 256 && b2 < 256
                    && b3 < 256,
                x == a0 | (a1 << 8) | (a2 << 16) | (a3 << 24) | (b0 << 32) | (b1 << 40) | (b2 << 48)
                    | (b3 << 56),
        ;
        assert(r@.subrange(0, 4) =~= seq![
            (v >> 0u64) as u8,
            (v >> 8u64) as u8,
            (v >> 16u64) as u8,
            (v >> 24u64) as u8,
        ]);
        assert(r@.subrange(4, 8) =~= seq![
            (v >> 32u64) as u8,
            (v >> 40u64) as u8,
            (v >> 48u64) as u8,
            (v >> 56u64) as u8,
        ]);
        assert(bytes_at(a@, c as int) =~= seq![
            (x >> 0u64) as u8,
            (x >> 8u64) as u8,
            (x >> 16u64) as u8,
            (x >> 24u64) as u8,
        ]);
        assert(bytes_at(b@, c as int) =~= seq![
            (x >> 32u64) as u8,
            (x >> 40u64) as u8,
            (x >> 48u64) as u8,
            (x >> 56u64) as u8,
        ]);
    }
    r
}

/// The four bytes of `b`, from `c` on, that make a stored word.
// verus-lint: allow(bytes): the source is host bytes
spec fn bytes_at(b: Seq<u8>, c: int) -> Seq<u8> {
    seq![b[c], b[c + 1], b[c + 8], b[c + 9]]
}

/// Word `j` of the sixteen in `r` is made from the 32 bytes of row `a` if `j` is even, and from
/// those of row `b` if it is odd.
#[verifier::opaque]
// verus-lint: allow(bytes): the source is host bytes
spec fn one_of_sixteen(r: Seq<u8>, a: Seq<u8>, b: Seq<u8>, j: int) -> bool {
    is_word_of(
        r.subrange(4 * j, 4 * j + 4),
        bytes_at(
            if j % 2 == 0 {
                a
            } else {
                b
            },
            j % 4 / 2 * 16 + j / 4 * 2,
        ),
    )
}

/// Sixteen stored words, made from two rows of a tile.
#[inline(always)]
fn sixteen(a: &[u8], b: &[u8]) -> (r: [u8; 64])
    requires
        a@.len() == 32,
        b@.len() == 32,
    ensures
        forall|j: int| 0 <= j < 16 ==> #[trigger] one_of_sixteen(r@, a@, b@, j),
{
    let mut r = [0u8;64];
    let mut i: usize = 0;
    while i < 8
        invariant
            i <= 8,
            a@.len() == 32,
            b@.len() == 32,
            forall|j: int| 0 <= j < 2 * i ==> #[trigger] one_of_sixteen(r@, a@, b@, j),
        decreases 8 - i,
    {
        let two = two_words(a, b, i % 2 * 16 + i / 2 * 2);
        let ghost was = r@;
        put(&mut r, i, &two);
        proof {
            assert forall|j: int| 0 <= j < 2 * (i + 1) implies #[trigger] one_of_sixteen(
                r@,
                a@,
                b@,
                j,
            ) by {
                if j < 2 * i {
                    assert(one_of_sixteen(was, a@, b@, j));
                }
                lemma_two_more(was, r@, two@, (a@, b@), i as int, j);
            }
        }
        i += 1;
    }
    r
}

/// Word `j` of the first `2 i + 2` is right in `r`, whose last two words are `two` and whose others
/// are those of `was`.
proof fn lemma_two_more(
    was: Seq<u8>,
    r: Seq<u8>,
    two: Seq<u8>,
    rows: (Seq<u8>, Seq<u8>),
    i: int,
    j: int,
)
    requires
        0 <= i < 8,
        0 <= j < 2 * i + 2,
        was.len() == 64 && r.len() == 64 && two.len() == 8,
        j < 2 * i ==> one_of_sixteen(was, rows.0, rows.1, j),
        is_word_of(two.subrange(0, 4), bytes_at(rows.0, i % 2 * 16 + i / 2 * 2)),
        is_word_of(two.subrange(4, 8), bytes_at(rows.1, i % 2 * 16 + i / 2 * 2)),
        forall|y: int|
            0 <= y < 64 ==> #[trigger] r[y] == if 8 * i <= y < 8 * i + 8 {
                two[y - 8 * i]
            } else {
                was[y]
            },
    ensures
        one_of_sixteen(r, rows.0, rows.1, j),
{
    // Hidden: 297,195 with it, 269,585 without (dearest of four seeds).
    hide(bytes_at);
    if j < 2 * i {
        assert(r.subrange(4 * j, 4 * j + 4) =~= was.subrange(4 * j, 4 * j + 4));
    } else {
        assert(r.subrange(4 * j, 4 * j + 4) =~= two.subrange(4 * (j - 2 * i), 4 * (j - 2 * i) + 4));
    }
    lemma_new_word(r, two, rows, i, j);
    reveal(one_of_sixteen);
}

/// Of the two new words, the first is made from the first row and the second from the second row.
proof fn lemma_new_word(r: Seq<u8>, two: Seq<u8>, rows: (Seq<u8>, Seq<u8>), i: int, j: int)
    requires
        0 <= i < 8,
        j == 2 * i || j == 2 * i + 1 ==> r.subrange(4 * j, 4 * j + 4) == two.subrange(
            4 * (j - 2 * i),
            4 * (j - 2 * i) + 4,
        ),
        is_word_of(two.subrange(0, 4), bytes_at(rows.0, i % 2 * 16 + i / 2 * 2)),
        is_word_of(two.subrange(4, 8), bytes_at(rows.1, i % 2 * 16 + i / 2 * 2)),
    ensures
        j == 2 * i || j == 2 * i + 1 ==> one_of_sixteen(r, rows.0, rows.1, j),
{
    // Hidden: 239,849 with it, 191,417 without (dearest of four seeds).
    hide(bytes_at);
    reveal(one_of_sixteen);
    if j == 2 * i {
        assert(j % 2 == 0 && j % 4 / 2 == i % 2 && j / 4 == i / 2);
    } else if j == 2 * i + 1 {
        assert(j % 2 == 1 && j % 4 / 2 == i % 2 && j / 4 == i / 2);
    }
}

/// Writes the eight bytes `two` at position `8 i`.
#[inline(always)]
fn put(r: &mut [u8; 64], i: usize, two: &[u8; 8])
    requires
        i < 8,
    ensures
        forall|y: int|
            0 <= y < 64 ==> #[trigger] final(r)@[y] == if 8 * i <= y < 8 * i + 8 {
                two@[y - 8 * i]
            } else {
                old(r)@[y]
            },
{
    let mut t: usize = 0;
    while t < 8
        invariant
            t <= 8,
            i < 8,
            forall|y: int|
                0 <= y < 64 ==> #[trigger] r@[y] == if 8 * i <= y < 8 * i + t {
                    two@[y - 8 * i]
                } else {
                    old(r)@[y]
                },
        decreases 8 - t,
    {
        r[8 * i + t] = two[t];
        t += 1;
    }
}

/// The bytes `from .. to` of `got` are those of the tiled form of `b`.
#[verifier::opaque]
// verus-lint: allow(bytes): the source is host bytes
spec fn made(b: Seq<u8>, s: Shape, got: Seq<u8>, from: int, to: int) -> bool {
    forall|y: int| from <= y < to ==> #[trigger] got[y] == tiled_byte(b, s.n as nat, s.k as nat, y)
}

/// The 64 bytes of group `q` of sixteen words are written, in the matrix whose form begins at
/// `base`.
// verus-lint: allow(bytes): the source is host bytes
spec fn sixteen_made(b: Seq<u8>, s: Shape, base: int, got: Seq<u8>, q: int) -> bool {
    made(b, s, got, base + 64 * q, base + 64 * q + 64)
}

/// `got` differs from `was` only in the 64 bytes from `at` on.
#[verifier::opaque]
// verus-lint: allow(bytes): the source is host bytes
spec fn only_at(was: Seq<u8>, got: Seq<u8>, at: int) -> bool {
    got.len() == was.len() && forall|y: int|
        0 <= y < was.len() && !(at <= y < at + 64) ==> #[trigger] got[y] == was[y]
}

/// **How much of a matrix is laid out.** The matrix is read two rows at a time, so its form is not
/// written from front to back. All matrices before it are written. Of its own words, those from the
/// first `at.0` pairs of rows are written, and those from the first `at.1` tiles of the next pair.
#[verifier::opaque]
// verus-lint: allow(bytes): the source is host bytes
spec fn laid_to(b: Seq<u8>, s: Shape, base: int, got: Seq<u8>, at: (int, int)) -> bool {
    &&& made(b, s, got, 0, base)
    &&& forall|q: int|
        0 <= q < s.sixteens() && (q % s.pairs() < at.0 || (q % s.pairs() == at.0 && q / s.pairs()
            < at.1)) ==> #[trigger] sixteen_made(b, s, base, got, q)
}

/// `got` is `was` with the 64 bytes `more` at `at`.
#[verifier::opaque]
// verus-lint: allow(bytes): the source is host bytes
spec fn put_at(was: Seq<u8>, got: Seq<u8>, at: int, more: Seq<u8>) -> bool {
    got.len() == was.len() && more.len() == 64 && forall|y: int|
        0 <= y < was.len() ==> #[trigger] got[y] == if at <= y < at + 64 {
            more[y - at]
        } else {
            was[y]
        }
}

/// A written range stays right when 64 bytes outside it change.
proof fn lemma_kept(b: Seq<u8>, s: Shape, was: Seq<u8>, got: Seq<u8>, run: (int, int), at: int)
    requires
        made(b, s, was, run.0, run.1),
        only_at(was, got, at),
        0 <= run.0,
        run.1 <= was.len(),
        run.1 <= at || at + 64 <= run.0,
    ensures
        made(b, s, got, run.0, run.1),
{
    hide(tiled_byte);
    reveal(made);
    reveal(only_at);
}

/// Writing sixteen more words extends what is laid out by one tile.
proof fn lemma_laid_more(
    b: Seq<u8>,
    s: Shape,
    base: int,
    was: Seq<u8>,
    got: Seq<u8>,
    at: (int, int),
)
    requires
        s.wf(),
        laid_to(b, s, base, was, at),
        0 <= base,
        base + 64 * s.sixteens() <= was.len(),
        0 <= at.0 < s.pairs(),
        0 <= at.1 < s.k as int / 64,
        only_at(was, got, base + 64 * (at.1 * s.pairs() + at.0)),
        sixteen_made(b, s, base, got, at.1 * s.pairs() + at.0),
    ensures
        got.len() == was.len(),
        laid_to(b, s, base, got, (at.0, at.1 + 1)),
{
    assert(got.len() == was.len()) by {
        reveal(only_at);
    }
    reveal(laid_to);
    let (h, c, m) = (at.0, at.1, s.pairs());
    let new = c * m + h;
    lemma_split_digits(c as nat, h as nat, m as nat);
    lemma_mul_nonnegative(c, m);
    lemma_kept(b, s, was, got, (0, base), base + 64 * new);
    assert forall|q: int|
        0 <= q < s.sixteens() && (q % m < h || (q % m == h && q / m < c
            + 1)) implies #[trigger] sixteen_made(b, s, base, got, q) by {
        if q % m == h && q / m == c {
            lemma_fundamental_div_mod(q, m);
            lemma_mul_is_commutative(m, c);
        } else {
            assert(sixteen_made(b, s, base, was, q));
            lemma_kept(b, s, was, got, (base + 64 * q, base + 64 * q + 64), base + 64 * new);
        }
    }
}

/// The ends of the count: nothing of a matrix is laid out yet, all of pair `h` is, or the whole
/// matrix is.
proof fn lemma_laid_ends(b: Seq<u8>, s: Shape, base: int, got: Seq<u8>, h: int)
    requires
        s.wf(),
        0 <= base,
        0 <= h,
    ensures
        made(b, s, got, 0, base) ==> laid_to(b, s, base, got, (0, 0)),
        laid_to(b, s, base, got, (h, s.k as int / 64)) ==> laid_to(b, s, base, got, (h + 1, 0)),
        laid_to(b, s, base, got, (s.pairs(), 0)) ==> made(b, s, got, 0, base + 64 * s.sixteens()),
{
    hide(tiled_byte);
    reveal(laid_to);
    let (lines, m) = (s.k as int / 64, s.pairs());
    assert forall|q: int| 0 <= q < s.sixteens() implies 0 <= #[trigger] (q % m) < m && 0 <= q / m
        < lines by {
        lemma_index_digits(q as nat, lines as nat, m as nat);
    }
    if laid_to(b, s, base, got, (m, 0)) {
        reveal(made);
        assert forall|y: int| 0 <= y < base + 64 * s.sixteens() implies #[trigger] got[y]
            == tiled_byte(b, s.n as nat, s.k as nat, y) by {
            if y >= base {
                let q = (y - base) / 64;
                assert(0 <= q % m < m);
                assert(sixteen_made(b, s, base, got, q));
            }
        }
    }
}

/// Matrix `x` of `codes` codes begins at code `x * codes`, which is `8 * (x * words)`.
proof fn lemma_matrix_start(x: int, codes: int, words: int)
    requires
        0 <= x,
        0 <= words,
        codes == 8 * words,
    ensures
        x * codes == 8 * (x * words),
        x * words >= 0,
{
    lemma_scaled(x, words, 8);
    lemma_mul_nonnegative(x, words);
}

/// Code `at` of word `word` of matrix `x` is made from two codes of the file, which are given here.
proof fn lemma_code_place(b: Seq<u8>, n: nat, k: nat, x: int, word: int, first: int, at: int)
    requires
        whole_tiles(n, k),
        0 <= x,
        0 <= word * 8 < n * k,
        0 <= at < 8,
        size_from(n, k, word * 8 + at) == first + size_step(at),
        sign_from(n, k, word * 8 + at) == first + sign_step(at),
    ensures
        tiled(b, n, k, 8 * (x * ((n * k) as int / 8) + word) + at) == joined_code(
            half(b, x * (n * k) + first + size_step(at)),
            half(b, x * (n * k) + first + sign_step(at)),
        ),
{
    lemma_whole(n, k);
    let (m, words) = ((n * k) as int, (n * k) as int / 8);
    lemma_matrix_start(x, m, words);
    let p = 8 * (x * words + word) + at;
    lemma_fundamental_div_mod_converse(p, m, x, word * 8 + at);
}

/// The offsets of the eight codes of a word, written out for sizes and for signs.
proof fn lemma_steps()
    ensures
        size_step(0) == 0 && size_step(1) == 1 && size_step(2) == 2 && size_step(3) == 3,
        size_step(4) == 16 && size_step(5) == 17 && size_step(6) == 18 && size_step(7) == 19,
        sign_step(0) == 0 && sign_step(1) == 16 && sign_step(2) == 1 && sign_step(3) == 17,
        sign_step(4) == 2 && sign_step(5) == 18 && sign_step(6) == 3 && sign_step(7) == 19,
{
    reveal(size_step);
    reveal(sign_step);
}

/// The two codes of byte `c / 2` of `b`.
proof fn lemma_halves(b: Seq<u8>, c: int)
    requires
        c % 2 == 0,
    ensures
        half(b, c) == b[c / 2] as int % 16,
        half(b, c + 1) == b[c / 2] as int / 16,
{
}

/// **Four bytes for which `is_word_of` holds are those of the tiled form.** They are made from the
/// file's bytes at `s`, `s + 1`, `s + 8` and `s + 9`.
proof fn lemma_word_bytes(b: Seq<u8>, n: nat, k: nat, x: int, word: int, first: int, r: Seq<u8>)
    requires
        whole_tiles(n, k),
        0 <= x,
        0 <= word * 8 < n * k,
        first % 4 == 0,
        forall|at: int|
            0 <= at < 8 ==> #[trigger] size_from(n, k, word * 8 + at) == first + size_step(at),
        forall|at: int|
            0 <= at < 8 ==> #[trigger] sign_from(n, k, word * 8 + at) == first + sign_step(at),
        ({
            let s = (x * (n * k) + first) / 2;
            is_word_of(r, seq![b[s], b[s + 1], b[s + 8], b[s + 9]])
        }),
    ensures
        forall|i: int|
            0 <= i < 4 ==> #[trigger] r[i] == tiled_byte(
                b,
                n,
                k,
                4 * (x * ((n * k) as int / 8) + word) + i,
            ),
{
    hide(size_from);
    hide(sign_from);
    hide(tiled_byte);
    hide(half);
    hide(joined_code);
    hide(whole_tiles);
    let c = x * (n * k) + first;
    let w = x * ((n * k) as int / 8) + word;
    assert(c % 4 == 0) by {
        lemma_whole(n, k);
        lemma_matrix_start(x, (n * k) as int, (n * k) as int / 8);
    }
    lemma_steps();
    lemma_four(b, c, r);
    lemma_two_codes(b, n, k, x, word, first, 0);
    lemma_two_codes(b, n, k, x, word, first, 2);
    lemma_two_codes(b, n, k, x, word, first, 4);
    lemma_two_codes(b, n, k, x, word, first, 6);
    assert(r[0] == tiled_byte(b, n, k, 4 * w + 0));
    assert(r[1] == tiled_byte(b, n, k, 4 * w + 1));
    assert(r[2] == tiled_byte(b, n, k, 4 * w + 2));
    assert(r[3] == tiled_byte(b, n, k, 4 * w + 3));
}

/// The four bytes, written in terms of the file's codes that make them.
proof fn lemma_four(b: Seq<u8>, c: int, r: Seq<u8>)
    requires
        c % 4 == 0,
        is_word_of(r, seq![b[c / 2], b[c / 2 + 1], b[c / 2 + 8], b[c / 2 + 9]]),
    ensures
        r[0] == joined_code(half(b, c), half(b, c)) + 16 * joined_code(
            half(b, c + 1),
            half(b, c + 16),
        ),
        r[1] == joined_code(half(b, c + 2), half(b, c + 1)) + 16 * joined_code(
            half(b, c + 3),
            half(b, c + 17),
        ),
        r[2] == joined_code(half(b, c + 16), half(b, c + 2)) + 16 * joined_code(
            half(b, c + 17),
            half(b, c + 18),
        ),
        r[3] == joined_code(half(b, c + 18), half(b, c + 3)) + 16 * joined_code(
            half(b, c + 19),
            half(b, c + 19),
        ),
{
    hide(joined_code);
    reveal(is_word_of);
    lemma_halves(b, c);
    lemma_halves(b, c + 2);
    lemma_halves(b, c + 16);
    lemma_halves(b, c + 18);
}

/// The byte with codes `at` and `at + 1` of word `word` of matrix `x`, written in terms of the
/// file's codes that make them.
proof fn lemma_two_codes(b: Seq<u8>, n: nat, k: nat, x: int, word: int, first: int, at: int)
    requires
        whole_tiles(n, k),
        0 <= x,
        0 <= word * 8 < n * k,
        0 <= at < 8,
        at % 2 == 0,
        forall|i: int|
            0 <= i < 8 ==> #[trigger] size_from(n, k, word * 8 + i) == first + size_step(i),
        forall|i: int|
            0 <= i < 8 ==> #[trigger] sign_from(n, k, word * 8 + i) == first + sign_step(i),
    ensures
        ({
            let (c, w) = (x * (n * k) + first, x * ((n * k) as int / 8) + word);
            tiled_byte(b, n, k, 4 * w + at / 2) == joined_code(
                half(b, c + size_step(at)),
                half(b, c + sign_step(at)),
            ) + 16 * joined_code(half(b, c + size_step(at + 1)), half(b, c + sign_step(at + 1)))
        }),
{
    assert(size_from(n, k, word * 8 + at) == first + size_step(at) && sign_from(n, k, word * 8 + at)
        == first + sign_step(at));
    assert(size_from(n, k, word * 8 + (at + 1)) == first + size_step(at + 1) && sign_from(
        n,
        k,
        word * 8 + (at + 1),
    ) == first + sign_step(at + 1));
    lemma_code_place(b, n, k, x, word, first, at);
    lemma_code_place(b, n, k, x, word, first, at + 1);
    let w = x * ((n * k) as int / 8) + word;
    assert(2 * (4 * w + at / 2) == 8 * w + at);
}

/// The checked sizes of the matrices: rows and columns.
struct Shape {
    n: u64,
    k: u64,
}

impl Shape {
    spec fn wf(self) -> bool {
        whole_tiles(self.n as nat, self.k as nat) && self.n * self.k <= u64::MAX
    }

    spec fn codes(self) -> int {
        self.n * self.k
    }

    /// How many pairs of rows, eight rows apart, a matrix has. Each group of sixteen words comes
    /// from one pair.
    spec fn pairs(self) -> int {
        self.n as int / 2
    }

    /// How many groups of sixteen words a matrix has.
    spec fn sixteens(self) -> int {
        self.k as int / 64 * self.pairs()
    }
}

/// Writes sixteen words of matrix `x`, whose bytes in `src` and whose form in `dst` both begin at
/// `base`. They come from pair of rows `at.0` in column of tiles `at.1`. The pair's upper row
/// begins at byte `row`.
#[inline(always)]
fn lay_sixteen(
    src: &[u8],
    s: &Shape,
    x: Ghost<int>,
    base: usize,
    row: usize,
    at: (u64, u64),
    dst: &mut [u8],
)
    requires
        s.wf(),
        0 <= x@,
        2 * base == x@ * s.codes(),
        2 * base + s.codes() <= 2 * src@.len(),
        old(dst)@.len() == src@.len(),
        at.0 < s.pairs(),
        at.1 < s.k as int / 64,
        2 * row == 2 * base + upper_row(at.0 as int) * s.k,
    ensures
        only_at(old(dst)@, final(dst)@, base + 64 * (at.1 * s.pairs() + at.0)),
        sixteen_made(src@, *s, base as int, final(dst)@, at.1 * s.pairs() + at.0),
{
    let (first, below, to) = places(s, base, row, at, src.len());
    let (a, b) = (
        vstd::slice::slice_subrange(src, first, first + 32),
        vstd::slice::slice_subrange(src, below, below + 32),
    );
    let more = sixteen(a, b);
    write_at(dst, to, &more);
    proof {
        lemma_sixteen_laid(
            src@,
            *s,
            (x@, base as int),
            (at.0 as int, at.1 as int),
            (a@, b@, more@),
            (old(dst)@, dst@),
        );
    }
}

/// Where sixteen words come from and go to: the position of their bytes in the upper row, that of
/// their bytes in the lower row, and their position in the form. `len` bytes hold the matrices.
#[inline(always)]
fn places(s: &Shape, base: usize, row: usize, at: (u64, u64), len: usize) -> (r: (
    usize,
    usize,
    usize,
))
    requires
        s.wf(),
        2 * base + s.codes() <= 2 * len,
        at.0 < s.pairs(),
        at.1 < s.k as int / 64,
        2 * row == 2 * base + upper_row(at.0 as int) * s.k,
    ensures
        r.0 == base + upper_row(at.0 as int) * s.k / 2 + 32 * at.1,
        r.1 == r.0 + 4 * s.k,
        r.2 == base + 64 * (at.1 * s.pairs() + at.0),
        r.1 + 32 <= len,
        r.2 + 64 <= len,
{
    proof {
        lemma_sixteen_at(s.n as nat, s.k as nat, at.1 as int, at.0 as int);
    }
    let first = row + (32 * at.1) as usize;
    (first, first + (4 * s.k) as usize, form_place(s, base, at, len))
}

/// The position in the form of the sixteen words from pair of rows `at.0` in column of tiles
/// `at.1`.
#[inline(always)]
fn form_place(s: &Shape, base: usize, at: (u64, u64), len: usize) -> (to: usize)
    requires
        s.wf(),
        2 * base + s.codes() <= 2 * len,
        at.0 < s.pairs(),
        at.1 < s.k as int / 64,
    ensures
        to == base + 64 * (at.1 * s.pairs() + at.0),
        to + 64 <= len,
{
    proof {
        lemma_sixteen_at(s.n as nat, s.k as nat, at.1 as int, at.0 as int);
        lemma_mul_nonnegative(at.1 as int, s.pairs());
    }
    let q = at.1 * (s.n / 2) + at.0;
    base + (64 * q) as usize
}

/// `rows` are the two runs of 32 bytes that pair of rows `at.0` of matrix `matrix.0` has in tile
/// `at.1`. The matrix begins at byte `matrix.1` of `b`.
// verus-lint: allow(bytes): the source is host bytes
spec fn read_at(
    b: Seq<u8>,
    s: Shape,
    matrix: (int, int),
    at: (int, int),
    rows: (Seq<u8>, Seq<u8>),
) -> bool {
    let first = matrix.1 + upper_row(at.0) * s.k / 2 + 32 * at.1;
    &&& 0 <= matrix.0 && 0 <= matrix.1 && 2 * matrix.1 == matrix.0 * s.codes() && 2 * matrix.1
        + s.codes() <= 2 * b.len()
    &&& 0 <= at.0 < s.pairs() && 0 <= at.1 < s.k as int / 64
    &&& rows.0 == b.subrange(first, first + 32) && rows.1 == b.subrange(
        first + 4 * s.k,
        first + 4 * s.k + 32,
    )
}

/// The words made from pair of rows `at.0` and tile `at.1`, written at their position, are right
/// there, and nothing else is touched.
proof fn lemma_sixteen_laid(
    b: Seq<u8>,
    s: Shape,
    matrix: (int, int),
    at: (int, int),
    rows: (Seq<u8>, Seq<u8>, Seq<u8>),
    dst: (Seq<u8>, Seq<u8>),
)
    requires
        s.wf(),
        read_at(b, s, matrix, at, (rows.0, rows.1)),
        rows.2.len() == 64,
        forall|j: int| 0 <= j < 16 ==> #[trigger] one_of_sixteen(rows.2, rows.0, rows.1, j),
        0 <= at.1 * s.pairs() + at.0,
        matrix.1 + 64 * (at.1 * s.pairs() + at.0) + 64 <= dst.0.len(),
        put_at(dst.0, dst.1, matrix.1 + 64 * (at.1 * s.pairs() + at.0), rows.2),
    ensures
        only_at(dst.0, dst.1, matrix.1 + 64 * (at.1 * s.pairs() + at.0)),
        sixteen_made(b, s, matrix.1, dst.1, at.1 * s.pairs() + at.0),
{
    let to = matrix.1 + 64 * (at.1 * s.pairs() + at.0);
    assert forall|i: int| 0 <= i < 64 implies #[trigger] rows.2[i] == tiled_byte(
        b,
        s.n as nat,
        s.k as nat,
        to + i,
    ) by {
        assert(one_of_sixteen(rows.2, rows.0, rows.1, i / 4));
        lemma_byte_of_sixteen(b, s, matrix, at, rows, i);
    }
    assert(0 <= matrix.1);
    lemma_put_made(b, s, dst.0, dst.1, to, rows.2);
}

/// Byte `i` of the words made from those rows is the byte of the tiled form at its position.
proof fn lemma_byte_of_sixteen(
    b: Seq<u8>,
    s: Shape,
    matrix: (int, int),
    at: (int, int),
    rows: (Seq<u8>, Seq<u8>, Seq<u8>),
    i: int,
)
    requires
        s.wf(),
        read_at(b, s, matrix, at, (rows.0, rows.1)),
        rows.2.len() == 64,
        0 <= i < 64,
        one_of_sixteen(rows.2, rows.0, rows.1, i / 4),
    ensures
        rows.2[i] == tiled_byte(
            b,
            s.n as nat,
            s.k as nat,
            matrix.1 + 64 * (at.1 * s.pairs() + at.0) + i,
        ),
{
    let (n, k) = (s.n as nat, s.k as nat);
    let ((x, base), (h, c)) = (matrix, at);
    let (q, up, codes) = (c * s.pairs() + h, upper_row(h) * k, x * (n * k));
    lemma_sixteen_at(n, k, c, h);
    lemma_matrix_words(x, base, s);
    let first = base + up / 2 + 32 * c;
    lemma_half_of(up);
    lemma_first_byte((base, up / 2, c), codes, first);
    lemma_first_inside((n * k) as int, (base, up / 2, c), k as int, b.len() as int);
    assert(16 * q % 16 == 0 && 16 * q * 8 < n * k);
    lemma_one_of_sixteen(b, (n, k), x, 16 * q, (first, up + 64 * c), rows, i);
    let words = x * ((n * k) as int / 8);
    assert(4 * (words + 16 * q) + i == base + 64 * q + i);
}

/// A multiple of four is twice its half.
proof fn lemma_half_of(up: int)
    requires
        up % 4 == 0,
    ensures
        2 * (up / 2) == up,
{
    let quarter = up / 4;
    lemma_fundamental_div_mod(up, 4);
    lemma_fundamental_div_mod_converse(up, 2, 2 * quarter, 0);
}

/// The code at which byte `first` begins, for a matrix that begins at code `codes`. `at` holds the
/// matrix's first byte, the offset of its row in bytes, and the column of tiles.
proof fn lemma_first_byte(at: (int, int, int), codes: int, first: int)
    requires
        2 * at.0 == codes,
        first == at.0 + at.1 + 32 * at.2,
    ensures
        2 * first == codes + (2 * at.1 + 64 * at.2),
{
}

/// Both runs of 32 bytes end inside the matrix of `one` codes, and so inside the `len` bytes.
proof fn lemma_first_inside(one: int, at: (int, int, int), k: int, len: int)
    requires
        0 <= at.0 && 0 <= at.1 && 0 <= at.2 && 0 <= k,
        2 * at.1 + 64 * at.2 + 8 * k + 64 <= one,
        2 * at.0 + one <= 2 * len,
    ensures
        0 <= at.0 + at.1 + 32 * at.2,
        2 * (at.0 + at.1 + 32 * at.2) + 8 * k + 64 <= 2 * len,
{
}

/// Bytes that are right for position `at` are right in `got` once they are written there.
proof fn lemma_put_made(b: Seq<u8>, s: Shape, was: Seq<u8>, got: Seq<u8>, at: int, more: Seq<u8>)
    requires
        put_at(was, got, at, more),
        0 <= at,
        at + 64 <= was.len(),
        forall|i: int|
            0 <= i < 64 ==> #[trigger] more[i] == tiled_byte(b, s.n as nat, s.k as nat, at + i),
    ensures
        only_at(was, got, at),
        made(b, s, got, at, at + 64),
{
    hide(tiled_byte);
    reveal(put_at);
    reveal(only_at);
    reveal(made);
    assert forall|y: int| at <= y < at + 64 implies #[trigger] got[y] == tiled_byte(
        b,
        s.n as nat,
        s.k as nat,
        y,
    ) by {
        assert(more[y - at] == tiled_byte(b, s.n as nat, s.k as nat, at + (y - at)));
    }
}

/// The form of matrix `x` begins after four bytes for each word of the matrices before it.
proof fn lemma_matrix_words(x: int, base: int, s: Shape)
    requires
        s.wf(),
        0 <= x,
        2 * base == x * s.codes(),
    ensures
        base == 4 * (x * (s.codes() / 8)),
{
    lemma_whole(s.n as nat, s.k as nat);
    lemma_matrix_start(x, s.codes(), s.codes() / 8);
}

/// Writes `more` at position `at`.
#[inline(always)]
fn write_at(dst: &mut [u8], at: usize, more: &[u8; 64])
    requires
        at + 64 <= old(dst)@.len(),
    ensures
        put_at(old(dst)@, final(dst)@, at as int, more@),
{
    let (_, behind) = dst.split_at_mut(at);
    let (here, _) = behind.split_at_mut(64);
    here.copy_from_slice(vstd::array::array_as_slice(more));
    proof {
        reveal(put_at);
    }
}

/// The first byte of the upper row of pair `h`.
fn upper_at(s: &Shape, base: usize, h: u64, len: usize) -> (row: usize)
    requires
        s.wf(),
        2 * base + s.codes() <= 2 * len,
        h < s.pairs(),
    ensures
        2 * row == 2 * base + upper_row(h as int) * s.k,
{
    hide(upper_row);
    proof {
        lemma_sixteens(s.n as nat, s.k as nat);
        lemma_sixteen_at(s.n as nat, s.k as nat, 0, h as int);
    }
    base + (upper_row_of(h) * s.k / 2) as usize
}

/// Writes the words of matrix `x` that come from its pair of rows `h`.
fn lay_rows(src: &[u8], s: &Shape, x: Ghost<int>, base: usize, h: u64, dst: &mut [u8])
    requires
        s.wf(),
        0 <= x@,
        2 * base == x@ * s.codes(),
        2 * base + s.codes() <= 2 * src@.len(),
        old(dst)@.len() == src@.len(),
        h < s.pairs(),
        laid_to(src@, *s, base as int, old(dst)@, (h as int, 0)),
    ensures
        final(dst)@.len() == src@.len(),
        laid_to(src@, *s, base as int, final(dst)@, (h + 1, 0)),
{
    let row = upper_at(s, base, h, src.len());
    proof {
        lemma_sixteens(s.n as nat, s.k as nat);
    }
    let tiles = s.k / 64;
    let mut c: u64 = 0;
    while c < tiles
        invariant
            c <= tiles,
            tiles == s.k as int / 64,
            s.wf(),
            0 <= x@,
            2 * base == x@ * s.codes(),
            2 * base + s.codes() <= 2 * src@.len(),
            s.codes() == 128 * s.sixteens(),
            dst@.len() == src@.len(),
            h < s.pairs(),
            2 * row == 2 * base + upper_row(h as int) * s.k,
            laid_to(src@, *s, base as int, dst@, (h as int, c as int)),
        decreases tiles - c,
    {
        let ghost was = dst@;
        lay_sixteen(src, s, x, base, row, (h, c), dst);
        proof {
            lemma_laid_more(src@, *s, base as int, was, dst@, (h as int, c as int));
        }
        c += 1;
    }
    proof {
        lemma_laid_ends(src@, *s, base as int, dst@, h as int);
    }
}

/// Writes the form of matrix `x`, whose bytes in `src` and whose form in `dst` both begin at
/// `base`.
fn lay_matrix(src: &[u8], s: &Shape, x: Ghost<int>, base: usize, dst: &mut [u8])
    requires
        s.wf(),
        0 <= x@,
        2 * base == x@ * s.codes(),
        2 * base + s.codes() <= 2 * src@.len(),
        old(dst)@.len() == src@.len(),
        made(src@, *s, old(dst)@, 0, base as int),
    ensures
        final(dst)@.len() == src@.len(),
        made(src@, *s, final(dst)@, 0, base + s.codes() / 2),
{
    proof {
        lemma_sixteens(s.n as nat, s.k as nat);
        lemma_laid_ends(src@, *s, base as int, dst@, 0);
    }
    let pairs = s.n / 2;
    let mut h: u64 = 0;
    while h < pairs
        invariant
            h <= pairs,
            pairs == s.pairs(),
            s.wf(),
            0 <= x@,
            2 * base == x@ * s.codes(),
            2 * base + s.codes() <= 2 * src@.len(),
            dst@.len() == src@.len(),
            laid_to(src@, *s, base as int, dst@, (h as int, 0)),
        decreases pairs - h,
    {
        lay_rows(src, s, x, base, h, dst);
        h += 1;
    }
    proof {
        lemma_laid_ends(src@, *s, base as int, dst@, 0);
    }
}

/// Byte `i` of the sixteen words from `word` on is that of the tiled form. The first run of 32
/// bytes begins at byte `at.0`, which holds code `at.1` of the matrix. `rows` are the two runs and
/// the words made from them.
proof fn lemma_one_of_sixteen(
    b: Seq<u8>,
    sizes: (nat, nat),
    x: int,
    word: int,
    at: (int, int),
    rows: (Seq<u8>, Seq<u8>, Seq<u8>),
    i: int,
)
    requires
        whole_tiles(sizes.0, sizes.1),
        0 <= x,
        0 <= word,
        word % 16 == 0,
        word * 8 < sizes.0 * sizes.1,
        0 <= i < 64,
        at.1 == row_from(sizes.0, word) * sizes.1 + column_from(sizes.0, word),
        2 * at.0 == x * (sizes.0 * sizes.1) + at.1,
        0 <= at.0,
        2 * at.0 + 8 * sizes.1 + 64 <= 2 * b.len(),
        rows.0 == b.subrange(at.0, at.0 + 32),
        rows.1 == b.subrange(at.0 + 4 * sizes.1, at.0 + 4 * sizes.1 + 32),
        rows.2.len() == 64,
        one_of_sixteen(rows.2, rows.0, rows.1, i / 4),
    ensures
        rows.2[i] == tiled_byte(
            b,
            sizes.0,
            sizes.1,
            4 * (x * ((sizes.0 * sizes.1) as int / 8) + word) + i,
        ),
{
    let (n, k) = sizes;
    let j = i / 4;
    lemma_sixteen(n, k, word, j);
    lemma_sixteen_inside(n, k, word);
    let first = at.1 + under(k, j) + (j % 4 / 2 * 32 + j / 4 * 4);
    let s = (x * (n * k) + first) / 2;
    let four = rows.2.subrange(4 * j, 4 * j + 4);
    let c = j % 4 / 2 * 16 + j / 4 * 2;
    assert(s == at.0 + c + (if j % 2 == 0 {
        0
    } else {
        4 * k
    }));
    lemma_four_sources(b, k, at.0, rows, j);
    lemma_word_bytes(b, n, k, x, word + j, first, four);
    let words = x * ((n * k) as int / 8);
    assert(four[i % 4] == rows.2[i]);
    assert(four[i % 4] == tiled_byte(b, n, k, 4 * (words + (word + j)) + i % 4));
    assert(4 * (words + (word + j)) + i % 4 == 4 * (words + word) + i);
}

/// The four bytes of the file that word `j` of the sixteen is made from. The two runs begin at byte
/// `at` and `4 k` bytes after it.
proof fn lemma_four_sources(b: Seq<u8>, k: nat, at: int, rows: (Seq<u8>, Seq<u8>, Seq<u8>), j: int)
    requires
        0 <= j < 16,
        0 <= at,
        at + 4 * k + 32 <= b.len(),
        rows.0 == b.subrange(at, at + 32),
        rows.1 == b.subrange(at + 4 * k, at + 4 * k + 32),
        one_of_sixteen(rows.2, rows.0, rows.1, j),
    ensures
        ({
            let s = at + (j % 4 / 2 * 16 + j / 4 * 2) + (if j % 2 == 0 {
                0
            } else {
                4 * k
            });
            is_word_of(rows.2.subrange(4 * j, 4 * j + 4), seq![b[s], b[s + 1], b[s + 8], b[s + 9]])
        }),
{
    reveal(one_of_sixteen);
    let c = j % 4 / 2 * 16 + j / 4 * 2;
    if j % 2 == 0 {
        let s = at + c;
        assert(bytes_at(rows.0, c) =~= seq![b[s], b[s + 1], b[s + 8], b[s + 9]]);
    } else {
        let s = at + c + 4 * k;
        assert(bytes_at(rows.1, c) =~= seq![b[s], b[s + 1], b[s + 8], b[s + 9]]);
    }
}

/// **Writes the codes of `experts` matrices of `n` rows of `k`, laid out in tiles, to `dst`**,
/// replacing what it held. The result is `None`, with `dst` unspecified, unless the matrices
/// consist of whole tiles, there is at least one, and `src` holds their codes and nothing else.
pub fn codes_into(src: &[u8], n: u64, k: u64, experts: u64, dst: &mut Vec<u8>) -> (r: Option<()>)
    ensures
        r is Some ==> whole_tiles(n as nat, k as nat) && experts >= 1 && 2 * src@.len() == experts
            * (n * k) && final(dst)@.len() == src@.len(),
        r is Some ==> forall|y: int|
            0 <= y < src@.len() ==> #[trigger] final(dst)@[y] == tiled_byte(
                src@,
                n as nat,
                k as nat,
                y,
            ),
        whole_tiles(n as nat, k as nat) && experts >= 1 && 2 * src@.len() == experts * (n * k) && 2
            * src@.len() <= u64::MAX ==> r is Some,
{
    *dst = vec![0u8; src.len()];
    codes_over(src, n, k, experts, dst.as_mut_slice())
}

/// [`codes_into`] for a slice `dst` that must be as long as `src`; with another length the result
/// is `None` too.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
pub(crate) fn codes_over(src: &[u8], n: u64, k: u64, experts: u64, dst: &mut [u8]) -> (r: Option<
    (),
>)
    ensures
        final(dst)@.len() == old(dst)@.len(),
        r is Some ==> whole_tiles(n as nat, k as nat) && experts >= 1 && 2 * src@.len() == experts
            * (n * k) && final(dst)@.len() == src@.len(),
        r is Some ==> forall|y: int|
            0 <= y < src@.len() ==> #[trigger] final(dst)@[y] == tiled_byte(
                src@,
                n as nat,
                k as nat,
                y,
            ),
        whole_tiles(n as nat, k as nat) && experts >= 1 && 2 * src@.len() == experts * (n * k) && 2
            * src@.len() <= u64::MAX && old(dst)@.len() == src@.len() ==> r is Some,
{
    proof {
        if whole_tiles(n as nat, k as nat) && experts >= 1 && 2 * src@.len() == experts * (n * k)
            && 2 * src@.len() <= u64::MAX {
            // One matrix has no more codes than all of them.
            vstd::arithmetic::mul::lemma_mul_inequality(1, experts as int, (n * k) as int);
        }
    }
    if n == 0 || k == 0 || experts == 0 || n % 64 != 0 || k % 64 != 0 {
        return None;
    }
    let codes = n.checked_mul(k)?;
    let s = Shape { n, k };
    let all = experts.checked_mul(codes)?;
    let len = src.len();
    if all % 2 != 0 || len as u64 != all / 2 || dst.len() != len {
        return None;
    }
    lay_all(src, &s, experts, dst);
    proof {
        reveal(made);
    }
    Some(())
}

/// Writes the form of all `experts` matrices of `src` to `dst`.
fn lay_all(src: &[u8], s: &Shape, experts: u64, dst: &mut [u8])
    requires
        s.wf(),
        2 * src@.len() == experts * s.codes(),
        old(dst)@.len() == src@.len(),
    ensures
        final(dst)@.len() == src@.len(),
        made(src@, *s, final(dst)@, 0, src@.len() as int),
{
    hide(whole_tiles);
    hide(tiled_byte);
    let len = src.len();
    let half = s.n * s.k / 2;
    let mut x: u64 = 0;
    let mut base: usize = 0;
    proof {
        lemma_whole(s.n as nat, s.k as nat);
        reveal(made);
    }
    while x < experts
        invariant
            x <= experts,
            s.wf(),
            len == src@.len(),
            2 * half == s.codes(),
            2 * len == experts * s.codes(),
            2 * base == x * s.codes(),
            dst@.len() == len,
            made(src@, *s, dst@, 0, base as int),
        decreases experts - x,
    {
        proof {
            lemma_next_matrix(x as int, experts as int, s.codes());
        }
        assert(base + half <= len);
        lay_matrix(src, s, Ghost(x as int), base, dst);
        base += half as usize;
        x += 1;
    }
}

/// Matrix `x` of `experts` ends inside them all, and the next one begins right after it.
proof fn lemma_next_matrix(x: int, experts: int, codes: int)
    requires
        0 <= x < experts,
        0 <= codes,
    ensures
        0 <= x * codes,
        x * codes + codes <= experts * codes,
        (x + 1) * codes == x * codes + codes,
{
    lemma_block(x as nat, experts as nat, codes as nat);
    lemma_mul_nonnegative(x, codes);
}

/// `got` is `was` followed by the first scales of the stored form of `src`, each less by `shift`.
#[verifier::opaque]
// verus-lint: allow(bytes): the source is host bytes
spec fn scales_made(
    src: Seq<u8>,
    n: nat,
    groups: nat,
    shift: u8,
    was: Seq<u8>,
    got: Seq<u8>,
) -> bool {
    &&& got.len() >= was.len()
    &&& forall|y: int| 0 <= y < was.len() ==> #[trigger] got[y] == was[y]
    &&& forall|q: int|
        0 <= q < got.len() - was.len() ==> #[trigger] got[was.len() + q] == scale_less(
            src[scale_from(n, groups, q)] as int,
            shift as nat,
        )
}

/// Stored scale `i` of block `g`: its number among all stored scales, and its position in the file.
proof fn lemma_scale_place(n: int, groups: int, g: int, i: int)
    requires
        n >= 64,
        n % 64 == 0,
        0 <= g < groups,
        0 <= i < n,
    ensures
        0 <= lane(i) < n,
        scale_from(n as nat, groups as nat, g * n + i) == lane(i) * groups + g,
        0 <= lane(i) * groups + g < n * groups,
        lane(i) * groups + groups <= n * groups,
        g * n + n <= n * groups,
        (g + 1) * n == g * n + n,
        0 <= g * n,
{
    let row = lane(i);
    lemma_lane(n, i);
    lemma_block(row as nat, n as nat, groups as nat);
    lemma_mul_nonnegative(row, groups);
    lemma_block(g as nat, groups as nat, n as nat);
    lemma_mul_nonnegative(g, n);
    lemma_mul_is_commutative(groups, n);
    lemma_fundamental_div_mod_converse(g * n + i, n, g, i);
}

/// The scale `b` less by `shift`, or 0 for a byte that is no scale.
fn less(b: u8, shift: u8) -> (r: u8)
    ensures
        r == scale_less(b as int, shift as nat),
{
    if b > shift && (b - shift) as u64 <= SCALES {
        b - shift
    } else {
        0
    }
}

/// Appends the scales of block `g` to `dst`.
fn push_block(
    src: &[u8],
    n: usize,
    groups: usize,
    shift: u8,
    g: usize,
    was: Ghost<Seq<u8>>,
    dst: &mut Vec<u8>,
)
    requires
        n >= 64,
        n % 64 == 0,
        g < groups,
        src@.len() == n * groups,
        old(dst)@.len() == was@.len() + g * n,
        scales_made(src@, n as nat, groups as nat, shift, was@, old(dst)@),
    ensures
        final(dst)@.len() == old(dst)@.len() + n && scales_made(
            src@,
            n as nat,
            groups as nat,
            shift,
            was@,
            final(dst)@,
        ),
{
    let len = src.len();
    let mut i = 0usize;
    while i < n
        invariant
            n >= 64,
            n % 64 == 0,
            g < groups,
            i <= n,
            len == src@.len(),
            len == n * groups,
            dst@.len() == was@.len() + g * n + i,
            scales_made(src@, n as nat, groups as nat, shift, was@, dst@),
        decreases n - i,
    {
        proof {
            lemma_scale_place(n as int, groups as int, g as int, i as int);
        }
        let at = (i / 64 * 64 + i % 8 * 8 + i % 64 / 8) * groups + g;
        let ghost before = dst@;
        dst.push(less(src[at], shift));
        proof {
            reveal(scales_made);
            let w = was@.len();
            assert forall|q: int| 0 <= q < dst@.len() - w implies #[trigger] dst@[w + q]
                == scale_less(
                src@[scale_from(n as nat, groups as nat, q)] as int,
                shift as nat,
            ) by {
                if q < before.len() - w {
                    assert(dst@[w + q] == before[w + q]);
                }
            }
            assert forall|y: int| 0 <= y < w implies #[trigger] dst@[y] == was@[y] by {
                assert(before[y] == was@[y]);
            }
        }
        i += 1;
    }
}

/// **Appends one expert's scales to `dst`, in the order that the product reads.** `src` has
/// `groups` scales for each of `n` rows. Stored scale `q` is scale `scale_from(q)` of the file,
/// less by `shift`. A byte that is no scale is written as 0, which is no scale either.
///
/// The result is `false`, with nothing appended, if the number of rows is not a positive multiple
/// of 64, there are no scales, `coral/fp4-scales` does not take the shift, or `src` has any other
/// number of bytes than the scales need.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
pub fn scales_into(src: &[u8], n: usize, groups: usize, shift: u8, dst: &mut Vec<u8>) -> (r: bool)
    ensures
        r == (n >= 64 && n % 64 == 0 && groups >= 1 && shift + SCALES < 255 && src@.len() == n
            * groups),
        r ==> final(dst)@.len() == old(dst)@.len() + src@.len() && forall|q: int|
            0 <= q < src@.len() ==> #[trigger] final(dst)@[old(dst)@.len() + q] == scale_less(
                src@[scale_from(n as nat, groups as nat, q)] as int,
                shift as nat,
            ),
        r ==> forall|y: int| 0 <= y < old(dst)@.len() ==> #[trigger] final(dst)@[y] == old(dst)@[y],
{
    let len = src.len();
    match n.checked_mul(groups) {
        Some(all) if all == len && n >= 64 && n % 64 == 0 && groups >= 1 && (shift as u64) < 255
            - SCALES => (),
        _ => return false,
    }
    let ghost was = dst@;
    proof {
        reveal(scales_made);
    }
    let mut g = 0usize;
    while g < groups
        invariant
            g <= groups,
            n >= 64,
            n % 64 == 0,
            src@.len() == n * groups,
            dst@.len() == was.len() + g * n,
            scales_made(src@, n as nat, groups as nat, shift, was, dst@),
        decreases groups - g,
    {
        proof {
            lemma_scale_place(n as int, groups as int, g as int, 0);
        }
        push_block(src, n, groups, shift, g, Ghost(was), dst);
        g += 1;
    }
    proof {
        reveal(scales_made);
        lemma_mul_is_commutative(groups as int, n as int);
    }
    true
}

} // verus!
#[cfg(test)]
mod golden;
#[cfg(test)]
mod tests;
