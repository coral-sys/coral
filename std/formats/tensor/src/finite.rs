//! Whether every number in an array of cells is finite. A floating-point number with 8 exponent
//! bits is not finite exactly when they are all ones. In both formats read here these bits lie in
//! the cell's last two bytes: the lower 7 bits of the last one and the top bit of the one before.
//! So one loop serves both. A server checks every number of its weights with it as it starts, so
//! the loop takes those two bytes as one 16-bit word, in blocks of a fixed size. The compiler can
//! vectorize that, and the check then runs about as fast as memory can be read.
#[cfg(verus_keep_ghost)]
use crate::numeric::{bits_of, float_in, lemma_four_bytes, lemma_two_bytes};
use coral_math::field::FieldLayout;
#[cfg(verus_keep_ghost)]
use coral_math::field::{exp_field};
use coral_plan_ir::plugin::codec::Finite;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::{cell_at, cells_finite};
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod,
    mul::{lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add},
    power2::{lemma2_to64, pow2},
};
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// The last two bytes of a cell, `lo` and `hi`, are not those of an infinity or a NaN.
spec fn exponent_ok(lo: u8, hi: u8) -> bool {
    !(hi % 128 == 127 && lo >= 128)
}

/// `exponent_ok`, executable.
fn finite_end(lo: u8, hi: u8) -> (ok: bool)
    ensures
        ok == exponent_ok(lo, hi),
{
    !(hi % 128 == 127 && lo >= 128)
}

/// Cell `k` of `bytes`, `n` bytes each, does not end as an infinity or a NaN does.
spec fn end_ok(bytes: Seq<u8>, n: int, k: int) -> bool {
    exponent_ok(bytes[n * k + n - 2], bytes[n * k + n - 1])
}

/// No cell from `a` up to `b` ends as an infinity or a NaN does.
spec fn ends_ok(bytes: Seq<u8>, n: int, a: int, b: int) -> bool {
    forall|k: int| a <= k < b ==> #[trigger] end_ok(bytes, n, k)
}

/// The bytes in one block. With a constant length the compiler can drop the bounds checks and
/// vectorize the loop.
const BLOCK: usize = 4096;

/// The number of `n`-byte cells in a block.
spec fn in_block(n: int) -> int {
    if n == 2 {
        2048
    } else {
        1024
    }
}

/// Adding the lowest exponent bit's place value to the masked exponent gives exactly `0x8000` when
/// the exponent bits are all ones, and less otherwise. So bit 15 of `seen` records whether any such
/// word was met.
proof fn lemma_word(lo: u8, hi: u8, seen: u16)
    ensures
        ((lo as u16 | (hi as u16) << 8) & 0x7f80) + 0x80 <= 0x8000,
        (seen | (((lo as u16 | (hi as u16) << 8) & 0x7f80) + 0x80) as u16) < 0x8000 <==> seen
            < 0x8000 && exponent_ok(lo, hi),
{
    let w = lo as u16 | (hi as u16) << 8;
    assert((w & 0x7f80) <= 0x7f80) by (bit_vector);
    assert((w & 0x7f80) == 0x7f80 <==> hi % 128 == 127 && lo >= 128) by (bit_vector)
        requires
            w == lo as u16 | (hi as u16) << 8,
    ;
    let one = add(w & 0x7f80, 0x80);
    assert((seen | one) < 0x8000 <==> seen < 0x8000 && (w & 0x7f80) != 0x7f80) by (bit_vector)
        requires
            one == add(w & 0x7f80, 0x80),
    ;
}

/// Whether no cell of the block, `N` bytes each, ends as an infinity or a NaN does.
fn block_finite<const N: usize>(s: &[u8]) -> (ok: bool)
    requires
        N == 2 || N == 4,
        s@.len() == BLOCK,
    ensures
        ok <==> ends_ok(s@, N as int, 0, in_block(N as int)),
{
    let count: usize = if N == 2 {
        2048
    } else {
        1024
    };
    // Tells the compiler the length, which the precondition already gives.
    if s.len() != BLOCK {
        return false;
    }
    assert(s@.len() == N * count);
    // Bit 15 is set once a word was met whose exponent bits are all ones.
    let mut seen: u16 = 0;
    let mut i: usize = 0;
    while i < count
        invariant
            N == 2 || N == 4,
            count == in_block(N as int),
            s@.len() == BLOCK == N * count,
            i <= count,
            seen < 0x8000 <==> ends_ok(s@, N as int, 0, i as int),
        decreases count - i,
    {
        proof {
            lemma_cell(s@, N as nat, count as int, i as int);
        }
        let (lo, hi) = (s[N * i + (N - 2)], s[N * i + (N - 1)]);
        proof {
            lemma_word(lo, hi, seen);
            assert(end_ok(s@, N as int, i as int) == exponent_ok(lo, hi));
        }
        seen |= ((lo as u16 | (hi as u16) << 8) & 0x7f80) + 0x80;
        i += 1;
    }
    seen < 0x8000
}

/// The cells of the block that starts at cell `e` of `bytes` are the array's cells from `e` on.
proof fn lemma_block(bytes: Seq<u8>, n: int, e: int)
    requires
        n == 2 || n == 4,
        0 <= e,
        n * e + BLOCK <= bytes.len(),
    ensures
        n * (e + in_block(n)) == n * e + BLOCK,
        ends_ok(bytes.subrange(n * e, n * e + BLOCK), n, 0, in_block(n)) <==> ends_ok(
            bytes,
            n,
            e,
            e + in_block(n),
        ),
{
    let (s, m) = (bytes.subrange(n * e, n * e + BLOCK), in_block(n));
    lemma_mul_is_distributive_add(n, e, m);
    assert forall|k: int| 0 <= k < m implies #[trigger] end_ok(s, n, k) == end_ok(
        bytes,
        n,
        e + k,
    ) by {
        lemma_mul_is_distributive_add(n, e, k);
        lemma_mul_inequality(k + 1, m, n);
        lemma_mul_is_commutative(n, k + 1);
        lemma_mul_is_commutative(n, m);
        lemma_mul_is_distributive_add(n, k, 1);
        vstd::arithmetic::mul::lemma_mul_nonnegative(n, k);
    }
    if ends_ok(s, n, 0, m) {
        assert forall|j: int| e <= j < e + m implies #[trigger] end_ok(bytes, n, j) by {
            assert(end_ok(s, n, j - e));
        }
    }
}

/// The answer of a format that has this check.
fn answer(ok: bool) -> (r: Finite)
    ensures
        r is Yes <==> ok,
{
    if ok {
        Finite::Yes
    } else {
        Finite::No
    }
}

/// Cell `e` is `n` bytes from byte `n * e` on, all in the array.
pub(crate) proof fn lemma_cell(bytes: Seq<u8>, n: nat, count: int, e: int)
    requires
        0 < n,
        0 <= e < count,
        bytes.len() == n * count,
    ensures
        n * e + n <= bytes.len(),
        n * (e + 1) == n * e + n,
        cell_at(bytes, n, e).len() == n,
        forall|i: int| 0 <= i < n ==> #[trigger] cell_at(bytes, n, e)[i] == bytes[n * e + i],
{
    lemma_mul_is_distributive_add(n as int, e, 1);
    lemma_mul_is_commutative(n as int, e + 1);
    lemma_mul_is_commutative(n as int, count);
    lemma_mul_inequality(e + 1, count, n as int);
    vstd::arithmetic::mul::lemma_mul_nonnegative(n as int, e);
}

/// When a part of a cell is left over, the bytes are not whole cells, so `cells_finite` does not
/// hold.
pub(crate) proof fn lemma_part_cell(bytes: Seq<u8>, n: nat, read: spec_fn(Seq<u8>) -> Scalar)
    requires
        0 < n,
        bytes.len() as int % n as int != 0,
    ensures
        !cells_finite(bytes, n, read),
{
    reveal(cells_finite);
    lemma_fundamental_div_mod(bytes.len() as int, n as int);
}

/// Cell `e` of `count` does not hold a finite number, so `cells_finite` does not hold.
pub(crate) proof fn lemma_bad_cell(
    bytes: Seq<u8>,
    n: nat,
    count: int,
    read: spec_fn(Seq<u8>) -> Scalar,
    e: int,
)
    requires
        0 < n,
        0 <= e < count,
        bytes.len() == n * count,
        !(read(cell_at(bytes, n, e)) is Finite),
    ensures
        !cells_finite(bytes, n, read),
{
    reveal(cells_finite);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(count, n as int);
    lemma_mul_is_commutative(n as int, count);
    assert(bytes.len() as int / n as int == count);
}

/// When not all cells from `a` up to `b` end as finite numbers do, a cell that does not.
proof fn lemma_bad_end(bytes: Seq<u8>, n: int, a: int, b: int) -> (k: int)
    requires
        !ends_ok(bytes, n, a, b),
    ensures
        a <= k < b,
        !end_ok(bytes, n, k),
{
    choose|k: int| a <= k < b && !end_ok(bytes, n, k)
}

/// If `n e` bytes are at most `n count` bytes, `e` cells are at most `count`.
proof fn lemma_cells_left(n: int, e: int, count: int)
    requires
        0 < n,
        n * e <= n * count,
    ensures
        e <= count,
{
    if e > count {
        vstd::arithmetic::mul::lemma_mul_strict_inequality(count, e, n);
        lemma_mul_is_commutative(n, e);
        lemma_mul_is_commutative(n, count);
    }
}

/// When every cell ends as a finite number does, every cell is one.
proof fn lemma_ends_finite(
    bytes: Seq<u8>,
    n: nat,
    count: int,
    l: FieldLayout,
    read: spec_fn(Seq<u8>) -> Scalar,
)
    requires
        n == 2 || n == 4,
        l.exp_bits == 8,
        l.man_bits == 8 * n - 9,
        l.special is Ieee,
        forall|c: Seq<u8>| c.len() == n ==> #[trigger] read(c) == float_in(l, n, c),
        0 <= count,
        bytes.len() == n * count,
        ends_ok(bytes, n as int, 0, count),
    ensures
        cells_finite(bytes, n, read),
{
    reveal(cells_finite);
    lemma_mul_is_commutative(n as int, count);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(count, n as int);
    assert forall|k: int| 0 <= k < count implies read(
        #[trigger] cell_at(bytes, n, k),
    ) is Finite by {
        lemma_cell(bytes, n, count, k);
        assert(end_ok(bytes, n as int, k));
        lemma_exponent(l, cell_at(bytes, n, k));
    }
}

/// When a cell ends as an infinity or a NaN does, not every cell is a finite number.
proof fn lemma_ends_not_finite(
    bytes: Seq<u8>,
    n: nat,
    count: int,
    l: FieldLayout,
    read: spec_fn(Seq<u8>) -> Scalar,
)
    requires
        n == 2 || n == 4,
        l.exp_bits == 8,
        l.man_bits == 8 * n - 9,
        l.special is Ieee,
        forall|c: Seq<u8>| c.len() == n ==> #[trigger] read(c) == float_in(l, n, c),
        bytes.len() == n * count,
        !ends_ok(bytes, n as int, 0, count),
    ensures
        !cells_finite(bytes, n, read),
{
    let bad = lemma_bad_end(bytes, n as int, 0, count);
    lemma_cell(bytes, n, count, bad);
    lemma_exponent(l, cell_at(bytes, n, bad));
    lemma_bad_cell(bytes, n, count, read, bad);
}

/// Checks the whole blocks of `bytes`, `n` bytes a cell: how many cells they hold, and whether each
/// ends as a finite number does.
fn blocks_finite(bytes: &[u8], n: usize, count: Ghost<int>) -> (r: (usize, bool))
    requires
        n == 2 || n == 4,
        bytes@.len() == n * count@,
    ensures
        r.0 <= count@,
        n * r.0 <= bytes@.len(),
        r.1 <==> ends_ok(bytes@, n as int, 0, r.0 as int),
{
    let mut ok = true;
    let mut e: usize = 0;
    let mut at: usize = 0;
    proof {
        lemma_cells_left(n as int, 0, count@);
    }
    while bytes.len() - at >= BLOCK
        invariant
            n == 2 || n == 4,
            at == n * e,
            e <= count@,
            at <= bytes@.len() == n * count@,
            ok <==> ends_ok(bytes@, n as int, 0, e as int),
        decreases bytes@.len() - at,
    {
        assert(bytes.len() == bytes@.len());
        proof {
            lemma_block(bytes@, n as int, e as int);
            lemma_cells_left(n as int, e + in_block(n as int), count@);
        }
        let s = slice_subrange(bytes, at, at + BLOCK);
        let (good, cells) = if n == 2 {
            (block_finite::<2>(s), 2048)
        } else {
            (block_finite::<4>(s), 1024)
        };
        proof {
            lemma_ends_joined(bytes@, n as int, e as int, e + cells);
        }
        ok = ok && good;
        e += cells;
        at += BLOCK;
    }
    (e, ok)
}

/// The cells up to `b` end as finite numbers do when those up to `a` do and those from `a` to `b`
/// do.
proof fn lemma_ends_joined(bytes: Seq<u8>, n: int, a: int, b: int)
    requires
        0 <= a <= b,
    ensures
        ends_ok(bytes, n, 0, b) <==> ends_ok(bytes, n, 0, a) && ends_ok(bytes, n, a, b),
{
}

/// Whether every cell of `bytes`, `n` bytes each, is a finite number of layout `l`. `read` reads a
/// cell in that layout.
pub(crate) fn exponents_finite(
    bytes: &[u8],
    n: usize,
    l: Ghost<FieldLayout>,
    read: Ghost<spec_fn(Seq<u8>) -> Scalar>,
) -> (r: Finite)
    requires
        n == 2 || n == 4,
        l@.exp_bits == 8,
        l@.man_bits == 8 * n - 9,
        l@.special is Ieee,
        forall|c: Seq<u8>| c.len() == n ==> #[trigger] (read@)(c) == float_in(l@, n as nat, c),
    ensures
        r is Yes ==> cells_finite(bytes@, n as nat, read@),
        r is No ==> !cells_finite(bytes@, n as nat, read@),
{
    let count = bytes.len() / n;
    let rest = bytes.len() % n;
    if rest != 0 {
        proof {
            lemma_part_cell(bytes@, n as nat, read@);
        }
        return Finite::No;
    }
    proof {
        lemma_fundamental_div_mod(bytes@.len() as int, n as int);
    }
    let (mut e, mut ok) = blocks_finite(bytes, n, Ghost(count as int));
    let mut at: usize = n * e;
    while e < count
        invariant
            n == 2 || n == 4,
            e <= count,
            at == n * e,
            bytes@.len() == n * count,
            ok <==> ends_ok(bytes@, n as int, 0, e as int),
        decreases count - e,
    {
        proof {
            lemma_cell(bytes@, n as nat, count as int, e as int);
        }
        assert(bytes.len() == bytes@.len());
        let (lo, hi) = (bytes[at + (n - 2)], bytes[at + (n - 1)]);
        assert(end_ok(bytes@, n as int, e as int) == exponent_ok(lo, hi));
        if !finite_end(lo, hi) {
            ok = false;
        }
        e += 1;
        at += n;
    }
    proof {
        if ok {
            lemma_ends_finite(bytes@, n as nat, count as int, l@, read@);
        } else {
            lemma_ends_not_finite(bytes@, n as nat, count as int, l@, read@);
        }
    }
    answer(ok)
}

/// Whether `bytes` is whole cells of `n` bytes, for a format that reads every cell as a finite
/// number.
pub(crate) fn whole_cells(bytes: &[u8], n: usize, read: Ghost<spec_fn(Seq<u8>) -> Scalar>) -> (r:
    Finite)
    requires
        n == 1 || n == 4 || n == 8,
        forall|c: Seq<u8>| c.len() == n ==> #[trigger] (read@)(c) is Finite,
    ensures
        r is Yes ==> cells_finite(bytes@, n as nat, read@),
        r is No ==> !cells_finite(bytes@, n as nat, read@),
{
    let rest = bytes.len() % n;
    let ok = rest == 0;
    proof {
        lemma_fundamental_div_mod(bytes@.len() as int, n as int);
        if ok {
            reveal(cells_finite);
            assert forall|k: int| 0 <= k < bytes@.len() as int / n as int implies (read@)(
                #[trigger] cell_at(bytes@, n as nat, k),
            ) is Finite by {
                lemma_cell(bytes@, n as nat, bytes@.len() as int / n as int, k);
            }
        } else {
            lemma_part_cell(bytes@, n as nat, read@);
        }
    }
    answer(ok)
}

/// A cell is a finite number exactly when its exponent bits are not all ones.
proof fn lemma_exponent(l: FieldLayout, c: Seq<u8>)
    requires
        c.len() == 2 || c.len() == 4,
        l.exp_bits == 8,
        l.man_bits == 8 * c.len() - 9,
        l.special is Ieee,
    ensures
        exponent_ok(c[c.len() - 2], c[c.len() - 1]) <==> float_in(l, c.len(), c) is Finite,
{
    lemma2_to64();
    let bits = bits_of(c);
    if c.len() == 2 {
        lemma_two_bytes(c);
        assert(bits / 128 == 2 * c[1] + c[0] / 128);
    } else {
        lemma_four_bytes(c);
        assert(bits / 0x80_0000 == 2 * c[3] + c[2] / 128);
    }
    assert(exponent_ok(c[c.len() - 2], c[c.len() - 1]) <==> exp_field(l, bits) != 255);
}

} // verus!
#[cfg(test)]
mod tests {
    use crate::numeric::{Bf16, F32, I32, U64};
    use coral_plan_ir::plugin::codec::{CodecSpec, Finite};

    fn finite<F: CodecSpec>(bytes: &[u8]) -> bool {
        match F::all_finite(&[], bytes) {
            Finite::Yes => true,
            Finite::No => false,
            Finite::Unsupported => panic!("a plain format checks"),
        }
    }

    #[test]
    fn every_bf16_code_is_judged_as_its_number() {
        for code in 0..=u16::MAX {
            let want = f32::from_bits(u32::from(code) << 16).is_finite();
            assert_eq!(finite::<Bf16>(&code.to_le_bytes()), want, "{code:#06x}");
        }
    }

    #[test]
    fn f32_edges_are_judged_as_their_numbers() {
        for x in [
            0.0,
            -0.0,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            assert_eq!(finite::<F32>(&x.to_le_bytes()), x.is_finite(), "{x}");
        }
        assert!(
            !finite::<F32>(&0x7f80_0001u32.to_le_bytes()),
            "a signalling NaN"
        );
    }

    #[test]
    fn one_bad_cell_or_a_part_of_a_cell_is_refused() {
        let good = [0u8, 0x3f].repeat(100);
        assert!(finite::<Bf16>(&good) && finite::<Bf16>(&[]));
        for at in [0, 57, 99] {
            let mut bad = good.clone();
            bad[2 * at..2 * at + 2].copy_from_slice(&0x7fc0u16.to_le_bytes());
            assert!(!finite::<Bf16>(&bad), "NaN at {at}");
        }
        assert!(!finite::<Bf16>(&good[..199]));
        assert!(finite::<I32>(&[0xff; 8]) && !finite::<I32>(&[0; 6]) && !finite::<U64>(&[0; 12]));
    }

    /// The check goes by blocks of 4,096 bytes and then by single cells. One bad number is found at
    /// the ends of both, for both widths.
    #[test]
    fn a_bad_number_is_found_in_every_block_and_behind_the_last() {
        let good = [0u8, 0x3f].repeat(4096 + 6);
        assert!(finite::<Bf16>(&good) && finite::<F32>(&good));
        for at in [
            0, 4, 2048, 4088, 4092, 4096, 4100, 8184, 8188, 8192, 8196, 8200,
        ] {
            for (own, half) in [(at, true), (at + 2, true), (at + 2, false)] {
                let mut bad = good.clone();
                bad[own..own + 2].copy_from_slice(&0xff80u16.to_le_bytes());
                assert!(
                    if half {
                        !finite::<Bf16>(&bad)
                    } else {
                        !finite::<F32>(&bad)
                    },
                    "at byte {own}"
                );
            }
        }
    }

    /// Every bf16 code among others in a block is judged as it is alone.
    #[test]
    fn every_bf16_code_in_a_block_is_judged_as_its_number() {
        let mut block = [0u8, 0x3f].repeat(2048);
        for code in 0..=u16::MAX {
            let at = 2 * usize::from(code % 2048);
            block[at..at + 2].copy_from_slice(&code.to_le_bytes());
            let want = f32::from_bits(u32::from(code) << 16).is_finite();
            assert_eq!(finite::<Bf16>(&block), want, "{code:#06x}");
            block[at..at + 2].copy_from_slice(&[0, 0x3f]);
        }
    }

    #[test]
    #[ignore = "a measurement, not a check"]
    fn speed() {
        let bytes = [0u8, 0x3f].repeat(1 << 28);
        let start = std::time::Instant::now();
        assert!(std::hint::black_box(finite::<Bf16>(&bytes)));
        println!(
            "speed: {:.2} GB/s",
            bytes.len() as f64 / 1e9 / start.elapsed().as_secs_f64()
        );
    }
}
