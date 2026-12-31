//! **The host functions write what the operators define.** [`crate::humming::tiled_bytes`] is about
//! bytes, and the operators [`crate::humming::tiled`] and [`crate::humming::card_scales`] are about
//! numbers. Here a byte is read as its number, as in a buffer of `coral/u8`, and the two are shown
//! to be equal, position by position. [`tiles_in_place`] and [`card_scales_in_place`] write an
//! operator's whole result from its whole input, for the host kernels that compute that operator of
//! the graph.
use crate::humming::tiled_bytes::{codes_over, scales_into};
#[cfg(verus_keep_ghost)]
use coral_math::even_parts::{lemma_items_at, lemma_part_size};
#[cfg(verus_keep_ghost)]
use coral_collections::parts::{part_end, parts_filled, parts_taken, FillPart as _};
use coral_collections::parts::{items_per_part, PartRunner};
use coral_collections::pieces::BytePieces;
#[cfg(verus_keep_ghost)]
use parts::{is_run_of, lemma_joined, lemma_tiles_behind};
use parts::{ScaleParts, TileParts};
#[cfg(verus_keep_ghost)]
use crate::experts::fp4_code;
use crate::experts::SCALES;
#[cfg(verus_keep_ghost)]
use crate::humming::card_scales::{lemma_scale_inside, scale_from, scale_less, scales_of, stored_scale};
#[cfg(verus_keep_ghost)]
use crate::humming::tiled::{stored_code, tiles_of};
#[cfg(verus_keep_ghost)]
use crate::humming::tiled_bytes::{half, tiled, tiled_byte};
#[cfg(verus_keep_ghost)]
use crate::humming::tiles::{
    lemma_from_inside, lemma_scaled, lemma_whole, sign_from, size_from, whole_tiles,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
        lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

/// The bytes as numbers.
// verus-lint: allow(no-new-open-spec): how a buffer of bytes is read
// verus-lint: allow(bytes): the source is host bytes
pub open spec fn numbers(b: Seq<u8>) -> Tensor {
    Seq::new(b.len(), |i: int| b[i] as real)
}

/// A code of the file is the same, read from the byte or from the byte's number.
proof fn lemma_half(b: Seq<u8>, e: int)
    requires
        0 <= e < 2 * b.len(),
    ensures
        fp4_code(numbers(b), e) == half(b, e),
{
    let x = b[e / 2];
    assert(numbers(b)[e / 2] == x as real);
    assert((x as real).floor() == x as int);
    assert((x as int) / 16 % 16 == (x as int) / 16);
}

/// Stored code `p` of the matrices from number `from` on is stored code `p + from * (n * k)` of all
/// the matrices.
proof fn lemma_stored_half(b: Seq<u8>, n: nat, k: nat, all: nat, from: nat, p: int)
    requires
        whole_tiles(n, k),
        2 * b.len() == all * (n * k),
        0 <= p,
        p + from * (n * k) < all * (n * k),
    ensures
        stored_code(numbers(b), n, k, from as int, p) == tiled(b, n, k, p + from * (n * k)),
{
    let codes = (n * k) as int;
    lemma_whole(n, k);
    let (m, q) = (p / codes, p % codes);
    lemma_fundamental_div_mod(p, codes);
    lemma_mod_bound(p, codes);
    lemma_div_pos_is_pos(p, codes);
    lemma_mul_is_commutative(codes, m);
    lemma_mul_is_distributive_add_other_way(codes, m, from as int);
    lemma_mul_nonnegative(from as int, codes);
    let at = p + from * codes;
    assert(at == (m + from) * codes + q);
    lemma_fundamental_div_mod_converse(at, codes, m + from, q);
    lemma_mul_is_commutative(all as int, codes);
    lemma_multiply_divide_lt(at, codes, all as int);
    lemma_mul_inequality(m + from + 1, all as int, codes);
    lemma_mul_is_distributive_add_other_way(codes, m + from, 1);
    lemma_mul_nonnegative(m + from, codes);
    lemma_from_inside(n, k, q);
    lemma_half(b, (m + from) * codes + size_from(n, k, q));
    lemma_half(b, (m + from) * codes + sign_from(n, k, q));
}

/// **`codes_into` writes `coral/fp4-tiles`**: byte `y` of the operator's result for `count`
/// matrices from number `from` on is the byte that the function writes at `y`, counted after those
/// of the matrices before `from`. So the function writes what the graph defines, whether it is
/// given the bytes of all the matrices or of these alone (`from` 0).
pub proof fn lemma_codes_written(
    b: Seq<u8>,
    n: nat,
    k: nat,
    all: nat,
    from: nat,
    count: nat,
    y: int,
)
    requires
        whole_tiles(n, k),
        2 * b.len() == all * (n * k),
        from + count <= all,
        0 <= y < count * (n * k / 2),
    ensures
        tiles_of(numbers(b), n, k, from as int, count * (n * k / 2))[y] == tiled_byte(
            b,
            n,
            k,
            y + from * (n * k / 2),
        ) as real,
{
    let (codes, bytes) = ((n * k) as int, n * k / 2);
    lemma_whole(n, k);
    assert(codes == 2 * bytes);
    lemma_mul_is_associative(from as int, 2, bytes as int);
    lemma_mul_is_commutative(from as int, 2);
    lemma_mul_is_associative(2, from as int, bytes as int);
    lemma_mul_is_associative(count as int, 2, bytes as int);
    lemma_mul_is_commutative(count as int, 2);
    lemma_mul_is_associative(2, count as int, bytes as int);
    assert(from * codes == 2 * (from * bytes) && count * codes == 2 * (count * bytes));
    lemma_mul_is_distributive_add_other_way(codes, from as int, count as int);
    lemma_mul_inequality((from + count) as int, all as int, codes);
    assert(2 * y + 1 + from * codes < all * codes);
    lemma_stored_half(b, n, k, all, from, 2 * y);
    lemma_stored_half(b, n, k, all, from, 2 * y + 1);
    assert(2 * (y + from * bytes) == 2 * y + from * codes);
}

/// **`scales_into` writes `coral/fp4-scales`**: if `got[q]` is what the function promises for the
/// scales of matrix `place + from`, then it is the operator's byte `q` of matrix `place`. `b` are
/// the bytes of all matrices, of which the function gets those of one; `got` are its new bytes.
pub proof fn lemma_scales_written(
    b: Seq<u8>,
    sizes: (nat, nat),
    from: nat,
    place: int,
    shift: nat,
    got: Seq<u8>,
    q: int,
)
    requires
        sizes.0 >= 64 && sizes.0 % 64 == 0,
        0 <= place,
        (place + from + 1) * (sizes.0 * sizes.1) <= b.len(),
        got.len() == sizes.0 * sizes.1,
        0 <= q < got.len(),
        got[q] == scale_less(
            b[(place + from) * (sizes.0 * sizes.1) + scale_from(sizes.0, sizes.1, q)] as int,
            shift,
        ),
    ensures
        got[q] as int == stored_scale(
            numbers(b),
            sizes.0,
            sizes.1,
            from as int,
            shift,
            place * (sizes.0 * sizes.1) + q,
        ),
{
    let ((n, groups), one) = (sizes, sizes.0 * sizes.1);
    lemma_scale_inside(n, groups, q);
    lemma_fundamental_div_mod_converse(place * one + q, one as int, place, q);
    let e = (place + from) * one + scale_from(n, groups, q);
    lemma_mul_is_distributive_add_other_way(one as int, place + from, 1);
    lemma_mul_nonnegative(place + from, one as int);
    assert(numbers(b)[e] == b[e] as real);
    assert((b[e] as real).floor() == b[e] as int);
}

/// The matrices `from .. from + count` laid out in tiles are the same as their own bytes alone laid
/// out in tiles.
proof fn lemma_tiles_of_run(t: Tensor, n: nat, k: nat, from: nat, count: nat)
    requires
        whole_tiles(n, k),
        (from + count) * (n * k / 2) <= t.len(),
    ensures
        ({
            let half = n * k / 2;
            let run = t.subrange((from * half) as int, ((from + count) * half) as int);
            0 <= from * half <= (from + count) * half && run.len() == count * half && tiles_of(
                run,
                n,
                k,
                0,
                count * half,
            ) == tiles_of(t, n, k, from as int, count * half)
        }),
{
    let (codes, half) = ((n * k) as int, n * k / 2);
    lemma_whole(n, k);
    lemma_mul_is_distributive_add_other_way(half as int, from as int, count as int);
    lemma_mul_nonnegative(from as int, half as int);
    lemma_mul_nonnegative(count as int, half as int);
    lemma_mul_is_associative(from as int, 2, half as int);
    lemma_mul_is_commutative(from as int, 2);
    lemma_mul_is_associative(2, from as int, half as int);
    lemma_mul_is_associative(count as int, 2, half as int);
    lemma_mul_is_commutative(count as int, 2);
    lemma_mul_is_associative(2, count as int, half as int);
    assert(from * codes == 2 * (from * half) && count * codes == 2 * (count * half));
    let run = t.subrange((from * half) as int, ((from + count) * half) as int);
    assert forall|p: int| 0 <= p < count * codes implies #[trigger] stored_code(run, n, k, 0, p)
        == stored_code(t, n, k, from as int, p) by {
        let (m, q) = (p / codes, p % codes);
        lemma_fundamental_div_mod(p, codes);
        lemma_mod_bound(p, codes);
        lemma_div_pos_is_pos(p, codes);
        lemma_mul_is_commutative(count as int, codes);
        lemma_multiply_divide_lt(p, codes, count as int);
        lemma_mul_inequality(m + 1, count as int, codes);
        lemma_mul_is_distributive_add_other_way(codes, m, 1);
        lemma_mul_is_distributive_add_other_way(codes, m, from as int);
        lemma_mul_nonnegative(m, codes);
        lemma_from_inside(n, k, q);
        lemma_code_of_run(t, run, (from * half) as int, m * codes + size_from(n, k, q));
        lemma_code_of_run(t, run, (from * half) as int, m * codes + sign_from(n, k, q));
    }
    assert(tiles_of(run, n, k, 0, count * half) =~= tiles_of(t, n, k, from as int, count * half));
}

/// Code `e` of a run of bytes that begins at byte `first` is code `2 * first + e` of all the bytes.
proof fn lemma_code_of_run(t: Tensor, run: Tensor, first: int, e: int)
    requires
        0 <= first,
        0 <= e < 2 * run.len(),
        first + run.len() <= t.len(),
        run == t.subrange(first, first + run.len()),
    ensures
        fp4_code(run, e) == fp4_code(t, 2 * first + e),
{
    assert((2 * first + e) / 2 == first + e / 2 && (2 * first + e) % 2 == e % 2);
}

/// **Writes the value of `coral/fp4-tiles` over all of `dst`**, which has as many bytes as the
/// value. `src` are the bytes of all matrices of `n` rows of `k` codes. `count` of them, from
/// number `from` on, are laid out by the threads of `S`, each of which gets some of the matrices
/// (`TileParts`). `None`, with `dst` unspecified: the matrices do not consist of whole tiles, there
/// is none to write, they are not all in `src`, the result would have `2^63` bytes or more, or
/// `dst` has another length.
pub fn tiles_in_place<S: PartRunner>(
    src: &BytePieces<'_>,
    n: u64,
    k: u64,
    from: u64,
    count: u64,
    dst: &mut [u8],
) -> (r: Option<()>)
    ensures
        final(dst)@.len() == old(dst)@.len(),
        r is Some ==> numbers(final(dst)@) == tiles_of(
            numbers(src@),
            n as nat,
            k as nat,
            from as int,
            count as nat * (n as nat * k as nat / 2),
        ),
        whole_tiles(n as nat, k as nat) && count >= 1 && (from + count) * (n * k / 2) <= src@.len()
            && count * (n * k / 2) < 0x8000_0000_0000_0000 && old(dst)@.len() == count * (n * k / 2)
            ==> r is Some,
{
    let (first, end) = bytes_of(n, k, from, count, src.len() as u64)?;
    proof {
        lemma_run_sizes(n as nat, k as nat, from as nat, count as nat);
        lemma_whole(n as nat, k as nat);
    }
    let one = n * k / 2;
    let w = TileParts {
        src: *src,
        sizes: (n, k),
        run: (from, count),
        each: items_per_part::<S>(count),
    };
    if dst.len() as u64 != end - first {
        return None;
    }
    proof {
        let size = w.each * one;
        lemma_part_size(w.each as int, one as int, count as int);
        reveal(parts_taken);
        assert forall|p: int| 0 <= p && p * size < dst@.len() implies #[trigger] w.takes(
            p,
            part_end(p, size, dst@.len() as int) - p * size,
        ) by {
            assert(w.wf());
            lemma_items_at(p, w.each as int, one as int, count as int);
        }
    }
    S::fill_parts(&w, (w.each * one) as usize, dst);
    proof {
        let (size, whole) = (w.each * one, w.value());
        reveal(parts_filled);
        assert forall|p: int| 0 <= p && p * size < dst@.len() implies #[trigger] is_run_of(
            dst@.subrange(p * size, part_end(p, size, dst@.len() as int)),
            whole,
            p * size,
        ) by {
            assert(w.filled(p, dst@.subrange(p * size, part_end(p, size, dst@.len() as int))));
        }
        lemma_joined(dst@, whole, size);
    }
    Some(())
}

/// [`tiles_in_place`] on this thread, matrix by matrix: each is read where it lies.
fn tiles_over(src: &BytePieces<'_>, n: u64, k: u64, from: u64, count: u64, out: &mut [u8]) -> (r:
    Option<()>)
    ensures
        final(out)@.len() == old(out)@.len(),
        r is Some ==> numbers(final(out)@) == tiles_of(
            numbers(src@),
            n as nat,
            k as nat,
            from as int,
            count as nat * (n as nat * k as nat / 2),
        ),
        whole_tiles(n as nat, k as nat) && count >= 1 && (from + count) * (n * k / 2) <= src@.len()
            && old(out)@.len() == count * (n * k / 2) && count * (n * k / 2) < 0x8000_0000_0000_0000
            ==> r is Some,
{
    let (first, end) = bytes_of(n, k, from, count, src.len() as u64)?;
    proof {
        lemma_run_sizes(n as nat, k as nat, from as nat, count as nat);
        lemma_whole(n as nat, k as nat);
        lemma_mul_basics((n * k / 2) as int);
    }
    if out.len() as u64 != end - first {
        return None;
    }
    let half = n * k / 2;
    let ghost all = tiles_of(
        numbers(src@),
        n as nat,
        k as nat,
        from as int,
        count as nat * half as nat,
    );
    let mut room: Vec<u8> = Vec::new();
    let mut m: u64 = 0;
    while m < count
        invariant
            m <= count,
            whole_tiles(n as nat, k as nat) && n * k <= u64::MAX && half == n * k / 2,
            (from + count) * half <= src@.len(),
            all == tiles_of(
                numbers(src@),
                n as nat,
                k as nat,
                from as int,
                count as nat * half as nat,
            ),
            out@.len() == old(out)@.len() == count * half,
            forall|y: int| 0 <= y < m * half ==> #[trigger] out@[y] as real == all[y],
        decreases count - m,
    {
        let ghost was = out@;
        tile_one(src, (n, k), (from, count), m, &mut room, out)?;
        proof {
            lemma_mul_inequality(m + 1, count as int, half as int);
            lemma_mul_is_distributive_add_other_way(half as int, m as int, 1);
            assert forall|y: int| 0 <= y < (m + 1) * half implies #[trigger] out@[y] as real
                == all[y] by {
                if y < m * half {
                    assert(out@[y] == was[y]);
                } else {
                    reveal(is_run_of);
                    let run = out@.subrange(m * half, m * half + half);
                    assert(run[y - m * half] == out@[y]);
                }
            }
        }
        m += 1;
    }
    proof {
        assert(all.len() == count * half) by {
            reveal(tiles_of);
        }
        assert(numbers(out@) =~= all);
    }
    Some(())
}

/// Matrix `m` of the `run.1` from number `run.0` on, laid out in tiles at its place in `out`, which
/// is as long as all of them and keeps its other bytes. The matrix is copied to `room` only if it
/// lies in several places.
fn tile_one(
    src: &BytePieces<'_>,
    sizes: (u64, u64),
    run: (u64, u64),
    m: u64,
    room: &mut Vec<u8>,
    out: &mut [u8],
) -> (r: Option<()>)
    requires
        whole_tiles(sizes.0 as nat, sizes.1 as nat) && sizes.0 * sizes.1 <= u64::MAX,
        (run.0 + run.1) * (sizes.0 * sizes.1 / 2) <= src@.len(),
        m < run.1 && old(out)@.len() == run.1 * (sizes.0 * sizes.1 / 2),
    ensures
        r is Some && final(out)@.len() == old(out)@.len(),
        ({
            let half = (sizes.0 * sizes.1 / 2) as int;
            let all = tiles_of(
                numbers(src@),
                sizes.0 as nat,
                sizes.1 as nat,
                run.0 as int,
                run.1 as nat * half as nat,
            );
            &&& is_run_of(final(out)@.subrange(m * half, m * half + half), all, m * half)
            &&& forall|y: int|
                0 <= y < old(out)@.len() && !(m * half <= y < m * half + half)
                    ==> #[trigger] final(out)@[y] == old(out)@[y]
        }),
{
    let ((n, k), (from, count)) = (sizes, run);
    let half = n * k / 2;
    let len = src.len();
    proof {
        lemma_place(ks_of(sizes), (from as int, count as int), m as int, len as int);
    }
    let one = src.part(((from + m) * half) as usize, half as usize)?.in_one(room);
    let (_, behind) = out.split_at_mut((m * half) as usize);
    let (here, _) = behind.split_at_mut(half as usize);
    codes_over(one, n, k, 1, here)?;
    proof {
        lemma_one_there(src@, one@, here@, ks_of(sizes), (from as int, count as int), m as int);
        assert(out@.subrange(m * half, m * half + half) =~= here@);
    }
    Some(())
}

/// Two sizes as numbers of the operator.
spec fn ks_of(sizes: (u64, u64)) -> (nat, nat) {
    (sizes.0 as nat, sizes.1 as nat)
}

/// Where matrix `m` of the `run.1` from number `run.0` on stands, in the `len` bytes of all and
/// among the `run.1`: every number that says so is no more than `len`.
proof fn lemma_place(ks: (nat, nat), run: (int, int), m: int, len: int)
    requires
        whole_tiles(ks.0, ks.1),
        0 <= run.0 && 0 <= m < run.1 && (run.0 + run.1) * (ks.0 * ks.1 / 2) <= len,
    ensures
        ({
            let half = (ks.0 * ks.1 / 2) as int;
            &&& half >= 1 && 2 * half == ks.0 * ks.1 && 1 * (ks.0 * ks.1) == ks.0 * ks.1
            &&& 0 <= m * half && m * half + half <= run.1 * half
            &&& run.0 + m <= (run.0 + m) * half && m * half <= (run.0 + m) * half
            &&& (run.0 + m) * half + half <= (run.0 + run.1) * half
        }),
{
    let half = (ks.0 * ks.1 / 2) as int;
    lemma_whole(ks.0, ks.1);
    lemma_mul_inequality(1, ks.0 as int, ks.1 as int);
    lemma_mul_basics((ks.0 * ks.1) as int);
    lemma_mul_basics(half);
    lemma_mul_nonnegative(m, half);
    lemma_mul_inequality(m + 1, run.1, half);
    lemma_mul_inequality(m, run.0 + m, half);
    lemma_mul_inequality(run.0 + m + 1, run.0 + run.1, half);
    lemma_mul_is_distributive_add_other_way(half, m, 1);
    lemma_mul_is_distributive_add_other_way(half, run.0 + m, 1);
    lemma_mul_inequality(1, half, run.0 + m);
    lemma_mul_is_commutative(run.0 + m, half);
}

/// `got`, the tiles of the one matrix `one`, is what stands at its place among the tiles of all
/// `run.1` matrices from number `run.0` on.
proof fn lemma_one_there(
    src: Seq<u8>,
    one: Seq<u8>,
    got: Seq<u8>,
    ks: (nat, nat),
    run: (int, int),
    m: int,
)
    requires
        whole_tiles(ks.0, ks.1),
        0 <= run.0 && 0 <= m < run.1 && (run.0 + run.1) * (ks.0 * ks.1 / 2) <= src.len(),
        ({
            let half = (ks.0 * ks.1 / 2) as int;
            one == src.subrange((run.0 + m) * half, (run.0 + m) * half + half) && got.len() == half
        }),
        forall|y: int| 0 <= y < one.len() ==> #[trigger] got[y] == tiled_byte(one, ks.0, ks.1, y),
    ensures
        ({
            let half = (ks.0 * ks.1 / 2) as int;
            let all = tiles_of(numbers(src), ks.0, ks.1, run.0, run.1 as nat * half as nat);
            is_run_of(got, all, m * half)
        }),
{
    let half = (ks.0 * ks.1 / 2) as int;
    lemma_place(ks, run, m, src.len() as int);
    lemma_mul_is_distributive_add_other_way(half, run.0 + m, 1);
    lemma_mul_basics(half);
    lemma_run_laid(src, one, got, ks, ((run.0 + m) as nat, 1));
    lemma_tiles_behind(numbers(src), ks, run, (m, 1), got);
}

/// Where the bytes of the matrices `from .. from + count` of `n` rows of `k` codes begin and end.
/// `None`: they do not consist of whole tiles, there is none, they end after `len`, or they have
/// `2^63` bytes or more.
fn bytes_of(n: u64, k: u64, from: u64, count: u64, len: u64) -> (r: Option<(u64, u64)>)
    ensures
        r matches Some((first, end)) ==> {
            &&& whole_tiles(n as nat, k as nat) && count >= 1
            &&& first == from * (n * k / 2) && end == (from + count) * (n * k / 2) && first <= end
                <= len
            &&& n * k <= u64::MAX && end - first < 0x8000_0000_0000_0000
        },
        whole_tiles(n as nat, k as nat) && count >= 1 && (from + count) * (n * k / 2) <= len
            && count * (n * k / 2) < 0x8000_0000_0000_0000 ==> r is Some,
{
    let ghost half = (n as nat * k as nat / 2) as int;
    proof {
        lemma_mul_is_distributive_add_other_way(half, from as int, count as int);
        lemma_mul_nonnegative(from as int, half);
        if whole_tiles(n as nat, k as nat) && count >= 1 {
            lemma_whole(n as nat, k as nat);
            lemma_mul_inequality(1, count as int, half);
        }
    }
    if n == 0 || k == 0 || count == 0 || !tiles_whole(n, k) {
        return None;
    }
    let half = n.checked_mul(k)? / 2;
    let (first, bytes) = (from.checked_mul(half)?, count.checked_mul(half)?);
    let end = first.checked_add(bytes)?;
    if end > len || bytes >= 0x8000_0000_0000_0000 {
        return None;
    }
    Some((first, end))
}

/// `count` matrices have half as many bytes as codes, and their bytes begin after those of the
/// first `from` matrices.
proof fn lemma_run_sizes(n: nat, k: nat, from: nat, count: nat)
    requires
        whole_tiles(n, k),
    ensures
        2 * (count * (n * k / 2)) == count * (n * k),
        (from + count) * (n * k / 2) == from * (n * k / 2) + count * (n * k / 2),
        0 <= from * (n * k / 2),
{
    let half = (n * k / 2) as int;
    lemma_whole(n, k);
    assert(n * k == 2 * half);
    lemma_scaled(count as int, half, 2);
    lemma_mul_is_distributive_add_other_way(half, from as int, count as int);
    lemma_mul_nonnegative(from as int, half);
}

/// Byte `y` of the tiled form of all `count` matrices of `b` is the one that the host function
/// writes there.
proof fn lemma_byte_laid(b: Seq<u8>, n: nat, k: nat, count: nat, y: int)
    requires
        whole_tiles(n, k),
        2 * b.len() == count * (n * k),
        0 <= y < count * (n * k / 2),
    ensures
        tiles_of(numbers(b), n, k, 0, count * (n * k / 2))[y] == tiled_byte(b, n, k, y) as real,
{
    lemma_codes_written(b, n, k, count, 0, count, y);
    lemma_mul_basics((n * k / 2) as int);
}

/// If `got` is the tiled form of `run`, the bytes of the matrices `at.0 .. at.0 + at.1` of `src`,
/// it is the operator's value on all of `src`.
proof fn lemma_run_laid(src: Seq<u8>, run: Seq<u8>, got: Seq<u8>, sizes: (nat, nat), at: (nat, nat))
    requires
        whole_tiles(sizes.0, sizes.1),
        ({
            let half = sizes.0 * sizes.1 / 2;
            &&& (at.0 + at.1) * half <= src.len() && 0 <= at.0 * half <= (at.0 + at.1) * half
            &&& run == src.subrange((at.0 * half) as int, ((at.0 + at.1) * half) as int)
                && run.len() == at.1 * half
        }),
        got.len() == run.len(),
        forall|y: int|
            0 <= y < run.len() ==> #[trigger] got[y] == tiled_byte(run, sizes.0, sizes.1, y),
    ensures
        numbers(got) == tiles_of(
            numbers(src),
            sizes.0,
            sizes.1,
            at.0 as int,
            at.1 * (sizes.0 * sizes.1 / 2),
        ),
{
    let ((n, k), (from, count)) = (sizes, at);
    let half = n * k / 2;
    lemma_run_sizes(n, k, from, count);
    lemma_tiles_of_run(numbers(src), n, k, from, count);
    assert(numbers(run) =~= numbers(src).subrange(
        (from * half) as int,
        ((from + count) * half) as int,
    ));
    let laid = tiles_of(numbers(run), n, k, 0, count * half);
    assert(laid.len() == count * half) by {
        reveal(tiles_of);
    }
    assert forall|y: int| 0 <= y < count * half implies numbers(got)[y] == #[trigger] laid[y] by {
        lemma_byte_laid(run, n, k, count, y);
        assert(got[y] == tiled_byte(run, n, k, y));
    }
    assert(numbers(got) =~= laid);
}

/// Whether both are multiples of 64.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn tiles_whole(n: u64, k: u64) -> (r: bool)
    ensures
        r == (n % 64 == 0 && k % 64 == 0),
{
    n % 64 == 0 && k % 64 == 0
}

/// The number of bytes of one matrix, and of `count` of them, if the operator is defined on them.
/// `None`: the number of rows is not a positive multiple of 64, there is no matrix or no scale to
/// write, the operator does not take `shift`, or the matrices are not all among the `len` scales.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn scale_bytes(n: u64, groups: u64, from: u64, count: u64, shift: u64, len: usize) -> (r: Option<
    (u64, u64),
>)
    ensures
        r matches Some((one, bytes)) ==> {
            &&& n >= 64 && n % 64 == 0 && groups >= 1 && count >= 1 && shift + SCALES < 255
            &&& one == n * groups && one >= 1 && bytes == count * one && bytes <= len && (from
                + count) * one <= len
        },
        n >= 1 && n % 64 == 0 && groups >= 1 && count >= 1 && shift + SCALES < 255 && (from + count)
            * (n * groups) <= len ==> r is Some,
{
    let ghost all = (n as nat * groups as nat) as int;
    proof {
        if n >= 1 && n % 64 == 0 && groups >= 1 && count >= 1 && (from + count) * all <= len {
            lemma_mul_nonnegative(n as int, groups as int);
            lemma_mul_inequality(1, from + count, all);
            lemma_mul_is_distributive_add_other_way(all, from as int, count as int);
            lemma_mul_nonnegative(from as int, all);
            lemma_mul_nonnegative(count as int, all);
            lemma_mul_inequality(1, groups as int, n as int);
            lemma_mul_inequality(1, n as int, groups as int);
            lemma_mul_is_commutative(n as int, groups as int);
        }
    }
    if n == 0 || n % 64 != 0 || groups == 0 || count == 0 || shift >= 255 - SCALES {
        return None;
    }
    let one = n.checked_mul(groups)?;
    let (first, bytes) = (from.checked_mul(one)?, count.checked_mul(one)?);
    let end = first.checked_add(bytes)?;
    if end > len as u64 {
        return None;
    }
    proof {
        lemma_mul_inequality(1, groups as int, n as int);
        lemma_mul_is_commutative(n as int, groups as int);
        lemma_mul_is_distributive_add_other_way(one as int, from as int, count as int);
    }
    Some((one, bytes))
}

/// **Writes the value of `coral/fp4-scales` over all of `dst`**, which has as many bytes as the
/// value. `src` are the scales of all matrices, `groups` for each of `n` rows. Those of `count`
/// matrices, from number `from` on, are written by the threads of `S` (`ScaleParts`), each less by
/// `shift`, and 0 for a byte that is no scale. `None`, with `dst` unspecified: the number of rows
/// is not a positive multiple of 64, there is no matrix or no scale to write, the operator does not
/// take the shift, the matrices are not all in `src`, or `dst` has another length.
pub fn card_scales_in_place<S: PartRunner>(
    src: &BytePieces<'_>,
    n: u64,
    groups: u64,
    from: u64,
    count: u64,
    shift: u64,
    dst: &mut [u8],
) -> (r: Option<()>)
    ensures
        final(dst)@.len() == old(dst)@.len(),
        r is Some ==> numbers(final(dst)@) == scales_of(
            numbers(src@),
            n as nat,
            groups as nat,
            from as int,
            shift as nat,
            count as nat * (n as nat * groups as nat),
        ),
        n >= 1 && n % 64 == 0 && groups >= 1 && count >= 1 && shift + SCALES < 255 && (from + count)
            * (n * groups) <= src@.len() && old(dst)@.len() == count * (n * groups) ==> r is Some,
{
    let (one, bytes) = scale_bytes(n, groups, from, count, shift, src.len())?;
    let w = ScaleParts {
        src: *src,
        sizes: (n, groups),
        run: (from, count),
        shift,
        each: items_per_part::<S>(count),
    };
    if dst.len() as u64 != bytes {
        return None;
    }
    proof {
        let size = w.each * one;
        lemma_part_size(w.each as int, one as int, count as int);
        reveal(parts_taken);
        assert forall|p: int| 0 <= p && p * size < dst@.len() implies #[trigger] w.takes(
            p,
            part_end(p, size, dst@.len() as int) - p * size,
        ) by {
            lemma_items_at(p, w.each as int, one as int, count as int);
        }
    }
    S::fill_parts(&w, (w.each * one) as usize, dst);
    proof {
        let (size, whole) = (w.each * one, w.value());
        reveal(parts_filled);
        assert forall|p: int| 0 <= p && p * size < dst@.len() implies #[trigger] is_run_of(
            dst@.subrange(p * size, part_end(p, size, dst@.len() as int)),
            whole,
            p * size,
        ) by {
            assert(w.filled(p, dst@.subrange(p * size, part_end(p, size, dst@.len() as int))));
        }
        lemma_joined(dst@, whole, size);
    }
    Some(())
}

/// [`card_scales_in_place`] on this thread, to a vector.
fn scales_run(
    src: &BytePieces<'_>,
    n: u64,
    groups: u64,
    from: u64,
    count: u64,
    shift: u64,
    dst: &mut Vec<u8>,
) -> (r: Option<()>)
    ensures
        r is Some ==> numbers(final(dst)@) == scales_of(
            numbers(src@),
            n as nat,
            groups as nat,
            from as int,
            shift as nat,
            count as nat * (n as nat * groups as nat),
        ),
        n >= 1 && n % 64 == 0 && groups >= 1 && count >= 1 && shift + SCALES < 255 && (from + count)
            * (n * groups) <= src@.len() ==> r is Some,
{
    let len = src.len();
    let (one, _) = scale_bytes(n, groups, from, count, shift, len)?;
    let less = shift as u8;
    proof {
        lemma_mul_is_distributive_add_other_way(one as int, from as int, count as int);
        lemma_mul_nonnegative(count as int, one as int);
        lemma_mul_nonnegative(from as int, one as int);
    }
    let first = from * one;
    dst.clear();
    let mut room: Vec<u8> = Vec::new();
    let ghost b = numbers(src@);
    let mut place: u64 = 0;
    let mut at: usize = first as usize;
    proof {
        lemma_mul_inequality(1, groups as int, n as int);
        lemma_mul_inequality(1, n as int, groups as int);
        lemma_mul_is_commutative(n as int, groups as int);
        lemma_mul_is_distributive_add_other_way(one as int, from as int, count as int);
    }
    while place < count
        invariant
            place <= count,
            n >= 64 && n % 64 == 0 && groups >= 1 && one == n * groups && n <= one && groups <= one,
            at == (from + place) * one,
            (from + count) * one <= len && len == src@.len(),
            less == shift && shift + SCALES < 255,
            b == numbers(src@),
            dst@.len() == place * one,
            forall|y: int|
                0 <= y < dst@.len() ==> #[trigger] dst@[y] as int == stored_scale(
                    b,
                    n as nat,
                    groups as nat,
                    from as int,
                    shift as nat,
                    y,
                ),
        decreases count - place,
    {
        proof {
            lemma_mul_inequality(from + place + 1, from + count, one as int);
            lemma_mul_is_distributive_add_other_way(one as int, from + place, 1);
            lemma_mul_is_distributive_add_other_way(one as int, place as int, 1);
            lemma_mul_nonnegative(place as int, one as int);
            lemma_mul_nonnegative(from + place, one as int);
            assert(at == (place + from) * (n as nat * groups as nat) && one <= src@.len());
        }
        let part = src.part(at, one as usize)?.in_one(&mut room);
        let ghost was = dst@;
        let done = scales_into(part, n as usize, groups as usize, less, dst);
        assert(done);
        proof {
            let got = dst@.subrange(was.len() as int, was.len() + one);
            assert forall|y: int| 0 <= y < dst@.len() implies #[trigger] dst@[y] as int
                == stored_scale(b, n as nat, groups as nat, from as int, shift as nat, y) by {
                if y < was.len() {
                    assert(dst@[y] == was[y]);
                } else {
                    let q = y - was.len();
                    lemma_scale_inside(n as nat, groups as nat, q);
                    let e = scale_from(n as nat, groups as nat, q);
                    assert(dst@[was.len() + q] == scale_less(part@[e] as int, less as nat));
                    assert(part@[e] == src@[at + e]);
                    assert(got[q] == dst@[y]);
                    lemma_scales_written(
                        src@,
                        (n as nat, groups as nat),
                        from as nat,
                        place as int,
                        shift as nat,
                        got,
                        q,
                    );
                }
            }
        }
        at += one as usize;
        place += 1;
    }
    assert(numbers(dst@) =~= scales_of(
        b,
        n as nat,
        groups as nat,
        from as int,
        shift as nat,
        count as nat * (n as nat * groups as nat),
    ));
    Some(())
}

} // verus!
mod parts;

#[cfg(test)]
mod tests;
