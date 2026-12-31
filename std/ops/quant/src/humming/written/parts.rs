//! **The matrices of one weight, cut into parts for several threads.** Each part is a run of
//! consecutive matrices, and what a part writes is the operator's own value on them. So the parts
//! together are the value on all the matrices ([`lemma_joined`]).
use super::*;
#[cfg(verus_keep_ghost)]
use coral_math::even_parts::{items_of, lemma_place_in_part};
#[cfg(verus_keep_ghost)]
use coral_collections::parts::part_end;
use coral_collections::parts::FillPart;

verus! {

/// `bytes` are the bytes of `whole` from position `first` on.
#[verifier::opaque]
// verus-lint: allow(bytes): a part of a host buffer
pub(super) open spec fn is_run_of(bytes: Seq<u8>, whole: Tensor, first: int) -> bool {
    forall|q: int| 0 <= q < bytes.len() ==> #[trigger] bytes[q] as real == whole[first + q]
}

/// **If every part of `out` is that part of `whole`, `out` is `whole`.**
pub(super) proof fn lemma_joined(out: Seq<u8>, whole: Tensor, size: int)
    requires
        size >= 1,
        out.len() == whole.len(),
        forall|p: int|
            0 <= p && p * size < out.len() ==> #[trigger] is_run_of(
                out.subrange(p * size, part_end(p, size, out.len() as int)),
                whole,
                p * size,
            ),
    ensures
        numbers(out) == whole,
{
    assert forall|y: int| 0 <= y < out.len() implies #[trigger] numbers(out)[y] == whole[y] by {
        let (p, q) = (y / size, y % size);
        lemma_place_in_part(y, size, out.len() as int);
        let part = out.subrange(p * size, part_end(p, size, out.len() as int));
        assert(is_run_of(part, whole, p * size));
        reveal(is_run_of);
        assert(part[q] == out[y]);
        assert(part[q] as real == whole[p * size + q]);
    }
    assert(numbers(out) =~= whole);
}

/// Moving a position `x` forward by `p` matrices of `one` entries adds `p` to its matrix number and
/// leaves its position in the matrix unchanged.
proof fn lemma_behind(x: int, p: int, one: int)
    requires
        0 <= x,
        one >= 1,
    ensures
        (x + p * one) / one == x / one + p && (x + p * one) % one == x % one,
{
    lemma_fundamental_div_mod(x, one);
    lemma_mod_bound(x, one);
    lemma_mul_is_commutative(one, x / one);
    lemma_mul_is_distributive_add_other_way(one, x / one, p);
    lemma_fundamental_div_mod_converse(x + p * one, one, x / one + p, x % one);
}

/// **The codes of `run.1` matrices from number `run.0` on, each of `sizes.0` rows of `sizes.1`
/// codes, laid out in tiles, `each` matrices a part.**
pub(super) struct TileParts<'a> {
    pub src: BytePieces<'a>,
    pub sizes: (u64, u64),
    pub run: (u64, u64),
    pub each: u64,
}

impl TileParts<'_> {
    /// The value of the operator on all `run.1` matrices.
    pub(super) open spec fn value(self) -> Tensor {
        tiles_of(
            numbers(self.src@),
            self.sizes.0 as nat,
            self.sizes.1 as nat,
            self.run.0 as int,
            self.run.1 as nat * (self.sizes.0 as nat * self.sizes.1 as nat / 2),
        )
    }

    pub(super) open spec fn wf(self) -> bool {
        let half = self.sizes.0 * self.sizes.1 / 2;
        whole_tiles(self.sizes.0 as nat, self.sizes.1 as nat) && 1 <= self.each <= self.run.1 && (
        self.run.0 + self.run.1) * half <= self.src@.len() && self.run.1 * half
            < 0x8000_0000_0000_0000
    }
}

impl FillPart for TileParts<'_> {
    open(in crate::humming::written) spec fn takes(&self, part: int, len: int) -> bool {
        &&& self.wf() && 0 <= part && part * self.each < self.run.1
        &&& 1 <= items_of(part, self.each as int, self.run.1 as int) && len == items_of(
            part,
            self.each as int,
            self.run.1 as int,
        ) * (self.sizes.0 * self.sizes.1 / 2)
    }

    // verus-lint: allow(bytes): a part of a host buffer
    open(in crate::humming::written) spec fn filled(&self, part: int, bytes: Seq<u8>) -> bool {
        is_run_of(bytes, self.value(), part * (self.each * (self.sizes.0 * self.sizes.1 / 2)))
    }

    fn fill(&self, part: usize, out: &mut [u8]) {
        let ((n, k), (from, count), each) = (self.sizes, self.run, self.each);
        // The number of bytes in the source bounds the matrices' numbers.
        let len = self.src.len();
        let first = part as u64 * each;
        let left = count - first;
        let run = if left < each {
            left
        } else {
            each
        };
        let ghost half = (n * k / 2) as int;
        proof {
            lemma_mul_is_distributive_add_other_way(each as int, part as int, 1);
            assert(run == items_of(part as int, each as int, count as int) && len
                == self.src@.len());
            lemma_whole(n as nat, k as nat);
            lemma_mul_inequality(from + first + run, from + count, half);
            lemma_mul_inequality(run as int, count as int, half);
            assert(half >= 1) by {
                lemma_mul_inequality(1, n as int, k as int);
            }
            lemma_mul_inequality(1, half, from + count);
            lemma_mul_is_commutative(from + count, half);
        }
        let done = tiles_over(&self.src, n, k, from + first, run, out);
        assert(done is Some);
        proof {
            lemma_mul_is_associative(part as int, each as int, half);
            lemma_tiles_behind(
                numbers(self.src@),
                (n as nat, k as nat),
                (from as int, count as int),
                (first as int, run as int),
                out@,
            );
        }
    }
}

/// The tiles of `at.1` matrices from number `run.0 + at.0` on are found among the tiles of all
/// `run.1` matrices from `run.0` on, `at.0` matrices after their beginning.
pub(super) proof fn lemma_tiles_behind(
    t: Tensor,
    sizes: (nat, nat),
    run: (int, int),
    at: (int, int),
    got: Seq<u8>,
)
    requires
        whole_tiles(sizes.0, sizes.1),
        0 <= at.0 && 0 <= at.1 && at.0 + at.1 <= run.1,
        numbers(got) == tiles_of(
            t,
            sizes.0,
            sizes.1,
            run.0 + at.0,
            at.1 as nat * (sizes.0 * sizes.1 / 2),
        ),
    ensures
        is_run_of(
            got,
            tiles_of(t, sizes.0, sizes.1, run.0, run.1 as nat * (sizes.0 * sizes.1 / 2)),
            at.0 * (sizes.0 * sizes.1 / 2) as int,
        ),
{
    hide(stored_code);
    let ((n, k), half) = (sizes, (sizes.0 * sizes.1 / 2) as int);
    let all = tiles_of(t, n, k, run.0, run.1 as nat * (n * k / 2));
    lemma_mul_nonnegative(at.0, half);
    lemma_mul_inequality(at.0 + at.1, run.1, half);
    lemma_mul_is_distributive_add_other_way(half, at.0, at.1);
    assert(numbers(got).len() == got.len());
    assert forall|q: int| 0 <= q < got.len() implies #[trigger] got[q] as real == all[at.0 * half
        + q] by {
        assert(numbers(got)[q] == got[q] as real);
        lemma_byte_behind(t, n, k, run.0, at.0, q);
    }
    reveal(is_run_of);
}

/// The two codes of byte `q` of the matrices from number `from + p` on are those of the byte `p`
/// matrices later among the matrices from `from` on.
proof fn lemma_byte_behind(t: Tensor, n: nat, k: nat, from: int, p: int, q: int)
    requires
        whole_tiles(n, k),
        0 <= q,
    ensures
        stored_code(t, n, k, from + p, 2 * q) == stored_code(
            t,
            n,
            k,
            from,
            2 * (p * (n * k / 2) + q),
        ),
        stored_code(t, n, k, from + p, 2 * q + 1) == stored_code(
            t,
            n,
            k,
            from,
            2 * (p * (n * k / 2) + q) + 1,
        ),
{
    hide(stored_code);
    let half = (n * k / 2) as int;
    lemma_code_behind(t, n, k, from, p, 2 * q);
    lemma_code_behind(t, n, k, from, p, 2 * q + 1);
    lemma_whole(n, k);
    lemma_mul_is_distributive_add(p, half, half);
    assert(2 * (p * half + q) == 2 * q + p * (n * k));
}

/// Stored code `x` of the matrices from number `from + p` on is the stored code `p` matrices later
/// among the matrices from `from` on.
proof fn lemma_code_behind(t: Tensor, n: nat, k: nat, from: int, p: int, x: int)
    requires
        whole_tiles(n, k),
        0 <= x,
    ensures
        stored_code(t, n, k, from + p, x) == stored_code(t, n, k, from, x + p * (n * k)),
{
    lemma_whole(n, k);
    lemma_behind(x, p, (n * k) as int);
}

/// **The scales of `run.1` matrices from number `run.0` on, `sizes.1` for each of `sizes.0` rows,
/// in the order that the H100 kernel reads and each less by `shift`, `each` matrices a part.**
pub(super) struct ScaleParts<'a> {
    pub src: BytePieces<'a>,
    pub sizes: (u64, u64),
    pub run: (u64, u64),
    pub shift: u64,
    pub each: u64,
}

impl ScaleParts<'_> {
    /// The value of the operator on all `run.1` matrices.
    pub(super) open spec fn value(self) -> Tensor {
        scales_of(
            numbers(self.src@),
            self.sizes.0 as nat,
            self.sizes.1 as nat,
            self.run.0 as int,
            self.shift as nat,
            self.run.1 as nat * (self.sizes.0 as nat * self.sizes.1 as nat),
        )
    }

    pub(super) open spec fn wf(self) -> bool {
        let one = self.sizes.0 * self.sizes.1;
        self.sizes.0 >= 64 && self.sizes.0 % 64 == 0 && self.sizes.1 >= 1 && one >= 1 && self.shift
            + SCALES < 255 && 1 <= self.each <= self.run.1 && (self.run.0 + self.run.1) * one
            <= self.src@.len()
    }
}

impl FillPart for ScaleParts<'_> {
    open(in crate::humming::written) spec fn takes(&self, part: int, len: int) -> bool {
        &&& self.wf() && 0 <= part && part * self.each < self.run.1
        &&& 1 <= items_of(part, self.each as int, self.run.1 as int) && len == items_of(
            part,
            self.each as int,
            self.run.1 as int,
        ) * (self.sizes.0 * self.sizes.1)
    }

    // verus-lint: allow(bytes): a part of a host buffer
    open(in crate::humming::written) spec fn filled(&self, part: int, bytes: Seq<u8>) -> bool {
        is_run_of(bytes, self.value(), part * (self.each * (self.sizes.0 * self.sizes.1)))
    }

    fn fill(&self, part: usize, out: &mut [u8]) {
        let ((n, groups), (from, count), each) = (self.sizes, self.run, self.each);
        // The number of bytes in the source bounds the matrices' numbers.
        let len = self.src.len();
        let first = part as u64 * each;
        let left = count - first;
        let run = if left < each {
            left
        } else {
            each
        };
        let ghost one = (n * groups) as int;
        proof {
            lemma_mul_is_distributive_add_other_way(each as int, part as int, 1);
            assert(run == items_of(part as int, each as int, count as int) && len
                == self.src@.len());
            lemma_mul_inequality(from + first + run, from + count, one);
            lemma_mul_inequality(1, one, from + count);
            lemma_mul_is_commutative(from + count, one);
        }
        let mut made: Vec<u8> = Vec::new();
        let done = scales_run(&self.src, n, groups, from + first, run, self.shift, &mut made);
        assert(done is Some);
        assert(numbers(made@).len() == made@.len());
        out.copy_from_slice(made.as_slice());
        assert(out@ == made@);
        proof {
            lemma_mul_is_associative(part as int, each as int, one);
            lemma_scales_behind(
                numbers(self.src@),
                (n as nat, groups as nat),
                (from as int, count as int),
                self.shift as nat,
                (first as int, run as int),
                out@,
            );
        }
    }
}

/// The scales of `at.1` matrices from number `run.0 + at.0` on are found among the scales of all
/// `run.1` matrices from `run.0` on, `at.0` matrices after their beginning.
proof fn lemma_scales_behind(
    t: Tensor,
    sizes: (nat, nat),
    run: (int, int),
    shift: nat,
    at: (int, int),
    got: Seq<u8>,
)
    requires
        sizes.0 * sizes.1 >= 1,
        0 <= at.0 && 0 <= at.1 && at.0 + at.1 <= run.1,
        numbers(got) == scales_of(
            t,
            sizes.0,
            sizes.1,
            run.0 + at.0,
            shift,
            at.1 as nat * (sizes.0 * sizes.1),
        ),
    ensures
        is_run_of(
            got,
            scales_of(t, sizes.0, sizes.1, run.0, shift, run.1 as nat * (sizes.0 * sizes.1)),
            at.0 * (sizes.0 * sizes.1) as int,
        ),
{
    let one = (sizes.0 * sizes.1) as int;
    let all = scales_of(t, sizes.0, sizes.1, run.0, shift, run.1 as nat * (sizes.0 * sizes.1));
    lemma_mul_nonnegative(at.0, one);
    lemma_mul_inequality(at.0 + at.1, run.1, one);
    lemma_mul_is_distributive_add_other_way(one, at.0, at.1);
    assert(numbers(got).len() == got.len());
    assert forall|q: int| 0 <= q < got.len() implies #[trigger] got[q] as real == all[at.0 * one
        + q] by {
        assert(numbers(got)[q] == got[q] as real);
        lemma_behind(q, at.0, one);
    }
    reveal(is_run_of);
}

} // verus!
