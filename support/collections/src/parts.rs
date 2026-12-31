//! **A buffer filled in parts, in parallel where a backend has threads** ([`PartRunner`]).
//!
//! The work says what the run of each part writes, and proves it ([`FillPart`]). Whoever runs the
//! parts promises that each part of the buffer ends as its own run left it. For the parts run one
//! after another ([`fill_serially`]), which is what a backend does by default, that is proved here.
//! A backend that runs them on threads takes it on trust, in a file of its own (trust assumption
//! `side-by-side`). Where equal items lie in such parts is proved in `coral_math::even_parts`.
#[cfg(verus_keep_ghost)]
use crate::row_major::lemma_row_inside;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_nonincreasing, lemma_div_pos_is_pos},
    mul::{lemma_mul_inequality, lemma_mul_is_distributive_add_other_way},
};
use vstd::prelude::*;

verus! {

/// Work that is cut into parts, each of which fills its own bytes.
pub trait FillPart: Sync {
    /// Part `part` can fill a buffer of `len` bytes.
    spec fn takes(&self, part: int, len: int) -> bool;

    /// What part `part` leaves in its bytes.
    // verus-lint: allow(bytes): the parts of a host buffer
    spec fn filled(&self, part: int, bytes: Seq<u8>) -> bool;

    /// Fills the bytes of part `part`.
    fn fill(&self, part: usize, out: &mut [u8])
        requires
            self.takes(part as int, old(out)@.len() as int),
        ensures
            final(out)@.len() == old(out)@.len() && self.filled(part as int, final(out)@),
    ;
}

/// Where part `part` ends, when `len` places are cut into parts of `size`: the last part may be
/// shorter.
// verus-lint: allow(no-new-open-spec): how a buffer is cut
pub open spec fn part_end(part: int, size: int, len: int) -> int {
    if (part + 1) * size <= len {
        (part + 1) * size
    } else {
        len
    }
}

/// The work can fill each part of a buffer of `len` bytes that is cut into parts of `size` bytes.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): what whoever runs the parts asks of the work
pub open spec fn parts_taken<W: FillPart>(work: &W, size: int, len: int) -> bool {
    size > 0 && forall|p: int|
        0 <= p && p * size < len ==> #[trigger] work.takes(p, part_end(p, size, len) - p * size)
}

/// Each part of `out`, of `size` bytes, is as its own run left it. The last part may be shorter.
#[verifier::opaque]
// verus-lint: allow(bytes): the parts of a host buffer
pub open spec fn parts_filled<W: FillPart>(work: &W, size: int, out: Seq<u8>) -> bool {
    forall|p: int|
        0 <= p && p * size < out.len() ==> #[trigger] work.filled(
            p,
            out.subrange(p * size, part_end(p, size, out.len() as int)),
        )
}

/// A way to run the parts of a buffer.
pub trait PartRunner {
    /// How many parts can run at once. Work is cut into at most this many parts
    /// ([`items_per_part`]).
    fn threads() -> (n: u64)
        ensures
            n >= 1,
    {
        1
    }

    /// **Fills every part of `out`**, of `size` bytes each (the last one may be shorter), on
    /// whatever threads there are. Every part is done when this returns.
    fn fill_parts<W: FillPart>(work: &W, size: usize, out: &mut [u8])
        requires
            parts_taken(work, size as int, old(out)@.len() as int),
        ensures
            final(out)@.len() == old(out)@.len(),
            parts_filled(work, size as int, final(out)@),
    {
        fill_serially(work, size, out)
    }
}

/// **Work that fills a whole buffer**, by the threads of whoever runs it. So it can write to where
/// the bytes are wanted, and no copy of them is made.
pub trait FillWhole {
    /// It can fill a buffer of `len` bytes.
    spec fn takes(&self, len: int) -> bool;

    /// What it leaves in the buffer.
    // verus-lint: allow(bytes): a host buffer
    spec fn made(&self, bytes: Seq<u8>) -> bool;

    /// Fills all of `out`, whatever it held.
    fn make<S: PartRunner>(&self, out: &mut [u8])
        requires
            self.takes(old(out)@.len() as int),
        ensures
            final(out)@.len() == old(out)@.len() && self.made(final(out)@),
    ;
}

/// Runs one part after another, on the caller's thread.
pub struct SerialPartRunner;

impl PartRunner for SerialPartRunner {

}

/// Fills the parts of `out`, one after another.
pub fn fill_serially<W: FillPart>(work: &W, size: usize, out: &mut [u8])
    requires
        parts_taken(work, size as int, old(out)@.len() as int),
    ensures
        final(out)@.len() == old(out)@.len(),
        parts_filled(work, size as int, final(out)@),
{
    reveal(parts_taken);
    let len = out.len();
    let mut p: usize = 0;
    let mut at: usize = 0;
    while at < len
        invariant
            size > 0,
            len == out@.len() && len == old(out)@.len(),
            0 <= at <= len && p <= at,
            at < len ==> at == p * size,
            forall|q: int|
                0 <= q && q * size < len ==> #[trigger] work.takes(
                    q,
                    part_end(q, size as int, len as int) - q * size,
                ),
            forall|q: int|
                0 <= q < p ==> #[trigger] work.filled(
                    q,
                    out@.subrange(q * size, part_end(q, size as int, len as int)),
                ),
            at == len ==> p * size >= len,
        decreases len - at,
    {
        let end = if len - at <= size {
            len
        } else {
            at + size
        };
        proof {
            lemma_mul_is_distributive_add_other_way(size as int, p as int, 1);
            assert(end == part_end(p as int, size as int, len as int));
            assert(work.takes(p as int, part_end(p as int, size as int, len as int) - p * size));
        }
        let ghost was = out@;
        run_part(work, p, at, end, out);
        proof {
            assert forall|q: int| 0 <= q < p + 1 implies #[trigger] work.filled(
                q,
                out@.subrange(q * size, part_end(q, size as int, len as int)),
            ) by {
                if q < p {
                    lemma_row_inside(q, p as int, size as int);
                    lemma_mul_is_distributive_add_other_way(size as int, q, 1);
                    assert(work.filled(
                        q,
                        was.subrange(q * size, part_end(q, size as int, len as int)),
                    ));
                    assert(out@.subrange(q * size, part_end(q, size as int, len as int))
                        =~= was.subrange(q * size, part_end(q, size as int, len as int)));
                }
            }
        }
        at = end;
        p += 1;
    }
    proof {
        assert forall|q: int| 0 <= q && q * size < out@.len() implies #[trigger] work.filled(
            q,
            out@.subrange(q * size, part_end(q, size as int, out@.len() as int)),
        ) by {
            if q >= p {
                lemma_mul_inequality(p as int, q, size as int);
            }
        }
        reveal(parts_filled);
    }
}

/// Runs part `part` on the bytes `at .. end` of `out`; every other byte is unchanged.
fn run_part<W: FillPart>(work: &W, part: usize, at: usize, end: usize, out: &mut [u8])
    requires
        at <= end <= old(out)@.len(),
        work.takes(part as int, end - at),
    ensures
        final(out)@.len() == old(out)@.len(),
        work.filled(part as int, final(out)@.subrange(at as int, end as int)),
        forall|j: int|
            0 <= j < old(out)@.len() && !(at <= j < end) ==> #[trigger] final(out)@[j] == old(
                out,
            )@[j],
{
    let (_, behind) = out.split_at_mut(at);
    let (here, _) = behind.split_at_mut(end - at);
    work.fill(part, here);
    assert(out@.subrange(at as int, end as int) =~= here@);
}

/// How many items a part has when `count` items are cut for the threads of `S`: the quotient,
/// rounded up, so there are at most as many parts as threads.
pub fn items_per_part<S: PartRunner>(count: u64) -> (each: u64)
    requires
        count >= 1,
    ensures
        1 <= each <= count,
{
    let threads = S::threads();
    proof {
        lemma_div_pos_is_pos(count - 1, threads as int);
        lemma_div_nonincreasing(count - 1, threads as int);
    }
    (count - 1) / threads + 1
}

} // verus!
#[cfg(test)]
mod tests;
