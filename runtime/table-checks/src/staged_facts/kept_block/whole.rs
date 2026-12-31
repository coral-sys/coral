//! **A client input written as one column**, for an input that has one row and more elements than a
//! batched request gives as numbers. Such a value, which a request brings and which may have
//! millions of elements, is written by one copy from where the request keeps it. Its record
//! computes that value alone, so it has one batched request with one token. Any other input has a
//! column for each element (`leaf`).
use super::super::rows_most::BatchNumbers;
#[cfg(verus_keep_ghost)]
use super::super::rows_most::most_of;
use super::rows::{RequestInputWords, BatchSource};
#[cfg(verus_keep_ghost)]
use super::{
    block::input_alike,
    leaf::{first_of, lemma_first_next, steps_of},
};
use super::super::record_open::kind_eq;
use coral_plan_input_tables::column::{put, Column};
use coral_plan_input_tables::contiguous_copy::copy_words;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{lemma_only_next, lemma_only_same, only, word_of},
    word::fits,
};
use coral_plan_ir::data::kind_width;
use vstd::prelude::*;

verus! {

/// The batch is one batched request with one token, which has `n` elements of input `x`, and column
/// `c` has a word for each, one after the other.
#[verifier::opaque]
pub open spec fn whole_room<R: BatchSource>(c: Column, batch: &R, x: int, n: int) -> bool {
    &&& batch.batch().requests@.len() == 1 && steps_of(batch.batch(), false, 0) == (0int, 1int)
        && first_of(batch.batch(), false, 0) == 0
    &&& 0 < n && n == c.n && n <= batch.leaf_elems(x) && c.step == c.width()
    &&& batch.has_input(x, false) && batch.leaf_fits(x, c.kind)
}

/// Word `k` is element `k` of input `x` at that token.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn whole_is<R: BatchSource>(
    b: Seq<u8>,
    c: Column,
    batch: &R,
    x: int,
) -> bool {
    forall|k: int| 0 <= k < c.n ==> #[trigger] word_of(b, c, k) == batch.leaf_at(x, 0, 0, k)
}

/// Whether the batch, whose numbers are `m`, has room in the column.
pub(super) fn whole_has_room<R: BatchSource>(
    c: &Column,
    batch: &R,
    x: usize,
    n: usize,
    m: &BatchNumbers,
) -> (r: bool)
    requires
        batch.wf() && most_of(*m, batch.batch()),
    ensures
        r ==> whole_room(*c, batch, x as int, n as int),
{
    proof {
        reveal(whole_room);
        reveal(most_of);
        if m.requests == 1 {
            lemma_first_next(batch.batch(), false, 0, 1);
        }
    }
    m.requests == 1 && m.steps == 1 && n > 0 && n == c.n && c.step == kind_width(&c.kind) as usize
        && batch.gives_input(x, false, n - 1, c.kind)
}

/// **Writes all elements of input `x`** with one copy from where they lie in the request.
pub(super) fn write_whole<R: BatchSource>(b: &mut [u8], c: &Column, batch: &R, x: usize)
    requires
        batch.wf() && c.wf(old(b)@.len() as int) && whole_room(*c, batch, x as int, c.n as int),
    ensures
        whole_is(final(b)@, *c, batch, x as int),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    proof {
        reveal(whole_room);
    }
    let r = batch.input_words(x, false, 0, 0);
    let ghost n = batch.leaf_elems(x as int);
    proof {
        assert(r.numbers_fit_kind(c.kind, 1, n));
        assert forall|k: int| 0 <= k < c.n implies #[trigger] r.at(0, k) == batch.leaf_at(
            x as int,
            0,
            0,
            k,
        ) by {
            assert(r.at(0, k) == batch.leaf_at(x as int, 0, 0int + 0int, k));
        }
        reveal(RequestInputWords::covers);
    }
    if let RequestInputWords::Value(from, kind) = r {
        let len = from.len();
        let w = kind_width(&c.kind) as usize;
        if kind_eq(kind, c.kind) && len / w == c.n && len % w == 0 {
            proof {
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(len as int, w as int);
                vstd::arithmetic::mul::lemma_mul_is_commutative(w as int, c.n as int);
            }
            copy_words(b, c, from);
            assert forall|k: int| 0 <= k < c.n implies #[trigger] word_of(b@, *c, k)
                == batch.leaf_at(x as int, 0, 0, k) by {
                assert(word_of(b@, *c, k) == r.at(0, k));
            }
            return;
        }
    }
    proof {
        lemma_only_same(b@, *c);
    }
    let mut k: usize = 0;
    while k < c.n
        invariant
            k <= c.n <= n && c.wf(b@.len() as int) && b@.len() == old(b)@.len() && only(
                old(b)@,
                b@,
                *c,
            ),
            r.covers(1, n) && r.numbers_fit_kind(c.kind, 1, n),
            forall|j: int| 0 <= j < k ==> #[trigger] word_of(b@, *c, j) == r.at(0, j),
        decreases c.n - k,
    {
        let ghost mid = b@;
        proof {
            reveal(RequestInputWords::numbers_fit_kind);
            assert(fits(c.kind, r.at(0, k as int)));
        }
        put(b, c, k, r.number(0, k, Ghost(1), Ghost(n)));
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
        }
        k += 1;
    }
    proof {
        assert forall|k: int| 0 <= k < c.n implies #[trigger] word_of(b@, *c, k) == batch.leaf_at(
            x as int,
            0,
            0,
            k,
        ) by {
            assert(word_of(b@, *c, k) == r.at(0, k));
        }
    }
}

/// Two batches that say the same of the input say the same of its column.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) proof fn lemma_whole_alike<R: BatchSource, S: BatchSource>(
    b: Seq<u8>,
    c: Column,
    y: &R,
    z: &S,
    x: int,
)
    requires
        input_alike(y, z, (x, x)),
    ensures
        whole_is(b, c, y, x) ==> whole_is(b, c, z, x),
        forall|n: int| #[trigger] whole_room(c, y, x, n) ==> whole_room(c, z, x, n),
{
    reveal(input_alike);
    reveal(whole_room);
    if whole_is(b, c, y, x) {
        assert forall|k: int| 0 <= k < c.n implies #[trigger] word_of(b, c, k) == z.leaf_at(
            x,
            0,
            0,
            k,
        ) by {
            assert(y.leaf_at(x, 0, 0, k) == z.leaf_at(x, 0, 0, k));
        }
    }
}

} // verus!
