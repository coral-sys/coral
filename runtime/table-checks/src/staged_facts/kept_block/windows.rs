//! **The two extra tables of a store that is read through a window**, column by column: how many
//! positions the listed pages of each batched request hold up to its length, and the first position
//! that each batch token reads. The words after the live batched requests and tokens are 0.
use super::rows::BatchSource;
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{lemma_next_tokens, tokens_before, BatchPages},
    written::{
        cells::lemma_starts_rise,
        window_laws::{listed_of, lowest},
    },
};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_plan_input_tables::column::{put, Column};
use coral_plan_input_tables::table::clear;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{lemma_only_next, lemma_only_same, only, word_of},
    table::empty_from,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_u32_product;
use vstd::prelude::*;

verus! {

/// There is room for batched request `s`: the pages that left held only tokens from before the
/// record, and its length fits 31 bits.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn listed_room(batch: Batch, u: BatchPages, cells: int, s: int) -> bool {
    cells * u.first_of(s) <= batch.requests@[s].old && batch.requests@[s].old
        + batch.requests@[s].count <= i32::MAX
}

/// How many positions the listed pages of each batched request hold up to its length, and 0 after
/// the last one.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn listed_are(
    b: Seq<u8>,
    c: Column,
    u: BatchPages,
    batch: Batch,
    cells: int,
) -> bool {
    forall|s: int|
        0 <= s < c.n ==> #[trigger] word_of(b, c, s) == if s < batch.requests@.len() {
            listed_of(batch, u, cells, s)
        } else {
            0
        }
}

/// The first positions that the first `n` new tokens of batched request `s` read.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
pub open spec fn request_lows(
    b: Seq<u8>,
    c: Column,
    batch: Batch,
    back: int,
    s: int,
    n: int,
) -> bool {
    forall|i: int|
        0 <= i < n ==> #[trigger] word_of(b, c, tokens_before(batch, s) + i) == lowest(
            batch.requests@[s].old + i,
            back,
        )
}

/// The first position that each batch token reads, and 0 after the last one.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn lows_are(b: Seq<u8>, c: Column, batch: Batch, back: int) -> bool {
    &&& forall|s: int|
        0 <= s < batch.requests@.len() ==> #[trigger] request_lows(
            b,
            c,
            batch,
            back,
            s,
            batch.requests@[s].count as int,
        )
    &&& empty_from(b, c, tokens_before(batch, batch.requests@.len() as int), 0)
}

/// The batched requests before `s` still have their first positions if none of their words changed.
pub(super) proof fn lemma_lows_stay(
    old: Seq<u8>,
    new: Seq<u8>,
    c: Column,
    batch: Batch,
    back: int,
    s: int,
)
    requires
        0 <= s <= batch.requests@.len() && tokens_before(batch, batch.requests@.len() as int)
            <= c.n,
        forall|k: int|
            0 <= k < tokens_before(batch, s) ==> #[trigger] word_of(new, c, k) == word_of(
                old,
                c,
                k,
            ),
        forall|r: int|
            0 <= r < s ==> #[trigger] request_lows(
                old,
                c,
                batch,
                back,
                r,
                batch.requests@[r].count as int,
            ),
    ensures
        forall|r: int|
            0 <= r < s ==> #[trigger] request_lows(
                new,
                c,
                batch,
                back,
                r,
                batch.requests@[r].count as int,
            ),
{
    assert forall|r: int| 0 <= r < s implies #[trigger] request_lows(
        new,
        c,
        batch,
        back,
        r,
        batch.requests@[r].count as int,
    ) by {
        assert(request_lows(old, c, batch, back, r, batch.requests@[r].count as int));
        reveal(request_lows);
        lemma_next_tokens(batch, r);
        lemma_starts_rise(batch, 0, r);
        lemma_starts_rise(batch, r + 1, s);
    }
}

/// **Writes how many positions the listed pages hold.** The last record had `was` batched requests.
pub(super) fn write_listed<R: BatchSource>(
    b: &mut [u8],
    c: &Column,
    e: usize,
    source: &R,
    cells: u32,
    was: usize,
)
    requires
        source.wf() && e < source.stores() && c.wf(old(b)@.len() as int) && !(c.kind is U8)
            && source.batch().requests@.len() <= c.n && was <= c.n,
        forall|s: int|
            0 <= s < source.batch().requests@.len() ==> #[trigger] listed_room(
                source.batch(),
                source.pages(e as int),
                cells as int,
                s,
            ),
        empty_from(old(b)@, *c, was as int, 0),
    ensures
        listed_are(final(b)@, *c, source.pages(e as int), source.batch(), cells as int),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let n = source.request_count();
    let ghost (u, batch) = (source.pages(e as int), source.batch());
    let mut s: usize = 0;
    proof {
        lemma_only_same(b@, *c);
    }
    while s < n
        invariant
            source.wf() && e < source.stores() && u == source.pages(e as int) && batch
                == source.batch() && n == batch.requests@.len() && s <= n <= c.n,
            c.wf(b@.len() as int) && !(c.kind is U8) && b@.len() == old(b)@.len() && only(
                old(b)@,
                b@,
                *c,
            ),
            forall|s: int| 0 <= s < n ==> #[trigger] listed_room(batch, u, cells as int, s),
            forall|k: int|
                0 <= k < s ==> #[trigger] word_of(b@, *c, k) == listed_of(
                    batch,
                    u,
                    cells as int,
                    k,
                ),
            forall|k: int|
                s <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - s,
    {
        let ghost mid = b@;
        let (first, (old_steps, count)) = (source.first_page(e, s), source.steps(s));
        proof {
            assert(listed_room(batch, u, cells as int, s as int));
            lemma_u32_product(cells, first);
        }
        let left = cells as u64 * first as u64;
        put(b, c, s, (old_steps + count) as i64 - left as i64);
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
        }
        s += 1;
    }
    let ghost mid = b@;
    let end = if was < n {
        n
    } else {
        was
    };
    assert(empty_from(mid, *c, end as int, 0)) by {
        reveal(empty_from);
    }
    clear(b, c, n, end, 0);
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        reveal(empty_from);
    }
}

/// **Writes the first position that each batch token reads.** The last record had `was` tokens.
pub(super) fn write_lows<R: BatchSource>(
    b: &mut [u8],
    c: &Column,
    source: &R,
    back: u32,
    was: usize,
)
    requires
        source.wf() && was <= c.n && c.wf(old(b)@.len() as int) && !(c.kind is U8),
        tokens_before(source.batch(), source.batch().requests@.len() as int) <= c.n,
        forall|s: int|
            0 <= s < source.batch().requests@.len() ==> (#[trigger] source.batch().requests@[s]).old
                + source.batch().requests@[s].count <= i32::MAX,
        empty_from(old(b)@, *c, was as int, 0),
    ensures
        lows_are(final(b)@, *c, source.batch(), back as int),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let n = source.request_count();
    let ghost batch = source.batch();
    let (mut at, mut s): (usize, usize) = (0, 0);
    proof {
        lemma_only_same(b@, *c);
        lemma_starts_rise(batch, 0, n as int);
    }
    while s < n
        invariant
            source.wf() && batch == source.batch() && n == batch.requests@.len() && s <= n && at
                == tokens_before(batch, s as int) && tokens_before(batch, n as int) <= c.n,
            forall|s: int|
                0 <= s < n ==> (#[trigger] batch.requests@[s]).old + batch.requests@[s].count
                    <= i32::MAX,
            c.wf(b@.len() as int) && !(c.kind is U8) && b@.len() == old(b)@.len() && only(
                old(b)@,
                b@,
                *c,
            ),
            forall|r: int|
                0 <= r < s ==> #[trigger] request_lows(
                    b@,
                    *c,
                    batch,
                    back as int,
                    r,
                    batch.requests@[r].count as int,
                ),
            forall|k: int|
                at <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - s,
    {
        let ghost row0 = b@;
        let (first, count) = source.steps(s);
        proof {
            lemma_next_tokens(batch, s as int);
            lemma_starts_rise(batch, 0, s as int);
            lemma_starts_rise(batch, s + 1, n as int);
            assert(batch.requests@[s as int].old + batch.requests@[s as int].count <= i32::MAX);
            assert(request_lows(b@, *c, batch, back as int, s as int, 0)) by {
                reveal(request_lows);
            }
        }
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count && first == batch.requests@[s as int].old && count
                    == batch.requests@[s as int].count && first + count <= i32::MAX,
                0 <= s < batch.requests@.len() && at == tokens_before(batch, s as int) && at + count
                    <= c.n,
                c.wf(b@.len() as int) && !(c.kind is U8) && b@.len() == old(b)@.len() && only(
                    old(b)@,
                    b@,
                    *c,
                ),
                request_lows(b@, *c, batch, back as int, s as int, i as int),
                forall|k: int|
                    0 <= k < at ==> #[trigger] word_of(b@, *c, k) == word_of(row0, *c, k),
                forall|k: int|
                    at + i <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
            decreases count - i,
        {
            let ghost mid = b@;
            let next = (first + i + 1) as i64;
            put(
                b,
                c,
                at + i,
                if next <= back as i64 {
                    0
                } else {
                    next - back as i64
                },
            );
            proof {
                lemma_only_next(old(b)@, mid, b@, *c);
                assert(request_lows(b@, *c, batch, back as int, s as int, i + 1)) by {
                    reveal(request_lows);
                    assert forall|j: int| 0 <= j < i + 1 implies #[trigger] word_of(
                        b@,
                        *c,
                        tokens_before(batch, s as int) + j,
                    ) == lowest(batch.requests@[s as int].old + j, back as int) by {
                        if j < i {
                            assert(word_of(b@, *c, at + j) == word_of(mid, *c, at + j));
                        }
                    }
                }
            }
            i += 1;
        }
        proof {
            lemma_lows_stay(row0, b@, *c, batch, back as int, s as int);
        }
        at += count;
        s += 1;
    }
    let ghost mid = b@;
    let end = if was < at {
        at
    } else {
        was
    };
    assert(empty_from(mid, *c, end as int, 0)) by {
        reveal(empty_from);
    }
    clear(b, c, at, end, 0);
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        lemma_lows_stay(mid, b@, *c, batch, back as int, n as int);
    }
}

} // verus!
