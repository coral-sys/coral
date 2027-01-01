//! **The two extra tables of a store that is read through a window**, column by column: how many
//! positions the listed pages of each batched request hold up to its length, and the first position
//! that each batch token reads. The words after the live batched requests and tokens are 0.
//! The first positions are one of the columns that `step_words` writes.
use super::rows::BatchSource;
#[cfg(verus_keep_ghost)]
use super::super::{record_cells::BatchPages, written::window_laws::listed_of};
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

} // verus!
