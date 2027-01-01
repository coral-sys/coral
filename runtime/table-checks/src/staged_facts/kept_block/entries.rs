//! **Lists of rows that a step picks out**, and the numbers of their entries. A kernel that works
//! on a few of a step's rows, or on groups of them, reads which ones from a list, so that it
//! searches none: the rows that end a block of `k` positions, the first row of each group of a
//! request's rows, or the first rows of the requests with few rows in the step ([`EntryList`]).
//! The entries stand in the order of the requests, and behind the last one stands -1. A list of
//! another kind is one case more of `entries_of` and `entry_row`, with `lemma_entries` of it.
//!
//! How many entries a request has goes by its own two numbers alone (`entries_of`), so an entry's
//! place is the sum over the requests before (`entries_before`) and its place among its request's.
use super::rows::BatchSource;
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{lemma_next_tokens, tokens_before},
    written::cells::lemma_starts_rise,
};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_plan_input_tables::column::{fill, put, Column};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{lemma_only_next, lemma_only_same, only, word_of},
    table::empty_from,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::*,
    mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

#[allow(
    missing_docs,
    reason = "verus! makes methods for the fields of the cases, without docs"
)]
mod kinds {
    use vstd::prelude::*;
    verus! {

/// What a list has an entry for.
#[derive(Clone, Copy)]
pub enum EntryList {
    /// Each row that ends a block of so many positions.
    Closing(u32),
    /// Each group of so many rows, or fewer, of one request that has more rows than the second
    /// number says. The request's rows are cut from its first one on. The entry is the group's
    /// first row.
    Groups(u32, u32),
    /// Each request with so many rows in the step, or fewer. The entry is its first row.
    Small(u32),
}

} // verus!
}
pub use kinds::EntryList;

verus! {

/// The rows of a group, or the positions of a block, are one or more.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn cuts(l: EntryList) -> bool {
    match l {
        EntryList::Closing(k) => k > 0,
        EntryList::Groups(k, small) => k > 0 && small > 0,
        EntryList::Small(_) => true,
    }
}

/// How many groups of `rows` rows a request with `count` rows has, none if it is a small one.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn groups_of(rows: u32, small: u32, count: int) -> int {
    if count > small {
        (count + rows - 1) / (rows as int)
    } else {
        0
    }
}

/// How many entries a request has that had `old` steps before the record and runs `count` in it.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn entries_of(l: EntryList, old: int, count: int) -> int {
    match l {
        EntryList::Closing(k) => (old + count) / (k as int) - old / (k as int),
        EntryList::Groups(k, small) => groups_of(k, small, count),
        EntryList::Small(small) => if 0 < count <= small {
            1
        } else {
            0
        },
    }
}

/// The row of entry `j` of such a request, counted from the request's first row in the record.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn entry_row(l: EntryList, old: int, j: int) -> int {
    match l {
        EntryList::Closing(k) => (old / (k as int) + j + 1) * k - 1 - old,
        EntryList::Groups(k, _) => j * k,
        EntryList::Small(_) => 0,
    }
}

/// The entries of the first `s` batched requests.
// verus-lint: allow(no-new-open-spec): a sum that unfolds by one request at a time
pub open spec fn entries_before(l: EntryList, batch: Batch, s: int) -> int
    decreases s,
{
    if s <= 0 {
        0
    } else {
        let r = batch.requests@[s - 1];
        entries_before(l, batch, s - 1) + entries_of(l, r.old as int, r.count as int)
    }
}

/// A request has no more entries than rows, and the entries' rows are its own.
pub(super) proof fn lemma_entries(l: EntryList, old: int, count: int)
    requires
        cuts(l) && 0 <= old && 0 <= count,
    ensures
        0 <= entries_of(l, old, count) <= count,
        forall|j: int|
            0 <= j < entries_of(l, old, count) ==> 0 <= #[trigger] entry_row(l, old, j) < count,
{
    match l {
        EntryList::Closing(k) => {
            let (k, a, b) = (k as int, old / (k as int), (old + count) / (k as int));
            lemma_fundamental_div_mod(old, k);
            lemma_fundamental_div_mod(old + count, k);
            lemma_mod_bound(old, k);
            lemma_mod_bound(old + count, k);
            lemma_div_is_ordered(old, old + count, k);
            // `count` positions more close no more than `count` blocks.
            lemma_mul_inequality(1, k, count);
            lemma_mul_is_commutative(k, count);
            lemma_div_is_ordered(old + count, old + count * k, k);
            lemma_hoist_over_denominator(old, count, k as nat);
            assert forall|j: int| 0 <= j < b - a implies 0 <= #[trigger] entry_row(l, old, j)
                < count by {
                lemma_mul_inequality(a + 1, a + j + 1, k);
                lemma_mul_inequality(a + j + 1, b, k);
                lemma_mul_is_distributive_add_other_way(k, a, 1);
                lemma_mul_is_commutative(k, a);
                lemma_mul_is_commutative(k, b);
                assert(old < (a + j + 1) * k <= old + count);
            }
        },
        EntryList::Groups(k, small) => {
            if count > small {
                let (k, m) = (k as int, (count + k - 1) / (k as int));
                lemma_fundamental_div_mod(count + k - 1, k);
                lemma_mod_bound(count + k - 1, k);
                lemma_mul_inequality(1, k, count);
                lemma_mul_is_commutative(k, count);
                lemma_div_is_ordered(k - 1 + count, k - 1 + count * k, k);
                lemma_hoist_over_denominator(k - 1, count, k as nat);
                lemma_basic_div(k - 1, k);
                lemma_div_pos_is_pos(count + k - 1, k);
                assert(0 <= m <= count);
                assert forall|j: int| 0 <= j < m implies 0 <= #[trigger] entry_row(l, old, j)
                    < count by {
                    lemma_mul_inequality(j + 1, m, k);
                    lemma_mul_is_distributive_add_other_way(k, j, 1);
                    lemma_mul_is_commutative(k, m);
                    lemma_mul_nonnegative(j, k);
                    assert(0 <= j * k < count);
                }
            }
        },
        EntryList::Small(_) => {},
    }
}

/// The entries of more requests are more, and no more than their rows.
pub(super) proof fn lemma_entries_rise(l: EntryList, batch: Batch, a: int, b: int)
    requires
        cuts(l) && 0 <= a <= b <= batch.requests@.len(),
    ensures
        0 <= entries_before(l, batch, a) <= entries_before(l, batch, b) <= tokens_before(batch, b),
    decreases b,
{
    if b == 0 {
        lemma_starts_rise(batch, 0, 0);
    } else {
        let r = batch.requests@[b - 1];
        lemma_entries(l, r.old as int, r.count as int);
        lemma_next_tokens(batch, b - 1);
        lemma_entries_rise(
            l,
            batch,
            if a < b {
                a
            } else {
                b - 1
            },
            b - 1,
        );
    }
}

/// `entries_of`, computed: who makes a batch counts by it too, against the places that the plan's
/// tables have (`PlanBlockWriter::numbers_plan`).
#[allow(clippy::manual_div_ceil, reason = "Verus has no specification for div_ceil")]
pub fn count_entries(l: EntryList, old: usize, count: usize) -> (n: usize)
    requires
        cuts(l) && old + count <= i32::MAX,
    ensures
        n == entries_of(l, old as int, count as int) && n <= count,
{
    proof {
        lemma_entries(l, old as int, count as int);
    }
    match l {
        EntryList::Closing(k) => {
            proof {
                lemma_div_is_ordered(old as int, old + count, k as int);
            }
            (old + count) / k as usize - old / k as usize
        },
        EntryList::Groups(k, small) => if count > small as usize {
            ((count as u64 + k as u64 - 1) / k as u64) as usize
        } else {
            0
        },
        EntryList::Small(small) => if 0 < count && count <= small as usize {
            1
        } else {
            0
        },
    }
}

/// `entry_row`, computed for one of the request's entries.
fn find_entry_row(l: EntryList, old: usize, count: usize, j: usize) -> (i: usize)
    requires
        cuts(l) && old + count <= i32::MAX && j < entries_of(l, old as int, count as int),
    ensures
        i == entry_row(l, old as int, j as int) && i < count,
{
    proof {
        lemma_entries(l, old as int, count as int);
        assert(0 <= entry_row(l, old as int, j as int) < count);
    }
    match l {
        EntryList::Closing(k) => {
            let next = old as u64 / k as u64 + j as u64 + 1;
            (next * k as u64 - 1 - old as u64) as usize
        },
        EntryList::Groups(k, _) => (j as u64 * k as u64) as usize,
        EntryList::Small(_) => 0,
    }
}

/// All entries of a record.
pub(super) fn count_all<R: BatchSource>(l: EntryList, source: &R) -> (n: usize)
    requires
        source.wf() && cuts(l),
        tokens_before(source.batch(), source.batch().requests@.len() as int) <= i32::MAX,
        forall|s: int|
            0 <= s < source.batch().requests@.len() ==> (#[trigger] source.batch().requests@[s]).old
                + source.batch().requests@[s].count <= i32::MAX,
    ensures
        n == entries_before(l, source.batch(), source.batch().requests@.len() as int),
{
    let many = source.request_count();
    let ghost batch = source.batch();
    let (mut s, mut n): (usize, usize) = (0, 0);
    while s < many
        invariant
            source.wf() && cuts(l) && batch == source.batch() && many == batch.requests@.len(),
            s <= many && n == entries_before(l, batch, s as int),
            tokens_before(batch, many as int) <= i32::MAX,
            forall|s: int|
                0 <= s < many ==> (#[trigger] batch.requests@[s]).old + batch.requests@[s].count
                    <= i32::MAX,
        decreases many - s,
    {
        let (old, count) = source.steps(s);
        proof {
            assert(batch.requests@[s as int].old + batch.requests@[s as int].count <= i32::MAX);
            lemma_entries_rise(l, batch, s + 1, many as int);
        }
        n += count_entries(l, old, count);
        s += 1;
    }
    n
}

/// The first `m` entries of batched request `s`.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
pub open spec fn request_entries(
    b: Seq<u8>,
    c: Column,
    l: EntryList,
    batch: Batch,
    s: int,
    m: int,
) -> bool {
    forall|j: int|
        0 <= j < m ==> #[trigger] word_of(b, c, entries_before(l, batch, s) + j) == tokens_before(
            batch,
            s,
        ) + entry_row(l, batch.requests@[s].old as int, j)
}

/// All entries of batched request `s`.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which the writer fills; a few words that every use unfolds
pub open spec fn all_entries(b: Seq<u8>, c: Column, l: EntryList, batch: Batch, s: int) -> bool {
    let r = batch.requests@[s];
    request_entries(b, c, l, batch, s, entries_of(l, r.old as int, r.count as int))
}

/// **The list says which rows of the step it has**, and -1 behind the last of them.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn entries_are(
    b: Seq<u8>,
    c: Column,
    l: EntryList,
    batch: Batch,
) -> bool {
    let n = batch.requests@.len() as int;
    &&& forall|s: int| 0 <= s < n ==> #[trigger] all_entries(b, c, l, batch, s)
    &&& empty_from(b, c, entries_before(l, batch, n), -1)
}

/// The requests before `s` still have their entries if none of these words changed.
pub(super) proof fn lemma_entries_stay(
    old: Seq<u8>,
    new: Seq<u8>,
    c: Column,
    l: EntryList,
    batch: Batch,
    s: int,
)
    requires
        cuts(l) && 0 <= s <= batch.requests@.len(),
        forall|k: int|
            0 <= k < entries_before(l, batch, s) ==> #[trigger] word_of(new, c, k) == word_of(
                old,
                c,
                k,
            ),
        forall|r: int| 0 <= r < s ==> #[trigger] all_entries(old, c, l, batch, r),
    ensures
        forall|r: int| 0 <= r < s ==> #[trigger] all_entries(new, c, l, batch, r),
{
    assert forall|r: int| 0 <= r < s implies #[trigger] all_entries(new, c, l, batch, r) by {
        assert(all_entries(old, c, l, batch, r));
        reveal(request_entries);
        lemma_entries_rise(l, batch, 0, r);
        lemma_entries_rise(l, batch, r + 1, s);
    }
}

/// **Writes the list**, each word of it.
pub(super) fn write_entries<R: BatchSource>(b: &mut [u8], c: &Column, source: &R, l: EntryList)
    requires
        source.wf() && cuts(l) && c.wf(old(b)@.len() as int),
        c.kind is I32 || c.kind is I64,
        tokens_before(source.batch(), source.batch().requests@.len() as int) <= i32::MAX,
        entries_before(l, source.batch(), source.batch().requests@.len() as int) <= c.n,
        forall|s: int|
            0 <= s < source.batch().requests@.len() ==> (#[trigger] source.batch().requests@[s]).old
                + source.batch().requests@[s].count <= i32::MAX,
    ensures
        entries_are(final(b)@, *c, l, source.batch()),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let n = source.request_count();
    let ghost batch = source.batch();
    let (mut at, mut e, mut s): (usize, usize, usize) = (0, 0, 0);
    proof {
        lemma_only_same(b@, *c);
        lemma_starts_rise(batch, 0, n as int);
    }
    while s < n
        invariant
            source.wf() && cuts(l) && batch == source.batch() && n == batch.requests@.len(),
            s <= n && at == tokens_before(batch, s as int) && e == entries_before(
                l,
                batch,
                s as int,
            ),
            tokens_before(batch, n as int) <= i32::MAX && entries_before(l, batch, n as int) <= c.n,
            c.kind is I32 || c.kind is I64,
            forall|s: int|
                0 <= s < n ==> (#[trigger] batch.requests@[s]).old + batch.requests@[s].count
                    <= i32::MAX,
            c.wf(b@.len() as int) && b@.len() == old(b)@.len() && only(old(b)@, b@, *c),
            forall|r: int| 0 <= r < s ==> #[trigger] all_entries(b@, *c, l, batch, r),
        decreases n - s,
    {
        let ghost row0 = b@;
        let (old_steps, count) = source.steps(s);
        proof {
            assert(batch.requests@[s as int].old + batch.requests@[s as int].count <= i32::MAX);
            lemma_next_tokens(batch, s as int);
            lemma_starts_rise(batch, s + 1, n as int);
            lemma_entries_rise(l, batch, s + 1, n as int);
            assert(request_entries(b@, *c, l, batch, s as int, 0)) by {
                reveal(request_entries);
            }
        }
        let m = count_entries(l, old_steps, count);
        let mut j: usize = 0;
        while j < m
            invariant
                cuts(l) && 0 <= s < batch.requests@.len() && j <= m,
                old_steps == batch.requests@[s as int].old && count
                    == batch.requests@[s as int].count && old_steps + count <= i32::MAX,
                m == entries_of(l, old_steps as int, count as int) && e + m <= c.n,
                at == tokens_before(batch, s as int) && at + count <= i32::MAX,
                e == entries_before(l, batch, s as int),
                c.kind is I32 || c.kind is I64,
                c.wf(b@.len() as int) && b@.len() == old(b)@.len() && only(old(b)@, b@, *c),
                request_entries(b@, *c, l, batch, s as int, j as int),
                forall|k: int| 0 <= k < e ==> #[trigger] word_of(b@, *c, k) == word_of(row0, *c, k),
            decreases m - j,
        {
            let ghost mid = b@;
            let row = find_entry_row(l, old_steps, count, j);
            put(b, c, e + j, (at + row) as i64);
            proof {
                lemma_only_next(old(b)@, mid, b@, *c);
                assert(request_entries(b@, *c, l, batch, s as int, j + 1)) by {
                    reveal(request_entries);
                    assert forall|i: int| 0 <= i < j + 1 implies #[trigger] word_of(
                        b@,
                        *c,
                        entries_before(l, batch, s as int) + i,
                    ) == tokens_before(batch, s as int) + entry_row(
                        l,
                        batch.requests@[s as int].old as int,
                        i,
                    ) by {
                        if i < j {
                            assert(word_of(b@, *c, e + i) == word_of(mid, *c, e + i));
                        }
                    }
                }
            }
            j += 1;
        }
        proof {
            assert(all_entries(b@, *c, l, batch, s as int));
            lemma_entries_stay(row0, b@, *c, l, batch, s as int);
        }
        at += count;
        e += m;
        s += 1;
    }
    let ghost mid = b@;
    fill(b, c, e, c.n, -1);
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        lemma_entries_stay(mid, b@, *c, l, batch, n as int);
        reveal(empty_from);
    }
}

} // verus!
