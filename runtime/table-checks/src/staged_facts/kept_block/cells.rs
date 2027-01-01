//! **The starts, the lengths, the first pages and the cells of one store**, column by column. Each
//! function writes one column and states two things: what the column holds afterwards, and that no
//! other byte changed (`only`).
use super::rows::BatchSource;
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{cached_position_of_step, lemma_next_tokens, tokens_before, BatchPages},
    written::{cells::lemma_starts_rise, word_at},
};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_plan_input_tables::column::{fill, put, Column};
use coral_plan_input_tables::table::rise;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{lemma_only_next, lemma_only_same, only, word_of},
    table::{empty_from, run_put},
    word::fits,
};
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_div_basics, lemma_div_is_ordered_by_denominator};
use vstd::prelude::*;

verus! {

/// `n` words of `kind` from byte `at` on, one after the other.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn packed(c: Column, at: usize, kind: WordKindData, n: int) -> bool {
    c.at == at && c.kind == kind && c.n == n && c.step == word_width(kind.den())
}

/// A word of a packed column is the word that `written/` speaks of.
pub(super) proof fn lemma_packed_word(b: Seq<u8>, c: Column, i: int)
    requires
        packed(c, c.at, c.kind, c.n as int),
    ensures
        word_of(b, c, i) == word_at(b, c.at as int, c.kind, i),
{
    reveal(word_of);
    reveal(word_at);
}

/// Word `s` is the number of batch tokens before batched request `s`. From the first word after the
/// last batched request on, it is the total.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn starts_are(b: Seq<u8>, c: Column, batch: Batch) -> bool {
    forall|s: int| 0 <= s < c.n ==> #[trigger] word_of(b, c, s) == tokens_before(batch, s)
}

/// **The starts.** The words after the last batched request hold the total. The last record left
/// its total `was.1` in every word from `was.0` on, so they are written again only where the total
/// differs or this record has fewer batched requests.
pub(super) fn write_starts<R: BatchSource>(
    b: &mut [u8],
    c: &Column,
    source: &R,
    was: (usize, usize),
) -> (total: usize)
    requires
        source.wf() && c.wf(old(b)@.len() as int) && !(c.kind is U8)
            && source.batch().requests@.len() < c.n,
        tokens_before(source.batch(), source.batch().requests@.len() as int) <= i32::MAX,
        was.1 <= i32::MAX && empty_from(old(b)@, *c, was.0 as int, was.1 as int),
    ensures
        starts_are(final(b)@, *c, source.batch()),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
        total == tokens_before(source.batch(), source.batch().requests@.len() as int),
{
    let n = source.request_count();
    let ghost batch = source.batch();
    let mut total: usize = 0;
    let mut s: usize = 0;
    proof {
        lemma_only_same(b@, *c);
        lemma_starts_rise(batch, 0, n as int);
    }
    while s < n
        invariant
            source.wf() && batch == source.batch() && n == batch.requests@.len() && s <= n < c.n,
            c.wf(b@.len() as int) && !(c.kind is U8) && b@.len() == old(b)@.len() && only(
                old(b)@,
                b@,
                *c,
            ),
            total == tokens_before(batch, s as int),
            tokens_before(batch, n as int) <= i32::MAX,
            forall|k: int| 0 <= k < s ==> #[trigger] word_of(b@, *c, k) == tokens_before(batch, k),
            forall|k: int|
                s <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - s,
    {
        let ghost mid = b@;
        proof {
            lemma_starts_rise(batch, s as int, n as int);
            lemma_starts_rise(batch, s + 1, n as int);
            lemma_next_tokens(batch, s as int);
        }
        put(b, c, s, total as i64);
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
        }
        total += source.steps(s).1;
        s += 1;
    }
    let end = if total == was.1 && was.0 <= n {
        n + 1
    } else {
        c.n
    };
    let ghost mid = b@;
    fill(b, c, n, end, total as i64);
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        reveal(empty_from);
        reveal(only);
    }
    total
}

/// The length of each batched request after the record, and 0 after the last one.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn lens_are(b: Seq<u8>, c: Column, batch: Batch) -> bool {
    let n = batch.requests@.len() as int;
    forall|s: int|
        0 <= s < c.n ==> #[trigger] word_of(b, c, s) == if s < n {
            batch.requests@[s].old + batch.requests@[s].count
        } else {
            0
        }
}

/// **The lengths.** The last record had `was` batched requests.
pub(super) fn write_lens<R: BatchSource>(b: &mut [u8], c: &Column, source: &R, was: usize)
    requires
        source.wf() && c.wf(old(b)@.len() as int) && !(c.kind is U8)
            && source.batch().requests@.len() <= c.n && was <= c.n,
        forall|s: int|
            0 <= s < source.batch().requests@.len() ==> (#[trigger] source.batch().requests@[s]).old
                + source.batch().requests@[s].count <= i32::MAX,
        empty_from(old(b)@, *c, was as int, 0),
    ensures
        lens_are(final(b)@, *c, source.batch()),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let n = source.request_count();
    let ghost batch = source.batch();
    let mut s: usize = 0;
    proof {
        lemma_only_same(b@, *c);
    }
    while s < n
        invariant
            source.wf() && batch == source.batch() && n == batch.requests@.len() && s <= n <= c.n,
            c.wf(b@.len() as int) && !(c.kind is U8) && b@.len() == old(b)@.len() && only(
                old(b)@,
                b@,
                *c,
            ),
            forall|s: int|
                0 <= s < n ==> (#[trigger] batch.requests@[s]).old + batch.requests@[s].count
                    <= i32::MAX,
            forall|k: int|
                0 <= k < s ==> #[trigger] word_of(b@, *c, k) == batch.requests@[k].old
                    + batch.requests@[k].count,
            forall|k: int|
                s <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - s,
    {
        let ghost mid = b@;
        let (before, count) = source.steps(s);
        assert(batch.requests@[s as int].old + batch.requests@[s as int].count <= i32::MAX);
        put(b, c, s, (before + count) as i64);
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
        }
        s += 1;
    }
    let ghost mid = b@;
    fill(b, c, n, was, 0);
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        reveal(empty_from);
        reveal(only);
    }
}

/// **How many rows a store had of a request before the record**, with a row for `block` positions,
/// from position `low` on: the most whose positions are all among the `old` ones. `low` may lie
/// behind them, and then there is none.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn rows_before(old: int, low: int, block: int) -> int {
    if low <= old {
        (old - low) / block
    } else {
        0
    }
}

/// How many blocks of `block` positions each batched request had closed before the record, and 0
/// after the last one. With blocks of 1 it is its length then.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn closed_before_are(
    b: Seq<u8>,
    c: Column,
    batch: Batch,
    block: int,
) -> bool {
    let n = batch.requests@.len() as int;
    forall|s: int|
        0 <= s < c.n ==> #[trigger] word_of(b, c, s) == if s < n {
            rows_before(batch.requests@[s].old as int, 0, block)
        } else {
            0
        }
}

/// **The blocks closed before the record.** The last record had `was` batched requests.
pub(super) fn write_closed_before<R: BatchSource>(
    b: &mut [u8],
    c: &Column,
    source: &R,
    block: u32,
    was: usize,
)
    requires
        source.wf() && c.wf(old(b)@.len() as int) && !(c.kind is U8)
            && source.batch().requests@.len() <= c.n && was <= c.n && block > 0,
        forall|s: int|
            0 <= s < source.batch().requests@.len() ==> (#[trigger] source.batch().requests@[s]).old
                <= i32::MAX,
        empty_from(old(b)@, *c, was as int, 0),
    ensures
        closed_before_are(final(b)@, *c, source.batch(), block as int),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let n = source.request_count();
    let ghost batch = source.batch();
    let mut s: usize = 0;
    proof {
        lemma_only_same(b@, *c);
    }
    while s < n
        invariant
            source.wf() && batch == source.batch() && n == batch.requests@.len() && s <= n <= c.n
                && block > 0,
            c.wf(b@.len() as int) && !(c.kind is U8) && b@.len() == old(b)@.len() && only(
                old(b)@,
                b@,
                *c,
            ),
            forall|s: int| 0 <= s < n ==> (#[trigger] batch.requests@[s]).old <= i32::MAX,
            forall|k: int|
                0 <= k < s ==> #[trigger] word_of(b@, *c, k) == rows_before(
                    batch.requests@[k].old as int,
                    0,
                    block as int,
                ),
            forall|k: int|
                s <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - s,
    {
        let ghost mid = b@;
        let (before, _count) = source.steps(s);
        assert(batch.requests@[s as int].old <= i32::MAX);
        proof {
            lemma_div_is_ordered_by_denominator(before as int, 1, block as int);
            lemma_div_basics(before as int);
        }
        put(b, c, s, (before / block as usize) as i64);
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
        }
        s += 1;
    }
    let ghost mid = b@;
    fill(b, c, n, was, 0);
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        reveal(empty_from);
        reveal(only);
    }
}

/// The first page that each batched request lists, and 0 after the last one.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn firsts_are(
    b: Seq<u8>,
    c: Column,
    u: BatchPages,
    batch: Batch,
) -> bool {
    forall|s: int|
        0 <= s < c.n ==> #[trigger] word_of(b, c, s) == if s < batch.requests@.len() {
            u.first_of(s)
        } else {
            0
        }
}

/// **The first pages** of a store whose old pages leave. The last record had `was` batched
/// requests.
pub(super) fn write_firsts<R: BatchSource>(
    b: &mut [u8],
    c: &Column,
    e: usize,
    source: &R,
    was: usize,
)
    requires
        source.wf() && e < source.stores() && c.wf(old(b)@.len() as int) && !(c.kind is U8)
            && source.batch().requests@.len() <= c.n && was <= c.n,
        forall|s: int|
            0 <= s < source.batch().requests@.len() ==> #[trigger] source.pages(e as int).first_of(
                s,
            ) <= i32::MAX,
        empty_from(old(b)@, *c, was as int, 0),
    ensures
        firsts_are(final(b)@, *c, source.pages(e as int), source.batch()),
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
            forall|s: int| 0 <= s < n ==> #[trigger] u.first_of(s) <= i32::MAX,
            forall|k: int| 0 <= k < s ==> #[trigger] word_of(b@, *c, k) == u.first_of(k),
            forall|k: int|
                s <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - s,
    {
        let ghost mid = b@;
        let first = source.first_page(e, s);
        assert(u.first_of(s as int) <= i32::MAX);
        put(b, c, s, first as i64);
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
        }
        s += 1;
    }
    let ghost mid = b@;
    fill(b, c, n, was, 0);
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        reveal(empty_from);
    }
}

/// The cells of the first `n` new tokens of batched request `s` stand in the column, from the word
/// of its first new token on.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
pub open spec fn request_cells_written(
    b: Seq<u8>,
    c: Column,
    u: BatchPages,
    batch: Batch,
    s: int,
    cells: int,
    n: int,
) -> bool {
    forall|i: int|
        0 <= i < n ==> word_of(b, c, tokens_before(batch, s) + i)
            == #[trigger] cached_position_of_step(u, s, batch.requests@[s], cells, i)
}

/// The page of new token `i` of batched request `s` holds cells whose numbers fit the column's
/// words.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn step_room(
    u: BatchPages,
    batch: Batch,
    s: int,
    cells: int,
    kind: WordKindData,
    i: int,
) -> bool {
    let unit = u.page_at(s, (batch.requests@[s].old + i) / cells);
    unit * cells + cells <= i64::MAX && fits(kind, unit * cells + cells)
}

/// There is room for batched request `s`: its new tokens lie in the pages that it lists, and the
/// numbers of their cells fit the column's words. Nothing is asked of its other pages.
#[verifier::opaque]
pub open spec fn request_room(
    u: BatchPages,
    batch: Batch,
    s: int,
    cells: int,
    kind: WordKindData,
) -> bool {
    &&& s < u.units@.len() && cells * u.first_of(s) <= batch.requests@[s].old
    &&& batch.requests@[s].old + batch.requests@[s].count <= cells * (u.first_of(s)
        + u.units@[s].len())
    &&& forall|i: int|
        0 <= i < batch.requests@[s].count ==> #[trigger] step_room(u, batch, s, cells, kind, i)
}

/// New token `i` lies `c0 + (i - done)` cells into listed page `p`, where `at` is `(p, c0, done)`.
proof fn lemma_cell(u: BatchPages, batch: Batch, s: int, cells: int, at: (int, int, int), i: int)
    requires
        cells > 0,
        (u.first_of(s) + at.0) * cells + at.1 == batch.requests@[s].old + at.2,
        0 <= at.1 + (i - at.2) < cells,
    ensures
        cached_position_of_step(u, s, batch.requests@[s], cells, i) == u.units@[s][at.0] * cells
            + at.1 + (i - at.2),
{
    let (page, cell) = (u.first_of(s) + at.0, at.1 + (i - at.2));
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        batch.requests@[s].old + i,
        cells,
        page,
        cell,
    );
}

/// The next token lies in a page that the batched request lists, and the numbers of that page's
/// cells fit the column's words.
proof fn lemma_page(
    u: BatchPages,
    batch: Batch,
    s: int,
    cells: int,
    kind: WordKindData,
    at: (int, int, int),
)
    requires
        cells > 0 && 0 <= at.0 && 0 <= at.1 < cells,
        request_room(u, batch, s, cells, kind),
        (u.first_of(s) + at.0) * cells + at.1 == batch.requests@[s].old + at.2,
        0 <= at.2 < batch.requests@[s].count,
    ensures
        at.0 < u.units@[s].len(),
        0 <= u.units@[s][at.0] * cells && u.units@[s][at.0] * cells + cells <= i64::MAX && fits(
            kind,
            u.units@[s][at.0] * cells + cells,
        ),
        (u.first_of(s) + at.0 + 1) * cells == (u.first_of(s) + at.0) * cells + cells,
{
    reveal(request_room);
    let first = u.first_of(s);
    coral_math::index::lemma_page_place(first, at.0, at.1, cells, u.units@[s].len() as int);
    let unit = u.units@[s][at.0] as int;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        batch.requests@[s].old + at.2,
        cells,
        first + at.0,
        at.1,
    );
    assert(step_room(u, batch, s, cells, kind, at.2));
    vstd::arithmetic::mul::lemma_mul_nonnegative(unit, cells);
}

/// The cells of `here` more tokens, all in one page.
proof fn lemma_cells_next(
    mid: Seq<u8>,
    new: Seq<u8>,
    c: Column,
    x: (BatchPages, Batch, int, int),
    at: (int, int, int),
    here: int,
    first: int,
)
    requires
        ({
            let (u, batch, s, cells) = x;
            let from = tokens_before(batch, s) + at.2;
            &&& cells > 0 && 0 <= at.1 && at.1 + here <= cells && 0 <= at.2 && 0 <= tokens_before(
                batch,
                s,
            )
            &&& (u.first_of(s) + at.0) * cells + at.1 == batch.requests@[s].old + at.2
            &&& first == u.units@[s][at.0] * cells + at.1 && from + here <= c.n
            &&& request_cells_written(mid, c, u, batch, s, cells, at.2)
            &&& run_put(mid, new, c, from, from + here, |i: int| first + i)
        }),
    ensures
        request_cells_written(new, c, x.0, x.1, x.2, x.3, at.2 + here),
{
    reveal(run_put);
    reveal(request_cells_written);
    let (u, batch, s, cells) = x;
    let start = tokens_before(batch, s);
    assert forall|i: int| 0 <= i < at.2 + here implies word_of(new, c, start + i)
        == #[trigger] cached_position_of_step(u, s, batch.requests@[s], cells, i) by {
        if i < at.2 {
            assert(word_of(new, c, start + i) == word_of(mid, c, start + i));
        } else {
            lemma_cell(u, batch, s, cells, at, i);
            assert(word_of(new, c, start + i) == first + (start + i - (start + at.2)));
        }
    }
}

/// The run of cells from cell `cell` of page `unit` on, for at most `left` tokens: how many cells,
/// and the number of the first.
#[inline(always)]
fn next_run(unit: u32, cell: u32, cells: u32, left: usize, kind: WordKindData) -> (r: (usize, i64))
    requires
        cell < cells && left > 0,
        kind == WordKindData::I32 || kind == WordKindData::I64,
        0 <= unit * cells && unit * cells + cells <= i64::MAX && fits(kind, unit * cells + cells),
    ensures
        0 < r.0 <= left && cell + r.0 <= cells && (r.0 < left ==> cell + r.0 == cells),
        r.1 == unit * cells + cell && r.1 >= 0,
        fits(kind, r.1 as int) && r.1 + r.0 <= i64::MAX && fits(kind, r.1 + r.0),
{
    let room = (cells - cell) as usize;
    (
        if room < left {
            room
        } else {
            left
        },
        unit as i64 * cells as i64 + cell as i64,
    )
}

/// **The cells of batched request `s`**, page by page. Within a page their numbers rise by one.
fn write_request_cells<R: BatchSource>(
    b: &mut [u8],
    c: &Column,
    e: usize,
    source: &R,
    s: usize,
    cells: u32,
    at: usize,
) -> (count: usize)
    requires
        source.wf() && e < source.stores() && s < source.batch().requests@.len() && cells > 0,
        c.wf(old(b)@.len() as int) && at == tokens_before(source.batch(), s as int) && at
            + source.batch().requests@[s as int].count <= c.n,
        request_room(source.pages(e as int), source.batch(), s as int, cells as int, c.kind),
        c.kind == WordKindData::I32 || c.kind == WordKindData::I64,
    ensures
        count == source.batch().requests@[s as int].count,
        request_cells_written(
            final(b)@,
            *c,
            source.pages(e as int),
            source.batch(),
            s as int,
            cells as int,
            count as int,
        ),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
        forall|k: int|
            0 <= k < c.n && !(at <= k < at + count) ==> #[trigger] word_of(final(b)@, *c, k)
                == word_of(old(b)@, *c, k),
{
    let ghost (u, batch, size) = (source.pages(e as int), source.batch(), cells as int);
    proof {
        lemma_only_same(b@, *c);
        assert(cells * u.first_of(s as int) <= batch.requests@[s as int].old && s < u.units@.len())
            by {
            reveal(request_room);
        }
        assert(request_cells_written(b@, *c, u, batch, s as int, size, 0)) by {
            reveal(request_cells_written);
        }
    }
    let count = source.steps(s).1;
    let units = source.units(e, s);
    let (mut p, mut cell) = source.place(e, s, cells);
    let mut done: usize = 0;
    while done < count
        invariant
            u == source.pages(e as int) && batch == source.batch() && size == cells && cells > 0,
            c.kind == WordKindData::I32 || c.kind == WordKindData::I64,
            count == batch.requests@[s as int].count && done <= count && at + count <= c.n && at
                == tokens_before(batch, s as int),
            units@ == u.units@[s as int] && cell < cells,
            done < count ==> (u.first_of(s as int) + p) * size + cell
                == batch.requests@[s as int].old + done,
            request_room(u, batch, s as int, size, c.kind),
            c.wf(b@.len() as int) && b@.len() == old(b)@.len() && only(old(b)@, b@, *c),
            request_cells_written(b@, *c, u, batch, s as int, size, done as int),
            forall|k: int|
                0 <= k < c.n && !(at <= k < at + done) ==> #[trigger] word_of(b@, *c, k) == word_of(
                    old(b)@,
                    *c,
                    k,
                ),
        decreases count - done,
    {
        let ghost (mid, now, was) = (b@, (p as int, cell as int, done as int), old(b)@);
        proof {
            lemma_page(u, batch, s as int, size, c.kind, now);
        }
        let (here, first) = next_run(units[p], cell, cells, count - done, c.kind);
        rise(b, c, at + done, here, first);
        proof {
            lemma_cells_next(
                mid,
                b@,
                *c,
                (u, batch, s as int, size),
                now,
                here as int,
                first as int,
            );
            reveal(run_put);
            lemma_only_next(was, mid, b@, *c);
        }
        done += here;
        if done < count {
            p += 1;
            cell = 0;
        }
    }
    count
}

/// The cells of each batched request, and -1 after the last token.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn slots_are(
    b: Seq<u8>,
    c: Column,
    u: BatchPages,
    batch: Batch,
    cells: int,
) -> bool {
    let n = batch.requests@.len() as int;
    &&& forall|s: int|
        0 <= s < n ==> #[trigger] request_cells_written(
            b,
            c,
            u,
            batch,
            s,
            cells,
            batch.requests@[s].count as int,
        )
    &&& empty_from(b, c, tokens_before(batch, n), -1)
}

/// The batched requests before `s` keep their cells when only words from the start of `s` on are
/// written.
pub(super) proof fn lemma_cells_stay(
    old: Seq<u8>,
    new: Seq<u8>,
    c: Column,
    u: BatchPages,
    batch: Batch,
    s: int,
    cells: int,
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
            0 <= r < s ==> #[trigger] request_cells_written(
                old,
                c,
                u,
                batch,
                r,
                cells,
                batch.requests@[r].count as int,
            ),
    ensures
        forall|r: int|
            0 <= r < s ==> #[trigger] request_cells_written(
                new,
                c,
                u,
                batch,
                r,
                cells,
                batch.requests@[r].count as int,
            ),
{
    assert forall|r: int| 0 <= r < s implies #[trigger] request_cells_written(
        new,
        c,
        u,
        batch,
        r,
        cells,
        batch.requests@[r].count as int,
    ) by {
        assert(request_cells_written(old, c, u, batch, r, cells, batch.requests@[r].count as int));
        reveal(request_cells_written);
        lemma_next_tokens(batch, r);
        lemma_starts_rise(batch, 0, r);
        lemma_starts_rise(batch, r + 1, s);
        assert forall|i: int| 0 <= i < batch.requests@[r].count implies word_of(
            new,
            c,
            tokens_before(batch, r) + i,
        ) == #[trigger] cached_position_of_step(u, r, batch.requests@[r], cells, i) by {
            assert(word_of(new, c, tokens_before(batch, r) + i) == word_of(
                old,
                c,
                tokens_before(batch, r) + i,
            ));
        }
    }
}

/// **The cells of all batched requests.** The last record had `was` tokens.
pub(super) fn write_slots<R: BatchSource>(
    b: &mut [u8],
    c: &Column,
    e: usize,
    source: &R,
    cells: u32,
    was: usize,
)
    requires
        source.wf() && e < source.stores() && cells > 0 && was <= c.n && c.wf(old(b)@.len() as int),
        tokens_before(source.batch(), source.batch().requests@.len() as int) <= c.n,
        forall|s: int|
            0 <= s < source.batch().requests@.len() ==> #[trigger] request_room(
                source.pages(e as int),
                source.batch(),
                s,
                cells as int,
                c.kind,
            ),
        c.kind == WordKindData::I32 || c.kind == WordKindData::I64,
        empty_from(old(b)@, *c, was as int, -1),
    ensures
        slots_are(final(b)@, *c, source.pages(e as int), source.batch(), cells as int),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let n = source.request_count();
    let ghost (u, batch) = (source.pages(e as int), source.batch());
    let mut at: usize = 0;
    let mut s: usize = 0;
    proof {
        lemma_only_same(b@, *c);
        lemma_starts_rise(batch, 0, n as int);
    }
    while s < n
        invariant
            source.wf() && e < source.stores() && cells > 0 && u == source.pages(e as int) && batch
                == source.batch(),
            n == batch.requests@.len() && s <= n && at == tokens_before(batch, s as int)
                && tokens_before(batch, n as int) <= c.n,
            forall|s: int|
                0 <= s < n ==> #[trigger] request_room(u, batch, s, cells as int, c.kind),
            c.kind == WordKindData::I32 || c.kind == WordKindData::I64,
            c.wf(b@.len() as int) && b@.len() == old(b)@.len() && only(old(b)@, b@, *c),
            forall|r: int|
                0 <= r < s ==> #[trigger] request_cells_written(
                    b@,
                    *c,
                    u,
                    batch,
                    r,
                    cells as int,
                    batch.requests@[r].count as int,
                ),
            forall|k: int|
                at <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - s,
    {
        let ghost mid = b@;
        proof {
            lemma_next_tokens(batch, s as int);
            lemma_starts_rise(batch, s + 1, n as int);
            assert(request_room(u, batch, s as int, cells as int, c.kind));
        }
        let count = write_request_cells(b, c, e, source, s, cells, at);
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
            lemma_cells_stay(mid, b@, *c, u, batch, s as int, cells as int);
        }
        at += count;
        s += 1;
    }
    let ghost mid = b@;
    fill(b, c, at, was, -1);
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        lemma_cells_stay(mid, b@, *c, u, batch, n as int, cells as int);
        reveal(empty_from);
        reveal(only);
    }
}

} // verus!
