//! **The lists of blocks that a plan's kernels read, table by table** (`write_list`): where the
//! blocks of each run begin, which run a block belongs to, and which of its run's blocks it is. The
//! lists are cut from the tokens of all batched requests, so each record writes every place of a
//! table anew, and nothing of the last record is left in it.
use super::rows::{check_word_fits, BatchSource};
use super::super::record_write_runs::{ListWord, RunList, RunTable};
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{lemma_next_tokens, tokens_before},
    written::{
        block_lists::{
            begin, blocks_for, position_in_run, lemma_begin_next, lemma_begin_rises, past_word,
            tokens_of_run, table_there, run_table_words_right,
        },
        cells::lemma_starts_rise,
    },
};
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{lemma_only_next, lemma_only_same, only, word_of},
    table::run_put,
    word::fits,
};
use coral_plan_input_tables::column::{fill, put, Column};
use coral_plan_input_tables::table::rise;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a table says
/// The word at place `k`, for a block of run `r`.
// verus-lint: allow(no-new-open-spec): a choice between two numbers
pub open spec fn block_word(t: RunTable, batch: Batch, block: int, r: int, k: int) -> int {
    if t.word is Run {
        r
    } else {
        k - begin(batch, block, r)
    }
}

/// The runs before run `n` have their words.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
pub open spec fn runs_to(
    b: Seq<u8>,
    c: Column,
    t: RunTable,
    block: int,
    batch: Batch,
    n: int,
) -> bool {
    &&& t.word is Begins ==> forall|r: int|
        0 <= r < n ==> #[trigger] word_of(b, c, r) == begin(batch, block, r)
    &&& !(t.word is Begins) ==> forall|r: int, k: int|
        0 <= r < n && #[trigger] position_in_run(batch, block, r, k) ==> #[trigger] word_of(b, c, k)
            == block_word(t, batch, block, r, k)
}

/// After the runs, a table of begins holds the number of blocks, and any other table holds the word
/// that the plan gives for such a place.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
pub open spec fn words_after_runs_are(
    b: Seq<u8>,
    c: Column,
    t: RunTable,
    l: RunList,
    batch: Batch,
) -> bool {
    let total = begin(batch, l.block as int, l.runs as int);
    &&& t.word is Begins ==> forall|k: int|
        l.runs <= k < c.n ==> #[trigger] word_of(b, c, k) == total
    &&& !(t.word is Begins) ==> forall|k: int|
        total <= k < c.n ==> #[trigger] word_of(b, c, k) == past_word(t, l.block as int, batch)
}

/// **Table `t` holds the right words for `batch`**, cut as list `l` says.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which the writer fills; two opaque parts, named
pub(super) open(super) spec fn list_is(
    b: Seq<u8>,
    c: Column,
    t: RunTable,
    l: RunList,
    batch: Batch,
) -> bool {
    runs_to(b, c, t, l.block as int, batch, l.runs as int) && words_after_runs_are(
        b,
        c,
        t,
        l,
        batch,
    )
}

/// The table has a place for each block or each begin, and its words can hold their numbers.
#[verifier::opaque]
pub open spec fn list_room(c: Column, t: RunTable, l: RunList, batch: Batch) -> bool {
    &&& c.n == t.n && c.kind == t.kind && 0 < l.block <= u32::MAX && begin(
        batch,
        l.block as int,
        l.runs as int,
    ) <= l.places
    &&& if t.word is Begins {
        l.runs < t.n
    } else {
        l.places <= t.n
    }
    &&& fits(t.kind, 0) && fits(t.kind, l.places as int) && fits(t.kind, l.runs as int) && fits(
        t.kind,
        t.past as int,
    )
    &&& t.plus matches Some(x) ==> x <= l.runs && fits(t.kind, t.past + l.places) && t.past
        + l.places <= i64::MAX
}

/// The table still says the same if none of its words changed.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) proof fn lemma_list_stays(
    old: Seq<u8>,
    new: Seq<u8>,
    c: Column,
    t: RunTable,
    l: RunList,
    batch: Batch,
)
    requires
        list_is(old, c, t, l, batch) && list_room(c, t, l, batch),
        forall|k: int| 0 <= k < c.n ==> #[trigger] word_of(new, c, k) == word_of(old, c, k),
    ensures
        list_is(new, c, t, l, batch),
{
    reveal(runs_to);
    reveal(words_after_runs_are);
    reveal(list_room);
    let block = l.block as int;
    assert forall|r: int, k: int|
        0 <= r < l.runs && #[trigger] position_in_run(batch, block, r, k) implies 0 <= k < begin(
        batch,
        block,
        l.runs as int,
    ) by {
        lemma_begin_rises(batch, block, 0, r);
        lemma_begin_rises(batch, block, r + 1, l.runs as int);
        reveal_with_fuel(begin, 2);
    }
    lemma_begin_rises(batch, block, 0, l.runs as int);
    reveal_with_fuel(begin, 2);
}

// ---------------------------------------------------------------- How it is written
/// A run after the last batched request has no block.
proof fn lemma_idle_runs(batch: Batch, block: int, a: int, b: int)
    requires
        0 <= a <= b && a >= batch.requests@.len() && 0 < block,
    ensures
        begin(batch, block, b) == begin(batch, block, a),
    decreases b - a,
{
    if a < b {
        lemma_idle_runs(batch, block, a, b - 1);
        lemma_begin_next(batch, block, b - 1);
        reveal(blocks_for);
        vstd::arithmetic::div_mod::lemma_basic_div(block - 1, block);
    }
}

/// How many blocks a run of `rows` tokens has.
#[allow(clippy::manual_div_ceil, reason = "Verus has no specification for div_ceil")]
fn blocks_needed(requests: usize, block: u64) -> (n: usize)
    requires
        requests <= i32::MAX && 0 < block <= u32::MAX,
    ensures
        n == blocks_for(requests as int, block as int),
{
    proof {
        reveal(blocks_for);
        coral_math::index::lemma_rounded_up(requests as int, block as int);
        vstd::arithmetic::div_mod::lemma_div_is_ordered_by_denominator(
            requests + block - 1,
            1,
            block as int,
        );
    }
    ((requests as u64 + block - 1) / block) as usize
}

/// A batched request has no more new tokens than the record.
proof fn lemma_steps_in(batch: Batch, r: int)
    requires
        0 <= r < batch.requests@.len(),
    ensures
        tokens_of_run(batch, r) == batch.requests@[r].count <= tokens_before(
            batch,
            batch.requests@.len() as int,
        ),
{
    lemma_next_tokens(batch, r);
    lemma_starts_rise(batch, 0, r);
    lemma_starts_rise(batch, r + 1, batch.requests@.len() as int);
}

/// The places of run `r` in the table: that of its begin, or those of its blocks.
// verus-lint: allow(no-new-open-spec): a choice between two ranges
pub open spec fn places_of_run(t: RunTable, batch: Batch, block: int, r: int) -> (int, int) {
    if t.word is Begins {
        (r, r + 1)
    } else {
        (begin(batch, block, r), begin(batch, block, r + 1))
    }
}

/// Once the words of run `r` are written too, the runs before `r + 1` have their words.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
proof fn lemma_run_more(
    old: Seq<u8>,
    new: Seq<u8>,
    c: Column,
    t: RunTable,
    block: int,
    batch: Batch,
    r: int,
)
    requires
        runs_to(old, c, t, block, batch, r) && 0 <= r && 0 < block,
        ({
            let (from, to) = places_of_run(t, batch, block, r);
            &&& to <= c.n && forall|k: int|
                0 <= k < c.n && !(from <= k < to) ==> #[trigger] word_of(new, c, k) == word_of(
                    old,
                    c,
                    k,
                )
            &&& forall|k: int|
                from <= k < to ==> #[trigger] word_of(new, c, k) == if t.word is Begins {
                    begin(batch, block, r)
                } else {
                    block_word(t, batch, block, r, k)
                }
        }),
    ensures
        runs_to(new, c, t, block, batch, r + 1),
{
    reveal(runs_to);
    if !(t.word is Begins) {
        assert forall|q: int, k: int|
            0 <= q < r + 1 && #[trigger] position_in_run(
                batch,
                block,
                q,
                k,
            ) implies #[trigger] word_of(new, c, k) == block_word(t, batch, block, q, k) by {
            lemma_begin_rises(batch, block, 0, q);
            reveal_with_fuel(begin, 2);
            if q < r {
                lemma_begin_rises(batch, block, q + 1, r);
                lemma_begin_next(batch, block, r);
                assert(word_of(old, c, k) == block_word(t, batch, block, q, k));
            }
        }
    }
}

/// The words of run `r`, whose blocks are `k .. k + m`.
fn write_run(
    b: &mut [u8],
    c: &Column,
    t: &RunTable,
    l: &RunList,
    at: (usize, usize, usize),
    Ghost(batch): Ghost<Batch>,
)
    requires
        c.wf(old(b)@.len() as int) && list_room(*c, *t, *l, batch),
        at.0 < l.runs && at.1 == begin(batch, l.block as int, at.0 as int) && at.1 + at.2 == begin(
            batch,
            l.block as int,
            at.0 + 1,
        ),
        runs_to(old(b)@, *c, *t, l.block as int, batch, at.0 as int),
    ensures
        runs_to(final(b)@, *c, *t, l.block as int, batch, at.0 + 1),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let (r, k, m) = at;
    let ghost (was, block) = (b@, l.block as int);
    proof {
        reveal(list_room);
        lemma_begin_rises(batch, block, r + 1, l.runs as int);
        lemma_begin_rises(batch, block, 0, r as int);
        reveal_with_fuel(begin, 2);
    }
    match t.word {
        ListWord::Begins => put(b, c, r, k as i64),
        ListWord::Run => fill(b, c, k, k + m, r as i64),
        ListWord::Block => {
            rise(b, c, k, m, 0);
            proof {
                reveal(run_put);
            }
        },
    }
    proof {
        lemma_run_more(was, b@, *c, *t, block, batch, r as int);
    }
}

/// **Writes the table for the batched requests' tokens.**
pub(super) fn write_list<R: BatchSource>(
    b: &mut [u8],
    c: &Column,
    t: &RunTable,
    l: &RunList,
    source: &R,
)
    requires
        source.wf() && c.wf(old(b)@.len() as int) && list_room(*c, *t, *l, source.batch()),
        tokens_before(source.batch(), source.batch().requests@.len() as int) <= i32::MAX,
    ensures
        list_is(final(b)@, *c, *t, *l, source.batch()),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let (n, runs) = (source.request_count(), l.runs as usize);
    let live = if n < runs {
        n
    } else {
        runs
    };
    let ghost (batch, block) = (source.batch(), l.block as int);
    let (mut r, mut k, mut plus): (usize, usize, usize) = (0, 0, 0);
    proof {
        reveal(list_room);
        lemma_only_same(b@, *c);
        assert(runs_to(b@, *c, *t, block, batch, 0)) by {
            reveal(runs_to);
        }
        reveal_with_fuel(begin, 2);
    }
    while r < live
        invariant
            source.wf() && batch == source.batch() && block == l.block && live
                <= batch.requests@.len() && live <= l.runs && r <= live,
            c.wf(b@.len() as int) && b@.len() == old(b)@.len() && only(old(b)@, b@, *c)
                && list_room(*c, *t, *l, batch),
            0 < l.block <= u32::MAX && begin(batch, block, l.runs as int) <= l.places,
            tokens_before(batch, batch.requests@.len() as int) <= i32::MAX,
            k == begin(batch, block, r as int) && runs_to(b@, *c, *t, block, batch, r as int),
            t.plus matches Some(x) ==> x < r ==> plus == begin(batch, block, x as int),
        decreases live - r,
    {
        let ghost mid = b@;
        proof {
            lemma_steps_in(batch, r as int);
            lemma_begin_next(batch, block, r as int);
            lemma_begin_rises(batch, block, r + 1, l.runs as int);
        }
        let m = blocks_needed(source.steps(r).1, l.block);
        if let Some(x) = t.plus {
            if x as usize == r {
                plus = k;
            }
        }
        write_run(b, c, t, l, (r, k, m), Ghost(batch));
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
        }
        k += m;
        r += 1;
    }
    let ghost mid = b@;
    proof {
        if live < runs {
            lemma_idle_runs(batch, block, live as int, runs as int);
        }
    }
    let rest_word = match t.plus {
        Some(x) => {
            proof {
                if live <= x {
                    if live < runs {
                        lemma_idle_runs(batch, block, live as int, x as int);
                    }
                } else {
                    lemma_begin_rises(batch, block, x as int, runs as int);
                    lemma_begin_rises(batch, block, 0, x as int);
                }
            }
            t.past + (if x as usize >= live {
                k
            } else {
                plus
            }) as i64
        },
        None => t.past,
    };
    match t.word {
        ListWord::Begins => fill(b, c, live, c.n, k as i64),
        _ => fill(b, c, k, c.n, rest_word),
    }
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        lemma_written(mid, b@, *c, *t, *l, batch, live as int);
    }
}

/// The runs in use have their words, and the words after them are right too, so the table is
/// written.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
proof fn lemma_written(
    old: Seq<u8>,
    new: Seq<u8>,
    c: Column,
    t: RunTable,
    l: RunList,
    batch: Batch,
    live: int,
)
    requires
        0 <= live <= l.runs && (live == l.runs || live == batch.requests@.len()) && list_room(
            c,
            t,
            l,
            batch,
        ),
        runs_to(old, c, t, l.block as int, batch, live),
        ({
            let total = begin(batch, l.block as int, l.runs as int);
            let (from, v) = if t.word is Begins {
                (live, total)
            } else {
                (total, past_word(t, l.block as int, batch))
            };
            &&& forall|k: int| from <= k < c.n ==> #[trigger] word_of(new, c, k) == v
            &&& forall|k: int|
                0 <= k < from && k < c.n ==> #[trigger] word_of(new, c, k) == word_of(old, c, k)
        }),
    ensures
        list_is(new, c, t, l, batch),
{
    reveal(runs_to);
    reveal(words_after_runs_are);
    reveal(list_room);
    let (block, runs) = (l.block as int, l.runs as int);
    if t.word is Begins {
        assert forall|r: int| 0 <= r < runs implies #[trigger] word_of(new, c, r) == begin(
            batch,
            block,
            r,
        ) by {
            if r >= live {
                lemma_idle_runs(batch, block, live, r);
                lemma_idle_runs(batch, block, live, runs);
            }
        }
    } else {
        assert forall|r: int, k: int|
            0 <= r < runs && #[trigger] position_in_run(
                batch,
                block,
                r,
                k,
            ) implies #[trigger] word_of(new, c, k) == block_word(t, batch, block, r, k) by {
            if r >= live {
                lemma_idle_runs(batch, block, live, r);
                lemma_idle_runs(batch, block, live, r + 1);
            } else {
                lemma_begin_rises(batch, block, 0, r);
                lemma_begin_rises(batch, block, r + 1, runs);
                reveal_with_fuel(begin, 2);
                assert(word_of(old, c, k) == block_word(t, batch, block, r, k));
            }
        }
    }
}

// ---------------------------------------------------------------- Whether there is room
/// Whether the table has a place for each block of the batched requests' tokens, and words that can
/// hold its numbers.
pub(super) fn list_has_room<R: BatchSource>(
    c: &Column,
    t: &RunTable,
    l: &RunList,
    source: &R,
) -> (r: bool)
    requires
        source.wf() && tokens_before(source.batch(), source.batch().requests@.len() as int)
            <= i32::MAX,
    ensures
        r ==> list_room(*c, *t, *l, source.batch()),
{
    let places = match t.word {
        ListWord::Begins => (l.runs as u64) < t.n as u64,
        _ => l.places <= t.n,
    };
    if c.n != t.n as usize || !kind_same(&c.kind, &t.kind) || l.block == 0 || l.block
        > u32::MAX as u64 || !places {
        return false;
    }
    if !check_word_fits(t.kind, 0) || !check_word_fits(t.kind, l.places as i64) || !check_word_fits(
        t.kind,
        l.runs as i64,
    ) || !check_word_fits(t.kind, t.past) {
        return false;
    }
    if let Some(x) = t.plus {
        let Some(most) = t.past.checked_add(l.places as i64) else { return false };
        if x > l.runs || !check_word_fits(t.kind, most) {
            return false;
        }
    }
    let (n, runs) = (source.request_count(), l.runs as usize);
    let ghost (batch, block) = (source.batch(), l.block as int);
    let (mut r, mut k): (usize, usize) = (0, 0);
    proof {
        reveal_with_fuel(begin, 2);
    }
    while r < n && r < runs
        invariant
            source.wf() && batch == source.batch() && n == batch.requests@.len() && block == l.block
                && 0 < l.block <= u32::MAX && r <= n && r <= runs,
            tokens_before(batch, batch.requests@.len() as int) <= i32::MAX,
            k == begin(batch, block, r as int) <= l.places,
        decreases n - r,
    {
        proof {
            lemma_steps_in(batch, r as int);
            lemma_begin_next(batch, block, r as int);
        }
        let m = blocks_needed(source.steps(r).1, l.block);
        if m > l.places as usize - k {
            return false;
        }
        k += m;
        r += 1;
    }
    proof {
        if r < runs {
            lemma_idle_runs(batch, block, r as int, runs as int);
        }
        reveal(list_room);
    }
    true
}

/// Whether two kinds of words are the same. A yes is certain.
fn kind_same(a: &WordKindData, b: &WordKindData) -> (r: bool)
    ensures
        r ==> *a == *b,
{
    matches!(
        (a, b),
        (WordKindData::U8, WordKindData::U8) | (WordKindData::U32, WordKindData::U32) | (WordKindData::I32, WordKindData::I32) | (WordKindData::U64, WordKindData::U64) | (
            WordKindData::I64,
            WordKindData::I64,
        )
    )
}

// ---------------------------------------------------------------- That the block's statement is
// met
/// Some run has the block at place `k`.
proof fn lemma_run_of(batch: Batch, block: int, n: int, k: int) -> (r: int)
    requires
        0 <= n && 0 < block && 0 <= k < begin(batch, block, n),
    ensures
        0 <= r < n && position_in_run(batch, block, r, k),
    decreases n,
{
    reveal_with_fuel(begin, 2);
    if n == 0 {
        0
    } else if k >= begin(batch, block, n - 1) {
        n - 1
    } else {
        lemma_run_of(batch, block, n - 1, k)
    }
}

/// Table `t` as a column.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn list_column(t: RunTable) -> Column {
    Column { at: t.at, step: t.step, n: t.n as usize, kind: t.kind }
}

/// Each word of the table fits a signed 64-bit number.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
proof fn lemma_word_small(b: Seq<u8>, t: RunTable, l: RunList, batch: Batch, k: int)
    requires
        list_is(b, list_column(t), t, l, batch) && list_room(list_column(t), t, l, batch) && 0 <= k
            < t.n,
    ensures
        i64::MIN <= word_of(b, list_column(t), k) <= i64::MAX,
{
    reveal(runs_to);
    reveal(words_after_runs_are);
    reveal(list_room);
    let (c, block, runs) = (list_column(t), l.block as int, l.runs as int);
    lemma_begin_rises(batch, block, 0, runs);
    reveal_with_fuel(begin, 2);
    if t.word is Begins {
        if k < runs {
            lemma_begin_rises(batch, block, 0, k);
            lemma_begin_rises(batch, block, k, runs);
            assert(word_of(b, c, k) == begin(batch, block, k));
        }
    } else if k < begin(batch, block, runs) {
        let r = lemma_run_of(batch, block, runs, k);
        assert(word_of(b, c, k) == block_word(t, batch, block, r, k));
        lemma_begin_rises(batch, block, 0, r);
    } else if let Some(x) = t.plus {
        lemma_begin_rises(batch, block, 0, x as int);
        lemma_begin_rises(batch, block, x as int, runs);
    }
}

/// **The words of the table are there, and they are the right ones**, in the form in which the laws
/// of the lists ask for it.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) proof fn lemma_list_words_right(b: Seq<u8>, t: RunTable, l: RunList, batch: Batch) -> (v:
    Seq<i64>)
    requires
        list_is(b, list_column(t), t, l, batch) && list_room(list_column(t), t, l, batch),
        t.step as int % (word_width(t.kind.den()) as int) == 0,
    ensures
        run_table_words_right(t, l, batch, v) && table_there(b, t, v),
{
    let (c, w, step) = (list_column(t), word_width(t.kind.den()) as int, t.step as int);
    let v = Seq::new(t.n as nat, |k: int| word_of(b, c, k) as i64);
    assert forall|k: int| 0 <= k < t.n implies #[trigger] v[k] == word_of(b, c, k) by {
        lemma_word_small(b, t, l, batch, k);
    }
    let (block, runs) = (l.block as int, l.runs as int);
    assert(run_table_words_right(t, l, batch, v)) by {
        reveal(run_table_words_right);
        reveal(runs_to);
        reveal(words_after_runs_are);
        reveal(list_room);
        lemma_begin_rises(batch, block, 0, runs);
        reveal_with_fuel(begin, 2);
        assert forall|r: int, k: int|
            0 <= r < runs && #[trigger] position_in_run(batch, block, r, k) implies 0 <= k < begin(
            batch,
            block,
            runs,
        ) by {
            lemma_begin_rises(batch, block, 0, r);
            lemma_begin_rises(batch, block, r + 1, runs);
        }
    }
    assert(table_there(b, t, v)) by {
        reveal(table_there);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(step, w);
        assert forall|k: int| 0 <= k < t.n implies super::super::written::word_at(
            b,
            t.at as int,
            t.kind,
            k * (step / w),
        ) == #[trigger] v[k] by {
            vstd::arithmetic::mul::lemma_mul_is_associative(k, step / w, w);
            vstd::arithmetic::mul::lemma_mul_is_commutative(step / w, w);
            reveal(word_of);
            reveal(super::super::written::word_at);
        }
    }
    v
}

} // verus!
