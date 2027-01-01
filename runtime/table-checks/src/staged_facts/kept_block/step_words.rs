//! **The columns with a word for each batch token that the batch's own numbers say** (`StepWord`):
//! where a token that reads through a window begins to read, how many blocks are closed at its
//! position, and which entry of a list of rows it is (`entries`). One writer makes them all,
//! `write_step_words`.
use super::entries::{count_entries, EntryList};
#[cfg(verus_keep_ghost)]
use super::entries::{entries_before, entries_of, lemma_entries};
#[cfg(verus_keep_ghost)]
use super::cells::rows_before;
use super::rows::BatchSource;
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{lemma_next_tokens, tokens_before},
    written::{cells::lemma_starts_rise, window_laws::lowest},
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
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

#[allow(
    missing_docs,
    reason = "verus! makes methods for the fields of the cases, without docs"
)]
mod word {
    use vstd::prelude::*;
    verus! {

/// A word of each batch token that the numbers of the batch say.
#[derive(Clone, Copy)]
pub enum StepWord {
    /// The first position that it reads, where a token reads so many up to its own.
    Low(u32),
    /// How many blocks of so many positions are closed at its position. Where it ends a block, its
    /// own is one of them.
    Closed(u32),
    /// The number of the entry that it has in the list of the rows that end a block of so many
    /// positions (`EntryList::Closing`); -1 where it ends none.
    Nth(u32),
    /// Where it stands in the two lists of a step whose rows are taken in groups: rows a group, the
    /// most rows of a small request, and the places of the list of groups. A row of a request with
    /// more has the number of its group (`EntryList::Groups`), and one of a small request the
    /// number of that request among the small ones (`EntryList::Small`), behind the places of the
    /// groups.
    Seat(u32, u32, u32),
    /// The first row of the piece that it stands in, for such groups: rows a group, and the most
    /// rows of a small request. All rows of a small request are one piece.
    Front(u32, u32),
    /// How many of the positions that it reads were there before the record, where a token reads so
    /// many up to its own.
    Had(u32),
}

} // verus!
}
pub use word::StepWord;

verus! {

/// The number of the entry of row `i` of batched request `s` in the list of the rows that end a
/// block, and -1 where it ends none.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn nth_word(block: u32, batch: Batch, s: int, i: int) -> int {
    let (old, k) = (batch.requests@[s].old as int, block as int);
    if (old + i + 1) % k == 0 {
        entries_before(EntryList::Closing(block), batch, s) + (old + i) / k - old / k
    } else {
        -1
    }
}

/// Where the row stands in the two lists of a step whose rows are taken in groups; `of`: the rows
/// of a group, the most rows of a small request, and the places of the groups.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn seat_word(of: (u32, u32, u32), batch: Batch, s: int, i: int) -> int {
    if batch.requests@[s].count <= of.1 {
        of.2 + entries_before(EntryList::Small(of.1), batch, s)
    } else {
        entries_before(EntryList::Groups(of.0, of.1), batch, s) + i / (of.0 as int)
    }
}

/// The first row of the row's group, or of its request if that is a small one.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn front_word(of: (u32, u32), batch: Batch, s: int, i: int) -> int {
    tokens_before(batch, s) + if batch.requests@[s].count <= of.1 {
        0
    } else {
        i / (of.0 as int) * of.0
    }
}

/// The word of new token `i` of batched request `s`.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn step_word(w: StepWord, batch: Batch, s: int, i: int) -> int {
    let old = batch.requests@[s].old as int;
    match w {
        StepWord::Low(back) => lowest(old + i, back as int),
        StepWord::Closed(block) => (old + i + 1) / (block as int),
        StepWord::Nth(block) => nth_word(block, batch, s, i),
        StepWord::Seat(rows, small, groups) => seat_word((rows, small, groups), batch, s, i),
        StepWord::Had(back) => rows_before(old, lowest(old + i, back as int), 1),
        StepWord::Front(rows, small) => front_word((rows, small), batch, s, i),
    }
}

/// The word of a row that no step has.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn no_step_word(w: StepWord) -> int {
    match w {
        StepWord::Low(_) | StepWord::Closed(_) | StepWord::Had(_) => 0,
        StepWord::Nth(_) | StepWord::Seat(_, _, _) | StepWord::Front(_, _) => -1,
    }
}

/// The numbers of such a word are of use, and a column of `kind` can hold it.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn step_word_fits(w: StepWord, kind: WordKindData, tokens: int) -> bool {
    let signed = kind is I32 || kind is I64;
    match w {
        StepWord::Low(_) | StepWord::Had(_) => true,
        StepWord::Closed(block) => block > 0,
        StepWord::Nth(block) => block > 0 && signed,
        StepWord::Front(rows, _) => rows > 0 && signed,
        StepWord::Seat(rows, small, groups) => rows > 0 && small > 0 && signed && groups + tokens
            <= i32::MAX,
    }
}

/// The words of the first `n` new tokens of batched request `s`.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
pub open spec fn request_step_words(
    b: Seq<u8>,
    c: Column,
    batch: Batch,
    w: StepWord,
    s: int,
    n: int,
) -> bool {
    forall|i: int|
        0 <= i < n ==> #[trigger] word_of(b, c, tokens_before(batch, s) + i) == step_word(
            w,
            batch,
            s,
            i,
        )
}

/// **The word of each batch token**, and the empty word after the last one.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn step_words_are(
    b: Seq<u8>,
    c: Column,
    batch: Batch,
    w: StepWord,
) -> bool {
    &&& forall|s: int|
        0 <= s < batch.requests@.len() ==> #[trigger] request_step_words(
            b,
            c,
            batch,
            w,
            s,
            batch.requests@[s].count as int,
        )
    &&& empty_from(b, c, tokens_before(batch, batch.requests@.len() as int), no_step_word(w))
}

/// The batched requests before `s` still have their words if none of these changed.
pub(super) proof fn lemma_step_words_stay(
    old: Seq<u8>,
    new: Seq<u8>,
    c: Column,
    batch: Batch,
    w: StepWord,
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
            0 <= r < s ==> #[trigger] request_step_words(
                old,
                c,
                batch,
                w,
                r,
                batch.requests@[r].count as int,
            ),
    ensures
        forall|r: int|
            0 <= r < s ==> #[trigger] request_step_words(
                new,
                c,
                batch,
                w,
                r,
                batch.requests@[r].count as int,
            ),
{
    assert forall|r: int| 0 <= r < s implies #[trigger] request_step_words(
        new,
        c,
        batch,
        w,
        r,
        batch.requests@[r].count as int,
    ) by {
        assert(request_step_words(old, c, batch, w, r, batch.requests@[r].count as int));
        reveal(request_step_words);
        lemma_next_tokens(batch, r);
        lemma_starts_rise(batch, 0, r);
        lemma_starts_rise(batch, r + 1, s);
    }
}

/// The entries that stand before those of batched request `s`, of the lists that a word goes by; or
/// the rows before its own.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn fronts(w: StepWord, batch: Batch, s: int) -> (int, int) {
    match w {
        StepWord::Low(_) | StepWord::Closed(_) | StepWord::Had(_) => (0, 0),
        StepWord::Nth(block) => (entries_before(EntryList::Closing(block), batch, s), 0),
        StepWord::Front(_, _) => (tokens_before(batch, s), 0),
        StepWord::Seat(rows, small, _) => (
            entries_before(EntryList::Groups(rows, small), batch, s),
            entries_before(EntryList::Small(small), batch, s),
        ),
    }
}

/// What a request with these numbers adds to them.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn front_steps(w: StepWord, old: int, count: int) -> (int, int) {
    match w {
        StepWord::Low(_) | StepWord::Closed(_) | StepWord::Had(_) => (0, 0),
        StepWord::Nth(block) => (entries_of(EntryList::Closing(block), old, count), 0),
        StepWord::Front(_, _) => (count, 0),
        StepWord::Seat(rows, small, _) => (
            entries_of(EntryList::Groups(rows, small), old, count),
            entries_of(EntryList::Small(small), old, count),
        ),
    }
}

/// The entries before the request behind `s`.
proof fn lemma_next_fronts(w: StepWord, batch: Batch, s: int)
    requires
        0 <= s < batch.requests@.len(),
    ensures
        ({
            let (a, r) = (fronts(w, batch, s), batch.requests@[s]);
            let more = front_steps(w, r.old as int, r.count as int);
            fronts(w, batch, s + 1) == (a.0 + more.0, a.1 + more.1)
        }),
{
    lemma_next_tokens(batch, s);
    let r = batch.requests@[s];
    assert forall|l: EntryList| #[trigger]
        entries_before(l, batch, s + 1) == entries_before(l, batch, s) + entries_of(
            l,
            r.old as int,
            r.count as int,
        ) by {}
}

/// The entries before the request behind one that ran `count` steps after `old`. `at`: those before
/// that one.
fn next_fronts(w: StepWord, at: (usize, usize), old: usize, count: usize) -> (r: (usize, usize))
    requires
        at.0 + count <= i32::MAX && at.1 + count <= i32::MAX && old + count <= i32::MAX,
        w matches StepWord::Nth(block) ==> block > 0,
        w matches StepWord::Seat(rows, small, _) ==> rows > 0 && small > 0,
    ensures
        r.0 == at.0 + front_steps(w, old as int, count as int).0,
        r.1 == at.1 + front_steps(w, old as int, count as int).1,
        r.0 <= at.0 + count && r.1 <= at.1 + count,
{
    match w {
        StepWord::Low(_) | StepWord::Closed(_) | StepWord::Had(_) => at,
        StepWord::Nth(block) => (at.0 + count_entries(EntryList::Closing(block), old, count), at.1),
        StepWord::Front(_, _) => (at.0 + count, at.1),
        StepWord::Seat(rows, small, _) => (
            at.0 + count_entries(EntryList::Groups(rows, small), old, count),
            at.1 + count_entries(EntryList::Small(small), old, count),
        ),
    }
}

/// The number of the entry of new token `i` of a request with `old` steps before the record, and
/// `front` entries before its own; -1 where the token ends no block.
#[allow(clippy::manual_is_multiple_of, reason = "Verus reads the remainder")]
fn find_nth(block: u32, front: usize, old: usize, i: usize) -> (v: i64)
    requires
        block > 0 && old + i < i32::MAX && front + i <= i32::MAX,
    ensures
        v == if (old + i + 1) % (block as int) == 0 {
            front + (old + i) / (block as int) - old as int / (block as int)
        } else {
            -1
        },
        -1 <= v <= i32::MAX,
{
    if (old + i + 1) % block as usize != 0 {
        return -1;
    }
    proof {
        let k = block as int;
        lemma_div_is_ordered(old as int, old + i, k);
        lemma_div_nonincreasing(old as int, k);
        lemma_div_pos_is_pos(old as int, k);
        lemma_entries(EntryList::Closing(block), old as int, i as int);
    }
    (front + ((old + i) / block as usize - old / block as usize)) as i64
}

/// How many of the `old` steps before the record new token `i` reads, through a window of `back`.
fn find_had(back: u32, old: usize, i: usize) -> (v: i64)
    requires
        old + i < i32::MAX,
    ensures
        v == rows_before(old as int, lowest(old + i, back as int), 1) && 0 <= v <= i32::MAX,
{
    let next = old + i + 1;
    if next <= back as usize {
        proof {
            lemma_div_basics(old as int);
        }
        old as i64
    } else if next - back as usize <= old {
        proof {
            lemma_div_basics(old - (next - back));
        }
        (old - (next - back as usize)) as i64
    } else {
        0
    }
}

/// The first row of the group of `rows` rows that row `i` of a request stands in.
fn find_front(rows: u32, i: usize) -> (v: usize)
    requires
        rows > 0,
    ensures
        v == i as int / (rows as int) * rows && v <= i,
{
    proof {
        lemma_fundamental_div_mod(i as int, rows as int);
        lemma_mod_bound(i as int, rows as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(rows as int, i as int / (rows as int));
    }
    i / rows as usize * rows as usize
}

/// `step_word`, computed for new token `i` of a request that ran `old` steps before the record and
/// runs `count` in it. `at`: the entries before the request's. It stands in the writer's loop: a
/// call for each row, which asks which word it is, made the block of a window half as long again to
/// write.
#[inline(always)]
fn find_step_word(w: StepWord, at: (usize, usize), of: (usize, usize), i: usize) -> (v: i64)
    requires
        i < of.1 && of.0 + of.1 <= i32::MAX && at.0 + of.1 <= i32::MAX,
        w matches StepWord::Closed(block) ==> block > 0,
        w matches StepWord::Nth(block) ==> block > 0,
        w matches StepWord::Front(rows, _) ==> rows > 0,
        w matches StepWord::Seat(rows, small, groups) ==> rows > 0 && small > 0 && groups + at.1
            <= i32::MAX,
    ensures
        forall|batch: Batch, s: int|
            0 <= s < batch.requests@.len() && batch.requests@[s].old == of.0
                && batch.requests@[s].count == of.1 && #[trigger] fronts(w, batch, s) == (
                at.0 as int,
                at.1 as int,
            ) ==> v == step_word(w, batch, s, i as int),
        (if w is Nth {
            -1int
        } else {
            0
        }) <= v <= i32::MAX,
{
    let (old, count) = of;
    let next = old + i + 1;
    match w {
        StepWord::Low(back) => if next as i64 <= back as i64 {
            0
        } else {
            next as i64 - back as i64
        },
        StepWord::Closed(block) => {
            proof {
                lemma_div_nonincreasing(next as int, block as int);
                lemma_div_pos_is_pos(next as int, block as int);
            }
            (next / block as usize) as i64
        },
        StepWord::Nth(block) => find_nth(block, at.0, old, i),
        StepWord::Had(back) => find_had(back, old, i),
        StepWord::Front(rows, small) => (at.0 + if count <= small as usize {
            0
        } else {
            find_front(rows, i)
        }) as i64,
        StepWord::Seat(rows, small, groups) => if count <= small as usize {
            groups as i64 + at.1 as i64
        } else {
            proof {
                lemma_div_nonincreasing(i as int, rows as int);
                lemma_div_pos_is_pos(i as int, rows as int);
            }
            (at.0 + i / rows as usize) as i64
        },
    }
}

/// **Writes the word of each batch token.** The last record had `was` tokens. It stands where it is
/// called, so that the word of a window has a loop of its own (`write_window_words`).
#[inline(always)]
pub(super) fn write_step_words<R: BatchSource>(
    b: &mut [u8],
    c: &Column,
    source: &R,
    w: StepWord,
    was: usize,
)
    requires
        source.wf() && was <= c.n && c.wf(old(b)@.len() as int) && !(c.kind is U8),
        tokens_before(source.batch(), source.batch().requests@.len() as int) <= c.n,
        forall|s: int|
            0 <= s < source.batch().requests@.len() ==> (#[trigger] source.batch().requests@[s]).old
                + source.batch().requests@[s].count <= i32::MAX,
        tokens_before(source.batch(), source.batch().requests@.len() as int) <= i32::MAX,
        empty_from(old(b)@, *c, was as int, no_step_word(w)),
        step_word_fits(
            w,
            c.kind,
            tokens_before(source.batch(), source.batch().requests@.len() as int),
        ),
    ensures
        step_words_are(final(b)@, *c, source.batch(), w),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let n = source.request_count();
    let ghost batch = source.batch();
    let (mut at, mut s): (usize, usize) = (0, 0);
    let mut front: (usize, usize) = (0, 0);
    proof {
        lemma_only_same(b@, *c);
        lemma_starts_rise(batch, 0, n as int);
    }
    while s < n
        invariant
            step_word_fits(w, c.kind, tokens_before(batch, n as int)),
            fronts(w, batch, s as int) == (front.0 as int, front.1 as int),
            front.0 <= at && front.1 <= at && tokens_before(batch, n as int) <= i32::MAX,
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
                0 <= r < s ==> #[trigger] request_step_words(
                    b@,
                    *c,
                    batch,
                    w,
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
            assert(request_step_words(b@, *c, batch, w, s as int, 0)) by {
                reveal(request_step_words);
            }
        }
        let mut i: usize = 0;
        while i < count
            invariant
                step_word_fits(w, c.kind, tokens_before(batch, n as int)),
                fronts(w, batch, s as int) == (front.0 as int, front.1 as int),
                front.0 <= at && front.1 <= at && at + count <= tokens_before(batch, n as int)
                    <= i32::MAX,
                i <= count && first == batch.requests@[s as int].old && count
                    == batch.requests@[s as int].count && first + count <= i32::MAX,
                0 <= s < batch.requests@.len() && at == tokens_before(batch, s as int) && at + count
                    <= c.n,
                c.wf(b@.len() as int) && !(c.kind is U8) && b@.len() == old(b)@.len() && only(
                    old(b)@,
                    b@,
                    *c,
                ),
                request_step_words(b@, *c, batch, w, s as int, i as int),
                forall|k: int|
                    0 <= k < at ==> #[trigger] word_of(b@, *c, k) == word_of(row0, *c, k),
                forall|k: int|
                    at + i <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
            decreases count - i,
        {
            let ghost mid = b@;
            let word = find_step_word(w, front, (first, count), i);
            put(b, c, at + i, word);
            proof {
                lemma_only_next(old(b)@, mid, b@, *c);
                assert(request_step_words(b@, *c, batch, w, s as int, i + 1)) by {
                    reveal(request_step_words);
                    assert forall|j: int| 0 <= j < i + 1 implies #[trigger] word_of(
                        b@,
                        *c,
                        tokens_before(batch, s as int) + j,
                    ) == step_word(w, batch, s as int, j) by {
                        if j < i {
                            assert(word_of(b@, *c, at + j) == word_of(mid, *c, at + j));
                        }
                    }
                }
            }
            i += 1;
        }
        proof {
            lemma_step_words_stay(row0, b@, *c, batch, w, s as int);
        }
        front = next_fronts(w, front, first, count);
        proof {
            lemma_next_fronts(w, batch, s as int);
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
    assert(empty_from(mid, *c, end as int, no_step_word(w))) by {
        reveal(empty_from);
    }
    let empty = match w {
        StepWord::Low(_) | StepWord::Closed(_) | StepWord::Had(_) => 0,
        StepWord::Nth(_) | StepWord::Seat(_, _, _) | StepWord::Front(_, _) => -1,
    };
    clear(b, c, at, end, empty);
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        lemma_step_words_stay(mid, b@, *c, batch, w, n as int);
    }
}

/// **Writes the first position that each batch token sees through a window**: `write_step_words`,
/// for that word alone. It is a function of its own, so that the compiler gives it a loop that asks
/// nothing of a row: a served model with windows has such a table for each step.
#[inline(never)]
pub(super) fn write_window_words<R: BatchSource>(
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
        tokens_before(source.batch(), source.batch().requests@.len() as int) <= i32::MAX,
        empty_from(old(b)@, *c, was as int, 0),
    ensures
        step_words_are(final(b)@, *c, source.batch(), StepWord::Low(back)),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    write_step_words(b, c, source, StepWord::Low(back), was);
}

} // verus!
