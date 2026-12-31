//! **Writes the lists that split a step's requests between two kernels** (`write_beside`). Each
//! place is written anew in every record, so that nothing of the last one is left in them. They
//! have a few words for each batched request and none for each step.
use super::rows::{check_word_fits, BatchSource};
use super::super::record_states::RequestStateRead;
use super::super::record_write_beside::{SplitListTable, SplitListRole};
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{lemma_next_tokens, tokens_before},
    record_states::{unit_at, state_read_at},
    written::{
        beside::{beside_word, front, lemma_front, pieces_from, short_request},
        cells::lemma_starts_rise,
    },
};
#[cfg(verus_keep_ghost)]
use super::units::{holds, word_of_read, reads_fit, units_fit};
use super::units::{reads_have_room, units_have_room, ReadWord};
use coral_plan_input_tables::column::{put, Column};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{lemma_only_next, lemma_only_same, only, word_of},
    word::fits,
};
use coral_plan_ir::terms::kind_eq;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod,
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

/// Each word of list `t` is what the batch says.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
pub open spec fn beside_is<R: BatchSource>(
    b: Seq<u8>,
    c: Column,
    t: SplitListTable,
    batch: &R,
) -> bool {
    forall|k: int|
        0 <= k < c.n ==> #[trigger] word_of(b, c, k) == beside_word(
            t.word,
            t.keeps as int,
            batch.said(t.store as int),
            batch.batch(),
            k,
        )
}

/// The store has an entry for each batched request, with `keeps` units, and each of its numbers and
/// each start fits a word of the column.
#[verifier::opaque]
pub open spec fn beside_room<R: BatchSource>(c: Column, t: SplitListTable, source: &R) -> bool {
    let (said, batch, n) = (
        source.said(t.store as int),
        source.batch(),
        source.batch().requests@.len() as int,
    );
    &&& c.n == t.n && c.kind == t.kind && 0 < t.keeps < u32::MAX && t.store < source.unit_stores()
    &&& said.reads.len() == n && said.writes.len() == n * t.keeps
    &&& units_fit(said.writes, t.kind) && reads_fit(said.reads, ReadWord::From, t.kind) && holds(
        t.kind,
        tokens_before(batch, n),
    ) && fits(t.kind, 0)
}

/// Whether there is room (`beside_room`).
pub(super) fn beside_has_room<R: BatchSource>(
    c: &Column,
    t: &SplitListTable,
    batch: &R,
    total: usize,
) -> (r: bool)
    requires
        batch.wf() && total == tokens_before(batch.batch(), batch.batch().requests@.len() as int)
            <= i32::MAX,
    ensures
        r ==> beside_room(*c, *t, batch),
{
    if c.n != t.n as usize || !kind_eq(&c.kind, &t.kind) || t.keeps == 0 || t.keeps == u32::MAX
        || t.store >= batch.unit_store_count() {
        return false;
    }
    let (reads, writes) = (batch.reads_of(t.store), batch.units_written_in(t.store));
    let n = batch.request_count();
    let Some(places) = n.checked_mul(t.keeps as usize) else { return false };
    let r = reads.len() == n && writes.len() == places && units_have_room(writes, t.kind)
        && reads_have_room(reads, ReadWord::From, t.kind) && check_word_fits(t.kind, total as i64)
        && check_word_fits(t.kind, 0);
    proof {
        reveal(beside_room);
    }
    r
}

/// Whether batched request `r` is short: it has a state before it and a place for each of its
/// steps.
fn is_short<R: BatchSource>(
    batch: &R,
    reads: &[RequestStateRead],
    t: &SplitListTable,
    r: usize,
) -> (b: bool)
    requires
        batch.wf() && reads@ == batch.said(t.store as int).reads && reads@.len()
            == batch.batch().requests@.len(),
    ensures
        b == short_request(batch.said(t.store as int), batch.batch(), t.keeps as int, r as int),
{
    r < reads.len() && reads[r].has && batch.steps(r).1 <= t.keeps as usize
}

/// The token index where the first piece begins, or the number of all steps if there is none.
fn first_piece<R: BatchSource>(source: &R, reads: &[RequestStateRead], t: &SplitListTable) -> (at:
    usize)
    requires
        source.wf() && reads@ == source.said(t.store as int).reads && reads@.len()
            == source.batch().requests@.len(),
        tokens_before(source.batch(), source.batch().requests@.len() as int) <= i32::MAX,
    ensures
        at == pieces_from(source.said(t.store as int), source.batch(), t.keeps as int),
{
    let ghost (said, batch, keeps) = (source.said(t.store as int), source.batch(), t.keeps as int);
    let n = reads.len();
    let (mut r, mut at): (usize, usize) = (0, 0);
    proof {
        lemma_starts_rise(batch, 0, 0);
    }
    while is_short(source, reads, t, r)
        invariant
            source.wf() && reads@ == source.said(t.store as int).reads && reads@.len()
                == source.batch().requests@.len(),
            said == source.said(t.store as int) && batch == source.batch() && keeps == t.keeps,
            tokens_before(batch, batch.requests@.len() as int) <= i32::MAX,
            n == batch.requests@.len() && r <= n && at == tokens_before(batch, r as int) && front(
                said,
                batch,
                keeps,
                r as int,
            ) == front(said, batch, keeps, 0),
        decreases batch.requests@.len() - r,
    {
        proof {
            lemma_next_tokens(batch, r as int);
            lemma_starts_rise(batch, r + 1, batch.requests@.len() as int);
        }
        at += source.steps(r).1;
        r += 1;
    }
    at
}

/// The unit in place `j` of batched request `r`.
fn unit_in_place_of_request(
    writes: &[usize],
    keeps: usize,
    r: usize,
    j: usize,
    Ghost(n): Ghost<int>,
) -> (v: usize)
    requires
        r < n && j < keeps && writes@.len() == n * keeps,
    ensures
        v == unit_at(writes@, r * keeps + j),
{
    let places = writes.len();
    proof {
        lemma_mul_inequality(r + 1, n, keeps as int);
        lemma_mul_is_distributive_add_other_way(keeps as int, r as int, 1);
        lemma_mul_basics(keeps as int);
        lemma_mul_nonnegative(r as int, keeps as int);
        assert(r * keeps + j < places);
    }
    writes[r * keeps + j]
}

/// **Word `k` of the list.** `at`: the token index where the first piece begins, and the one where
/// batched request `k` begins.
fn compute_split_word<R: BatchSource>(
    batch: &R,
    t: &SplitListTable,
    k: usize,
    at: (usize, usize),
) -> (v: usize)
    requires
        batch.wf() && beside_room(
            Column { at: 0, step: 0, n: t.n as usize, kind: t.kind },
            *t,
            batch,
        ) && k < t.n,
        at.0 == pieces_from(batch.said(t.store as int), batch.batch(), t.keeps as int) && at.1
            == tokens_before(batch.batch(), k as int),
    ensures
        v == beside_word(
            t.word,
            t.keeps as int,
            batch.said(t.store as int),
            batch.batch(),
            k as int,
        ),
{
    proof {
        reveal(beside_room);
    }
    let (reads, writes, n, keeps) = (
        batch.reads_of(t.store),
        batch.units_written_in(t.store),
        batch.request_count(),
        t.keeps as usize,
    );
    match t.word {
        SplitListRole::LastUnits => if k >= n || batch.steps(k).1 == 0 {
            0
        } else if is_short(batch, reads, t, k) {
            unit_in_place_of_request(writes, keeps, k, batch.steps(k).1 - 1, Ghost(n as int))
        } else {
            unit_in_place_of_request(writes, keeps, k, keeps - 1, Ghost(n as int))
        },
        SplitListRole::WordTo => {
            let (r, j) = (k / keeps, k % keeps);
            proof {
                lemma_fundamental_div_mod(k as int, keeps as int);
                lemma_mul_is_commutative(keeps as int, r as int);
            }
            if is_short(batch, reads, t, r) {
                unit_in_place_of_request(writes, keeps, r, j, Ghost(n as int))
            } else {
                0
            }
        },
        SplitListRole::RunUnits => if k >= n || is_short(batch, reads, t, k) {
            0
        } else {
            unit_in_place_of_request(writes, keeps, k, keeps - 1, Ghost(n as int))
        },
        SplitListRole::RunStarts => if at.1 < at.0 {
            at.0
        } else {
            at.1
        },
        SplitListRole::WordStarts => if at.1 < at.0 {
            at.1
        } else {
            at.0
        },
        SplitListRole::WordPlaces => {
            let (r, j) = (k / (keeps + 1), k % (keeps + 1));
            if !is_short(batch, reads, t, r) {
                0
            } else if j < keeps {
                unit_in_place_of_request(writes, keeps, r, j, Ghost(n as int))
            } else {
                reads[r].from
            }
        },
    }
}

/// Each word of a list fits the list's kind of words.
proof fn lemma_word_fits<R: BatchSource>(c: Column, t: SplitListTable, source: &R, k: int)
    requires
        beside_room(c, t, source) && 0 <= k,
    ensures
        ({
            let v = beside_word(
                t.word,
                t.keeps as int,
                source.said(t.store as int),
                source.batch(),
                k,
            );
            fits(t.kind, v) && 0 <= v <= i64::MAX
        }),
{
    reveal(beside_room);
    reveal(units_fit);
    reveal(reads_fit);
    let (said, batch, keeps, n) = (
        source.said(t.store as int),
        source.batch(),
        t.keeps as int,
        source.batch().requests@.len() as int,
    );
    lemma_front(said, batch, keeps, 0);
    lemma_starts_rise(batch, 0, front(said, batch, keeps, 0));
    lemma_starts_rise(batch, front(said, batch, keeps, 0), n);
    let s = if k < n {
        k
    } else {
        n
    };
    lemma_starts_rise(batch, 0, s);
    lemma_starts_rise(batch, s, n);
    assert forall|i: int|
        0 <= #[trigger] unit_at(said.writes, i) <= i64::MAX && fits(
            t.kind,
            unit_at(said.writes, i),
        ) by {
        if 0 <= i < said.writes.len() {
            assert(holds(t.kind, unit_at(said.writes, i)));
        }
    }
    assert forall|r: int| 0 <= r < n implies 0 <= #[trigger] state_read_at(said.reads, r).0
        <= i64::MAX && fits(t.kind, state_read_at(said.reads, r).0) by {
        assert(holds(t.kind, word_of_read(state_read_at(said.reads, r), ReadWord::From)));
    }
}

/// **Writes the list for the batch of one record.**
pub(super) fn write_beside<R: BatchSource>(b: &mut [u8], c: &Column, t: &SplitListTable, source: &R)
    requires
        source.wf() && c.wf(old(b)@.len() as int) && beside_room(*c, *t, source),
        tokens_before(source.batch(), source.batch().requests@.len() as int) <= i32::MAX,
    ensures
        beside_is(final(b)@, *c, *t, source),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let ghost (said, batch, keeps) = (source.said(t.store as int), source.batch(), t.keeps as int);
    proof {
        reveal(beside_room);
        lemma_only_same(b@, *c);
        lemma_starts_rise(batch, 0, 0);
    }
    let split = first_piece(source, source.reads_of(t.store), t);
    let n = source.request_count();
    let (mut k, mut start): (usize, usize) = (0, 0);
    while k < c.n
        invariant
            source.wf() && c.wf(b@.len() as int) && b@.len() == old(b)@.len() && only(
                old(b)@,
                b@,
                *c,
            ) && beside_room(*c, *t, source) && c.n == t.n && c.kind == t.kind,
            said == source.said(t.store as int) && batch == source.batch() && keeps == t.keeps && n
                == batch.requests@.len() && k <= c.n,
            tokens_before(batch, n as int) <= i32::MAX && split == pieces_from(said, batch, keeps)
                && start == tokens_before(batch, k as int),
            forall|i: int|
                0 <= i < k ==> #[trigger] word_of(b@, *c, i) == beside_word(
                    t.word,
                    keeps,
                    said,
                    batch,
                    i,
                ),
        decreases c.n - k,
    {
        let ghost mid = b@;
        proof {
            assert(beside_room(
                Column { at: 0, step: 0, n: t.n as usize, kind: t.kind },
                *t,
                source,
            )) by {
                reveal(beside_room);
            }
            lemma_word_fits(*c, *t, source, k as int);
        }
        let v = compute_split_word(source, t, k, (split, start));
        put(b, c, k, v as i64);
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
        }
        if k < n {
            proof {
                lemma_next_tokens(batch, k as int);
                lemma_starts_rise(batch, k + 1, n as int);
            }
            start += source.steps(k).1;
        }
        k += 1;
    }
    proof {
        reveal(beside_is);
    }
}

} // verus!
