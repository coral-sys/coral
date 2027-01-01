//! **The lists of blocks that a kernel reads, and what their words have to be.** A kernel that
//! takes each run of batch tokens in blocks of a fixed size is given a list with one place for each
//! block: the run, and which block of the run it is. The right words follow from the batch alone
//! (`begin`): the blocks of a run come after those of the runs before it, and a run has as many
//! blocks as its batch tokens fill, rounded up. `run_table_words_right` says this of a table's
//! words in the form in which the plan's facts ask it, so no proof has to search for the run of a
//! block: a place is named by its run and its number.
#[cfg(verus_keep_ghost)]
use super::super::record_write_runs::{RunList, RunTable, RunsWritePlan};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{word_of, Column};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_rounded_up;
use vstd::prelude::*;

verus! {

/// The batch tokens of run `s`. A run after the last batched request has none.
// verus-lint: allow(no-new-open-spec): a count of the batch, 0 past its end
pub open spec fn tokens_of_run(batch: Batch, s: int) -> int {
    if 0 <= s < batch.requests@.len() {
        batch.requests@[s].count as int
    } else {
        0
    }
}

/// How many blocks of `block` batch tokens `rows` batch tokens fill, the last one perhaps only in
/// part.
#[verifier::opaque]
pub open spec fn blocks_for(requests: int, block: int) -> int {
    (requests + block - 1) / block
}

/// How many blocks the runs before run `r` have.
#[verifier::opaque]
pub open spec fn begin(batch: Batch, block: int, r: int) -> int
    decreases r,
{
    if r <= 0 {
        0
    } else {
        begin(batch, block, r - 1) + blocks_for(tokens_of_run(batch, r - 1), block)
    }
}

/// Place `k` holds a block of run `r`.
// verus-lint: allow(no-new-open-spec): the two bounds that a fact on a place has as its guards
pub open spec fn position_in_run(batch: Batch, block: int, r: int, k: int) -> bool {
    begin(batch, block, r) <= k < begin(batch, block, r + 1)
}

/// What a place after the last block of table `t` holds.
// verus-lint: allow(no-new-open-spec): a number of the plan, with a begin added where the plan says so
pub open spec fn past_word(t: RunTable, block: int, batch: Batch) -> int {
    t.past + match t.plus {
        Some(x) => begin(batch, block, x as int),
        None => 0,
    }
}

/// **`v` are the words that table `t` must have** for the runs of `batch`, cut as list `l` says.
#[verifier::opaque]
pub open spec fn run_table_words_right(t: RunTable, l: RunList, batch: Batch, v: Seq<i64>) -> bool {
    let b = l.block as int;
    &&& v.len() == t.n
    &&& t.word is Begins ==> l.runs < t.n && forall|r: int|
        0 <= r <= l.runs ==> #[trigger] v[r] == begin(batch, b, r)
    &&& !(t.word is Begins) ==> begin(batch, b, l.runs as int) <= t.n
    &&& !(t.word is Begins) ==> forall|r: int, k: int|
        0 <= r < l.runs && #[trigger] position_in_run(batch, b, r, k) ==> v[k] == if t.word is Run {
            r
        } else {
            k - begin(batch, b, r)
        }
    &&& !(t.word is Begins) ==> forall|k: int|
        begin(batch, b, l.runs as int) <= k < t.n ==> #[trigger] v[k] == past_word(t, b, batch)
}

/// **Every list has a place for each block of `batch`'s runs.**
#[verifier::opaque]
pub open spec fn lists_fit(p: RunsWritePlan, batch: Batch, n: int) -> bool {
    n <= p.lists@.len() && forall|i: int|
        0 <= i < n ==> 0 < (#[trigger] p.lists@[i]).block && begin(
            batch,
            p.lists@[i].block as int,
            p.lists@[i].runs as int,
        ) <= p.lists@[i].places
}

/// The words of table `t` in the block are `v`: word `k` lies `k` steps after the table's first
/// byte, and a step is a number of words.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn table_there(b: Seq<u8>, t: RunTable, v: Seq<i64>) -> bool {
    let c = Column { at: t.at, step: t.step, n: t.n as usize, kind: t.kind };
    t.step as int % (word_width(t.kind.den()) as int) == 0 && forall|k: int|
        0 <= k < t.n ==> word_of(b, c, k) == #[trigger] v[k]
}

/// **The lists are written:** in the block every table of `p` has the words that it must have for
/// `batch`, and every list has a place for each block.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn lists_written(b: Seq<u8>, p: RunsWritePlan, batch: Batch) -> bool {
    lists_fit(p, batch, p.lists@.len() as int) && forall|j: int|
        0 <= j < p.tables@.len() ==> #[trigger] table_words_written(b, p, batch, j)
}

/// Table `j` has in the block the words that it must have.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn table_words_written(b: Seq<u8>, p: RunsWritePlan, batch: Batch, j: int) -> bool {
    let t = p.tables@[j];
    t.list < p.lists@.len() && exists|v: Seq<i64>| #[trigger]
        run_table_words_right(t, p.lists@[t.list as int], batch, v) && table_there(b, t, v)
}

/// The words of table `j` in the block, which are the right ones.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_table_of(b: Seq<u8>, p: RunsWritePlan, batch: Batch, j: int) -> (v: Seq<
    i64,
>)
    requires
        lists_written(b, p, batch),
        0 <= j < p.tables@.len(),
    ensures
        table_there(b, p.tables@[j], v),
        p.tables@[j].list < p.lists@.len() && run_table_words_right(
            p.tables@[j],
            p.lists@[p.tables@[j].list as int],
            batch,
            v,
        ),
        ({
            let l = p.lists@[p.tables@[j].list as int];
            0 < l.block && begin(batch, l.block as int, l.runs as int) <= l.places
        }),
{
    reveal(lists_written);
    reveal(lists_fit);
    reveal(table_words_written);
    assert(table_words_written(b, p, batch, j));
    let t = p.tables@[j];
    choose|v: Seq<i64>| #[trigger]
        run_table_words_right(t, p.lists@[t.list as int], batch, v) && table_there(b, t, v)
}

// ---------------------------------------------------------------- The numbers
/// How `begin` goes from one run to the next.
pub proof fn lemma_begin_next(batch: Batch, block: int, r: int)
    requires
        0 <= r,
        0 < block,
    ensures
        begin(batch, block, 0) == 0,
        begin(batch, block, r + 1) == begin(batch, block, r) + blocks_for(
            tokens_of_run(batch, r),
            block,
        ),
        begin(batch, block, r) <= begin(batch, block, r + 1),
        tokens_of_run(batch, r) <= block * begin(batch, block, r + 1) - block * begin(
            batch,
            block,
            r,
        ) < tokens_of_run(batch, r) + block,
{
    reveal_with_fuel(begin, 2);
    let (x, n) = (begin(batch, block, r), blocks_for(tokens_of_run(batch, r), block));
    reveal(blocks_for);
    lemma_rounded_up(tokens_of_run(batch, r), block);
    lemma_mul_is_distributive_add(block, x, n);
}

/// A later run begins no earlier.
pub proof fn lemma_begin_rises(batch: Batch, block: int, a: int, b: int)
    requires
        0 <= a <= b,
        0 < block,
    ensures
        0 <= begin(batch, block, a) <= begin(batch, block, b),
    decreases b,
{
    lemma_begin_next(batch, block, 0);
    if a < b {
        lemma_begin_next(batch, block, b - 1);
        lemma_begin_rises(batch, block, a, b - 1);
    } else if 0 < a {
        lemma_begin_next(batch, block, a - 1);
        lemma_begin_rises(batch, block, a - 1, a - 1);
    }
}

/// Every place holds a block of some run, or comes after the last block. The proof goes over the
/// runs; running code never searches for one.
pub proof fn lemma_some_run(batch: Batch, block: int, runs: int, k: int) -> (r: int)
    requires
        0 <= runs && 0 <= k,
        0 < block,
    ensures
        begin(batch, block, runs) <= k || 0 <= r < runs && position_in_run(batch, block, r, k),
    decreases runs,
{
    lemma_begin_next(batch, block, 0);
    if begin(batch, block, runs) <= k {
        0
    } else if begin(batch, block, runs - 1) <= k {
        runs - 1
    } else {
        lemma_some_run(batch, block, runs - 1, k)
    }
}

/// **The last block of every run has a place**, if all blocks have one. This is stated by a run's
/// first block and its batch tokens.
pub proof fn lemma_last_has_place(batch: Batch, block: int, r: int, runs: int, places: int)
    requires
        0 <= r < runs,
        0 < block,
        begin(batch, block, runs) <= places,
    ensures
        block * begin(batch, block, r) + tokens_of_run(batch, r) <= block * places,
{
    lemma_begin_next(batch, block, r);
    lemma_begin_rises(batch, block, r + 1, runs);
    let next = begin(batch, block, r + 1);
    lemma_mul_inequality(next, places, block);
    lemma_mul_is_commutative(next, block);
    lemma_mul_is_commutative(places, block);
}

} // verus!
