//! **A piece of a prompt beside a batched request with proposed tokens, worked through once**: two
//! records of a plan with four places a batched request for states, as the store of the states
//! lists them. The statement of [`state_records`](crate::state_records) is about any batched
//! requests. Here it is shown to hold of these, and to refuse the two false listings that a piece
//! makes possible.
//!
//! Chat A runs one token and three proposed tokens after ten steps, and three of the four are
//! accepted. Beside it a prompt B of 700 tokens runs its first 300, with no state before them. In
//! the next record A goes on after the third of its steps, and B runs the other 400.
//!
//! | Record | Row | Steps | Reads | Its four words |
//! |---|---|---|---|---|
//! | 1 | A | 10 to 13 | unit 3 | 4, 5, 6, 7: a state behind each |
//! | 1 | B | 14 to 313 | nothing | 0, 0, 0, 8: one, behind the last |
//! | 2 | A | 314 to 317 | unit 6, the state behind step 12 | 9, 10, 11, 12 |
//! | 2 | B | 318 to 717 | unit 8, the state behind step 313 | 0, 0, 0, 13 |
#[cfg(verus_keep_ghost)]
use crate::{
    frame_names::BatchedRequest,
    staged_facts::record_states::{
        cut_said, request_stated, batch_stated, RequestStateRead, SpecUnitWords, StoreTables,
    },
    state_records::{
        is_piece, left_step, leaves_step, request_leaves, request_reads, says_batch, starts_in_own,
        step_before, word_said,
    },
    store_driver::unit_of,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::{InvocationCellAccess, CellStep};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// `n` steps, numbered from `from` on.
spec fn steps(from: nat, n: nat) -> Seq<StepId> {
    Seq::new(n, |i: int| StepId((from + i) as nat))
}

/// A batched request that runs the last `count` steps of `chain`, from step `first` on.
spec fn entry(chain: Seq<StepId>, first: nat, count: nat) -> BatchedRequest {
    BatchedRequest { chain, first, count, way: None }
}

/// The batched requests of record 1: A's token and three proposed tokens, and the first 300 tokens
/// of B.
spec fn first_batch() -> Seq<BatchedRequest> {
    seq![entry(steps(0, 14), 10, 4), entry(steps(14, 300), 14, 300)]
}

/// The batched requests of record 2: A after the three steps that were accepted, and B, of whose
/// steps before it `n` are said to have run.
spec fn next_batch(n: nat) -> Seq<BatchedRequest> {
    seq![
        entry(steps(0, 13) + steps(314, 4), 314, 4),
        entry(steps(14, n) + steps(318, 400), 318, 400),
    ]
}

/// The words that record 1 is given, with the four words `b` for B.
spec fn first_words(b: Seq<usize>) -> SpecUnitWords {
    SpecUnitWords {
        reads: seq![
            RequestStateRead { from: 3, cell: 0, has: true },
            RequestStateRead { from: 8, cell: 0, has: false },
        ],
        writes: seq![4usize, 5, 6, 7] + b,
        cuts: Seq::empty(),
    }
}

/// The words that record 2 is given.
spec fn next_words() -> SpecUnitWords {
    SpecUnitWords {
        reads: seq![
            RequestStateRead { from: 6, cell: 0, has: true },
            RequestStateRead { from: 8, cell: 0, has: true },
        ],
        writes: seq![9usize, 10, 11, 12, 0, 0, 0, 13],
        cuts: Seq::empty(),
    }
}

/// What the store lists for a record with these batched requests and words: one run for each
/// batched request.
spec fn listed(words: SpecUnitWords, batch: Seq<BatchedRequest>) -> InvocationCellAccess {
    InvocationCellAccess {
        run_reads: Seq::new(
            batch.len(),
            |b: int| ISet::new(|p: CellStep| request_reads(words, batch, b, p)),
        ),
        runs: Seq::new(
            batch.len(),
            |b: int|
                ISet::new(
                    |p: CellStep|
                        exists|j: int| #[trigger] request_leaves(words, batch, 4, (b, j), p),
                ),
        ),
    }
}

/// Such a list says what the words say, if the words are right for each batched request.
proof fn lemma_listed(words: SpecUnitWords, batch: Seq<BatchedRequest>)
    requires
        words.reads.len() == batch.len() && words.writes.len() == batch.len() * 4,
        forall|b: int|
            0 <= b < batch.len() ==> 0 < (#[trigger] batch[b]).count <= batch[b].chain.len()
                && batch[b].way is None && words.reads[b].has == (batch[b].before() is Some),
        forall|b: int, j: int|
            0 <= b < batch.len() && 0 <= j < 4 ==> #[trigger] word_said(words, batch, 4, b, j),
    ensures
        says_batch(listed(words, batch), words, batch, 4),
{
    let rec = listed(words, batch);
    reveal(says_batch);
    reveal(starts_in_own);
    reveal(InvocationCellAccess::reads);
    reveal(InvocationCellAccess::leaves);
    assert forall|b: int| 0 <= b < batch.len() implies #[trigger] cut_said(words.cuts, batch, 4, b)
        && starts_in_own(words, batch, 4, b) by {
        assert(batch[b].way is None);
    }
    assert forall|p: CellStep| #[trigger]
        rec.reads(p) <==> exists|b: int| #[trigger] request_reads(words, batch, b, p) by {
        if rec.reads(p) {
            let a = choose|a: int|
                0 <= a < rec.run_reads.len() && #[trigger] rec.run_reads[a].contains(p);
            assert(request_reads(words, batch, a, p));
        }
        if exists|b: int| #[trigger] request_reads(words, batch, b, p) {
            let b = choose|b: int| #[trigger] request_reads(words, batch, b, p);
            assert(rec.run_reads[b].contains(p));
        }
    }
    assert forall|p: CellStep| #[trigger]
        rec.leaves(p) <==> exists|x: (int, int)| #[trigger]
            request_leaves(words, batch, 4, x, p) by {
        if rec.leaves(p) {
            let a = choose|a: int| 0 <= a < rec.runs.len() && #[trigger] rec.runs[a].contains(p);
            let j = choose|j: int| #[trigger] request_leaves(words, batch, 4, (a, j), p);
            assert(request_leaves(words, batch, 4, (a, j), p));
        }
        if exists|x: (int, int)| #[trigger] request_leaves(words, batch, 4, x, p) {
            let x = choose|x: (int, int)| #[trigger] request_leaves(words, batch, 4, x, p);
            assert(request_leaves(words, batch, 4, (x.0, x.1), p));
            assert(rec.runs[x.0].contains(p));
        }
    }
}

/// The words of record 1 are right.
proof fn lemma_first_said()
    ensures
        says_batch(
            listed(first_words(seq![0usize, 0, 0, 8]), first_batch()),
            first_words(seq![0usize, 0, 0, 8]),
            first_batch(),
            4,
        ),
{
    let (w, x) = (first_words(seq![0usize, 0, 0, 8]), first_batch());
    assert(!is_piece(x, 4, 0) && is_piece(x, 4, 1));
    assert forall|b: int, j: int| 0 <= b < x.len() && 0 <= j < 4 implies #[trigger] word_said(
        w,
        x,
        4,
        b,
        j,
    ) by {
        assert(leaves_step(x, 4, b, j) == (b == 0 || j == 3));
        assert(b == 0 || b == 1);
        assert(j == 0 || j == 1 || j == 2 || j == 3);
    }
    lemma_listed(w, x);
}

/// The words of record 2 are right.
proof fn lemma_next_said()
    ensures
        says_batch(listed(next_words(), next_batch(300)), next_words(), next_batch(300), 4),
{
    let (w, x) = (next_words(), next_batch(300));
    assert(!is_piece(x, 4, 0) && is_piece(x, 4, 1));
    assert forall|b: int, j: int| 0 <= b < x.len() && 0 <= j < 4 implies #[trigger] word_said(
        w,
        x,
        4,
        b,
        j,
    ) by {
        assert(leaves_step(x, 4, b, j) == (b == 0 || j == 3));
        assert(b == 0 || b == 1);
        assert(j == 0 || j == 1 || j == 2 || j == 3);
    }
    lemma_listed(w, x);
}

/// What record 1 leaves in B's unit 8 is the state after step 313 and no other. In unit 6, A's
/// third, it leaves the state after step 12.
proof fn lemma_first_left(p: CellStep)
    ensures
        ({
            let rec = listed(first_words(seq![0usize, 0, 0, 8]), first_batch());
            &&& p.0 == unit_of(8) ==> rec.leaves(p) == (p.1 == StepId(313))
            &&& p == (unit_of(6), StepId(12)) ==> rec.leaves(p)
        }),
{
    let (w, x) = (first_words(seq![0usize, 0, 0, 8]), first_batch());
    let rec = listed(w, x);
    lemma_first_said();
    reveal(says_batch);
    assert(left_step(x, 4, 1, 3) == StepId(313) && left_step(x, 4, 0, 2) == StepId(12));
    if p == (unit_of(8), StepId(313)) {
        assert(request_leaves(w, x, 4, (1, 3), p));
    }
    if p == (unit_of(6), StepId(12)) {
        assert(request_leaves(w, x, 4, (0, 2), p));
    }
    if p.0 == unit_of(8) && rec.leaves(p) {
        let y = choose|y: (int, int)| #[trigger] request_leaves(w, x, 4, y, p);
        assert(p.0.unit == w.writes[y.0 * 4 + y.1]);
        assert(y.0 == 0 || y.0 == 1);
        assert(y.1 == 0 || y.1 == 1 || y.1 == 2 || y.1 == 3);
        assert(y == (1int, 3int));
    }
}

/// **The honest run holds**: a plan that takes pieces covers both records, and each is listed as
/// its words say. B leaves one state, the one after the last of its 300 steps. Record 2 reads just
/// what record 1 left: that state, and A's state after the third of its four steps.
proof fn lemma_a_piece_beside_proposed_tokens(t: StoreTables)
    requires
        t.pieces && t.inbox.keeps == 4 && t.starts is Some && t.inbox.cut is None,
    ensures
        ({
            let (w, x) = (first_words(seq![0usize, 0, 0, 8]), first_batch());
            let (one, two) = (listed(w, x), listed(next_words(), next_batch(300)));
            &&& batch_stated(t, x) && batch_stated(t, next_batch(300))
            &&& says_batch(one, w, x, 4) && says_batch(two, next_words(), next_batch(300), 4)
            &&& forall|s: StepId| #[trigger] one.leaves((unit_of(8), s)) ==> s == StepId(313)
            &&& two.reads((unit_of(8), StepId(313))) && two.reads((unit_of(6), StepId(12)))
            &&& forall|p: CellStep| #[trigger] two.reads(p) ==> one.leaves(p)
        }),
{
    let (w, x, v, y) = (
        first_words(seq![0usize, 0, 0, 8]),
        first_batch(),
        next_words(),
        next_batch(300),
    );
    let (one, two) = (listed(w, x), listed(v, y));
    assert(batch_stated(t, x) && batch_stated(t, y)) by {
        reveal(batch_stated);
        assert forall|b: int| 0 <= b < 2 implies #[trigger] request_stated(t, x, b)
            && request_stated(t, y, b) by {}
    }
    lemma_first_said();
    lemma_next_said();
    assert forall|s: StepId| #[trigger] one.leaves((unit_of(8), s)) implies s == StepId(313) by {
        lemma_first_left((unit_of(8), s));
    }
    assert(step_before(y, 0) == StepId(12) && step_before(y, 1) == StepId(313));
    assert(two.reads((unit_of(8), StepId(313))) && two.reads((unit_of(6), StepId(12)))) by {
        reveal(says_batch);
        assert(request_reads(v, y, 0, (unit_of(6), StepId(12))) && request_reads(
            v,
            y,
            1,
            (unit_of(8), StepId(313)),
        ));
    }
    assert forall|p: CellStep| #[trigger] two.reads(p) implies one.leaves(p) by {
        reveal(says_batch);
        let b = choose|b: int| #[trigger] request_reads(v, y, b, p);
        assert(b == 0 || b == 1);
        lemma_first_left(p);
    }
}

/// **Control: B's unit is given in the first of its four places**, where the kernel of a short
/// batched request looks for the state after its first step: no record is listed as such words say.
proof fn control_a_piece_told_in_the_first_place(rec: InvocationCellAccess)
    ensures
        !says_batch(rec, first_words(seq![8usize, 0, 0, 0]), first_batch(), 4),
{
    let (w, x) = (first_words(seq![8usize, 0, 0, 0]), first_batch());
    if says_batch(rec, w, x, 4) {
        reveal(says_batch);
        assert(word_said(w, x, 4, 1, 0));
        assert(w.writes[4] == 8);
        assert(is_piece(x, 4, 1) && !leaves_step(x, 4, 1, 0));
    }
}

/// **Control: only five of B's 300 steps are said to have run, and it goes on from its one state**:
/// the record then reads a state that record 1 never left.
proof fn control_goes_on_inside_a_piece(rec: InvocationCellAccess)
    requires
        says_batch(rec, next_words(), next_batch(5), 4),
    ensures
        ({
            let p = (unit_of(8), StepId(18));
            rec.reads(p) && !listed(first_words(seq![0usize, 0, 0, 8]), first_batch()).leaves(p)
        }),
{
    let p = (unit_of(8), StepId(18));
    assert(step_before(next_batch(5), 1) == StepId(18));
    assert(rec.reads(p)) by {
        reveal(says_batch);
        assert(request_reads(next_words(), next_batch(5), 1, p));
    }
    lemma_first_left(p);
}

} // verus!
