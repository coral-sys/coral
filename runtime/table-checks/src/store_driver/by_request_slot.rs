//! **The store of the states that the request slots keep** (`StateStore`).
//!
//! The request slots' own lists say which unit a batched request reads and which it writes
//! (`coral_memory_pools::units`). So this store has nothing to find, and keeps no table while it
//! runs. The proof needs it: the session reads each store by its history, and this store's history
//! is made from the words of the request slots. The caller hands over the words of a record. It
//! shows, from the units alone, that each state which a batched request reads is there, and that no
//! state which somebody still needs is overwritten ([`entry_words_allowed`]). The store itself says
//! what it holds after the record ([`cells_after_record`]), and the caller shows that the units
//! hold no more than that.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::{
    staged_facts::record_states::SpecUnitWords,
    state_records::{request_leaves, request_reads, says_batch},
};
use crate::{frame_names::BatchedRequest, staged_facts::record_states::RequestStateRead};
use coral_runtime_session_tables::origins::CellContents;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One entry
/// **The history entry of a record whose words are `words`**: what each batched request reads and
/// what it leaves, as the words say.
#[verifier::opaque]
pub open spec fn entry_of(
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
) -> InvocationCellAccess {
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
                        exists|j: int| #[trigger] request_leaves(words, batch, keeps, (b, j), p),
                ),
        ),
    }
}

/// `entry_of` lists exactly what the words say.
pub proof fn lemma_entry(words: SpecUnitWords, batch: Seq<BatchedRequest>, keeps: int)
    ensures
        forall|p: CellStep| #[trigger]
            entry_of(words, batch, keeps).reads(p) <==> exists|b: int| #[trigger]
                request_reads(words, batch, b, p),
        forall|p: CellStep| #[trigger]
            entry_of(words, batch, keeps).leaves(p) <==> exists|x: (int, int)| #[trigger]
                request_leaves(words, batch, keeps, x, p),
{
    reveal(entry_of);
    let rec = entry_of(words, batch, keeps);
    assert forall|p: CellStep| #[trigger]
        rec.reads(p) <==> exists|b: int| #[trigger] request_reads(words, batch, b, p) by {
        if rec.reads(p) {
            let b = rec.lemma_read_by(p);
            assert(request_reads(words, batch, b, p));
        }
        if exists|b: int| #[trigger] request_reads(words, batch, b, p) {
            let b = choose|b: int| #[trigger] request_reads(words, batch, b, p);
            assert(rec.run_reads[b].contains(p));
            rec.lemma_reads(b, p);
        }
    }
    assert forall|p: CellStep| #[trigger]
        rec.leaves(p) <==> exists|x: (int, int)| #[trigger]
            request_leaves(words, batch, keeps, x, p) by {
        if rec.leaves(p) {
            let b = rec.lemma_left_by(p);
            let j = choose|j: int| #[trigger] request_leaves(words, batch, keeps, (b, j), p);
            assert(request_leaves(words, batch, keeps, (b, j), p));
        }
        if exists|x: (int, int)| #[trigger] request_leaves(words, batch, keeps, x, p) {
            let x = choose|x: (int, int)| #[trigger] request_leaves(words, batch, keeps, x, p);
            assert(request_leaves(words, batch, keeps, (x.0, x.1), p));
            assert(rec.runs[x.0].contains(p));
            rec.lemma_leaves(x.0, p);
        }
    }
}

/// Some batched request leaves a state in cell `at`.
#[verifier::opaque]
pub open spec fn cell_written(
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
    at: StoreCell,
) -> bool {
    exists|x: (int, int), s: StepId| #[trigger] request_leaves(words, batch, keeps, x, (at, s))
}

/// **What the caller that made the words shows of them, if the cells hold `held`**: each state that
/// a batched request reads is there. A unit that is written holds nothing, or a state that a
/// batched request of the record reads. No pair that is read is also left.
#[verifier::opaque]
pub open spec fn entry_words_allowed(
    held: CellContents,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
) -> bool {
    &&& forall|b: int, p: CellStep| #[trigger]
        request_reads(words, batch, b, p) ==> held(p.0) is Some && p.1 == StepId(
            held(p.0)->0 as nat,
        )
    &&& forall|x: (int, int), p: CellStep| #[trigger]
        request_leaves(words, batch, keeps, x, p) && held(p.0) is Some ==> exists|b: int|
         #[trigger]
            request_reads(words, batch, b, (p.0, StepId(held(p.0)->0 as nat)))
    &&& forall|b: int, x: (int, int), p: CellStep| #[trigger]
        request_reads(words, batch, b, p) ==> !#[trigger] request_leaves(words, batch, keeps, x, p)
}

/// The step whose state a batched request leaves in cell `at`, if one does.
#[verifier::opaque]
pub open spec fn left_in(
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
    at: StoreCell,
) -> Option<u64> {
    if exists|x: (int, int), s: u64| #[trigger]
        request_leaves(words, batch, keeps, x, (at, StepId(s as nat))) {
        let (x, s) = choose|x: (int, int), s: u64| #[trigger]
            request_leaves(words, batch, keeps, x, (at, StepId(s as nat)));
        Some(s)
    } else {
        None
    }
}

/// **The cells after the record**: each written cell holds the step that was left there, and every
/// other cell holds what it held.
// verus-lint: allow(no-new-open-spec): one case split
pub open spec fn cells_after_record(
    held: CellContents,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
) -> CellContents {
    |at: StoreCell|
        if cell_written(words, batch, keeps, at) {
            left_in(words, batch, keeps, at)
        } else {
            held(at)
        }
}

/// If `after` has the states that the batched requests left, and otherwise nothing new, it holds no
/// more than `cells_after_record`.
pub proof fn lemma_went(
    held: CellContents,
    after: CellContents,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
)
    requires
        forall|x: (int, int), p: CellStep| #[trigger]
            request_leaves(words, batch, keeps, x, p) ==> after(p.0) is Some && p.1 == StepId(
                after(p.0)->0 as nat,
            ),
        forall|at: StoreCell|
            #![trigger after(at)]
            after(at) is Some && !cell_written(words, batch, keeps, at) ==> after(at) == held(at),
    ensures
        no_steps_added(cells_after_record(held, words, batch, keeps), after),
{
    reveal(no_steps_added);
    let went = cells_after_record(held, words, batch, keeps);
    assert forall|at: StoreCell| #![trigger after(at)] after(at) is Some implies after(at) == went(
        at,
    ) by {
        if cell_written(words, batch, keeps, at) {
            reveal(cell_written);
            reveal(left_in);
            let (x, s) = choose|x: (int, int), s: StepId| #[trigger]
                request_leaves(words, batch, keeps, x, (at, s));
            assert(after((at, s).0) is Some && (at, s).1 == StepId(after((at, s).0)->0 as nat));
            assert(request_leaves(words, batch, keeps, x, (at, StepId(after(at)->0 as nat))));
            let (y, u) = choose|x: (int, int), s: u64| #[trigger]
                request_leaves(words, batch, keeps, x, (at, StepId(s as nat)));
            assert(request_leaves(words, batch, keeps, y, (at, StepId(u as nat))));
        }
    }
}

/// **A record that may go does go into the cells** ([`links`]).
pub proof fn lemma_entry_links(
    held: CellContents,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
)
    requires
        entry_words_allowed(held, words, batch, keeps),
    ensures
        links(
            held,
            cells_after_record(held, words, batch, keeps),
            entry_of(words, batch, keeps),
            own_cell(),
        ),
{
    let (rec, after) = (
        entry_of(words, batch, keeps),
        cells_after_record(held, words, batch, keeps),
    );
    lemma_entry(words, batch, keeps);
    reveal(entry_words_allowed);
    reveal(links);
    assert(reads_are_held(held, rec)) by {
        reveal(reads_are_held);
        assert forall|p: CellStep| #[trigger] rec.reads(p) implies held(p.0) is Some && p.1
            == StepId(held(p.0)->0 as nat) by {
            let b = choose|b: int| #[trigger] request_reads(words, batch, b, p);
            assert(request_reads(words, batch, b, p));
        }
    }
    let cleared = cleared_by(held, rec, own_cell());
    assert(overwritten_cells_empty(cleared, rec, own_cell())) by {
        reveal(overwritten_cells_empty);
        assert forall|at: StoreCell| #[trigger]
            cell_overwritten(rec, own_cell(), at) implies cleared(at) is None by {
            reveal(cell_overwritten);
            let w = choose|w: CellStep| #[trigger]
                rec.leaves(w) && write_destroys_cell(own_cell(), w.0, at);
            let x = choose|x: (int, int)| #[trigger] request_leaves(words, batch, keeps, x, w);
            assert(request_leaves(words, batch, keeps, x, w) && w.0 == at);
            if held(at) is Some {
                let b = choose|b: int| #[trigger]
                    request_reads(words, batch, b, (w.0, StepId(held(w.0)->0 as nat)));
                assert(request_reads(words, batch, b, (at, StepId(held(at)->0 as nat))));
                assert(rec.reads((at, StepId(held(at)->0 as nat))));
            }
        }
    }
    assert(linked(cleared, after, rec)) by {
        reveal(linked);
        assert forall|at: StoreCell| #![trigger after(at)] after(at) is Some implies after(at)
            == cleared(at) || rec.leaves((at, StepId(after(at)->0 as nat))) by {
            if cell_written(words, batch, keeps, at) {
                reveal(left_in);
                let (x, s) = choose|x: (int, int), s: u64| #[trigger]
                    request_leaves(words, batch, keeps, x, (at, StepId(s as nat)));
                assert(request_leaves(words, batch, keeps, x, (at, StepId(s as nat))));
            } else if cell_overwritten(rec, own_cell(), at) {
                reveal(cell_overwritten);
                reveal(cell_written);
                let w = choose|w: CellStep| #[trigger]
                    rec.leaves(w) && write_destroys_cell(own_cell(), w.0, at);
                let x = choose|x: (int, int)| #[trigger] request_leaves(words, batch, keeps, x, w);
                assert(request_leaves(words, batch, keeps, x, (at, w.1)));
            }
        }
    }
    assert(steps_new(rec)) by {
        reveal(steps_new);
        assert forall|p: CellStep| #[trigger] rec.reads(p) implies !rec.leaves(p) by {
            let b = choose|b: int| #[trigger] request_reads(words, batch, b, p);
            assert(request_reads(words, batch, b, p));
        }
    }
}

// ---------------------------------------------------------------- The store
/// The words of a record, as the units of the request slots give them.
pub struct RequestStateWords {
    /// What each batched request reads.
    pub reads: Vec<RequestStateRead>,
    /// The units that the batched requests write. There are as many words for each as the plan's
    /// kernels write units, and a word is 0 where no state is left.
    pub writes: Vec<usize>,
    /// The token indexes before which the batched requests leave a mid-prompt state
    /// (`SpecUnitWords::cuts`). Empty if the plan's kernels leave none.
    pub cuts: Vec<usize>,
}

impl RequestStateWords {
    /// The words, as the kernels are told them.
    // verus-lint: allow(no-new-open-spec): two lists, looked at
    pub open spec fn said(self) -> SpecUnitWords {
        SpecUnitWords { reads: self.reads@, writes: self.writes@, cuts: self.cuts@ }
    }
}

/// What a record at the request slots starts from and what it leaves: its batch, and the states of
/// the units before and after it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only the proofs read it"))]
pub ghost struct RequestStateTransition {
    /// The batch.
    pub batch: Seq<BatchedRequest>,
    /// The states before the record.
    pub held: CellContents,
    /// The states after the record.
    pub after: CellContents,
}

/// **The words `w` start from the states `a.held` and leave `a.after`**, under a plan whose kernels
/// write `keeps` units for each batched request. The caller shows it from the units, before
/// anything is launched.
// verus-lint: allow(no-new-open-spec): what a caller shows of a record
pub open spec fn words_match_transition(
    w: SpecUnitWords,
    a: RequestStateTransition,
    keeps: int,
) -> bool {
    &&& says_batch(entry_of(w, a.batch, keeps), w, a.batch, keeps) && entry_words_allowed(
        a.held,
        w,
        a.batch,
        keeps,
    )
    &&& a.after == cells_after_record(a.held, w, a.batch, keeps)
}

/// What a record at the request slots does in the store.
pub struct RequestSlotActions {
    pub(super) words: RequestStateWords,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only the proofs read it"))]
    pub(super) at: Ghost<RequestStateTransition>,
    /// How many units the plan's kernels write for each batched request.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only the proofs read it"))]
    pub(super) keeps: Ghost<int>,
}

impl RequestSlotActions {
    /// What the record reads and leaves.
    pub(super) open spec fn entry(self) -> InvocationCellAccess {
        entry_of(self.words.said(), self.at@.batch, self.keeps@)
    }
}

impl RequestStateWords {
    /// Whether every word names one of the store's `units` units.
    pub(super) fn inside(&self, units: usize) -> (ok: bool)
        ensures
            ok ==> words_inside(self.said(), units as nat),
    {
        let mut b: usize = 0;
        while b < self.reads.len()
            invariant
                b <= self.reads@.len() && forall|i: int|
                    0 <= i < b ==> (#[trigger] self.reads@[i]).from < units,
            decreases self.reads@.len() - b,
        {
            if self.reads[b].from >= units {
                return false;
            }
            b += 1;
        }
        let mut i: usize = 0;
        while i < self.writes.len()
            invariant
                i <= self.writes@.len() && forall|j: int|
                    0 <= j < i ==> #[trigger] self.writes@[j] < units,
            decreases self.writes@.len() - i,
        {
            if self.writes[i] >= units {
                return false;
            }
            i += 1;
        }
        proof {
            reveal(words_inside);
        }
        true
    }

    /// A copy of the words, for the block.
    pub(super) fn copied(&self) -> (w: (Vec<RequestStateRead>, Vec<usize>, Vec<usize>))
        ensures
            w.0@ == self.reads@ && w.1@ == self.writes@ && w.2@ == self.cuts@,
    {
        let (mut reads, mut writes): (Vec<RequestStateRead>, Vec<usize>) = (
            Vec::with_capacity(self.reads.len()),
            Vec::with_capacity(self.writes.len()),
        );
        while reads.len() < self.reads.len()
            invariant
                reads@.len() <= self.reads@.len() && forall|b: int|
                    0 <= b < reads@.len() ==> #[trigger] reads@[b] == self.reads@[b],
            decreases self.reads@.len() - reads@.len(),
        {
            let x = self.reads[reads.len()];
            reads.push(x);
        }
        while writes.len() < self.writes.len()
            invariant
                writes@.len() <= self.writes@.len() && forall|b: int|
                    0 <= b < writes@.len() ==> #[trigger] writes@[b] == self.writes@[b],
            decreases self.writes@.len() - writes@.len(),
        {
            let x = self.writes[writes.len()];
            writes.push(x);
        }
        assert(reads@ =~= self.reads@ && writes@ =~= self.writes@);
        let mut cuts: Vec<usize> = Vec::with_capacity(self.cuts.len());
        while cuts.len() < self.cuts.len()
            invariant
                cuts@.len() <= self.cuts@.len() && forall|b: int|
                    0 <= b < cuts@.len() ==> #[trigger] cuts@[b] == self.cuts@[b],
            decreases self.cuts@.len() - cuts@.len(),
        {
            let x = self.cuts[cuts.len()];
            cuts.push(x);
        }
        assert(cuts@ =~= self.cuts@);
        (reads, writes, cuts)
    }
}

} // verus!
