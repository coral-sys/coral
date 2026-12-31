//! **What a record may say at its end**: each value that it left, and older ones that it read and
//! did not write over.
//!
//! So for a cell that is changed in place an exit fact names the new step and never the old one,
//! while for a page it may still name the older positions of the request.
#[cfg(verus_keep_ghost)]
use super::*;
use vstd::prelude::*;

verus! {

/// A record leaves no pair that it read: its steps are new. The session has it from its step
/// numbers, which are never used twice.
#[verifier::opaque]
pub open spec fn steps_new(rec: InvocationCellAccess) -> bool {
    forall|p: CellStep| #[trigger] rec.reads(p) ==> !rec.leaves(p)
}

/// The record can speak of pair `p` at its end: it left it, or it read it and did not write over
/// its cell.
#[verifier::opaque]
pub open spec fn pair_valid_at_end(
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
    p: CellStep,
) -> bool {
    rec.leaves(p) || (rec.reads(p) && !cell_overwritten(rec, spoils, p.0))
}

/// **What stands at a record's end is true there**: the pair has its last writer among the records,
/// this one included.
pub proof fn lemma_exit_is_true(
    h: CellHistory,
    rec: InvocationCellAccess,
    before: CellContents,
    p: CellStep,
) -> (j: int)
    requires
        held_ok(h, before),
        reads_are_held(before, rec),
        pair_valid_at_end(rec, h.overwrite_rule, p),
        !h.gone.contains(h.records.len() as int),
    ensures
        wrote_last(h.push(rec), h.records.len() as int + 1, p, j),
{
    let (a, n) = (h.push(rec), h.records.len() as int);
    assert(a.records[n] == rec);
    reveal(pair_valid_at_end);
    if rec.leaves(p) {
        assert(wrote_last(a, n + 1, p, n)) by {
            reveal(wrote_last);
        }
        n
    } else {
        assert(before(p.0) is Some && p.1 == StepId(before(p.0)->0 as nat)) by {
            reveal(reads_are_held);
        }
        assert(exists|j: int| #[trigger] wrote_last(h, n, p, j)) by {
            reveal(held_ok);
        }
        let j = choose|j: int| #[trigger] wrote_last(h, n, p, j);
        lemma_push_kept(h, rec, n, p, j);
        assert(wrote_last(a, n + 1, p, j)) by {
            reveal(wrote_last);
        }
        j
    }
}

} // verus!
