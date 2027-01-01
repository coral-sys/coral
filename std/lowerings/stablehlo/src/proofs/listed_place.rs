//! **Where a row stands and what it sees, counted from the first page that its request lists.**
//! A request that gives back its front pages has two counts of its positions: the contract's facts
//! count all of them, and the kernel is given the length of what is still listed. Here is the
//! arithmetic between the two, and nothing else.
//!
//! A row's place needs no second definition: over the listed lengths it is
//! `proofs::attention::PagedCall::position`, as where no page has left. What a row sees begins at
//! `window_from`, which the kernel's own tables give. The contract names that position by a table
//! that no program is given (`low`); its facts leave it one value, and this is that value
//! (`lemma_first_seen`).
use vstd::prelude::*;

verus! {

/// The first position that a row at position `at` sees through a window of `size`: the last `size`
/// up to its own, or all where there are no more.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn window_from(at: int, size: int) -> int {
    if at + 1 <= size {
        0
    } else {
        at + 1 - size
    }
}

/// **The contract's first position is the window's.** `last` is the row's position among all of its
/// request, `low` the first that it sees, `gone` how many positions stood on the pages that left:
/// none of them is seen, the window holds what is seen, and a row that does not see from the first
/// position on sees a whole window.
pub proof fn lemma_first_seen(last: int, low: int, gone: int, size: int)
    requires
        0 <= gone <= low,
        last - low < size,
        1 <= low ==> low + size <= last + 1,
    ensures
        low - gone == window_from(last - gone, size),
{
}

/// **The window of a row begins no later than its request's old positions end**, if the step has no
/// more rows than the window: `had` positions are from before the step, and `more` rows of the
/// request stand before this one. With more rows the first of them would be out of sight, and what
/// is read from before the step would be fewer than no positions.
pub proof fn lemma_window_reaches(had: int, more: int, size: int)
    requires
        0 <= had && 0 <= more < size,
    ensures
        0 <= window_from(had + more, size) <= had,
        had - window_from(had + more, size) <= size,
{
}

} // verus!
