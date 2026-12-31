//! Numbers in lists: a list that a number is put behind keeps what it had.
use coral_collections::nested_lists::NestedLists;
use vstd::prelude::*;

verus! {

/// With `u` put behind list `k`, each list has all that it had, and that one has `u`.
pub proof fn lemma_listed_more(was: NestedLists<usize>, who: NestedLists<usize>, k: int, u: usize)
    requires
        0 <= k < was@.len() && who@ == was@.update(k, was@[k].push(u)),
    ensures
        who@[k].contains(u),
        forall|p: int, x: usize|
            0 <= p < was@.len() && #[trigger] was@[p].contains(x) ==> who@[p].contains(x),
{
    assert(who@[k][was@[k].len() as int] == u);
    assert forall|p: int, x: usize|
        0 <= p < was@.len() && #[trigger] was@[p].contains(x) implies who@[p].contains(x) by {
        let j = choose|j: int| 0 <= j < was@[p].len() && was@[p][j] == x;
        assert(who@[p][j] == x);
    }
}

} // verus!
