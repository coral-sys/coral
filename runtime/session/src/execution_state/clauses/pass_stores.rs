//! **Which store has the positions of the passes that propose tokens**, and that their plans go by
//! it.
use super::*;

verus! {

/// The first index from `t` on whose entry has the passes' positions (`ChainStore::pass_rows`), or
/// the length of the list if there is none.
// verus-lint: allow(no-new-open-spec): one lookup and one comparison a place
pub(crate) open spec fn first_pass_store(s: Seq<ChainStore>, t: int) -> int
    decreases s.len() - t,
{
    if t < 0 || t >= s.len() {
        s.len() as int
    } else if s[t].pass_rows {
        t
    } else {
        first_pass_store(s, t + 1)
    }
}

/// **The index of the store whose pages a plan that only proposes takes**: that of the one that has
/// the passes' positions. If there is no such store, it is 0, and then no pass has cells
/// (`pass_cells_match_store`).
// verus-lint: allow(no-new-open-spec): a choice of one place
pub(crate) open spec fn pass_place(s: Seq<ChainStore>) -> int {
    let t = first_pass_store(s, 0);
    if t < s.len() {
        t
    } else {
        0
    }
}

/// The number of that store, as the pools count the stores; 0 if there is none.
// verus-lint: allow(no-new-open-spec): one lookup
pub(crate) open spec fn pass_store_number(s: Seq<ChainStore>) -> int {
    if pass_place(s) < s.len() {
        s[pass_place(s)].store.0 as int
    } else {
        0
    }
}

/// A plan that only proposes has cells of its own for each pass, and all of them go by the block
/// table of the store that has the passes' positions, which stands at that store's place: so each
/// counts as many cells a page as a unit of that store has. They are in no cache that a step reads.
/// And no pass takes from its block from which page on a request is listed: every number that the
/// session writes for it counts from that page (`ExecutionState::held_from`), so old pages of a
/// request may have left the store.
#[verifier::opaque]
pub(crate) open spec fn pass_cells_match_store(
    s: Seq<ChainStore>,
    shapes: Seq<StoreShape>,
    cells: Seq<StoreCells>,
) -> bool {
    let t = pass_place(s);
    &&& t == pass_table_index(shapes)
    &&& forall|e: int|
        0 <= e < cells.len() ==> t < s.len() && s[t].pass_rows && (#[trigger] cells[e]).at.cells
            == s[t].size && cells[e].at.window is None
}

} // verus!
