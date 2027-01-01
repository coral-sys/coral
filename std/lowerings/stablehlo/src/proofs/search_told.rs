//! **What the scores ask of the index, whoever made it** (`index_told`): for each row of the unit's
//! own runs, the program's index has the entries of the row's closed blocks as the contract lists
//! them, and the program knows how many they are.
//!
//! There are two ways to it, and the node's check is one for both. The index may lie in memory
//! before the launch ([`super::search_index`], `lemma_told_by_memory`). Or the launch stores the
//! step's own entries first, and the search reads what that store left; then a list goes on with
//! the entries that the step's nodes made. That second way is asked where the nodes before are
//! known, since what is stored is a node's value only then.
#[cfg(verus_keep_ghost)]
use super::{
    compose::*, last_rows::told_at, rows::*, search_entries::*, search_index::*, search_list::*,
};
use super::{
    paged_port::RequestOf,
    rows::ListMeaning,
    search_entries::{IndexArrays, IndexSizes},
};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::HloNum, ops::*, RunStart};
use vstd::prelude::*;

verus! {

/// The index and the two lists of a node of scores.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct IndexTold {
    /// The sizes.
    pub z: IndexSizes,
    /// The index as the scores read it: arguments of the program, or what a store left.
    pub index: IndexArrays,
    /// `[rows]`: how many entries each row may read.
    pub closed: HloMeaning,
    /// Each row's text, by the program's starts.
    pub who: RequestOf,
    /// The codes that the contract lists, as numbers of FP8.
    pub codes: ListMeaning,
    /// The scales that it lists, as numbers of f32.
    pub scales: ListMeaning,
}

impl IndexTold {
    /// The entries of row `i`'s closed blocks.
    pub(crate) open spec fn listed(self, (w, c, i): (RunStart, int, int)) -> ClosedEntries {
        ClosedEntries {
            codes: (self.codes)(w, c, i),
            scales: (self.scales)(w, c, i),
            of: (Element::F8E4M3Fn, Element::F32),
        }
    }

    /// Row `i` has them in its index.
    pub(crate) open spec fn row_told(self, (w, c, i): (RunStart, int, int)) -> bool {
        let given = self.listed((w, c, i));
        &&& index_has(self.z, self.index, (w, c), (self.who)(w, i), given)
        &&& index_at((self.closed)(w), c, i) == HloNum::Int(given.codes.len() as int)
    }
}

/// **Each row that node `b` is asked for has its entries**, on chip `c`.
#[verifier::opaque]
pub(crate) open spec fn index_told(u: Lowered, b: int, x: IndexTold, c: int) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) ==> x.row_told((u.start(r), c, i))
}

/// An index that lies in memory before the launch, in the same words.
pub(crate) open spec fn told_by_memory(x: IndexLies) -> IndexTold {
    IndexTold {
        z: x.z,
        index: x.index,
        closed: x.closed,
        who: x.who,
        codes: x.listed_codes(),
        scales: x.listed_scales(),
    }
}

/// **It is told where the launch's tables are right** and each row is one of them.
pub(crate) proof fn lemma_told_by_memory(u: Lowered, b: int, x: IndexLies, c: int)
    requires
        x.fits() && x.lies(u, c),
        forall|r: ProgramLaunch, i: int|
            u.happened(r) && #[trigger] u.item(r, i) ==> 0 <= i < x.rows && x.tables.sound(
                r.m0,
                r.args,
            ) && x.tables.has_row(r.m0, r.args, i, (x.who)(u.start(r), i)),
    ensures
        index_told(u, b, told_by_memory(x), c),
{
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) implies told_by_memory(x).row_told((u.start(r), c, i)) by {
        assert(u.item(r, i));
        lemma_index_read(u, x, c, (r, i));
    }
    reveal(index_told);
}

} // verus!
