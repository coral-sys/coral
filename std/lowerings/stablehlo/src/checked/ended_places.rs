//! **The note of the places of listed rows** (`crate::emit::ended_places`): which value is, for
//! each entry of the host's list, the block that the entry's row ends.
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::num::range;
#[cfg(verus_keep_ghost)]
use crate::proofs::listed_places::ended_places_by;
use vstd::prelude::*;

verus! {

/// `value` is, for each entry of the list `which`, the number of the block of `block` positions
/// that the named row ends by its slot of `slots`; below 0 where it ends none or no row is named.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EndedPlacesNote {
    /// The slot of each row of the step.
    pub slots: Val,
    /// The row that each entry names, or -1.
    pub which: Val,
    /// Positions of a block.
    pub block: u64,
    /// The places.
    pub value: Val,
}

impl EndedPlacesNote {
    /// The type of the places: the slots', one for each entry.
    pub(crate) open spec fn ty(self, b: ModuleValues) -> Ty {
        Ty { element: b.ty(self.slots).element, shape: b.ty(self.which).shape }
    }

    /// The note is true of a module with these values.
    #[verifier::opaque]
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        let t = self.ty(b);
        &&& b.has(self.slots) && b.has(self.which) && b.has(self.value)
        &&& t.element is I32 || t.element is I64
        &&& t.shape.len() == 1 && b.ty(self.slots).shape.len() == 1 && b.ty(self.slots).shape[0] > 0
        &&& b.ty(self.which).element is I32 && b.ty(self.value) == t
        &&& 0 < self.block <= i32::MAX
        &&& (b.m)(self.value) == ended_places_by(
            ((b.m)(self.slots), (b.m)(self.which)),
            t,
            self.block as i64,
        )
    }

    /// It stays true while the module grows.
    pub(crate) proof fn lemma_kept(self, now: ModuleValues, was: ModuleValues)
        requires
            self.holds(was) && now.keep(was),
        ensures
            self.holds(now),
    {
        reveal(EndedPlacesNote::holds);
        reveal(ModuleValues::keep);
    }
}

} // verus!
