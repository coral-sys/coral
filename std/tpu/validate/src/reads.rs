//! **What holds before a value**: the tags of all values before it, and how many numbers a point of
//! a value has.
#[cfg(verus_keep_ghost)]
use crate::tags::*;
use coral_tpu_program::lines::*;
use vstd::prelude::*;

verus! {

/// The tags of the values before `v` stand.
#[verifier::opaque]
pub(crate) open(crate) spec fn stand_below(
    t: ProgramText,
    d: ProgramText,
    tags: Seq<Option<Tag>>,
    v: int,
) -> bool {
    &&& tags.len() == t.values@.len()
    &&& forall|u: int|
        0 <= u < v && u < tags.len() && #[trigger] tags[u] is Some ==> tag_stands(
            t,
            d,
            tags,
            u,
            tags[u]->0,
        )
}

pub(crate) fn own_width(t: &ProgramText, v: usize) -> (r: usize)
    requires
        v < t.values@.len(),
    ensures
        r == width_of(*t, v as int) || r == 0,
{
    let n = t.values[v].shape.len();
    if n < 1000 {
        n + 1
    } else {
        0
    }
}

} // verus!
