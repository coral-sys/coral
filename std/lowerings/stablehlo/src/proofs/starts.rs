//! **What a chip was given and what the memory has make one start** (`lemma_one_start`). The
//! statement begins at a memory (`world`), the compiler's sentence at the bytes that each chip was
//! given (`given_world`). If each chip was given the memory's bytes, the two are one, at every chip
//! and at every index: where a chip has no element both say that nothing is known (`has_place`).
//! So whoever goes from one to the other opens neither.
#[cfg(verus_keep_ghost)]
use crate::meaning::believed::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::border::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::RunsOwn;
#[cfg(verus_keep_ghost)]
use crate::proofs::module::own_types_are;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::Launch;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
use vstd::prelude::*;

verus! {

/// The types of what the first chip takes, one after another.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn kinds_taken(p: Program) -> Seq<Ty> {
    let arrays = taken_arrays(p);
    those_on(arrays, 0).map_values(|t: int| own_type(arrays[t]))
}

/// Element `i` of input `v` of chip `c` has the bytes that the memory has for it.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn given_there(
    p: Program,
    at: (Launch, Args, Mem),
    takes: Seq<ChipHolds>,
    c: int,
    v: int,
    i: HloIndex,
) -> bool {
    let t = those_on(taken_arrays(p), c)[v];
    let a = taken_arrays(p)[t];
    element_bytes(
        at.2,
        taken_at(p, at.0, at.1, at.2, t)->0,
        a.ty.element,
        flat(a.ty.shape, whole_index(a, p.chips as int, c, i)),
    ) == Some(bytes_at(takes[c].arrays[v].bytes, a.ty.element, flat(own_type(a).shape, i)))
}

/// **Each chip was given the memory's bytes**, element by element of what it has of each array, and
/// takes arrays of the first chip's types.
#[verifier::opaque]
pub open spec fn chips_given(p: Program, at: (Launch, Args, Mem), takes: Seq<ChipHolds>) -> bool {
    let kinds = kinds_taken(p);
    &&& forall|c: int| 0 <= c < p.chips ==> #[trigger] own_types_are(taken_arrays(p), c, kinds)
    &&& forall|c: int, v: int, i: HloIndex|
        0 <= v < kinds.len() && has_place(p.chips, kinds[v].shape, c, i) ==> #[trigger] given_there(
            p,
            at,
            takes,
            c,
            v,
            i,
        )
}

/// **The two starts are one**, if each chip was given the memory's bytes.
pub proof fn lemma_one_start(
    p: Program,
    rd: ByteReading,
    at: (Launch, Args, Mem),
    takes: Seq<ChipHolds>,
    own: RunsOwn,
)
    requires
        chips_given(p, at, takes),
    ensures
        world(p, rd, at.0, at.1, at.2, false, own) == given_world(p, rd, takes, own),
{
    let (arrays, kinds) = (taken_arrays(p), kinds_taken(p));
    let (w, w2) = (world(p, rd, at.0, at.1, at.2, false, own), given_world(p, rd, takes, own));
    reveal(world);
    reveal(given_world);
    assert forall|v: int| 0 <= v < kinds.len() implies w.inputs[v] == w2.inputs[v] by {
        assert forall|c: int, i: HloIndex| #[trigger]
            (w.inputs[v])(c, i) == (w2.inputs[v])(c, i) by {
            if 0 <= c < p.chips {
                let a = arrays[those_on(arrays, c)[v]];
                assert(own_type(a) == kinds[v]) by {
                    reveal(chips_given);
                    assert(own_types_are(arrays, c, kinds));
                    reveal(own_types_are);
                }
                assert(a.ty.element == kinds[v].element);
                if has_place(p.chips, kinds[v].shape, c, i) {
                    assert(given_there(p, at, takes, c, v, i)) by {
                        reveal(chips_given);
                    }
                }
            }
        }
        assert(w.inputs[v] =~= w2.inputs[v]);
    }
    assert(w.inputs =~= w2.inputs);
    assert(w.decode =~= (|e: Element, n: int| (w2.decode)(e, n)));
    assert(w.decode =~= w2.decode);
}

} // verus!
