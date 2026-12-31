//! **Which host memory was given** ([`HostGiven`]), kept as a few joined spans, so that a new slot
//! is compared with the spans and not with every slot before it. The arena checks the slots of all
//! handles together with it, and a backend its own slots.
#[cfg(verus_keep_ghost)]
use super::{apart_from, offsets_apart};
use crate::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use crate::plugin::spans::clear_of;
use crate::plugin::spans::JoinedSpans;
use vstd::prelude::*;

verus! {

/// The spans have range `r`. The host device ids name one memory, so all ranges have device id 0
/// here.
spec fn in_one_memory(s: (u64, u64, u64), r: DevRange) -> bool {
    s.0 == 0 && s.1 == r.base() && s.2 == r.base() + r.len()
}

/// **The host ranges that were given, in their order**, freed ones too.
pub struct HostGiven {
    spans: JoinedSpans,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    given: Ghost<Seq<DevRange>>,
}

impl HostGiven {
    /// The ranges.
    pub closed spec fn given(&self) -> Seq<DevRange> {
        self.given@
    }

    /// The spans are of them.
    pub closed spec fn wf(&self) -> bool {
        &&& self.spans.wf() && self.spans.ranges().len() == self.given@.len()
        &&& forall|i: int|
            0 <= i < self.given@.len() ==> in_one_memory(
                #[trigger] self.spans.ranges()[i],
                self.given@[i],
            )
    }

    /// Nothing was given. `grain`: that of the slots to come ([`JoinedSpans::none`]).
    pub fn none(grain: u64) -> (g: HostGiven)
        ensures
            g.wf() && g.given() == Seq::<DevRange>::empty(),
    {
        HostGiven { spans: JoinedSpans::none(grain), given: Ghost(Seq::empty()) }
    }

    /// **Adds the range `r` if it meets none that was given**, whatever device ids the two have.
    /// `false`: it may meet one, and nothing changed.
    pub fn add(&mut self, r: &DevRange) -> (added: bool)
        requires
            old(self).wf() && r.base() + r.len() <= u64::MAX,
        ensures
            final(self).wf(),
            added ==> apart_from(old(self).given(), *r) && final(self).given() == old(
                self,
            ).given().push(*r),
            !added ==> final(self).given() == old(self).given(),
    {
        let (base, end) = (r.base_addr(), r.base_addr() + r.length());
        if !self.spans.meets_none(0, base, end) {
            return false;
        }
        assert(apart_from(self.given@, *r)) by {
            reveal(apart_from);
            assert forall|i: int| 0 <= i < self.given@.len() implies offsets_apart(
                #[trigger] self.given@[i],
                *r,
            ) by {
                assert(in_one_memory(self.spans.ranges()[i], self.given@[i]));
                assert(clear_of(self.spans.ranges()[i], (0, base, end)));
            }
        }
        self.spans.join(0, base, end);
        self.given = Ghost(self.given@.push(*r));
        true
    }
}

} // verus!
