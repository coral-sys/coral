//! Sizes that a text reckons from constants, and a call of a library, which has no grid.
use crate::contract::{Builder, LaunchBuild, LaunchRef, NamedSlot};
use crate::num::*;
use crate::said::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

impl Builder {
    /// `x` as a size of the text; refused where it is none.
    pub fn counted<A: IntoNum>(&mut self, x: A) -> (r: usize)
        ensures
            always(x, r as int) || final(self).is_refused(),
            final(self).said() == old(self).said(),
            final(self).ok() ==> old(self).ok(),
    {
        proof {
            reveal(always::<usize>);
        }
        let n = x.num();
        if let Some(why) = n.why() {
            self.refuse(why);
            return 0;
        }
        match n.size() {
            Some(k) => {
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    x.val(m, args, pt) == Some(k as int) by {
                    assert(n.says(m, args, pt) == x.val(m, args, pt));
                }
                k
            },
            None => {
                self.refuse("a size of the contract is below 0, or does not fit 64 bits");
                0
            },
        }
    }

    /// One more event with one call of the library's `build`: it has no grid and no block.
    pub fn call(&mut self, build: &LaunchBuild, slots: Vec<NamedSlot>) -> (r: LaunchRef)
        ensures
            r.event == old(self).said().contract.events.len(),
            final(self).ok() ==> old(self).ok() && build.block is None && all_given(
                words_given(slots@),
                *build,
            ) && forall|j: int|
                0 <= j < slots@.len() ==> (#[trigger] slots@[j]).given().views_fine(),
            final(self).ok() ==> final(self).said() == launched(
                old(self).said(),
                event_of(old(self).said().gpu, Seq::empty(), *build, slots@),
                *build,
            ),
    {
        if build.block.is_some() {
            self.refuse("a kernel is launched over a grid, `launch([..], build { .. })`");
        }
        self.launch(Vec::new(), build, slots)
    }
}

} // verus!
