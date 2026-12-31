//! **The tokens already delivered to the client of a later run**, read off the run's live steps:
//! the tokens at its root, and whether the run has still to take some of them in.
use super::{Lineage, StepHandle};
#[cfg(verus_keep_ghost)]
use super::*;
use vstd::prelude::*;

verus! {

impl Lineage {
    /// The bytes of the tokens delivered to the client before the later run that `t` is the root
    /// of. `None`: it is no such root.
    pub fn delivered_tokens(&self, t: &StepHandle) -> (w: Option<&[u8]>)
        requires
            self.inv(),
        ensures
            w matches Some(w) ==> self.fact(*t) matches Some(f) && f.step is None && f.delivered
                == w@,
            w is None ==> (self.fact(*t) matches Some(f) ==> f.delivered == Seq::<u8>::empty()),
    {
        let _ = self.find(t)?;
        match self.slots.delivered_tokens(t.slot) {
            Some(w) => Some(w.as_slice()),
            None => None,
        }
    }

    /// The run of the live step or root `t` has still to take in tokens delivered to its client.
    pub fn owes(&self, t: &StepHandle) -> (b: bool)
        requires
            self.inv(),
        ensures
            self.fact(*t) matches Some(f) ==> b == f.owes,
    {
        match self.find(t) {
            Some(x) => x.owes,
            None => false,
        }
    }

    /// The first `hi` of the delivered tokens that `root` has are all of them.
    pub(crate) fn delivered_ends_at(&self, root: &StepHandle, hi: u32) -> (b: bool)
        requires
            self.inv(),
        ensures
            self.fact(*root) matches Some(f) ==> b == (hi * self.width() == f.delivered.len()),
    {
        let n = match self.delivered_tokens(root) {
            Some(w) => w.len(),
            None => 0,
        };
        match (hi as usize).checked_mul(self.schema.input_form.width) {
            Some(m) => m == n,
            None => false,
        }
    }
}

} // verus!
