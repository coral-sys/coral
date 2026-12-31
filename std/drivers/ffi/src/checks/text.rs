//! **A text as bytes** ([`RawText`]): a name out of a file or of the environment, which need not be
//! UTF-8.
use vstd::prelude::*;

verus! {

/// A text as bytes.
#[derive(Debug, PartialEq, Eq)]
pub struct RawText(pub Vec<u8>);

impl RawText {
    /// **Whether both have the same bytes.**
    pub fn same(&self, other: &RawText) -> (r: bool)
        ensures
            r == (self.0@ == other.0@),
    {
        if self.0.len() != other.0.len() {
            return false;
        }
        let mut i: usize = 0;
        while i < self.0.len()
            invariant
                i <= self.0@.len() == other.0@.len(),
                forall|k: int| 0 <= k < i ==> self.0@[k] == other.0@[k],
            decreases self.0@.len() - i,
        {
            if self.0[i] != other.0[i] {
                return false;
            }
            i += 1;
        }
        proof {
            assert(self.0@ =~= other.0@);
        }
        true
    }
}

} // verus!
