//! **What the checks of a finished contract found true of it**: each of them promises its own rule,
//! and [`Builder::finish`] says them all, by one word.
#[cfg(verus_keep_ghost)]
use crate::carry::carries_end;
use crate::contract::Builder;
#[allow(unused_imports)]
use crate::contract::BuiltContract;
#[cfg(verus_keep_ghost)]
use crate::order::{all_read, all_written, as_declared};
#[cfg(verus_keep_ghost)]
use crate::shape::is_formed;
use vstd::prelude::*;

verus! {

impl Builder {
    /// **What `finish` found true of the contract `k`, beside what its promise says in words of its
    /// own.** In this order: the launches fit together, by what each buffer holds before the first
    /// of them; every buffer that a launch touches is one that its views show, each is used, and
    /// each is given what stands there; nobody writes over what is still wanted; what the outputs
    /// show is written; the words by which an input or an output finds its elements are bounded by
    /// facts; each pointer starts inside its buffer; a pool that a build reaches by 32 bits is no
    /// larger; an item goes on from a node that there is; the rows that a launch reads by a list
    /// are the live ones; boxes, operations and items are formed as the core takes them; no input,
    /// value or buffer is there for nothing; and an old value that is an input is read before it is
    /// lost.
    // verus-lint: allow(no-new-open-spec): what the promise of `finish` says, which a reader of a contract reads
    #[verifier::opaque]
    pub open(crate) spec fn found_right(self, k: BuiltContract) -> bool {
        let (c, es) = (k.contract, k.contract.events@);
        &&& self.launches_right(c)
        &&& as_declared(self.asked.params@) ==> all_written(c)
        &&& carries_end(c)
        &&& is_formed(c, k.ops@)
        &&& crate::used::all_used(c, k.buffers@, !self.ranks.over)
        &&& all_read(es, c.inputs@)
    }
}

} // verus!
