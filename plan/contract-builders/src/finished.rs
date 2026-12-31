//! **What the checks of a finished contract found true of it**: each of them promises its own rule,
//! and [`Builder::finish`] says them all, by one word.
#[cfg(verus_keep_ghost)]
use crate::across::{held_by, launches_fit};
#[cfg(verus_keep_ghost)]
use crate::carry::carries_end;
#[cfg(verus_keep_ghost)]
use crate::checks::{event_inside, indexes_bounded, is_near};
use crate::contract::Builder;
#[allow(unused_imports)]
use crate::contract::BuiltContract;
#[cfg(verus_keep_ghost)]
use crate::order::{all_given, all_read, all_shown, all_written, as_declared, none_spoiled};
#[cfg(verus_keep_ghost)]
use crate::rows_told::{list_is_told, rows_are_live};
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
        let (c, es, gpus) = (k.contract, k.contract.events@, self.gpu.of as int);
        let held = held_by(k.buffers@, gpus, k.idle@);
        let only = if self.ranks.over {
            None
        } else {
            Some(self.gpu.this)
        };
        &&& launches_fit(es, held, self.once_facts@)
        &&& all_shown(es, held)
        &&& crate::order::all_used(es, held)
        &&& all_given(es, k.buffers@, gpus, k.idle@, only)
        &&& none_spoiled(es, k.buffers@, gpus)
        &&& as_declared(self.asked.params@) ==> all_written(c)
        &&& indexes_bounded(c, k.once as int)
        &&& forall|e: int|
            0 <= e < es.len() ==> event_inside(k.buffers@, self.gpu.of, #[trigger] es[e])
        &&& forall|i: int|
            0 <= i < self.near@.len() ==> is_near(#[trigger] self.near@[i], es, self.lives@)
        &&& carries_end(c)
        &&& rows_are_live(c, self.stores@, self.rows_by@, self.lives@)
        &&& forall|i: int|
            0 <= i < self.rows_by@.len() ==> list_is_told(
                c,
                #[trigger] self.rows_by@[i],
                self.lives@,
            )
        &&& is_formed(c, k.ops@)
        &&& crate::used::all_used(c, k.buffers@, !self.ranks.over)
        &&& all_read(es, c.inputs@)
    }
}

} // verus!
