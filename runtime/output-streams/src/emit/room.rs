//! When an emitter takes no further request: what `Busy` from `Emitter::admit` means.
use super::Emitter;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;

verus! {

impl<S, W> Emitter<S, W> {
    /// The emitter takes no further request: at least as many requests are live as it was made for,
    /// or its ids are used up.
    #[verifier::opaque]
    pub open spec fn cannot_admit(&self) -> bool {
        ||| self.next_id() == u64::MAX
        ||| exists|ids: Set<u64>| #[trigger]
            ids.len() >= self.numbers().max_live_requests && forall|i: u64| #[trigger]
                ids.contains(i) ==> self.request_is_served(ReqId(i))
    }

    /// An emitter with as many requests as it has room for, or with no id left, is full.
    pub(super) proof fn lemma_full(&self)
        requires
            self.live_requests@.len() >= self.cap || self.next == u64::MAX,
        ensures
            self.cannot_admit(),
    {
        reveal(Emitter::cannot_admit);
        let ids = self.live_requests@.dom();
        assert(ids.len() == self.live_requests@.len());
        assert(forall|i: u64| #[trigger] ids.contains(i) ==> self.request_is_served(ReqId(i)));
    }
}

} // verus!
