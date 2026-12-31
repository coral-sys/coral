//! **The session's prefix cache** ([`Decides`]): the policy that says which kind of tree it is, and
//! the cache, once there is one. Only the clauses that ask the cache have to speak of it.
use coral_runtime_execution::session::control::prefix_cache::asks::SessionPrefixCache;
use coral_runtime_execution::session::control::prefix_cache::tiered_marks::TieredMarks;
use coral_runtime_execution::session::control::prefix_cache::transfers::HostCache;
use coral_runtime_execution::session::control::{SessionName, PageReusePolicy};
use vstd::prelude::*;

verus! {

/// A policy with the session's cache by marks, once there is one.
pub struct Decides<P: PageReusePolicy> {
    /// The policy.
    pub(super) policy: P,
    /// The cache. `None`: none was made, or this session can have none.
    pub(super) cache: Option<SessionPrefixCache<TieredMarks<P::CacheMarks>>>,
    /// The places in the host's memory for what it keeps, and the copies there and back. `None`:
    /// the start asked for none.
    pub(super) host_cache: Option<HostCache>,
}

impl<P: PageReusePolicy> Decides<P> {
    /// Its cache is right, and so is what it says of the host's memory, in the session with these
    /// ghost names.
    pub closed spec fn inv(&self, session: SessionName) -> bool {
        (self.cache matches Some(a) ==> a.inv(session)) && (self.host_cache matches Some(f)
            ==> f.inv())
    }

    /// It is right when these two are.
    pub(super) proof fn lemma_cache(&self, session: SessionName)
        ensures
            self.inv(session) == ((self.cache matches Some(a) ==> a.inv(session)) && (
            self.host_cache matches Some(f) ==> f.inv())),
    {
    }

    /// No cache yet.
    pub(super) fn fresh(config: P::Config, session: Ghost<SessionName>) -> (p: Self)
        ensures
            p.inv(session@) && p.host_cache is None,
    {
        Decides { policy: P::fresh(config), cache: None, host_cache: None }
    }
}

} // verus!
