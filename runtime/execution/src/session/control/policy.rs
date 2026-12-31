//! The trait that chooses a session's prefix cache.
use super::marks::PrefixMarks;
#[cfg(verus_keep_ghost)]
use super::marks::PrefixMarkFacts;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::StepFact;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::cached::CachedPages;
use vstd::prelude::*;
use vstd::resource::Loc;

verus! {

/// **The kind of prefix cache that a session has**: a tree of marks over the pages of the request
/// slots, checked by Verus ([`PrefixMarks`]). The policy holds no pages and decides nothing: the
/// engine queries the tree (`prefix_cache::asks`), and the session decides when.
///
/// The `ensures` mean nothing for code that Verus did not check. So every `impl` of this trait must
/// be inside `verus!`, in a crate that Verus verifies. The project's lint refuses any other, as for
/// every trait with a contract.
pub trait PageReusePolicy: Sized {
    /// What it is built from.
    type Config;

    /// Its tree of marks. `NoMarks`: no prefix cache.
    type CacheMarks: PrefixMarks;

    /// The policy of a new session.
    fn fresh(config: Self::Config) -> (p: Self);

    /// An empty tree of marks over one store, for the run `run`. `bytes`: the number of tokens in a
    /// page. `None`: this policy has no prefix cache, or a page has no tokens.
    fn marks(&self, bytes: usize, run: Ghost<Loc>) -> (t: Option<Self::CacheMarks>)
        ensures
            t matches Some(t) ==> t.inv() && t.run() == run@ && t.stores_per_mark() == 1
                && t.page_token_bytes() == bytes && t.evicted_count() == 0 && t.cached(0)
                == CachedPages::empty() && t.marks_by_page() == Map::<int, PrefixMarkFacts>::empty()
                && forall|f: StepFact| !#[trigger] t.kept(f),
    ;
}

} // verus!
