//! **Which kept states are worth their place** ([`StateOrder`]): what the engine asks the policy
//! that provides the prefix cache's tree, and what it tells it. All of it is advice, and no answer
//! has a promise. The engine looks up each state that is named before it frees its unit, so a bad
//! order costs tokens that run again, and never a wrong answer.
use super::CachedPageId;
use vstd::prelude::*;

verus! {

/// **The two names of a kept state**: the step that it follows, and the unit that holds it. Two
/// request slots may each have kept a state after the same step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateName {
    /// The step's number.
    pub step: u64,
    /// The unit, as it was reported when the state was kept.
    pub unit: usize,
}

/// **How far a later state is searched for**, in pages. The program that starts the server sets
/// these values. They are advice: they decide which tokens run again, and no answer.
#[derive(Clone, Copy)]
pub struct LookBack {
    /// If no intermediate checkpoints are kept, a state is freed for a later one that is at most
    /// this many pages after it.
    pub max_pages_back: usize,
    /// One call looks through at most this many pages, over all the ways that wait
    /// ([`StateOrder::next_needless`]), since a launch may be waiting for it.
    pub max_pages_per_call: usize,
    /// The windowed pages before the end of a token sequence's last prompt are copied to the host's
    /// memory too, and those before the ends of its earlier prompts are given up.
    pub prompt_ends_offloaded: bool,
}

/// Which kept states may be freed for another one.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MayGive {
    /// Only intermediate ones, before a later state of their token sequence.
    Intermediate,
    /// These, and those that are in the host's memory too: a request that continues from one has it
    /// restored.
    Copied,
    /// Any.
    Any,
}

/// **The order of the kept states.** The engine reports which states are kept and freed, and asks
/// which to free next. With the question it passes what it knows: whether a state exists, whether
/// it could be freed at once, whether it is in the host's memory too, and whether only one way
/// leads from one mark to another. The order forgets a state when it names it, so that none is
/// named twice.
pub trait StateOrder: Sized {
    /// The token sequence of the request in slot `request_slot` has its last state after step
    /// `step`, or has none. Its prompt has its last state after page number `last`.
    fn begins(&mut self, request_slot: usize, step: Option<u64>, last: usize);

    /// Page number `k` of `list`, the pages of `request_slot` in the first store, was inserted into
    /// the tree with the state `of`. `parts`: other token sequences diverge from this one there.
    fn came(&mut self, request_slot: usize, of: StateName, list: &[u32], k: usize, parts: bool);

    /// The page with the state `of` was not inserted into the tree, so no lookup finds it.
    fn state_not_cached(&mut self, of: StateName);

    /// A lookup found that a request can begin after the state after step `step`, or a request
    /// begins there.
    fn used(&mut self, step: u64);

    /// The next state that serves nobody any more. `first`: a new search begins. `only_way` tells
    /// whether only one way leads from a mark to a later page.
    fn next_needless<F: Fn(CachedPageId, CachedPageId) -> bool>(
        &mut self,
        first: bool,
        only_way: F,
    ) -> (of: Option<StateName>)
        requires
            forall|a: CachedPageId, b: CachedPageId| #[trigger] only_way.requires((a, b)),
    ;

    /// The next state to free for another one. `may`: which ones. `rests`: its unit would be
    /// free at once. `in_host_cache`: the state at that mark is in the host's memory too.
    fn next_to_give<R: Fn(StateName) -> bool, F: Fn(CachedPageId) -> bool>(
        &mut self,
        may: MayGive,
        rests: R,
        in_host_cache: F,
    ) -> (of: Option<StateName>)
        requires
            forall|a: StateName| #[trigger] rests.requires((a,)),
            forall|a: CachedPageId| #[trigger] in_host_cache.requires((a,)),
    ;

    /// A search is over: the states for which `stays` is false were freed with their pages.
    fn forget_removed_states<S: Fn(StateName) -> bool>(&mut self, stays: S)
        requires
            forall|a: StateName| #[trigger] stays.requires((a,)),
    ;

    /// How many states exist and are not in the host's memory too, of those that no later state of
    /// their token sequence follows or where token sequences diverge.
    fn alone<S: Fn(StateName) -> bool, F: Fn(CachedPageId) -> bool>(
        &self,
        stays: S,
        in_host_cache: F,
    ) -> (n: usize)
        requires
            forall|a: StateName| #[trigger] stays.requires((a,)),
            forall|a: CachedPageId| #[trigger] in_host_cache.requires((a,)),
    ;

    /// How many states were named to be freed while the host's memory had no copy of them
    /// ([`StateOrder::next_to_give`]). A request that continues from one runs its tokens again. For
    /// a server's counters.
    fn evicted_without_offload(&self) -> (n: u64);
}

/// An order that knows no state and names none.
pub struct NoStateOrder;

impl StateOrder for NoStateOrder {
    fn begins(&mut self, _request_slot: usize, _step: Option<u64>, _last: usize) {
    }

    fn came(
        &mut self,
        _request_slot: usize,
        _of: StateName,
        _list: &[u32],
        _k: usize,
        _parts: bool,
    ) {
    }

    fn state_not_cached(&mut self, _of: StateName) {
    }

    fn used(&mut self, _step: u64) {
    }

    fn next_needless<F: Fn(CachedPageId, CachedPageId) -> bool>(
        &mut self,
        _first: bool,
        _only_way: F,
    ) -> (of: Option<StateName>) {
        None
    }

    fn next_to_give<R: Fn(StateName) -> bool, F: Fn(CachedPageId) -> bool>(
        &mut self,
        _may: MayGive,
        _rests: R,
        _in_host_cache: F,
    ) -> (of: Option<StateName>) {
        None
    }

    fn forget_removed_states<S: Fn(StateName) -> bool>(&mut self, _stays: S) {
    }

    fn alone<S: Fn(StateName) -> bool, F: Fn(CachedPageId) -> bool>(
        &self,
        _stays: S,
        _in_host_cache: F,
    ) -> (n: usize) {
        0
    }

    fn evicted_without_offload(&self) -> (n: u64) {
        0
    }
}

} // verus!
