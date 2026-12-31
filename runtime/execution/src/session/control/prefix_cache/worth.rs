//! **States give their places on the card** ([`needless_go`], [`evict_states_for_places`]): a
//! request goes on after a page only from the state after it, and a state is large: a store has a
//! hundred or so, beside many thousand pages. Which of them goes next is advice, of whoever makes
//! the cache's tree ([`StateOrder`]): it names a state, and here that one is looked up and its unit
//! let go. That the cache, the pools and the units still agree afterwards
//! (`PrefixCacheCoordinator::right`) is proved, whatever was named.
use crate::session::control::marks::states::{MayGive, StateName, StateOrder};
use crate::session::control::marks::{CachedPageId, PrefixMarks};
use super::PrefixCacheCoordinator;
#[cfg(verus_keep_ghost)]
use super::maps;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::cached::states_right;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::units_stand;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::ways::{
    lemma_but_itself, lemma_but_twice, lemma_fronts_stay, pools_right,
};
pub use coral_memory_pools::request_slots::{PageToOffer, Stores};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::units::RecurrentStatePool;
use vstd::prelude::*;
use vstd::resource::Loc;

verus! {

/// Every state that the cache has in `now`, it had in `was`.
#[verifier::opaque]
pub open spec fn fewer_states(
    was: Option<RecurrentStatePool>,
    now: Option<RecurrentStatePool>,
) -> bool {
    (was, now) matches (Some(a), Some(b)) ==> forall|n: nat| #[trigger]
        b.claimed(n) ==> a.claimed(n)
}

/// Only states were freed: the request slots, the waiting pages and every store are unchanged.
#[verifier::opaque]
pub open spec fn only_states_freed(was: Stores, now: Stores) -> bool {
    &&& now.inv() && now.unchanged_except(was, -1) && now.request_slot_holders()
        == was.request_slot_holders() && now.marks() == was.marks() && now.next() == was.next()
        && now.count() == was.count()
    &&& forall|e: int| 0 <= e < was.count() ==> #[trigger] now.store(e) == was.store(e)
    &&& units_stand(was.units(), now.units(), -1) && fewer_states(was.units(), now.units())
}

/// `only_states_freed` is transitive.
proof fn lemma_only_states_freed_transitive(a: Stores, b: Stores, c: Stores)
    requires
        only_states_freed(a, b) && only_states_freed(b, c),
    ensures
        only_states_freed(a, c),
{
    reveal(only_states_freed);
    reveal(fewer_states);
    lemma_but_twice(a, b, c, -1, -1);
    if let (Some(u), Some(v), Some(w)) = (a.units(), b.units(), c.units()) {
        w.lemma_but_twice(v, u, -1);
        reveal(RecurrentStatePool::unchanged_except);
        reveal(RecurrentStatePool::no_state_new);
    }
    assert forall|e: int| 0 <= e < a.count() implies #[trigger] c.store(e) == a.store(e) by {
        assert(b.store(e) == a.store(e));
    }
}

/// `only_states_freed` is reflexive.
pub(super) proof fn lemma_only_states_freed_reflexive(a: Stores)
    requires
        a.inv(),
    ensures
        only_states_freed(a, a),
{
    reveal(only_states_freed);
    reveal(fewer_states);
    lemma_but_itself(a);
    if let Some(u) = a.units() {
        u.lemma_itself(-1);
    }
}

impl<C: PrefixMarks> PrefixCacheCoordinator<C> {
    /// The cache's invariants also hold with fewer states: a page may record a state that is gone.
    proof fn lemma_right_with_fewer(&self, was: Stores, now: Stores, run: Loc)
        requires
            self.right(was, run) && only_states_freed(was, now),
        ensures
            self.right(now, run),
    {
        reveal(only_states_freed);
        reveal(fewer_states);
        reveal(states_right);
        reveal(pools_right);
        assert forall|e: int| 0 <= e < was.count() implies #[trigger] now.store(e) == was.store(
            e,
        ) by {}
        lemma_fronts_stay(was, now, self.cache.stores_per_mark(), -1);
    }
}

/// One state was freed.
proof fn lemma_one_state_freed(was: Stores, now: Stores, n: nat)
    requires
        now.inv() && now.unchanged_except(was, -1) && now.request_slot_holders()
            == was.request_slot_holders() && now.marks() == was.marks() && now.next() == was.next(),
        forall|e: int| 0 <= e < was.count() ==> #[trigger] now.store(e) == was.store(e),
        units_stand(was.units(), now.units(), -1),
        (was.units(), now.units()) matches (Some(a), Some(b)) ==> b.fewer_of(a, n),
    ensures
        only_states_freed(was, now),
{
    reveal(only_states_freed);
    reveal(fewer_states);
    reveal(RecurrentStatePool::fewer_of);
    reveal(Stores::slots_unchanged_except);
}

/// Frees the state that `at` names, if it exists.
fn evict_kept_state<C: PrefixMarks>(
    prefix_cache: &PrefixCacheCoordinator<C>,
    s: &mut Stores,
    at: StateName,
    Ghost(run): Ghost<Loc>,
)
    requires
        prefix_cache.right(*old(s), run) && old(s).inv(),
    ensures
        prefix_cache.right(*final(s), run) && only_states_freed(*old(s), *final(s))
            && final(s).inv(),
{
    let ghost was = *s;
    let _went = s.withdraw_offered_state_in(at.step, at.unit);
    proof {
        lemma_one_state_freed(was, *s, at.step as nat);
        prefix_cache.lemma_right_with_fewer(was, *s, run);
    }
}

/// How many states are asked for in one call at most: two for each unit, since the order may name a
/// state that was already freed with its page.
fn most_named(s: &Stores) -> (n: usize)
    requires
        s.inv(),
{
    let all = s.all_units();
    all.saturating_add(all)
}

/// **Frees the states that no request needs any more** ([`StateOrder::next_needless`]). It is
/// called after the launch, once the new pages are in the tree.
pub fn needless_go<C: PrefixMarks>(
    order: &mut C::States,
    prefix_cache: &PrefixCacheCoordinator<C>,
    s: &mut Stores,
    Ghost(run): Ghost<Loc>,
)
    requires
        prefix_cache.right(*old(s), run) && old(s).inv(),
    ensures
        prefix_cache.right(*final(s), run) && final(s).inv() && only_states_freed(
            *old(s),
            *final(s),
        ),
{
    let ghost first = *s;
    proof {
        lemma_only_states_freed_reflexive(first);
    }
    let mut left = most_named(s);
    let mut begins = true;
    while left > 0
        invariant
            prefix_cache.right(*s, run) && s.inv() && only_states_freed(first, *s),
        decreases left,
    {
        left -= 1;
        let next = order.next_needless(
            begins,
            |from: CachedPageId, to: CachedPageId| -> (b: bool)
                requires
                    prefix_cache.cache.inv(),
                { prefix_cache.cache.only_way_to(from, to) },
        );
        begins = false;
        let Some(at) = next else {
            break;
        };
        let ghost mid = *s;
        evict_kept_state(prefix_cache, s, at, Ghost(run));
        proof {
            lemma_only_states_freed_transitive(first, mid, *s);
        }
    }
    let there: &Stores = s;
    order.forget_removed_states(
        |at: StateName| -> (b: bool) { there.state_is_in_state_unit(at.step, at.unit) },
    );
}

/// **`want` places are there**, for states that are to stay or, if the first of `who` says so, for
/// who takes a request slot; or the order names no state any more. One that is named goes only if
/// its unit is free at once. Those go before that serve nobody. The second of `who`: which states
/// may go for it. The record takes none of these places.
pub fn evict_states_for_places<C: PrefixMarks>(
    order: &mut C::States,
    prefix_cache: &PrefixCacheCoordinator<C>,
    s: &mut Stores,
    who: (bool, MayGive),
    want: usize,
    Ghost(run): Ghost<Loc>,
)
    requires
        prefix_cache.right(*old(s), run) && old(s).inv(),
    ensures
        prefix_cache.right(*final(s), run) && final(s).inv() && only_states_freed(
            *old(s),
            *final(s),
        ),
{
    let ghost first = *s;
    let (for_request, may) = who;
    if s.state_places(for_request) >= want {
        proof {
            lemma_only_states_freed_reflexive(first);
        }
        return;
    }
    needless_go(order, prefix_cache, s, Ghost(run));
    let mut left = most_named(s);
    while left > 0 && s.state_places(for_request) < want
        invariant
            prefix_cache.right(*s, run) && s.inv() && only_states_freed(first, *s),
        decreases left,
    {
        left -= 1;
        let there: &Stores = s;
        let next = order.next_to_give(
            may,
            |at: StateName| -> (b: bool) { there.state_rests_at(at.step, at.unit) },
            |at: CachedPageId| -> (b: bool)
                requires
                    prefix_cache.cache.inv(),
                { prefix_cache.cache.has_offloaded_state(at) },
        );
        let Some(at) = next else {
            break;
        };
        if !s.state_rests_at(at.step, at.unit) {
            // Whatever the order named, freeing a state that is about to be read makes no place.
            continue;
        }
        let ghost mid = *s;
        evict_kept_state(prefix_cache, s, at, Ghost(run));
        proof {
            lemma_only_states_freed_transitive(first, mid, *s);
        }
    }
}

/// How many states exist only on the GPU, among those at the end of a conversation or where token
/// sequences diverge ([`StateOrder::alone`]). If such a state is freed before it is copied, a
/// request that needs it runs its tokens again.
pub fn device_only_state_count<C: PrefixMarks>(
    order: &C::States,
    prefix_cache: &PrefixCacheCoordinator<C>,
    s: &Stores,
    Ghost(run): Ghost<Loc>,
) -> (n: usize)
    requires
        prefix_cache.right(*s, run) && s.inv(),
{
    order.alone(
        |at: StateName| -> (b: bool) { s.state_is_in_state_unit(at.step, at.unit) },
        |at: CachedPageId| -> (b: bool)
            requires
                prefix_cache.cache.inv(),
            { prefix_cache.cache.has_offloaded_state(at) },
    )
}

} // verus!
pub use which::StateEviction;

/// Which states a caller asks to free.
mod which {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Which states to free.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StateEviction {
    /// Those that no request needs any more.
    Needless,
    /// The oldest ones, until this many places are free for states to keep.
    ForStates(usize),
    /// The same of those on the way alone, for states on the way.
    ForIntermediateStates(usize),
    /// The same of these and of those that lie in the host's memory too, for the steps of a record
    /// that may not count.
    ForProposed(usize),
    /// The oldest one, if a request that takes a request slot finds no unit.
    ForRequestSlot,
}

} // verus!
}

#[cfg(test)]
#[path = "worth_tests.rs"]
pub(super) mod tests;
