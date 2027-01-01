//! **States give their places on the card** ([`needless_go`], [`evict_states_for_places`]): a
//! request goes on after a page only from the state after it, and a state is large: a store has a
//! hundred or so, beside many thousand pages. Which of them goes next is advice, of whoever makes
//! the cache's tree ([`StateOrder`]): it names a state, and here that one is looked up and its unit
//! let go. That the cache and the units still agree afterwards
//! (`PrefixCacheCoordinator::states_kept`) is proved, whatever was named.
use crate::session::control::marks::states::{MayGive, StateName, StateOrder};
use crate::session::control::marks::{CachedPageId, PrefixMarks};
use super::PrefixCacheCoordinator;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::cached::states_right;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{
    lemma_same_slots_itself, lemma_same_slots_twice, same_slots, units_stand,
};
pub use coral_memory_pools::request_slots::{PageToOffer, StateUnits, Stores};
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

/// Only states were freed: the units stand as they were, every request slot keeps its unit, and the
/// cache has no state that it did not have before.
#[verifier::opaque]
pub open spec fn only_states_freed(was: StateUnits, now: StateUnits) -> bool {
    now.inv() && units_stand(was.units(), now.units(), -1) && same_slots(was.units(), now.units())
        && fewer_states(was.units(), now.units())
}

/// `only_states_freed` is transitive.
proof fn lemma_only_states_freed_transitive(a: StateUnits, b: StateUnits, c: StateUnits)
    requires
        only_states_freed(a, b) && only_states_freed(b, c),
    ensures
        only_states_freed(a, c),
{
    reveal(only_states_freed);
    reveal(fewer_states);
    lemma_same_slots_twice(a.units(), b.units(), c.units());
    if let (Some(u), Some(v), Some(w)) = (a.units(), b.units(), c.units()) {
        w.lemma_but_twice(v, u, -1);
        reveal(RecurrentStatePool::unchanged_except);
        reveal(RecurrentStatePool::no_state_new);
    }
}

/// `only_states_freed` is reflexive.
pub(super) proof fn lemma_only_states_freed_reflexive(a: StateUnits)
    requires
        a.inv(),
    ensures
        only_states_freed(a, a),
{
    reveal(only_states_freed);
    reveal(fewer_states);
    lemma_same_slots_itself(a.units());
    if let Some(u) = a.units() {
        u.lemma_itself(-1);
    }
}

impl<C: PrefixMarks> PrefixCacheCoordinator<C> {
    /// The cache's states are kept with fewer states too: a page may record a state that is gone.
    proof fn lemma_states_kept_with_fewer(&self, was: StateUnits, now: StateUnits)
        requires
            self.states_kept(was.units()) && only_states_freed(was, now),
        ensures
            self.states_kept(now.units()),
    {
        reveal(only_states_freed);
        reveal(fewer_states);
        reveal(states_right);
    }
}

/// One state was freed.
proof fn lemma_one_state_freed(was: StateUnits, now: StateUnits, n: nat)
    requires
        now.inv() && units_stand(was.units(), now.units(), -1) && same_slots(
            was.units(),
            now.units(),
        ),
        (was.units(), now.units()) matches (Some(a), Some(b)) ==> b.fewer_of(a, n),
    ensures
        only_states_freed(was, now),
{
    reveal(only_states_freed);
    reveal(fewer_states);
    reveal(RecurrentStatePool::fewer_of);
}

/// Frees the state that `at` names, if it exists.
fn evict_kept_state<C: PrefixMarks>(
    prefix_cache: &PrefixCacheCoordinator<C>,
    u: &mut StateUnits,
    at: StateName,
)
    requires
        prefix_cache.states_kept(old(u).units()) && old(u).inv(),
    ensures
        prefix_cache.states_kept(final(u).units()) && only_states_freed(*old(u), *final(u))
            && final(u).inv(),
{
    let ghost was = *u;
    let _went = u.withdraw_offered_state_in(at.step, at.unit);
    proof {
        lemma_one_state_freed(was, *u, at.step as nat);
        prefix_cache.lemma_states_kept_with_fewer(was, *u);
    }
}

/// How many states are asked for in one call at most: two for each unit, since the order may name a
/// state that was already freed with its page.
fn most_named(u: &StateUnits) -> (n: usize)
    requires
        u.inv(),
{
    let all = u.all_units();
    all.saturating_add(all)
}

/// **Frees the states that no request needs any more** ([`StateOrder::next_needless`]). It is
/// called after the launch, once the new pages are in the tree. `s`: the stores that the cache is
/// right for; they do not change.
pub fn needless_go<C: PrefixMarks>(
    order: &mut C::States,
    prefix_cache: &PrefixCacheCoordinator<C>,
    u: &mut StateUnits,
    Ghost(s): Ghost<Stores>,
    Ghost(run): Ghost<Loc>,
)
    requires
        prefix_cache.right(s, run) && prefix_cache.states_kept(old(u).units()) && old(u).inv(),
    ensures
        prefix_cache.states_kept(final(u).units()) && final(u).inv() && only_states_freed(
            *old(u),
            *final(u),
        ),
{
    let ghost first = *u;
    proof {
        lemma_only_states_freed_reflexive(first);
    }
    let mut left = most_named(u);
    let mut begins = true;
    while left > 0
        invariant
            prefix_cache.right(s, run) && prefix_cache.states_kept(u.units()) && u.inv()
                && only_states_freed(first, *u),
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
        let ghost mid = *u;
        evict_kept_state(prefix_cache, u, at);
        proof {
            lemma_only_states_freed_transitive(first, mid, *u);
        }
    }
    let there: &StateUnits = u;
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
    u: &mut StateUnits,
    who: (bool, MayGive),
    want: usize,
    Ghost(s): Ghost<Stores>,
    Ghost(run): Ghost<Loc>,
)
    requires
        prefix_cache.right(s, run) && prefix_cache.states_kept(old(u).units()) && old(u).inv(),
    ensures
        prefix_cache.states_kept(final(u).units()) && final(u).inv() && only_states_freed(
            *old(u),
            *final(u),
        ),
{
    let ghost first = *u;
    let (for_request, may) = who;
    if u.state_places(for_request) >= want {
        proof {
            lemma_only_states_freed_reflexive(first);
        }
        return;
    }
    needless_go(order, prefix_cache, u, Ghost(s), Ghost(run));
    let mut left = most_named(u);
    while left > 0 && u.state_places(for_request) < want
        invariant
            prefix_cache.right(s, run) && prefix_cache.states_kept(u.units()) && u.inv()
                && only_states_freed(first, *u),
        decreases left,
    {
        left -= 1;
        let there: &StateUnits = u;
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
        if !u.state_rests_at(at.step, at.unit) {
            // Whatever the order named, freeing a state that is about to be read makes no place.
            continue;
        }
        let ghost mid = *u;
        evict_kept_state(prefix_cache, u, at);
        proof {
            lemma_only_states_freed_transitive(first, mid, *u);
        }
    }
}

/// How many states exist only on the GPU, among those at the end of a conversation or where token
/// sequences diverge ([`StateOrder::alone`]). If such a state is freed before it is copied, a
/// request that needs it runs its tokens again.
pub fn device_only_state_count<C: PrefixMarks>(
    order: &C::States,
    prefix_cache: &PrefixCacheCoordinator<C>,
    u: &StateUnits,
    Ghost(s): Ghost<Stores>,
    Ghost(run): Ghost<Loc>,
) -> (n: usize)
    requires
        prefix_cache.right(s, run),
{
    order.alone(
        |at: StateName| -> (b: bool) { u.state_is_in_state_unit(at.step, at.unit) },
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
