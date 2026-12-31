//! **Which cached recurrent states are worth their memory** ([`StatesByUse`]). A request can
//! continue after a page only from the state after it, and a state is large: a store has room for
//! about a hundred states, beside many thousand pages. The state at the end of a prompt is where
//! the conversation's next request continues, and the state where token sequences diverge serves
//! each of them.
//!
//! **A state is evicted when only one path leads on from it to a later state that stays**: whoever
//! has these tokens has the later state too. An answer leaves pages and no state, so the state
//! before it stays until the next prompt leaves one. This is checked when the later state is
//! inserted, after the launch. **When no unit is free, the least recently used state is evicted**
//! to make room for the new state of a request slot.
//!
//! **Intermediate states.** A client may cut or rewrite the conversation, and its next request then
//! continues from a position before the last state. So an earlier state is kept, as an intermediate
//! state, if it lies in another stretch of the sequence than the later one; the length of a stretch
//! is given in pages ([`StatesByUse::new`]). Intermediate states are evicted before the last state
//! of any conversation. One becomes a last state again when a request continues from it.
//!
//! All of this is advice ([`StateOrder`]): the engine checks each state that is named here before
//! it lets anything go.
use coral_runtime_execution::session::control::marks::states::{
    LookBack, MayGive, StateName, StateOrder,
};
use coral_runtime_execution::session::control::marks::CachedPageId;
use vstd::prelude::*;

verus! {

/// A state that the cache has.
#[derive(Clone, Copy)]
struct StateAt {
    /// The step that the state follows.
    step: u64,
    /// The unit that holds the state, as reported when the state was inserted. The pool checks
    /// there whether the state still exists.
    unit: usize,
    /// The mark at which the state was inserted.
    at: CachedPageId,
    /// The position of that page in its token sequence.
    page: usize,
    /// Other token sequences diverge from this one here: a request that found the pages but no
    /// state after them left this one, which serves every sequence that begins alike.
    parts: bool,
}

impl StateAt {
    /// The step and the unit that name the state.
    fn name(&self) -> (n: StateName) {
        StateName { step: self.step, unit: self.unit }
    }
}

/// **Evicts the least recently used state first**, and intermediate states before the last state of
/// any conversation. The states of the cache are in two lists, each with the least recently used
/// one first. Some may have been evicted with their pages; those are removed once the lists
/// together are longer than the number of units.
pub struct StatesByUse {
    /// The last states of their conversations, and the states where token sequences diverge.
    list: Vec<StateAt>,
    /// The intermediate states, which have a later state after them.
    way: Vec<StateAt>,
    /// For each request slot: the step of the last state so far in its sequence, which is the one
    /// that the request continued from or the last one that it left; and the position of the last
    /// whole page of its prompt, after which the prompt leaves its last state. Advice: if the state
    /// belongs to another sequence, no single path leads from it to the request slot's page.
    front: Vec<(Option<u64>, usize)>,
    /// States that got a later state after them, each with the later one's page, whether it stays
    /// as an intermediate state, and how many pages lie between the two. The next look checks them.
    with_later_state: Vec<(StateAt, CachedPageId, bool, usize)>,
    /// The states whose page was not inserted into the tree. No lookup finds them, and each would
    /// hold its unit until its request ends.
    lost: Vec<StateName>,
    /// How many units there are for states.
    most: usize,
    /// The pages of a stretch. 0: no intermediate states are kept.
    each: usize,
    /// How far back a later state may be from an earlier one, and how many pages one look goes
    /// through.
    bounds: LookBack,
    /// How many pages the current look may still go through.
    left: usize,
    /// How many states were named for eviction while host memory had no copy of them.
    evicted_without_copy: u64,
}

/// The index in `list` of the state named `of`.
fn stands_in(list: &[StateAt], of: StateName) -> (i: Option<usize>)
    ensures
        i matches Some(i) ==> i < list@.len(),
{
    let mut i = list.len();
    while i > 0
        invariant
            i <= list@.len(),
        decreases i,
    {
        i -= 1;
        if list[i].step == of.step && list[i].unit == of.unit {
            return Some(i);
        }
    }
    None
}

/// The index in `list` of the state after step `step`; of several, the last one.
fn stands_at(list: &[StateAt], step: u64) -> (i: Option<usize>)
    ensures
        i matches Some(i) ==> i < list@.len(),
{
    let mut i = list.len();
    while i > 0
        invariant
            i <= list@.len(),
        decreases i,
    {
        i -= 1;
        if list[i].step == step {
            return Some(i);
        }
    }
    None
}

/// The index of the first state in `list` whose unit `ready_for_record` says would be free at once.
/// With `both`, the state must also be in the host cache, as `in_host_cache` says.
fn first_of<R: Fn(StateName) -> bool, F: Fn(CachedPageId) -> bool>(
    list: &[StateAt],
    rests: &R,
    in_host_cache: &F,
    both: bool,
) -> (i: Option<usize>)
    requires
        forall|a: StateName| #[trigger] rests.requires((a,)),
        forall|a: CachedPageId| #[trigger] in_host_cache.requires((a,)),
    ensures
        i matches Some(i) ==> i < list@.len(),
{
    let mut i: usize = 0;
    while i < list.len()
        invariant
            forall|a: StateName| #[trigger] rests.requires((a,)),
            forall|a: CachedPageId| #[trigger] in_host_cache.requires((a,)),
        decreases list@.len() - i,
    {
        if rests(list[i].name()) && (!both || in_host_cache(list[i].at)) {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Removes from `list` the states that `stays` rejects.
fn only_there<S: Fn(StateName) -> bool>(list: &mut Vec<StateAt>, stays: &S)
    requires
        forall|a: StateName| #[trigger] stays.requires((a,)),
{
    let mut i = list.len();
    while i > 0
        invariant
            i <= list@.len(),
            forall|a: StateName| #[trigger] stays.requires((a,)),
        decreases i,
    {
        i -= 1;
        if !stays(list[i].name()) {
            let _gone = list.remove(i);
        }
    }
}

impl StatesByUse {
    /// An empty order for `units` states and `request_slots` request slots. A sequence keeps one
    /// intermediate state for each stretch of `each` pages; with 0 it keeps none. `bounds`: how far
    /// a later state is looked for.
    pub fn new(units: usize, request_slots: usize, each: usize, bounds: LookBack) -> Self {
        let mut front: Vec<(Option<u64>, usize)> = Vec::with_capacity(request_slots);
        while front.len() < request_slots
            decreases request_slots - front@.len(),
        {
            front.push((None, 0));
        }
        let room = units.saturating_add(units);
        StatesByUse {
            list: Vec::with_capacity(room),
            way: Vec::with_capacity(room),
            front,
            with_later_state: Vec::with_capacity(units),
            lost: Vec::with_capacity(units),
            most: units,
            each,
            bounds,
            left: 0,
            evicted_without_copy: 0,
        }
    }

    /// The state after step `step`, from either list, and whether it is an intermediate one.
    fn find(&self, step: u64) -> (x: Option<(StateAt, bool)>) {
        if let Some(i) = stands_at(self.list.as_slice(), step) {
            return Some((self.list[i], false));
        }
        let i = stands_at(self.way.as_slice(), step)?;
        Some((self.way[i], true))
    }

    /// Whether a state after page `a` of a sequence stays when a state after page `b` of it is
    /// inserted.
    fn stays(&self, a: usize, b: usize) -> bool {
        match (a.checked_div(self.each), b.checked_div(self.each)) {
            (Some(a), Some(b)) => a != b,
            _ => b.saturating_sub(a) > self.bounds.max_pages_back,
        }
    }

    /// Whether page `b` of a sequence is close enough after page `a` for the path between them to
    /// be walked, one mark a page. With stretches, it must be within two of them, since a prompt
    /// leaves its states one after the other, and within what one call looks through
    /// ([`LookBack::max_pages_per_call`]). Without stretches, it must be within
    /// [`LookBack::max_pages_back`]. A state further ahead of the later one is not checked: it
    /// stays among the last states and is evicted by age.
    fn near(&self, a: usize, b: usize) -> (n: bool)
        ensures
            n ==> a < b,
    {
        let two = self.each.saturating_add(self.each);
        let most = if self.each == 0 {
            self.bounds.max_pages_back
        } else if two < self.bounds.max_pages_per_call {
            two
        } else {
            self.bounds.max_pages_per_call
        };
        a < b && b - a <= most
    }

    /// Moves the state named `of` to the intermediate states, if there is room among them.
    fn onto_the_way(&mut self, of: StateName)
        ensures
            final(self).with_later_state == old(self).with_later_state,
    {
        if let Some(i) = stands_in(self.list.as_slice(), of) {
            if self.way.len() < self.most.saturating_add(self.most) {
                let x = self.list.remove(i);
                self.way.push(x);
            }
        }
    }

    /// Removes the state named `of` from the lists.
    fn forget(&mut self, of: StateName) {
        if let Some(i) = stands_in(self.list.as_slice(), of) {
            let _gone = self.list.remove(i);
        } else if let Some(i) = stands_in(self.way.as_slice(), of) {
            let _gone = self.way.remove(i);
        }
    }
}

impl StateOrder for StatesByUse {
    /// The sequence of the request in `request_slot` has its last state after step `step`, or has
    /// none, and its prompt leaves its last state after page `last`.
    fn begins(&mut self, request_slot: usize, step: Option<u64>, last: usize) {
        if request_slot < self.front.len() {
            self.front.set(request_slot, (step, last));
        }
    }

    /// Page `k` of `list`, the pages of `request_slot` in the first store, was inserted into the
    /// tree with the state named `of`. The last state before it on the request slot's own path may
    /// then serve nobody any more. The exception is a state where sequences diverge (`parts`):
    /// whoever begins alike continues from it, even if only one sequence has the pages after it at
    /// the moment. An earlier state in another stretch becomes an intermediate state; if it is one
    /// already, there is nothing to check. The new state is an intermediate one from the start if
    /// the prompt leaves its last state in a later stretch.
    fn came(&mut self, request_slot: usize, of: StateName, list: &[u32], k: usize, parts: bool) {
        let (step, unit) = (of.step, of.unit);
        if k >= list.len() {
            return;
        }
        let page = CachedPageId(list[k]);
        let mut way = false;
        if request_slot < self.front.len() {
            let (front, last) = self.front[request_slot];
            way = self.each > 0 && !parts && k < last && self.stays(k, last);
            if let Some(front) = front {
                if let Some((x, there)) = self.find(front) {
                    let stays = self.stays(x.page, k);
                    let as_it_is = x.parts || stays && there;
                    if !as_it_is && self.with_later_state.len() < self.most && self.near(
                        x.page,
                        k,
                    ) {
                        self.with_later_state.push((x, page, stays, k - x.page));
                    }
                }
            }
            self.front.set(request_slot, (Some(step), last));
        }
        let x = StateAt { step, unit, at: page, page: k, parts };
        let room = self.most.saturating_add(self.most);
        if way && self.way.len() < room {
            self.way.push(x);
        } else if self.list.len() < room {
            self.list.push(x);
        }
    }

    /// The page with the state named `of` was not inserted into the tree.
    fn state_not_cached(&mut self, of: StateName) {
        if self.lost.len() < self.most {
            self.lost.push(of);
        }
    }

    /// An arriving request was found to continue from the state after step `step`, or does so now.
    /// The conversation continues from that state, so it is a last state again.
    fn used(&mut self, step: u64) {
        if let Some(i) = stands_at(self.list.as_slice(), step) {
            let x = self.list.remove(i);
            self.list.push(x);
        } else if let Some(i) = stands_at(self.way.as_slice(), step) {
            let x = self.way.remove(i);
            self.list.push(x);
        }
    }

    /// Names the states that no lookup finds, and then each state from which only one path leads to
    /// its later state. A look goes through a limited number of pages, and takes the latest entry
    /// first. A state with more pages to walk than the look has left is not checked: it keeps its
    /// place and is evicted by age.
    fn next_needless<F: Fn(CachedPageId, CachedPageId) -> bool>(
        &mut self,
        first: bool,
        only_way: F,
    ) -> (of: Option<StateName>) {
        if first {
            self.left = self.bounds.max_pages_per_call;
        }
        if let Some(of) = self.lost.pop() {
            self.forget(of);
            return Some(of);
        }
        while !self.with_later_state.is_empty()
            invariant
                forall|a: CachedPageId, b: CachedPageId| #[trigger] only_way.requires((a, b)),
            decreases self.with_later_state@.len(),
        {
            let Some((recurrent_state, to, stays, pages)) = self.with_later_state.pop() else {
                break;
            };
            if pages > self.left {
                continue;
            }
            self.left -= pages;
            if !only_way(recurrent_state.at, to) {
                // Another sequence continues from it too.
            } else if stays {
                self.onto_the_way(recurrent_state.name());
            } else {
                self.forget(recurrent_state.name());
                return Some(recurrent_state.name());
            }
        }
        None
    }

    /// Names the intermediate states first; then the last states that are in the host cache too,
    /// because their conversations lose nothing; and then the other last states. Within each group
    /// the least recently used one goes first.
    fn next_to_give<R: Fn(StateName) -> bool, F: Fn(CachedPageId) -> bool>(
        &mut self,
        may: MayGive,
        rests: R,
        in_host_cache: F,
    ) -> (of: Option<StateName>) {
        let of = if let Some(i) = first_of(self.way.as_slice(), &rests, &in_host_cache, false) {
            self.way.remove(i)
        } else if matches!(may, MayGive::Intermediate) {
            return None;
        } else {
            let i = match first_of(self.list.as_slice(), &rests, &in_host_cache, true) {
                Some(i) => i,
                None if matches!(may, MayGive::Copied) => return None,
                None => first_of(self.list.as_slice(), &rests, &in_host_cache, false)?,
            };
            self.list.remove(i)
        };
        if !in_host_cache(of.at) {
            self.evicted_without_copy = self.evicted_without_copy.saturating_add(1);
        }
        Some(of.name())
    }

    fn evicted_without_offload(&self) -> (n: u64) {
        self.evicted_without_copy
    }

    /// The lists are gone through only when they are longer than the number of units.
    fn forget_removed_states<S: Fn(StateName) -> bool>(&mut self, stays: S) {
        if self.list.len().saturating_add(self.way.len()) > self.most {
            only_there(&mut self.list, &stays);
            only_there(&mut self.way, &stays);
        }
    }

    fn alone<S: Fn(StateName) -> bool, F: Fn(CachedPageId) -> bool>(
        &self,
        stays: S,
        in_host_cache: F,
    ) -> (n: usize) {
        let mut n: usize = 0;
        let mut i: usize = 0;
        while i < self.list.len()
            invariant
                n <= i <= self.list@.len(),
                forall|a: StateName| #[trigger] stays.requires((a,)),
                forall|a: CachedPageId| #[trigger] in_host_cache.requires((a,)),
            decreases self.list@.len() - i,
        {
            let x = self.list[i];
            if stays(x.name()) && !in_host_cache(x.at) {
                n += 1;
            }
            i += 1;
        }
        n
    }
}

} // verus!
#[cfg(test)]
#[path = "states_tests.rs"]
mod tests;
