//! What [`RecurrentStatePool`] tells without a change: its units, the free ones, the words of a
//! next step, and whose state a step left.
use super::{RecurrentStatePool, UnitWords};
use vstd::prelude::*;

verus! {

impl RecurrentStatePool {
    /// How many units there are.
    pub fn all_units(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.units(),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        self.place.len()
    }

    /// How many units are free now. A caller asks this before the first launch of a record, for all
    /// its batched requests.
    pub fn free_units(&self) -> (n: usize)
        ensures
            n == self.free_unit_count(),
    {
        self.free.len()
    }

    /// How many units may be taken now (`RecurrentStatePool::can_have`).
    pub fn available_units_now(&self, for_request: bool) -> (n: usize)
        ensures
            n == self.can_have(for_request) && n <= self.free_unit_count(),
    {
        self.free.len().saturating_sub(self.apart).saturating_sub(
            if for_request {
                0
            } else {
                self.units_for_next_request()
            },
        )
    }

    /// Whether the state after step `step` is kept in unit `unit`, by a single lookup. It is for a
    /// caller that recorded the unit's number with the step, as [`RecurrentStatePool::unit_of`] or
    /// [`RecurrentStatePool::offer_last_state`] gave it. For a wrong or old number the answer is
    /// no.
    pub fn state_is_in_unit(&self, step: u64, unit: usize) -> (b: bool) {
        self.entry_at(step, unit).is_some()
    }

    /// The same, and no request slot is about to read the state, nor does a record in flight: so
    /// its unit is free as soon as the state is let go.
    pub fn rests_at(&self, step: u64, unit: usize) -> (b: bool) {
        match self.entry_at(step, unit) {
            Some(i) => i < self.kept.len() && self.kept[i].last <= self.ended && !self.has_reader(
                unit,
            ),
            None => false,
        }
    }

    /// The place of the state after step `step` in the list of kept states, if it is kept in unit
    /// `unit`.
    pub(super) fn entry_at(&self, step: u64, unit: usize) -> (i: Option<usize>)
        ensures
            i matches Some(i) ==> i < self.kept@.len() && self.kept@[i as int].step == step
                && self.kept@[i as int].unit == unit && !self.kept@[i as int].gone,
    {
        if unit >= self.place.len() {
            return None;
        }
        let i = self.place[unit];
        if i < self.kept.len() && self.kept[i].step == step && self.kept[i].unit == unit
            && !self.kept[i].gone {
            Some(i)
        } else {
            None
        }
    }

    /// Does a request still need to read this shared unit on its next launch?
    pub(super) fn has_reader(&self, u: usize) -> (b: bool) {
        let mut request_slot: usize = 0;
        while request_slot < self.shared_unit_to_read.len()
            decreases self.shared_unit_to_read@.len() - request_slot,
        {
            if self.shared_unit_to_read[request_slot] == u {
                return true;
            }
            request_slot += 1;
        }
        false
    }

    /// How many steps a batched request may have if not all of them may count.
    pub fn most_steps(&self) -> (n: usize)
        ensures
            n == self.most(),
    {
        self.most
    }

    /// Preview the next launch without reserving memory. A request can read a shared
    /// state once, but always writes to its own unit. Zero means no shared read.
    pub fn read_next_unit_words(&self, s: usize) -> (w: UnitWords)
        requires
            self.inv() && self.is_allocated(s as int),
        ensures
            w == self.next_unit_words(s as int) && w.read_unit < self.units() && w.write_unit
                < self.units() && w.has_prior_state == (self.prior_step(s as int) is Some),
    {
        proof {
            self.lemma_request_slot(s as int);
        }
        let destination = self.own[s];
        let shared_source = self.shared_unit_to_read[s];
        UnitWords {
            read_unit: if shared_source > 0 {
                shared_source
            } else {
                destination
            },
            has_prior_state: self.begun[s],
            write_unit: destination,
        }
    }

    /// The unit that [`RecurrentStatePool::launch_proposed_steps`] will take for its step `k`, if
    /// no other call takes a unit before.
    pub fn next_unit(&self, k: usize) -> (u: usize)
        requires
            k < self.free_unit_count(),
        ensures
            u == self.stock(k as int),
    {
        self.free[self.free.len() - 1 - k]
    }

    /// The unit in which the state after step `step` is kept, so that a request may begin after it.
    pub fn unit_of(&self, step: u64) -> (u: Option<usize>)
        ensures
            u is Some == self.offers(step as nat),
    {
        let mut i: usize = 0;
        while i < self.kept.len()
            invariant
                i <= self.kept@.len() && forall|j: int|
                    0 <= j < i ==> (#[trigger] self.kept@[j]).step != step || self.kept@[j].gone,
            decreases self.kept@.len() - i,
        {
            if self.kept[i].step == step && !self.kept[i].gone {
                return Some(self.kept[i].unit);
            }
            i += 1;
        }
        None
    }

    /// Whether the state after step `step` is kept.
    pub fn is_offered(&self, step: u64) -> (yes: bool)
        ensures
            yes == self.offers(step as nat),
    {
        self.unit_of(step).is_some()
    }
}

} // verus!
