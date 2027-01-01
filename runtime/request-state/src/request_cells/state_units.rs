//! **The units of the recurrent states beside the pages** (`RequestSlotPages::units`). The page
//! stores (`Stores`) and the units (`StateUnits`) are two stores that know nothing of each other.
//! What spans both is said here, once (`units_match_slots`): a request slot has a unit exactly
//! while it has a holder, and the units count the same records as the pages. A request goes on from
//! a kept state only where its pages are there too, since both are asked here.
//!
//! A reader does not open `RequestSlotPages::inv` for these facts: each has a lemma of its own.
use coral_memory_pools::request_slots::{StateUnits, Stores};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{lemma_same_slots_facts, same_slots, units_stand};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::units::RecurrentStatePool;
use super::RequestSlotPages;
use vstd::prelude::*;

verus! {

/// **The units fit the page stores' request slots**: as many request slots, a unit exactly for each
/// request slot that has a holder, and the same records launched and ended. Where the model keeps
/// no states it says nothing.
#[verifier::opaque]
pub open spec fn units_match_slots(stores: Stores, units: Option<RecurrentStatePool>) -> bool {
    units matches Some(u) ==> {
        &&& u.inv() && u.request_slots() == stores.request_slot_holders().len()
        &&& u.launched() == stores.last_invocations().0 && u.ended() == stores.last_invocations().1
        &&& forall|q: int|
            0 <= q < stores.request_slot_holders().len() ==> #[trigger] u.is_allocated(q) == (
            stores.request_slot_holders()[q] is Some)
    }
}

/// **A call that moved the units alone keeps them fitting**: no request slot got a unit or lost
/// one, and no record was counted.
pub proof fn lemma_units_still_match(
    stores: Stores,
    was: Option<RecurrentStatePool>,
    now: Option<RecurrentStatePool>,
)
    requires
        units_match_slots(stores, was),
        was is Some == now is Some,
        (was, now) matches (Some(a), Some(b)) ==> b.inv() && b.request_slots() == a.request_slots()
            && b.launched() == a.launched() && b.ended() == a.ended() && forall|q: int|
            0 <= q < a.request_slots() ==> #[trigger] b.is_allocated(q) == a.is_allocated(q),
    ensures
        units_match_slots(stores, now),
{
    reveal(units_match_slots);
}

/// **A call that moved the pages alone keeps the units fitting**: the same holders and records.
pub proof fn lemma_pages_still_match(was: Stores, now: Stores, units: Option<RecurrentStatePool>)
    requires
        units_match_slots(was, units),
        now.request_slot_holders() == was.request_slot_holders() && now.last_invocations()
            == was.last_invocations(),
    ensures
        units_match_slots(now, units),
{
    reveal(units_match_slots);
}

/// **A record was counted, or ended, by the pages and the units alike**, and no request slot got a
/// holder or a unit: the units still fit the request slots.
pub proof fn lemma_records_counted(
    was: (Stores, Option<RecurrentStatePool>),
    now: (Stores, Option<RecurrentStatePool>),
)
    requires
        units_match_slots(was.0, was.1),
        now.0.request_slot_holders() == was.0.request_slot_holders(),
        was.1 is Some == now.1 is Some,
        (was.1, now.1) matches (Some(a), Some(b)) ==> b.inv() && b.request_slots()
            == a.request_slots() && b.launched() == now.0.last_invocations().0 && b.ended()
            == now.0.last_invocations().1 && forall|q: int|
            0 <= q < a.request_slots() ==> #[trigger] b.is_allocated(q) == a.is_allocated(q),
    ensures
        units_match_slots(now.0, now.1),
{
    reveal(units_match_slots);
    if let (Some(a), Some(b)) = (was.1, now.1) {
        assert forall|q: int|
            0 <= q < now.0.request_slot_holders().len() implies #[trigger] b.is_allocated(q) == (
        now.0.request_slot_holders()[q] is Some) by {
            assert(a.is_allocated(q) == (was.0.request_slot_holders()[q] is Some));
        }
    }
}

/// **The same request slots have holders, and the same records are counted**, and the units moved
/// at most as `same_slots` allows: the units still fit the request slots.
pub proof fn lemma_units_by_holders(
    was: (Stores, Option<RecurrentStatePool>),
    now: (Stores, Option<RecurrentStatePool>),
)
    requires
        units_match_slots(was.0, was.1),
        now.0.request_slot_holders().len() == was.0.request_slot_holders().len(),
        forall|x: int|
            0 <= x < was.0.request_slot_holders().len() ==> (
            #[trigger] now.0.request_slot_holders()[x] is Some) == (
            was.0.request_slot_holders()[x] is Some),
        now.0.last_invocations() == was.0.last_invocations(),
        was.1 == now.1 || same_slots(was.1, now.1),
    ensures
        units_match_slots(now.0, now.1),
{
    reveal(units_match_slots);
    if was.1 != now.1 {
        lemma_same_slots_facts(was.1, now.1);
    }
    if let (Some(a), Some(b)) = (was.1, now.1) {
        assert forall|q: int|
            0 <= q < now.0.request_slot_holders().len() implies #[trigger] b.is_allocated(q) == (
        now.0.request_slot_holders()[q] is Some) by {
            assert(a.is_allocated(q) == (was.0.request_slot_holders()[q] is Some));
        }
    }
}

/// **Request slot `q` got a holder or lost it, and its unit with it**: the units still fit.
pub proof fn lemma_slot_moved(
    was: (Stores, Option<RecurrentStatePool>),
    now: (Stores, Option<RecurrentStatePool>),
    q: int,
)
    requires
        units_match_slots(was.0, was.1),
        was.1 is Some == now.1 is Some,
        now.0.last_invocations() == was.0.last_invocations() && now.0.request_slot_holders().len()
            == was.0.request_slot_holders().len() && 0 <= q < was.0.request_slot_holders().len(),
        forall|x: int|
            0 <= x < was.0.request_slot_holders().len() && x != q
                ==> #[trigger] now.0.request_slot_holders()[x] == was.0.request_slot_holders()[x],
        (was.1, now.1) matches (Some(a), Some(b)) ==> b.inv() && b.unchanged_except(a, q)
            && b.launched() == a.launched() && b.ended() == a.ended() && b.is_allocated(q) == (
        now.0.request_slot_holders()[q] is Some),
    ensures
        units_match_slots(now.0, now.1),
{
    reveal(units_match_slots);
    reveal(RecurrentStatePool::unchanged_except);
    if let (Some(a), Some(b)) = (was.1, now.1) {
        coral_memory_pools::request_slots::states::lemma_units_but(
            a,
            b,
            was.0.request_slot_holders(),
            now.0.request_slot_holders(),
            q,
        );
    }
}

/// What `units_match_slots` says, unfolded, for a proof that has it of two stores.
pub proof fn lemma_units_match_facts(stores: Stores, units: Option<RecurrentStatePool>)
    requires
        units_match_slots(stores, units),
    ensures
        units matches Some(u) ==> {
            &&& u.inv() && u.request_slots() == stores.request_slot_holders().len()
            &&& u.launched() == stores.last_invocations().0 && u.ended()
                == stores.last_invocations().1
            &&& forall|q: int|
                0 <= q < stores.request_slot_holders().len() ==> #[trigger] u.is_allocated(q) == (
                stores.request_slot_holders()[q] is Some)
        },
{
    reveal(units_match_slots);
}

impl RequestSlotPages {
    /// **After a lend of the stores and the units that moved request slot `q` alone and gave no
    /// slot a holder or a unit**, the units still fit the request slots.
    pub proof fn lemma_units_after_lend(self, was: RequestSlotPages, q: int)
        requires
            was.inv(),
            self.stores().slots_unchanged_except(was.stores(), q),
            0 <= q < was.stores().request_slot_holders().len() ==> (
            self.stores().request_slot_holders()[q] is Some) == (
            was.stores().request_slot_holders()[q] is Some),
            units_stand(was.units(), self.units(), q) && same_slots(was.units(), self.units()),
        ensures
            units_match_slots(self.stores(), self.units()),
    {
        reveal(Stores::slots_unchanged_except);
        was.lemma_units_ready();
        reveal(units_match_slots);
        lemma_same_slots_facts(was.units(), self.units());
        if let (Some(a), Some(b)) = (was.units(), self.units()) {
            assert forall|x: int|
                0 <= x
                    < self.stores().request_slot_holders().len() implies #[trigger] b.is_allocated(
                x,
            ) == (self.stores().request_slot_holders()[x] is Some) by {
                assert(a.is_allocated(x) == (was.stores().request_slot_holders()[x] is Some));
                if x != q {
                    assert(self.stores().request_slot_holders()[x]
                        == was.stores().request_slot_holders()[x]);
                }
            }
        }
    }

    /// **All that the units' calls ask of the request slots**, in one call: the units are well
    /// formed and fit the request slots, a request slot with a holder has a unit, and a record
    /// after the last launched one is after the units' last too.
    pub proof fn lemma_units_ready(self)
        requires
            self.inv(),
        ensures
            self.state_units().inv() && units_match_slots(self.stores(), self.units()),
            forall|q: int|
                0 <= q < self.stores().request_slot_holders().len()
                    && self.stores().request_slot_holders()[q] is Some
                    ==> #[trigger] self.state_units().allocated(q),
            forall|record: u64|
                record > self.stores().last_invocations().0
                    ==> #[trigger] self.state_units().before_record(record),
            self.units() matches Some(u) ==> {
                &&& u.inv() && u.request_slots() == self.stores().request_slot_holders().len()
                &&& u.launched() == self.stores().last_invocations().0 && u.ended()
                    == self.stores().last_invocations().1
                &&& forall|q: int|
                    0 <= q < self.stores().request_slot_holders().len()
                        ==> #[trigger] u.is_allocated(q) == (
                    self.stores().request_slot_holders()[q] is Some)
            },
    {
        reveal(units_match_slots);
        self.stores().lemma_records();
    }

    /// **A call that moved the units of request slot `q` alone leaves the steps of every other
    /// request slot as they were**, judged or not (`StateUnits::lemma_unjudged_steps`, for the
    /// request slots).
    pub proof fn lemma_unjudged_kept(self, was: RequestSlotPages, q: int)
        requires
            was.inv(),
            units_stand(was.units(), self.units(), q),
        ensures
            forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() && x != q
                    ==> #[trigger] self.state_units().unjudged(x) == was.state_units().unjudged(x),
    {
        was.lemma_units_ready();
        self.units.lemma_unjudged_steps(was.units, q);
        assert forall|x: int|
            0 <= x < was.stores().request_slot_holders().len() && x
                != q implies #[trigger] self.state_units().unjudged(x)
            == was.state_units().unjudged(x) by {
            assert(self.units.unjudged(x) == was.units.unjudged(x));
        }
    }

    /// **Lends the units** to a call of the prefix cache or the units' own. What came back is
    /// checked afterwards: `RequestSlotPages::inv` holds again once `units_match_slots` does
    /// (`lemma_units_still_match`, `lemma_slot_moved`) and what the log says of the states is
    /// shown again (`RequestSlotPages::tied_but`).
    pub fn lend_units(&mut self) -> (u: &mut StateUnits)
        ensures
            *u == old(self).state_units() && final(self).over_units(*old(self), *final(u))
                && final(self).state_units() == *final(u) && final(self).units()
                == final(u).units(),
            final(self).stores() == old(self).stores(),
    {
        &mut self.units
    }

    /// **Lends the stores and the units together**, to a call that moves both, as the prefix
    /// cache does when a request begins from its pages and its state.
    pub fn lend_both(&mut self) -> (r: (&mut Stores, &mut StateUnits))
        ensures
            *r.0 == old(self).stores() && *r.1 == old(self).state_units(),
            final(self).over_both(*old(self), *final(r.0), *final(r.1)),
            final(self).stores() == *final(r.0) && final(self).state_units() == *final(r.1)
                && final(self).units() == final(r.1).units(),
    {
        (&mut self.stores, &mut self.units)
    }

    /// The units, to read.
    pub fn units_now(&self) -> (u: &StateUnits)
        ensures
            *u == self.state_units() && u.units() == self.units(),
    {
        &self.units
    }

    /// With the same units nothing has changed.
    pub proof fn lemma_over_same_units(self, was: RequestSlotPages)
        requires
            self.over_units(was, was.state_units()),
        ensures
            self == was,
    {
    }

    /// A lend of the pages alone (`over_stores`) leaves the units as they were.
    pub proof fn lemma_over_stores_units(self, was: RequestSlotPages, s: Stores)
        requires
            self.over_stores(was, s),
        ensures
            self.state_units() == was.state_units() && self.units() == was.units(),
    {
    }

    /// With the same stores and the same units nothing has changed.
    pub proof fn lemma_over_same_both(self, was: RequestSlotPages)
        requires
            self.over_both(was, was.stores(), was.state_units()),
        ensures
            self == was,
    {
    }
}

} // verus!
