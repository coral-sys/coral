//! **Which states the session's store saw last** ([`StatesOwnerHalf`], [`StatesStoreHalf`]): the
//! units of the request slots as they were after the store's last record. The engine's handle,
//! which has the request slots' pages, holds one half of this value and the session holds the
//! other, beside its store. Neither can change it alone.
//!
//! The handle keeps true what its pages did since (`StatesOwnerHalf::since`): their units hold no
//! state that the store did not see. So the next record's submission, which has both halves, knows
//! that the store holds what the units hold, and no call between two records has to say anything of
//! the states.
#[cfg(verus_keep_ghost)]
use super::RequestSlotPages;
use coral_memory_pools::units::RecurrentStatePool;
use vstd::prelude::*;
use vstd::resource::ghost_var::{GhostVar, GhostVarAuth};
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

verus! {

/// The units of these pages. None where the model keeps no states.
// verus-lint: allow(no-new-open-spec): a name for a part of the pages
pub open spec fn units_of(pages: RequestSlotPages) -> Option<RecurrentStatePool> {
    pages.stores().units()
}

/// **No unit's last record is an earlier one than before**: the number that a unit keeps of the
/// last record that used it never falls.
#[verifier::opaque]
pub open spec fn stamps_rise(was: RecurrentStatePool, now: RecurrentStatePool) -> bool {
    forall|u: int| 0 <= u < was.units() ==> #[trigger] was.at(u).used <= now.at(u).used
}

/// Where nothing moved.
pub proof fn lemma_stamps_itself(u: RecurrentStatePool)
    ensures
        stamps_rise(u, u),
{
    reveal(stamps_rise);
}

/// Two moves, one after the other.
pub proof fn lemma_stamps_twice(a: RecurrentStatePool, b: RecurrentStatePool, c: RecurrentStatePool)
    requires
        stamps_rise(a, b) && stamps_rise(b, c) && b.units() == a.units(),
    ensures
        stamps_rise(a, c),
{
    reveal(stamps_rise);
    assert forall|u: int| 0 <= u < a.units() implies #[trigger] a.at(u).used <= c.at(u).used by {
        assert(a.at(u).used <= b.at(u).used && b.at(u).used <= c.at(u).used);
    }
}

/// The units `now` hold no state that `was` did not hold, and no record that `was` knew is
/// forgotten.
#[verifier::opaque]
pub open spec fn units_since(
    was: Option<RecurrentStatePool>,
    now: Option<RecurrentStatePool>,
) -> bool {
    match (was, now) {
        (Some(a), Some(b)) => b.no_state_new(a, -1) && b.units() == a.units() && stamps_rise(a, b),
        (None, None) => true,
        _ => false,
    }
}

/// No state is in them.
#[verifier::opaque]
pub open spec fn no_state_in(units: Option<RecurrentStatePool>) -> bool {
    units matches Some(u) ==> forall|x: int|
        0 <= x < u.units() ==> (#[trigger] u.state_in(x)) is None
}

/// The handle's half.
pub struct StatesOwnerHalf {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    half: Tracked<GhostVarAuth<Option<RecurrentStatePool>>>,
    /// The store's half, until somebody takes it.
    spare: Tracked<Option<GhostVar<Option<RecurrentStatePool>>>>,
    /// It was taken.
    given: bool,
}

/// The store's half.
pub struct StatesStoreHalf {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    half: Tracked<GhostVar<Option<RecurrentStatePool>>>,
}

impl StatesStoreHalf {
    /// Which value it is a half of.
    pub closed spec fn name(self) -> Loc {
        self.half@.id()
    }

    /// The units, as the store saw them last.
    pub closed spec fn seen(self) -> Option<RecurrentStatePool> {
        self.half@@
    }
}

impl StatesOwnerHalf {
    /// Which value it is a half of.
    pub closed spec fn name(self) -> Loc {
        self.half@.id()
    }

    /// The units, as the store saw them last.
    pub closed spec fn seen(self) -> Option<RecurrentStatePool> {
        self.half@@
    }

    /// **What the units did since**: `now` hold no state that the store did not see. Until somebody
    /// has the other half there is no state at all.
    pub closed spec fn since(self, now: Option<RecurrentStatePool>) -> bool {
        &&& units_since(self.seen(), now)
        &&& self.given == (self.spare@ is None) && (self.spare@ matches Some(v) ==> v.id()
            == self.half@.id())
        &&& !self.given ==> no_state_in(self.seen())
    }

    /// Both halves, of a session that begins with these units.
    pub fn new(Ghost(units): Ghost<Option<RecurrentStatePool>>) -> (s: StatesOwnerHalf)
        requires
            no_state_in(units),
        ensures
            s.since(units),
    {
        let tracked (here, there) = GhostVarAuth::<Option<RecurrentStatePool>>::new(units);
        proof {
            lemma_units_since_itself(units);
        }
        StatesOwnerHalf { half: Tracked(here), spare: Tracked(Some(there)), given: false }
    }

    /// The store's half, for the session that opens. `None`: it was taken already.
    pub fn give(&mut self, Ghost(now): Ghost<Option<RecurrentStatePool>>) -> (t: Option<
        StatesStoreHalf,
    >)
        requires
            old(self).since(now),
        ensures
            final(self).since(now) && final(self).name() == old(self).name(),
            t matches Some(t) ==> t.name() == old(self).name() && no_state_in(t.seen()),
    {
        if self.given {
            return None;
        }
        self.given = true;
        let tracked half;
        proof {
            half = self.spare.borrow_mut().tracked_take();
            self.half.borrow().agree(&half);
        }
        Some(StatesStoreHalf { half: Tracked(half) })
    }

    /// **What it says, for who has both halves**: the units hold no state that the other half does
    /// not have.
    pub fn agree(&self, there: &StatesStoreHalf, Ghost(now): Ghost<Option<RecurrentStatePool>>)
        requires
            there.name() == self.name() && self.since(now),
        ensures
            units_since(there.seen(), now),
    {
        proof {
            self.half.borrow().agree(there.half.borrow());
        }
    }

    /// **The store sees them all**: the value is the units `now`. The session says it with each
    /// record, the one call that brings states.
    pub fn publish_units(
        &mut self,
        there: &mut StatesStoreHalf,
        Ghost(now): Ghost<Option<RecurrentStatePool>>,
    )
        requires
            old(there).name() == old(self).name(),
        ensures
            final(self).name() == old(self).name() && final(there).name() == old(there).name(),
            final(self).since(now) && final(there).seen() == now,
    {
        self.given = true;
        self.spare = Tracked(None);
        proof {
            self.half.borrow_mut().update(there.half.borrow_mut(), now);
            lemma_units_since_itself(now);
        }
    }

    /// **Over a move of the pages that brings no state.**
    pub proof fn lemma_stay(self, was: RequestSlotPages, now: RequestSlotPages)
        requires
            self.since(units_of(was)) && (now == was || now.adds_no_state(was)),
        ensures
            self.since(units_of(now)),
    {
        reveal(units_since);
        reveal(RecurrentStatePool::no_state_new);
        if let (Some(a), Some(b), Some(c)) = (self.seen(), units_of(was), units_of(now)) {
            if now != was {
                lemma_stamps_twice(a, b, c);
            }
        }
    }
}

/// They are what they are.
proof fn lemma_units_since_itself(units: Option<RecurrentStatePool>)
    ensures
        units_since(units, units),
{
    reveal(units_since);
    reveal(stamps_rise);
    reveal(RecurrentStatePool::no_state_new);
}

} // verus!
