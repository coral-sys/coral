//! **Who owns each unit of recurrent state** ([`RecurrentStatePool`]): a unit is the place for the
//! state of one request. A record reads the state that the batched request's step before it left,
//! and writes the state after its own last step.
//!
//! **One map says who owns each unit** ([`UnitOwner`]), and at which place of its owner's list it
//! stands. So no unit is in two lists or twice in one, by the map alone, and nothing here compares
//! two units.
//!
//! What a record may rely on is in [`RecurrentStatePool::launch`]: the unit that it reads holds the
//! state after the batched request's step before, and the unit that it writes is the request slot's
//! own, so no record of another request that still runs reads or writes it. A batched request reads
//! a unit that is not its request slot's own for one record at most: after a state that stays
//! ([`RecurrentStatePool::offer_last_state`]), or as its first one after a state that another
//! request left ([`RecurrentStatePool::resume_from_state`]).
//!
//! A plan with proposed tokens leaves a state after each step of a batched request, each in a unit
//! of its own, a **spare** ([`RecurrentStatePool::launch_proposed_steps`]). The state before them
//! stays until the verdict says how many steps count ([`RecurrentStatePool::judged`]), so nothing
//! is ever taken back.
//!
//! The prefix cache advises which states stay, and which goes when there is no room. Bad advice
//! costs only a prefix that has to be run again.
use coral_collections::nested_lists::NestedLists;
use vstd::prelude::*;

mod restored_state;
mod entries;
mod frames;
mod record_without_state;
mod proposed_steps;
mod left;
mod moved;
mod stock_apart;
mod facts;
mod looks;
#[cfg(test)]
mod tests;

pub use proposed_steps::StateReadUnit;
pub use unit_owner::UnitOwner;

/// The owners, in a module of their own: Verus generates accessors for the places, which carry no
/// documentation, so the module allows that and holds nothing else.
mod unit_owner {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Who owns a unit, and its place in the owner's list.
pub ghost enum UnitOwner {
    /// Unit 0 is nobody's: a kernel writes there for a batched request that keeps nothing.
    ScratchUnit,
    /// Free.
    Free {
        /// Its place in the list of free units.
        free_index: int,
    },
    /// The request slot's own unit: it holds its state after the last step that was launched,
    /// or nothing yet.
    Own {
        /// The request slot.
        request_slot: int,
    },
    /// Holds the state after one step of the request slot's batched request that is not judged
    /// yet.
    UnjudgedStep {
        /// The request slot.
        request_slot: int,
        /// Which of the batched request's steps.
        step_index: int,
    },
    /// Holds the state after a step, which is kept for others. Nobody writes it.
    OfferedState {
        /// Its place in the list of kept states.
        kept_index: int,
    },
    /// Let go, while a record that uses it is still running. Nobody writes it.
    Going {
        /// Its place in the list of units that wait.
        release_index: int,
    },
}

} // verus!
}

verus! {

/// What is true of a unit, for the proof.
pub ghost struct StateUnit {
    /// Who owns it.
    pub owner: UnitOwner,
    /// The step whose state is there once every launched record has run.
    pub state_step: Option<nat>,
    /// The last record that wrote it.
    pub written: nat,
    /// The last record that uses it. It never decreases.
    pub used: nat,
    /// The last record that used it before its owner took it.
    pub before: nat,
}

/// A state that is kept for others.
#[derive(Clone, Copy)]
struct KeptUnit {
    /// The step that it follows.
    step: u64,
    unit: usize,
    /// The last record that uses it.
    last: u64,
    /// It is no longer offered. A request slot still has to read it, and the unit is let go after
    /// that.
    gone: bool,
    /// The request slot that left it, until the prefix cache has a page that leads to it
    /// ([`RecurrentStatePool::claim_state_for_cache`]).
    left_by_slot: Option<usize>,
}

impl KeptUnit {
    /// The two say the same of the same step.
    spec fn says(self, k: KeptUnit) -> bool {
        self.step == k.step && self.gone == k.gone && self.left_by_slot == k.left_by_slot
    }
}

/// What a batched request's record does with the units: the words that go into the parameter block.
#[derive(Clone, Copy)]
pub struct UnitWords {
    /// The unit that it reads.
    pub read_unit: usize,
    /// There is a state in that unit: the batched request has a step before it.
    pub has_prior_state: bool,
    /// The unit that it writes.
    pub write_unit: usize,
}

/// Two batched requests of one record write different units, and neither writes the unit that the
/// other reads.
// verus-lint: allow(no-new-open-spec): what the block's writer asks of two rows
pub open spec fn words_apart(a: UnitWords, b: UnitWords) -> bool {
    a.write_unit != b.write_unit && a.write_unit != b.read_unit && b.write_unit != a.read_unit
}

/// The units that hold recurrent states.
pub struct RecurrentStatePool {
    /// The request slot's own unit; 0: none is allocated to the request slot.
    own: Vec<usize>,
    /// The unit that the request slot's next record reads, if it is not its own; else 0.
    shared_unit_to_read: Vec<usize>,
    /// The request slot has a step before its next one.
    begun: Vec<bool>,
    /// In the request slot's last verdict not every step of the batched request counted, and none
    /// was launched from the request slot since.
    cut: Vec<bool>,
    /// The request slot's last record.
    last: Vec<u64>,
    /// The units of the steps of the request slot's batched request that are in flight and not
    /// judged, in their order.
    unjudged_units: NestedLists<usize>,
    /// How many such steps a batched request may have, as the plan says. 0 without proposed tokens.
    most: usize,
    /// How many such steps the batched requests of one record have together at most. So many units
    /// stay free for the next record.
    apart: usize,
    free: Vec<usize>,
    /// Let go, each with the last record that uses it.
    going: Vec<(usize, u64)>,
    kept: Vec<KeptUnit>,
    /// The place of a unit in `kept`, if it is there. For other units the number means nothing.
    place: Vec<usize>,
    /// Every record up to it has ended.
    ended: u64,
    /// The last record that was launched.
    #[allow(dead_code, reason = "read by specs only, which plain builds erase")]
    launched_invocation: Ghost<nat>,
    #[allow(dead_code, reason = "read by specs only, which plain builds erase")]
    unit_states: Ghost<Seq<StateUnit>>,
}

/// All fields of the pool, so that a contract can say which of them a call changes.
#[allow(dead_code, reason = "used by specs only, which plain builds erase")]
ghost struct Lists {
    own: Seq<usize>,
    reads: Seq<usize>,
    begun: Seq<bool>,
    cut: Seq<bool>,
    last: Seq<u64>,
    spare: NestedLists<usize>,
    most: usize,
    free: Seq<usize>,
    going: Seq<(usize, u64)>,
    kept: Seq<KeptUnit>,
    place: Seq<usize>,
    ended: u64,
    launched: nat,
    unit: Seq<StateUnit>,
}

impl RecurrentStatePool {
    // ---------------------------------------------------------------- What one reads of it
    /// How many units there are, unit 0 included.
    pub closed spec fn units(self) -> nat {
        self.unit_states@.len()
    }

    /// Unit `u`.
    pub closed spec fn at(self, u: int) -> StateUnit {
        self.unit_states@[u]
    }

    /// How many request slots there are.
    pub closed spec fn request_slots(self) -> nat {
        self.own@.len()
    }

    /// Request slot `s` has a unit of its own.
    pub closed spec fn is_allocated(self, s: int) -> bool {
        0 <= s < self.own@.len() && self.own@[s] > 0
    }

    /// The step before the request slot's next one. **It is read off the unit**: it is the step
    /// whose state is in the unit that the request slot's next record reads. The batched requests
    /// say by themselves which step is their last one, and whoever joins the two compares these
    /// numbers.
    pub closed spec fn prior_step(self, s: int) -> Option<nat> {
        if self.begun@[s] {
            self.unit_states@[self.reads(s) as int].state_step
        } else {
            None
        }
    }

    /// **The state that the request slot goes on from is not from the middle of a batched
    /// request**: every step of the batched request that left it counts. Only such a state may be
    /// kept for others ([`RecurrentStatePool::offer_last_state`]).
    pub closed spec fn at_batched_request_end(self, s: int) -> bool {
        !self.cut@[s]
    }

    /// The request slot's last record. If it has had none, the last record that had ended when it
    /// got its unit.
    pub closed spec fn last(self, s: int) -> nat {
        self.last@[s] as nat
    }

    /// Every record up to it has ended.
    pub closed spec fn ended(self) -> nat {
        self.ended as nat
    }

    /// The last record that was launched. No request slot was in a later one, and no unit was
    /// written or used by a later one ([`RecurrentStatePool::lemma_launched`]).
    pub closed spec fn launched(self) -> nat {
        self.launched_invocation@
    }

    /// **The words for the request slot's next record.**
    pub closed spec fn next_unit_words(self, s: int) -> UnitWords {
        UnitWords {
            read_unit: self.reads(s),
            has_prior_state: self.prior_step(s) is Some,
            write_unit: self.own@[s],
        }
    }

    /// How many steps of the request slot's batched request are not judged yet.
    pub closed spec fn unjudged_step_count(self, s: int) -> nat {
        self.unjudged_units@[s].len()
    }

    /// The unit that holds the state after step `j` of these.
    pub closed spec fn unjudged_unit(self, s: int, j: int) -> usize {
        self.unjudged_units@[s][j]
    }

    /// How many steps a batched request may have if not all of them may count.
    pub closed spec fn most(self) -> nat {
        self.most as nat
    }

    /// How many units are free.
    pub closed spec fn free_unit_count(self) -> nat {
        self.free@.len()
    }

    /// How many units are set aside for those steps of the next record that may not count.
    pub closed spec fn reserved_unit_count(self) -> nat {
        self.apart as nat
    }

    /// Some request slot has no unit of its own.
    pub closed spec fn one_empty(self) -> bool {
        exists|s: int| 0 <= s < self.request_slots() && !#[trigger] self.is_allocated(s)
    }

    /// **How many units may be taken now**, beside those set aside: for a state that is to be kept,
    /// or, with `for_request`, for a request that arrives. A state that is to be kept leaves one
    /// unit for the next request, if a request slot has none.
    // verus-lint: allow(no-new-open-spec): the number that says when `try_allocate` and `offer_last_state` say no
    pub open spec fn can_have(self, for_request: bool) -> int {
        let n = self.free_unit_count() - self.reserved_unit_count() - if for_request
            || !self.one_empty() {
            0int
        } else {
            1
        };
        if n > 0 {
            n
        } else {
            0
        }
    }

    /// The free unit that is taken after `k` others.
    pub closed spec fn stock(self, k: int) -> usize {
        self.free@[self.free@.len() - 1 - k]
    }

    /// All fields of the pool.
    spec fn lists(self) -> Lists {
        Lists {
            own: self.own@,
            reads: self.shared_unit_to_read@,
            begun: self.begun@,
            cut: self.cut@,
            last: self.last@,
            spare: self.unjudged_units,
            most: self.most,
            free: self.free@,
            going: self.going@,
            kept: self.kept@,
            place: self.place@,
            ended: self.ended,
            launched: self.launched_invocation@,
            unit: self.unit_states@,
        }
    }

    /// The unit that the request slot's next record reads.
    spec fn reads(self, s: int) -> usize {
        if self.shared_unit_to_read@[s] > 0 {
            self.shared_unit_to_read@[s]
        } else {
            self.own@[s]
        }
    }

    /// The state after step `n` is kept, and a request may begin after it.
    pub closed spec fn offers(self, n: nat) -> bool {
        exists|i: int|
            0 <= i < self.kept@.len() && (#[trigger] self.kept@[i]).step == n && !self.kept@[i].gone
    }

    /// Nothing changed for request slot `t`: whether it has a unit, the words for its next record,
    /// its steps that are not judged, and what is in the units that it reads or that hold these
    /// steps.
    // verus-lint: allow(no-new-open-spec): what each move leaves as it was
    pub open spec fn slot_unchanged(self, was: RecurrentStatePool, t: int) -> bool {
        let r = self.next_unit_words(t).read_unit as int;
        &&& self.is_allocated(t) == was.is_allocated(t) && self.prior_step(t) == was.prior_step(t)
            && self.last(t) == was.last(t) && self.next_unit_words(t) == was.next_unit_words(t)
            && self.at_batched_request_end(t) == was.at_batched_request_end(t)
        &&& self.is_allocated(t) ==> self.at(r).state_step == was.at(r).state_step && self.at(
            r,
        ).written == was.at(r).written
        &&& self.unjudged_step_count(t) == was.unjudged_step_count(t) && self.same_unjudged_units(
            was,
            t,
        )
    }

    /// Each step of request slot `t` that is not judged is still in its unit, with the same
    /// content.
    #[verifier::opaque]
    pub open spec fn same_unjudged_units(self, was: RecurrentStatePool, t: int) -> bool {
        forall|j: int|
            0 <= j < was.unjudged_step_count(t) ==> #[trigger] self.same_unjudged_unit(was, t, j)
    }

    /// Step `j` of those of request slot `t` that are not judged is in the unit where it was, with
    /// the same content.
    // verus-lint: allow(no-new-open-spec): the same, for one step
    pub open spec fn same_unjudged_unit(self, was: RecurrentStatePool, t: int, j: int) -> bool {
        let u = was.unjudged_unit(t, j) as int;
        self.unjudged_unit(t, j) == u && self.at(u).state_step == was.at(u).state_step && self.at(
            u,
        ).written == was.at(u).written
    }

    /// Every request slot but `s` is as it was. **No unit's last use is earlier than before.**
    #[verifier::opaque]
    pub open spec fn unchanged_except(self, was: RecurrentStatePool, s: int) -> bool {
        &&& self.request_slots() == was.request_slots() && self.units() == was.units()
            && self.most() == was.most()
        &&& forall|t: int|
            0 <= t < was.request_slots() && t != s ==> #[trigger] self.slot_unchanged(was, t)
        &&& forall|u: int| 0 <= u < was.units() ==> #[trigger] was.at(u).used <= self.at(u).used
    }

    /// The same states are offered, and the same ones of them are claimed.
    #[verifier::opaque]
    pub open spec fn same_offers(self, was: RecurrentStatePool) -> bool {
        &&& forall|n: nat| #[trigger] self.offers(n) == was.offers(n)
        &&& forall|n: nat| #[trigger] self.claimed(n) == was.claimed(n)
        &&& forall|s: int, n: nat| #[trigger] self.unclaimed(s, n) == was.unclaimed(s, n)
    }

    /// The same for every state but the one after step `x`.
    spec fn same_beside(self, was: RecurrentStatePool, x: nat) -> bool {
        &&& forall|n: nat| n != x ==> #[trigger] self.offers(n) == was.offers(n)
        &&& forall|n: nat| n != x ==> #[trigger] self.claimed(n) == was.claimed(n)
        &&& forall|s: int, n: nat| n != x ==> #[trigger] self.unclaimed(s, n) == was.unclaimed(s, n)
    }

    /// A change at request slot `s` that launched nothing: `s` still has a unit, with the same last
    /// record, and the content of no unit changed.
    // verus-lint: allow(no-new-open-spec): what the verdict leaves as it was
    pub open spec fn passed(self, was: RecurrentStatePool, s: int) -> bool {
        &&& self.inv() && self.unchanged_except(was, s) && self.same_offers(was) && self.ended()
            == was.ended() && self.launched() == was.launched() && self.units() == was.units()
        &&& self.is_allocated(s) && self.last(s) == was.last(s) && self.same_inside(was)
            && self.free_unit_count() >= was.free_unit_count() && self.no_state_new(was, -1)
    }

    /// The step whose state unit `u` holds. `None` for a unit that is free, that was let go, or
    /// that is nobody's.
    // verus-lint: allow(no-new-open-spec): one unit, looked up
    pub open spec fn state_in(self, u: int) -> Option<nat> {
        if self.at(u).owner is Own || self.at(u).owner is OfferedState || self.at(
            u,
        ).owner is UnjudgedStep {
            self.at(u).state_step
        } else {
            None
        }
    }

    /// **No state was added**: each unit but `x` that holds a state held the same one before.
    #[verifier::opaque]
    pub open spec fn no_state_new(self, was: RecurrentStatePool, x: int) -> bool {
        forall|u: int|
            0 <= u < was.units() && u != x && #[trigger] self.state_in(u) is Some ==> self.state_in(
                u,
            ) == was.state_in(u)
    }

    /// **Each unit holds the state that it held**, and a unit that held none holds none.
    #[verifier::opaque]
    pub open spec fn same_unit_states(self, was: RecurrentStatePool) -> bool {
        self.units() == was.units() && forall|u: int|
            0 <= u < was.units() ==> #[trigger] self.state_in(u) == was.state_in(u)
    }

    /// `no_state_new` for every unit but those of the steps of request slot `s` that are not
    /// judged.
    #[verifier::opaque]
    pub open spec fn no_state_beside(self, was: RecurrentStatePool, s: int) -> bool {
        forall|u: int|
            0 <= u < was.units() && (forall|j: int|
                0 <= j < self.unjudged_step_count(s) ==> u != #[trigger] self.unjudged_unit(s, j))
                && (#[trigger] self.state_in(u)) is Some ==> self.state_in(u) == was.state_in(u)
    }

    /// Every unit that is free was free before, and no record used it since.
    #[verifier::opaque]
    pub open spec fn free_units_were_free(self, was: RecurrentStatePool) -> bool {
        forall|u: int|
            0 <= u < was.units() && (#[trigger] self.at(u)).owner is Free ==> was.at(
                u,
            ).owner is Free && self.at(u).used == was.at(u).used
    }

    /// For every unit that was not free, its content and the record that wrote it are as they were.
    #[verifier::opaque]
    pub open spec fn wrote_only_free_units(self, was: RecurrentStatePool) -> bool {
        forall|u: int|
            0 <= u < was.units() && !(was.at(u).owner is Free) ==> (#[trigger] self.at(
                u,
            )).state_step == was.at(u).state_step && self.at(u).written == was.at(u).written
    }

    /// For every unit, its content and the record that wrote it are as they were.
    #[verifier::opaque]
    pub open spec fn same_inside(self, was: RecurrentStatePool) -> bool {
        forall|u: int|
            0 <= u < was.units() ==> (#[trigger] self.at(u)).state_step == was.at(u).state_step
                && self.at(u).written == was.at(u).written
    }

    /// The same for every unit but those of the steps of request slot `s` that are not judged.
    #[verifier::opaque]
    pub open spec fn wrote_only_unjudged_units(self, was: RecurrentStatePool, s: int) -> bool {
        forall|u: int|
            0 <= u < was.units() && (forall|j: int|
                0 <= j < self.unjudged_step_count(s) ==> u != #[trigger] self.unjudged_unit(s, j))
                ==> (#[trigger] self.at(u)).state_step == was.at(u).state_step && self.at(u).written
                == was.at(u).written
    }

    /// The unit of step `j` of request slot `s` was free. It holds the state after `end`, record
    /// `record` wrote it, and every record that used it before has ended.
    // verus-lint: allow(no-new-open-spec): what a launch says of each unit that it writes
    pub open spec fn fresh(
        self,
        was: RecurrentStatePool,
        s: int,
        j: int,
        end: u64,
        record: u64,
    ) -> bool {
        let u = self.unjudged_unit(s, j) as int;
        let x = self.at(u);
        &&& 0 < u < self.units() && x.owner == (UnitOwner::UnjudgedStep {
            request_slot: s,
            step_index: j,
        }) && was.at(u).owner is Free
        &&& x.state_step == Some(end as nat) && x.written == record && x.used == record
        &&& was.at(u).used <= was.ended() && x.before == was.at(u).used
    }

    // ---------------------------------------------------------------- The invariant
    /// Unit `u` is where its owner says.
    spec fn stands(self, u: int) -> bool {
        match self.unit_states@[u].owner {
            UnitOwner::ScratchUnit => u == 0,
            UnitOwner::Free { free_index: at } => 0 <= at < self.free@.len() && self.free@[at] == u,
            UnitOwner::Own { request_slot } => 0 <= request_slot < self.own@.len()
                && self.own@[request_slot] == u,
            UnitOwner::UnjudgedStep { request_slot, step_index: at } => 0 <= request_slot
                < self.own@.len() && 0 <= at < self.unjudged_step_count(request_slot)
                && self.unjudged_unit(request_slot, at) == u,
            UnitOwner::OfferedState { kept_index: at } => 0 <= at < self.kept@.len()
                && self.kept@[at].unit == u,
            UnitOwner::Going { release_index: at } => 0 <= at < self.going@.len()
                && self.going@[at].0 == u,
        }
    }

    spec fn free_ok(self, i: int) -> bool {
        let u = self.free@[i] as int;
        0 < u < self.units() && self.unit_states@[u].owner == (UnitOwner::Free { free_index: i })
            && self.unit_states@[u].used <= self.ended
    }

    /// A unit that was let go waits for its last use, and no longer.
    spec fn going_ok(self, i: int) -> bool {
        let (u, until) = (self.going@[i].0 as int, self.going@[i].1);
        0 < u < self.units() && self.unit_states@[u].owner == (UnitOwner::Going {
            release_index: i,
        }) && self.unit_states@[u].used == until
    }

    /// Record `last` is the unit's last use, or both `last` and every record that used the unit
    /// have ended.
    spec fn used_till(self, u: int, last: u64) -> bool {
        if last > self.ended {
            self.unit_states@[u].used == last
        } else {
            self.unit_states@[u].used <= self.ended
        }
    }

    spec fn kept_ok(self, i: int) -> bool {
        let k = self.kept@[i];
        let x = self.unit_states@[k.unit as int];
        0 < k.unit < self.units() && x.owner == (UnitOwner::OfferedState { kept_index: i })
            && x.state_step == Some(k.step as nat) && self.used_till(k.unit as int, k.last)
            && self.place@[k.unit as int] == i
    }

    /// The state that the request slot goes on from is in its own unit.
    spec fn own_ran(self, s: int) -> bool {
        self.begun@[s] && self.shared_unit_to_read@[s] == 0
    }

    /// The request slot's last record was given the slot's own unit: the state that the batched
    /// request starts from is there, or its steps wait for a verdict and there is no state before
    /// them. Such a batched request names the unit too, though it holds nothing, and a kernel may
    /// load what it is given.
    spec fn own_named(self, s: int) -> bool {
        self.shared_unit_to_read@[s] == 0 && (self.begun@[s] || self.unjudged_step_count(s) > 0)
    }

    /// Request slot `s`: its unit is its own, no record of another holder still uses it, and the
    /// unit that its next record reads holds the state after the step before.
    spec fn request_slot_unit_ok(self, s: int) -> bool {
        let (u, r) = (self.own@[s] as int, self.shared_unit_to_read@[s] as int);
        if u == 0 {
            r == 0 && self.begun@[s] == false && self.unjudged_step_count(s) == 0
        } else {
            &&& 0 < u < self.units() && self.unit_states@[u].owner == (UnitOwner::Own {
                request_slot: s,
            }) && self.unit_states@[u].before <= self.ended && self.unjudged_step_count(s)
                <= self.most
            &&& self.used_till(
                u,
                if self.own_named(s) {
                    self.last@[s]
                } else {
                    0
                },
            )
            &&& !self.own_ran(s) ==> self.unit_states@[u].state_step is None
            &&& r > 0 ==> r < self.units() && self.unit_states@[r].owner is OfferedState
                && self.begun@[s]
            &&& self.begun@[s] ==> self.unit_states@[self.reads(s) as int].state_step is Some
        }
    }

    /// The unit of step `j` of request slot `s`, which is not judged yet: the request slot's last
    /// record wrote it and is its last use.
    spec fn unjudged_unit_ok(self, s: int, j: int) -> bool {
        let u = self.unjudged_unit(s, j) as int;
        &&& 0 < u < self.units() && self.unit_states@[u].owner == (UnitOwner::UnjudgedStep {
            request_slot: s,
            step_index: j,
        }) && self.unit_states@[u].state_step is Some
        &&& self.unit_states@[u].before <= self.ended && self.unit_states@[u].used == self.last@[s]
            && self.unit_states@[u].written == self.last@[s]
    }

    /// The lists by request slot are equally long, and so are those by unit.
    spec fn lens(self) -> bool {
        &&& self.units() > 0 && self.units() <= usize::MAX
            && self.unit_states@[0].owner is ScratchUnit && self.place@.len() == self.units()
        &&& self.shared_unit_to_read@.len() == self.request_slots() && self.begun@.len()
            == self.request_slots() && self.cut@.len() == self.request_slots() && self.last@.len()
            == self.request_slots() && self.unjudged_units@.len() == self.request_slots()
    }

    /// Every entry of every list is right.
    #[verifier::opaque]
    spec fn list_entries_ok(self) -> bool {
        &&& self.lens()
        &&& forall|i: int| 0 <= i < self.free@.len() ==> #[trigger] self.free_ok(i)
        &&& forall|i: int| 0 <= i < self.going@.len() ==> #[trigger] self.going_ok(i)
        &&& forall|i: int| 0 <= i < self.kept@.len() ==> #[trigger] self.kept_ok(i)
        &&& forall|s: int| 0 <= s < self.request_slots() ==> #[trigger] self.request_slot_unit_ok(s)
        &&& forall|s: int, j: int|
            0 <= s < self.request_slots() && 0 <= j < self.unjudged_step_count(s)
                ==> #[trigger] self.unjudged_unit_ok(s, j)
    }

    /// Every unit is where its owner says.
    #[verifier::opaque]
    spec fn core(self) -> bool {
        self.list_entries_ok() && forall|u: int| 0 <= u < self.units() ==> #[trigger] self.stands(u)
    }

    /// The same, while unit `x` has no owner: a call takes it out of one list and puts it into
    /// another.
    #[verifier::opaque]
    spec fn loose(self, x: int) -> bool {
        &&& self.list_entries_ok() && 0 < x < self.units()
            && self.unit_states@[x].owner is ScratchUnit
        &&& forall|u: int| 0 <= u < self.units() && u != x ==> #[trigger] self.stands(u)
    }

    /// A state that the cache let go is there only while a request slot still has to read it.
    spec fn gone_read(self, i: int) -> bool {
        self.kept@[i].gone ==> exists|s: int|
            0 <= s < self.shared_unit_to_read@.len() && #[trigger] self.shared_unit_to_read@[s]
                == self.kept@[i].unit
    }

    /// A unit waits only for a record that is still running.
    spec fn release_is_pending(self, i: int) -> bool {
        self.going@[i].1 > self.ended
    }

    /// **No unit is held back**: each one that nobody needs is free, or will be when a record that
    /// is running has ended. Unit `u` is left out, because a call is about to handle it.
    spec fn tidy_but(self, u: int) -> bool {
        &&& forall|i: int|
            0 <= i < self.kept@.len() && self.kept@[i].unit != u ==> #[trigger] self.gone_read(i)
        &&& forall|i: int| 0 <= i < self.going@.len() ==> #[trigger] self.release_is_pending(i)
    }

    /// No record later than the last one launched is named anywhere, and each state that nobody has
    /// claimed is of a request slot that has a unit.
    #[verifier::opaque]
    spec fn known(self) -> bool {
        &&& self.ended <= self.launched_invocation@
        &&& forall|s: int|
            0 <= s < self.last@.len() ==> #[trigger] self.last@[s] <= self.launched_invocation@
        &&& forall|u: int|
            0 <= u < self.unit_states@.len() ==> (#[trigger] self.unit_states@[u]).used
                <= self.launched_invocation@ && self.unit_states@[u].written
                <= self.launched_invocation@
        &&& forall|i: int| 0 <= i < self.kept@.len() ==> #[trigger] self.claimed_or_allocated(i)
    }

    /// The state is claimed by the cache, or it is of a request slot that has a unit. No record
    /// later than the last one launched uses it.
    spec fn claimed_or_allocated(self, i: int) -> bool {
        self.kept@[i].last <= self.launched_invocation@ && (self.kept@[i].left_by_slot matches Some(
            s,
        ) ==> self.is_allocated(s as int) && !self.kept@[i].gone)
    }

    /// Request slot `s` left the state after step `n`, and no page of the prefix cache leads to it
    /// yet.
    pub closed spec fn unclaimed(self, s: int, n: nat) -> bool {
        exists|i: int|
            0 <= i < self.kept@.len() && (#[trigger] self.kept@[i]).step == n && !self.kept@[i].gone
                && (self.kept@[i].left_by_slot matches Some(t) && t == s)
    }

    /// The state after step `n` is kept, and a page of the prefix cache leads to it:
    /// [`RecurrentStatePool::claim_state_for_cache`] said so.
    pub closed spec fn claimed(self, n: nat) -> bool {
        exists|i: int|
            0 <= i < self.kept@.len() && (#[trigger] self.kept@[i]).step == n && !self.kept@[i].gone
                && self.kept@[i].left_by_slot is None
    }

    /// **The invariant.** The owner map is right, no unit is held back, and no record that was not
    /// launched is named.
    pub closed spec fn inv(self) -> bool {
        self.core() && self.tidy_but(0) && self.known()
    }

    /// The lists of the request slots are those of `was`.
    spec fn same_request_slots(self, was: RecurrentStatePool) -> bool {
        self.own@ == was.own@ && self.shared_unit_to_read@ == was.shared_unit_to_read@
            && self.begun@ == was.begun@ && self.cut@ == was.cut@ && self.last@ == was.last@
            && self.unjudged_units@ == was.unjudged_units@ && self.most == was.most && self.ended
            == was.ended && self.launched_invocation@ == was.launched_invocation@
    }

    /// What is in the units, and which records use them, is as it was. Who owns them is not said.
    spec fn same_facts(self, was: RecurrentStatePool) -> bool {
        self.units() == was.units() && forall|x: int|
            0 <= x < was.units() ==> (#[trigger] self.unit_states@[x]).state_step
                == was.unit_states@[x].state_step && self.unit_states@[x].written
                == was.unit_states@[x].written && self.unit_states@[x].used
                == was.unit_states@[x].used && self.unit_states@[x].before
                == was.unit_states@[x].before
    }

    /// Unit `x` is a request slot's, or holds a state that is kept.
    spec fn is_kept_for(self, x: int) -> bool {
        self.unit_states@[x].owner is Own || self.unit_states@[x].owner is OfferedState
            || self.unit_states@[x].owner is UnjudgedStep
    }

    /// The same content, each request slot has the units that it had, and nobody has another one.
    spec fn same_content(self, was: RecurrentStatePool) -> bool {
        &&& self.same_facts(was) && forall|x: int|
            0 <= x < was.units() && (was.unit_states@[x].owner is Own
                || was.unit_states@[x].owner is UnjudgedStep)
                ==> #[trigger] self.unit_states@[x].owner == was.unit_states@[x].owner
        &&& self.none_for(was)
    }

    /// Nobody got a unit that nobody had.
    spec fn none_for(self, was: RecurrentStatePool) -> bool {
        forall|x: int| 0 <= x < was.units() && #[trigger] self.is_kept_for(x) ==> was.is_kept_for(x)
    }

    /// The owners after entry `i` left the list of kept states and the last entry took its place.
    spec fn without_kept(unit: Seq<StateUnit>, kept: Seq<KeptUnit>, i: int) -> Seq<StateUnit> {
        let (u, moved) = (kept[i].unit as int, kept.last().unit as int);
        let at = if i < kept.len() - 1 {
            unit.update(
                moved,
                StateUnit { owner: UnitOwner::OfferedState { kept_index: i }, ..unit[moved] },
            )
        } else {
            unit
        };
        at.update(u, StateUnit { owner: UnitOwner::ScratchUnit, ..unit[u] })
    }

    /// The same for the list of units that wait.
    spec fn without_going(unit: Seq<StateUnit>, going: Seq<(usize, u64)>, i: int) -> Seq<
        StateUnit,
    > {
        let (u, moved) = (going[i].0 as int, going.last().0 as int);
        let at = if i < going.len() - 1 {
            unit.update(
                moved,
                StateUnit { owner: UnitOwner::Going { release_index: i }, ..unit[moved] },
            )
        } else {
            unit
        };
        at.update(u, StateUnit { owner: UnitOwner::ScratchUnit, ..unit[u] })
    }

    /// The owners after request slot `s` left the state in unit `own` for others and went on in
    /// unit `fresh`.
    spec fn held(unit: Seq<StateUnit>, own: int, fresh: int, s: int, at: int) -> Seq<StateUnit> {
        let x = unit[fresh];
        unit.update(
            own,
            StateUnit { owner: UnitOwner::OfferedState { kept_index: at }, ..unit[own] },
        ).update(
            fresh,
            StateUnit {
                owner: UnitOwner::Own { request_slot: s },
                state_step: None,
                before: x.used,
                ..x
            },
        )
    }

    /// What the free unit `x` becomes when step `at` of the request slot's batched request gets it.
    spec fn step_unit(x: StateUnit, s: int, at: int, end: u64, record: u64) -> StateUnit {
        StateUnit {
            owner: UnitOwner::UnjudgedStep { request_slot: s, step_index: at },
            state_step: Some(end as nat),
            written: record as nat,
            used: record as nat,
            before: x.used,
        }
    }

    /// The units when record `record` names unit `own`, where `is_named` says so.
    spec fn named(unit: Seq<StateUnit>, own: int, is_named: bool, record: u64) -> Seq<StateUnit> {
        if is_named {
            unit.update(own, StateUnit { used: record as nat, ..unit[own] })
        } else {
            unit
        }
    }

    /// The owners after unit `u`, which held a step of the batched request, became the request
    /// slot's own. The unit that it had before has no owner.
    spec fn taken_over(unit: Seq<StateUnit>, own: int, u: int, s: int) -> Seq<StateUnit> {
        unit.update(own, StateUnit { owner: UnitOwner::ScratchUnit, ..unit[own] }).update(
            u,
            StateUnit { owner: UnitOwner::Own { request_slot: s }, ..unit[u] },
        )
    }

    /// Unit `u` was taken from the free ones.
    spec fn taken(self, was: RecurrentStatePool, u: usize) -> bool {
        &&& self.loose(u as int) && was.free@.len() > 0 && u == was.free@.last()
            && was.unit_states@[u as int].owner is Free && self.unit_states@[u as int].used
            <= self.ended
        &&& self.lists() == (Lists {
            free: was.free@.drop_last(),
            unit: was.unit_states@.update(
                u as int,
                StateUnit { owner: UnitOwner::ScratchUnit, ..was.unit_states@[u as int] },
            ),
            ..was.lists()
        })
    }

    /// Unit `u` was given back: it is free, or waits for record `until`.
    spec fn away(self, was: RecurrentStatePool, u: usize, until: u64) -> bool {
        &&& self.core() && self.same_request_slots(was) && self.same_content(was) && self.kept@
            == was.kept@ && !self.is_kept_for(u as int)
        &&& self.going@ == was.going@ || until > was.ended && self.going@ == was.going@.push(
            (u, until),
        )
        &&& self.free@.len() >= was.free@.len() && (until > was.ended ==> self.free@ == was.free@)
    }

    /// Entry `i` left the list of kept states, and its unit has no owner.
    spec fn took(self, was: RecurrentStatePool, i: int) -> bool {
        let k = was.kept@[i];
        self.loose(k.unit as int) && self.same_request_slots(was) && self.same_content(was)
            && self.going@ == was.going@ && self.free@ == was.free@ && self.used_till(
            k.unit as int,
            k.last,
        ) && self.kept_less(was, i)
    }

    /// Unit `x` holds a kept state, or belongs to another request slot than `s`: a call for `s`
    /// leaves its content alone.
    spec fn others(self, x: int, s: int) -> bool {
        match self.unit_states@[x].owner {
            UnitOwner::OfferedState { .. } => true,
            UnitOwner::Own { request_slot } => request_slot != s,
            UnitOwner::UnjudgedStep { request_slot, .. } => request_slot != s,
            _ => false,
        }
    }

    /// Request slot `s` wrote its own unit in record `record`, and reads it next.
    spec fn own_written(self, was: RecurrentStatePool, s: int, end: u64, record: u64) -> bool {
        let own = was.own@[s] as int;
        self.lists() == (Lists {
            reads: was.shared_unit_to_read@.update(s, 0),
            begun: was.begun@.update(s, true),
            cut: was.cut@.update(s, false),
            last: was.last@.update(s, record),
            unit: was.unit_states@.update(
                own,
                StateUnit {
                    state_step: Some(end as nat),
                    written: record as nat,
                    used: record as nat,
                    ..was.unit_states@[own]
                },
            ),
            ..was.lists()
        })
    }

    /// Request slot `s` was in record `record`, which read the slot's own unit if the batched
    /// request's state was there.
    spec fn own_read(self, was: RecurrentStatePool, s: int, record: u64) -> bool {
        let own = was.own@[s] as int;
        self.lists() == (Lists {
            last: was.last@.update(s, record),
            unit: if was.own_ran(s) {
                was.unit_states@.update(
                    own,
                    StateUnit { used: record as nat, ..was.unit_states@[own] },
                )
            } else {
                was.unit_states@
            },
            ..was.lists()
        })
    }

    /// Record `record` uses unit `u` too, and nothing else changed for any unit.
    spec fn read_too(self, was: RecurrentStatePool, u: int, record: u64) -> bool {
        &&& self.units() == was.units() && self.free@ == was.free@ && self.unit_states@[u].used
            >= record
        &&& forall|x: int|
            0 <= x < was.units() ==> (#[trigger] self.unit_states@[x]).used
                >= was.unit_states@[x].used && self.unit_states@[x].owner
                == was.unit_states@[x].owner && self.unit_states@[x].state_step
                == was.unit_states@[x].state_step && self.unit_states@[x].written
                == was.unit_states@[x].written && self.unit_states@[x].before
                == was.unit_states@[x].before && (x != u ==> self.unit_states@[x]
                == was.unit_states@[x])
    }

    /// The batched request of request slot `s` has one more step in flight, in unit `u`, which was
    /// free. If it does not start from a kept state, its record uses the request slot's own unit
    /// too.
    spec fn spare_added(
        self,
        was: RecurrentStatePool,
        s: int,
        u: usize,
        end: u64,
        record: u64,
    ) -> bool {
        &&& was.free@.len() > 0 && u == was.free@.last() && was.unit_states@[u as int].owner is Free
            && self.unjudged_units@ == was.unjudged_units@.update(s, was.unjudged_units@[s].push(u))
        &&& self.lists() == (Lists {
            free: was.free@.drop_last(),
            spare: self.unjudged_units,
            unit: Self::named(
                was.unit_states@.update(
                    u as int,
                    Self::step_unit(
                        was.unit_states@[u as int],
                        s,
                        was.unjudged_step_count(s) as int,
                        end,
                        record,
                    ),
                ),
                was.own@[s] as int,
                was.shared_unit_to_read@[s] == 0,
                record,
            ),
            ..was.lists()
        })
    }

    /// The request slot's next record reads what it was to read, and the slot's first steps that
    /// are not judged are where they were.
    spec fn still_reads(self, was: RecurrentStatePool, s: int) -> bool {
        self.next_unit_words(s) == was.next_unit_words(s) && self.prior_step(s) == was.prior_step(s)
            && self.at_batched_request_end(s) == was.at_batched_request_end(s)
            && self.unjudged_step_count(s) <= was.unjudged_step_count(s) && forall|j: int|
            0 <= j < self.unjudged_step_count(s) ==> #[trigger] self.unjudged_unit(s, j)
                == was.unjudged_unit(s, j)
    }

    /// Entry `i` left the list of kept states, and the last entry took its place.
    spec fn kept_less(self, was: RecurrentStatePool, i: int) -> bool {
        let n = was.kept@.len() - 1;
        self.kept@.len() == n && forall|j: int|
            0 <= j < n ==> #[trigger] self.kept@[j] == was.kept@[if j == i {
                n
            } else {
                j
            }]
    }

    /// Only entries that request slot `s` left may have been dropped.
    spec fn others_say(self, was: RecurrentStatePool, s: usize) -> bool {
        &&& forall|n: nat| #[trigger] self.claimed(n) == was.claimed(n)
        &&& forall|t: int, n: nat| t != s ==> #[trigger] self.unclaimed(t, n) == was.unclaimed(t, n)
    }

    // ---------------------------------------------------------------- The moves
    /// **`units` units for `request_slots` request slots**, all free but unit 0. A batched request
    /// has at most `most` steps if not all of them may count, and those of one record have at most
    /// `apart` such steps together.
    pub fn new(units: usize, request_slots: usize, most: usize, apart: usize) -> (r:
        RecurrentStatePool)
        requires
            units > 0,
        ensures
            r.inv() && r.units() == units && r.request_slots() == request_slots && r.ended() == 0
                && r.most() == most && r.launched() == 0,
            forall|s: int|
                0 <= s < request_slots ==> !#[trigger] r.is_allocated(s) && r.unjudged_step_count(s)
                    == 0,
            forall|x: int| 0 <= x < units ==> (#[trigger] r.state_in(x)) is None,
            forall|n: nat| !#[trigger] r.offers(n) && !#[trigger] r.claimed(n),
            forall|s: int, n: nat| !#[trigger] r.unclaimed(s, n),
    {
        let mut place: Vec<usize> = Vec::with_capacity(units);
        while place.len() < units
            invariant
                place@.len() <= units,
            decreases units - place@.len(),
        {
            place.push(0);
        }
        let mut free: Vec<usize> = Vec::with_capacity(units);
        let mut u: usize = 1;
        while u < units
            invariant
                1 <= u <= units && free@.len() == u - 1,
                forall|i: int| 0 <= i < free@.len() ==> #[trigger] free@[i] == i + 1,
            decreases units - u,
        {
            free.push(u);
            u += 1;
        }
        let mut own: Vec<usize> = Vec::with_capacity(request_slots);
        let mut reads: Vec<usize> = Vec::with_capacity(request_slots);
        let mut begun: Vec<bool> = Vec::with_capacity(request_slots);
        let mut cut: Vec<bool> = Vec::with_capacity(request_slots);
        let mut last: Vec<u64> = Vec::with_capacity(request_slots);
        let mut spare: NestedLists<usize> = NestedLists::new();
        while own.len() < request_slots
            invariant
                own@.len() <= request_slots && reads@.len() == own@.len() && begun@.len()
                    == own@.len() && cut@.len() == own@.len() && last@.len() == own@.len()
                    && spare@.len() == own@.len(),
                forall|s: int|
                    0 <= s < own@.len() ==> #[trigger] own@[s] == 0 && reads@[s] == 0 && begun@[s]
                        == false && last@[s] == 0 && spare@[s].len() == 0,
            decreases request_slots - own@.len(),
        {
            own.push(0);
            reads.push(0);
            begun.push(false);
            cut.push(false);
            last.push(0);
            let row = spare.push_list();
            spare.put_list(row, Vec::with_capacity(most));
        }
        let ghost unit = Seq::new(
            units as nat,
            |u: int|
                StateUnit {
                    owner: if u == 0 {
                        UnitOwner::ScratchUnit
                    } else {
                        UnitOwner::Free { free_index: u - 1 }
                    },
                    state_step: None,
                    written: 0,
                    used: 0,
                    before: 0,
                },
        );
        let r = RecurrentStatePool {
            own,
            shared_unit_to_read: reads,
            begun,
            cut,
            last,
            unjudged_units: spare,
            most,
            apart,
            free,
            going: Vec::with_capacity(units),
            kept: Vec::with_capacity(units),
            place,
            ended: 0,
            launched_invocation: Ghost(0),
            unit_states: Ghost(unit),
        };
        proof {
            r.lemma_new();
        }
        r
    }

    /// **No record in flight uses a state after step `n` that a request may begin from**: the
    /// record that wrote it is over, and so are those that read it.
    pub closed spec fn rested(self, n: nat) -> bool {
        forall|i: int|
            0 <= i < self.kept@.len() && (#[trigger] self.kept@[i]).step == n && !self.kept@[i].gone
                && self.kept@[i].left_by_slot is None
                ==> self.unit_states@[self.kept@[i].unit as int].used <= self.ended
    }

    /// Whether that is so. To be asked before a copy reads such a state on a queue of its own.
    pub fn is_rested(&self, step: u64) -> (b: bool)
        requires
            self.inv(),
        ensures
            b ==> self.rested(step as nat),
    {
        let mut i: usize = 0;
        while i < self.kept.len()
            invariant
                self.inv() && i <= self.kept@.len(),
                forall|j: int|
                    0 <= j < i && (#[trigger] self.kept@[j]).step == step && !self.kept@[j].gone
                        && self.kept@[j].left_by_slot is None
                        ==> self.unit_states@[self.kept@[j].unit as int].used <= self.ended,
            decreases self.kept@.len() - i,
        {
            let k = self.kept[i];
            if k.step == step && !k.gone && k.left_by_slot.is_none() && k.last > self.ended {
                return false;
            }
            proof {
                reveal(RecurrentStatePool::core);
                reveal(RecurrentStatePool::list_entries_ok);
                assert(self.kept_ok(i as int));
            }
            i += 1;
        }
        true
    }

    /// **Allocates a unit to request slot `s`.** `false`: none is free beside those set aside for
    /// steps that may not count, and nothing changed. A request that arrives waits then, and no
    /// record lacks its units.
    pub fn try_allocate(&mut self, s: usize) -> (ok: bool)
        requires
            old(self).inv() && s < old(self).request_slots() && !old(self).is_allocated(s as int),
        ensures
            final(self).inv() && final(self).no_state_new(*old(self), -1)
                && final(self).unchanged_except(*old(self), s as int) && final(self).same_offers(
                *old(self),
            ) && final(self).ended() == old(self).ended() && final(self).launched() == old(
                self,
            ).launched(),
            ok == (old(self).can_have(true) > 0),
            ok ==> final(self).is_allocated(s as int) && final(self).prior_step(s as int) is None
                && final(self).last(s as int) == final(self).ended() && final(self).next_unit_words(
                s as int,
            ).read_unit == final(self).next_unit_words(s as int).write_unit
                && final(self).unjudged_step_count(s as int) == 0,
            !ok ==> *final(self) == *old(self),
    {
        if self.available_units_now(true) == 0 {
            proof {
                self.lemma_itself(s as int);
            }
            return false;
        }
        self.try_reallocate(s)
    }

    /// **Allocates a unit again to request slot `s`, whose request just left.** It takes any free
    /// unit, even one that is set aside: the slot gave one back right before, so a record still
    /// finds as many as it may want. `false`: none is free, and nothing changed.
    pub fn try_reallocate(&mut self, s: usize) -> (ok: bool)
        requires
            old(self).inv() && s < old(self).request_slots() && !old(self).is_allocated(s as int),
        ensures
            final(self).inv() && final(self).no_state_new(*old(self), -1)
                && final(self).unchanged_except(*old(self), s as int) && final(self).same_offers(
                *old(self),
            ) && final(self).ended() == old(self).ended() && final(self).launched() == old(
                self,
            ).launched(),
            ok == (old(self).free_unit_count() > 0),
            ok ==> final(self).is_allocated(s as int) && final(self).prior_step(s as int) is None
                && final(self).last(s as int) == final(self).ended() && final(self).next_unit_words(
                s as int,
            ).read_unit == final(self).next_unit_words(s as int).write_unit
                && final(self).unjudged_step_count(s as int) == 0,
            !ok ==> *final(self) == *old(self),
    {
        let ghost was = *self;
        proof {
            self.lemma_itself(s as int);
            self.lemma_request_slot(s as int);
        }
        let Some(u) = self.take_free() else {
            return false;
        };
        let ghost mid = *self;
        self.own.set(s, u);
        self.begun.set(s, false);
        self.last.set(s, self.ended);
        proof {
            let x = self.unit_states@[u as int];
            self.unit_states@ = self.unit_states@.update(
                u as int,
                StateUnit {
                    owner: UnitOwner::Own { request_slot: s as int },
                    state_step: None,
                    before: x.used,
                    ..x
                },
            );
            self.lemma_allocated(was, mid, s, u);
        }
        true
    }

    /// **The request at request slot `s` begins after the state after step `step`**, to which a
    /// page of the prefix cache leads. `false`: the state is not kept, or only the request slot
    /// that left it may use it, since its page is not in the cache yet. Then nothing changed.
    pub fn resume_from_state(&mut self, s: usize, step: u64) -> (ok: bool)
        requires
            old(self).inv() && old(self).is_allocated(s as int) && old(self).prior_step(
                s as int,
            ) is None && old(self).unjudged_step_count(s as int) == 0,
        ensures
            final(self).inv() && final(self).no_state_new(*old(self), -1)
                && final(self).unchanged_except(*old(self), s as int) && final(self).same_offers(
                *old(self),
            ) && final(self).ended() == old(self).ended() && final(self).launched() == old(
                self,
            ).launched(),
            ok == old(self).claimed(step as nat),
            ok && old(self).rested(step as nat) ==> final(self).at(
                final(self).next_unit_words(s as int).read_unit as int,
            ).used <= final(self).ended(),
            ok ==> final(self).is_allocated(s as int) && final(self).prior_step(s as int) == Some(
                step as nat,
            ) && final(self).last(s as int) == old(self).last(s as int)
                && final(self).unjudged_step_count(s as int) == 0,
            !ok ==> *final(self) == *old(self),
    {
        let ghost was = *self;
        proof {
            self.lemma_request_slot(s as int);
            self.lemma_itself(s as int);
        }
        let mut i: usize = 0;
        while i < self.kept.len()
            invariant
                *self == was && was == *old(self) && was.inv() && was.is_allocated(s as int)
                    && was.prior_step(s as int) is None && was.unjudged_step_count(s as int) == 0
                    && s < was.request_slots() && was.lens(),
                was.unchanged_except(was, s as int) && was.same_offers(was),
                i <= self.kept@.len() && forall|j: int|
                    0 <= j < i ==> (#[trigger] self.kept@[j]).step != step || self.kept@[j].gone
                        || self.kept@[j].left_by_slot is Some,
            decreases self.kept@.len() - i,
        {
            if self.kept[i].step == step && !self.kept[i].gone
                && self.kept[i].left_by_slot.is_none() {
                self.shared_unit_to_read.set(s, self.kept[i].unit);
                self.begun.set(s, true);
                proof {
                    self.lemma_began(was, s as int, i as int);
                    reveal(RecurrentStatePool::core);
                    reveal(RecurrentStatePool::list_entries_ok);
                    assert(was.kept_ok(i as int));
                    assert(self.next_unit_words(s as int).read_unit == was.kept@[i as int].unit);
                }
                return true;
            }
            i += 1;
        }
        false
    }

    /// **Launches the request slot's batched request in record `record`, with `end` as its last
    /// step there**: the words for the parameter block.
    ///
    /// The unit that is read holds the state after the batched request's step before, and an
    /// earlier record wrote it. The unit that is written is the request slot's own: every record
    /// that used it before the request slot had it has ended. The two are the same unit, or the one
    /// that is read is kept for others and nobody writes it. This record uses both.
    pub fn launch(&mut self, s: usize, end: u64, record: u64) -> (w: UnitWords)
        requires
            old(self).inv() && old(self).is_allocated(s as int) && old(self).unjudged_step_count(
                s as int,
            ) == 0,
            // A record later than the last one launched meets this for every request slot
            // (`lemma_launched`).
            old(self).ended() < record && old(self).last(s as int) < record,
            old(self).prior_step(s as int) is Some ==> old(self).at(
                old(self).next_unit_words(s as int).read_unit as int,
            ).written < record,
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), s as int)
                && final(self).same_offers(*old(self)) && final(self).ended() == old(self).ended(),
            final(self).launched() == if record > old(self).launched() {
                record as nat
            } else {
                old(self).launched()
            },
            w == old(self).next_unit_words(s as int) && 0 < w.read_unit < old(self).units() && 0
                < w.write_unit < old(self).units(),
            // The unit that is written held nothing, or the state that the batched request starts
            // from.
            final(self).no_state_new(*old(self), w.write_unit as int) && (old(self).state_in(
                w.write_unit as int,
            ) is Some ==> w.has_prior_state && w.read_unit == w.write_unit),
            final(self).state_in(w.write_unit as int) == Some(end as nat) && (w.has_prior_state
                ==> old(self).state_in(w.read_unit as int) == old(self).prior_step(s as int)),
            w.has_prior_state == (old(self).prior_step(s as int) is Some),
            w.has_prior_state ==> old(self).at(w.read_unit as int).state_step == old(
                self,
            ).prior_step(s as int),
            old(self).at(w.write_unit as int).owner == (UnitOwner::Own { request_slot: s as int })
                && old(self).at(w.write_unit as int).before <= old(self).ended(),
            w.read_unit == w.write_unit || old(self).at(w.read_unit as int).owner is OfferedState,
            final(self).at(w.read_unit as int).used >= record && final(self).at(
                w.write_unit as int,
            ).used >= record,
            final(self).at(w.write_unit as int).state_step == Some(end as nat) && final(self).at(
                w.write_unit as int,
            ).written == record && final(self).at(w.write_unit as int).owner == old(self).at(
                w.write_unit as int,
            ).owner,
            forall|u: int|
                0 <= u < old(self).units() && u != w.write_unit ==> (#[trigger] final(self).at(
                    u,
                )).state_step == old(self).at(u).state_step && final(self).at(u).written == old(
                    self,
                ).at(u).written,
            final(self).is_allocated(s as int) && final(self).prior_step(s as int) == Some(
                end as nat,
            ) && final(self).last(s as int) == record && final(self).unjudged_step_count(s as int)
                == 0 && final(self).free_unit_count() >= old(self).free_unit_count(),
            final(self).next_unit_words(s as int) == (UnitWords {
                read_unit: w.write_unit,
                has_prior_state: true,
                write_unit: w.write_unit,
            }) && final(self).at_batched_request_end(s as int),
            // No unit became free or was taken, and each kept state is where it was.
            final(self).same_stock(*old(self)) && forall|u: int, n: nat| #[trigger]
                old(self).rests_in(u, n) ==> final(self).rests_in(u, n),
    {
        let ghost was = *self;
        proof {
            self.lemma_request_slot(s as int);
        }
        let (own, r, has) = (self.own[s], self.shared_unit_to_read[s], self.begun[s]);
        self.tell(record);
        let ghost sent = *self;
        if r > 0 {
            self.note_reader(r, record);
        }
        let ghost mid = *self;
        self.write_own(s, end, record);
        let ghost done = *self;
        if r > 0 {
            proof {
                mid.lemma_rest_there(sent);
                done.lemma_rest_there(mid);
                assert(done.unit_states@[r as int].used > done.ended);
            }
            self.let_out(r);
        } else {
            proof {
                done.lemma_rest_there(sent);
            }
        }
        proof {
            sent.lemma_rest_there(was);
            assert(done.own_written(mid, s as int, end, done.last@[s as int]));
            self.lemma_row_went(was, sent, mid, done, s as int);
        }
        UnitWords {
            read_unit: if r > 0 {
                r
            } else {
                own
            },
            has_prior_state: has,
            write_unit: own,
        }
    }

    /// Notes that record `record` is launched, if it was not before.
    fn tell(&mut self, record: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).same_offers(*old(self)),
            final(self).lists() == (Lists {
                launched: if record > old(self).launched_invocation@ {
                    record as nat
                } else {
                    old(self).launched_invocation@
                },
                ..old(self).lists()
            }),
    {
        let ghost was = *self;
        proof {
            self.launched_invocation@ = if record > self.launched_invocation@ {
                record as nat
            } else {
                self.launched_invocation@
            };
            self.lemma_launch_keeps_offers(was);
        }
    }

    /// The request slot's own unit holds the state after `end` once record `record` has run, and
    /// the request slot reads it next.
    fn write_own(&mut self, s: usize, end: u64, record: u64)
        requires
            old(self).inv() && old(self).is_allocated(s as int) && old(self).unjudged_step_count(
                s as int,
            ) == 0 && old(self).ended < record <= old(self).launched_invocation@ && old(
                self,
            ).last@[s as int] < record,
        ensures
            final(self).core() && final(self).tidy_but(
                old(self).shared_unit_to_read@[s as int] as int,
            ) && final(self).known() && final(self).same_offers(*old(self)),
            final(self).own_written(*old(self), s as int, end, record),
    {
        let ghost was = *self;
        proof {
            self.lemma_request_slot(s as int);
        }
        let own = self.own[s];
        self.shared_unit_to_read.set(s, 0);
        self.begun.set(s, true);
        self.cut.set(s, false);
        self.last.set(s, record);
        proof {
            let x = self.unit_states@[own as int];
            self.unit_states@ = self.unit_states@.update(
                own as int,
                StateUnit {
                    state_step: Some(end as nat),
                    written: record as nat,
                    used: record as nat,
                    ..x
                },
            );
            self.lemma_own_written(was, s as int, end, record);
        }
    }

    /// Record `record` reads unit `u`, which is kept for others.
    fn note_reader(&mut self, u: usize, record: u64)
        requires
            old(self).inv() && u < old(self).units() && old(
                self,
            ).unit_states@[u as int].owner is OfferedState && old(self).ended < record <= old(
                self,
            ).launched_invocation@,
        ensures
            final(self).inv() && final(self).same_request_slots(*old(self))
                && final(self).same_offers(*old(self)) && final(self).read_too(
                *old(self),
                u as int,
                record,
            ),
            final(self).kept@.len() == old(self).kept@.len() && forall|i: int|
                0 <= i < old(self).kept@.len() ==> (#[trigger] final(self).kept@[i]).unit == old(
                    self,
                ).kept@[i].unit && final(self).kept@[i].step == old(self).kept@[i].step
                    && final(self).kept@[i].gone == old(self).kept@[i].gone,
    {
        let ghost was = *self;
        let i = self.kept_at(u);
        let k = self.kept[i];
        let last = if k.last > record {
            k.last
        } else {
            record
        };
        self.kept.set(i, KeptUnit { last, ..k });
        proof {
            self.unit_states@ = self.unit_states@.update(
                u as int,
                StateUnit { used: last as nat, ..self.unit_states@[u as int] },
            );
            self.lemma_reader(was, i as int, record);
        }
    }

    /// **Keeps the state after the request slot's last step for others**, and the request slot goes
    /// on from it in a fresh unit. The record that leaves it may still be running: the next one
    /// reads the unit after it on the stream. The state must be one that the request slot wrote
    /// itself; one that it was given is kept already. **A state from the middle of a batched
    /// request is never kept.** `None`: it is such a state, or no unit is free beside those set
    /// aside for steps that may not count and the one that the next request will want. Then nothing
    /// changed. If several request slots are empty, only one unit is left for them, and the others
    /// may hold kept states: such a state is let go for each request that arrives.
    pub fn offer_last_state(&mut self, s: usize, step: u64) -> (u: Option<usize>)
        requires
            old(self).inv() && old(self).is_allocated(s as int) && old(self).prior_step(s as int)
                == Some(step as nat) && old(self).unjudged_step_count(s as int) == 0,
            old(self).next_unit_words(s as int).read_unit == old(self).next_unit_words(
                s as int,
            ).write_unit,
        ensures
            final(self).inv() && final(self).no_state_new(*old(self), -1)
                && final(self).unchanged_except(*old(self), s as int) && final(self).ended() == old(
                self,
            ).ended() && final(self).launched() == old(self).launched(),
            u is Some == (old(self).at_batched_request_end(s as int) && old(self).can_have(false)
                > 0),
            u matches Some(u) ==> {
                &&& u == old(self).next_unit_words(s as int).read_unit && 0 < u < old(self).units()
                &&& forall|n: nat| #[trigger]
                    final(self).offers(n) == (old(self).offers(n) || n == step)
                &&& forall|n: nat| #[trigger] final(self).claimed(n) == old(self).claimed(n)
                &&& forall|t: int, n: nat| #[trigger]
                    final(self).unclaimed(t, n) == (old(self).unclaimed(t, n) || t == s && n
                        == step)
                &&& final(self).is_allocated(s as int) && final(self).prior_step(s as int) == Some(
                    step as nat,
                ) && final(self).last(s as int) == old(self).last(s as int)
                    && final(self).unjudged_step_count(s as int) == 0
                &&& final(self).next_unit_words(s as int).read_unit == old(self).next_unit_words(
                    s as int,
                ).read_unit && final(self).at(
                    final(self).next_unit_words(s as int).read_unit as int,
                ).owner is OfferedState
                &&& final(self).at(final(self).next_unit_words(s as int).read_unit as int).written
                    == old(self).at(old(self).next_unit_words(s as int).read_unit as int).written
            },
            u is None ==> *final(self) == *old(self),
    {
        let ghost was = *self;
        proof {
            self.lemma_request_slot(s as int);
            self.lemma_itself(s as int);
        }
        if self.cut[s] || self.available_units_now(false) == 0 {
            return None;
        }
        let fresh = self.take_free()?;
        let ghost mid = *self;
        let own = self.own[s];
        self.place.set(own, self.kept.len());
        self.kept.push(
            KeptUnit { step, unit: own, last: self.last[s], gone: false, left_by_slot: Some(s) },
        );
        self.own.set(s, fresh);
        self.shared_unit_to_read.set(s, own);
        proof {
            self.unit_states@ = Self::held(
                self.unit_states@,
                own as int,
                fresh as int,
                s as int,
                mid.kept@.len() as int,
            );
            self.lemma_held(was, mid, s, fresh, step);
        }
        Some(own)
    }

    /// How many units a kept state has to leave for the next request: one, if a request slot is
    /// empty.
    fn units_for_next_request(&self) -> (n: usize)
        ensures
            n == if self.one_empty() {
                1int
            } else {
                0
            },
    {
        let mut s: usize = 0;
        while s < self.own.len()
            invariant
                s <= self.own@.len() && forall|t: int|
                    0 <= t < s ==> #[trigger] self.is_allocated(t),
            decreases self.own@.len() - s,
        {
            if self.own[s] == 0 {
                assert(!self.is_allocated(s as int));
                return 1;
            }
            s += 1;
        }
        0
    }

    /// **A page of the prefix cache leads to the state after step `step` from now on**, so the
    /// state is kept when the request slot that left it ends. A state that nobody claims goes with
    /// its request slot.
    pub fn claim_state_for_cache(&mut self, step: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).no_state_new(*old(self), -1)
                && final(self).unchanged_except(*old(self), -1) && final(self).ended() == old(
                self,
            ).ended() && final(self).launched() == old(self).launched(),
            forall|n: nat| #[trigger] final(self).offers(n) == old(self).offers(n),
            forall|n: nat| #[trigger]
                final(self).claimed(n) == (old(self).claimed(n) || n == step && old(self).offers(
                    n,
                )),
            forall|s: int, n: nat| #[trigger]
                final(self).unclaimed(s, n) == (old(self).unclaimed(s, n) && n != step),
    {
        let ghost was = *self;
        let mut i: usize = 0;
        while i < self.kept.len()
            invariant
                i <= self.kept@.len() == was.kept@.len(),
                was.inv() && self.lists() == (Lists { kept: self.kept@, ..was.lists() }),
                forall|j: int|
                    0 <= j < was.kept@.len() ==> #[trigger] self.kept@[j] == if j < i
                        && was.kept@[j].step == step {
                        KeptUnit { left_by_slot: None, ..was.kept@[j] }
                    } else {
                        was.kept@[j]
                    },
            decreases self.kept@.len() - i,
        {
            let k = self.kept[i];
            if k.step == step {
                self.kept.set(i, KeptUnit { left_by_slot: None, ..k });
            }
            i += 1;
        }
        proof {
            self.lemma_claim_right(was, step as nat);
        }
    }

    /// **The state after step `step` is no longer offered.** Its unit is let go now, or as soon as
    /// the last request slot that was given it has read it. The cache calls this for each page that
    /// leaves it, after a fault or for any other reason.
    pub fn withdraw_state(&mut self, step: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).no_state_new(*old(self), -1)
                && final(self).unchanged_except(*old(self), -1) && final(self).ended() == old(
                self,
            ).ended() && final(self).launched() == old(self).launched()
                && final(self).free_unit_count() >= old(self).free_unit_count(),
            forall|n: nat| #[trigger] final(self).offers(n) == (old(self).offers(n) && n != step),
            forall|n: nat| #[trigger] final(self).claimed(n) == (old(self).claimed(n) && n != step),
            forall|s: int, n: nat| #[trigger]
                final(self).unclaimed(s, n) == (old(self).unclaimed(s, n) && n != step),
    {
        let ghost was = *self;
        let mut i = self.kept.len();
        while i > 0
            invariant
                i <= self.kept@.len(),
                self.inv() && was.inv() && self.same_request_slots(was) && self.same_content(was)
                    && self.free_unit_count() >= was.free_unit_count(),
                forall|j: int|
                    i <= j < self.kept@.len() ==> (#[trigger] self.kept@[j]).step != step
                        || self.kept@[j].gone,
                self.same_beside(was, step as nat),
            decreases i,
        {
            i -= 1;
            if self.kept[i].step == step && !self.kept[i].gone {
                let ghost mid = *self;
                self.drop_kept(i);
                proof {
                    self.lemma_same_and_beside(mid, was, step as nat);
                    self.lemma_no_later_offer(mid, i as int, step);
                }
            }
        }
        proof {
            self.lemma_no_state(was);
            self.lemma_request_slots_stay(was, -1);
        }
    }

    /// **The state after step `step` that is kept in unit `unit` is no longer offered**, by a
    /// single lookup. `false`: no such state is there, and nothing changed. The states of one step
    /// may be kept in two units, if two request slots kept what copies brought back to them: only
    /// this one goes.
    pub fn withdraw_state_in_unit(&mut self, step: u64, unit: usize) -> (there: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).no_state_new(*old(self), -1)
                && final(self).unchanged_except(*old(self), -1) && final(self).ended() == old(
                self,
            ).ended() && final(self).launched() == old(self).launched()
                && final(self).free_unit_count() >= old(self).free_unit_count(),
            final(self).fewer_of(*old(self), step as nat),
            !there ==> *final(self) == *old(self),
    {
        let ghost was = *self;
        let Some(i) = self.entry_at(step, unit) else {
            proof {
                reveal(RecurrentStatePool::fewer_of);
                self.lemma_itself(-1);
            }
            return false;
        };
        self.drop_kept(i);
        proof {
            self.lemma_no_state(was);
            self.lemma_request_slots_stay(was, -1);
            self.lemma_fewer(was, i as int);
        }
        true
    }

    /// For step `x` no state is offered or claimed that was not before, and every other step is as
    /// it was.
    // verus-lint: allow(no-new-open-spec): what the call says of one step
    #[verifier::opaque]
    pub open spec fn fewer_of(self, was: RecurrentStatePool, x: nat) -> bool {
        &&& forall|n: nat| #[trigger] self.offers(n) ==> was.offers(n)
        &&& forall|n: nat| #[trigger] self.claimed(n) ==> was.claimed(n)
        &&& forall|s: int, n: nat| #[trigger] self.unclaimed(s, n) ==> was.unclaimed(s, n)
        &&& forall|n: nat| n != x ==> #[trigger] self.offers(n) == was.offers(n)
        &&& forall|n: nat| n != x ==> #[trigger] self.claimed(n) == was.claimed(n)
        &&& forall|s: int, n: nat| n != x ==> #[trigger] self.unclaimed(s, n) == was.unclaimed(s, n)
    }

    /// The entries that are left were there before.
    proof fn lemma_fewer(self, was: RecurrentStatePool, i: int)
        requires
            0 <= i < was.kept@.len() && !was.kept@[i].gone && self.same_beside(
                was,
                was.kept@[i].step as nat,
            ),
            self.kept@ == was.kept@.update(
                i,
                KeptUnit { gone: true, left_by_slot: None, ..was.kept@[i] },
            ) || self.kept_less(was, i),
        ensures
            self.fewer_of(was, was.kept@[i].step as nat),
    {
        reveal(RecurrentStatePool::fewer_of);
        let n = was.kept@.len() - 1;
        assert forall|j: int|
            0 <= j < self.kept@.len() && !(#[trigger] self.kept@[j]).gone implies exists|h: int|
            0 <= h < was.kept@.len() && #[trigger] was.kept@[h] == self.kept@[j] by {
            let h = if self.kept@.len() == n && j == i {
                n
            } else {
                j
            };
            assert(was.kept@[h] == self.kept@[j]);
        }
        assert forall|x: nat| #[trigger] self.claimed(x) implies was.claimed(x) by {
            let j = choose|j: int|
                0 <= j < self.kept@.len() && (#[trigger] self.kept@[j]).step == x
                    && !self.kept@[j].gone && self.kept@[j].left_by_slot is None;
            let h = choose|h: int|
                0 <= h < was.kept@.len() && #[trigger] was.kept@[h] == self.kept@[j];
            assert(was.kept@[h].step == x);
        }
        assert forall|s: int, x: nat| #[trigger] self.unclaimed(s, x) implies was.unclaimed(
            s,
            x,
        ) by {
            let j = choose|j: int|
                0 <= j < self.kept@.len() && (#[trigger] self.kept@[j]).step == x
                    && !self.kept@[j].gone && (self.kept@[j].left_by_slot matches Some(t) && t
                    == s);
            let h = choose|h: int|
                0 <= h < was.kept@.len() && #[trigger] was.kept@[h] == self.kept@[j];
            assert(was.kept@[h].step == x);
        }
        assert forall|x: nat| #[trigger] self.offers(x) implies was.offers(x) by {
            if x == was.kept@[i].step {
                assert(was.kept@[i].step == x && !was.kept@[i].gone);
            }
        }
    }

    /// **The request slot is empty from now on.** If it was still to read a kept state, it no
    /// longer is. The states that it left go if no page leads to them. Its own unit is free when
    /// the last record that uses it has ended, and so are those of its steps that were not judged.
    pub fn end(&mut self, s: usize)
        requires
            old(self).inv() && old(self).is_allocated(s as int),
        ensures
            final(self).inv() && final(self).no_state_new(*old(self), -1)
                && final(self).unchanged_except(*old(self), s as int) && final(self).ended() == old(
                self,
            ).ended() && final(self).launched() == old(self).launched()
                && !final(self).is_allocated(s as int) && final(self).unjudged_step_count(s as int)
                == 0 && final(self).free_unit_count() >= old(self).free_unit_count(),
            forall|n: nat| #[trigger] final(self).claimed(n) == old(self).claimed(n),
            forall|t: int, n: nat| #[trigger]
                final(self).unclaimed(t, n) == (old(self).unclaimed(t, n) && t != s),
    {
        let ghost first = *self;
        self.drop_unclaimed(s);
        let ghost was = *self;
        proof {
            self.lemma_itself(s as int);
        }
        // The first step that waits is treated as one that counts, so the unit from before it goes
        // when the batched request's record has ended. No state is offered by this: that step's
        // unit becomes the request slot's own, and goes with it right below.
        if self.waiting(s) > 0 {
            self.judged(s, 1);
        }
        let ghost all = *self;
        proof {
            self.lemma_request_slot(s as int);
            self.lemma_none_of(was, s);
        }
        let (own, r) = (self.own[s], self.shared_unit_to_read[s]);
        let until = if self.begun[s] && r == 0 {
            self.last[s]
        } else {
            0
        };
        self.own.set(s, 0);
        self.shared_unit_to_read.set(s, 0);
        self.begun.set(s, false);
        proof {
            self.unit_states@ = self.unit_states@.update(
                own as int,
                StateUnit { owner: UnitOwner::ScratchUnit, ..self.unit_states@[own as int] },
            );
            self.lemma_slot_released_own_unit(all, s as int);
        }
        let ghost out = *self;
        self.release_unit_after_record(own, until);
        proof {
            self.lemma_unread(all, out, s as int, own, until);
        }
        let ghost away = *self;
        if r > 0 {
            self.let_out(r);
        }
        proof {
            self.lemma_ended(first, was, all, away, s);
        }
    }

    /// **Every record up to `record` has ended.** Units that were let go and whose last use they
    /// were are free, and no state changes.
    pub fn finish_invocations_in_units(&mut self, record: u64)
        requires
            old(self).inv() && old(self).ended() <= record <= old(self).launched(),
        ensures
            final(self).inv() && final(self).no_state_new(*old(self), -1)
                && final(self).same_unit_states(*old(self)) && final(self).unchanged_except(
                *old(self),
                -1,
            ) && final(self).same_offers(*old(self)) && final(self).ended() == record
                && final(self).launched() == old(self).launched() && final(self).free_unit_count()
                >= old(self).free_unit_count(),
    {
        let ghost was = *self;
        self.ended = record;
        let ghost start = *self;
        proof {
            self.lemma_over(was);
        }
        let mut i = self.going.len();
        while i > 0
            invariant
                i <= self.going@.len(),
                self.core() && self.same_request_slots(start) && self.same_content(start)
                    && self.kept@ == was.kept@ && self.ended == record && self.free_unit_count()
                    >= was.free_unit_count(),
                forall|j: int| i <= j < self.going@.len() ==> #[trigger] self.release_is_pending(j),
            decreases i,
        {
            i -= 1;
            let until = self.going[i].1;
            if until <= record {
                let ghost mid = *self;
                let u = self.take_going(i);
                self.release_unit_after_record(u, record);
                proof {
                    self.lemma_none_over(mid, i as int);
                }
            } else {
                assert(self.release_is_pending(i as int));
            }
        }
        proof {
            self.lemma_all_over(was, start);
        }
    }
}

} // verus!
