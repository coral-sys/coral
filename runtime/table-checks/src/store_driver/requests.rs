//! **What a store does for the requests of a session** (`RequestStore`), beside what it does for a
//! record (`StoreDriver`): it finds a place for a request that comes in, it makes its own actions
//! for a batch, and it says which units they use.
//!
//! The session knows two facts about the actions. The store takes them (`takes`), and they are the
//! actions **of this batch** (`names`). The second fact is needed. Without it a store could answer
//! a batch with empty actions. Its history would still be right, but it would say nothing of what
//! the kernels then read and write.
//!
//! The page stores are not of this kind: the session itself finds the pages of a request.
use super::state_restore::past_first_x;
#[cfg(verus_keep_ghost)]
use super::state_restore::{for_first, lemma_lists_before, past_first};
use super::*;
use crate::{
    batch::Batch,
    staged_facts::record_states::{RequestStateRead, UnitWordsByStore},
};
#[cfg(verus_keep_ghost)]
use crate::staged_facts::{owned_rows::store_owned, record_states::SpecUnitWords};
#[cfg(verus_keep_ghost)]
use crate::frame_names::BatchedRequest;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;

verus! {

/// What a store asks about a batched request beside its entry in the `Batch`.
#[derive(Clone, Copy)]
pub struct RequestAndLastStep {
    /// The request.
    pub request: u64,
    /// The last step of the request before this record. `None`: it has had none.
    pub last: Option<u64>,
}

/// `whose` gives, for each batched request that runs something, the last step that its request had
/// before. Two batched requests may be of one request. A store that keeps one state for each
/// request has to refuse them.
#[verifier::opaque]
pub open spec fn last_steps_match(
    batch: Seq<BatchedRequest>,
    whose: Seq<RequestAndLastStep>,
) -> bool {
    &&& whose.len() == batch.len()
    &&& forall|s: int|
        0 <= s < batch.len() && (#[trigger] batch[s]).count > 0 ==> is_step_before_run(
            batch[s],
            whose[s].last,
        )
}

/// `last` is the step before those that the record runs, or `None` if there is no such step.
// verus-lint: allow(no-new-open-spec): the step before a row's own, read by each store
pub open spec fn is_step_before_run(request: BatchedRequest, last: Option<u64>) -> bool {
    request.before() == match last {
        Some(l) => Some(StepId(l as nat)),
        None => None,
    }
}

/// **The word `has` says whether the request has a step before the record's own**, for each batched
/// request that runs something.
#[verifier::opaque]
pub open spec fn has_words_match_batch(
    w: Seq<RequestStateRead>,
    batch: Seq<BatchedRequest>,
) -> bool {
    w.len() == batch.len() && forall|b: int|
        0 <= b < batch.len() && (#[trigger] batch[b]).count > 0 ==> w[b].has == (
        batch[b].before() is Some)
}

/// **The words name each unit that the store's history has of the record.** If the record leaves a
/// state in a unit, some batched request is told to write it. If it reads a state in a unit, some
/// batched request is told to go on from it. Nothing is left in unit 0, which belongs to nobody.
#[verifier::opaque]
pub open spec fn units_named(rec: InvocationCellAccess, w: SpecUnitWords) -> bool {
    &&& forall|p: CellStep| #[trigger]
        rec.leaves(p) ==> exists|i: int|
            0 <= i < w.writes.len() && #[trigger] w.writes[i] == p.0.unit
    &&& forall|p: CellStep| #[trigger] rec.leaves(p) ==> 0 < p.0.unit
    &&& forall|p: CellStep| #[trigger]
        rec.reads(p) ==> exists|b: int|
            0 <= b < w.reads.len() && (#[trigger] w.reads[b]).has && w.reads[b].from == p.0.unit
}

/// The record left something in unit `v`.
#[verifier::opaque]
pub open spec fn leaves_in(rec: InvocationCellAccess, v: int) -> bool {
    exists|p: CellStep| p.0.unit == v && #[trigger] rec.leaves(p)
}

/// **The store's history has each unit that the record's batched requests are told to write**: the
/// record leaves a state there. This is the converse of `units_named`. The word 0 names no unit,
/// and no state is left for it. Nothing is said here of the units that are read, because a batched
/// request without a state before it is also told a unit, which the history need not have.
#[verifier::opaque]
pub open spec fn units_listed(rec: InvocationCellAccess, w: SpecUnitWords) -> bool {
    forall|i: int|
        0 <= i < w.writes.len() && #[trigger] w.writes[i] > 0 ==> leaves_in(rec, w.writes[i] as int)
}

/// The words name units that the store has.
#[verifier::opaque]
pub open spec fn words_inside(w: SpecUnitWords, units: nat) -> bool {
    &&& forall|b: int| 0 <= b < w.reads.len() ==> (#[trigger] w.reads[b]).from < units
    &&& forall|i: int| 0 <= i < w.writes.len() ==> #[trigger] w.writes[i] < units
}

/// **Each store that the plan has says what the request slots said.** `words`: what the stores from
/// number `g` on say, so the first entry belongs to `keeps[g]`.
#[verifier::opaque]
pub open spec fn words_match_request_slots(
    words: Seq<SpecUnitWords>,
    keeps: Seq<Option<u32>>,
    g: int,
    said: Option<RequestStateWords>,
) -> bool {
    forall|k: int|
        g <= k < keeps.len() && k - g < words.len() && (#[trigger] keeps[k]) is Some ==> (
        said matches Some(w) && words[k - g] == w.said())
}

/// **What a store has is as it was, but for places**: it is ready, no unit has a step that it did
/// not have, and its units and the records that have ended are the same. A call that lets a request
/// in or out, or gives the units away, promises this.
// verus-lint: allow(no-new-open-spec): four facts that three contracts repeat
pub open spec fn only_places_changed<D: StoreDriver>(was: D, now: D) -> bool {
    &&& now.ready() && no_steps_added(was.holds(), now.holds())
    &&& now.units() == was.units() && now.frontier() == was.frontier()
}

/// **A store that keeps something for each request.**
pub trait RequestStore: StoreDriver {
    /// **The actions are those of the batch**: each batched request that runs something reads what
    /// its request has in the store and leaves its last step there, and the actions contain nothing
    /// else. `batch` is the list from which the record's names are made (`frame_names`). It is a
    /// fact about one record alone.
    ///
    /// `keeps`: how many units the plan's kernels write for each batched request. The kind of store
    /// says for which steps they are: the last one, or each one.
    ///
    /// Under a plan that does not have the store, the record's actions are `no_actions`, those of
    /// an empty batch with 0 units for each batched request. Such actions must touch nothing
    /// (`untouched`). The author of a kind needs that to show that such a record left the store
    /// alone.
    spec fn names(actions: Self::Actions, batch: Seq<BatchedRequest>, keeps: nat) -> bool;

    /// What the kernels are told: the unit that each batched request reads, and the units that it
    /// writes.
    spec fn words_of(actions: Self::Actions) -> SpecUnitWords;

    /// The words tell the kernels which batched requests have a step before them
    /// (`has_words_match_batch`). A kernel that reads the state before relies on it.
    proof fn lemma_has(actions: Self::Actions, batch: Seq<BatchedRequest>, keeps: nat)
        requires
            Self::names(actions, batch, keeps),
        ensures
            has_words_match_batch(Self::words_of(actions).reads, batch),
    ;

    /// The words name each unit in which the record leaves or reads something (`units_named`).
    /// There are as many words for written units as the plan's kernels write.
    proof fn lemma_units_named(actions: Self::Actions, batch: Seq<BatchedRequest>, keeps: nat)
        requires
            Self::names(actions, batch, keeps),
        ensures
            units_named(Self::lists(actions), Self::words_of(actions)) && Self::words_of(
                actions,
            ).writes.len() == batch.len() * keeps,
    ;

    /// The record leaves something in each unit that the words tell a batched request to write
    /// (`units_listed`).
    proof fn lemma_units_listed(actions: Self::Actions, batch: Seq<BatchedRequest>, keeps: nat)
        requires
            Self::names(actions, batch, keeps),
        ensures
            units_listed(Self::lists(actions), Self::words_of(actions)),
    ;

    /// The store has a place for one more request, whichever it is.
    spec fn room(&self) -> bool;

    /// `room`, computed. It changes nothing, so a request that one store refuses takes no place in
    /// any other.
    fn has_room(&self) -> (ok: bool)
        requires
            self.ready(),
        ensures
            ok == self.room(),
    ;

    /// Lets a request in and gives it a place. The request exists already, and its number enters
    /// once and leaves once.
    fn enter(&mut self, request: u64)
        requires
            old(self).ready() && old(self).room(),
        ensures
            only_places_changed(*old(self), *final(self)),
            forall|c: CellContents| #[trigger] old(self).follows(c) ==> final(self).follows(c),
    ;

    /// A request leaves. Its place is given back at once, or at the first `complete_records_below`
    /// after the last record that used it.
    fn leave(&mut self, request: u64)
        requires
            old(self).ready(),
        ensures
            only_places_changed(*old(self), *final(self)),
            forall|c: CellContents| #[trigger] old(self).follows(c) ==> final(self).follows(c),
    ;

    /// The store's actions for a batch, under a plan whose kernels write `keeps` units for each
    /// batched request. It changes nothing, so a record that is refused leaves every request where
    /// it was. `None`: the store cannot serve the batch, and the record is refused. It may be able
    /// to when the records in flight have ended (`ExecutionState::own_rows`). It never serves three
    /// kinds of batches. In the first, a batched request runs nothing (`count` 0), and the kernels
    /// would still write for it, in the unit of another request. In the second, two batched
    /// requests are of one request. In the third, the plan writes another number of units than the
    /// store gives out.
    ///
    /// A batched request without a step before it (`last` is `None`) begins anew, whatever the
    /// store has of its request: one that was taken out in its prompt comes back under its number,
    /// and the store is not told. A store that refuses it ends it.
    fn actions(&self, batch: &Batch, whose: &[RequestAndLastStep], keeps: u32) -> (r: Option<
        Self::Actions,
    >)
        requires
            self.ready() && batch.wf() && last_steps_match(batch.den(), whose@),
        ensures
            r matches Some(x) ==> self.takes(x) && Self::names(x, batch.den(), keeps as nat)
                && words_inside(Self::words_of(x), self.units()) && Self::words_of(x).reads.len()
                == batch.den().len(),
            // Where the plan's kernels write one unit for each batched request, that unit is the
            // request's own. The check of a block takes it from here and compares no units.
            r matches Some(x) ==> keeps == 1 ==> store_owned(
                Self::words_of(x),
                *batch,
                self.units() as int,
            ),
    ;

    /// If the store follows the states `a`, it also follows any part of them.
    proof fn lemma_follows(&self, a: CellContents, b: CellContents)
        requires
            self.follows(a) && no_steps_added(a, b),
        ensures
            self.follows(b),
    ;

    /// The request slots can take over the store's units. A store that finds its units itself
    /// always says no.
    spec fn supports_request_slots(&self) -> bool;

    /// `supports_request_slots`, computed. It changes nothing, so either all stores of a session
    /// change over or none does.
    fn can_use_request_slots(&self) -> (ok: bool)
        ensures
            ok == self.supports_request_slots(),
    ;

    /// **The store exists, and offers its units to the request slots.** `can_use_request_slots`
    /// says yes for a store that no plan has too, since it has no unit to keep back; this says no
    /// (`Kept::Nowhere`, the only one that does not leave it as it is here).
    open spec fn offers_units(&self) -> bool {
        self.supports_request_slots()
    }

    /// `offers_units`, computed. A store says here what it says in `can_use_request_slots`.
    fn does_offer_units(&self) -> (ok: bool)
        ensures
            ok == self.offers_units(),
    ;

    /// **From here on the request slots have the store's units**, and nothing is in them. The
    /// session calls this when it starts, before the first record
    /// (`StoresWithHistories::use_request_slots`).
    fn use_request_slots(&mut self)
        requires
            old(self).ready() && old(self).supports_request_slots(),
        ensures
            only_places_changed(*old(self), *final(self)),
            final(self).follows(|c: StoreCell| None),
    ;

    /// **The store's actions for a record at the request slots**, made from the words that the
    /// request slots' units give. The store looks for no unit itself. It only checks that each word
    /// names one of its own. `keeps`: how many units the plan writes there for each batched
    /// request, or `None` if it does not have the store. `None` as the result: the store can say
    /// nothing of such a record, which is then refused before anything is launched.
    fn actions_for_request_slots(
        &self,
        said: Option<RequestStateWords>,
        keeps: Option<u32>,
        Ghost(a): Ghost<RequestStateTransition>,
    ) -> (r: Option<Self::Actions>)
        requires
            self.ready() && self.follows(a.held),
            said matches Some(w) ==> keeps matches Some(k) ==> words_match_transition(
                w.said(),
                a,
                k as int,
            ),
        ensures
            r matches Some(x) ==> {
                let batch = if keeps is Some {
                    a.batch
                } else {
                    Seq::empty()
                };
                &&& self.takes(x) && self.made_from_request_slots(x, a.held, a.after)
                &&& Self::names(
                    x,
                    batch,
                    match keeps {
                        Some(k) => k as nat,
                        None => 0,
                    },
                ) && words_inside(Self::words_of(x), self.units()) && Self::words_of(x).reads.len()
                    == batch.len()
            },
            // The kernels are told exactly what the request slots said. If the plan has the store
            // and the request slots said nothing, there are no actions.
            keeps is Some && r is Some ==> (said matches Some(w) && Self::words_of(r->0)
                == w.said()),
    ;

    /// The actions for an empty batch, which any store of the kind accepts. **A record whose plan
    /// does not have the store uses these**, and the store is not asked.
    fn no_actions() -> (r: Self::Actions)
        ensures
            Self::names(r, Seq::empty(), 0) && Self::words_of(r).reads.len() == 0 && Self::words_of(
                r,
            ).writes.len() == 0 && Self::lists(r) == untouched(),
            forall|d: Self| #[trigger] d.takes(r),
    ;

    /// `words_of`, computed.
    fn words(actions: &Self::Actions) -> (w: (Vec<RequestStateRead>, Vec<usize>, Vec<usize>))
        ensures
            (SpecUnitWords { reads: w.0@, writes: w.1@, cuts: w.2@ }) == Self::words_of(*actions),
    ;

    /// **How many requests the store can hold at once.** Nothing else says it: verified startup
    /// compares the largest record with this number and does not count units. No proof relies on
    /// it, and a store that says too much refuses a request in `has_room`. `None`: this store sets
    /// no limit (`Kept::Nowhere`). A store that hands out its own units needs one place more than
    /// there may be live requests, if a request may be preempted: the session starts with no fewer.
    fn places(&self) -> Option<u64>;

    /// How many units the store has, unit 0 included, whoever gives them out.
    fn unit_total(&self) -> (n: usize)
        ensures
            n == self.units(),
    ;

    /// **Unit `unit` is one of the store's, and the store has at least the states `cells`.** A
    /// store that finds its units itself says no, because it does not follow the request slots.
    fn has_unit(&self, unit: u32, Ghost(cells): Ghost<CellContents>) -> (ok: bool)
        requires
            self.ready() && self.follows(cells),
        ensures
            ok ==> unit < self.units() && no_steps_added(self.holds(), cells),
    {
        false
    }

    /// **What a record that brings a state back into one of the session's stores may do with this
    /// one.**
    spec fn restore_role(&self) -> RestoreRole;

    /// `restore_role`, computed, and how many units the store has if it takes the state. It changes
    /// nothing.
    fn restore_role_and_units(&self) -> (h: (RestoreRole, usize))
        requires
            self.ready(),
        ensures
            h.0 == self.restore_role() && (h.0 is Takes ==> h.1 == self.units()),
    ;

    /// **The store's actions for a record that brings one state back**, and does nothing else. `b`:
    /// the unit into which it goes, and the step after which the state is. `None`: the state goes
    /// into another store. This cannot fail. `held`: what the units hold before the record, as the
    /// request slots have it. `after`: what they hold after it.
    fn restore_actions(
        &self,
        b: Option<(u32, u64)>,
        Ghost(held): Ghost<CellContents>,
        Ghost(after): Ghost<CellContents>,
    ) -> (r: Self::Actions)
        requires
            match b {
                Some(b) => self.restore_role() is Takes && self.follows(held) && held(
                    unit_of(b.0 as int),
                ) is None && after == held_back(held, b.0 as int, b.1),
                None => self.restore_role() is Beside,
            },
        ensures
            self.takes(r) && self.made_from_request_slots(r, held, after) && Self::words_of(
                r,
            ).writes.len() == 0 && Self::words_of(r).reads.len() == 0,
            Self::lists(r) == match b {
                Some(b) => one_left(b.0 as int, b.1 as nat),
                None => untouched(),
            },
    ;
}

/// A store that gave something back, or found a place, is still at the end of the same history.
proof fn lemma_still_stands<D: StoreDriver>(before: D, after: D, h: CellHistory)
    requires
        stands(before, h),
        after.ready() && no_steps_added(before.holds(), after.holds()),
    ensures
        stands(after, h),
{
    reveal(stands);
    lemma_less(h, before.holds(), after.holds());
}

/// What a plan does with store `g` of the session: how many units its kernels write for each
/// batched request, or `None` if it does not have the store. `keeps` has that for each store.
// verus-lint: allow(no-new-open-spec): one entry of a list
pub open spec fn keeps_in(keeps: Seq<Option<u32>>, g: nat) -> Option<u32> {
    if g < keeps.len() {
        keeps[g as int]
    } else {
        None
    }
}

/// The number that `keeps_in` gives, or 0 if the plan does not have the store.
// verus-lint: allow(no-new-open-spec): one case split
pub open spec fn units_per_request(keeps: Seq<Option<u32>>, g: nat) -> nat {
    match keeps_in(keeps, g) {
        Some(k) => k as nat,
        None => 0,
    }
}

/// The part of a batch that store `g` gets: all of it if the record's plan has the store, and
/// nothing if it does not. So no record is said to leave a state that its kernels never write.
// verus-lint: allow(no-new-open-spec): one case split
pub open spec fn part_of(batch: Seq<BatchedRequest>, keeps: Seq<Option<u32>>, g: nat) -> Seq<
    BatchedRequest,
> {
    if keeps_in(keeps, g) is Some {
        batch
    } else {
        Seq::empty()
    }
}

/// The words start from what the units hold, in each store from number `g` on that the plan has.
#[verifier::opaque]
pub open spec fn words_match_transitions(
    w: SpecUnitWords,
    a: RequestStateTransition,
    keeps: Seq<Option<u32>>,
    g: nat,
) -> bool {
    forall|i: int|
        g <= i < keeps.len() ==> ((#[trigger] keeps[i]) matches Some(k) ==> words_match_transition(
            w,
            a,
            k as int,
        ))
}

/// **The stores of a session that keep something for each request.**
pub trait RequestStores: StoreDrivers {
    /// In every store the actions are those of its part of the batch (`part_of`). The first store
    /// of this list is store `g` of the session.
    spec fn names(
        actions: Self::Actions,
        batch: Seq<BatchedRequest>,
        keeps: Seq<Option<u32>>,
        g: nat,
    ) -> bool;

    /// What the kernels are told, store by store.
    spec fn words_of(actions: Self::Actions) -> Seq<SpecUnitWords>;

    /// `RequestStore::lemma_has` for store `i` of the list and its own part of the batch.
    proof fn lemma_has(
        actions: Self::Actions,
        batch: Seq<BatchedRequest>,
        keeps: Seq<Option<u32>>,
        g: nat,
        i: int,
    )
        requires
            Self::names(actions, batch, keeps, g) && 0 <= i < Self::words_of(actions).len(),
        ensures
            has_words_match_batch(
                Self::words_of(actions)[i].reads,
                part_of(batch, keeps, (g + i) as nat),
            ),
    ;

    /// `RequestStore::lemma_units_named` for store `i` of the list: its words name each unit in
    /// which the record leaves or reads something there.
    proof fn lemma_units_named(
        actions: Self::Actions,
        batch: Seq<BatchedRequest>,
        keeps: Seq<Option<u32>>,
        g: nat,
        i: int,
    )
        requires
            Self::names(actions, batch, keeps, g) && 0 <= i < Self::words_of(actions).len()
                == Self::lists(actions).len(),
        ensures
            units_named(Self::lists(actions)[i], Self::words_of(actions)[i]),
            Self::words_of(actions)[i].writes.len() == part_of(batch, keeps, (g + i) as nat).len()
                * units_per_request(keeps, (g + i) as nat),
    ;

    /// `RequestStore::lemma_units_listed` for store `i` of the list: the record leaves something in
    /// every unit that the store's words tell a batched request to write.
    proof fn lemma_units_listed(
        actions: Self::Actions,
        batch: Seq<BatchedRequest>,
        keeps: Seq<Option<u32>>,
        g: nat,
        i: int,
    )
        requires
            Self::names(actions, batch, keeps, g) && 0 <= i < Self::words_of(actions).len()
                == Self::lists(actions).len(),
        ensures
            units_listed(Self::lists(actions)[i], Self::words_of(actions)[i]),
    ;

    /// Every store has a place for one more request.
    spec fn room(&self) -> bool;

    /// The store that can hold the fewest requests (`RequestStore::places`): its number, and how
    /// many it can hold. Of two equal ones it is the earlier. The first store of this list is store
    /// `g` of the session. `None`: no store sets a limit.
    fn places(&self, g: usize) -> Option<(usize, u64)>;

    /// How many units store `g` of this list has (`RequestStore::unit_total`). 0: there is no such
    /// store.
    fn unit_total(&self, g: usize) -> (n: usize)
        ensures
            n == if g < self.units().len() {
                self.units()[g as int]
            } else {
                0
            },
    ;

    /// **Unit `unit` is one of store `g`'s, and what that store holds, by its history, is at least
    /// the states `cells`** (`RequestStore::has_unit`).
    fn has_unit(
        &self,
        g: usize,
        unit: u32,
        Ghost(cells): Ghost<CellContents>,
        Ghost(h): Ghost<Seq<CellHistory>>,
    ) -> (ok: bool)
        requires
            self.stand(h) && self.follows(cells),
        ensures
            ok ==> g < h.len() && g < self.units().len() && unit < self.units()[g as int] && exists|
                held: CellContents,
            | #[trigger]
                held_ok(h[g as int], held) && no_steps_added(held, cells),
    ;

    /// `room`, computed. It changes nothing.
    fn has_room(&self, Ghost(h): Ghost<Seq<CellHistory>>) -> (ok: bool)
        requires
            self.stand(h),
        ensures
            ok == self.room(),
    ;

    /// Lets a request into every store.
    fn enter(&mut self, request: u64, Ghost(h): Ghost<Seq<CellHistory>>)
        requires
            old(self).stand(h) && old(self).room(),
        ensures
            final(self).stand(h) && final(self).units() == old(self).units(),
            forall|n: u64| #[trigger]
                final(self).frontiers_at_most(n) == old(self).frontiers_at_most(n),
            forall|c: CellContents| #[trigger] old(self).follows(c) ==> final(self).follows(c),
    ;

    /// The request leaves every store.
    fn leave(&mut self, request: u64, Ghost(h): Ghost<Seq<CellHistory>>)
        requires
            old(self).stand(h),
        ensures
            final(self).stand(h) && final(self).units() == old(self).units(),
            forall|n: u64| #[trigger]
                final(self).frontiers_at_most(n) == old(self).frontiers_at_most(n),
            forall|c: CellContents| #[trigger] old(self).follows(c) ==> final(self).follows(c),
    ;

    /// The actions of every store for its part of a batch, or `None` if one of them cannot serve
    /// it.
    fn actions(
        &self,
        batch: &Batch,
        whose: &[RequestAndLastStep],
        keeps: (&[Option<u32>], usize),
        Ghost(h): Ghost<Seq<CellHistory>>,
    ) -> (r: Option<Self::Actions>)
        requires
            self.stand(h) && batch.wf() && last_steps_match(batch.den(), whose@),
        ensures
            r matches Some(x) ==> {
                &&& self.takes(x) && Self::names(x, batch.den(), keeps.0@, keeps.1 as nat)
                    && Self::words_of(x).len() == self.units().len()
                &&& forall|g: int|
                    0 <= g < self.units().len() ==> words_inside(
                        #[trigger] Self::words_of(x)[g],
                        self.units()[g],
                    ) && Self::words_of(x)[g].reads.len() == part_of(
                        batch.den(),
                        keeps.0@,
                        (keeps.1 + g) as nat,
                    ).len()
            },
            // `RequestStore::actions`: a plan that writes one unit for each request writes its own.
            r matches Some(x) ==> forall|g: int|
                0 <= g < self.units().len() && keeps_in(keeps.0@, (keeps.1 + g) as nat) == Some(
                    1u32,
                ) ==> store_owned(#[trigger] Self::words_of(x)[g], *batch, self.units()[g] as int),
    ;

    /// If the stores follow the states `a`, they also follow any part of them
    /// (`RequestStore::lemma_follows`).
    proof fn lemma_follows(&self, a: CellContents, b: CellContents)
        requires
            self.follows(a) && no_steps_added(a, b),
        ensures
            self.follows(b),
    ;

    /// The request slots can take over the units of every store.
    spec fn supports_request_slots(&self) -> bool;

    /// `supports_request_slots`, computed. It changes nothing.
    fn can_use_request_slots(&self) -> (ok: bool)
        ensures
            ok == self.supports_request_slots(),
    ;

    /// Some store of the list exists and offers its units to the request slots
    /// (`RequestStore::offers_units`).
    spec fn some_offers_units(&self) -> bool;

    /// **How many units the first store has that offers them to the request slots**
    /// (`RequestStore::unit_total`). `None`: no store offers any.
    fn offered_units(&self) -> (n: Option<usize>)
        ensures
            n is Some == self.some_offers_units(),
    ;

    /// From here on the request slots have the units of every store
    /// (`RequestStore::use_request_slots`).
    fn use_request_slots(&mut self, Ghost(h): Ghost<Seq<CellHistory>>)
        requires
            old(self).stand(h) && old(self).supports_request_slots(),
        ensures
            final(self).stand(h) && final(self).units() == old(self).units(),
            forall|n: u64| #[trigger]
                final(self).frontiers_at_most(n) == old(self).frontiers_at_most(n),
            final(self).follows(|c: StoreCell| None),
    ;

    /// The actions of every store for a record at the request slots
    /// (`RequestStore::actions_for_request_slots`). The one store that the plan has gets the words.
    /// `None` if the plan has two such stores.
    fn actions_for_request_slots(
        &self,
        said: Option<RequestStateWords>,
        keeps: (&[Option<u32>], usize),
        Ghost(a): Ghost<RequestStateTransition>,
        Ghost(h): Ghost<Seq<CellHistory>>,
    ) -> (r: Option<Self::Actions>)
        requires
            self.stand(h) && self.follows(a.held),
            said matches Some(w) ==> words_match_transitions(w.said(), a, keeps.0@, keeps.1 as nat),
        ensures
            r matches Some(x) ==> {
                &&& self.takes(x) && self.made_from_request_slots(x, a.held, a.after)
                &&& Self::names(x, a.batch, keeps.0@, keeps.1 as nat) && Self::words_of(x).len()
                    == self.units().len() && words_match_request_slots(
                    Self::words_of(x),
                    keeps.0@,
                    keeps.1 as int,
                    said,
                )
                &&& forall|g: int|
                    0 <= g < self.units().len() ==> words_inside(
                        #[trigger] Self::words_of(x)[g],
                        self.units()[g],
                    ) && Self::words_of(x)[g].reads.len() == part_of(
                        a.batch,
                        keeps.0@,
                        (keeps.1 + g) as nat,
                    ).len()
            },
    ;

    /// **A record can bring a state back into store `to` of this list, and no plan has the others**
    /// (`RequestStore::restore_role`). `None`: the state goes into none of this list.
    spec fn accepts_restore_into(&self, to: Option<usize>) -> bool;

    /// Whether `accepts_restore_into` holds and store `to` has at least `units` units. This is
    /// asked before anything moves, and changes nothing.
    fn can_restore(
        &self,
        to: Option<usize>,
        units: usize,
        Ghost(h): Ghost<Seq<CellHistory>>,
    ) -> (ok: bool)
        requires
            self.stand(h),
        ensures
            ok ==> self.accepts_restore_into(to) && (to matches Some(g) ==> g < self.units().len()
                && units <= self.units()[g as int]),
    ;

    /// **The actions of every store for a record that brings the state after step `step` back into
    /// unit `unit` of store `to`** (`RequestStore::restore_actions`). This cannot fail.
    fn restore_actions(
        &self,
        to: Option<usize>,
        unit: u32,
        step: u64,
        Ghost(held): Ghost<CellContents>,
        Ghost(after): Ghost<CellContents>,
    ) -> (r: Self::Actions)
        requires
            self.accepts_restore_into(to),
            to is Some ==> self.follows(held) && held(unit_of(unit as int)) is None && after
                == held_back(held, unit as int, step),
        ensures
            self.takes(r) && self.made_from_request_slots(r, held, after),
            lists_restored_state(Self::lists(r), restored_state_at(to, unit, step))
                && Self::words_of(r).len() == self.units().len(),
            forall|g: int|
                0 <= g < self.units().len() ==> (#[trigger] Self::words_of(r)[g]).writes.len() == 0
                    && Self::words_of(r)[g].reads.len() == 0,
    ;

    /// `words_of`, computed. The words go after what `w` holds.
    fn words(actions: &Self::Actions, w: &mut UnitWordsByStore)
        requires
            old(w).even(),
        ensures
            final(w).even() && final(w).den() == old(w).den() + Self::words_of(*actions),
    ;
}

impl RequestStores for () {
    open spec fn names(
        actions: (),
        batch: Seq<BatchedRequest>,
        keeps: Seq<Option<u32>>,
        g: nat,
    ) -> bool {
        true
    }

    open spec fn words_of(actions: ()) -> Seq<SpecUnitWords> {
        Seq::empty()
    }

    proof fn lemma_has(
        actions: (),
        batch: Seq<BatchedRequest>,
        keeps: Seq<Option<u32>>,
        g: nat,
        i: int,
    ) {
    }

    proof fn lemma_units_named(
        actions: (),
        batch: Seq<BatchedRequest>,
        keeps: Seq<Option<u32>>,
        g: nat,
        i: int,
    ) {
    }

    proof fn lemma_units_listed(
        actions: (),
        batch: Seq<BatchedRequest>,
        keeps: Seq<Option<u32>>,
        g: nat,
        i: int,
    ) {
    }

    open spec fn room(&self) -> bool {
        true
    }

    fn has_room(&self, Ghost(h): Ghost<Seq<CellHistory>>) -> (ok: bool) {
        true
    }

    fn enter(&mut self, request: u64, Ghost(h): Ghost<Seq<CellHistory>>) {
    }

    fn leave(&mut self, request: u64, Ghost(h): Ghost<Seq<CellHistory>>) {
    }

    fn actions(
        &self,
        batch: &Batch,
        whose: &[RequestAndLastStep],
        keeps: (&[Option<u32>], usize),
        Ghost(h): Ghost<Seq<CellHistory>>,
    ) -> (r: Option<()>) {
        Some(())
    }

    proof fn lemma_follows(&self, a: CellContents, b: CellContents) {
    }

    open spec fn supports_request_slots(&self) -> bool {
        true
    }

    fn can_use_request_slots(&self) -> (ok: bool) {
        true
    }

    open spec fn some_offers_units(&self) -> bool {
        false
    }

    fn offered_units(&self) -> (n: Option<usize>) {
        None
    }

    fn use_request_slots(&mut self, Ghost(h): Ghost<Seq<CellHistory>>) {
    }

    fn actions_for_request_slots(
        &self,
        said: Option<RequestStateWords>,
        keeps: (&[Option<u32>], usize),
        Ghost(a): Ghost<RequestStateTransition>,
        Ghost(h): Ghost<Seq<CellHistory>>,
    ) -> (r: Option<()>) {
        proof {
            reveal(words_match_request_slots);
        }
        Some(())
    }

    open spec fn accepts_restore_into(&self, to: Option<usize>) -> bool {
        to is None
    }

    fn can_restore(
        &self,
        to: Option<usize>,
        units: usize,
        Ghost(h): Ghost<Seq<CellHistory>>,
    ) -> (ok: bool) {
        to.is_none()
    }

    fn restore_actions(
        &self,
        to: Option<usize>,
        unit: u32,
        step: u64,
        Ghost(held): Ghost<CellContents>,
        Ghost(after): Ghost<CellContents>,
    ) -> (r: Self::Actions) {
        proof {
            reveal(lists_restored_state);
        }
    }

    fn words(actions: &(), w: &mut UnitWordsByStore) {
        assert(w.den() =~= w.den() + Self::words_of(*actions));
    }

    fn places(&self, g: usize) -> Option<(usize, u64)> {
        None
    }

    fn unit_total(&self, g: usize) -> (n: usize) {
        0
    }

    fn has_unit(
        &self,
        g: usize,
        unit: u32,
        Ghost(cells): Ghost<CellContents>,
        Ghost(h): Ghost<Seq<CellHistory>>,
    ) -> (ok: bool) {
        false
    }
}

impl<D: RequestStore, T: RequestStores> RequestStores for StoreCons<D, T> {
    open spec fn names(
        actions: StoreCons<D::Actions, T::Actions>,
        batch: Seq<BatchedRequest>,
        keeps: Seq<Option<u32>>,
        g: nat,
    ) -> bool {
        D::names(actions.first, part_of(batch, keeps, g), units_per_request(keeps, g)) && T::names(
            actions.rest,
            batch,
            keeps,
            g + 1,
        )
    }

    open spec fn words_of(actions: StoreCons<D::Actions, T::Actions>) -> Seq<SpecUnitWords> {
        seq![D::words_of(actions.first)] + T::words_of(actions.rest)
    }

    proof fn lemma_has(
        actions: StoreCons<D::Actions, T::Actions>,
        batch: Seq<BatchedRequest>,
        keeps: Seq<Option<u32>>,
        g: nat,
        i: int,
    ) {
        if i == 0 {
            D::lemma_has(actions.first, part_of(batch, keeps, g), units_per_request(keeps, g));
        } else {
            T::lemma_has(actions.rest, batch, keeps, g + 1, i - 1);
            assert(Self::words_of(actions)[i] == T::words_of(actions.rest)[i - 1]);
        }
    }

    proof fn lemma_units_named(
        actions: StoreCons<D::Actions, T::Actions>,
        batch: Seq<BatchedRequest>,
        keeps: Seq<Option<u32>>,
        g: nat,
        i: int,
    ) {
        if i == 0 {
            D::lemma_units_named(
                actions.first,
                part_of(batch, keeps, g),
                units_per_request(keeps, g),
            );
        } else {
            T::lemma_units_named(actions.rest, batch, keeps, g + 1, i - 1);
            assert(Self::words_of(actions)[i] == T::words_of(actions.rest)[i - 1]);
            assert(Self::lists(actions)[i] == T::lists(actions.rest)[i - 1]);
        }
    }

    proof fn lemma_units_listed(
        actions: StoreCons<D::Actions, T::Actions>,
        batch: Seq<BatchedRequest>,
        keeps: Seq<Option<u32>>,
        g: nat,
        i: int,
    ) {
        if i == 0 {
            D::lemma_units_listed(
                actions.first,
                part_of(batch, keeps, g),
                units_per_request(keeps, g),
            );
        } else {
            T::lemma_units_listed(actions.rest, batch, keeps, g + 1, i - 1);
            assert(Self::words_of(actions)[i] == T::words_of(actions.rest)[i - 1]);
            assert(Self::lists(actions)[i] == T::lists(actions.rest)[i - 1]);
        }
    }

    open spec fn room(&self) -> bool {
        self.first.room() && self.rest.room()
    }

    fn places(&self, g: usize) -> Option<(usize, u64)> {
        match (self.first.places(), self.rest.places(g.saturating_add(1))) {
            (Some(n), Some(x)) if x.1 < n => Some(x),
            (Some(n), _) => Some((g, n)),
            (None, x) => x,
        }
    }

    fn unit_total(&self, g: usize) -> (n: usize) {
        if g == 0 {
            self.first.unit_total()
        } else {
            self.rest.unit_total(g - 1)
        }
    }

    fn has_unit(
        &self,
        g: usize,
        unit: u32,
        Ghost(cells): Ghost<CellContents>,
        Ghost(h): Ghost<Seq<CellHistory>>,
    ) -> (ok: bool) {
        if g > 0 {
            let ok = self.rest.has_unit(g - 1, unit, Ghost(cells), Ghost(h.drop_first()));
            proof {
                if ok {
                    assert(h.drop_first()[g - 1] == h[g as int] && self.units()[g as int]
                        == self.rest.units()[g - 1]);
                }
            }
            return ok;
        }
        proof {
            reveal(stands);
        }
        let ok = self.first.has_unit(unit, Ghost(cells));
        proof {
            if ok {
                assert(held_ok(h[0], self.first.holds()) && no_steps_added(
                    self.first.holds(),
                    cells,
                ));
                assert(self.units()[0] == self.first.units());
            }
        }
        ok
    }

    fn has_room(&self, Ghost(h): Ghost<Seq<CellHistory>>) -> (ok: bool) {
        assert(self.first.ready()) by {
            reveal(stands);
        }
        let first = self.first.has_room();
        let rest = self.rest.has_room(Ghost(h.drop_first()));
        first && rest
    }

    fn enter(&mut self, request: u64, Ghost(h): Ghost<Seq<CellHistory>>) {
        assert(self.first.ready()) by {
            reveal(stands);
        }
        self.first.enter(request);
        self.rest.enter(request, Ghost(h.drop_first()));
        proof {
            lemma_still_stands(old(self).first, self.first, h[0]);
        }
    }

    fn leave(&mut self, request: u64, Ghost(h): Ghost<Seq<CellHistory>>) {
        assert(self.first.ready()) by {
            reveal(stands);
        }
        self.first.leave(request);
        self.rest.leave(request, Ghost(h.drop_first()));
        proof {
            lemma_still_stands(old(self).first, self.first, h[0]);
        }
    }

    fn actions(
        &self,
        batch: &Batch,
        whose: &[RequestAndLastStep],
        keeps: (&[Option<u32>], usize),
        Ghost(h): Ghost<Seq<CellHistory>>,
    ) -> (r: Option<StoreCons<D::Actions, T::Actions>>) {
        assert(self.first.ready()) by {
            reveal(stands);
        }
        let (list, g) = keeps;
        let next = g.checked_add(1)?;
        let kept = if g < list.len() {
            list[g]
        } else {
            None
        };
        let first = match kept {
            Some(k) => self.first.actions(batch, whose, k),
            None => {
                proof {
                    reveal(words_inside);
                }
                Some(D::no_actions())
            },
        };
        match (first, self.rest.actions(batch, whose, (list, next), Ghost(h.drop_first()))) {
            (Some(first), Some(rest)) => {
                let x = StoreCons { first, rest };
                assert forall|k: int| 0 <= k < self.units().len() implies words_inside(
                    #[trigger] Self::words_of(x)[k],
                    self.units()[k],
                ) && Self::words_of(x)[k].reads.len() == part_of(
                    batch.den(),
                    list@,
                    (g + k) as nat,
                ).len() by {
                    if k > 0 {
                        assert(Self::words_of(x)[k] == T::words_of(rest)[k - 1]);
                        assert(self.units()[k] == self.rest.units()[k - 1]);
                        assert(next + (k - 1) == g + k);
                    }
                }
                assert forall|k: int|
                    0 <= k < self.units().len() && keeps_in(list@, (g + k) as nat) == Some(
                        1u32,
                    ) implies store_owned(
                    #[trigger] Self::words_of(x)[k],
                    *batch,
                    self.units()[k] as int,
                ) by {
                    if k > 0 {
                        assert(Self::words_of(x)[k] == T::words_of(rest)[k - 1]);
                        assert(self.units()[k] == self.rest.units()[k - 1]);
                        assert((next + (k - 1)) as nat == (g + k) as nat);
                    }
                }
                Some(x)
            },
            _ => None,
        }
    }

    proof fn lemma_follows(&self, a: CellContents, b: CellContents) {
        self.first.lemma_follows(a, b);
        self.rest.lemma_follows(a, b);
    }

    open spec fn supports_request_slots(&self) -> bool {
        self.first.supports_request_slots() && self.rest.supports_request_slots()
    }

    fn can_use_request_slots(&self) -> (ok: bool) {
        self.first.can_use_request_slots() && self.rest.can_use_request_slots()
    }

    open spec fn some_offers_units(&self) -> bool {
        self.first.offers_units() || self.rest.some_offers_units()
    }

    fn offered_units(&self) -> (n: Option<usize>) {
        if self.first.does_offer_units() {
            Some(self.first.unit_total())
        } else {
            self.rest.offered_units()
        }
    }

    fn use_request_slots(&mut self, Ghost(h): Ghost<Seq<CellHistory>>) {
        assert(self.first.ready()) by {
            reveal(stands);
        }
        self.first.use_request_slots();
        self.rest.use_request_slots(Ghost(h.drop_first()));
        proof {
            lemma_still_stands(old(self).first, self.first, h[0]);
        }
    }

    fn actions_for_request_slots(
        &self,
        said: Option<RequestStateWords>,
        keeps: (&[Option<u32>], usize),
        Ghost(a): Ghost<RequestStateTransition>,
        Ghost(h): Ghost<Seq<CellHistory>>,
    ) -> (r: Option<StoreCons<D::Actions, T::Actions>>) {
        proof {
            reveal(stands);
            reveal(words_match_transitions);
        }
        let (list, g) = keeps;
        let next = g.checked_add(1)?;
        let kept = if g < list.len() {
            list[g]
        } else {
            None
        };
        let (here, there) = if kept.is_some() {
            (said, None)
        } else {
            (None, said)
        };
        let first = self.first.actions_for_request_slots(here, kept, Ghost(a))?;
        let rest = self.rest.actions_for_request_slots(
            there,
            (list, next),
            Ghost(a),
            Ghost(h.drop_first()),
        )?;
        let x = StoreCons { first, rest };
        assert(words_match_request_slots(Self::words_of(x), list@, g as int, said)) by {
            reveal(words_match_request_slots);
            assert forall|k: int|
                g <= k < list@.len() && k - g < Self::words_of(x).len() && (
                #[trigger] list@[k]) is Some implies (said matches Some(w) && Self::words_of(x)[k
                - g] == w.said()) by {
                if k > g {
                    assert(Self::words_of(x)[k - g] == T::words_of(rest)[k - next]);
                    assert(there is Some && there == said);
                }
            }
        }
        assert forall|k: int| 0 <= k < self.units().len() implies words_inside(
            #[trigger] Self::words_of(x)[k],
            self.units()[k],
        ) && Self::words_of(x)[k].reads.len() == part_of(a.batch, list@, (g + k) as nat).len() by {
            if k > 0 {
                assert(Self::words_of(x)[k] == T::words_of(rest)[k - 1]);
                assert(self.units()[k] == self.rest.units()[k - 1]);
                assert(next + (k - 1) == g + k);
            }
        }
        Some(x)
    }

    open spec fn accepts_restore_into(&self, to: Option<usize>) -> bool {
        self.first.restore_role() == (if to == Some(0usize) {
            RestoreRole::Takes
        } else {
            RestoreRole::Beside
        }) && self.rest.accepts_restore_into(past_first(to))
    }

    fn can_restore(
        &self,
        to: Option<usize>,
        units: usize,
        Ghost(h): Ghost<Seq<CellHistory>>,
    ) -> (ok: bool) {
        assert(self.first.ready()) by {
            reveal(stands);
        }
        let (first, n) = self.first.restore_role_and_units();
        let here = match (first, to) {
            (RestoreRole::Takes, Some(0)) => units <= n,
            (RestoreRole::Beside, Some(g)) => g > 0,
            (RestoreRole::Beside, None) => true,
            _ => false,
        };
        let ok = here && self.rest.can_restore(past_first_x(to), units, Ghost(h.drop_first()));
        proof {
            if ok && to is Some && to->0 > 0 {
                assert(self.units()[to->0 as int] == self.rest.units()[to->0 - 1]);
            }
        }
        ok
    }

    fn restore_actions(
        &self,
        to: Option<usize>,
        unit: u32,
        step: u64,
        Ghost(held): Ghost<CellContents>,
        Ghost(after): Ghost<CellContents>,
    ) -> (r: StoreCons<D::Actions, T::Actions>) {
        let here = match to {
            Some(0) => Some((unit, step)),
            _ => None,
        };
        assert(here == for_first(to, unit, step));
        let first = self.first.restore_actions(here, Ghost(held), Ghost(after));
        let rest = self.rest.restore_actions(
            past_first_x(to),
            unit,
            step,
            Ghost(held),
            Ghost(after),
        );
        proof {
            lemma_lists_before(D::lists(first), T::lists(rest), to, unit, step);
            assert forall|g: int| 0 <= g < self.units().len() implies (#[trigger] Self::words_of(
                StoreCons { first, rest },
            )[g]).writes.len() == 0 && Self::words_of(StoreCons { first, rest })[g].reads.len()
                == 0 by {
                if g > 0 {
                    assert(Self::words_of(StoreCons { first, rest })[g] == T::words_of(rest)[g
                        - 1]);
                }
            }
        }
        StoreCons { first, rest }
    }

    fn words(actions: &StoreCons<D::Actions, T::Actions>, w: &mut UnitWordsByStore) {
        let (reads, writes, cuts) = D::words(&actions.first);
        w.push(reads, writes, cuts);
        T::words(&actions.rest, w);
        assert(w.den() =~= old(w).den() + Self::words_of(*actions));
    }
}

} // verus!
