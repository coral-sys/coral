//! **What a store does in a running session** (`StoreDriver`), and the list of them that a session
//! holds (`StoreDrivers`).
//!
//! The session uses its stores through two calls, and knows no more of them:
//! 1. `submit`, for a record that every store takes (`takes`). Whoever makes the actions shows
//!    that. It cannot refuse, so a record is in all stores or in none.
//! 2. `complete_records_below`, when records have ended on every device. What a store took before,
//!    it still takes, so actions may be made before a wait and go in after it.
//!
//! **Each store has a history of its own, and record `k` of the session is entry `k` in every one
//! of them.** A record that does not touch a store has an empty entry there. That entry comes from
//! empty lists (`submit`) or, if the record has no actions for any store, as the load of the
//! weights has none, without a call (`lemma_skipped`).
//!
//! A store shows of each record that `links` holds, from what the store held or from less
//! (`forgets_and_links`). It follows for every store that each value a record reads is the one that
//! its last writer left (`cells::lemma_linked_in_place`).
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cells::{exit::steps_new, *},
    origins::{no_steps_added, StoreCell},
};
use coral_runtime_session_tables::{cells::CellHistory, origins::CellContents};
use vstd::prelude::*;

mod state_restore;
mod by_request_slot;
mod stores_with_histories;
mod kept;
mod requests;
mod state_store;
#[cfg(verus_keep_ghost)]
pub use stores_with_histories::{
    all_keep, keeps_none, lemma_records_longer, lemma_stores_same, lemma_stores_twice,
    lemma_taken_after_wait, records_longer, batch_named, skipped, stores_waited, tells,
    cells_of_actions,
};
#[cfg(verus_keep_ghost)]
pub use state_restore::{
    restored_state_at, restores_one_state, held_back, left_in_store, lemma_one_left,
    lemma_other_step_refused, lemma_two_stores_refused, lists_restored_state, one_left,
};
pub use state_restore::{RestoredStateAt, RestoreRole};
pub use by_request_slot::{RequestStateTransition, RequestSlotActions, RequestStateWords};
#[cfg(verus_keep_ghost)]
pub use by_request_slot::{
    cell_written, entry_words_allowed, entry_of, words_match_transition, lemma_entry,
    lemma_entry_links, lemma_went, left_in, cells_after_record,
};
pub use stores_with_histories::{StoresWithHistories, SaidWords};
pub use kept::Kept;
pub use state_store::{RestoredState, StateStoreActions, StateStore};
#[cfg(verus_keep_ghost)]
pub use state_store::{lemma_back_lists, lemma_states_say};
#[cfg(verus_keep_ghost)]
pub use requests::{
    words_match_request_slots, has_words_match_batch, keeps_in, is_step_before_run, part_of,
    leaves_in, units_per_request, units_listed, units_named, last_steps_match,
    words_match_transitions, words_inside, only_places_changed,
};
#[cfg(verus_keep_ghost)]
pub use stores_with_histories::{each_has_units, own_units_apart};
pub use requests::{RequestStore, RequestStores, RequestAndLastStep};

verus! {

/// The only cell of unit `u`, in a store whose units have one cell.
// verus-lint: allow(no-new-open-spec): one cell
pub open spec fn unit_of(u: int) -> StoreCell {
    StoreCell { store: 0, unit: u, cell: 0 }
}

/// **A record went into a store**: what it read was there, it overwrote nothing but its own old
/// values, and the values that it leaves are in their cells.
#[verifier::opaque]
pub open spec fn links(
    before: CellContents,
    after: CellContents,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
) -> bool {
    &&& reads_are_held(before, rec) && steps_new(rec)
    &&& overwritten_cells_empty(cleared_by(before, rec, spoils), rec, spoils)
    &&& linked(cleared_by(before, rec, spoils), after, rec)
}

/// **A record went into a store that may have forgotten values first.** Between the two states is a
/// third one, `mid`, which holds nothing new, and the record went into that one (`links`). So every
/// value that the record reads was not forgotten. A store that gave a place to each proposed token
/// learns which of them counts when a later record says what it goes on from. It drops the others
/// here, where nothing can refuse the record any more.
#[verifier::opaque]
pub open spec fn forgets_and_links(
    before: CellContents,
    after: CellContents,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
) -> bool {
    exists|mid: CellContents|
        no_steps_added(before, mid) && #[trigger] links(mid, after, rec, spoils)
}

/// `forgets_and_links` holds if `mid` is a state between.
pub proof fn lemma_forgets(
    before: CellContents,
    mid: CellContents,
    after: CellContents,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
)
    requires
        no_steps_added(before, mid),
        links(mid, after, rec, spoils),
    ensures
        forgets_and_links(before, after, rec, spoils),
{
    reveal(forgets_and_links);
}

/// `forgets_and_links` holds of a store that forgets nothing.
pub proof fn lemma_forgets_nothing(
    before: CellContents,
    after: CellContents,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
)
    requires
        links(before, after, rec, spoils),
    ensures
        forgets_and_links(before, after, rec, spoils),
{
    assert(no_steps_added(before, before)) by {
        reveal(no_steps_added);
    }
    lemma_forgets(before, before, after, rec, spoils);
}

/// A write destroys the value of its own cell and of no other.
// verus-lint: allow(no-new-open-spec): one equation
pub open spec fn own_cell() -> OverwriteRule {
    |c: StoreCell, d: StoreCell| c == d
}

/// The part of one store that runs in a session.
pub trait StoreDriver: Sized {
    /// What one record does in the store, for all its batched requests together. With empty lists
    /// the record does not touch the store.
    type Actions;

    /// The store's tables are well formed.
    spec fn ready(&self) -> bool;

    /// For each cell of the store, the step whose value it holds.
    spec fn holds(&self) -> CellContents;

    /// What a write in it destroys.
    spec fn destroys() -> OverwriteRule;

    /// How many units the store has. No call changes it.
    spec fn units(&self) -> nat;

    /// Every record below this number has ended, as the session last said.
    spec fn frontier(&self) -> u64;

    /// What a record with these actions reads and leaves, whatever the store holds.
    spec fn lists(actions: Self::Actions) -> InvocationCellAccess;

    /// **These actions can go into the store as it is.** Whoever makes them shows it: the store
    /// itself in `actions`, or the request slots.
    spec fn takes(&self, actions: Self::Actions) -> bool;

    /// **The store has at least the states `cells`, and the request slots tell it what its records
    /// do** ([`RequestStateTransition`]). A store that finds its units itself says `false`. A store
    /// that no plan has says `true`, since nobody reads there.
    spec fn follows(&self, cells: CellContents) -> bool;

    /// The actions were made at the request slots. They start from the states `held` and leave the
    /// states `after`. A store that no plan has says `true`.
    spec fn made_from_request_slots(
        &self,
        actions: Self::Actions,
        held: CellContents,
        after: CellContents,
    ) -> bool;

    /// **The store's part of linking a record**, the one with the number `record`. Other records
    /// may be in flight, and updates of a table go out before this one. The store may forget values
    /// here (`forgets_and_links`). `takes` has to allow for that too: a value that a record in
    /// flight still reads or writes must not be dropped.
    fn submit(&mut self, actions: &Self::Actions, record: u64)
        requires
            old(self).ready() && old(self).takes(*actions) && record < u64::MAX,
        ensures
            final(self).ready(),
            final(self).frontier() == old(self).frontier() && final(self).units() == old(
                self,
            ).units(),
            forgets_and_links(
                old(self).holds(),
                final(self).holds(),
                Self::lists(*actions),
                Self::destroys(),
            ),
            forall|b: CellContents, c: CellContents| #[trigger]
                old(self).made_from_request_slots(*actions, b, c) ==> final(self).follows(c),
    ;

    /// Every record below `n` has ended on every device that took part, and the caller has
    /// collected them. The store may take back a unit that only such records used.
    fn complete_records_below(&mut self, n: u64)
        requires
            old(self).ready(),
            old(self).frontier() <= n,
        ensures
            final(self).ready(),
            no_steps_added(old(self).holds(), final(self).holds()),
            final(self).frontier() == n && final(self).units() == old(self).units(),
            forall|c: CellContents| #[trigger] old(self).follows(c) ==> final(self).follows(c),
            // Actions that were made at the request slots stay valid.
            forall|r: Self::Actions, b: CellContents, c: CellContents| #[trigger]
                old(self).made_from_request_slots(r, b, c) ==> final(self).made_from_request_slots(
                    r,
                    b,
                    c,
                ),
            // **Actions outlive a wait**: what `takes` accepted, it accepts after records have
            // ended. A store that empties a unit here says in `takes` that nobody who left may use
            // it.
            forall|r: Self::Actions| #[trigger] old(self).takes(r) ==> final(self).takes(r),
    ;
}

// ---------------------------------------------------------------- One store and its history
/// Store `d` is at the end of history `h`: each value in it has its last writer there, and each
/// record of `h` found what it read.
#[verifier::opaque]
pub open spec fn stands<D: StoreDriver>(d: D, h: CellHistory) -> bool {
    &&& d.ready() && h.overwrite_rule == D::destroys()
    &&& held_ok(h, d.holds()) && all_found(
        h,
    )
    // No record is given up and followed by another one: after an error the session has ended.
    &&& h.gone == ISet::<int>::empty()
}

/// The history of a new store.
// verus-lint: allow(no-new-open-spec): no record
pub open spec fn no_records(spoils: OverwriteRule) -> CellHistory {
    CellHistory { records: Seq::empty(), gone: ISet::empty(), overwrite_rule: spoils }
}

/// The history's entry for a record that does not touch the store.
// verus-lint: allow(no-new-open-spec): two empty lists
pub open spec fn untouched() -> InvocationCellAccess {
    one_run(ISet::empty(), ISet::empty())
}

/// That empty entry, for each of `n` stores.
// verus-lint: allow(no-new-open-spec): one record, repeated
pub open spec fn none_touched(n: nat) -> Seq<InvocationCellAccess> {
    Seq::new(n, |g: int| untouched())
}

/// A new store holds nothing.
pub proof fn lemma_opened<D: StoreDriver>(d: D)
    requires
        d.ready(),
        forall|at: StoreCell| (#[trigger] (d.holds())(at)) is None,
    ensures
        stands(d, no_records(D::destroys())),
{
    reveal(stands);
    lemma_start(D::destroys(), d.holds());
}

/// A store that took one more record is at the end of the longer history.
proof fn lemma_submitted<D: StoreDriver>(
    before: D,
    after: D,
    h: CellHistory,
    rec: InvocationCellAccess,
)
    requires
        stands(before, h),
        after.ready(),
        forgets_and_links(before.holds(), after.holds(), rec, D::destroys()),
    ensures
        stands(after, h.push(rec)),
{
    reveal(stands);
    reveal(forgets_and_links);
    let mid = choose|mid: CellContents|
        no_steps_added(before.holds(), mid) && #[trigger] links(
            mid,
            after.holds(),
            rec,
            D::destroys(),
        );
    lemma_less(h, before.holds(), mid);
    reveal(links);
    let cleared = cleared_by(mid, rec, h.overwrite_rule);
    lemma_cleared_less(mid, rec, h.overwrite_rule);
    lemma_linked_in_place(h, rec, mid, cleared, after.holds());
}

/// A record that does not touch the store adds an empty entry to its history.
proof fn lemma_one_skipped<D: StoreDriver>(d: D, h: CellHistory)
    requires
        stands(d, h),
    ensures
        stands(d, h.push(untouched())),
{
    reveal(stands);
    lemma_one_run(ISet::empty(), ISet::empty());
    let held = d.holds();
    assert(reads_are_held(held, untouched())) by {
        reveal(reads_are_held);
    }
    assert(overwritten_cells_empty(held, untouched(), h.overwrite_rule)) by {
        reveal(overwritten_cells_empty);
        reveal(cell_overwritten);
    }
    assert(linked(held, held, untouched())) by {
        reveal(linked);
    }
    lemma_linked(h, untouched(), held, held);
}

// ---------------------------------------------------------------- All the stores of a session
/// A list of stores: `first`, then those of `rest`. The actions of a record form such a list too,
/// in the same order. The empty list is `()`.
pub struct StoreCons<A, T> {
    /// The first.
    pub first: A,
    /// The others.
    pub rest: T,
}

/// The histories after one more record: each gets its store's entry `records[g]`.
// verus-lint: allow(no-new-open-spec): one push a store
pub open spec fn pushed(h: Seq<CellHistory>, recs: Seq<InvocationCellAccess>) -> Seq<CellHistory> {
    Seq::new(h.len(), |g: int| h[g].push(recs[g]))
}

/// The stores of a session.
pub trait StoreDrivers: Sized {
    /// What one record does in each store.
    type Actions;

    /// Each store is at the end of its history.
    spec fn stand(&self, h: Seq<CellHistory>) -> bool;

    /// How many units each store has.
    spec fn units(&self) -> Seq<nat>;

    /// What a write destroys in each store (`StoreDriver::destroys`).
    spec fn overwrite_rules() -> Seq<OverwriteRule>;

    /// What the record reads and leaves in each store.
    spec fn lists(actions: Self::Actions) -> Seq<InvocationCellAccess>;

    /// Every store takes the record's actions (`StoreDriver::takes`).
    spec fn takes(&self, actions: Self::Actions) -> bool;

    /// Every store has at least the states `cells`, and the request slots tell it what its records
    /// do (`StoreDriver::follows`).
    spec fn follows(&self, cells: CellContents) -> bool;

    /// In every store the actions start from the states `held` and leave `after`
    /// (`StoreDriver::made_from_request_slots`).
    spec fn made_from_request_slots(
        &self,
        actions: Self::Actions,
        held: CellContents,
        after: CellContents,
    ) -> bool;

    /// No store was told of a number above `n`.
    spec fn frontiers_at_most(&self, n: u64) -> bool;

    /// There are as many entries of a record as there are histories and stores.
    proof fn lemma_lens(&self, h: Seq<CellHistory>, actions: Self::Actions)
        requires
            self.stand(h),
        ensures
            Self::lists(actions).len() == h.len() == self.units().len(),
    ;

    /// **One record goes into every store.**
    fn submit(&mut self, actions: &Self::Actions, record: u64, Ghost(h): Ghost<Seq<CellHistory>>)
        requires
            old(self).stand(h) && old(self).takes(*actions) && record < u64::MAX,
        ensures
            final(self).stand(pushed(h, Self::lists(*actions))) && final(self).units() == old(
                self,
            ).units(),
            forall|n: u64| #[trigger]
                final(self).frontiers_at_most(n) == old(self).frontiers_at_most(n),
            forall|b: CellContents, c: CellContents| #[trigger]
                old(self).made_from_request_slots(*actions, b, c) ==> final(self).follows(c),
    ;

    /// Every record below `n` has ended.
    fn complete_records_below(&mut self, n: u64, Ghost(h): Ghost<Seq<CellHistory>>)
        requires
            old(self).stand(h),
            old(self).frontiers_at_most(n),
        ensures
            final(self).stand(h) && final(self).units() == old(self).units(),
            forall|m: u64| n <= m ==> #[trigger] final(self).frontiers_at_most(m),
            forall|c: CellContents| #[trigger] old(self).follows(c) ==> final(self).follows(c),
            forall|r: Self::Actions, b: CellContents, c: CellContents| #[trigger]
                old(self).made_from_request_slots(r, b, c) ==> final(self).made_from_request_slots(
                    r,
                    b,
                    c,
                ),
            forall|r: Self::Actions| #[trigger] old(self).takes(r) ==> final(self).takes(r),
    ;

    /// A record that touches no store adds an empty entry to each history.
    proof fn lemma_skipped(&self, h: Seq<CellHistory>)
        requires
            self.stand(h),
        ensures
            self.stand(pushed(h, none_touched(h.len()))),
    ;

    /// **Every record found what it read, in every store**, and no record was given up.
    proof fn lemma_found(&self, h: Seq<CellHistory>)
        requires
            self.stand(h),
        ensures
            h.len() == Self::overwrite_rules().len(),
            forall|g: int|
                0 <= g < h.len() ==> all_found(#[trigger] h[g]) && h[g].gone == ISet::<int>::empty()
                    && h[g].overwrite_rule == Self::overwrite_rules()[g],
    ;
}

impl StoreDrivers for () {
    type Actions = ();

    open spec fn stand(&self, h: Seq<CellHistory>) -> bool {
        h.len() == 0
    }

    open spec fn units(&self) -> Seq<nat> {
        Seq::empty()
    }

    open spec fn overwrite_rules() -> Seq<OverwriteRule> {
        Seq::empty()
    }

    open spec fn lists(actions: ()) -> Seq<InvocationCellAccess> {
        Seq::empty()
    }

    open spec fn takes(&self, actions: ()) -> bool {
        true
    }

    open spec fn follows(&self, cells: CellContents) -> bool {
        true
    }

    open spec fn made_from_request_slots(
        &self,
        actions: (),
        held: CellContents,
        after: CellContents,
    ) -> bool {
        true
    }

    open spec fn frontiers_at_most(&self, n: u64) -> bool {
        true
    }

    proof fn lemma_lens(&self, h: Seq<CellHistory>, actions: ()) {
    }

    fn submit(&mut self, actions: &(), record: u64, Ghost(h): Ghost<Seq<CellHistory>>) {
    }

    fn complete_records_below(&mut self, n: u64, Ghost(h): Ghost<Seq<CellHistory>>) {
    }

    proof fn lemma_skipped(&self, h: Seq<CellHistory>) {
    }

    proof fn lemma_found(&self, h: Seq<CellHistory>) {
    }
}

impl<D: StoreDriver, T: StoreDrivers> StoreDrivers for StoreCons<D, T> {
    type Actions = StoreCons<D::Actions, T::Actions>;

    open spec fn stand(&self, h: Seq<CellHistory>) -> bool {
        h.len() > 0 && stands(self.first, h[0]) && self.rest.stand(h.drop_first())
    }

    open spec fn units(&self) -> Seq<nat> {
        seq![self.first.units()] + self.rest.units()
    }

    open spec fn overwrite_rules() -> Seq<OverwriteRule> {
        seq![D::destroys()] + T::overwrite_rules()
    }

    open spec fn lists(actions: StoreCons<D::Actions, T::Actions>) -> Seq<InvocationCellAccess> {
        seq![D::lists(actions.first)] + T::lists(actions.rest)
    }

    open spec fn takes(&self, actions: StoreCons<D::Actions, T::Actions>) -> bool {
        self.first.takes(actions.first) && self.rest.takes(actions.rest)
    }

    open spec fn follows(&self, cells: CellContents) -> bool {
        self.first.follows(cells) && self.rest.follows(cells)
    }

    open spec fn made_from_request_slots(
        &self,
        actions: StoreCons<D::Actions, T::Actions>,
        held: CellContents,
        after: CellContents,
    ) -> bool {
        self.first.made_from_request_slots(actions.first, held, after)
            && self.rest.made_from_request_slots(actions.rest, held, after)
    }

    open spec fn frontiers_at_most(&self, n: u64) -> bool {
        self.first.frontier() <= n && self.rest.frontiers_at_most(n)
    }

    proof fn lemma_lens(&self, h: Seq<CellHistory>, actions: StoreCons<D::Actions, T::Actions>) {
        self.rest.lemma_lens(h.drop_first(), actions.rest);
    }

    fn submit(
        &mut self,
        actions: &StoreCons<D::Actions, T::Actions>,
        record: u64,
        Ghost(h): Ghost<Seq<CellHistory>>,
    ) {
        assert(self.first.ready()) by {
            reveal(stands);
        }
        self.first.submit(&actions.first, record);
        self.rest.submit(&actions.rest, record, Ghost(h.drop_first()));
        proof {
            let recs = Self::lists(*actions);
            old(self).lemma_lens(h, *actions);
            lemma_submitted(old(self).first, self.first, h[0], recs[0]);
            assert(recs.drop_first() =~= T::lists(actions.rest));
            assert(pushed(h, recs).drop_first() =~= pushed(h.drop_first(), recs.drop_first()));
        }
    }

    fn complete_records_below(&mut self, n: u64, Ghost(h): Ghost<Seq<CellHistory>>) {
        assert(self.first.ready()) by {
            reveal(stands);
        }
        self.first.complete_records_below(n);
        self.rest.complete_records_below(n, Ghost(h.drop_first()));
        assert(stands(self.first, h[0])) by {
            reveal(stands);
            lemma_less(h[0], old(self).first.holds(), self.first.holds());
        }
    }

    proof fn lemma_skipped(&self, h: Seq<CellHistory>) {
        let t = h.drop_first();
        lemma_one_skipped(self.first, h[0]);
        self.rest.lemma_skipped(t);
        assert(pushed(h, none_touched(h.len())).drop_first() =~= pushed(t, none_touched(t.len())));
    }

    proof fn lemma_found(&self, h: Seq<CellHistory>) {
        self.rest.lemma_found(h.drop_first());
        assert forall|g: int| 0 <= g < h.len() implies all_found(#[trigger] h[g]) && h[g].gone
            == ISet::<int>::empty() && h[g].overwrite_rule == Self::overwrite_rules()[g] by {
            if g == 0 {
                reveal(stands);
            } else {
                assert(h.drop_first()[g - 1] == h[g] && Self::overwrite_rules()[g]
                    == T::overwrite_rules()[g - 1]);
            }
        }
    }
}

} // verus!
