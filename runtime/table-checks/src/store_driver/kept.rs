//! **A store, or none** ([`Kept`]): what a session holds for one kind of state in a library's list.
//!
//! A library lists the kinds of all its models, and most models have only a few of them. For a kind
//! that no plan has, no store is opened, and the session holds `Nowhere`. So the author of a kind
//! has no extra case to write for models without it.
//!
//! A store that is `Nowhere` is never asked for actions. A record whose plan does not have the
//! store uses the kind's own `RequestStore::no_actions`.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use super::*;
use crate::{batch::Batch, staged_facts::record_states::RequestStateRead};
#[cfg(verus_keep_ghost)]
use crate::staged_facts::record_states::SpecUnitWords;
#[cfg(verus_keep_ghost)]
use crate::frame_names::BatchedRequest;

verus! {

/// The store of one kind, if some plan has it.
pub enum Kept<D> {
    /// Some plan has it.
    Here(D),
    /// No plan has it. Every record below `ended` has ended.
    Nowhere {
        /// The number that the session said last.
        ended: u64,
    },
}

/// A record that does not touch a store leaves it as it was.
pub(super) proof fn lemma_untouched(spoils: OverwriteRule, held: CellContents)
    ensures
        links(held, held, untouched(), spoils),
{
    lemma_one_run(ISet::empty(), ISet::empty());
    reveal(links);
    reveal(reads_are_held);
    reveal(steps_new);
    reveal(overwritten_cells_empty);
    reveal(cell_overwritten);
    reveal(linked);
}

impl<D: StoreDriver> StoreDriver for Kept<D> {
    type Actions = D::Actions;

    open spec fn ready(&self) -> bool {
        self matches Kept::Here(d) ==> d.ready()
    }

    open spec fn holds(&self) -> CellContents {
        match self {
            Kept::Here(d) => d.holds(),
            Kept::Nowhere { .. } => |c: StoreCell| None,
        }
    }

    open spec fn destroys() -> OverwriteRule {
        D::destroys()
    }

    open spec fn units(&self) -> nat {
        match self {
            Kept::Here(d) => d.units(),
            Kept::Nowhere { .. } => 0,
        }
    }

    open spec fn frontier(&self) -> u64 {
        match self {
            Kept::Here(d) => d.frontier(),
            Kept::Nowhere { ended } => *ended,
        }
    }

    open spec fn lists(actions: D::Actions) -> InvocationCellAccess {
        D::lists(actions)
    }

    /// Actions for a store that no plan has must touch nothing.
    open spec fn takes(&self, actions: D::Actions) -> bool {
        match self {
            Kept::Here(d) => d.takes(actions),
            Kept::Nowhere { .. } => D::lists(actions) == untouched(),
        }
    }

    open spec fn follows(&self, cells: CellContents) -> bool {
        self matches Kept::Here(d) ==> d.follows(cells)
    }

    open spec fn made_from_request_slots(
        &self,
        actions: D::Actions,
        held: CellContents,
        after: CellContents,
    ) -> bool {
        self matches Kept::Here(d) ==> d.made_from_request_slots(actions, held, after)
    }

    fn submit(&mut self, actions: &D::Actions, record: u64) {
        match self {
            Kept::Here(d) => d.submit(actions, record),
            Kept::Nowhere { .. } => {
                proof {
                    lemma_untouched(D::destroys(), self.holds());
                    lemma_forgets_nothing(
                        self.holds(),
                        self.holds(),
                        D::lists(*actions),
                        D::destroys(),
                    );
                }
            },
        }
    }

    fn complete_records_below(&mut self, n: u64) {
        proof {
            reveal(no_steps_added);
        }
        match self {
            Kept::Here(d) => d.complete_records_below(n),
            Kept::Nowhere { ended } => *ended = n,
        }
    }
}

impl<D: RequestStore> RequestStore for Kept<D> {
    open spec fn names(actions: D::Actions, batch: Seq<BatchedRequest>, keeps: nat) -> bool {
        D::names(actions, batch, keeps)
    }

    open spec fn words_of(actions: D::Actions) -> SpecUnitWords {
        D::words_of(actions)
    }

    /// The actions are those of the kind, so what the kind proves of them holds here too.
    proof fn lemma_has(actions: D::Actions, batch: Seq<BatchedRequest>, keeps: nat) {
        D::lemma_has(actions, batch, keeps);
    }

    proof fn lemma_units_named(actions: D::Actions, batch: Seq<BatchedRequest>, keeps: nat) {
        D::lemma_units_named(actions, batch, keeps);
    }

    proof fn lemma_units_listed(actions: D::Actions, batch: Seq<BatchedRequest>, keeps: nat) {
        D::lemma_units_listed(actions, batch, keeps);
    }

    /// A store that no plan has refuses no request.
    open spec fn room(&self) -> bool {
        self matches Kept::Here(d) ==> d.room()
    }

    fn places(&self) -> Option<u64> {
        match self {
            Kept::Here(d) => d.places(),
            Kept::Nowhere { .. } => None,
        }
    }

    fn has_room(&self) -> (ok: bool) {
        match self {
            Kept::Here(d) => d.has_room(),
            Kept::Nowhere { .. } => true,
        }
    }

    fn enter(&mut self, request: u64) {
        proof {
            reveal(no_steps_added);
        }
        if let Kept::Here(d) = self {
            d.enter(request);
        }
    }

    fn leave(&mut self, request: u64) {
        proof {
            reveal(no_steps_added);
        }
        if let Kept::Here(d) = self {
            d.leave(request);
        }
    }

    fn no_actions() -> (r: D::Actions) {
        D::no_actions()
    }

    fn actions(&self, batch: &Batch, whose: &[RequestAndLastStep], keeps: u32) -> (r: Option<
        D::Actions,
    >) {
        match self {
            Kept::Here(d) => d.actions(batch, whose, keeps),
            // Only a plan that has the store asks for actions, and there is no such plan.
            Kept::Nowhere { .. } => None,
        }
    }

    proof fn lemma_follows(&self, a: CellContents, b: CellContents) {
        if let Kept::Here(d) = self {
            d.lemma_follows(a, b);
        }
    }

    open spec fn supports_request_slots(&self) -> bool {
        self matches Kept::Here(d) ==> d.supports_request_slots()
    }

    fn can_use_request_slots(&self) -> (ok: bool) {
        match self {
            Kept::Here(d) => d.can_use_request_slots(),
            Kept::Nowhere { .. } => true,
        }
    }

    open spec fn offers_units(&self) -> bool {
        self matches Kept::Here(d) && d.offers_units()
    }

    fn unit_total(&self) -> (n: usize) {
        match self {
            Kept::Here(d) => d.unit_total(),
            Kept::Nowhere { .. } => 0,
        }
    }

    fn does_offer_units(&self) -> (ok: bool) {
        match self {
            Kept::Here(d) => d.does_offer_units(),
            Kept::Nowhere { .. } => false,
        }
    }

    fn use_request_slots(&mut self) {
        proof {
            reveal(no_steps_added);
        }
        if let Kept::Here(d) = self {
            d.use_request_slots();
        }
    }

    fn has_unit(&self, unit: u32, Ghost(cells): Ghost<CellContents>) -> (ok: bool) {
        match self {
            Kept::Here(d) => d.has_unit(unit, Ghost(cells)),
            Kept::Nowhere { .. } => false,
        }
    }

    fn actions_for_request_slots(
        &self,
        said: Option<RequestStateWords>,
        keeps: Option<u32>,
        Ghost(a): Ghost<RequestStateTransition>,
    ) -> (r: Option<D::Actions>) {
        proof {
            reveal(words_inside);
        }
        match (self, keeps) {
            (Kept::Here(d), _) => d.actions_for_request_slots(said, keeps, Ghost(a)),
            // No plan has the store, so no record does anything in it.
            (Kept::Nowhere { .. }, None) => Some(D::no_actions()),
            (Kept::Nowhere { .. }, Some(_)) => None,
        }
    }

    open spec fn restore_role(&self) -> RestoreRole {
        match self {
            Kept::Here(d) => d.restore_role(),
            Kept::Nowhere { .. } => RestoreRole::Beside,
        }
    }

    fn restore_role_and_units(&self) -> (h: (RestoreRole, usize)) {
        match self {
            Kept::Here(d) => d.restore_role_and_units(),
            Kept::Nowhere { .. } => (RestoreRole::Beside, 0),
        }
    }

    fn restore_actions(
        &self,
        b: Option<(u32, u64)>,
        Ghost(held): Ghost<CellContents>,
        Ghost(after): Ghost<CellContents>,
    ) -> (r: D::Actions) {
        match self {
            Kept::Here(d) => d.restore_actions(b, Ghost(held), Ghost(after)),
            Kept::Nowhere { .. } => D::no_actions(),
        }
    }

    fn words(actions: &D::Actions) -> (w: (Vec<RequestStateRead>, Vec<usize>, Vec<usize>)) {
        D::words(actions)
    }
}

} // verus!
