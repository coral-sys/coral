//! **Linking an auxiliary input keeps the handle's invariant** ([`EngineHandle::link_value`]): it
//! adds a step to the run and changes nothing else in the handle.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::HeldValue;
use super::{EngineHandle, OpList, StepRule};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::Lineage;
use vstd::prelude::*;

verus! {

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// The handle after a step that holds `v` and leaves it in unit `unit`.
    pub(super) proof fn lemma_value_step(self, old: Self, v: HeldValue, unit: nat)
        requires
            old.inv() && self.steps.inv() && self.steps.value_linked(old.steps, v, unit),
            self == (EngineHandle { steps: self.steps, ..old }),
        ensures
            self.inv() && self.steps().names() == old.steps().names() && self.name() == old.name(),
    {
        Lineage::lemma_value_linked(self.steps, old.steps, v, unit);
        let (a, b) = (old.steps.known_requests().steps, self.steps.known_requests().steps);
        assert(a =~= b.subrange(0, a.len() as int));
        assert forall|first: Lineage|
            old.steps.is_later_lineage_of(first) implies #[trigger] self.steps.is_later_lineage_of(
            first,
        ) by {
            Lineage::lemma_went_on_grown(first, old.steps, self.steps);
        }
        self.seen.lemma_run_later(old.steps, self.steps, self.pages);
        old.lemma_pages_grown(self);
    }
}

} // verus!
