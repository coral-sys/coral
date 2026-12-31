//! **Each state that a plan reads is the request's own** (`StoreServed::lemma_given`), from what a
//! session shows of the store. Coral's proof for its own states gives it, by one fact about this
//! store.
use coral_runtime_table_checks::store_served::StoreServed;
#[cfg(verus_keep_ghost)]
use crate::store::{lemma_unit_store_says, UnitActions};
use crate::kind::KeptUnits;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    state_served::{lemma_states_given, lemma_states_left_before, places_of_states},
    store_served::{StateCopySource, StoreRun},
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_unit_kind::UnitFacts;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::KeyParts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

impl StoreServed for KeptUnits {
    proof fn lemma_given(d: DeploymentData, n: KeyParts, r: Run, k: nat, s: StoreRun<UnitActions>) {
        lemma_unit_store_says();
        reveal(places_of_states);
        lemma_states_given::<KeptUnits>(d, n, r, k, s);
    }

    proof fn lemma_left_before(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreRun<UnitActions>,
        x: StateCopySource,
    ) -> (f: UnitFacts) {
        lemma_unit_store_says();
        reveal(places_of_states);
        lemma_states_left_before::<KeptUnits>(d, n, r, k, s, x)
    }
}

} // verus!
