//! **Where the plans have the store** ([`KeptUnits`]): just where they have Coral's recurrent
//! states. Every question about a plan goes to Coral's kind (`KeptStates`), so a plan that serves
//! with that kind serves with this one. What differs is the store.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::unit_restore::InvocationHeader;
use coral_runtime_table_checks::staged_facts::record_states::{StoreCopy, StoreTables};
use coral_runtime_table_checks::{
    store_driver::RequestStore, store_served::StorePlaced, stores::StoreSourced,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::InvocationCellAccess;
use coral_graph_ir::plugin::list::Named;
use coral_plan_ir::{data::*, refusal::Refusal};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_plan_dataflow::{kept_state_room::states_units, kept_states::KeptStates, stores::StoreSpec};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{page_copies::CopyAt, restored_unit::by_number};
use coral_plan_units::key_forms::KeyParts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{memory::Args, run::*};
use crate::store::UnitStore;
use vstd::prelude::*;

verus! {

/// The kind.
pub struct KeptUnits;

impl Named for KeptUnits {
    open spec fn id() -> Seq<char> {
        "external/unit-states"@
    }

    fn id_exec() -> (s: &'static str) {
        "external/unit-states"
    }
}

impl StoreSpec for KeptUnits {
    open spec fn is_about(a: AssertData) -> bool {
        KeptStates::is_about(a)
    }

    open spec fn is_left(a: AssertData) -> bool {
        KeptStates::is_left(a)
    }

    open spec fn kept_by_plans(d: DeploymentData, n: KeyParts) -> bool {
        KeptStates::kept_by_plans(d, n)
    }

    fn check_is_about(a: &AssertData, steps: &mut u64) -> (r: bool) {
        KeptStates::check_is_about(a, steps)
    }

    fn check_is_left(a: &AssertData, steps: &mut u64) -> (r: bool) {
        KeptStates::check_is_left(a, steps)
    }

    fn check(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<(), Refusal>) {
        KeptStates::check(d, n, steps)
    }
}

impl StoreSourced for KeptUnits {
    /// What Coral's kind says: each entry fact by which a step reads a state has its source.
    open spec fn given(d: DeploymentData, n: KeyParts, r: Run, k: nat) -> bool {
        KeptStates::given(d, n, r, k)
    }

    proof fn lemma_sourced(d: DeploymentData, n: KeyParts, r: Run, k: nat, at: (int, int)) {
        KeptStates::lemma_sourced(d, n, r, k, at);
    }
}

impl StorePlaced for KeptUnits {
    type Driver = UnitStore;

    open spec fn cells(d: DeploymentData, n: KeyParts) -> Seq<u64> {
        KeptStates::cells(d, n)
    }

    open spec fn tables(d: DeploymentData, n: KeyParts, plan: int) -> Option<StoreTables> {
        KeptStates::tables(d, n, plan)
    }

    open spec fn copies(d: DeploymentData, n: KeyParts, plan: int) -> Seq<StoreCopy> {
        KeptStates::copies(d, n, plan)
    }

    open spec fn came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: nat,
        rec: InvocationCellAccess,
    ) -> bool {
        KeptStates::came(d, n, st, units, rec)
    }

    open spec fn fits(d: DeploymentData, n: KeyParts, units: nat) -> bool {
        KeptStates::fits(d, n, units)
    }

    proof fn lemma_cells_read(d: DeploymentData, n: KeyParts) {
        KeptStates::lemma_cells_read(d, n);
    }

    proof fn lemma_none_came(d: DeploymentData, n: KeyParts, st: InvocationHeader, units: nat) {
        assert forall|i: int| 0 <= i < KeptStates::cells(d, n).len() implies !by_number(
            d,
            st.plan,
            #[trigger] KeptStates::cells(d, n)[i] as nat,
        ) by {
            assert(!by_number(d, st.plan, Self::cells(d, n)[i] as nat));
        }
        KeptStates::lemma_none_came(d, n, st, units);
    }

    proof fn lemma_one_came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: nat,
        k: CopyAt,
        b: (int, nat),
    ) {
        assert forall|i: int| 0 <= i < KeptStates::cells(d, n).len() implies by_number(
            d,
            st.plan,
            #[trigger] KeptStates::cells(d, n)[i] as nat,
        ) by {
            assert(by_number(d, st.plan, Self::cells(d, n)[i] as nat));
        }
        KeptStates::lemma_one_came(d, n, st, units, k, b);
    }

    proof fn lemma_back_left(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: nat,
        rec: InvocationCellAccess,
        x: (int, int),
        y: int,
    ) {
        KeptStates::lemma_back_left(d, n, st, units, rec, x, y);
    }

    proof fn lemma_unit_inside(
        d: DeploymentData,
        n: KeyParts,
        units: nat,
        x: (int, int),
        at: (int, Args),
        v: int,
    ) {
        KeptStates::lemma_unit_inside(d, n, units, x, at, v);
    }

    proof fn lemma_fits_nowhere(d: DeploymentData, n: KeyParts) {
        assert forall|q: int| 0 <= q < d.plans@.len() implies (#[trigger] KeptStates::tables(
            d,
            n,
            q,
        )) is None by {
            assert(Self::tables(d, n, q) is None);
        }
        KeptStates::lemma_fits_nowhere(d, n);
    }

    fn compute_store_tables(d: &DeploymentData, n: &KeyParts, plan: usize) -> (r: Option<
        StoreTables,
    >) {
        KeptStates::compute_store_tables(d, n, plan)
    }

    fn compute_store_copies(d: &DeploymentData, n: &KeyParts, plan: usize) -> (r: Vec<StoreCopy>) {
        KeptStates::compute_store_copies(d, n, plan)
    }

    fn compute_cell_buffers(d: &DeploymentData, n: &KeyParts) -> (r: Vec<u64>) {
        KeptStates::compute_cell_buffers(d, n)
    }

    /// As many units as the states' buffers have in the plans.
    fn open(d: &DeploymentData, n: &KeyParts) -> (r: Option<UnitStore>) {
        match states_units(d) {
            Some(units) => Some(UnitStore::new(units)),
            None => None,
        }
    }
}

} // verus!
