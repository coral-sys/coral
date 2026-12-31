//! **Every entry fact about an auxiliary input of a request has its source** (`values_sourced`),
//! which `lemma_others_sourced` takes for facts of that kind.
//!
//! The session keeps these values itself, as it keeps the outputs on the GPU, and the library's own
//! stores do not know the records that compute them.
//!
//! Which step's value each unit holds when a record starts is computed from the records before it
//! (`names::values_before`), and the record's names say so. The record that computed the value left
//! it whole in that unit, and only a record that computes a value for the same unit stores there
//! (`kept_values::values_followed`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::stores::{entry_fact, entry_there},
    coral_plan_ir::data::DeploymentData,
    coral_plan_dataflow::{
        page_copies::by_param, kept_values::about_value, std_stores::StdStores, stores::StoreList,
    },
    coral_spec::execution::run::*,
};
use vstd::prelude::*;

verus! {

/// **Each entry fact of records 1 to `k` about an auxiliary input of a request has its source.**
/// Left out are facts that a parameter names (`by_param`) and facts that a store of `StdStores` or
/// of `S` knows, since that store answers for them. `S`: the kinds that have a store of their own.
#[verifier::opaque]
pub open spec fn values_sourced<S: StoreList>(dx: DeploymentData, r: Run, k: nat) -> bool {
    forall|m: int, x: int|
        entry_there(dx, r, k, (m, x)) && about_value(entry_fact(dx, r, (m, x))) && !by_param(
            entry_fact(dx, r, (m, x)),
        ) && !StdStores::knows(entry_fact(dx, r, (m, x))) && !S::knows(entry_fact(dx, r, (m, x)))
            ==> #[trigger] entry_sourced(dx.den(), r, m, x)
}

/// **If no plan of the deployment has such a fact, there is nothing to show**, whatever its records
/// did.
pub proof fn lemma_no_values_sourced<S: StoreList>(dx: DeploymentData, r: Run, k: nat)
    requires
        forall|q: int, x: int|
            0 <= q < dx.plans@.len() && 0 <= x < dx.plans@[q].entry@.len() ==> !about_value(
                #[trigger] dx.plans@[q].entry@[x],
            ),
        forall|m: int|
            0 <= m <= k && m < r.invocations.len() ==> (#[trigger] r.invocations[m]).plan
                < dx.plans@.len(),
    ensures
        values_sourced::<S>(dx, r, k),
{
    reveal(values_sourced);
    assert forall|m: int, x: int|
        entry_there(dx, r, k, (m, x)) && about_value(
            entry_fact(dx, r, (m, x)),
        ) implies #[trigger] entry_sourced(dx.den(), r, m, x) by {
        assert(r.invocations[m].plan < dx.plans@.len());
    }
}

/// Control: a record that reads a value that no record left is refused.
proof fn lemma_unsourced_refused<S: StoreList>(dx: DeploymentData, r: Run, k: nat, m: int, x: int)
    requires
        entry_there(dx, r, k, (m, x)) && about_value(entry_fact(dx, r, (m, x))) && !by_param(
            entry_fact(dx, r, (m, x)),
        ),
        !StdStores::knows(entry_fact(dx, r, (m, x))) && !S::knows(entry_fact(dx, r, (m, x)))
            && !entry_sourced(dx.den(), r, m, x),
    ensures
        !values_sourced::<S>(dx, r, k),
{
    reveal(values_sourced);
}

} // verus!
