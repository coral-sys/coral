//! What the copy check gives the core: `peers_copy_only` for every plan unit (a conjunct of
//! `events_touch_own_devices`).
#[cfg(verus_keep_ghost)]
use super::{lemma_peer_no_body, copies_ok};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use crate::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_launch_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, peers_copy_only};
use vstd::prelude::*;

verus! {

/// **A copy names a peer only with no body**: `copies_ok` gives the core's `peers_copy_only` for
/// every plan unit's contract.
pub proof fn lemma_peers_copy_only(d: DeploymentData)
    requires
        input_bounds_ok(d),
        copies_ok(d),
    ensures
        forall|q: int, u: int|
            0 <= q < d.den().plans.len() && 0 <= u < d.den().plans[q].units.len()
                ==> #[trigger] peers_copy_only(contract_of(d.den(), q as nat, u)),
{
    assert forall|q: int, u: int|
        0 <= q < d.den().plans.len() && 0 <= u
            < d.den().plans[q].units.len() implies #[trigger] peers_copy_only(
        contract_of(d.den(), q as nat, u),
    ) by {
        lemma_plan_den(d.plans@[q]);
        lemma_bounds_unit(d, q, u);
        let c = d.plans@[q].units@[u].contract.0 as int;
        let k = d.contracts@[c];
        lemma_unit_contract(d, q, u);
        lemma_contract_den(k);
        assert forall|j: int, l: int|
            0 <= j < k.den().events.len() && 0 <= l < k.den().events[j].launches.len() && (
            #[trigger] k.den().events[j].launches[l]).peer is Some implies k.den().body.len()
            == 0 by {
            lemma_event_den(k.events@[j]);
            lemma_launch_den(k.events@[j].launches@[l]);
            lemma_peer_no_body(d, c, j, l);
        }
    }
}

} // verus!
