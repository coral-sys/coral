//! Rule::Contract, units with work on a host: once some launch of a contract runs on a host, every
//! event of that contract has exactly one launch (`host_units_launch_once`). Whether such a unit
//! did what its contract says is the engine's to show, for the whole unit, and the engine can show
//! it of one part an event: a collective of two GPUs beside host work is in no row.
//!
//! Each contract is looked at once. One that no plan runs is not refused.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
use coral_plan_ir::ids::{ContractIx, UnitIx};
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::count;
#[cfg(verus_keep_ghost)]
use crate::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
use crate::host_static::check_device_is_host;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_units_launch_once;
use vstd::prelude::*;

verus! {

/// The refusal cause (`site`: the first unit that runs the contract; `values`: the event and how
/// many launches it has).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_HOST_UNIT_OF_MANY: &'static str =
    "an event of a unit with work on a host does not have exactly one launch";

/// Some launch of the event runs on a host.
spec fn event_on_host(d: DeploymentData, e: EventData) -> bool {
    exists|l: int|
        0 <= l < e.launches@.len() && is_host(
            d.den().devices,
            DeviceId((#[trigger] e.launches@[l]).device as nat),
        )
}

/// Some event of the contract runs on a host.
spec fn on_host(d: DeploymentData, k: ContractData) -> bool {
    exists|j: int| 0 <= j < k.events@.len() && event_on_host(d, #[trigger] k.events@[j])
}

/// Every event of the contract has one launch.
spec fn launches_once(k: ContractData) -> bool {
    forall|j: int| 0 <= j < k.events@.len() ==> (#[trigger] k.events@[j]).launches@.len() == 1
}

/// Some unit of some plan runs contract `c`.
spec fn runs(d: DeploymentData, c: int) -> bool {
    exists|q: int, u: int|
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() && (
        #[trigger] d.plans@[q].units@[u]).contract.0 == c
}

/// Contract `c` has no work on a host, or one launch an event, or no unit runs it.
spec fn contract_good(d: DeploymentData, c: int) -> bool {
    on_host(d, d.contracts@[c]) && runs(d, c) ==> launches_once(d.contracts@[c])
}

fn check_event_on_host(d: &DeploymentData, e: &EventData, steps: &mut u64) -> (ok: bool)
    ensures
        ok == event_on_host(*d, *e),
{
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
            forall|x: int|
                0 <= x < l ==> !is_host(
                    d.den().devices,
                    DeviceId((#[trigger] e.launches@[x]).device as nat),
                ),
        decreases e.launches@.len() - l,
    {
        count(steps, 1);
        if check_device_is_host(d, e.launches[l].device) {
            assert(is_host(d.den().devices, DeviceId(e.launches@[l as int].device as nat)));
            return true;
        }
        l += 1;
    }
    false
}

fn check_contract_on_host(d: &DeploymentData, k: &ContractData, steps: &mut u64) -> (ok: bool)
    ensures
        ok == on_host(*d, *k),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|x: int| 0 <= x < j ==> !event_on_host(*d, #[trigger] k.events@[x]),
        decreases k.events@.len() - j,
    {
        if check_event_on_host(d, &k.events[j], steps) {
            assert(event_on_host(*d, k.events@[j as int]));
            return true;
        }
        j += 1;
    }
    false
}

/// A contract with no work on a host passes; of any other, `Err` names the first event without
/// exactly one launch, and its launches.
fn first_of_many(d: &DeploymentData, k: &ContractData, steps: &mut u64) -> (r: Result<
    (),
    (usize, usize),
>)
    ensures
        r is Ok ==> on_host(*d, *k) ==> launches_once(*k),
{
    if !check_contract_on_host(d, k, steps) {
        return Ok(());
    }
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|x: int| 0 <= x < j ==> (#[trigger] k.events@[x]).launches@.len() == 1,
        decreases k.events@.len() - j,
    {
        count(steps, 1);
        let e = &k.events[j];
        let asked = true;
        if asked && e.launches.len() != 1 {
            return Err((j, e.launches.len()));
        }
        j += 1;
    }
    Ok(())
}

/// The first unit that runs contract `c`, with its plan.
fn first_unit_of(d: &DeploymentData, c: usize, steps: &mut u64) -> (r: Option<(usize, usize)>)
    ensures
        r is None ==> !runs(*d, c as int),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|x: int, y: int|
                0 <= x < q && 0 <= y < d.plans@[x].units@.len() ==> (
                #[trigger] d.plans@[x].units@[y]).contract.0 != c,
        decreases d.plans@.len() - q,
    {
        let us = &d.plans[q].units;
        let mut u: usize = 0;
        while u < us.len()
            invariant
                q < d.plans@.len(),
                us@ == d.plans@[q as int].units@,
                u <= us@.len(),
                forall|y: int| 0 <= y < u ==> (#[trigger] us@[y]).contract.0 != c,
            decreases us@.len() - u,
        {
            count(steps, 1);
            if us[u].contract.0 == c as u64 {
                return Some((q, u));
            }
            u += 1;
        }
        q += 1;
    }
    None
}

/// **Every event of every unit with work on a host has one launch.** Linear in the contracts'
/// launches, and in the plans' units for the one contract it refuses. A refusal names the first
/// plan and unit that run the contract, the event and its launches.
pub fn check_host_launch_once(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> host_units_launch_once(d.den()),
{
    let mut c: usize = 0;
    while c < d.contracts.len()
        invariant
            c <= d.contracts@.len(),
            forall|x: int| 0 <= x < c ==> #[trigger] contract_good(*d, x),
        decreases d.contracts@.len() - c,
    {
        if let Err((j, launches)) = first_of_many(d, &d.contracts[c], steps) {
            if let Some((q, u)) = first_unit_of(d, c, steps) {
                let (plan, unit) = (Some(q as u64), Some(UnitIx(u as u64)));
                let site = Site {
                    plan,
                    unit,
                    contract: Some(ContractIx(c as u64)),
                    ..Site::none()
                };
                return Err(
                    Refusal::Failed {
                        rule: Rule::Contract,
                        cause: CAUSE_HOST_UNIT_OF_MANY,
                        site,
                        values: vec![j as i64, launches as i64],
                    },
                );
            }
        }
        assert(contract_good(*d, c as int));
        c += 1;
    }
    proof {
        lemma_host_one(*d);
    }
    Ok(())
}

/// The data's contracts are the core's.
proof fn lemma_host_one(d: DeploymentData)
    requires
        input_bounds_ok(d),
        forall|x: int| 0 <= x < d.contracts@.len() ==> #[trigger] contract_good(d, x),
    ensures
        host_units_launch_once(d.den()),
{
    reveal(host_units_launch_once);
    let dd = d.den();
    assert forall|q: nat, u: int, j: int|
        q < dd.plans.len() && #[trigger] plan_event(dd, q, u, j) && unit_host_built(
            dd,
            q,
            u,
        ) implies contract_of(dd, q, u).events[j].launches.len() == 1 by {
        let p = d.plans@[q as int];
        lemma_plan_den(p);
        assert(dd.plans[q as int] == p.den());
        lemma_bounds_unit(d, q as int, u);
        lemma_unit_contract(d, q as int, u);
        let c = p.units@[u].contract.0 as int;
        let k = d.contracts@[c];
        lemma_contract_den(k);
        assert(runs(d, c));
        let (e, l) = choose|e: int, l: int|
            0 <= e < k.den().events.len() && 0 <= l < k.den().events[e].launches.len() && is_host(
                dd.devices,
                (#[trigger] k.den().events[e].launches[l]).device,
            );
        lemma_event_den(k.events@[e]);
        lemma_launch_den(k.events@[e].launches@[l]);
        assert(event_on_host(d, k.events@[e]));
        assert(on_host(d, k));
        assert(contract_good(d, c));
        lemma_event_den(k.events@[j]);
        assert(k.events@[j].launches@.len() == 1);
    }
}

} // verus!
