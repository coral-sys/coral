//! Rule::Contract, how often a collective is called (`collectives_call_every_device`, a clause of
//! the core's seal). The vendor's library joins the n-th calls that the devices of a communicator
//! make, whatever events they were made for. So each event on a communicator makes one call on each
//! of its devices:
//! - no two launches of an event that names a communicator are on one device;
//! - every event that names a communicator has launches on the same devices as the first one that
//!   names it.
//!
//! The check walks the contracts and not the units that run them: a contract that no unit runs is
//! held to the rule too.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
#[cfg(verus_keep_ghost)]
use crate::devices::{lemma_contract_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use crate::launch_args::{lemma_event_parts, lemma_launch_parts};
#[cfg(verus_keep_ghost)]
use crate::launch_comm::lemma_launch_comm;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::count;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

verus! {

/// The refusal of two launches of one event on one device (`site`: the contract; `values`: the
/// event and the second launch).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_COMM_TWICE: &'static str = "a collective has two launches on one device";

/// The refusal of an event on other devices than an earlier one of its communicator (`site`: the
/// contract; `values`: the event, and the earlier one's contract and event).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_COMM_OTHERS: &'static str =
    "two collectives of one communicator run on different devices";

/// The first event that names a communicator.
struct First {
    /// The communicator.
    comm: u64,
    /// The event's contract.
    contract: usize,
    /// The event.
    event: usize,
}

/// Event `j` of contract `c`.
spec fn event_at(d: DeploymentData, c: int, j: int) -> EventData {
    d.contracts@[c].events@[j]
}

/// The communicator that an event names.
spec fn comm_at(e: EventData) -> Option<u64> {
    if e.launches@.len() > 0 {
        e.launches@[0].comm
    } else {
        None
    }
}

/// Entry `i` of the list is a first event on communicator `n`, with launches on the devices of `e`.
spec fn joins(d: DeploymentData, firsts: Seq<First>, i: int, n: u64, e: EventData) -> bool {
    &&& 0 <= i < firsts.len() && firsts[i].comm == n
    &&& same_devices(event_at(d, firsts[i].contract as int, firsts[i].event as int).den(), e.den())
}

/// Event `e` keeps the rule, by the list of first events.
#[verifier::opaque]
spec fn event_whole(d: DeploymentData, firsts: Seq<First>, e: EventData) -> bool {
    one_launch_each(e.den()) && (comm_at(e) matches Some(n) ==> exists|i: int| #[trigger]
        joins(d, firsts, i, n, e))
}

/// The list names events of the plan data, and no communicator twice.
spec fn firsts_ok(d: DeploymentData, firsts: Seq<First>) -> bool {
    &&& forall|i: int|
        0 <= i < firsts.len() ==> (#[trigger] firsts[i]).contract < d.contracts@.len()
            && firsts[i].event < d.contracts@[firsts[i].contract as int].events@.len()
    &&& forall|i: int, i2: int|
        0 <= i < i2 < firsts.len() ==> (#[trigger] firsts[i]).comm != (#[trigger] firsts[i2]).comm
}

/// The first `n` events of contract `c` keep the rule.
spec fn events_whole(d: DeploymentData, firsts: Seq<First>, c: int, n: int) -> bool {
    forall|j: int| 0 <= j < n ==> event_whole(d, firsts, #[trigger] event_at(d, c, j))
}

/// A longer list says the same of an event.
proof fn lemma_more_firsts(d: DeploymentData, firsts: Seq<First>, f: First)
    ensures
        forall|e: EventData| #[trigger]
            event_whole(d, firsts, e) ==> event_whole(d, firsts.push(f), e),
{
    reveal(event_whole);
    assert forall|e: EventData| #[trigger] event_whole(d, firsts, e) implies event_whole(
        d,
        firsts.push(f),
        e,
    ) by {
        if let Some(n) = comm_at(e) {
            let i = choose|i: int| #[trigger] joins(d, firsts, i, n, e);
            assert(joins(d, firsts.push(f), i, n, e));
        }
    }
}

/// Launch `l` of an event, its device and its communicator.
proof fn lemma_launch_at(e: EventData, l: int)
    requires
        0 <= l < e.launches@.len(),
    ensures
        e.den().launches.len() == e.launches@.len(),
        e.den().launches[l].device == DeviceId(e.launches@[l].device as nat),
        e.den().launches[l].comm is Some <==> e.launches@[l].comm is Some,
{
    lemma_event_parts(e);
    lemma_launch_parts(e.launches@[l]);
    lemma_launch_comm(e.launches@[l]);
}

/// Two launches of `e`, of which one names a communicator, are on two devices; else the second one
/// of the first such pair.
fn find_second_launch_on_device(e: &EventData, steps: &mut u64) -> (r: Option<usize>)
    ensures
        r is None ==> one_launch_each(e.den()),
{
    let ls = &e.launches;
    let mut b: usize = 0;
    while b < ls.len()
        invariant
            b <= ls@.len(),
            ls@ == e.launches@,
            forall|x: int, y: int|
                0 <= x < y < b && (ls@[x].comm is Some || ls@[y].comm is Some) ==> (
                #[trigger] ls@[x]).device != (#[trigger] ls@[y]).device,
        decreases ls@.len() - b,
    {
        let mut a: usize = 0;
        while a < b
            invariant
                a <= b < ls@.len(),
                ls@ == e.launches@,
                forall|x: int|
                    0 <= x < a && (ls@[x].comm is Some || ls@[b as int].comm is Some) ==> (
                    #[trigger] ls@[x]).device != ls@[b as int].device,
            decreases b - a,
        {
            count(steps, 1);
            if ls[a].device == ls[b].device && (ls[a].comm.is_some() || ls[b].comm.is_some()) {
                return Some(b);
            }
            a += 1;
        }
        b += 1;
    }
    proof {
        reveal(one_launch_each);
        let ds = e.den().launches;
        assert forall|x: int, y: int|
            0 <= x < y < ds.len() && (ds[x].comm is Some || ds[y].comm is Some) implies (
        #[trigger] ds[x]).device != (#[trigger] ds[y]).device by {
            lemma_event_parts(*e);
            lemma_launch_at(*e, x);
            lemma_launch_at(*e, y);
        }
    }
    None
}

/// When the device of each launch of `a` has a launch of `b`, so has each device that `a` runs on.
proof fn lemma_within(a: EventData, b: EventData)
    requires
        forall|i: int|
            0 <= i < a.launches@.len() ==> launched_on(
                b.den(),
                DeviceId((#[trigger] a.launches@[i]).device as nat),
            ),
    ensures
        forall|x: DeviceId| #[trigger] launched_on(a.den(), x) ==> launched_on(b.den(), x),
{
    assert forall|x: DeviceId| #[trigger] launched_on(a.den(), x) implies launched_on(
        b.den(),
        x,
    ) by {
        lemma_event_parts(a);
        let l = choose|l: int|
            0 <= l < a.den().launches.len() && (#[trigger] a.den().launches[l]).device == x;
        lemma_launch_at(a, l);
        assert(launched_on(b.den(), DeviceId(a.launches@[l].device as nat)));
    }
}

/// Every launch of `a` is on the device of some launch of `b`.
fn check_launch_devices_within(a: &EventData, b: &EventData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> forall|x: DeviceId| #[trigger] launched_on(a.den(), x) ==> launched_on(b.den(), x),
{
    let mut i: usize = 0;
    while i < a.launches.len()
        invariant
            i <= a.launches@.len(),
            forall|x: int|
                0 <= x < i ==> launched_on(
                    b.den(),
                    DeviceId((#[trigger] a.launches@[x]).device as nat),
                ),
        decreases a.launches@.len() - i,
    {
        let mut k: usize = 0;
        while k < b.launches.len() && b.launches[k].device != a.launches[i].device
            invariant
                k <= b.launches@.len(),
                i < a.launches@.len(),
            decreases b.launches@.len() - k,
        {
            count(steps, 1);
            k += 1;
        }
        if k >= b.launches.len() {
            return false;
        }
        proof {
            lemma_launch_at(*b, k as int);
            assert(b.den().launches[k as int].device == DeviceId(
                a.launches@[i as int].device as nat,
            ));
        }
        i += 1;
    }
    proof {
        lemma_within(*a, *b);
    }
    true
}

/// The place of communicator `n` in the list.
fn first_of(firsts: &[First], n: u64, steps: &mut u64) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < firsts@.len() && firsts@[i as int].comm == n,
        r is None ==> forall|i: int| 0 <= i < firsts@.len() ==> (#[trigger] firsts@[i]).comm != n,
{
    let mut i: usize = 0;
    while i < firsts.len()
        invariant
            i <= firsts@.len(),
            forall|x: int| 0 <= x < i ==> (#[trigger] firsts@[x]).comm != n,
        decreases firsts@.len() - i,
    {
        count(steps, 1);
        if firsts[i].comm == n {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Event `j` of contract `c` keeps the rule, and is on the list when it is the first of its
/// communicator.
fn check_event_comm_whole(
    d: &DeploymentData,
    c: usize,
    j: usize,
    firsts: &mut Vec<First>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        c < d.contracts@.len(),
        j < d.contracts@[c as int].events@.len(),
        firsts_ok(*d, old(firsts)@),
    ensures
        firsts_ok(*d, final(firsts)@),
        r is Ok ==> event_whole(*d, final(firsts)@, event_at(*d, c as int, j as int)),
        forall|e: EventData| #[trigger]
            event_whole(*d, old(firsts)@, e) ==> event_whole(*d, final(firsts)@, e),
{
    let e = &d.contracts[c].events[j];
    let site = Site { contract: Some(ContractIx(c as u64)), ..Site::none() };
    if let Some(l) = find_second_launch_on_device(e, steps) {
        return Err(
            Refusal::Failed {
                rule: Rule::Contract,
                cause: CAUSE_COMM_TWICE,
                site,
                values: vec![j as i64, l as i64],
            },
        );
    }
    if e.launches.is_empty() {
        assert(event_whole(*d, firsts@, *e)) by {
            reveal(event_whole);
        }
        return Ok(());
    }
    let n = match e.launches[0].comm {
        Some(n) => n,
        None => {
            assert(event_whole(*d, firsts@, *e)) by {
                reveal(event_whole);
            }
            return Ok(());
        },
    };
    match first_of(firsts.as_slice(), n, steps) {
        Some(i) => {
            let (c0, j0) = (firsts[i].contract, firsts[i].event);
            let e0 = &d.contracts[c0].events[j0];
            if !check_launch_devices_within(e0, e, steps) || !check_launch_devices_within(
                e,
                e0,
                steps,
            ) {
                return Err(
                    Refusal::Failed {
                        rule: Rule::Contract,
                        cause: CAUSE_COMM_OTHERS,
                        site,
                        values: vec![j as i64, c0 as i64, j0 as i64],
                    },
                );
            }
            proof {
                reveal(event_whole);
                reveal(same_devices);
                assert(joins(*d, firsts@, i as int, n, *e));
            }
        },
        None => {
            let f = First { comm: n, contract: c, event: j };
            let ghost before = firsts@;
            firsts.push(f);
            proof {
                lemma_more_firsts(*d, before, f);
                reveal(event_whole);
                reveal(same_devices);
                assert(joins(*d, firsts@, before.len() as int, n, *e));
            }
        },
    }
    Ok(())
}

/// **Every collective makes one call on each device of its communicator**
/// (`collectives_call_every_device`). One pass over the contracts: each event is compared with
/// itself and with the first event of its communicator.
pub fn check_comms_whole(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> collectives_call_every_device(d.den()),
{
    let mut firsts: Vec<First> = Vec::new();
    let mut c: usize = 0;
    while c < d.contracts.len()
        invariant
            c <= d.contracts@.len(),
            firsts_ok(*d, firsts@),
            forall|x: int|
                0 <= x < c ==> #[trigger] events_whole(
                    *d,
                    firsts@,
                    x,
                    d.contracts@[x].events@.len() as int,
                ),
        decreases d.contracts@.len() - c,
    {
        let mut j: usize = 0;
        while j < d.contracts[c].events.len()
            invariant
                c < d.contracts@.len(),
                j <= d.contracts@[c as int].events@.len(),
                firsts_ok(*d, firsts@),
                events_whole(*d, firsts@, c as int, j as int),
                forall|x: int|
                    0 <= x < c ==> #[trigger] events_whole(
                        *d,
                        firsts@,
                        x,
                        d.contracts@[x].events@.len() as int,
                    ),
            decreases d.contracts@[c as int].events@.len() - j,
        {
            count(steps, 1);
            let ghost before = firsts@;
            check_event_comm_whole(d, c, j, &mut firsts, steps)?;
            proof {
                // The list grew: what it said of the earlier events still stands.
                assert forall|x: int| 0 <= x < c implies #[trigger] events_whole(
                    *d,
                    firsts@,
                    x,
                    d.contracts@[x].events@.len() as int,
                ) by {
                    assert(events_whole(*d, before, x, d.contracts@[x].events@.len() as int));
                }
            }
            j += 1;
        }
        c += 1;
    }
    proof {
        lemma_whole(*d, firsts@);
    }
    Ok(())
}

/// Every contract passes, so the deployment keeps the rule.
proof fn lemma_whole(d: DeploymentData, firsts: Seq<First>)
    requires
        input_bounds_ok(d),
        firsts_ok(d, firsts),
        forall|c: int|
            0 <= c < d.contracts@.len() ==> #[trigger] events_whole(
                d,
                firsts,
                c,
                d.contracts@[c].events@.len() as int,
            ),
    ensures
        collectives_call_every_device(d.den()),
{
    let dd = d.den();
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(dd, q, u, j) && q < dd.plans.len() implies one_launch_each(
        contract_of(dd, q, u).events[j],
    ) by {
        lemma_event_of(d, firsts, q, u, j);
    }
    assert forall|q: nat, u: int, j: int, q2: nat, u2: int, j2: int| #[trigger]
        plan_event(dd, q, u, j) && q < dd.plans.len() && #[trigger] plan_event(dd, q2, u2, j2) && q2
            < dd.plans.len() && event_comm(contract_of(dd, q, u).events[j]) is Some && event_comm(
            contract_of(dd, q, u).events[j],
        ) == event_comm(contract_of(dd, q2, u2).events[j2]) implies same_devices(
        contract_of(dd, q, u).events[j],
        contract_of(dd, q2, u2).events[j2],
    ) by {
        let i = lemma_event_of(d, firsts, q, u, j);
        let i2 = lemma_event_of(d, firsts, q2, u2, j2);
        assert(firsts[i].comm == firsts[i2].comm);
        assert(i == i2);
        reveal(same_devices);
    }
    reveal(collectives_call_every_device);
}

/// One event that a plan runs: it has one launch a device, and the place in the list of its
/// communicator's first event, on the same devices.
proof fn lemma_event_of(d: DeploymentData, firsts: Seq<First>, q: nat, u: int, j: int) -> (i: int)
    requires
        input_bounds_ok(d),
        forall|c: int|
            0 <= c < d.contracts@.len() ==> #[trigger] events_whole(
                d,
                firsts,
                c,
                d.contracts@[c].events@.len() as int,
            ),
        q < d.den().plans.len(),
        plan_event(d.den(), q, u, j),
    ensures
        one_launch_each(contract_of(d.den(), q, u).events[j]),
        event_comm(contract_of(d.den(), q, u).events[j]) matches Some(n) ==> 0 <= i < firsts.len()
            && CommId(firsts[i].comm as nat) == n && same_devices(
            event_at(d, firsts[i].contract as int, firsts[i].event as int).den(),
            contract_of(d.den(), q, u).events[j],
        ),
{
    crate::devices::lemma_plan_den(d.plans@[q as int]);
    assert(d.den().plans[q as int] == d.plans@[q as int].den());
    lemma_bounds_unit(d, q as int, u);
    lemma_unit_contract(d, q as int, u);
    let c = d.plans@[q as int].units@[u].contract.0 as int;
    lemma_contract_den(d.contracts@[c]);
    let e = event_at(d, c, j);
    assert(contract_of(d.den(), q, u).events[j] == e.den());
    assert(events_whole(d, firsts, c, d.contracts@[c].events@.len() as int));
    assert(event_whole(d, firsts, e));
    reveal(event_whole);
    lemma_event_parts(e);
    if e.launches@.len() > 0 {
        lemma_launch_comm(e.launches@[0]);
    }
    if let Some(n) = comm_at(e) {
        choose|i: int| #[trigger] joins(d, firsts, i, n, e)
    } else {
        0
    }
}

} // verus!
