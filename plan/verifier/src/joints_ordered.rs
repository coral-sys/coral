//! **Two sums over GPUs that share a GPU are in the plan's order**, one before the other. The
//! vendor's library joins the n-th calls that the GPUs of a communicator make. Two GPUs that start
//! two such calls in two orders wait for each other for ever, so a plan that lays a GPU's units on
//! more than one line has to say which of two goes first.
//!
//! What counts is an event of more than one launch, as the core counts them (`started_by`): it has
//! begun before all of its launches have. Each that names a communicator is one.
//!
//! No list of streams stands here: a sum may go on any line, if the plan orders it with every other
//! one. Between units the question is the conflict check's, of other lists: an event of several
//! launches *writes* the devices of them (`joint_lists`), and [`check_order_steps`] says exactly
//! whether any two that write one are ordered. Inside a unit the later event names the earlier one
//! among those it stands behind.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::conflict_seal::count_streams;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::UnitIx;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::count;
use coral_plan_analysis::hb::check_waits_earlier;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::hb::{lemma_plan_hb_data, contract_lists_predecessor};
use coral_plan_analysis::order::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::joints_ordered;
use vstd::prelude::*;

verus! {

/// The refusal of two units (`values`: the plan, the earlier unit, the later one and the device).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_JOINTS: &'static str = "two sums over GPUs that share one are in no order";

/// The refusal of two events of one unit (`values`: the plan, the earlier event and the later one).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_JOINTS_INSIDE: &'static str =
    "two sums of one kernel over GPUs that share one are in no order";

/// The event has more than one launch, and one of them is on device `dev`.
spec fn joint_event(e: EventData, dev: int) -> bool {
    e.launches@.len() > 1 && exists|l: int|
        0 <= l < e.launches@.len() && (#[trigger] e.launches@[l]).device == dev
}

/// An event of unit `u` has one.
spec fn joint_unit(us: Seq<UnitData>, cs: Seq<ContractData>, u: int, dev: int) -> bool {
    &&& us[u].contract.0 < cs.len()
    &&& exists|j: int|
        0 <= j < cs[us[u].contract.0 as int].events@.len() && joint_event(
            #[trigger] cs[us[u].contract.0 as int].events@[j],
            dev,
        )
}

/// Of two events of `es` of several launches that share a device, the later one names the earlier
/// among those it stands behind.
#[verifier::opaque]
spec fn events_in_line(es: Seq<EventData>) -> bool {
    forall|i: int, j: int, dev: int|
        #![trigger joint_event(es[i], dev), joint_event(es[j], dev)]
        0 <= i < j < es.len() && joint_event(es[i], dev) && joint_event(es[j], dev)
            ==> es[j].preds@.contains(i as u64)
}

/// **Any two events of several launches that share a device are in the plan's order.**
#[verifier::opaque]
pub closed spec fn joints_in_line(p: PlanData, cs: Seq<ContractData>) -> bool {
    &&& forall|u: int, v: int, dev: int|
        #![trigger joint_unit(p.units@, cs, u, dev), joint_unit(p.units@, cs, v, dev)]
        0 <= u < v < p.units@.len() && joint_unit(p.units@, cs, u, dev) && joint_unit(
            p.units@,
            cs,
            v,
            dev,
        ) ==> ordered(p.units@, u as nat, v as nat)
    &&& forall|u: int|
        0 <= u < p.units@.len() ==> (#[trigger] p.units@[u]).contract.0 < cs.len()
            && events_in_line(cs[p.units@[u].contract.0 as int].events@)
}

/// Whether `e` and `e2` have several launches each, and two of them on one device.
fn may_share_device(e: &EventData, e2: &EventData, steps: &mut u64) -> (r: bool)
    ensures
        !r ==> forall|dev: int| !(#[trigger] joint_event(*e, dev) && joint_event(*e2, dev)),
{
    if e.launches.len() < 2 || e2.launches.len() < 2 {
        return false;
    }
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
            forall|x: int, y: int|
                0 <= x < l && 0 <= y < e2.launches@.len() ==> (#[trigger] e.launches@[x]).device
                    != (#[trigger] e2.launches@[y]).device,
        decreases e.launches@.len() - l,
    {
        let mut m: usize = 0;
        while m < e2.launches.len()
            invariant
                l < e.launches@.len(),
                m <= e2.launches@.len(),
                forall|y: int|
                    0 <= y < m ==> e.launches@[l as int].device != (
                    #[trigger] e2.launches@[y]).device,
            decreases e2.launches@.len() - m,
        {
            count(steps, 1);
            if e.launches[l].device == e2.launches[m].device {
                return true;
            }
            m += 1;
        }
        l += 1;
    }
    false
}

/// `e` names event `i` among those it stands behind.
fn names_predecessor(e: &EventData, i: usize, steps: &mut u64) -> (r: bool)
    ensures
        r ==> e.preds@.contains(i as u64),
{
    let mut k: usize = 0;
    while k < e.preds.len()
        invariant
            k <= e.preds@.len(),
        decreases e.preds@.len() - k,
    {
        count(steps, 1);
        if e.preds[k] == i as u64 {
            assert(e.preds@[k as int] == i as u64);
            return true;
        }
        k += 1;
    }
    false
}

/// [`events_in_line`], or two events of which it is not so.
fn check_events_in_line(es: &Vec<EventData>, steps: &mut u64) -> (r: Result<(), (usize, usize)>)
    ensures
        r is Ok ==> events_in_line(es@),
{
    let mut j: usize = 0;
    while j < es.len()
        invariant
            j <= es@.len(),
            forall|i: int, k: int, dev: int|
                #![trigger joint_event(es@[i], dev), joint_event(es@[k], dev)]
                0 <= i < k < j && joint_event(es@[i], dev) && joint_event(es@[k], dev)
                    ==> es@[k].preds@.contains(i as u64),
        decreases es@.len() - j,
    {
        let mut i: usize = 0;
        while i < j
            invariant
                i <= j < es@.len(),
                forall|x: int, dev: int|
                    #![trigger joint_event(es@[x], dev), joint_event(es@[j as int], dev)]
                    0 <= x < i && joint_event(es@[x], dev) && joint_event(es@[j as int], dev)
                        ==> es@[j as int].preds@.contains(x as u64),
            decreases j - i,
        {
            if may_share_device(&es[i], &es[j], steps) && !names_predecessor(&es[j], i, steps) {
                return Err((i, j));
            }
            i += 1;
        }
        j += 1;
    }
    proof {
        reveal(events_in_line);
    }
    Ok(())
}

/// What the order's check is asked: each unit writes the devices of its events of several launches,
/// and touches nothing else.
spec fn joint_lists(us: Seq<UnitData>, cs: Seq<ContractData>, a: Seq<Access>) -> bool {
    &&& a.len() == us.len()
    &&& forall|u: int, dev: int|
        0 <= u < us.len() && #[trigger] joint_unit(us, cs, u, dev) ==> writes(a, u, dev)
}

/// A list that grows keeps what it has.
proof fn lemma_has_pushed(s: Seq<usize>, x: usize, t: int)
    requires
        has(s, t),
    ensures
        has(s.push(x), t),
{
    reveal(has);
    let i = choose|i: int| 0 <= i < s.len() && #[trigger] s[i] == t;
    assert(s.push(x)[i] == t);
}

/// The devices of the events of `es` with several launches, each below `nd`. `None`: one is not.
fn joint_devices(es: &Vec<EventData>, nd: usize, steps: &mut u64) -> (r: Option<Vec<usize>>)
    ensures
        r matches Some(w) ==> {
            &&& forall|i: int| 0 <= i < w@.len() ==> #[trigger] w@[i] < nd
            &&& forall|j: int, dev: int|
                0 <= j < es@.len() && #[trigger] joint_event(es@[j], dev) ==> has(w@, dev)
        },
{
    let mut w: Vec<usize> = Vec::new();
    let mut j: usize = 0;
    while j < es.len()
        invariant
            j <= es@.len(),
            forall|i: int| 0 <= i < w@.len() ==> #[trigger] w@[i] < nd,
            forall|x: int, dev: int|
                0 <= x < j && #[trigger] joint_event(es@[x], dev) ==> has(w@, dev),
        decreases es@.len() - j,
    {
        let ls = &es[j].launches;
        let mut l: usize = 0;
        // An event of one launch gives no device.
        while ls.len() > 1 && l < ls.len()
            invariant
                j < es@.len(),
                *ls == es@[j as int].launches,
                l <= ls@.len(),
                forall|i: int| 0 <= i < w@.len() ==> #[trigger] w@[i] < nd,
                forall|x: int, dev: int|
                    0 <= x < j && #[trigger] joint_event(es@[x], dev) ==> has(w@, dev),
                forall|x: int| 0 <= x < l ==> has(w@, (#[trigger] ls@[x]).device as int),
            decreases ls@.len() - l,
        {
            count(steps, 1);
            if ls[l].device >= nd as u64 {
                return None;
            }
            let ghost old = w@;
            w.push(ls[l].device as usize);
            proof {
                reveal(has);
                assert(w@[old.len() as int] == ls@[l as int].device);
                assert forall|t: int| #[trigger] has(old, t) implies has(w@, t) by {
                    lemma_has_pushed(old, w@.last(), t);
                }
            }
            l += 1;
        }
        j += 1;
    }
    Some(w)
}

/// Two units that write one device clash, so the order's check orders them.
proof fn lemma_in_line(p: PlanData, cs: Seq<ContractData>, a: Seq<Access>)
    requires
        joint_lists(p.units@, cs, a),
        clashes_ordered(p.units@, a),
        forall|u: int|
            0 <= u < p.units@.len() ==> (#[trigger] p.units@[u]).contract.0 < cs.len()
                && events_in_line(cs[p.units@[u].contract.0 as int].events@),
    ensures
        joints_in_line(p, cs),
{
    reveal(joints_in_line);
    reveal(clashes_ordered);
    let us = p.units@;
    assert forall|u: int, v: int, dev: int|
        #![trigger joint_unit(us, cs, u, dev), joint_unit(us, cs, v, dev)]
        0 <= u < v < us.len() && joint_unit(us, cs, u, dev) && joint_unit(
            us,
            cs,
            v,
            dev,
        ) implies ordered(us, u as nat, v as nat) by {
        reveal(unit_ok);
        assert(unit_ok(us, a, v));
        assert(clash(a, u, v, dev));
    }
}

/// **The check of one plan** over `nd` devices.
pub fn check_plan_joints(p: &PlanData, cs: &Vec<ContractData>, nd: usize, steps: &mut u64) -> (r:
    Result<(), JointsRefusal>)
    ensures
        r is Ok ==> joints_in_line(*p, cs@),
{
    let ns = match count_streams(&p.units, p.streams, steps) {
        Some(ns) => ns,
        None => return Err(
            JointsRefusal::Malformed("a unit's stream is not below the plan's stream count"),
        ),
    };
    if !check_waits_earlier(&p.units, steps) {
        return Err(JointsRefusal::Malformed("a unit waits for a later unit"));
    }
    let mut a: Vec<Access> = Vec::new();
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            u <= p.units@.len(),
            a@.len() == u,
            forall|v: int, i: int|
                0 <= v < u && 0 <= i < a@[v].reads@.len() ==> #[trigger] a@[v].reads@[i] < nd,
            forall|v: int, i: int|
                0 <= v < u && 0 <= i < a@[v].writes@.len() ==> #[trigger] a@[v].writes@[i] < nd,
            forall|v: int, dev: int|
                0 <= v < u && #[trigger] joint_unit(p.units@, cs@, v, dev) ==> writes(a@, v, dev),
            forall|v: int|
                0 <= v < u ==> (#[trigger] p.units@[v]).contract.0 < cs@.len() && events_in_line(
                    cs@[p.units@[v].contract.0 as int].events@,
                ),
        decreases p.units@.len() - u,
    {
        let c = p.units[u].contract.0;
        if c >= cs.len() as u64 {
            return Err(JointsRefusal::Malformed(coral_plan_ir::bounds::CAUSE_NO_CONTRACT));
        }
        let es = &cs[c as usize].events;
        match check_events_in_line(es, steps) {
            Ok(()) => {},
            Err((earlier, later)) => return Err(JointsRefusal::Inside { unit: u, earlier, later }),
        }
        let w = match joint_devices(es, nd, steps) {
            Some(w) => w,
            None => return Err(
                JointsRefusal::Malformed(
                    "a launch names a device that the deployment does not have",
                ),
            ),
        };
        let ghost old = a@;
        a.push(Access { reads: Vec::new(), writes: w });
        proof {
            assert forall|v: int, dev: int|
                0 <= v < u + 1 && #[trigger] joint_unit(p.units@, cs@, v, dev) implies writes(
                a@,
                v,
                dev,
            ) by {
                if v < u {
                    assert(writes(old, v, dev));
                    assert(a@[v] == old[v]);
                }
            }
        }
        u += 1;
    }
    let (ok, s, clash) = check_order_steps(&p.units, &a, ns, nd);
    count(steps, s);
    if !ok {
        return Err(JointsRefusal::Units(clash));
    }
    proof {
        lemma_in_line(*p, cs@, a@);
    }
    Ok(())
}

/// Every plan's events of several launches are in its order.
spec fn plans_joints_in_line(d: DeploymentData) -> bool {
    forall|q: int| 0 <= q < d.plans@.len() ==> joints_in_line(#[trigger] d.plans@[q], d.contracts@)
}

/// Event `j` of unit `u`, as the data has it: the core's event is what it denotes.
proof fn lemma_event_data(d: DeploymentData, q: nat, u: int, j: int) -> (e: EventData)
    requires
        plans_joints_in_line(d),
        q < d.plans@.len(),
        plan_event(d.den(), q, u, j),
    ensures
        0 <= u < d.plans@[q as int].units@.len(),
        d.plans@[q as int].units@[u].contract.0 < d.contracts@.len(),
        0 <= j < d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].events@.len(),
        e == d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].events@[j],
        contract_of(d.den(), q, u).events[j] == e.den(),
{
    reveal(joints_in_line);
    reveal(PlanData::den);
    reveal(ContractData::den);
    let p = d.plans@[q as int];
    assert(joints_in_line(p, d.contracts@));
    assert(d.den().plans[q as int] == p.den());
    assert(d.den().plans[q as int].units[u] == p.units@[u].den());
    let c = d.contracts@[p.units@[u].contract.0 as int];
    assert(contract_of(d.den(), q, u) == c.den());
    c.events@[j]
}

/// Two events of several launches each that meet have a launch on one device: only an event of one
/// launch, a copy, touches a device that it does not run on.
proof fn lemma_joints_share(f: ArgFrame, e: EventData, e2: EventData) -> (dev: int)
    requires
        e.launches@.len() > 1,
        e2.launches@.len() > 1,
        events_meet(f, e.den(), e2.den()),
    ensures
        joint_event(e, dev),
        joint_event(e2, dev),
{
    reveal(events_meet);
    reveal(share_card);
    coral_plan_ir::facts::lemma_event_den(e);
    coral_plan_ir::facts::lemma_event_den(e2);
    let x = choose|x: DeviceId|
        (launched_on(e.den(), x) && may_touch(e2.den(), x)) || (launched_on(e2.den(), x)
            && may_touch(e.den(), x));
    assert(launched_on(e.den(), x) && launched_on(e2.den(), x));
    let l = choose|l: int|
        0 <= l < e.den().launches.len() && (#[trigger] e.den().launches[l]).device == x;
    let l2 = choose|l: int|
        0 <= l < e2.den().launches.len() && (#[trigger] e2.den().launches[l]).device == x;
    coral_plan_ir::facts::lemma_launch_den(e.launches@[l]);
    coral_plan_ir::facts::lemma_launch_den(e2.launches@[l2]);
    assert(e.launches@[l].device == x.0 && e2.launches@[l2].device == x.0);
    x.0 as int
}

/// Of two events that meet, the one that the check has first is before the other in the core's
/// order.
proof fn lemma_first_before(d: DeploymentData, q: nat, x: (int, int), y: (int, int))
    requires
        plans_joints_in_line(d),
        q < d.plans@.len(),
        plan_event(d.den(), q, x.0, x.1),
        plan_event(d.den(), q, y.0, y.1),
        x.0 < y.0 || (x.0 == y.0 && x.1 < y.1),
        contract_of(d.den(), q, x.0).events[x.1].launches.len() > 1,
        contract_of(d.den(), q, y.0).events[y.1].launches.len() > 1,
        events_meet(
            d.den().plans[q as int].frame,
            contract_of(d.den(), q, x.0).events[x.1],
            contract_of(d.den(), q, y.0).events[y.1],
        ),
    ensures
        plan_hb(d.den(), q, x.0, x.1, y.0, y.1),
{
    let e = lemma_event_data(d, q, x.0, x.1);
    let e2 = lemma_event_data(d, q, y.0, y.1);
    coral_plan_ir::facts::lemma_event_den(e);
    coral_plan_ir::facts::lemma_event_den(e2);
    let dev = lemma_joints_share(d.den().plans[q as int].frame, e, e2);
    let (p, cs) = (d.plans@[q as int], d.contracts@);
    assert(joints_in_line(p, cs));
    reveal(joints_in_line);
    lemma_plan_hb_data(d, q as int, x.0, x.1, y.0, y.1);
    if x.0 < y.0 {
        assert(joint_unit(p.units@, cs, x.0, dev));
        assert(joint_unit(p.units@, cs, y.0, dev));
    } else {
        reveal(events_in_line);
        reveal(contract_lists_predecessor);
        // A `Vec` has at most `usize::MAX` events, so an event's number is the same as a 64-bit
        // word.
        let c = cs[p.units@[y.0].contract.0 as int];
        vstd::std_specs::vec::axiom_spec_len(&c.events);
        assert(x.1 < c.events@.len() <= usize::MAX);
        assert(x.1 as u64 == x.1);
        assert(e2.preds@.contains(x.1 as u64));
        let k = choose|k: int| 0 <= k < e2.preds@.len() && e2.preds@[k] == x.1 as u64;
        assert(e2.preds@[k] as int == x.1);
    }
}

/// **The check gives the core's `joints_ordered`** for the deployment that the data denotes.
proof fn lemma_joints_ordered(d: DeploymentData)
    requires
        plans_joints_in_line(d),
    ensures
        joints_ordered(d.den()),
{
    reveal(joints_ordered);
    let g = d.den();
    assert forall|q: nat, u: int, j: int, u2: int, j2: int|
        #![trigger plan_event(g, q, u, j), plan_event(g, q, u2, j2)]
        q < g.plans.len() && plan_event(g, q, u, j) && plan_event(g, q, u2, j2) && (u, j) != (
            u2,
            j2,
        ) && contract_of(g, q, u).events[j].launches.len() > 1 && contract_of(
            g,
            q,
            u2,
        ).events[j2].launches.len() > 1 && events_meet(
            g.plans[q as int].frame,
            contract_of(g, q, u).events[j],
            contract_of(g, q, u2).events[j2],
        ) implies plan_hb(g, q, u, j, u2, j2) || plan_hb(g, q, u2, j2, u, j) by {
        if u < u2 || (u == u2 && j < j2) {
            lemma_first_before(d, q, (u, j), (u2, j2));
        } else {
            coral_plan_analysis::meet::lemma_meet_sym(
                g.plans[q as int].frame,
                contract_of(g, q, u).events[j],
                contract_of(g, q, u2).events[j2],
            );
            lemma_first_before(d, q, (u2, j2), (u, j));
        }
    }
}

/// **Rule `Contract`, collectives**: in every plan, any two events of several launches that share a
/// device are ordered.
pub fn check_joints_ordered(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> joints_ordered(d.den()),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|k: int| 0 <= k < q ==> joints_in_line(#[trigger] d.plans@[k], d.contracts@),
        decreases d.plans@.len() - q,
    {
        match check_plan_joints(&d.plans[q], &d.contracts, d.devices.len(), steps) {
            Ok(()) => {},
            Err(why) => return Err(refusal(q, why)),
        }
        q += 1;
    }
    proof {
        lemma_joints_ordered(*d);
    }
    Ok(())
}

/// The refusal of plan `q`, with what it names.
fn refusal(q: usize, why: JointsRefusal) -> Refusal {
    let (cause, unit, values) = match why {
        JointsRefusal::Malformed(cause) => (cause, None, vec![q as i64]),
        JointsRefusal::Units(None) => (CAUSE_JOINTS, None, vec![q as i64]),
        JointsRefusal::Units(Some(k)) => {
            (
                CAUSE_JOINTS,
                Some(UnitIx(k.later as u64)),
                vec![q as i64, k.earlier as i64, k.later as i64, k.tile as i64],
            )
        },
        JointsRefusal::Inside { unit, earlier, later } => {
            (
                CAUSE_JOINTS_INSIDE,
                Some(UnitIx(unit as u64)),
                vec![q as i64, earlier as i64, later as i64],
            )
        },
    };
    let site = Site {
        plan: Some(q as u64),
        unit,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Refusal::Failed { rule: Rule::Contract, cause, site, values }
}

} // verus!
pub use why::JointsRefusal;

/// The enum with fields, apart so the lint exception below covers only Verus's generated accessors.
#[cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented `arrow_*` field accessors to an enum with fields; plain cargo, which has no accessors, still denies a missing variant or field doc"
    )
)]
mod why {
    use coral_plan_analysis::order::Clash;
    use vstd::prelude::*;

    verus! {

/// Why a plan was refused.
pub enum JointsRefusal {
    /// The plan is no plan: this phrase says why.
    Malformed(&'static str),
    /// Two units, if the check found which.
    Units(Option<Clash>),
    /// Two events of one unit.
    Inside {
        /// The unit.
        unit: usize,
        /// The earlier event.
        earlier: usize,
        /// The later event.
        later: usize,
    },
}

} // verus!
}
