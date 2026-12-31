//! **Every ordered pair of a plan that meets is one that the runner orders** (`check_meet_cases`,
//! once a plan at open). Two events meet when one runs on a device that the other touches (a launch
//! there, or the peer of its one copy). A pair of the plan's order (the closure of stream steps and
//! named waits) that meets must be one of three:
//!
//! - both run on one device or host, whose log orders them;
//! - a host unit that is no read of an exit fact, then a GPU copy with that host as its peer (the
//!   copy holds the host's latest `Done`);
//! - a readback, then the host read on its host that reads what it wrote and names it in its waits
//!   (the read holds the readback's `Done`).
//!
//! Anything else is refused by name, for example an upload before a later host unit of its host, or
//! a host read before a later readback to its host. The runner gives neither an order.
use crate::host_units::PlanRead;
use coral_collections::ragged::Ragged;
use coral_plan_ir::data::{DeploymentData, DeviceKindData, EventData, UnitData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{lemma_path_forward, ordered, waits_back};
use coral_plan_analysis::order::unit_clocks;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::order::{clock_ok, clocks_ok, stream, upto};
use vstd::prelude::*;

pub mod readbacks;
pub mod reads;

pub use variants::MeetRefused;

verus! {

/// Event `j` of unit `u` of plan `q`.
// verus-lint: allow(no-new-open-spec): a plan-data term that the order proofs read as stated
pub open spec fn event_at(d: DeploymentData, q: int, u: int, j: int) -> EventData {
    d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@[j]
}

/// The number of events of unit `u` of plan `q`, when its contract is listed.
// verus-lint: allow(no-new-open-spec): a plan-data term that the order proofs read as stated
pub open spec fn events_in(d: DeploymentData, q: int, u: int) -> int {
    d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len() as int
}

/// Event `e` has a launch on device `x`.
pub closed spec fn runs_on(e: EventData, x: u64) -> bool {
    exists|l: int| 0 <= l < e.launches@.len() && #[trigger] e.launches@[l].device == x
}

/// Event `e` may touch device `x`: a launch there, or the peer of its one launch.
// verus-lint: allow(no-new-open-spec): a plan-data term that the order proofs read as stated
pub open spec fn touches(e: EventData, x: u64) -> bool {
    runs_on(e, x) || (e.launches@.len() == 1 && e.launches@[0].peer == Some(x))
}

/// Two events meet: one runs on a device that the other may touch.
pub closed spec fn meet(a: EventData, b: EventData) -> bool {
    exists|x: u64| (#[trigger] runs_on(a, x) && touches(b, x)) || (runs_on(b, x) && touches(a, x))
}

/// Device `h` is a host of the table.
// verus-lint: allow(no-new-open-spec): a plan-data term that the order proofs read as stated
pub open spec fn device_is_host(d: DeploymentData, h: u64) -> bool {
    h < d.devices@.len() && d.devices@[h as int].kind is Host
}

/// Every launch of `e` (there is one) is on host `h`.
pub closed spec fn host_only(d: DeploymentData, e: EventData, h: u64) -> bool {
    &&& e.launches@.len() > 0
    &&& device_is_host(d, h)
    &&& forall|l: int| 0 <= l < e.launches@.len() ==> (#[trigger] e.launches@[l]).device == h
}

/// `e` is one copy launched on a device that is no host, whose peer is host `h`.
// verus-lint: allow(no-new-open-spec): a plan-data term that the order proofs read as stated
pub open spec fn gpu_copy(d: DeploymentData, e: EventData, h: u64) -> bool {
    &&& e.launches@.len() == 1
    &&& !device_is_host(d, e.launches@[0].device)
    &&& e.launches@[0].peer == Some(h)
}

/// Unit `u` is listed as a host read.
pub closed spec fn read_of(xs: Seq<PlanRead>, u: int) -> bool {
    exists|i: int| 0 <= i < xs.len() && #[trigger] xs[i].0 == u
}

/// A unit that `xs` lists is a host read, for readers outside this module.
pub proof fn lemma_read_of(xs: Seq<PlanRead>, u: int, i: int)
    requires
        0 <= i < xs.len(),
        xs[i].0 == u,
    ensures
        read_of(xs, u),
{
}

/// The place of a unit that `xs` lists, for readers outside this module.
pub proof fn lemma_read_of_at(xs: Seq<PlanRead>, u: int) -> (i: int)
    requires
        read_of(xs, u),
    ensures
        0 <= i < xs.len(),
        xs[i].0 == u,
{
    choose|i: int| 0 <= i < xs.len() && #[trigger] xs[i].0 == u
}

/// A buffer that `a` writes is one that `b` reads.
pub closed spec fn writes_read(a: EventData, b: EventData) -> bool {
    exists|i: int, k: int, i2: int, k2: int|
        0 <= i < a.writes@.len() && 0 <= k < a.writes@[i].cells@.len() && 0 <= i2 < b.reads@.len()
            && 0 <= k2 < b.reads@[i2].cells@.len() && #[trigger] a.writes@[i].cells@[k].buffer
            == #[trigger] b.reads@[i2].cells@[k2].buffer
}

/// **What `writes_read` says**, for readers outside this module: the write view and its cell, then
/// the read view and its cell, of one buffer.
pub proof fn lemma_writes_read_at(a: EventData, b: EventData) -> (at: ((int, int), (int, int)))
    requires
        writes_read(a, b),
    ensures
        0 <= at.0.0 < a.writes@.len(),
        0 <= at.0.1 < a.writes@[at.0.0].cells@.len(),
        0 <= at.1.0 < b.reads@.len(),
        0 <= at.1.1 < b.reads@[at.1.0].cells@.len(),
        a.writes@[at.0.0].cells@[at.0.1].buffer == b.reads@[at.1.0].cells@[at.1.1].buffer,
{
    let (i, k, i2, k2) = choose|i: int, k: int, i2: int, k2: int|
        0 <= i < a.writes@.len() && 0 <= k < a.writes@[i].cells@.len() && 0 <= i2 < b.reads@.len()
            && 0 <= k2 < b.reads@[i2].cells@.len() && #[trigger] a.writes@[i].cells@[k].buffer
            == #[trigger] b.reads@[i2].cells@[k2].buffer;
    ((i, k), (i2, k2))
}

/// Unit `w` names unit `u` in its waits.
pub closed spec fn names(units: Seq<UnitData>, w: int, u: int) -> bool {
    exists|i: int| 0 <= i < units[w].waits@.len() && #[trigger] units[w].waits@[i].0 == u
}

/// A unit names earlier units only, in a plan whose units wait only for earlier ones.
pub proof fn lemma_names_back(units: Seq<UnitData>, w: int, u: int)
    requires
        waits_back(units),
        0 <= w < units.len(),
        names(units, w, u),
    ensures
        u < w,
{
    reveal(waits_back);
}

/// The ordered pair (event `a` of unit `u`, event `c` of unit `w`) is one of the three cases the
/// runner orders.
pub closed spec fn meet_case(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    ua: (int, int),
    wc: (int, int),
) -> bool {
    let ea = event_at(d, q, ua.0, ua.1);
    let ec = event_at(d, q, wc.0, wc.1);
    ||| exists|x: u64| #[trigger] runs_on(ea, x) && runs_on(ec, x)
    ||| exists|h: u64| #[trigger] host_only(d, ea, h) && !read_of(xs, ua.0) && gpu_copy(d, ec, h)
    ||| exists|h: u64| #[trigger]
        gpu_copy(d, ea, h) && host_only(d, ec, h) && writes_read(ea, ec) && read_of(xs, wc.0)
            && names(d.plans@[q].units@, wc.0, ua.0)
}

/// **Every pair of plan `q`'s order that meets is one of the three cases.**
pub closed spec fn meet_cases(d: DeploymentData, q: int, xs: Seq<PlanRead>) -> bool {
    forall|u: int, a: int, w: int, c: int|
        #![trigger event_at(d, q, u, a), event_at(d, q, w, c)]
        0 <= u < d.plans@[q].units@.len() && 0 <= w < d.plans@[q].units@.len() && 0 <= a
            < events_in(d, q, u) && 0 <= c < events_in(d, q, w) && ordered(
            d.plans@[q].units@,
            u as nat,
            w as nat,
        ) && meet(event_at(d, q, u, a), event_at(d, q, w, c)) ==> meet_case(
            d,
            q,
            xs,
            (u, a),
            (w, c),
        )
}

/// Event `c` of unit `u` and its declared predecessor `a` run on one common device or host.
pub closed spec fn shares_owner(d: DeploymentData, q: int, u: int, a: int, c: int) -> bool {
    exists|x: u64| #[trigger] runs_on(event_at(d, q, u, a), x) && runs_on(event_at(d, q, u, c), x)
}

/// If event `c` of unit `u` meets its declared predecessor `a`, the two run on one common device or
/// host.
pub closed spec fn predecessor_joined(d: DeploymentData, q: int, u: int, a: int, c: int) -> bool {
    meet(event_at(d, q, u, a), event_at(d, q, u, c)) ==> shares_owner(d, q, u, a, c)
}

/// **Every declared predecessor of an event of plan `q` is an event of its unit and, when the two
/// meet, runs on a device or host that the event runs on.** The runner orders two events of one
/// unit only through the log there (no wait is built from `preds`), and the plan's order (the
/// core's `plan_hb`) asks for none between two events that do not meet.
pub closed spec fn preds_share(d: DeploymentData, q: int) -> bool {
    forall|u: int, c: int, p: int|
        #![trigger event_at(d, q, u, c).preds@[p]]
        0 <= u < d.plans@[q].units@.len() && 0 <= c < events_in(d, q, u) && 0 <= p < event_at(
            d,
            q,
            u,
            c,
        ).preds@.len() ==> {
            let a = event_at(d, q, u, c).preds@[p] as int;
            &&& 0 <= a < events_in(d, q, u)
            &&& predecessor_joined(d, q, u, a, c)
        }
}

/// **`meet_cases` at one ordered pair that meets**, for a reader outside this module.
pub proof fn lemma_meet_cases_at(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    ua: (int, int),
    wc: (int, int),
)
    requires
        meet_cases(d, q, xs),
        0 <= ua.0 < d.plans@[q].units@.len(),
        0 <= wc.0 < d.plans@[q].units@.len(),
        0 <= ua.1 < events_in(d, q, ua.0),
        0 <= wc.1 < events_in(d, q, wc.0),
        ordered(d.plans@[q].units@, ua.0 as nat, wc.0 as nat),
        meet(event_at(d, q, ua.0, ua.1), event_at(d, q, wc.0, wc.1)),
    ensures
        meet_case(d, q, xs, ua, wc),
{
}

/// A launch of `e` at place `l` runs it on that launch's device.
pub proof fn lemma_runs_on_launch(e: EventData, l: int)
    requires
        0 <= l < e.launches@.len(),
    ensures
        runs_on(e, e.launches@[l].device),
{
}

/// The launch of `e` on `x`, when `e` runs on `x`.
pub proof fn lemma_launch_of(e: EventData, x: u64) -> (l: int)
    requires
        runs_on(e, x),
    ensures
        0 <= l < e.launches@.len() && e.launches@[l].device == x,
{
    choose|l: int| 0 <= l < e.launches@.len() && #[trigger] e.launches@[l].device == x
}

/// An event whose launches are all on host `h` has a first launch there.
pub proof fn lemma_host_only_first(d: DeploymentData, e: EventData, h: u64)
    requires
        host_only(d, e, h),
    ensures
        e.launches@.len() > 0 && e.launches@[0].device == h && device_is_host(d, h),
{
}

/// Each launch of an event whose launches are all on host `h` is on `h`.
pub proof fn lemma_host_only_all(d: DeploymentData, e: EventData, h: u64, l: int)
    requires
        host_only(d, e, h),
        0 <= l < e.launches@.len(),
    ensures
        e.launches@[l].device == h,
{
}

/// Two events meet when one runs on a device that the other touches.
pub proof fn lemma_meet_intro(a: EventData, b: EventData, x: u64)
    requires
        (runs_on(a, x) && touches(b, x)) || (runs_on(b, x) && touches(a, x)),
    ensures
        meet(a, b),
{
}

/// **The three cases of `meet_case`**, for a reader outside this module.
pub proof fn lemma_meet_case_kinds(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    ua: (int, int),
    wc: (int, int),
)
    requires
        meet_case(d, q, xs, ua, wc),
    ensures
        ({
            let ea = event_at(d, q, ua.0, ua.1);
            let ec = event_at(d, q, wc.0, wc.1);
            ||| exists|x: u64| #[trigger] runs_on(ea, x) && runs_on(ec, x)
            ||| exists|h: u64| #[trigger]
                host_only(d, ea, h) && !read_of(xs, ua.0) && gpu_copy(d, ec, h)
            ||| exists|h: u64| #[trigger]
                gpu_copy(d, ea, h) && host_only(d, ec, h) && writes_read(ea, ec) && read_of(
                    xs,
                    wc.0,
                ) && names(d.plans@[q].units@, wc.0, ua.0)
        }),
{
}

/// **`preds_share` at one declared predecessor that its event meets**, for a reader outside this
/// module.
pub proof fn lemma_preds_share_at(d: DeploymentData, q: int, u: int, c: int, p: int)
    requires
        preds_share(d, q),
        0 <= u < d.plans@[q].units@.len(),
        0 <= c < events_in(d, q, u),
        0 <= p < event_at(d, q, u, c).preds@.len(),
        meet(event_at(d, q, u, event_at(d, q, u, c).preds@[p] as int), event_at(d, q, u, c)),
    ensures
        0 <= event_at(d, q, u, c).preds@[p] < events_in(d, q, u),
        exists|x: u64| #[trigger]
            runs_on(event_at(d, q, u, event_at(d, q, u, c).preds@[p] as int), x) && runs_on(
                event_at(d, q, u, c),
                x,
            ),
{
    assert(predecessor_joined(d, q, u, event_at(d, q, u, c).preds@[p] as int, c));
}

/// One of the three cases with its device gives `meet_case`.
proof fn lemma_meet_case(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    ua: (int, int),
    wc: (int, int),
    kx: (u8, u64),
)
    requires
        ({
            let ea = event_at(d, q, ua.0, ua.1);
            let ec = event_at(d, q, wc.0, wc.1);
            let x = kx.1;
            (kx.0 == 1 && runs_on(ea, x) && runs_on(ec, x)) || (kx.0 == 2 && host_only(d, ea, x)
                && !read_of(xs, ua.0) && gpu_copy(d, ec, x)) || (kx.0 == 3 && gpu_copy(d, ea, x)
                && host_only(d, ec, x) && writes_read(ea, ec) && read_of(xs, wc.0) && names(
                d.plans@[q].units@,
                wc.0,
                ua.0,
            ))
        }),
    ensures
        meet_case(d, q, xs, ua, wc),
{
    let ea = event_at(d, q, ua.0, ua.1);
    let ec = event_at(d, q, wc.0, wc.1);
    let x = kx.1;
    if kx.0 == 1 {
        assert(runs_on(ea, x) && runs_on(ec, x));
    } else if kx.0 == 2 {
        assert(host_only(d, ea, x) && !read_of(xs, ua.0) && gpu_copy(d, ec, x));
    } else {
        assert(gpu_copy(d, ea, x) && host_only(d, ec, x) && writes_read(ea, ec) && read_of(xs, wc.0)
            && names(d.plans@[q].units@, wc.0, ua.0));
    }
}

/// A launch of `e` on `x`, at one of its places.
proof fn lemma_runs_on_at(e: EventData, x: u64)
    ensures
        runs_on(e, x) ==> exists|l: int|
            0 <= l < e.launches@.len() && #[trigger] e.launches@[l].device == x,
{
}

/// In a plan whose units wait only for earlier ones, order goes forward.
proof fn lemma_ordered_forward(us: Seq<UnitData>, u: nat, w: nat)
    requires
        waits_back(us),
        ordered(us, u, w),
    ensures
        u < w,
{
    reveal(ordered);
    let k = choose|k: nat| #[trigger] coral_plan_ir::data::path(us, u, w, k);
    lemma_path_forward(us, u, w, k);
}

fn check_device_is_host(d: &DeploymentData, h: u64) -> (r: bool)
    ensures
        r == device_is_host(*d, h),
{
    h < d.devices.len() as u64 && matches!(d.devices[h as usize].kind, DeviceKindData::Host)
}

fn check_event_runs_on(e: &EventData, x: u64) -> (r: bool)
    ensures
        r == runs_on(*e, x),
{
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
            forall|l2: int| 0 <= l2 < l ==> (#[trigger] e.launches@[l2]).device != x,
        decreases e.launches@.len() - l,
    {
        if e.launches[l].device == x {
            return true;
        }
        l += 1;
    }
    false
}

fn check_event_touches_device(e: &EventData, x: u64) -> (r: bool)
    ensures
        r == touches(*e, x),
{
    check_event_runs_on(e, x) || (e.launches.len() == 1 && e.launches[0].peer == Some(x))
}

/// Whether the two events meet.
fn check_meet(a: &EventData, b: &EventData) -> (r: bool)
    ensures
        r == meet(*a, *b),
{
    let mut l: usize = 0;
    while l < a.launches.len()
        invariant
            l <= a.launches@.len(),
            forall|l2: int| 0 <= l2 < l ==> !touches(*b, #[trigger] a.launches@[l2].device),
        decreases a.launches@.len() - l,
    {
        if check_event_touches_device(b, a.launches[l].device) {
            proof {
                assert(runs_on(*a, a.launches@[l as int].device));
            }
            return true;
        }
        l += 1;
    }
    let mut k: usize = 0;
    while k < b.launches.len()
        invariant
            k <= b.launches@.len(),
            forall|l2: int|
                0 <= l2 < a.launches@.len() ==> !touches(*b, #[trigger] a.launches@[l2].device),
            forall|k2: int| 0 <= k2 < k ==> !touches(*a, #[trigger] b.launches@[k2].device),
        decreases b.launches@.len() - k,
    {
        if check_event_touches_device(a, b.launches[k].device) {
            proof {
                assert(runs_on(*b, b.launches@[k as int].device));
            }
            return true;
        }
        k += 1;
    }
    proof {
        assert forall|x: u64|
            !((#[trigger] runs_on(*a, x) && touches(*b, x)) || (runs_on(*b, x) && touches(
                *a,
                x,
            ))) by {
            lemma_runs_on_at(*a, x);
            lemma_runs_on_at(*b, x);
        }
    }
    false
}

/// The host that every launch of `e` is on, if there is one such host.
fn find_only_host(d: &DeploymentData, e: &EventData) -> (r: Option<u64>)
    ensures
        r matches Some(h) ==> host_only(*d, *e, h),
{
    if e.launches.is_empty() {
        return None;
    }
    let h = e.launches[0].device;
    if !check_device_is_host(d, h) {
        return None;
    }
    let mut l: usize = 1;
    while l < e.launches.len()
        invariant
            1 <= l <= e.launches@.len(),
            h == e.launches@[0].device,
            forall|l2: int| 0 <= l2 < l ==> (#[trigger] e.launches@[l2]).device == h,
        decreases e.launches@.len() - l,
    {
        if e.launches[l].device != h {
            return None;
        }
        l += 1;
    }
    Some(h)
}

/// The host that `e`, one copy launched off the hosts, peers.
fn find_gpu_copy_peer(d: &DeploymentData, e: &EventData) -> (r: Option<u64>)
    ensures
        r matches Some(h) ==> gpu_copy(*d, *e, h),
{
    if e.launches.len() != 1 || check_device_is_host(d, e.launches[0].device) {
        return None;
    }
    e.launches[0].peer
}

fn check_writes_read(a: &EventData, b: &EventData) -> (r: bool)
    ensures
        r ==> writes_read(*a, *b),
{
    let mut i: usize = 0;
    while i < a.writes.len()
        invariant
            i <= a.writes@.len(),
        decreases a.writes@.len() - i,
    {
        let mut k: usize = 0;
        while k < a.writes[i].cells.len()
            invariant
                i < a.writes@.len(),
                k <= a.writes@[i as int].cells@.len(),
            decreases a.writes@[i as int].cells@.len() - k,
        {
            let x = a.writes[i].cells[k].buffer.0;
            let mut i2: usize = 0;
            while i2 < b.reads.len()
                invariant
                    i < a.writes@.len(),
                    k < a.writes@[i as int].cells@.len(),
                    x == a.writes@[i as int].cells@[k as int].buffer.0,
                    i2 <= b.reads@.len(),
                decreases b.reads@.len() - i2,
            {
                let mut k2: usize = 0;
                while k2 < b.reads[i2].cells.len()
                    invariant
                        i < a.writes@.len(),
                        k < a.writes@[i as int].cells@.len(),
                        x == a.writes@[i as int].cells@[k as int].buffer.0,
                        i2 < b.reads@.len(),
                        k2 <= b.reads@[i2 as int].cells@.len(),
                    decreases b.reads@[i2 as int].cells@.len() - k2,
                {
                    if b.reads[i2].cells[k2].buffer.0 == x {
                        proof {
                            assert(a.writes@[i as int].cells@[k as int].buffer
                                == b.reads@[i2 as int].cells@[k2 as int].buffer);
                        }
                        return true;
                    }
                    k2 += 1;
                }
                i2 += 1;
            }
            k += 1;
        }
        i += 1;
    }
    false
}

fn check_unit_is_host_read(xs: &[PlanRead], u: usize) -> (r: bool)
    ensures
        r == read_of(xs@, u as int),
{
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
            forall|i2: int| 0 <= i2 < i ==> (#[trigger] xs@[i2]).0 != u,
        decreases xs@.len() - i,
    {
        if xs[i].0 == u {
            return true;
        }
        i += 1;
    }
    false
}

fn check_unit_waits_for(units: &[UnitData], w: usize, u: usize) -> (r: bool)
    requires
        w < units@.len(),
    ensures
        r ==> names(units@, w as int, u as int),
{
    let ws = &units[w].waits;
    let mut i: usize = 0;
    while i < ws.len()
        invariant
            i <= ws@.len(),
            *ws == units@[w as int].waits,
        decreases ws@.len() - i,
    {
        if ws[i].0 == u as u64 {
            proof {
                assert(units@[w as int].waits@[i as int].0 == u);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// Which of the three cases the ordered pair (event `ea` of unit `u`, event `ec` of unit `w`) is,
/// with its device: 1, both run on it; 2, a host unit there and a GPU copy peering it; 3, a
/// readback peering it and the host read there that names it.
fn find_meet_case(
    d: &DeploymentData,
    units: &[UnitData],
    xs: &[PlanRead],
    u: usize,
    ea: &EventData,
    w: usize,
    ec: &EventData,
) -> (r: Option<(u8, u64)>)
    requires
        w < units@.len(),
    ensures
        r matches Some((k, x)) ==> (k == 1 && runs_on(*ea, x) && runs_on(*ec, x)) || (k == 2
            && host_only(*d, *ea, x) && !read_of(xs@, u as int) && gpu_copy(*d, *ec, x)) || (k == 3
            && gpu_copy(*d, *ea, x) && host_only(*d, *ec, x) && writes_read(*ea, *ec) && read_of(
            xs@,
            w as int,
        ) && names(units@, w as int, u as int)),
{
    let mut l: usize = 0;
    while l < ea.launches.len()
        invariant
            l <= ea.launches@.len(),
        decreases ea.launches@.len() - l,
    {
        let x = ea.launches[l].device;
        if check_event_runs_on(ec, x) {
            proof {
                assert(runs_on(*ea, ea.launches@[l as int].device));
            }
            return Some((1, x));
        }
        l += 1;
    }
    if let Some(h) = find_only_host(d, ea) {
        if !check_unit_is_host_read(xs, u) {
            if let Some(h2) = find_gpu_copy_peer(d, ec) {
                if h2 == h {
                    return Some((2, h));
                }
            }
        }
    }
    if let Some(h) = find_gpu_copy_peer(d, ea) {
        if let Some(h2) = find_only_host(d, ec) {
            if h2 == h && check_writes_read(ea, ec) && check_unit_is_host_read(xs, w)
                && check_unit_waits_for(units, w, u) {
                return Some((3, h));
            }
        }
    }
    None
}

/// Event `e` is no copy with a peer: it touches the devices and hosts that it runs on and no other.
spec fn alone(e: EventData) -> bool {
    e.launches@.len() != 1 || e.launches@[0].peer is None
}

/// No event of unit `u` has a peer.
#[verifier::opaque]
spec fn unit_alone(d: DeploymentData, q: int, u: int) -> bool {
    forall|a: int| 0 <= a < events_in(d, q, u) ==> alone(#[trigger] event_at(d, q, u, a))
}

/// Every event of unit `u` that an event of the later unit `w` meets is one of the three cases with
/// it.
#[verifier::opaque]
spec fn units_meet(d: DeploymentData, q: int, xs: Seq<PlanRead>, u: int, w: int) -> bool {
    forall|a: int, c: int|
        #![trigger event_at(d, q, u, a), event_at(d, q, w, c)]
        0 <= a < events_in(d, q, u) && 0 <= c < events_in(d, q, w) && ordered(
            d.plans@[q].units@,
            u as nat,
            w as nat,
        ) && meet(event_at(d, q, u, a), event_at(d, q, w, c)) ==> meet_case(
            d,
            q,
            xs,
            (u, a),
            (w, c),
        )
}

/// **Two units without a peer need no look at their events**: where two events touch only what they
/// run on, those that meet run on one device or host, whose log orders them.
proof fn lemma_alone_meet(d: DeploymentData, q: int, xs: Seq<PlanRead>, u: int, w: int)
    requires
        unit_alone(d, q, u),
        unit_alone(d, q, w),
    ensures
        units_meet(d, q, xs, u, w),
{
    reveal(unit_alone);
    reveal(units_meet);
    assert forall|a: int, c: int|
        #![trigger event_at(d, q, u, a), event_at(d, q, w, c)]
        0 <= a < events_in(d, q, u) && 0 <= c < events_in(d, q, w) && meet(
            event_at(d, q, u, a),
            event_at(d, q, w, c),
        ) implies meet_case(d, q, xs, (u, a), (w, c)) by {
        let (ea, ec) = (event_at(d, q, u, a), event_at(d, q, w, c));
        assert(alone(ea) && alone(ec));
        let x = choose|x: u64|
            (#[trigger] runs_on(ea, x) && touches(ec, x)) || (runs_on(ec, x) && touches(ea, x));
        lemma_meet_case(d, q, xs, (u, a), (w, c), (1, x));
    }
}

/// `unit_alone`, decided for a unit whose contract is listed.
fn unit_alone_x(d: &DeploymentData, q: usize, u: usize) -> (r: bool)
    requires
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
        d.plans@[q as int].units@[u as int].contract.0 < d.contracts@.len(),
        d.contracts@.len() <= usize::MAX,
    ensures
        r ==> unit_alone(*d, q as int, u as int),
{
    let es = &d.contracts[d.plans[q].units[u].contract.0 as usize].events;
    let mut a: usize = 0;
    while a < es.len()
        invariant
            *es == d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int].events,
            a <= es@.len(),
            forall|a2: int| 0 <= a2 < a ==> alone(#[trigger] event_at(*d, q as int, u as int, a2)),
        decreases es@.len() - a,
    {
        let e = &es[a];
        assert(*e == event_at(*d, q as int, u as int, a as int));
        if e.launches.len() == 1 && e.launches[0].peer.is_some() {
            return false;
        }
        a += 1;
    }
    proof {
        reveal(unit_alone);
    }
    true
}

/// `units_meet`, decided for one pair, or the first two events of it that the runner does not
/// order.
fn check_units_meet(
    d: &DeploymentData,
    q: usize,
    host_reads: &[PlanRead],
    u: usize,
    w: usize,
) -> (r: Result<(), MeetRefused>)
    requires
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
        w < d.plans@[q as int].units@.len(),
        d.plans@[q as int].units@[u as int].contract.0 < d.contracts@.len(),
        d.plans@[q as int].units@[w as int].contract.0 < d.contracts@.len(),
        d.contracts@.len() <= usize::MAX,
    ensures
        r is Ok ==> units_meet(*d, q as int, host_reads@, u as int, w as int),
{
    let us = &d.plans[q].units;
    let ea_list = &d.contracts[us[u].contract.0 as usize].events;
    let ec_list = &d.contracts[us[w].contract.0 as usize].events;
    let mut c: usize = 0;
    while c < ec_list.len()
        invariant
            *us == d.plans@[q as int].units,
            u < us@.len() && w < us@.len(),
            *ec_list == d.contracts@[us@[w as int].contract.0 as int].events,
            *ea_list == d.contracts@[us@[u as int].contract.0 as int].events,
            c <= ec_list@.len(),
            forall|a: int, c2: int|
                #![trigger event_at(*d, q as int, u as int, a), event_at(*d, q as int, w as int, c2)]
                0 <= a < events_in(*d, q as int, u as int) && 0 <= c2 < c && meet(
                    event_at(*d, q as int, u as int, a),
                    event_at(*d, q as int, w as int, c2),
                ) ==> meet_case(*d, q as int, host_reads@, (u as int, a), (w as int, c2)),
        decreases ec_list@.len() - c,
    {
        let ec = &ec_list[c];
        let mut a: usize = 0;
        while a < ea_list.len()
            invariant
                *us == d.plans@[q as int].units,
                u < us@.len() && w < us@.len(),
                *ec_list == d.contracts@[us@[w as int].contract.0 as int].events,
                *ea_list == d.contracts@[us@[u as int].contract.0 as int].events,
                c < ec_list@.len(),
                *ec == ec_list@[c as int],
                a <= ea_list@.len(),
                forall|a2: int, c2: int|
                    #![trigger event_at(*d, q as int, u as int, a2), event_at(*d, q as int, w as int, c2)]
                    0 <= a2 < events_in(*d, q as int, u as int) && 0 <= c2 < c && meet(
                        event_at(*d, q as int, u as int, a2),
                        event_at(*d, q as int, w as int, c2),
                    ) ==> meet_case(*d, q as int, host_reads@, (u as int, a2), (w as int, c2)),
                forall|a2: int|
                    #![trigger event_at(*d, q as int, u as int, a2)]
                    0 <= a2 < a && meet(
                        event_at(*d, q as int, u as int, a2),
                        event_at(*d, q as int, w as int, c as int),
                    ) ==> meet_case(
                        *d,
                        q as int,
                        host_reads@,
                        (u as int, a2),
                        (w as int, c as int),
                    ),
            decreases ea_list@.len() - a,
        {
            let ea = &ea_list[a];
            proof {
                assert(*ea == event_at(*d, q as int, u as int, a as int));
                assert(*ec == event_at(*d, q as int, w as int, c as int));
            }
            if check_meet(ea, ec) {
                match find_meet_case(d, us.as_slice(), host_reads, u, ea, w, ec) {
                    Some((k, x)) => {
                        proof {
                            lemma_meet_case(
                                *d,
                                q as int,
                                host_reads@,
                                (u as int, a as int),
                                (w as int, c as int),
                                (k, x),
                            );
                        }
                    },
                    None => {
                        return Err(
                            MeetRefused::Unordered { unit: u, local: a, later: w, later_local: c },
                        );
                    },
                }
            }
            a += 1;
        }
        c += 1;
    }
    proof {
        reveal(units_meet);
    }
    Ok(())
}

/// What the clocks say of one pair: unit `u` comes before unit `w` only if its number is below the
/// clock of its stream.
proof fn lemma_clock_says(us: Seq<UnitData>, ns: nat, cs: Ragged<usize>, u: nat, w: nat)
    requires
        clocks_ok(us, ns, cs),
        u < us.len() && w < us.len() && w < cs@.len(),
        stream(us, u) < ns,
    ensures
        cs@[w as int].len() == ns,
        ordered(us, u, w) ==> u < cs@[w as int][stream(us, u)],
{
    reveal(clocks_ok);
    reveal(clock_ok);
    assert(upto(us, u, w) <==> u < cs@[w as int][stream(us, u)]);
}

/// Nothing is asked of units `u` and `w` when `u` does not come before `w` in the plan's order.
proof fn lemma_not_before(d: DeploymentData, q: int, xs: Seq<PlanRead>, u: int, w: int)
    requires
        !ordered(d.plans@[q].units@, u as nat, w as nat),
    ensures
        units_meet(d, q, xs, u, w),
{
    reveal(units_meet);
}

/// The unit that a later unit is checked against in turn `i`: with `own` (the later unit has no
/// peer) one of those with a peer, otherwise each earlier unit.
spec fn looked_at(own: bool, peered: Seq<usize>, i: int) -> int {
    if own {
        peered[i] as int
    } else {
        i
    }
}

/// **Unit `w` is checked against every unit** once it was checked against those that matter: the
/// earlier ones with a peer where `w` has none itself, otherwise all earlier ones.
proof fn lemma_held_against(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    at: (bool, Seq<usize>),
    w: int,
)
    requires
        waits_back(d.plans@[q].units@),
        0 <= w < d.plans@[q].units@.len() <= usize::MAX,
        at.0 ==> unit_alone(d, q, w),
        forall|u: int| 0 <= u < w ==> unit_alone(d, q, u) || #[trigger] at.1.contains(u as usize),
        forall|i: int|
            0 <= i < (if at.0 {
                at.1.len() as int
            } else {
                w
            }) ==> units_meet(d, q, xs, #[trigger] looked_at(at.0, at.1, i), w),
    ensures
        forall|u: int| 0 <= u < d.plans@[q].units@.len() ==> #[trigger] units_meet(d, q, xs, u, w),
{
    let us = d.plans@[q].units@;
    assert forall|u: int| 0 <= u < us.len() implies #[trigger] units_meet(d, q, xs, u, w) by {
        if u >= w {
            if ordered(us, u as nat, w as nat) {
                lemma_ordered_forward(us, u as nat, w as nat);
            }
            lemma_not_before(d, q, xs, u, w);
        } else if at.0 && !at.1.contains(u as usize) {
            lemma_alone_meet(d, q, xs, u, w);
        } else if at.0 {
            assert(looked_at(at.0, at.1, at.1.index_of(u as usize)) == u);
        } else {
            assert(looked_at(at.0, at.1, u) == u);
        }
    }
}

/// `now` lists the units with a peer up to and including unit `w`: it is `at.1`, the list before
/// `w`, with `w` added unless `w` has no peer (`at.0`).
proof fn lemma_still_listed(
    d: DeploymentData,
    q: int,
    at: (bool, Seq<usize>),
    now: Seq<usize>,
    w: int,
)
    requires
        0 <= w <= usize::MAX,
        at.0 ==> unit_alone(d, q, w),
        now == (if at.0 {
            at.1
        } else {
            at.1.push(w as usize)
        }),
        forall|u: int| 0 <= u < w ==> unit_alone(d, q, u) || #[trigger] at.1.contains(u as usize),
    ensures
        forall|u: int|
            0 <= u < w + 1 ==> unit_alone(d, q, u) || #[trigger] now.contains(u as usize),
{
    assert forall|u: int| 0 <= u < w + 1 implies unit_alone(d, q, u) || #[trigger] now.contains(
        u as usize,
    ) by {
        if u < w && at.1.contains(u as usize) {
            assert(now[at.1.index_of(u as usize)] == u as usize);
        } else if u == w && !at.0 {
            assert(now[at.1.len() as int] == w as usize);
        }
    }
}

/// `units_meet` of every pair gives `meet_cases`.
proof fn lemma_every_pair(d: DeploymentData, q: int, xs: Seq<PlanRead>)
    requires
        forall|u: int, w: int|
            0 <= u < d.plans@[q].units@.len() && 0 <= w < d.plans@[q].units@.len()
                ==> #[trigger] units_meet(d, q, xs, u, w),
    ensures
        meet_cases(d, q, xs),
{
    assert forall|u: int, a: int, w: int, c: int|
        #![trigger event_at(d, q, u, a), event_at(d, q, w, c)]
        0 <= u < d.plans@[q].units@.len() && 0 <= w < d.plans@[q].units@.len() && 0 <= a
            < events_in(d, q, u) && 0 <= c < events_in(d, q, w) && ordered(
            d.plans@[q].units@,
            u as nat,
            w as nat,
        ) && meet(event_at(d, q, u, a), event_at(d, q, w, c)) implies meet_case(
        d,
        q,
        xs,
        (u, a),
        (w, c),
    ) by {
        assert(units_meet(d, q, xs, u, w));
        reveal(units_meet);
    }
}

/// **Plan `q`'s ordered pairs that meet are all one of the three cases**, or the first that is not,
/// by name. `host_reads` lists the host reads, as for `events_of`.
pub fn check_meet_cases(d: &DeploymentData, q: usize, host_reads: &[PlanRead]) -> (r: Result<
    (),
    MeetRefused,
>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> meet_cases(*d, q as int, host_reads@),
{
    let plan = &d.plans[q];
    let us = &plan.units;
    let n = us.len();
    let ns = plan.streams;
    // The units wait only for earlier ones, name streams below the count and listed contracts.
    let mut v: usize = 0;
    while v < n
        invariant
            *us == d.plans@[q as int].units,
            n == us@.len(),
            v <= n,
            forall|v2: int, i: int|
                0 <= v2 < v && 0 <= i < us@[v2].waits@.len() ==> #[trigger] us@[v2].waits@[i].0
                    < v2,
            forall|u: nat| u < v ==> #[trigger] stream(us@, u) < ns,
            forall|u: int| 0 <= u < v ==> (#[trigger] us@[u]).contract.0 < d.contracts@.len(),
        decreases n - v,
    {
        if us[v].stream.0 >= ns || us[v].contract.0 >= d.contracts.len() as u64 {
            return Err(MeetRefused::Malformed);
        }
        let ws = &us[v].waits;
        let mut i: usize = 0;
        while i < ws.len()
            invariant
                *us == d.plans@[q as int].units,
                n == us@.len(),
                v < n,
                *ws == us@[v as int].waits,
                i <= ws@.len(),
                forall|i2: int| 0 <= i2 < i ==> (#[trigger] us@[v as int].waits@[i2]).0 < v,
            decreases ws@.len() - i,
        {
            if ws[i].0 >= v as u64 {
                return Err(MeetRefused::Malformed);
            }
            i += 1;
        }
        v += 1;
    }
    if ns > usize::MAX as u64 {
        return Err(MeetRefused::Malformed);
    }
    let ns = ns as usize;
    proof {
        reveal(waits_back);
    }
    let mut steps: u64 = 0;
    let cs: Ragged<usize> = unit_clocks(us, ns, &mut steps);
    // The units with a copy that has a peer, in the plan's order: a pair without one of them needs
    // no look (`lemma_alone_meet`). In a plan of a thousand units they are few.
    let mut peered: Vec<usize> = Vec::new();
    let _nc = d.contracts.len();
    let mut w: usize = 0;
    while w < n
        invariant
            *us == d.plans@[q as int].units,
            q < d.plans@.len(),
            n == us@.len(),
            w <= n,
            cs@.len() == n,
            waits_back(us@),
            clocks_ok(us@, ns as nat, cs),
            forall|u2: nat| u2 < us@.len() ==> #[trigger] stream(us@, u2) < ns,
            d.contracts@.len() <= usize::MAX,
            forall|u: int| 0 <= u < n ==> (#[trigger] us@[u]).contract.0 < d.contracts@.len(),
            forall|i: int| 0 <= i < peered@.len() ==> #[trigger] peered@[i] < w,
            forall|u: int|
                0 <= u < w ==> unit_alone(*d, q as int, u) || #[trigger] peered@.contains(
                    u as usize,
                ),
            forall|u: int, w2: int|
                0 <= u < n && 0 <= w2 < w ==> #[trigger] units_meet(
                    *d,
                    q as int,
                    host_reads@,
                    u,
                    w2,
                ),
        decreases n - w,
    {
        let _nc = d.contracts.len();
        assert(us@[w as int].contract.0 < d.contracts@.len());
        let own = unit_alone_x(d, q, w);
        let some = if own {
            peered.len()
        } else {
            w
        };
        let mut i: usize = 0;
        while i < some
            invariant
                *us == d.plans@[q as int].units,
                q < d.plans@.len(),
                n == us@.len(),
                w < n,
                cs@.len() == n,
                clocks_ok(us@, ns as nat, cs),
                forall|u2: nat| u2 < us@.len() ==> #[trigger] stream(us@, u2) < ns,
                d.contracts@.len() <= usize::MAX,
                forall|u: int| 0 <= u < n ==> (#[trigger] us@[u]).contract.0 < d.contracts@.len(),
                forall|i2: int| 0 <= i2 < peered@.len() ==> #[trigger] peered@[i2] < w,
                i <= some && some == (if own {
                    peered@.len()
                } else {
                    w as nat
                }),
                forall|i2: int|
                    0 <= i2 < i ==> units_meet(
                        *d,
                        q as int,
                        host_reads@,
                        #[trigger] looked_at(own, peered@, i2),
                        w as int,
                    ),
            decreases some - i,
        {
            let u = if own {
                peered[i]
            } else {
                i
            };
            proof {
                assert(stream(us@, u as nat) < ns);
                assert(us@[u as int].contract.0 < d.contracts@.len() && us@[w as int].contract.0
                    < d.contracts@.len());
                lemma_clock_says(us@, ns as nat, cs, u as nat, w as nat);
            }
            if u < cs.row(w)[us[u].stream.0 as usize] {
                check_units_meet(d, q, host_reads, u, w)?;
            } else {
                proof {
                    lemma_not_before(*d, q as int, host_reads@, u as int, w as int);
                }
            }
            assert(looked_at(own, peered@, i as int) == u);
            i += 1;
        }
        proof {
            lemma_held_against(*d, q as int, host_reads@, (own, peered@), w as int);
        }
        let ghost had = peered@;
        if !own {
            peered.push(w);
        }
        proof {
            lemma_still_listed(*d, q as int, (own, had), peered@, w as int);
        }
        w += 1;
    }
    proof {
        lemma_every_pair(*d, q as int, host_reads@);
    }
    Ok(())
}

/// Whether events `a` and `c` run on one common device or host.
fn shares_owner_x(ea: &EventData, ec: &EventData) -> (r: bool)
    ensures
        r ==> exists|x: u64| #[trigger] runs_on(*ea, x) && runs_on(*ec, x),
{
    let mut l: usize = 0;
    while l < ec.launches.len()
        invariant
            l <= ec.launches@.len(),
        decreases ec.launches@.len() - l,
    {
        let x = ec.launches[l].device;
        if check_event_runs_on(ea, x) {
            proof {
                assert(runs_on(*ec, x));
            }
            return true;
        }
        l += 1;
    }
    false
}

/// **Every declared predecessor in plan `q` that its event meets runs on a device or host that the
/// event runs on**; otherwise the first that does not, by name.
pub fn check_preds_share(d: &DeploymentData, q: usize) -> (r: Result<(), MeetRefused>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> preds_share(*d, q as int),
{
    let us = &d.plans[q].units;
    let mut u: usize = 0;
    while u < us.len()
        invariant
            *us == d.plans@[q as int].units,
            u <= us@.len(),
            forall|u2: int, c: int, p: int|
                #![trigger event_at(*d, q as int, u2, c).preds@[p]]
                0 <= u2 < u && 0 <= c < events_in(*d, q as int, u2) && 0 <= p < event_at(
                    *d,
                    q as int,
                    u2,
                    c,
                ).preds@.len() ==> {
                    let a = event_at(*d, q as int, u2, c).preds@[p] as int;
                    0 <= a < events_in(*d, q as int, u2) && predecessor_joined(
                        *d,
                        q as int,
                        u2,
                        a,
                        c,
                    )
                },
        decreases us@.len() - u,
    {
        if us[u].contract.0 >= d.contracts.len() as u64 {
            return Err(MeetRefused::Malformed);
        }
        let es = &d.contracts[us[u].contract.0 as usize].events;
        proof {
            assert(*es == d.contracts@[us@[u as int].contract.0 as int].events);
        }
        let mut c: usize = 0;
        while c < es.len()
            invariant
                *us == d.plans@[q as int].units,
                u < us@.len(),
                *es == d.contracts@[us@[u as int].contract.0 as int].events,
                c <= es@.len(),
                forall|u2: int, c2: int, p: int|
                    #![trigger event_at(*d, q as int, u2, c2).preds@[p]]
                    0 <= u2 < u && 0 <= c2 < events_in(*d, q as int, u2) && 0 <= p < event_at(
                        *d,
                        q as int,
                        u2,
                        c2,
                    ).preds@.len() ==> {
                        let a = event_at(*d, q as int, u2, c2).preds@[p] as int;
                        0 <= a < events_in(*d, q as int, u2) && predecessor_joined(
                            *d,
                            q as int,
                            u2,
                            a,
                            c2,
                        )
                    },
                forall|c2: int, p: int|
                    #![trigger event_at(*d, q as int, u as int, c2).preds@[p]]
                    0 <= c2 < c && 0 <= p < event_at(*d, q as int, u as int, c2).preds@.len() ==> {
                        let a = event_at(*d, q as int, u as int, c2).preds@[p] as int;
                        0 <= a < events_in(*d, q as int, u as int) && predecessor_joined(
                            *d,
                            q as int,
                            u as int,
                            a,
                            c2,
                        )
                    },
            decreases es@.len() - c,
        {
            let ec = &es[c];
            proof {
                assert(*ec == event_at(*d, q as int, u as int, c as int));
            }
            let mut p: usize = 0;
            while p < ec.preds.len()
                invariant
                    *us == d.plans@[q as int].units,
                    u < us@.len(),
                    *es == d.contracts@[us@[u as int].contract.0 as int].events,
                    c < es@.len(),
                    *ec == event_at(*d, q as int, u as int, c as int),
                    p <= ec.preds@.len(),
                    forall|p2: int|
                        #![trigger event_at(*d, q as int, u as int, c as int).preds@[p2]]
                        0 <= p2 < p ==> {
                            let a = event_at(*d, q as int, u as int, c as int).preds@[p2] as int;
                            0 <= a < events_in(*d, q as int, u as int) && predecessor_joined(
                                *d,
                                q as int,
                                u as int,
                                a,
                                c as int,
                            )
                        },
                decreases ec.preds@.len() - p,
            {
                let a = ec.preds[p];
                if a >= es.len() as u64 {
                    return Err(MeetRefused::Malformed);
                }
                let ea = &es[a as usize];
                proof {
                    assert(*ea == event_at(*d, q as int, u as int, a as int));
                }
                if !shares_owner_x(ea, ec) && check_meet(ea, ec) {
                    return Err(
                        MeetRefused::PredecessorOnOtherDevice {
                            unit: u,
                            local: c,
                            predecessor: a as usize,
                        },
                    );
                }
                proof {
                    assert(predecessor_joined(*d, q as int, u as int, a as int, c as int));
                }
                p += 1;
            }
            c += 1;
        }
        u += 1;
    }
    Ok(())
}

} // verus!
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use vstd::prelude::*;

    verus! {

/// Why a plan was refused: the pair (event `local` of `unit`, event `later_local` of `later`)
/// of its order meets and is none of the three cases; an event meets a declared predecessor
/// that runs on no device or host the event runs on; or its units wait for a later one, or name
/// a stream past the count, or a contract that is not listed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MeetRefused {
    /// A pair that meets and that the runner does not order.
    Unordered {
        /// The earlier unit.
        unit: usize,
        /// Its event.
        local: usize,
        /// The later unit.
        later: usize,
        /// Its event.
        later_local: usize,
    },
    /// Event `local` of `unit` meets its declared predecessor `predecessor`, an event of the same
    /// unit, and the two run on no common device or host. The runner orders two events of one
    /// unit only through one log.
    PredecessorOnOtherDevice {
        /// The unit.
        unit: usize,
        /// The event.
        local: usize,
        /// Its declared predecessor.
        predecessor: usize,
    },
    /// The plan's units are not in order (a wait for a later unit, a stream past the count, or a
    /// contract not listed).
    Malformed,
}

} // verus!
}
