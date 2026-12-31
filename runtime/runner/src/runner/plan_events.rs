//! **A plan's units as the events that a record submits**, worked out once when the plan is opened
//! (`events_of`). Each event of each unit's contract becomes one entry for each device or host that
//! it runs on. A kernel or a copy between two GPUs is one entry on the device that launches it. A
//! collective is one entry for each device, next to each other, each with that device's launches. A
//! copy between a GPU and a host is an upload or a readback on the GPU. A host unit is an entry on
//! its host. The plan's host reads (host units that read an outbox: an exit fact, or bytes that no
//! fact names) are kept beside the list: the session calls them after the readback, not as record
//! events.
//!
//! The entries name buffers as the plan does, never addresses: a record adds its number, its
//! arguments and its slots. Which host units are such reads is not decided here: the caller passes
//! the answer of the host units' own check (`host_reads`), so one check decides it.
//!
//! Each host fill names the upload that reads the slot it fills, and each upload names its fill.
//! Refused by name: an event with no launch; launches on two devices without a communicator; a
//! communicator that names a host; a collective whose launches on one device are not next to each
//! other; a copy between two hosts, or a copy with a second launch; a device or a peer outside the
//! table; a host event that fills two host buffers or none, or stores elsewhere than in the one it
//! names; a fill that no upload reads; an upload whose host buffer nothing fills; a host read with
//! no readback before it.
use crate::host_units::PlanRead;
use coral_plan_ir::data::{DeploymentData, DeviceKindData, EventData, FrameData, ViewData};
use vstd::prelude::*;

pub use variants::{Doing, EventsRefused, PlanOwner, UploadFrom};

pub mod listed;
pub mod grouped;
pub mod sources;
pub mod stores;
mod pairs;
pub mod work;

use pairs::pair_fills;
pub use pairs::nothing_to_pair;

verus! {

/// One event of the plan on one device or host.
#[derive(Clone, Copy)]
pub struct PlanEvent {
    /// The plan unit.
    pub unit: usize,
    /// The event's index in its unit's contract.
    pub local: usize,
    /// The device or host whose log its entry goes to.
    pub owner: PlanOwner,
    /// What it does there.
    pub doing: Doing,
}

/// A host's read of an outbox: host unit `unit` on host `owner` reads the host buffer that the
/// readback event `readback` (an index into the events) writes. What the bytes are is said by the
/// host units (`PlanRead`).
pub struct PlannedHostRead {
    /// The host unit.
    pub unit: usize,
    /// Its host, a device index of the deployment.
    pub owner: u64,
    /// The readback that brings what it reads, by index into the events.
    pub readback: usize,
}

/// The events of one plan, in submission order, and its host reads.
pub struct PlanEvents {
    /// The events: in the plan's unit order, then in each contract's event order. The entries of a
    /// collective are next to each other.
    pub events: Vec<PlanEvent>,
    /// The host reads.
    pub reads: Vec<PlannedHostRead>,
}

/// The event `j` of unit `u` of plan `q`, when the unit's contract is listed.
pub closed spec fn event_data(d: DeploymentData, q: int, u: int, j: int) -> EventData {
    d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@[j]
}

/// What `event_data` and `owner_device_id` are, for readers outside this module.
pub proof fn lemma_event_parts(d: DeploymentData, q: int, u: int, j: int, r: PlanOwner)
    ensures
        event_data(d, q, u, j) == d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@[j],
        owner_device_id(r) == match r {
            PlanOwner::Device(x) => x,
            PlanOwner::Host(x) => x,
        },
{
}

/// Device `x` of the table is a host.
pub closed spec fn host_index(d: DeploymentData, x: u64) -> bool {
    x < d.devices@.len() && d.devices@[x as int].kind is Host
}

/// Buffer `b` of frame `f` lies on a host.
pub closed spec fn host_buffer(d: DeploymentData, f: FrameData, b: u64) -> bool {
    &&& b < f.buffers@.len()
    &&& f.buffers@[b as int].alloc < f.allocs@.len()
    &&& host_index(d, f.allocs@[f.buffers@[b as int].alloc as int].device)
}

/// The device index of the plan's device or host `r`.
pub closed spec fn owner_device_id(r: PlanOwner) -> u64 {
    match r {
        PlanOwner::Device(x) => x,
        PlanOwner::Host(x) => x,
    }
}

/// The views name buffer `b`, and every host buffer of frame `f` they name is `b`.
pub closed spec fn only_host_buffer(
    d: DeploymentData,
    f: FrameData,
    vs: Seq<ViewData>,
    b: u64,
) -> bool {
    &&& exists|i: int, k: int|
        0 <= i < vs.len() && 0 <= k < vs[i].cells@.len() && #[trigger] vs[i].cells@[k].buffer.0 == b
    &&& forall|i: int, k: int|
        0 <= i < vs.len() && 0 <= k < vs[i].cells@.len() && host_buffer(
            d,
            f,
            #[trigger] vs[i].cells@[k].buffer.0,
        ) ==> vs[i].cells@[k].buffer.0 == b
}

/// The views name no host buffer of frame `f`.
pub closed spec fn no_host_buffer(d: DeploymentData, f: FrameData, vs: Seq<ViewData>) -> bool {
    forall|i: int, k: int|
        0 <= i < vs.len() && 0 <= k < vs[i].cells@.len() ==> !host_buffer(
            d,
            f,
            #[trigger] vs[i].cells@[k].buffer.0,
        )
}

/// Event `e` is one copy launched on device `x` whose other end is a host.
pub closed spec fn copy_on(d: DeploymentData, e: EventData, x: u64) -> bool {
    &&& e.launches@.len() == 1
    &&& e.launches@[0].device == x
    &&& e.launches@[0].peer matches Some(p) && host_index(d, p)
}

/// **What a copy between device `x` and the host buffer `b` says of its launch and its one cell a
/// side**, for readers outside this module: the launch is on `x` with a host as its peer; the host
/// side's cell is of `b`, on a host, and the other side's is on none.
pub proof fn lemma_copy_ends(d: DeploymentData, q: int, u: int, j: int, x: u64, b: u64, back: bool)
    requires
        copy_on(d, event_data(d, q, u, j), x),
        ({
            let (e, f) = (event_data(d, q, u, j), d.plans@[q].frame);
            let (host, dev) = if back {
                (e.writes@, e.reads@)
            } else {
                (e.reads@, e.writes@)
            };
            only_host_buffer(d, f, host, b) && no_host_buffer(d, f, dev)
        }),
    ensures
        ({
            let (e, f) = (event_data(d, q, u, j), d.plans@[q].frame);
            let (host, dev) = if back {
                (e.writes@, e.reads@)
            } else {
                (e.reads@, e.writes@)
            };
            let on = |c: u64| f.allocs@[f.buffers@[c as int].alloc as int].device;
            let there = |c: u64|
                c < f.buffers@.len() && f.buffers@[c as int].alloc < f.allocs@.len() && on(c)
                    < d.devices@.len();
            &&& unit_events(d, q, u)
                == d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len()
            &&& e.launches@.len() == 1 && e.launches@[0].device == x
            &&& e.launches@[0].peer matches Some(p) && p < d.devices@.len()
                && d.devices@[p as int].kind is Host
            &&& host.len() == 1 && host[0].cells@.len() == 1 ==> host[0].cells@[0].buffer.0 == b
            &&& dev.len() == 1 && dev[0].cells@.len() == 1 && there(dev[0].cells@[0].buffer.0)
                ==> !(d.devices@[on(dev[0].cells@[0].buffer.0) as int].kind is Host)
        }),
{
    let (e, f) = (event_data(d, q, u, j), d.plans@[q].frame);
    let dev = if back {
        e.reads@
    } else {
        e.writes@
    };
    if dev.len() == 1 && dev[0].cells@.len() == 1 {
        assert(!host_buffer(d, f, dev[0].cells@[0].buffer.0));
    }
}

/// Entry `ev` is event `e` on its device or host, which is in the table, and is a host exactly for
/// a host unit. A launch entry has exactly that device's launches, none of them a copy to a host.
/// An upload or a readback is the event's one copy, launched on that device. A host unit has every
/// launch on that host. An upload, a readback and a host unit each name a host buffer of frame `f`.
pub closed spec fn entry_fits(
    d: DeploymentData,
    f: FrameData,
    e: EventData,
    ev: PlanEvent,
) -> bool {
    let x = owner_device_id(ev.owner);
    &&& x < d.devices@.len()
    &&& (ev.owner is Host <==> host_index(d, x))
    &&& (ev.owner is Host <==> ev.doing is Host)
    &&& match ev.doing {
        Doing::Launch { lo, hi } => lo < hi <= e.launches@.len() && forall|l: int|
            0 <= l < e.launches@.len() ==> ((lo <= l < hi) <==> (#[trigger] e.launches@[l]).device
                == x) && (lo <= l < hi ==> !(e.launches@[l].peer matches Some(p) && host_index(
                d,
                p,
            ))),
        Doing::Upload { buffer, from: _ } => copy_on(d, e, x) && host_buffer(d, f, buffer)
            && only_host_buffer(d, f, e.reads@, buffer) && no_host_buffer(d, f, e.writes@),
        Doing::Read { buffer } => copy_on(d, e, x) && host_buffer(d, f, buffer) && only_host_buffer(
            d,
            f,
            e.writes@,
            buffer,
        ) && no_host_buffer(d, f, e.reads@),
        Doing::Host { buffer, feeds: _ } => e.launches@.len() > 0 && (forall|l: int|
            0 <= l < e.launches@.len() ==> (#[trigger] e.launches@[l]).device == x) && host_buffer(
            d,
            f,
            buffer,
        ) && only_host_buffer(d, f, e.writes@, buffer) && stores::stores_in(
            d,
            f,
            e.writes@,
            buffer,
        ),
    }
}

/// Entry `ev` names a listed event of plan `q` and fits it.
pub closed spec fn entry_ok(d: DeploymentData, q: int, ev: PlanEvent) -> bool {
    let p = d.plans@[q];
    &&& ev.unit < p.units@.len()
    &&& (p.units@[ev.unit as int].contract.0 as int) < d.contracts@.len()
    &&& ev.local < d.contracts@[p.units@[ev.unit as int].contract.0 as int].events@.len()
    &&& entry_fits(d, p.frame, event_data(d, q, ev.unit as int, ev.local as int), ev)
}

/// Unit `u` is listed as a host read.
pub closed spec fn read_unit(xs: Seq<PlanRead>, u: int) -> bool {
    exists|i: int| 0 <= i < xs.len() && #[trigger] xs[i].0 == u
}

/// Entry `a` comes no later than entry `b`: the unit order, then the event order.
pub closed spec fn key_le(a: PlanEvent, b: PlanEvent) -> bool {
    a.unit < b.unit || (a.unit == b.unit && a.local <= b.local)
}

/// Entry `a` may come before entry `b`: in unit and event order, where two entries of one event are
/// on two devices; or on two different devices, between which no order is asked (a captured plan's
/// list has each GPU's launches together, `by_gpu`).
pub closed spec fn may_precede(a: PlanEvent, b: PlanEvent) -> bool {
    ||| key_le(a, b) && (a.unit == b.unit && a.local == b.local ==> owner_device_id(a.owner)
        != owner_device_id(b.owner))
    ||| a.owner is Device && b.owner is Device && owner_device_id(a.owner) != owner_device_id(
        b.owner,
    )
}

/// The entries on each device or host are in unit and event order, and a host's entries are so
/// against every other. Two entries of one event are on two devices.
pub closed spec fn entries_ordered(out: Seq<PlanEvent>) -> bool {
    forall|k1: int, k2: int|
        #![trigger out[k1], out[k2]]
        0 <= k1 < k2 < out.len() ==> may_precede(out[k1], out[k2])
}

/// Some entry is event `j` of unit `u` on device or host `x`.
pub closed spec fn covered(out: Seq<PlanEvent>, u: int, j: int, x: u64) -> bool {
    exists|k: int|
        0 <= k < out.len() && #[trigger] out[k].unit == u && out[k].local == j && owner_device_id(
            out[k].owner,
        ) == x
}

/// The number of events of unit `u` of plan `q`.
pub closed spec fn unit_events(d: DeploymentData, q: int, u: int) -> int {
    d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len() as int
}

/// Every launch of every event of plan `q`'s units before `u` (and of unit `u`'s events before `j`)
/// has an entry on its device or host, except the host reads.
pub closed spec fn covers_upto(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
    u: int,
    j: int,
) -> bool {
    forall|u2: int, j2: int, l: int|
        #![trigger event_data(d, q, u2, j2).launches@[l]]
        0 <= u2 < d.plans@[q].units@.len() && (u2 < u || (u2 == u && j2 < j)) && !read_unit(xs, u2)
            && 0 <= j2 < unit_events(d, q, u2) && 0 <= l < event_data(d, q, u2, j2).launches@.len()
            ==> covered(out, u2, j2, event_data(d, q, u2, j2).launches@[l].device)
}

/// **The events of plan `q` are `out`.** Each entry is a listed event of the plan on one of its
/// devices or hosts, with exactly the launches there. On each device or host they are in unit and
/// event order (`entries_ordered`), with one entry for an event. Every launch of every event has an
/// entry on its device or host, except those of the units that `xs` lists as host reads, which have
/// none.
pub closed spec fn events_match(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
) -> bool {
    &&& forall|k: int|
        0 <= k < out.len() ==> entry_ok(d, q, #[trigger] out[k]) && !read_unit(
            xs,
            out[k].unit as int,
        )
    &&& entries_ordered(out)
    &&& covers_upto(d, q, xs, out, d.plans@[q].units@.len() as int, 0)
}

/// Every entry of the list is a copy between a host and a device: no host code, no launch.
pub closed spec fn copies_alone(out: Seq<PlanEvent>) -> bool {
    forall|k: int|
        0 <= k < out.len() ==> (#[trigger] out[k]).doing is Upload || out[k].doing is Read
}

/// No entry of such a list is a fill or a launch.
pub proof fn lemma_copy_entry(out: Seq<PlanEvent>, k: int)
    requires
        copies_alone(out) && 0 <= k < out.len(),
    ensures
        out[k].doing is Upload || out[k].doing is Read,
{
}

/// If each entry of a list does the same as the entry at its place in a list of copies, that list
/// is one of copies too.
pub proof fn lemma_same_doings_copy(a: Seq<PlanEvent>, b: Seq<PlanEvent>)
    requires
        copies_alone(a) && a.len() == b.len(),
        forall|k: int|
            0 <= k < a.len() && (a[k].doing is Upload || a[k].doing is Read) ==> (
            #[trigger] b[k]).doing is Upload || b[k].doing is Read,
    ensures
        copies_alone(b),
{
    assert forall|k: int| 0 <= k < b.len() implies (#[trigger] b[k]).doing is Upload
        || b[k].doing is Read by {
        assert(a[k].doing is Upload || a[k].doing is Read);
    }
}

/// Each fill feeds the upload after it that names it back, and each upload is fed by the fill
/// before it that names it. An upload that no fill feeds is allowed only in a list of copies alone:
/// the plan of a copy, whose uploads read what an earlier copy left in a slot.
pub closed spec fn pairs_ok(out: Seq<PlanEvent>) -> bool {
    &&& forall|k: int|
        0 <= k < out.len() ==> ((#[trigger] out[k]).doing matches Doing::Host { buffer, feeds }
            ==> k < feeds < out.len() && upload_fed(out, feeds as int, buffer as int, k))
    &&& forall|k: int|
        0 <= k < out.len() ==> ((#[trigger] out[k]).doing matches Doing::Upload { buffer, from }
            ==> match from {
            UploadFrom::Unit { event } => event < k && fill_feeds(
                out,
                event as int,
                buffer as int,
                k,
            ),
            UploadFrom::Nothing => copies_alone(out),
        })
}

/// Each upload names the fill that feeds it. This holds in every plan with a host read.
pub closed spec fn all_fed(out: Seq<PlanEvent>) -> bool {
    forall|k: int|
        0 <= k < out.len() ==> ((#[trigger] out[k]).doing matches Doing::Upload { from, .. }
            ==> from is Unit)
}

/// Every host fill of the list is on one host: the runner keeps the latest host unit's `Done`,
/// which covers a fill only when no unit of another host comes between.
pub closed spec fn one_fill_owner(out: Seq<PlanEvent>) -> bool {
    forall|k1: int, k2: int|
        #![trigger out[k1], out[k2]]
        0 <= k1 < out.len() && 0 <= k2 < out.len() && out[k1].doing is Host && out[k2].doing is Host
            ==> out[k1].owner == out[k2].owner
}

/// Two entries are one event on one device or host and do the same, up to the pairing (`feeds`,
/// `from`).
pub closed spec fn same_shape(a: PlanEvent, b: PlanEvent) -> bool {
    &&& a.unit == b.unit && a.local == b.local && a.owner == b.owner
    &&& match (a.doing, b.doing) {
        (Doing::Launch { lo, hi }, Doing::Launch { lo: lo2, hi: hi2 }) => lo == lo2 && hi == hi2,
        (Doing::Upload { buffer, .. }, Doing::Upload { buffer: b2, .. }) => buffer == b2,
        (Doing::Read { buffer }, Doing::Read { buffer: b2 }) => buffer == b2,
        (Doing::Host { buffer, .. }, Doing::Host { buffer: b2, .. }) => buffer == b2,
        _ => false,
    }
}

fn is_host_x(d: &DeploymentData, x: u64) -> (r: bool)
    ensures
        r == host_index(*d, x),
{
    x < d.devices.len() as u64 && matches!(d.devices[x as usize].kind, DeviceKindData::Host)
}

fn check_host_buffer(d: &DeploymentData, f: &FrameData, b: u64) -> (r: bool)
    ensures
        r == host_buffer(*d, *f, b),
{
    if b >= f.buffers.len() as u64 {
        return false;
    }
    let a = f.buffers[b as usize].alloc;
    if a >= f.allocs.len() as u64 {
        return false;
    }
    is_host_x(d, f.allocs[a as usize].device)
}

/// The first host buffer that one of the views names, if any.
fn host_buffer_of(d: &DeploymentData, f: &FrameData, vs: &[ViewData]) -> (r: Option<u64>)
    ensures
        r matches Some(b) ==> host_buffer(*d, *f, b),
{
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
        decreases vs@.len() - i,
    {
        let cells = &vs[i].cells;
        let mut k: usize = 0;
        while k < cells.len()
            invariant
                k <= cells@.len(),
            decreases cells@.len() - k,
        {
            let b = cells[k].buffer.0;
            if check_host_buffer(d, f, b) {
                return Some(b);
            }
            k += 1;
        }
        i += 1;
    }
    None
}

/// The host buffers the views name: refused when there are two different ones.
fn one_host_buffer(d: &DeploymentData, f: &FrameData, vs: &[ViewData]) -> (r: Result<
    Option<u64>,
    (),
>)
    ensures
        r matches Ok(Some(b)) ==> host_buffer(*d, *f, b) && only_host_buffer(*d, *f, vs@, b),
        r matches Ok(None) ==> no_host_buffer(*d, *f, vs@),
{
    let mut found: Option<u64> = None;
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
            found matches Some(b) ==> host_buffer(*d, *f, b) && exists|i2: int, k2: int|
                0 <= i2 < vs@.len() && 0 <= k2 < vs@[i2].cells@.len()
                    && #[trigger] vs@[i2].cells@[k2].buffer.0 == b,
            forall|i2: int, k2: int|
                0 <= i2 < i && 0 <= k2 < vs@[i2].cells@.len() && host_buffer(
                    *d,
                    *f,
                    #[trigger] vs@[i2].cells@[k2].buffer.0,
                ) ==> found == Some(vs@[i2].cells@[k2].buffer.0),
        decreases vs@.len() - i,
    {
        let cells = &vs[i].cells;
        let mut k: usize = 0;
        while k < cells.len()
            invariant
                i < vs@.len(),
                *cells == vs@[i as int].cells,
                k <= cells@.len(),
                found matches Some(b) ==> host_buffer(*d, *f, b) && exists|i2: int, k2: int|
                    0 <= i2 < vs@.len() && 0 <= k2 < vs@[i2].cells@.len()
                        && #[trigger] vs@[i2].cells@[k2].buffer.0 == b,
                forall|i2: int, k2: int|
                    0 <= i2 < i && 0 <= k2 < vs@[i2].cells@.len() && host_buffer(
                        *d,
                        *f,
                        #[trigger] vs@[i2].cells@[k2].buffer.0,
                    ) ==> found == Some(vs@[i2].cells@[k2].buffer.0),
                forall|k2: int|
                    0 <= k2 < k && host_buffer(*d, *f, #[trigger] vs@[i as int].cells@[k2].buffer.0)
                        ==> found == Some(vs@[i as int].cells@[k2].buffer.0),
            decreases cells@.len() - k,
        {
            let b = cells[k].buffer.0;
            if check_host_buffer(d, f, b) {
                match found {
                    Some(b0) => {
                        if b0 != b {
                            return Err(());
                        }
                    },
                    None => {
                        found = Some(b);
                    },
                }
            }
            k += 1;
        }
        proof {
            assert forall|i2: int, k2: int|
                0 <= i2 < i + 1 && 0 <= k2 < vs@[i2].cells@.len() && host_buffer(
                    *d,
                    *f,
                    #[trigger] vs@[i2].cells@[k2].buffer.0,
                ) implies found == Some(vs@[i2].cells@[k2].buffer.0) by {
                if i2 == i {
                    assert(vs@[i as int].cells@[k2] == vs@[i2].cells@[k2]);
                }
            }
        }
        i += 1;
    }
    Ok(found)
}

/// Whether unit `u` is in the list.
fn listed(xs: &[PlanRead], u: usize) -> (r: bool)
    ensures
        r == read_unit(xs@, u as int),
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

/// The entries of one device event (no launch on a host): a kernel, a copy, or a collective's
/// parts. Each fits the event, no two are on one device, and every launch has one on its device.
fn event_owners(d: &DeploymentData, f: &FrameData, e: &EventData, at: (usize, usize)) -> (r: Result<
    Vec<PlanEvent>,
    EventsRefused,
>)
    requires
        e.launches@.len() > 0,
        !host_index(*d, e.launches@[0].device),
    ensures
        r matches Ok(v) ==> {
            &&& forall|k: int|
                0 <= k < v@.len() ==> (#[trigger] v@[k]).unit == at.0 && v@[k].local == at.1
                    && entry_fits(*d, *f, *e, v@[k]) && v@[k].owner is Device
            &&& forall|k1: int, k2: int|
                #![trigger v@[k1], v@[k2]]
                0 <= k1 < k2 < v@.len() ==> owner_device_id(v@[k1].owner) != owner_device_id(
                    v@[k2].owner,
                )
            &&& forall|l: int|
                #![trigger e.launches@[l]]
                0 <= l < e.launches@.len() ==> exists|k: int|
                    0 <= k < v@.len() && owner_device_id(#[trigger] v@[k].owner)
                        == e.launches@[l].device
        },
{
    let ls = &e.launches;
    let n = ls.len();
    let dev0 = ls[0].device;
    let mut one_owner = true;
    let mut i: usize = 1;
    while i < n
        invariant
            n == ls@.len(),
            1 <= i <= n,
            one_owner ==> forall|l: int| 0 <= l < i ==> (#[trigger] ls@[l]).device == dev0,
        decreases n - i,
    {
        if ls[i].device != dev0 {
            one_owner = false;
        }
        i += 1;
    }
    if one_owner {
        one_owner_entry(d, f, e, at)
    } else {
        collective_owners(d, f, e, at)
    }
}

/// The entry of a device event whose launches are all on one device: a kernel, or one copy.
fn one_owner_entry(d: &DeploymentData, f: &FrameData, e: &EventData, at: (usize, usize)) -> (r:
    Result<Vec<PlanEvent>, EventsRefused>)
    requires
        e.launches@.len() > 0,
        !host_index(*d, e.launches@[0].device),
        forall|l: int|
            0 <= l < e.launches@.len() ==> (#[trigger] e.launches@[l]).device
                == e.launches@[0].device,
    ensures
        r matches Ok(v) ==> {
            &&& forall|k: int|
                0 <= k < v@.len() ==> (#[trigger] v@[k]).unit == at.0 && v@[k].local == at.1
                    && entry_fits(*d, *f, *e, v@[k]) && v@[k].owner is Device
            &&& forall|k1: int, k2: int|
                #![trigger v@[k1], v@[k2]]
                0 <= k1 < k2 < v@.len() ==> owner_device_id(v@[k1].owner) != owner_device_id(
                    v@[k2].owner,
                )
            &&& forall|l: int|
                #![trigger e.launches@[l]]
                0 <= l < e.launches@.len() ==> exists|k: int|
                    0 <= k < v@.len() && owner_device_id(#[trigger] v@[k].owner)
                        == e.launches@[l].device
        },
{
    let (u, j) = at;
    let ls = &e.launches;
    let n = ls.len();
    let dev0 = ls[0].device;
    let mut v: Vec<PlanEvent> = Vec::new();
    if dev0 >= d.devices.len() as u64 {
        return Err(EventsRefused::DeviceOutside { unit: u, local: j });
    }
    match ls[0].peer {
        Some(p) => {
            if n != 1 {
                return Err(EventsRefused::CopyNotAlone { unit: u, local: j });
            }
            if p >= d.devices.len() as u64 {
                return Err(EventsRefused::DeviceOutside { unit: u, local: j });
            }
            if is_host_x(d, p) {
                let wb = match one_host_buffer(d, f, &e.writes) {
                    Ok(b) => b,
                    Err(()) => return Err(EventsRefused::TwoHostBuffers { unit: u, local: j }),
                };
                let rb = match one_host_buffer(d, f, &e.reads) {
                    Ok(b) => b,
                    Err(()) => return Err(EventsRefused::TwoHostBuffers { unit: u, local: j }),
                };
                let doing = match (wb, rb) {
                    (Some(b), None) => Doing::Read { buffer: b },
                    (None, Some(b)) => Doing::Upload { buffer: b, from: UploadFrom::Nothing },
                    _ => return Err(EventsRefused::CopyNoHostBuffer { unit: u, local: j }),
                };
                v.push(PlanEvent { unit: u, local: j, owner: PlanOwner::Device(dev0), doing });
            } else {
                v.push(
                    PlanEvent {
                        unit: u,
                        local: j,
                        owner: PlanOwner::Device(dev0),
                        doing: Doing::Launch { lo: 0, hi: 1 },
                    },
                );
            }
        },
        None => {
            let mut k: usize = 1;
            while k < n
                invariant
                    n == ls@.len(),
                    1 <= k <= n,
                    ls@[0].peer is None,
                    forall|l: int| 0 <= l < k ==> (#[trigger] ls@[l]).peer is None,
                decreases n - k,
            {
                if ls[k].peer.is_some() {
                    return Err(EventsRefused::CopyNotAlone { unit: u, local: j });
                }
                k += 1;
            }
            v.push(
                PlanEvent {
                    unit: u,
                    local: j,
                    owner: PlanOwner::Device(dev0),
                    doing: Doing::Launch { lo: 0, hi: n },
                },
            );
        },
    }
    proof {
        assert(v@[0].unit == u && v@[0].local == j && v@[0].owner is Device);
        assert forall|l: int| #![trigger e.launches@[l]] 0 <= l < e.launches@.len() implies exists|
            k: int,
        |
            0 <= k < v@.len() && owner_device_id(#[trigger] v@[k].owner)
                == e.launches@[l].device by {
            assert(owner_device_id(v@[0].owner) == e.launches@[l].device);
        }
    }
    Ok(v)
}

/// The entries of a collective: one for each device, with that device's launches, next to each
/// other.
fn collective_owners(d: &DeploymentData, f: &FrameData, e: &EventData, at: (usize, usize)) -> (r:
    Result<Vec<PlanEvent>, EventsRefused>)
    requires
        e.launches@.len() > 0,
    ensures
        r matches Ok(v) ==> {
            &&& forall|k: int|
                0 <= k < v@.len() ==> (#[trigger] v@[k]).unit == at.0 && v@[k].local == at.1
                    && entry_fits(*d, *f, *e, v@[k]) && v@[k].owner is Device
            &&& forall|k1: int, k2: int|
                #![trigger v@[k1], v@[k2]]
                0 <= k1 < k2 < v@.len() ==> owner_device_id(v@[k1].owner) != owner_device_id(
                    v@[k2].owner,
                )
            &&& forall|l: int|
                #![trigger e.launches@[l]]
                0 <= l < e.launches@.len() ==> exists|k: int|
                    0 <= k < v@.len() && owner_device_id(#[trigger] v@[k].owner)
                        == e.launches@[l].device
        },
{
    let (u, j) = at;
    let ls = &e.launches;
    let n = ls.len();
    let mut v: Vec<PlanEvent> = Vec::new();
    // Several devices: a collective, each device's launches next to each other.
    let mut seen: Vec<u64> = Vec::new();
    let mut lo: usize = 0;
    while lo < n
        invariant
            n == ls@.len(),
            lo <= n,
            v@.len() == seen@.len(),
            forall|k: int|
                0 <= k < v@.len() ==> owner_device_id((#[trigger] v@[k]).owner) == seen@[k],
            forall|k: int|
                0 <= k < v@.len() ==> (#[trigger] v@[k]).unit == u && v@[k].local == j
                    && v@[k].owner is Device && v@[k].doing is Launch && owner_device_id(
                    v@[k].owner,
                ) < d.devices@.len() && !host_index(*d, owner_device_id(v@[k].owner)),
            forall|k: int|
                #![trigger v@[k]]
                0 <= k < v@.len() ==> v@[k].doing->Launch_lo < v@[k].doing->Launch_hi <= lo,
            forall|k: int, l: int|
                #![trigger v@[k], ls@[l]]
                0 <= k < v@.len() && 0 <= l < lo ==> ((v@[k].doing->Launch_lo <= l
                    < v@[k].doing->Launch_hi) <==> ls@[l].device == seen@[k]),
            forall|k: int, l: int|
                #![trigger v@[k], ls@[l]]
                0 <= k < v@.len() && v@[k].doing->Launch_lo <= l < v@[k].doing->Launch_hi
                    ==> ls@[l].peer is None,
            forall|l: int|
                0 <= l < lo ==> exists|k: int|
                    0 <= k < seen@.len() && (#[trigger] seen@[k]) == (#[trigger] ls@[l]).device,
            forall|k1: int, k2: int|
                #![trigger seen@[k1], seen@[k2]]
                0 <= k1 < k2 < seen@.len() ==> seen@[k1] != seen@[k2],
        decreases n - lo,
    {
        let dev = ls[lo].device;
        if dev >= d.devices.len() as u64 {
            return Err(EventsRefused::DeviceOutside { unit: u, local: j });
        }
        if is_host_x(d, dev) {
            return Err(EventsRefused::CommOnHost { unit: u, local: j });
        }
        let mut s: usize = 0;
        while s < seen.len()
            invariant
                s <= seen@.len(),
                forall|k: int| 0 <= k < s ==> (#[trigger] seen@[k]) != dev,
            decreases seen@.len() - s,
        {
            if seen[s] == dev {
                return Err(EventsRefused::CollectiveSplit { unit: u, local: j });
            }
            s += 1;
        }
        let mut hi: usize = lo;
        while hi < n && ls[hi].device == dev
            invariant
                n == ls@.len(),
                lo <= hi <= n,
                forall|l: int|
                    lo <= l < hi ==> (#[trigger] ls@[l]).device == dev && ls@[l].peer is None,
            decreases n - hi,
        {
            if ls[hi].comm.is_none() {
                return Err(EventsRefused::NoComm { unit: u, local: j });
            }
            if ls[hi].peer.is_some() {
                return Err(EventsRefused::CopyNotAlone { unit: u, local: j });
            }
            hi += 1;
        }
        if hi == lo {
            // Unreachable: ls[lo] is on `dev`.
            return Err(EventsRefused::CollectiveSplit { unit: u, local: j });
        }
        let ghost old_v = v@;
        let ghost old_seen = seen@;
        seen.push(dev);
        v.push(
            PlanEvent {
                unit: u,
                local: j,
                owner: PlanOwner::Device(dev),
                doing: Doing::Launch { lo, hi },
            },
        );
        proof {
            assert forall|k: int, l: int|
                #![trigger v@[k], ls@[l]]
                0 <= k < v@.len() && 0 <= l < hi implies ((v@[k].doing->Launch_lo <= l
                < v@[k].doing->Launch_hi) <==> ls@[l].device == seen@[k]) by {
                if k < old_v.len() {
                    assert(v@[k] == old_v[k] && seen@[k] == old_seen[k]);
                    if l >= lo {
                        assert(ls@[l].device == dev);
                    }
                } else {
                    if l < lo {
                        let k2 = lemma_pick(old_seen, ls@[l].device);
                        assert(old_seen[k2] != dev);
                    }
                }
            }
            assert forall|l: int| 0 <= l < hi implies exists|k: int|
                0 <= k < seen@.len() && (#[trigger] seen@[k]) == (#[trigger] ls@[l]).device by {
                if l < lo {
                    let k2 = lemma_pick(old_seen, ls@[l].device);
                    assert(seen@[k2] == old_seen[k2]);
                } else {
                    assert(seen@[old_seen.len() as int] == ls@[l].device);
                }
            }
        }
        lo = hi;
    }
    proof {
        assert forall|k: int| 0 <= k < v@.len() implies (#[trigger] v@[k]).unit == u && v@[k].local
            == j && entry_fits(*d, *f, *e, v@[k]) && v@[k].owner is Device by {
            assert forall|l: int| 0 <= l < e.launches@.len() implies ((v@[k].doing->Launch_lo <= l
                < v@[k].doing->Launch_hi) <==> (#[trigger] e.launches@[l]).device
                == owner_device_id(v@[k].owner)) by {
                assert(ls@[l] == e.launches@[l]);
            }
        }
        assert forall|l: int| #![trigger e.launches@[l]] 0 <= l < e.launches@.len() implies exists|
            k: int,
        |
            0 <= k < v@.len() && owner_device_id(#[trigger] v@[k].owner)
                == e.launches@[l].device by {
            let k2 = lemma_pick(seen@, ls@[l].device);
            assert(owner_device_id(v@[k2].owner) == seen@[k2]);
        }
    }
    Ok(v)
}

/// A device that the list holds is at one of its places.
proof fn lemma_pick(seen: Seq<u64>, x: u64) -> (k: int)
    requires
        exists|k: int| 0 <= k < seen.len() && #[trigger] seen[k] == x,
    ensures
        0 <= k < seen.len() && seen[k] == x,
{
    choose|k: int| 0 <= k < seen.len() && #[trigger] seen[k] == x
}

/// Every launch of `e` is on device `x`.
fn all_on(e: &EventData, x: u64) -> (r: bool)
    ensures
        r == forall|l: int| 0 <= l < e.launches@.len() ==> (#[trigger] e.launches@[l]).device == x,
{
    let mut i: usize = 0;
    while i < e.launches.len()
        invariant
            i <= e.launches@.len(),
            forall|l: int| 0 <= l < i ==> (#[trigger] e.launches@[l]).device == x,
        decreases e.launches@.len() - i,
    {
        if e.launches[i].device != x {
            return false;
        }
        i += 1;
    }
    true
}

/// One more event of unit `u` covered: what was covered stays covered, and event `j` is covered now
/// (or its unit is a read of an exit fact).
proof fn lemma_covers_step(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    before: Seq<PlanEvent>,
    after: Seq<PlanEvent>,
    u: int,
    j: int,
)
    requires
        0 <= q < d.plans@.len(),
        covers_upto(d, q, xs, before, u, j),
        before.len() <= after.len(),
        forall|k: int| 0 <= k < before.len() ==> after[k] == before[k],
        read_unit(xs, u) || forall|l: int|
            0 <= l < event_data(d, q, u, j).launches@.len() ==> covered(
                after,
                u,
                j,
                (#[trigger] event_data(d, q, u, j).launches@[l]).device,
            ),
    ensures
        covers_upto(d, q, xs, after, u, j + 1),
{
    assert forall|u2: int, j2: int, l: int|
        #![trigger event_data(d, q, u2, j2).launches@[l]]
        0 <= u2 < d.plans@[q].units@.len() && (u2 < u || (u2 == u && j2 < j + 1)) && !read_unit(
            xs,
            u2,
        ) && 0 <= j2 < unit_events(d, q, u2) && 0 <= l < event_data(
            d,
            q,
            u2,
            j2,
        ).launches@.len() implies covered(
        after,
        u2,
        j2,
        event_data(d, q, u2, j2).launches@[l].device,
    ) by {
        if !(u2 == u && j2 == j) {
            let x = event_data(d, q, u2, j2).launches@[l].device;
            assert(covered(before, u2, j2, x));
            let k = choose|k: int|
                0 <= k < before.len() && #[trigger] before[k].unit == u2 && before[k].local == j2
                    && owner_device_id(before[k].owner) == x;
            assert(after[k] == before[k]);
        }
    }
}

/// The list with the entries of event `j` of unit `u` appended: every entry is still a listed event
/// in order, and the event is covered.
proof fn lemma_append_owners(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    before: Seq<PlanEvent>,
    v: Seq<PlanEvent>,
    u: int,
    j: int,
)
    requires
        0 <= q < d.plans@.len(),
        0 <= u < d.plans@[q].units@.len(),
        (d.plans@[q].units@[u].contract.0 as int) < d.contracts@.len(),
        0 <= j < d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len(),
        !read_unit(xs, u),
        forall|k: int|
            0 <= k < v.len() ==> (#[trigger] v[k]).unit == u && v[k].local == j && entry_fits(
                d,
                d.plans@[q].frame,
                event_data(d, q, u, j),
                v[k],
            ),
        forall|k1: int, k2: int|
            #![trigger v[k1], v[k2]]
            0 <= k1 < k2 < v.len() ==> owner_device_id(v[k1].owner) != owner_device_id(v[k2].owner),
        forall|l: int|
            #![trigger event_data(d, q, u, j).launches@[l]]
            0 <= l < event_data(d, q, u, j).launches@.len() ==> exists|k: int|
                0 <= k < v.len() && owner_device_id(#[trigger] v[k].owner) == event_data(
                    d,
                    q,
                    u,
                    j,
                ).launches@[l].device,
        forall|k: int|
            0 <= k < before.len() ==> entry_ok(d, q, #[trigger] before[k]) && !read_unit(
                xs,
                before[k].unit as int,
            ) && (before[k].unit < u || (before[k].unit == u && before[k].local < j)),
        entries_ordered(before),
    ensures
        ({
            let after = before + v;
            &&& forall|k: int|
                0 <= k < after.len() ==> entry_ok(d, q, #[trigger] after[k]) && !read_unit(
                    xs,
                    after[k].unit as int,
                ) && (after[k].unit < u || (after[k].unit == u && after[k].local < j + 1))
            &&& entries_ordered(after)
            &&& forall|l: int|
                0 <= l < event_data(d, q, u, j).launches@.len() ==> covered(
                    after,
                    u,
                    j,
                    (#[trigger] event_data(d, q, u, j).launches@[l]).device,
                )
        }),
{
    let after = before + v;
    let b = before.len() as int;
    assert forall|k: int| 0 <= k < after.len() implies entry_ok(d, q, #[trigger] after[k])
        && !read_unit(xs, after[k].unit as int) && (after[k].unit < u || (after[k].unit == u
        && after[k].local < j + 1)) by {
        if k >= b {
            assert(after[k] == v[k - b]);
        }
    }
    assert forall|k1: int, k2: int|
        #![trigger after[k1], after[k2]]
        0 <= k1 < k2 < after.len() implies may_precede(after[k1], after[k2]) by {
        if k2 < b {
            assert(after[k1] == before[k1] && after[k2] == before[k2]);
        } else if k1 < b {
            assert(after[k1] == before[k1] && after[k2] == v[k2 - b]);
        } else {
            assert(after[k1] == v[k1 - b] && after[k2] == v[k2 - b]);
        }
    }
    assert forall|l: int| 0 <= l < event_data(d, q, u, j).launches@.len() implies covered(
        after,
        u,
        j,
        (#[trigger] event_data(d, q, u, j).launches@[l]).device,
    ) by {
        let k = choose|k: int|
            0 <= k < v.len() && owner_device_id(#[trigger] v[k].owner) == event_data(
                d,
                q,
                u,
                j,
            ).launches@[l].device;
        assert(after[b + k] == v[k]);
    }
}

/// The pairing changes no entry's event, device or work, so the list is still the plan's events.
proof fn lemma_shape_keeps(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    a: Seq<PlanEvent>,
    b: Seq<PlanEvent>,
)
    requires
        0 <= q < d.plans@.len(),
        events_match(d, q, xs, a),
        a.len() == b.len(),
        forall|k: int| 0 <= k < b.len() ==> same_shape(a[k], #[trigger] b[k]),
    ensures
        events_match(d, q, xs, b),
{
    assert forall|k: int| 0 <= k < b.len() implies entry_ok(d, q, #[trigger] b[k]) && !read_unit(
        xs,
        b[k].unit as int,
    ) by {
        assert(same_shape(a[k], b[k]));
        assert(entry_ok(d, q, a[k]));
    }
    assert forall|k1: int, k2: int|
        #![trigger b[k1], b[k2]]
        0 <= k1 < k2 < b.len() implies may_precede(b[k1], b[k2]) by {
        assert(same_shape(a[k1], b[k1]) && same_shape(a[k2], b[k2]));
        assert(may_precede(a[k1], a[k2]));
    }
    let n = d.plans@[q].units@.len() as int;
    assert forall|u2: int, j2: int, l: int|
        #![trigger event_data(d, q, u2, j2).launches@[l]]
        0 <= u2 < n && (u2 < n || (u2 == n && j2 < 0)) && !read_unit(xs, u2) && 0 <= j2
            < unit_events(d, q, u2) && 0 <= l < event_data(
            d,
            q,
            u2,
            j2,
        ).launches@.len() implies covered(
        b,
        u2,
        j2,
        event_data(d, q, u2, j2).launches@[l].device,
    ) by {
        let x = event_data(d, q, u2, j2).launches@[l].device;
        assert(covered(a, u2, j2, x));
        let k = choose|k: int|
            0 <= k < a.len() && #[trigger] a[k].unit == u2 && a[k].local == j2 && owner_device_id(
                a[k].owner,
            ) == x;
        assert(same_shape(a[k], b[k]));
    }
}

/// What `events_of` has built before event `j` of unit `u`: every entry is a listed event, no host
/// read, and earlier than that event; they are in order; every earlier launch is covered; no fill
/// is paired yet.
#[verifier::opaque]
spec fn built(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
    u: int,
    j: int,
) -> bool {
    &&& forall|k: int|
        0 <= k < out.len() ==> entry_ok(d, q, #[trigger] out[k]) && !read_unit(
            xs,
            out[k].unit as int,
        ) && (out[k].unit < u || (out[k].unit == u && out[k].local < j))
    &&& entries_ordered(out)
    &&& covers_upto(d, q, xs, out, u, j)
    &&& forall|k: int|
        0 <= k < out.len() ==> ((#[trigger] out[k]).doing matches Doing::Host { feeds, .. }
            ==> feeds == 0)
}

/// `built` holds past the last event of unit `u`.
proof fn lemma_built_unit(d: DeploymentData, q: int, xs: Seq<PlanRead>, out: Seq<PlanEvent>, u: int)
    requires
        0 <= q < d.plans@.len(),
        0 <= u < d.plans@[q].units@.len(),
        built(d, q, xs, out, u, unit_events(d, q, u)),
    ensures
        built(d, q, xs, out, u + 1, 0),
{
    reveal(built);
}

/// All units done: the list is the plan's events, and no fill is paired yet.
proof fn lemma_built_all(d: DeploymentData, q: int, xs: Seq<PlanRead>, out: Seq<PlanEvent>)
    requires
        0 <= q < d.plans@.len(),
        built(d, q, xs, out, d.plans@[q].units@.len() as int, 0),
    ensures
        events_match(d, q, xs, out),
        forall|k: int|
            0 <= k < out.len() ==> ((#[trigger] out[k]).doing matches Doing::Host { feeds, .. }
                ==> feeds == 0),
{
    reveal(built);
}

/// Event `j` of unit `u` on a host: a fill entry, or, for a host read, a read kept beside the list.
fn push_host(
    d: &DeploymentData,
    q: usize,
    host_reads: &[PlanRead],
    at: (usize, usize),
    out: &mut Vec<PlanEvent>,
    reads: &mut Vec<(usize, u64, u64)>,
) -> (r: Result<(), EventsRefused>)
    requires
        q < d.plans@.len(),
        at.0 < d.plans@[q as int].units@.len(),
        (d.plans@[q as int].units@[at.0 as int].contract.0 as int) < d.contracts@.len(),
        at.1 < unit_events(*d, q as int, at.0 as int),
        event_data(*d, q as int, at.0 as int, at.1 as int).launches@.len() > 0,
        host_index(*d, event_data(*d, q as int, at.0 as int, at.1 as int).launches@[0].device),
        built(*d, q as int, host_reads@, old(out)@, at.0 as int, at.1 as int),
    ensures
        r is Ok ==> built(*d, q as int, host_reads@, final(out)@, at.0 as int, at.1 as int + 1),
{
    let (u, j) = at;
    let ghost xs = host_reads@;
    let plan = &d.plans[q];
    let f = &plan.frame;
    let c = plan.units[u].contract.0;
    let nc = d.contracts.len();
    proof {
        assert((c as int) < nc);
    }
    let e = &d.contracts[c as usize].events[j];
    let x = e.launches[0].device;
    let ghost before = out@;
    proof {
        reveal(built);
        assert(*e == event_data(*d, q as int, u as int, j as int));
    }
    if !all_on(e, x) {
        return Err(EventsRefused::HostAndElsewhere { unit: u, local: j });
    }
    if listed(host_reads, u) {
        let b = match host_buffer_of(d, f, &e.reads) {
            Some(b) => b,
            None => return Err(EventsRefused::ReadNoHostBuffer { unit: u }),
        };
        reads.push((u, x, b));
    } else {
        let b = match one_host_buffer(d, f, &e.writes) {
            Ok(Some(b)) => b,
            Ok(None) => return Err(EventsRefused::FillNoHostBuffer { unit: u, local: j }),
            Err(()) => return Err(EventsRefused::TwoHostBuffers { unit: u, local: j }),
        };
        let (here, other) = stores::fill_stores(d, f, &e.writes, b);
        if other {
            return Err(EventsRefused::FillStoresElsewhere { unit: u, local: j });
        }
        if !here {
            return Err(EventsRefused::FillStoresNothing { unit: u, local: j });
        }
        let ev = PlanEvent {
            unit: u,
            local: j,
            owner: PlanOwner::Host(x),
            doing: Doing::Host { buffer: b, feeds: 0 },
        };
        proof {
            assert(entry_fits(*d, *f, *e, ev));
            assert forall|l: int|
                #![trigger e.launches@[l]]
                0 <= l < e.launches@.len() implies exists|k: int|
                0 <= k < seq![ev].len() && owner_device_id(#[trigger] seq![ev][k].owner)
                    == e.launches@[l].device by {
                assert(owner_device_id(seq![ev][0].owner) == e.launches@[l].device);
            }
            lemma_append_owners(*d, q as int, xs, before, seq![ev], u as int, j as int);
        }
        out.push(ev);
        proof {
            assert(out@ =~= before + seq![ev]);
        }
    }
    proof {
        lemma_covers_step(*d, q as int, xs, before, out@, u as int, j as int);
        reveal(built);
    }
    Ok(())
}

/// `out` grows by `v`.
fn append_owners(out: &mut Vec<PlanEvent>, v: &[PlanEvent])
    ensures
        final(out)@ == old(out)@ + v@,
{
    let ghost start = out@;
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            out@ == start + v@.subrange(0, i as int),
        decreases v@.len() - i,
    {
        out.push(v[i]);
        i += 1;
        proof {
            assert(out@ =~= start + v@.subrange(0, i as int));
        }
    }
    proof {
        assert(v@.subrange(0, v@.len() as int) =~= v@);
    }
}

/// Appends the entries of event `j` of unit `u`, which is on no host: one for each device.
fn push_device(
    d: &DeploymentData,
    q: usize,
    host_reads: &[PlanRead],
    at: (usize, usize),
    out: &mut Vec<PlanEvent>,
) -> (r: Result<(), EventsRefused>)
    requires
        q < d.plans@.len(),
        at.0 < d.plans@[q as int].units@.len(),
        (d.plans@[q as int].units@[at.0 as int].contract.0 as int) < d.contracts@.len(),
        at.1 < unit_events(*d, q as int, at.0 as int),
        event_data(*d, q as int, at.0 as int, at.1 as int).launches@.len() > 0,
        !host_index(*d, event_data(*d, q as int, at.0 as int, at.1 as int).launches@[0].device),
        built(*d, q as int, host_reads@, old(out)@, at.0 as int, at.1 as int),
    ensures
        r is Ok ==> built(*d, q as int, host_reads@, final(out)@, at.0 as int, at.1 as int + 1),
{
    let (u, j) = at;
    let ghost xs = host_reads@;
    let plan = &d.plans[q];
    let f = &plan.frame;
    let c = plan.units[u].contract.0;
    let nc = d.contracts.len();
    proof {
        assert((c as int) < nc);
    }
    let e = &d.contracts[c as usize].events[j];
    let ghost before = out@;
    proof {
        assert(*e == event_data(*d, q as int, u as int, j as int));
    }
    if listed(host_reads, u) {
        return Err(EventsRefused::ReadNotHost { unit: u });
    }
    let v = event_owners(d, f, e, (u, j))?;
    append_owners(out, &v);
    proof {
        reveal(built);
        lemma_append_owners(*d, q as int, xs, before, v@, u as int, j as int);
        lemma_covers_step(*d, q as int, xs, before, out@, u as int, j as int);
    }
    Ok(())
}

/// **The events of plan `q`**, with the host reads beside them. `host_reads` lists the units that
/// are such reads, each with what it reads, as the check of the host units decided. An upload that
/// nothing fills is refused beside a host read too.
pub fn events_of(d: &DeploymentData, q: usize, host_reads: &[PlanRead]) -> (r: Result<
    PlanEvents,
    EventsRefused,
>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Ok(pe) ==> events_match(*d, q as int, host_reads@, pe.events@) && pairs_ok(
            pe.events@,
        ) && one_fill_owner(pe.events@),
        r matches Ok(pe) ==> host_reads@.len() > 0 ==> all_fed(pe.events@),
{
    let plan = &d.plans[q];
    let f = &plan.frame;
    let ghost xs = host_reads@;
    let mut out: Vec<PlanEvent> = Vec::new();
    let mut reads: Vec<(usize, u64, u64)> = Vec::new();
    proof {
        reveal(built);
    }
    let mut u: usize = 0;
    while u < plan.units.len()
        invariant
            q < d.plans@.len(),
            *plan == d.plans@[q as int],
            *f == plan.frame,
            xs == host_reads@,
            u <= plan.units@.len(),
            built(*d, q as int, xs, out@, u as int, 0),
        decreases plan.units@.len() - u,
    {
        let c = plan.units[u].contract.0;
        if c >= d.contracts.len() as u64 {
            return Err(EventsRefused::NoContract { unit: u });
        }
        let events = &d.contracts[c as usize].events;
        let mut j: usize = 0;
        while j < events.len()
            invariant
                q < d.plans@.len(),
                *plan == d.plans@[q as int],
                xs == host_reads@,
                u < plan.units@.len(),
                c == plan.units@[u as int].contract.0,
                (c as int) < d.contracts@.len(),
                *events == d.contracts@[c as int].events,
                j <= events@.len(),
                built(*d, q as int, xs, out@, u as int, j as int),
            decreases events@.len() - j,
        {
            let e = &events[j];
            if e.launches.is_empty() {
                return Err(EventsRefused::NoLaunch { unit: u, local: j });
            }
            if is_host_x(d, e.launches[0].device) {
                push_host(d, q, host_reads, (u, j), &mut out, &mut reads)?;
            } else {
                push_device(d, q, host_reads, (u, j), &mut out)?;
            }
            j += 1;
        }
        proof {
            lemma_built_unit(*d, q as int, xs, out@, u as int);
        }
        u += 1;
    }
    proof {
        lemma_built_all(*d, q as int, xs, out@);
    }
    let ghost listed_out = out@;
    pair_fills(f, host_reads.is_empty(), &mut out)?;
    proof {
        lemma_shape_keeps(*d, q as int, xs, listed_out, out@);
    }
    let mut done: Vec<PlannedHostRead> = Vec::new();
    let mut i: usize = 0;
    while i < reads.len()
        invariant
            i <= reads@.len(),
        decreases reads@.len() - i,
    {
        let (unit, owner, b) = reads[i];
        match last_readback(&out, unit, b) {
            Some(k) => done.push(PlannedHostRead { unit, owner, readback: k }),
            None => return Err(EventsRefused::ReadNoReadback { unit }),
        }
        i += 1;
    }
    one_fill_owner_x(&out)?;
    Ok(PlanEvents { events: out, reads: done })
}

/// Refuses a list whose fills are on two hosts.
fn one_fill_owner_x(out: &[PlanEvent]) -> (r: Result<(), EventsRefused>)
    ensures
        r is Ok ==> one_fill_owner(out@),
{
    let mut first: Option<usize> = None;
    let mut k: usize = 0;
    while k < out.len()
        invariant
            k <= out@.len(),
            first matches Some(f) ==> f < k && out@[f as int].doing is Host,
            first is None ==> forall|i: int| 0 <= i < k ==> !((#[trigger] out@[i]).doing is Host),
            first matches Some(f) ==> forall|i: int|
                0 <= i < k && (#[trigger] out@[i]).doing is Host ==> out@[i].owner
                    == out@[f as int].owner,
        decreases out@.len() - k,
    {
        if let Doing::Host { .. } = out[k].doing {
            match first {
                Some(f) => {
                    if !out[k].owner.same(&out[f].owner) {
                        return Err(
                            EventsRefused::TwoFillOwners { unit: out[k].unit, local: out[k].local },
                        );
                    }
                },
                None => {
                    first = Some(k);
                },
            }
        }
        k += 1;
    }
    Ok(())
}

/// The last readback into host buffer `b` of a unit before unit `unit`.
fn last_readback(out: &[PlanEvent], unit: usize, b: u64) -> (r: Option<usize>)
    ensures
        r matches Some(k) ==> k < out@.len(),
{
    let mut found: Option<usize> = None;
    let mut k: usize = 0;
    while k < out.len()
        invariant
            k <= out@.len(),
            found matches Some(x) ==> x < out@.len(),
        decreases out@.len() - k,
    {
        if out[k].unit < unit {
            if let Doing::Read { buffer } = out[k].doing {
                if buffer == b {
                    found = Some(k);
                }
            }
        }
        k += 1;
    }
    found
}

/// `o` is `start` up to the pairing, and equal to it from `k` on; `start`'s fills are unpaired and
/// its buffers are below `nb`.
#[verifier::opaque]
spec fn pair_shape(start: Seq<PlanEvent>, o: Seq<PlanEvent>, nb: int, k: int) -> bool {
    &&& o.len() == start.len()
    &&& 0 <= k <= o.len()
    &&& forall|i: int| k <= i < o.len() ==> (#[trigger] o[i]) == start[i]
    &&& forall|i: int| 0 <= i < o.len() ==> same_shape(start[i], #[trigger] o[i])
    &&& forall|i: int|
        0 <= i < o.len() ==> ((#[trigger] start[i]).doing matches Doing::Host { buffer, feeds }
            ==> buffer < nb && feeds == 0)
    &&& forall|i: int|
        0 <= i < o.len() ==> ((#[trigger] start[i]).doing matches Doing::Upload { buffer, .. }
            ==> buffer < nb)
}

/// Entry `x` of `o` is an unpaired fill of buffer `b`.
spec fn unpaired_fill(o: Seq<PlanEvent>, x: int, b: int) -> bool {
    o[x].doing matches Doing::Host { buffer, feeds } && buffer as int == b && feeds == 0
}

/// Entry `y` of `o` is an upload from buffer `b` fed by entry `x`.
pub closed spec fn upload_fed(o: Seq<PlanEvent>, y: int, b: int, x: int) -> bool {
    o[y].doing matches Doing::Upload { buffer, from: UploadFrom::Unit { event } } && buffer as int
        == b && event as int == x
}

/// Entry `x` of `o` is a fill of buffer `b` that feeds entry `y`.
pub closed spec fn fill_feeds(o: Seq<PlanEvent>, x: int, b: int, y: int) -> bool {
    o[x].doing matches Doing::Host { buffer, feeds } && buffer as int == b && feeds as int == y
}

/// Each pending fill is an unpaired host entry before `k`.
#[verifier::opaque]
spec fn pending_fills_unpaired(o: Seq<PlanEvent>, pd: Seq<Option<usize>>, k: int) -> bool {
    forall|b: int|
        #![trigger pd[b]]
        0 <= b < pd.len() ==> (pd[b] matches Some(x) ==> x < k && unpaired_fill(o, x as int, b))
}

/// Each host entry before `k` is pending, or paired with an upload before `k`.
#[verifier::opaque]
spec fn pair_hosts(o: Seq<PlanEvent>, pd: Seq<Option<usize>>, k: int) -> bool {
    forall|i: int|
        #![trigger o[i]]
        0 <= i < k ==> (o[i].doing matches Doing::Host { buffer, feeds } ==> (
        pd[buffer as int] matches Some(y) && y as int == i && feeds == 0) || (i < feeds < k
            && upload_fed(o, feeds as int, buffer as int, i)))
}

/// Each upload before `k` is paired with its fill.
#[verifier::opaque]
spec fn uploads_paired_below(o: Seq<PlanEvent>, k: int) -> bool {
    forall|i: int|
        #![trigger o[i]]
        0 <= i < k ==> (o[i].doing matches Doing::Upload { buffer, from } ==> match from {
            UploadFrom::Unit { event } => event < i && fill_feeds(
                o,
                event as int,
                buffer as int,
                i,
            ),
            UploadFrom::Nothing => false,
        })
}

/// What the pairing pass has made of entries `0..k`.
spec fn pair_inv(start: Seq<PlanEvent>, o: Seq<PlanEvent>, pd: Seq<Option<usize>>, k: int) -> bool {
    &&& pair_shape(start, o, pd.len() as int, k)
    &&& pending_fills_unpaired(o, pd, k)
    &&& pair_hosts(o, pd, k)
    &&& uploads_paired_below(o, k)
}

/// Past an entry that is neither a fill nor an upload.
proof fn lemma_pair_other(start: Seq<PlanEvent>, o: Seq<PlanEvent>, pd: Seq<Option<usize>>, k: int)
    requires
        pair_inv(start, o, pd, k),
        0 <= k < o.len(),
        !(o[k].doing is Host),
        !(o[k].doing is Upload),
    ensures
        pair_inv(start, o, pd, k + 1),
{
    reveal(pair_shape);
    reveal(pending_fills_unpaired);
    reveal(pair_hosts);
    reveal(uploads_paired_below);
}

/// The entries after fill `fk` is paired with upload `k`, which reads buffer `b`.
spec fn paired(o: Seq<PlanEvent>, k: usize, fk: usize, b: u64) -> Seq<PlanEvent> {
    let o1 = o.update(
        fk as int,
        PlanEvent {
            unit: o[fk as int].unit,
            local: o[fk as int].local,
            owner: o[fk as int].owner,
            doing: Doing::Host { buffer: b, feeds: k },
        },
    );
    o1.update(
        k as int,
        PlanEvent {
            unit: o[k as int].unit,
            local: o[k as int].local,
            owner: o[k as int].owner,
            doing: Doing::Upload { buffer: b, from: UploadFrom::Unit { event: fk } },
        },
    )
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

/// The device or host that an entry goes to, as a device index of the deployment's table (the
/// session maps it to its sides).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlanOwner {
    /// A device that runs kernels.
    Device(u64),
    /// A host.
    Host(u64),
}

impl PlanOwner {
    /// Whether the two are the same device or host.
    pub fn same(&self, other: &PlanOwner) -> (r: bool)
        ensures
            r == (*self == *other),
    {
        match (self, other) {
            (PlanOwner::Device(a), PlanOwner::Device(b)) => *a == *b,
            (PlanOwner::Host(a), PlanOwner::Host(b)) => *a == *b,
            _ => false,
        }
    }
}

/// Where an upload's bytes come from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UploadFrom {
    /// No fill: the upload is not paired yet (inside `events_of`), or it is in a list of copies
    /// alone, where it reads what an earlier copy left in a slot.
    Nothing,
    /// The host fill at index `event` of the events.
    Unit {
        /// Its index in the events.
        event: usize,
    },
}

/// What an entry does, in the plan's terms.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Doing {
    /// Launches `lo..hi` of the event, all on the entry's device: a kernel, a copy between two
    /// GPUs, or a collective's part on this device.
    Launch {
        /// The first launch.
        lo: usize,
        /// Past the last launch.
        hi: usize,
    },
    /// A copy from host buffer `buffer` onto the entry's device.
    Upload {
        /// The host buffer read.
        buffer: u64,
        /// Where its bytes come from.
        from: UploadFrom,
    },
    /// A copy from the entry's device into host buffer `buffer`.
    Read {
        /// The host buffer written.
        buffer: u64,
    },
    /// A host unit that fills host buffer `buffer`, read by the upload at index `feeds` of the
    /// events.
    Host {
        /// The host buffer it fills.
        buffer: u64,
        /// The upload that reads it, by index into the events.
        feeds: usize,
    },
}

/// Why `events_of` refused a plan; each names the unit and, where there is one, the event.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EventsRefused {
    /// A unit names a contract that is not listed.
    NoContract {
        /// The unit.
        unit: usize,
    },
    /// An event has no launch.
    NoLaunch {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// A launch or a copy's peer names a device outside the table.
    DeviceOutside {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// An event has launches on a host and on another device or host.
    HostAndElsewhere {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// Launches on two devices without a communicator.
    NoComm {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// A collective's launch on a host.
    CommOnHost {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// A collective's launches on one device are not next to each other.
    CollectiveSplit {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// A copy with another launch beside it.
    CopyNotAlone {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// A copy between a device and a host that writes no host buffer and reads none, or both.
    CopyNoHostBuffer {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// An event names two host buffers.
    TwoHostBuffers {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// A host fill writes no host buffer.
    FillNoHostBuffer {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// No write unit of a host fill lies in the host buffer that its write views name
    /// (`fill_stores`).
    FillStoresNothing {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// A write unit of a host fill lies in a second host buffer (`fill_stores`).
    FillStoresElsewhere {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// A host fill that no upload reads before the next fill of its buffer, or at all.
    FillNotRead {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// An upload whose host buffer nothing fills.
    UploadNotFilled {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// A unit listed as a host read has an event off the hosts.
    ReadNotHost {
        /// The unit.
        unit: usize,
    },
    /// A host read that reads no host buffer.
    ReadNoHostBuffer {
        /// The unit.
        unit: usize,
    },
    /// Fills on two hosts.
    TwoFillOwners {
        /// The unit.
        unit: usize,
        /// The event in its contract.
        local: usize,
    },
    /// A host read with no readback into its buffer before it.
    ReadNoReadback {
        /// The unit.
        unit: usize,
    },
}

} // verus!
}
