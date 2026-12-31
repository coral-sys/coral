//! **What a listed event of a plan is, in the core's terms** (`lemma_listed_event`), as the
//! session's statement of a record (`built`) reads it. The entry's unit and event are the plan's,
//! its contract is the deployment's, and its device or host takes part in the event. A launch entry
//! has exactly that device's launches, in order (`lemma_slice_launches`).
use super::*;
#[cfg(verus_keep_ghost)]
use crate::runner::plan_meet::{
    lemma_host_only_first, lemma_read_of, lemma_read_of_at, read_of,
    reads::{lemma_read_alone, reads_have_own_hosts},
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::{
    copies_ok,
    peer_writes::{
        lemma_peer_ends, lemma_peer_one_event, lemma_peer_pointers, lemma_upload_off_host,
    },
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::LaunchData;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::lemma_contract_den;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    buffer_device, cells_in, cells_touch, contract_of, event_touches, is_host, launched_on,
    plan_event, plan_unit, view_touches, Deployment,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::Launch;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{BufferId, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{event_writes_buffer, launches_on};

verus! {

/// The launches as the core reads them.
// verus-lint: allow(no-new-open-spec): one map, the core's reading of the launches
pub open spec fn launches_den(ls: Seq<LaunchData>) -> Seq<Launch> {
    ls.map_values(|x: LaunchData| x.den())
}

/// **Entry `i` of plan `q`'s list is an event of the plan**, and the entry's device or host takes
/// part in it. It is a host exactly when the table says so.
pub proof fn lemma_listed_event(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
    i: int,
)
    requires
        0 <= q < d.plans@.len(),
        events_match(d, q, xs, out),
        0 <= i < out.len(),
    ensures
        ({
            let (p, dd) = (out[i], d.den());
            let (u, x) = (p.unit as int, DeviceId(owner_device_id(p.owner) as nat));
            &&& u < dd.plans[q].units.len() && dd.contracts.contains_key(
                plan_unit(dd, q as nat, u).contract,
            )
            &&& p.local < contract_of(dd, q as nat, u).events.len()
            &&& contract_of(dd, q as nat, u).events[p.local as int] == event_data(
                d,
                q,
                u,
                p.local as int,
            ).den()
            &&& launched_on(contract_of(dd, q as nat, u).events[p.local as int], x)
            &&& (p.owner is Host) == is_host(dd.devices, x)
            &&& owner_device_id(p.owner) < d.devices@.len()
        }),
{
    let (p, dd) = (out[i], d.den());
    let u = p.unit as int;
    assert(entry_ok(d, q, p));
    lemma_plan_den(d.plans@[q]);
    lemma_unit_contract(d, q, u);
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    lemma_contract_den(k);
    let e = event_data(d, q, u, p.local as int);
    assert(e == k.events@[p.local as int]);
    lemma_event_den(e);
    let x = owner_device_id(p.owner);
    assert(x < d.devices@.len());
    assert(dd.devices[x as int] == d.devices@[x as int].den());
    assert(entry_fits(d, d.plans@[q].frame, e, p));
    let l: int = match p.doing {
        Doing::Launch { lo, .. } => lo as int,
        _ => 0,
    };
    assert(e.launches@[l].device == x);
    lemma_launch_den(e.launches@[l]);
    assert(e.den().launches[l].device == DeviceId(x as nat));
}

/// **What entry `i` does, over its event's launches**: a launch entry has exactly its device's
/// launches, none of them with a host peer; an upload or a readback is the event's one copy,
/// launched on the entry's device, with a host as its peer; a host unit has every launch on its
/// host.
pub proof fn lemma_listed_work(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
    i: int,
)
    requires
        0 <= q < d.plans@.len(),
        events_match(d, q, xs, out),
        0 <= i < out.len(),
    ensures
        ({
            let p = out[i];
            let (ls, x) = (
                event_data(d, q, p.unit as int, p.local as int).launches@,
                owner_device_id(p.owner),
            );
            &&& (p.owner is Host <==> p.doing is Host)
            &&& match p.doing {
                Doing::Launch { lo, hi } => lo < hi <= ls.len() && forall|l: int|
                    0 <= l < ls.len() ==> ((lo <= l < hi) <==> (#[trigger] ls[l]).device == x) && (
                    lo <= l < hi ==> !(ls[l].peer matches Some(h) && h < d.devices@.len()
                        && d.devices@[h as int].kind is Host)),
                Doing::Host { .. } => ls.len() > 0 && forall|l: int|
                    0 <= l < ls.len() ==> (#[trigger] ls[l]).device == x,
                _ => ls.len() == 1 && ls[0].device == x && (ls[0].peer matches Some(h) && h
                    < d.devices@.len() && d.devices@[h as int].kind is Host),
            }
        }),
{
    assert(entry_ok(d, q, out[i]));
}

/// **No listed event is of a unit that `xs` lists as a read of an exit fact**: the host makes those
/// reads after the record.
pub proof fn lemma_listed_no_read(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
    i: int,
)
    requires
        events_match(d, q, xs, out),
        0 <= i < out.len(),
    ensures
        !read_of(xs, out[i].unit as int),
{
    assert(!read_unit(xs, out[i].unit as int));
    if read_of(xs, out[i].unit as int) {
        let k = lemma_read_of_at(xs, out[i].unit as int);
        assert(xs[k].0 == out[i].unit);
    }
}

/// **A fill feeds an upload after it.** What `pairs_ok` says of a fill, for readers outside this
/// module.
pub proof fn lemma_fill_fed(out: Seq<PlanEvent>, k: int)
    requires
        pairs_ok(out),
        0 <= k < out.len(),
        out[k].doing is Host,
    ensures
        out[k].doing matches Doing::Host { feeds, .. } && k < feeds < out.len()
            && out[feeds as int].doing is Upload,
{
}

/// **The upload of a fill names it**, and the fill feeds that upload: the other half of
/// `lemma_fill_fed`.
pub proof fn lemma_upload_filled(out: Seq<PlanEvent>, k: int)
    requires
        pairs_ok(out),
        0 <= k < out.len(),
    ensures
        out[k].doing matches Doing::Upload { from: UploadFrom::Unit { event }, .. } ==> event < k
            && (out[event as int].doing matches Doing::Host { feeds, .. } && feeds == k),
{
    if let Doing::Upload { buffer, from: UploadFrom::Unit { event } } = out[k].doing {
        assert(fill_feeds(out, event as int, buffer as int, k));
    }
}

/// **A served plan's uploads are all fed**: a list with host code or a launch has no upload without
/// its fill.
pub proof fn lemma_uploads_fed(out: Seq<PlanEvent>, k: int, i: int)
    requires
        pairs_ok(out),
        0 <= k < out.len() && (out[k].doing is Host || out[k].doing is Launch),
        0 <= i < out.len(),
    ensures
        out[i].doing matches Doing::Upload { from, .. } ==> from is Unit,
{
}

/// Control: **a served plan with one upload that nothing fills stays refused**: its list is not
/// `pairs_ok`, which `events_of` promises of each list that it gives.
proof fn control_unfilled_beside_host_code(out: Seq<PlanEvent>, k: int, i: int)
    requires
        0 <= k < out.len() && (out[k].doing is Host || out[k].doing is Launch),
        0 <= i < out.len(),
        out[i].doing matches Doing::Upload { from, .. } && from is Nothing,
    ensures
        !pairs_ok(out),
{
}

/// Control: **an upload that nothing fills beside a host read stays refused**: its list is not
/// `all_fed`, which `events_of` promises of a plan with host reads.
proof fn control_unfilled_beside_a_host_read(out: Seq<PlanEvent>, i: int)
    requires
        0 <= i < out.len(),
        out[i].doing matches Doing::Upload { from, .. } && from is Nothing,
    ensures
        !all_fed(out),
{
}

/// What `one_fill_owner` says of two fills.
pub proof fn lemma_fills_one_owner(out: Seq<PlanEvent>, i: int, j: int)
    requires
        one_fill_owner(out),
        0 <= i < out.len() && 0 <= j < out.len(),
        out[i].doing is Host && out[j].doing is Host,
    ensures
        out[i].owner == out[j].owner,
{
}

/// **The order of two entries**: the later one's event comes later, or the two are on two different
/// devices. Two entries of one event are both on devices, since a host unit has every launch on its
/// one host.
pub proof fn lemma_listed_order(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
    i: int,
    j: int,
)
    requires
        0 <= q < d.plans@.len(),
        events_match(d, q, xs, out),
        0 <= i < j < out.len(),
    ensures
        ({
            let (a, b) = (out[i], out[j]);
            ||| a.unit < b.unit || (a.unit == b.unit && a.local < b.local)
            ||| a.owner is Device && b.owner is Device && owner_device_id(a.owner)
                != owner_device_id(b.owner)
        }),
{
    let (a, b) = (out[i], out[j]);
    assert(may_precede(a, b));
    if a.unit == b.unit && a.local == b.local {
        assert(entry_ok(d, q, a) && entry_ok(d, q, b));
        let ls = event_data(d, q, a.unit as int, a.local as int).launches@;
        let on = |p: PlanEvent|
            match p.doing {
                Doing::Launch { lo, .. } => lo as int,
                _ => 0,
            };
        assert(ls[on(a)].device == owner_device_id(a.owner) && ls[on(b)].device == owner_device_id(
            b.owner,
        ));
    }
}

/// What `host_buffer` says of a listed buffer: its allocation is on a host of the table.
pub proof fn lemma_host_buffer(d: DeploymentData, f: FrameData, b: u64)
    requires
        b < f.buffers@.len(),
        f.buffers@[b as int].alloc < f.allocs@.len(),
        f.allocs@[f.buffers@[b as int].alloc as int].device < d.devices@.len(),
    ensures
        host_buffer(d, f, b) == (
        d.devices@[f.allocs@[f.buffers@[b as int].alloc as int].device as int].kind is Host),
{
}

/// **Where a copy entry writes**: an upload names no host buffer in its writes, a readback names
/// one.
pub proof fn lemma_listed_copy(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
    i: int,
)
    requires
        0 <= q < d.plans@.len(),
        events_match(d, q, xs, out),
        0 <= i < out.len(),
    ensures
        ({
            let (p, f) = (out[i], d.plans@[q].frame);
            let vs = event_data(d, q, p.unit as int, p.local as int).writes@;
            match p.doing {
                Doing::Upload { .. } => forall|v: int, c: int|
                    0 <= v < vs.len() && 0 <= c < vs[v].cells@.len() ==> !host_buffer(
                        d,
                        f,
                        (#[trigger] vs[v].cells@[c]).buffer.0,
                    ),
                Doing::Read { .. } => exists|v: int, c: int|
                    0 <= v < vs.len() && 0 <= c < vs[v].cells@.len() && host_buffer(
                        d,
                        f,
                        (#[trigger] vs[v].cells@[c]).buffer.0,
                    ),
                _ => true,
            }
        }),
{
    let (p, f) = (out[i], d.plans@[q].frame);
    assert(entry_ok(d, q, p));
    let vs = event_data(d, q, p.unit as int, p.local as int).writes@;
    if let Doing::Upload { .. } = p.doing {
        assert forall|v: int, c: int|
            0 <= v < vs.len() && 0 <= c < vs[v].cells@.len() implies !host_buffer(
            d,
            f,
            (#[trigger] vs[v].cells@[c]).buffer.0,
        ) by {
            assert(!host_buffer(d, f, vs[v].cells@[c].buffer.0));
        }
    }
    if let Doing::Read { buffer } = p.doing {
        let (v, c) = choose|v: int, c: int|
            0 <= v < vs.len() && 0 <= c < vs[v].cells@.len() && #[trigger] vs[v].cells@[c].buffer.0
                == buffer;
        assert(host_buffer(d, f, vs[v].cells@[c].buffer.0));
    }
}

/// **Every event of the plan has an entry on each device where it launches**, but for the units
/// that `xs` lists as reads of exit facts.
pub proof fn lemma_every_launch_listed(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
    uj: (int, int),
    x: u64,
) -> (i: int)
    requires
        0 <= q < d.plans@.len(),
        events_match(d, q, xs, out),
        0 <= uj.0 < d.plans@[q].units@.len(),
        d.plans@[q].units@[uj.0].contract.0 < d.contracts@.len(),
        0 <= uj.1 < contract_of(d.den(), q as nat, uj.0).events.len(),
        launched_on(contract_of(d.den(), q as nat, uj.0).events[uj.1], DeviceId(x as nat)),
        forall|k: int| 0 <= k < xs.len() ==> (#[trigger] xs[k]).0 != uj.0,
    ensures
        0 <= i < out.len() && out[i].unit == uj.0 && out[i].local == uj.1 && owner_device_id(
            out[i].owner,
        ) == x,
{
    let (u, j) = uj;
    lemma_unit_contract(d, q, u);
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    lemma_contract_den(k);
    let e = event_data(d, q, u, j);
    assert(e == k.events@[j]);
    lemma_event_den(e);
    let l = choose|l: int|
        0 <= l < e.den().launches.len() && (#[trigger] e.den().launches[l]).device == DeviceId(
            x as nat,
        );
    lemma_launch_den(e.launches@[l]);
    assert(e.launches@[l].device == x);
    assert(!read_unit(xs, u));
    assert(unit_events(d, q, u) == k.events@.len());
    assert(covered(out, u, j, event_data(d, q, u, j).launches@[l].device));
    choose|i: int|
        0 <= i < out.len() && #[trigger] out[i].unit == u && out[i].local == j && owner_device_id(
            out[i].owner,
        ) == x
}

/// The views of event `e` on the host's side of a copy, and those on the other side: a copy to the
/// host (`back`) writes there.
// verus-lint: allow(no-new-open-spec): one choice, in the words of the path's slot counts
pub open spec fn copy_sides(e: EventData, back: bool) -> (Seq<ViewData>, Seq<ViewData>) {
    if back {
        (e.writes@, e.reads@)
    } else {
        (e.reads@, e.writes@)
    }
}

/// **An upload or a readback entry is a copy of the plan** between the entry's device, which is no
/// host, and its buffer, which is on a host.
pub proof fn lemma_entry_copies(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
    i: int,
)
    requires
        0 <= q < d.plans@.len(),
        events_match(d, q, xs, out),
        0 <= i < out.len(),
        out[i].doing is Upload || out[i].doing is Read,
    ensures
        ({
            let (p, f) = (out[i], d.plans@[q].frame);
            let e = event_data(d, q, p.unit as int, p.local as int);
            let b = match p.doing {
                Doing::Upload { buffer, .. } => buffer,
                Doing::Read { buffer } => buffer,
                _ => 0,
            };
            let (host, dev) = copy_sides(e, p.doing is Read);
            &&& p.unit < d.plans@[q].units@.len() && p.local < unit_events(d, q, p.unit as int)
            &&& p.owner matches PlanOwner::Device(x) && copy_on(d, e, x) && x < d.devices@.len()
                && !(d.devices@[x as int].kind is Host)
            &&& only_host_buffer(d, f, host, b) && no_host_buffer(d, f, dev)
            &&& b < f.buffers@.len() && f.buffers@[b as int].alloc < f.allocs@.len()
            &&& f.allocs@[f.buffers@[b as int].alloc as int].device < d.devices@.len()
            &&& d.devices@[f.allocs@[f.buffers@[b as int].alloc as int].device as int].kind is Host
        }),
{
    assert(entry_ok(d, q, out[i]));
}

/// **A copy with a side that names no host buffer is not launched on a host**: one of its ends is
/// on a host and the other is not.
proof fn lemma_copy_off_host(d: DeploymentData, q: int, uj: (int, int), x: u64, back: bool)
    requires
        input_bounds_ok(d) && copies_ok(d),
        0 <= q < d.plans@.len(),
        0 <= uj.0 < d.plans@[q].units@.len() && 0 <= uj.1 < unit_events(d, q, uj.0),
        copy_on(d, event_data(d, q, uj.0, uj.1), x),
        no_host_buffer(d, d.plans@[q].frame, copy_sides(event_data(d, q, uj.0, uj.1), back).1),
    ensures
        !host_index(d, x),
{
    let (u, j) = uj;
    lemma_bounds_unit(d, q, u);
    let (e, f) = (event_data(d, q, u, j), d.plans@[q].frame);
    lemma_peer_one_event(d, d.plans@[q].units@[u].contract.0 as int, j, 0);
    lemma_peer_pointers(d, q, u);
    lemma_upload_off_host(d, q, u);
    if host_index(d, x) {
        assert(host_buffer(d, f, e.reads@[0].cells@[0].buffer.0) && host_buffer(
            d,
            f,
            e.writes@[0].cells@[0].buffer.0,
        ));
    }
}

/// **Every copy of the plan between a device and a host buffer has its entry**: an upload or a
/// readback. `ends`: the device, the buffer, and whether the copy is to the host. The units that
/// `xs` leaves out as reads of exit facts run on a host, so none is such a copy.
pub proof fn lemma_copy_entered(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
    uj: (int, int),
    ends: (u64, u64, bool),
) -> (i: int)
    requires
        input_bounds_ok(d) && copies_ok(d),
        0 <= q < d.plans@.len(),
        events_match(d, q, xs, out) && reads_have_own_hosts(d, q, xs),
        0 <= uj.0 < d.plans@[q].units@.len() && 0 <= uj.1 < unit_events(d, q, uj.0),
        copy_on(d, event_data(d, q, uj.0, uj.1), ends.0),
        only_host_buffer(
            d,
            d.plans@[q].frame,
            copy_sides(event_data(d, q, uj.0, uj.1), ends.2).0,
            ends.1,
        ),
        no_host_buffer(d, d.plans@[q].frame, copy_sides(event_data(d, q, uj.0, uj.1), ends.2).1),
    ensures
        0 <= i < out.len() && out[i].owner == PlanOwner::Device(ends.0),
        ends.2 ==> out[i].doing == (Doing::Read { buffer: ends.1 }),
        !ends.2 ==> (out[i].doing matches Doing::Upload { buffer, .. } && buffer == ends.1),
{
    let ((u, j), (x, _, back)) = (uj, ends);
    let e = event_data(d, q, u, j);
    lemma_copy_off_host(d, q, uj, x, back);
    if read_unit(xs, u) {
        let k = choose|k: int| 0 <= k < xs.len() && #[trigger] xs[k].0 == u;
        lemma_read_of(xs, u, k);
        let h = lemma_read_alone(d, q, xs, u);
        lemma_host_only_first(d, crate::runner::plan_meet::event_at(d, q, u, 0), h);
        assert(j == 0);
        assert(false);
    }
    assert(event_data(d, q, u, j).launches@[0].device == x);
    assert(covered(out, u, j, x));
    let i = choose|i: int|
        0 <= i < out.len() && #[trigger] out[i].unit == u && out[i].local == j && owner_device_id(
            out[i].owner,
        ) == x;
    assert(entry_ok(d, q, out[i]));
    i
}

/// Some view of `vs` touches the host buffer that they name.
proof fn lemma_views_touch(d: DeploymentData, f: FrameData, vs: Seq<ViewData>, b: u64) -> (v: int)
    requires
        only_host_buffer(d, f, vs, b),
    ensures
        0 <= v < vs.len() && view_touches(vs[v].den(), BufferId(b as nat)),
{
    let (v, c) = choose|v: int, c: int|
        0 <= v < vs.len() && 0 <= c < vs[v].cells@.len() && #[trigger] vs[v].cells@[c].buffer.0
            == b;
    let w = vs[v].den();
    assert(w.cells.len() == vs[v].cells@.len() && w.cells[c] == vs[v].cells@[c].den()) by {
        reveal(ViewData::den);
    }
    assert(w.cells[c].buffer == BufferId(b as nat));
    assert(cells_touch(w.cells, BufferId(b as nat)));
    v
}

/// Event `by` of plan `q` runs on a host and touches each host buffer that event `at` touches.
#[verifier::opaque]
pub open spec fn fed_by_host(d: Deployment, q: nat, at: (int, int), by: (int, int)) -> bool {
    &&& plan_event(d, q, by.0, by.1) && contract_of(d, q, by.0).events[by.1].launches.len() > 0
    &&& is_host(d.devices, contract_of(d, q, by.0).events[by.1].launches[0].device)
    &&& forall|b: BufferId|
        #![trigger event_touches(contract_of(d, q, at.0).events[at.1], b)]
        #![trigger buffer_device(d.plans[q as int].frame, b)]
        event_touches(contract_of(d, q, at.0).events[at.1], b) && is_host(
            d.devices,
            buffer_device(d.plans[q as int].frame, b),
        ) ==> event_touches(contract_of(d, q, by.0).events[by.1], b)
}

/// What `fed_by_host` says of one buffer.
pub proof fn lemma_fed_touches(d: Deployment, q: nat, at: (int, int), by: (int, int), b: BufferId)
    requires
        fed_by_host(d, q, at, by),
        event_touches(contract_of(d, q, at.0).events[at.1], b) && is_host(
            d.devices,
            buffer_device(d.plans[q as int].frame, b),
        ),
    ensures
        event_touches(contract_of(d, q, by.0).events[by.1], b),
{
    reveal(fed_by_host);
}

/// **A host unit of the plan touches what an upload entry reads on the host**: entry `n`, which the
/// pairing names, is an event on a host, and it touches each host buffer that the upload touches.
pub proof fn lemma_upload_fed(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
    i: int,
) -> (n: int)
    requires
        copies_ok(d),
        0 <= q < d.plans@.len(),
        events_match(d, q, xs, out) && pairs_ok(out),
        0 <= i < out.len(),
        out[i].doing matches Doing::Upload { from, .. } && from is Unit,
    ensures
        0 <= n < i && fed_by_host(
            d.den(),
            q as nat,
            (out[i].unit as int, out[i].local as int),
            (out[n].unit as int, out[n].local as int),
        ),
{
    let (dd, f) = (d.den(), d.den().plans[q].frame);
    let (u, j) = (out[i].unit as int, out[i].local as int);
    let buffer = out[i].doing->Upload_buffer;
    let n = out[i].doing->Upload_from->Unit_event as int;
    assert(fill_feeds(out, n, buffer as int, i));
    lemma_plan_den(d.plans@[q]);
    lemma_listed_event(d, q, xs, out, i);
    lemma_listed_event(d, q, xs, out, n);
    lemma_entry_copies(d, q, xs, out, i);
    lemma_listed_work(d, q, xs, out, n);
    assert(entry_ok(d, q, out[i]) && entry_ok(d, q, out[n]));
    let hb = BufferId(buffer as nat);
    let (x, y) = (
        event_data(d, q, u, j),
        event_data(d, q, out[n].unit as int, out[n].local as int),
    );
    let (e, h) = (x.den(), y.den());
    lemma_event_den(x);
    lemma_event_den(y);
    assert(event_touches(h, hb)) by {
        let v = lemma_views_touch(d, d.plans@[q].frame, y.writes@, buffer);
        assert(h.writes[v] == y.writes@[v].den());
    }
    lemma_launch_den(y.launches@[0]);
    assert(h.launches[0] == y.launches@[0].den());
    lemma_unit_contract(d, q, u);
    lemma_contract_den(d.contracts@[d.plans@[q].units@[u].contract.0 as int]);
    let ends = lemma_peer_ends(d, q, u, j, 0);
    lemma_launch_den(x.launches@[0]);
    assert(e.launches[0] == x.launches@[0].den());
    assert(hb == ends.0) by {
        let v = lemma_views_touch(d, d.plans@[q].frame, x.reads@, buffer);
        assert(e.reads[v] == x.reads@[v].den());
    }
    assert(is_host(dd.devices, buffer_device(f, hb))) by {
        reveal(FrameData::den);
        let on =
            d.plans@[q].frame.allocs@[d.plans@[q].frame.buffers@[buffer as int].alloc as int].device;
        assert(dd.devices[on as int] == d.devices@[on as int].den());
    }
    assert forall|b: BufferId| #[trigger]
        event_touches(e, b) && is_host(dd.devices, buffer_device(f, b)) implies event_touches(
        h,
        b,
    ) by {
        if b != hb {
            let v = choose|v: int|
                0 <= v < e.writes.len() && view_touches(#[trigger] e.writes[v], b);
            assert(b == ends.1);
        }
    }
    reveal(fed_by_host);
    n
}

/// **What an upload that no host unit feeds says of its plan**, when no host read stands beside the
/// list: no event of the plan runs on a host, and the upload reads a host buffer that it does not
/// write.
pub proof fn lemma_unfed_alone(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
    i: int,
) -> (b: BufferId)
    requires
        input_bounds_ok(d) && copies_ok(d),
        0 <= q < d.plans@.len(),
        events_match(d, q, xs, out) && pairs_ok(out) && xs.len() == 0,
        0 <= i < out.len(),
        out[i].doing matches Doing::Upload { from, .. } && from is Nothing,
    ensures
        ({
            let f = d.den().plans[q].frame;
            let e = contract_of(d.den(), q as nat, out[i].unit as int).events[out[i].local as int];
            &&& plan_event(d.den(), q as nat, out[i].unit as int, out[i].local as int)
            &&& event_touches(e, b) && !event_writes_buffer(e, b)
            &&& f.buffers.contains_key(b) && is_host(d.den().devices, buffer_device(f, b))
        }),
        forall|u: int, j: int|
            #![trigger contract_of(d.den(), q as nat, u).events[j]]
            plan_event(d.den(), q as nat, u, j) && contract_of(
                d.den(),
                q as nat,
                u,
            ).events[j].launches.len() > 0 ==> !is_host(
                d.den().devices,
                contract_of(d.den(), q as nat, u).events[j].launches[0].device,
            ),
{
    let (dd, f) = (d.den(), d.den().plans[q].frame);
    let (u, j) = (out[i].unit as int, out[i].local as int);
    let buffer = out[i].doing->Upload_buffer;
    let hb = BufferId(buffer as nat);
    assert(copies_alone(out));
    lemma_plan_den(d.plans@[q]);
    lemma_listed_event(d, q, xs, out, i);
    lemma_entry_copies(d, q, xs, out, i);
    let x = event_data(d, q, u, j);
    let e = x.den();
    lemma_event_den(x);
    lemma_launch_den(x.launches@[0]);
    assert(e.launches[0] == x.launches@[0].den());
    lemma_bounds_unit(d, q, u);
    lemma_unit_contract(d, q, u);
    lemma_contract_den(d.contracts@[d.plans@[q].units@[u].contract.0 as int]);
    let ends = lemma_peer_ends(d, q, u, j, 0);
    assert(event_touches(e, hb) && hb == ends.0) by {
        let v = lemma_views_touch(d, d.plans@[q].frame, x.reads@, buffer);
        assert(e.reads[v] == x.reads@[v].den());
    }
    assert(f.buffers.contains_key(hb) && is_host(dd.devices, buffer_device(f, hb))) by {
        reveal(FrameData::den);
        let on =
            d.plans@[q].frame.allocs@[d.plans@[q].frame.buffers@[buffer as int].alloc as int].device;
        assert(dd.devices[on as int] == d.devices@[on as int].den());
    }
    let card = x.launches@[0].device;
    assert(!is_host(dd.devices, DeviceId(card as nat))) by {
        assert(dd.devices[card as int] == d.devices@[card as int].den());
    }
    if event_writes_buffer(e, hb) {
        reveal(event_writes_buffer);
        let k = choose|k: int|
            0 <= k < e.writes.len() && cells_in(#[trigger] e.writes[k].write_units, hb);
        assert(cells_touch(e.writes[k].write_units, hb));
        assert(view_touches(e.writes[0], hb));
        assert(hb == ends.1);
    }
    assert forall|u2: int, j2: int|
        #![trigger contract_of(dd, q as nat, u2).events[j2]]
        plan_event(dd, q as nat, u2, j2) && contract_of(dd, q as nat, u2).events[j2].launches.len()
            > 0 implies !is_host(
        dd.devices,
        contract_of(dd, q as nat, u2).events[j2].launches[0].device,
    ) by {
        lemma_bounds_unit(d, q, u2);
        lemma_unit_contract(d, q, u2);
        lemma_contract_den(d.contracts@[d.plans@[q].units@[u2].contract.0 as int]);
        let y = event_data(d, q, u2, j2);
        lemma_event_den(y);
        lemma_launch_den(y.launches@[0]);
        let on = y.launches@[0].device;
        assert(contract_of(dd, q as nat, u2).events[j2] == y.den() && y.den().launches[0]
            == y.launches@[0].den());
        assert(launched_on(y.den(), DeviceId(on as nat)));
        let n = lemma_every_launch_listed(d, q, xs, out, (u2, j2), on);
        assert(out[n].doing is Upload || out[n].doing is Read);
        lemma_entry_copies(d, q, xs, out, n);
        assert(dd.devices[on as int] == d.devices@[on as int].den());
    }
    hb
}

/// Nothing of `s` passes `p`: the filter is empty.
proof fn lemma_filter_none(s: Seq<int>, p: spec_fn(int) -> bool)
    requires
        forall|i: int| 0 <= i < s.len() ==> !p(#[trigger] s[i]),
    ensures
        s.filter(p) == Seq::<int>::empty(),
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        assert(!p(s[s.len() - 1]));
        assert forall|i: int| 0 <= i < s.drop_last().len() implies !p(
            #[trigger] s.drop_last()[i],
        ) by {
            assert(s.drop_last()[i] == s[i]);
        }
        lemma_filter_none(s.drop_last(), p);
    }
}

/// All of `s` passes `p`: the filter keeps it.
proof fn lemma_filter_all(s: Seq<int>, p: spec_fn(int) -> bool)
    requires
        forall|i: int| 0 <= i < s.len() ==> p(#[trigger] s[i]),
    ensures
        s.filter(p) == s,
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        assert(p(s[s.len() - 1]));
        assert forall|i: int| 0 <= i < s.drop_last().len() implies p(
            #[trigger] s.drop_last()[i],
        ) by {
            assert(s.drop_last()[i] == s[i]);
        }
        lemma_filter_all(s.drop_last(), p);
        assert(s.drop_last().push(s.last()) =~= s);
    } else {
        assert(s.filter(p) =~= s);
    }
}

/// **The launches of one device, when they are the run `lo..hi`**, are that run in order.
pub(crate) proof fn lemma_slice_launches(ls: Seq<LaunchData>, lo: int, hi: int, x: u64)
    requires
        0 <= lo <= hi <= ls.len(),
        forall|l: int| 0 <= l < ls.len() ==> ((lo <= l < hi) <==> (#[trigger] ls[l]).device == x),
    ensures
        launches_on(launches_den(ls), DeviceId(x as nat)) == Seq::new(
            (hi - lo) as nat,
            |t: int| lo + t,
        ),
{
    let all = launches_den(ls);
    let p = |i: int| all[i].device == DeviceId(x as nat);
    let n = ls.len() as int;
    assert forall|l: int| 0 <= l < n implies #[trigger] p(l) == (lo <= l < hi) by {
        lemma_launch_den(ls[l]);
        assert(all[l] == ls[l].den());
    }
    let (a, b, c) = (
        Seq::new(lo as nat, |i: int| i),
        Seq::new((hi - lo) as nat, |t: int| lo + t),
        Seq::new((n - hi) as nat, |t: int| hi + t),
    );
    let whole = Seq::new(all.len(), |i: int| i);
    assert(whole =~= (a + b) + c);
    lemma_filter_none(a, p);
    lemma_filter_all(b, p);
    lemma_filter_none(c, p);
    Seq::filter_distributes_over_add(a, b, p);
    Seq::filter_distributes_over_add(a + b, c, p);
    assert(whole.filter(p) =~= b);
}

} // verus!
