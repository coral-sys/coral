//! **What `submit_record` asks of a record's list, from how the list was made**: the events in
//! order, each on an owner of the sides with what it reads and writes there, and each host unit
//! bound at the record's arguments (`events_in_order`, `works_fit`, `hosts_bind`). The three are
//! closed here, so the builder of a list, in another crate, has them from these lemmas alone.
//!
//! A list is made of the plan's events at one frame, one item an event ([`WorkListInputs`],
//! `list_made`). It may be the plan's own list or the one with each GPU's launches together: both
//! are the plan's (`events_match`), with fills and uploads paired (`pairs_ok`).
use super::*;
use crate::host_units::PlanRead;
use crate::runner::event_work::SideIndices;
#[cfg(verus_keep_ghost)]
use crate::runner::{
    copy_ranges::copies,
    entries::lemma_launches_on_range,
    event_work::{copy_at, maps_owner, work_right, SessionInput},
    plan_events::listed::{
        lemma_fills_one_owner, lemma_host_buffer, lemma_listed_copy, lemma_listed_event,
        lemma_listed_order, lemma_listed_work, lemma_upload_filled,
    },
    plan_events::{
        event_data, events_match, lemma_event_parts, one_fill_owner, pairs_ok, owner_device_id,
        Doing as PlanDoing, PlanOwner, UploadFrom,
    },
    side_indices::{device_ids, host_ids, ids_mapped, indices_right},
};
use crate::runner::plan_events::PlanEvent;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    bounds::{input_bounds_ok, lemma_bounds_unit},
    data::{ArgData, EventData, FrameData},
    facts::lemma_launch_den,
    ids::BufferIx,
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::{
    copy::{
        copies_ok,
        peer_writes::{lemma_peer_one_event, lemma_peer_one_write, lemma_peer_pointers},
    },
    devices::lemma_plan_den,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{frame_args, is_device, pack_denotation};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, is_host};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, BufferId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{received, SlotWord};

verus! {

/// What a record's list was made of.
pub ghost struct WorkListInputs<B: Backend> {
    /// The deployment's plans.
    pub d: DeploymentData,
    /// The plan.
    pub q: int,
    /// Its units that read exit facts, which have no event.
    pub reads: Seq<PlanRead>,
    /// Its events, in the order of the list.
    pub pe: Seq<PlanEvent>,
    /// The sides that the record goes to.
    pub s: Sides<B>,
    /// How many host units the session has.
    pub n: nat,
    /// The record's final frame, and the sides' owners by device index.
    pub at: (InvocationFrame, SideIndices),
}

/// Item `i` is event `i` at the frame, with `e` from the session: an upload's slot is the one that
/// its fill leaves; a host unit is one of the session's, and its bytes are of this session, on the
/// unit's own owner.
#[verifier::opaque]
pub open spec fn item_made<B: Backend>(
    m: WorkListInputs<B>,
    ws: Seq<EventWork>,
    i: int,
    e: SessionInput,
) -> bool {
    &&& work_right(m.d, m.q, m.pe, i, (m.at.0, m.at.1, e), ws[i])
    &&& match e {
        // A copy's kept slot is the range that `work_right` says it copies to or from.
        SessionInput::Nothing | SessionInput::Kept { .. } => true,
        SessionInput::Slot { from } => m.pe[i].doing matches PlanDoing::Upload {
            from: UploadFrom::Unit { event },
            ..
        } && event < i && (ws[event as int].work matches Doing::Host { dst, .. } && dst == from),
        SessionInput::Host { unit, from, .. } => unit < m.n && from.sid() == m.s.sid()
            && from.range().device() == DeviceId(owner_device_id(m.pe[i].owner) as nat),
    }
}

/// Item `i` is made of its event, with something from the session.
#[verifier::opaque]
pub open spec fn item_is_made<B: Backend>(
    m: WorkListInputs<B>,
    ws: Seq<EventWork>,
    i: int,
) -> bool {
    exists|e: SessionInput| #[trigger] item_made(m, ws, i, e)
}

/// **The list has one item for each event, and each is made of its event.**
#[verifier::opaque]
pub open spec fn list_made<B: Backend>(m: WorkListInputs<B>, ws: Seq<EventWork>) -> bool {
    ws.len() == m.pe.len() && forall|i: int| 0 <= i < ws.len() ==> #[trigger] item_is_made(m, ws, i)
}

// ---------------------------------------------------------------- One item and its owner
/// Item `i` is made of its event, with the `SessionInput` it was made with.
proof fn lemma_item<B: Backend>(m: WorkListInputs<B>, ws: Seq<EventWork>, i: int) -> (e:
    SessionInput<'static>)
    requires
        list_made(m, ws),
        0 <= i < ws.len(),
    ensures
        ws.len() == m.pe.len(),
        item_made(m, ws, i, e),
        work_right(m.d, m.q, m.pe, i, (m.at.0, m.at.1, e), ws[i]),
{
    reveal(list_made);
    reveal(item_is_made);
    reveal(item_made);
    assert(item_is_made(m, ws, i));
    choose|e: SessionInput| #[trigger] item_made(m, ws, i, e)
}

/// Item `i` is of its event, on its event's owner, and does what the event does.
proof fn lemma_item_kind<B: Backend>(m: WorkListInputs<B>, ws: Seq<EventWork>, i: int)
    requires
        list_made(m, ws),
        0 <= i < ws.len(),
    ensures
        ws.len() == m.pe.len(),
        ws[i].unit as int == m.pe[i].unit as int && ws[i].local as int == m.pe[i].local as int,
        maps_owner(m.at.1, m.pe[i].owner, ws[i].owner),
        ws[i].work is Launch <==> m.pe[i].doing is Launch,
        ws[i].work is Upload || ws[i].work is RestoreCopy <==> m.pe[i].doing is Upload,
        ws[i].work is Read || ws[i].work is Keep <==> m.pe[i].doing is Read,
        ws[i].work is Host <==> m.pe[i].doing is Host,
{
    let e = lemma_item(m, ws, i);
    reveal(work_right);
}

/// Owner `r`, to which the maps take the plan's owner `p`, is one of the sides' devices or hosts,
/// and its id is `p`'s device index.
proof fn lemma_owner_ids<B: Backend>(m: SideIndices, s: Sides<B>, p: PlanOwner, r: LogOwner)
    requires
        indices_right(m, s),
        maps_owner(m, p, r),
    ensures
        match r {
            LogOwner::Device(x) => p is Device && x < s.devices().len()
                && s.devices()[x as int].view().device.0 as u64 == owner_device_id(p),
            LogOwner::Host(x) => p is Host && x < s.hosts().len()
                && s.hosts()[x as int].host().0 as u64 == owner_device_id(p),
        },
{
    reveal(indices_right);
    reveal(maps_owner);
    reveal(ids_mapped);
    lemma_event_parts(arbitrary(), 0, 0, 0, p);
    match r {
        LogOwner::Device(x) => {
            assert(m.devices@[owner_device_id(p) as int] == Some(x));
            assert(device_ids(s)[x as int] == s.devices()[x as int].view().device.0 as u64);
        },
        LogOwner::Host(x) => {
            assert(m.hosts@[owner_device_id(p) as int] == Some(x));
            assert(host_ids(s)[x as int] == s.hosts()[x as int].host().0 as u64);
        },
    }
}

/// Two owners of the plan are the same exactly when their owners in the sides are the same.
proof fn lemma_one_owner<B: Backend>(
    m: SideIndices,
    s: Sides<B>,
    p: (PlanOwner, PlanOwner),
    r: (LogOwner, LogOwner),
)
    requires
        indices_right(m, s),
        maps_owner(m, p.0, r.0),
        maps_owner(m, p.1, r.1),
    ensures
        p.0 == p.1 <==> r.0 == r.1,
        p.0 is Device && p.1 is Device && owner_device_id(p.0) == owner_device_id(p.1) ==> p.0
            == p.1,
{
    lemma_owner_ids(m, s, p.0, r.0);
    lemma_owner_ids(m, s, p.1, r.1);
    lemma_event_parts(arbitrary(), 0, 0, 0, p.0);
    lemma_event_parts(arbitrary(), 0, 0, 0, p.1);
    reveal(maps_owner);
}

/// The device id of an owner of the sides is its plan owner's: the sides' owners are devices and
/// hosts of the table, whose length fits.
proof fn lemma_owner_id<B: Backend>(m: WorkListInputs<B>, p: PlanOwner, r: LogOwner)
    requires
        indices_right(m.at.1, m.s),
        maps_owner(m.at.1, p, r),
        forall|x: int|
            0 <= x < m.s.devices().len() ==> is_device(
                m.d.den(),
                (#[trigger] m.s.devices()[x]).view().device,
            ),
        forall|x: int|
            0 <= x < m.s.hosts().len() ==> is_host(
                m.d.den().devices,
                (#[trigger] m.s.hosts()[x]).host(),
            ),
    ensures
        match r {
            LogOwner::Device(x) => p is Device && x < m.s.devices().len()
                && m.s.devices()[x as int].view().device == DeviceId(owner_device_id(p) as nat),
            LogOwner::Host(x) => p is Host && x < m.s.hosts().len() && m.s.hosts()[x as int].host()
                == DeviceId(owner_device_id(p) as nat),
        },
{
    lemma_owner_ids(m.at.1, m.s, p, r);
    assert(m.d.den().devices.len() == m.d.devices@.len());
    assert(m.d.devices.len() == m.d.devices@.len());
}

// ---------------------------------------------------------------- Order
/// **The list's events are in submission order.**
pub proof fn lemma_made_in_order<B: Backend>(m: WorkListInputs<B>, ws: Seq<EventWork>, k: nat)
    requires
        0 <= m.q < m.d.plans@.len(),
        events_match(m.d, m.q, m.reads, m.pe),
        indices_right(m.at.1, m.s),
        list_made(m, ws),
    ensures
        events_in_order(k, ws),
{
    assert forall|i: int, j: int| 0 <= i < j < ws.len() implies ref_lt(
        #[trigger] occurrence(k, ws[i]),
        #[trigger] occurrence(k, ws[j]),
    ) || (ws[i].owner is Device && ws[j].owner is Device && ws[i].owner != ws[j].owner) by {
        lemma_item_kind(m, ws, i);
        lemma_item_kind(m, ws, j);
        lemma_listed_order(m.d, m.q, m.reads, m.pe, i, j);
        lemma_owner_ids(m.at.1, m.s, m.pe[i].owner, ws[i].owner);
        lemma_owner_ids(m.at.1, m.s, m.pe[j].owner, ws[j].owner);
    }
}

// ---------------------------------------------------------------- A copy's ends
/// **The one launch of a copy event receives the two ranges' addresses and their length.**
pub proof fn lemma_copy_words(
    e: EventData,
    frame: InvocationFrame,
    x: u64,
    to: (DevRange, DevRange),
    m: Mem,
)
    requires
        copy_at(e, frame, x, to.0, to.1),
        e.launches@.len() == 1,
    ensures
        ({
            let words = received(e.launches@[0].den(), frame_args(frame), m);
            &&& words[0] == SlotWord::Ptr(Some(to.0.addr())) && words[1] == SlotWord::Ptr(
                Some(to.1.addr()),
            )
            &&& words[2] == SlotWord::Scalar(Some(to.1.len() as int), 8)
        }),
{
    reveal(copy_at);
    let dev = DeviceId(x as nat);
    let pk = choose|pk: PackIn|
        pk.launches@ == e.launches@ && *pk.frame == frame && #[trigger] copies(pk, dev, to.0, to.1);
    reveal(copies);
    let (ls, args) = pack_denotation(pk);
    let on = launches_on(ls, dev);
    let s = copy_sent(ls[on[0]].digest, seq![(to.0, to.1)]);
    assert(packs(ls, dev, args, m, seq![s]));
    assert(ls.len() == 1 && ls[0] == e.launches@[0].den());
    lemma_launches_on_range(ls, dev);
    assert(on[0] == 0);
    reveal(packs);
    assert(seq![s][0] == s);
    reveal(copy_sent);
    assert(s.words == received(ls[0], args, m));
}

/// A pointer word lies on the device of the buffer that it points into. `to` is the buffer and the
/// address.
proof fn lemma_word_device(
    d: DeploymentData,
    q: int,
    args: Args,
    l: LaunchData,
    i: int,
    to: (BufferIx, Addr),
    m: Mem,
)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, args),
        0 <= i < l.args@.len(),
        l.args@[i] matches ArgData::Ptr { buffer, .. } && buffer == to.0,
        to.0.0 < d.plans@[q].frame.buffers@.len(),
        d.plans@[q].frame.buffers@[to.0.0 as int].alloc < d.plans@[q].frame.allocs@.len(),
        received(l.den(), args, m)[i] == SlotWord::Ptr(Some(to.1)),
    ensures
        to.1.device == DeviceId(
            d.plans@[q].frame.allocs@[d.plans@[q].frame.buffers@[to.0.0 as int].alloc as int].device as nat,
        ),
{
    let f = d.plans@[q].frame;
    let id = BufferId(to.0.0 as nat);
    lemma_plan_den(d.plans@[q]);
    assert(d.den().plans[q].frame == f.den());
    assert(f.den().buffers.contains_key(id) && f.den().allocs[f.den().buffers[id].alloc].device
        == DeviceId(f.allocs@[f.buffers@[to.0.0 as int].alloc as int].device as nat)) by {
        reveal(FrameData::den);
    }
    assert(args.base[id].device == f.den().allocs[f.den().buffers[id].alloc].device);
    reveal(LaunchData::den);
    reveal(received);
}

/// **The GPU's side of a copy lies on that GPU**: an upload writes its owner's device, a readback
/// reads it.
proof fn lemma_copy_side<B: Backend>(m: WorkListInputs<B>, i: int, src: DevRange, dst: DevRange)
    requires
        0 <= m.q < m.d.plans@.len() && input_bounds_ok(m.d) && copies_ok(m.d),
        events_match(m.d, m.q, m.reads, m.pe),
        args_ok(m.d.den(), m.q as nat, frame_args(m.at.0)),
        0 <= i < m.pe.len(),
        m.pe[i].doing is Upload || m.pe[i].doing is Read,
        copy_at(
            event_data(m.d, m.q, m.pe[i].unit as int, m.pe[i].local as int),
            m.at.0,
            owner_device_id(m.pe[i].owner),
            src,
            dst,
        ),
    ensures
        m.pe[i].doing is Upload ==> dst.device() == DeviceId(owner_device_id(m.pe[i].owner) as nat),
        m.pe[i].doing is Read ==> src.device() == DeviceId(owner_device_id(m.pe[i].owner) as nat),
{
    let (d, q, p) = (m.d, m.q, m.pe[i]);
    let (u, j, f) = (p.unit as int, p.local as int, d.plans@[q].frame);
    let args = frame_args(m.at.0);
    let mem: Mem = arbitrary();
    lemma_copy_event(m, i);
    let e = event_data(d, q, u, j);
    let l = e.launches@[0];
    lemma_peer_pointers(d, q, u);
    lemma_copy_words(e, m.at.0, owner_device_id(p.owner), (src, dst), mem);
    let (r, w) = (e.reads@[0].cells@[0].buffer, e.writes@[0].cells@[0].buffer);
    lemma_word_device(d, q, args, l, 0, (r, src.addr()), mem);
    lemma_word_device(d, q, args, l, 1, (w, dst.addr()), mem);
    lemma_copy_write_side(m, i);
}

/// The event of a copy is the only event of its contract: one launch, on its owner's device.
proof fn lemma_copy_event<B: Backend>(m: WorkListInputs<B>, i: int)
    requires
        0 <= m.q < m.d.plans@.len() && input_bounds_ok(m.d) && copies_ok(m.d),
        events_match(m.d, m.q, m.reads, m.pe),
        0 <= i < m.pe.len(),
        m.pe[i].doing is Upload || m.pe[i].doing is Read,
    ensures
        ({
            let (p, d) = (m.pe[i], m.d);
            let (e, c) = (
                event_data(d, m.q, p.unit as int, p.local as int),
                d.plans@[m.q].units@[p.unit as int].contract.0,
            );
            &&& p.unit < d.plans@[m.q].units@.len() && c < d.contracts@.len() && p.local == 0
            &&& d.contracts@[c as int].events@.len() == 1 && e == d.contracts@[c as int].events@[0]
            &&& e.launches@.len() == 1 && e.launches@[0].device == owner_device_id(p.owner)
                && e.launches@[0].peer is Some
        }),
{
    let (d, q, p) = (m.d, m.q, m.pe[i]);
    lemma_listed_event(d, q, m.reads, m.pe, i);
    lemma_listed_work(d, q, m.reads, m.pe, i);
    lemma_plan_den(d.plans@[q]);
    lemma_bounds_unit(d, q, p.unit as int);
    lemma_event_parts(d, q, p.unit as int, p.local as int, p.owner);
    coral_plan_devices::devices::lemma_unit_contract(d, q, p.unit as int);
    let c = d.plans@[q].units@[p.unit as int].contract.0 as int;
    coral_plan_devices::devices::lemma_contract_den(d.contracts@[c]);
    lemma_peer_one_event(d, c, p.local as int, 0);
}

/// An upload's written buffer is not on its peer, the host, and a readback's is not on its device:
/// an upload writes no host buffer, a readback writes one.
proof fn lemma_copy_write_side<B: Backend>(m: WorkListInputs<B>, i: int)
    requires
        0 <= m.q < m.d.plans@.len() && input_bounds_ok(m.d) && copies_ok(m.d),
        events_match(m.d, m.q, m.reads, m.pe),
        0 <= i < m.pe.len(),
        m.pe[i].doing is Upload || m.pe[i].doing is Read,
    ensures
        ({
            let (p, f) = (m.pe[i], m.d.plans@[m.q].frame);
            let e = event_data(m.d, m.q, p.unit as int, p.local as int);
            let y =
                f.allocs@[f.buffers@[e.writes@[0].cells@[0].buffer.0 as int].alloc as int].device;
            &&& p.doing is Upload ==> Some(y) != e.launches@[0].peer
            &&& p.doing is Read ==> y != e.launches@[0].device
        }),
{
    let (d, q, p) = (m.d, m.q, m.pe[i]);
    let f = d.plans@[q].frame;
    lemma_copy_event(m, i);
    let e = event_data(d, q, p.unit as int, p.local as int);
    lemma_peer_one_write(d, q, p.unit as int);
    lemma_listed_event(d, q, m.reads, m.pe, i);
    lemma_listed_work(d, q, m.reads, m.pe, i);
    lemma_listed_copy(d, q, m.reads, m.pe, i);
    let b = e.writes@[0].cells@[0].buffer.0;
    lemma_host_buffer(d, f, b);
    let x = owner_device_id(p.owner);
    assert(d.den().devices[x as int] == d.devices@[x as int].den());
}

// ---------------------------------------------------------------- The fit
/// What `lemma_made_fits` asks of the list and its sides, for its parts.
spec fn fits_given<B: Backend>(m: WorkListInputs<B>, ws: Seq<EventWork>) -> bool {
    &&& 0 <= m.q < m.d.plans@.len() && input_bounds_ok(m.d) && copies_ok(m.d)
    &&& events_match(m.d, m.q, m.reads, m.pe) && pairs_ok(m.pe) && one_fill_owner(m.pe)
    &&& args_ok(m.d.den(), m.q as nat, frame_args(m.at.0))
    &&& indices_right(m.at.1, m.s)
    &&& forall|x: int|
        0 <= x < m.s.devices().len() ==> is_device(
            m.d.den(),
            (#[trigger] m.s.devices()[x]).view().device,
        )
    &&& forall|x: int|
        0 <= x < m.s.hosts().len() ==> is_host(
            m.d.den().devices,
            (#[trigger] m.s.hosts()[x]).host(),
        )
    &&& list_made(m, ws)
}

/// Between a fill and its upload no other fill is for that GPU, and no other upload is on it.
#[verifier::opaque]
spec fn slots_alone(pe: Seq<PlanEvent>) -> bool {
    forall|k: int, j: int|
        #![trigger pe[k], pe[j]]
        0 <= k < pe.len() && (pe[k].doing matches PlanDoing::Host { feeds, .. } && k < j < feeds
            < pe.len()) ==> {
            let up = pe[pe[k].doing->Host_feeds as int].owner;
            &&& pe[j].doing matches PlanDoing::Host { feeds, .. } ==> feeds < pe.len()
                ==> pe[feeds as int].owner != up
            &&& pe[j].doing is Upload ==> pe[j].owner != up
        }
}

/// A fill is on the home host of the GPU that it feeds.
#[verifier::opaque]
spec fn fills_home<B: Backend>(m: WorkListInputs<B>) -> bool {
    forall|k: int, x: int|
        #![trigger m.pe[k], m.s.devices()[x]]
        0 <= k < m.pe.len() && 0 <= x < m.s.devices().len() && (
        m.pe[k].doing matches PlanDoing::Host { feeds, .. } && feeds < m.pe.len()
            && m.s.devices()[x].view().device == DeviceId(
            owner_device_id(m.pe[feeds as int].owner) as nat,
        )) ==> m.s.devices()[x].view().host == DeviceId(owner_device_id(m.pe[k].owner) as nat)
}

/// A fill's item is for the GPU that its event feeds.
proof fn lemma_fill_dev<B: Backend>(m: WorkListInputs<B>, ws: Seq<EventWork>, j: int)
    requires
        list_made(m, ws),
        0 <= j < ws.len(),
        ws[j].work is Host,
    ensures
        ws.len() == m.pe.len(),
        ws[j].work matches Doing::Host { dev, .. } && m.pe[j].doing matches PlanDoing::Host {
            feeds,
            ..
        } && feeds < m.pe.len() && maps_owner(
            m.at.1,
            m.pe[feeds as int].owner,
            LogOwner::Device(dev),
        ),
{
    let e = lemma_item(m, ws, j);
    reveal(work_right);
}

/// A host unit's item: on a host, the home of the GPU it fills, one of the session's units, with
/// bytes of that owner.
proof fn lemma_host_fits<B: Backend>(m: WorkListInputs<B>, ws: Seq<EventWork>, i: int)
    requires
        fits_given(m, ws),
        fills_home(m),
        0 <= i < ws.len(),
        ws[i].work is Host,
    ensures
        ws[i].work matches Doing::Host { dev, unit, from, .. }
            && ws[i].owner matches LogOwner::Host(j) && j < m.s.hosts().len() && dev
            < m.s.devices().len() && m.s.hosts()[j as int].host()
            == m.s.devices()[dev as int].view().host && unit < m.n && from.sid() == m.s.sid()
            && from.range().device() == m.s.devices()[dev as int].view().host,
{
    let e = lemma_item(m, ws, i);
    lemma_item_kind(m, ws, i);
    lemma_fill_dev(m, ws, i);
    lemma_listed_work(m.d, m.q, m.reads, m.pe, i);
    lemma_owner_id(m, m.pe[i].owner, ws[i].owner);
    if let Doing::Host { dev, .. } = ws[i].work {
        let feeds = m.pe[i].doing->Host_feeds;
        lemma_owner_id(m, m.pe[feeds as int].owner, LogOwner::Device(dev));
        assert(m.s.devices()[dev as int].view().host == DeviceId(
            owner_device_id(m.pe[i].owner) as nat,
        )) by {
            reveal(fills_home);
            assert(m.pe[i] == m.pe[i]);
        }
    }
    crate::runner::event_work::lemma_host_work(m.d, m.q, m.pe, i, (m.at.0, m.at.1, e), ws[i]);
    reveal(item_made);
}

/// An upload's slot is the one that its fill left, and nothing between the two takes it.
proof fn lemma_upload_filled_by<B: Backend>(
    m: WorkListInputs<B>,
    ws: Seq<EventWork>,
    i: int,
    d: usize,
)
    requires
        fits_given(m, ws),
        slots_alone(m.pe),
        0 <= i < ws.len(),
        ws[i].owner == LogOwner::Device(d),
        ws[i].work is Upload,
    ensures
        ws[i].work matches Doing::Upload { fill, .. } && fill_ok(ws, i, d, fill as int),
{
    let e = lemma_item(m, ws, i);
    lemma_item_kind(m, ws, i);
    reveal(work_right);
    reveal(item_made);
    reveal(copy_at);
    lemma_upload_filled(m.pe, i);
    let fill = ws[i].work->Upload_fill as int;
    let dst = ws[i].work->Upload_dst;
    lemma_fill_dev(m, ws, fill);
    let up = m.pe[i].owner;
    lemma_one_owner(
        m.at.1,
        m.s,
        (up, up),
        (ws[i].owner, LogOwner::Device(ws[fill].work->Host_dev)),
    );
    assert forall|j: int| fill < j < i implies !(#[trigger] ws[j].work matches Doing::Host {
        dev,
        ..
    } && dev == d) && !(ws[j].owner == LogOwner::Device(d) && ws[j].work is Upload) by {
        lemma_item_kind(m, ws, j);
        assert(m.pe[fill].doing is Host && m.pe[j] == m.pe[j]);
        reveal(slots_alone);
        if ws[j].work is Host {
            lemma_fill_dev(m, ws, j);
            let feeds = m.pe[j].doing->Host_feeds;
            lemma_one_owner(
                m.at.1,
                m.s,
                (up, m.pe[feeds as int].owner),
                (ws[i].owner, LogOwner::Device(ws[j].work->Host_dev)),
            );
        } else {
            lemma_one_owner(m.at.1, m.s, (up, m.pe[j].owner), (ws[i].owner, ws[j].owner));
        }
    }
}

/// A device's item: on an owner of the sides, and a copy's side of the GPU is on it.
proof fn lemma_device_fits<B: Backend>(m: WorkListInputs<B>, ws: Seq<EventWork>, i: int)
    requires
        fits_given(m, ws),
        slots_alone(m.pe),
        0 <= i < ws.len(),
        !(ws[i].work is Host),
    ensures
        ws[i].owner matches LogOwner::Device(d) && d < m.s.devices().len() && match ws[i].work {
            Doing::Upload { dst, fill } => dst.device() == m.s.devices()[d as int].view().device
                && fill_ok(ws, i, d, fill as int),
            Doing::Read { src, dst } => src.device() == m.s.devices()[d as int].view().device
                && dst.len() == src.len(),
            Doing::Keep { src, dst } => src.device() == m.s.devices()[d as int].view().device
                && dst.len() == src.len(),
            Doing::RestoreCopy { src, dst } => dst.device() == m.s.devices()[d as int].view().device
                && dst.len() == src.len(),
            _ => true,
        },
{
    let e = lemma_item(m, ws, i);
    lemma_item_kind(m, ws, i);
    lemma_listed_work(m.d, m.q, m.reads, m.pe, i);
    lemma_owner_id(m, m.pe[i].owner, ws[i].owner);
    match ws[i].work {
        Doing::Upload { dst, .. } => {
            let src = lemma_upload_copy(m, ws, i, e);
            lemma_copy_side(m, i, src, dst);
            lemma_upload_filled_by(m, ws, i, ws[i].owner->Device_0);
        },
        Doing::Read { src, dst } | Doing::Keep { src, dst } | Doing::RestoreCopy { src, dst } => {
            reveal(work_right);
            assert(src.len() == dst.len()) by {
                reveal(copy_at);
            }
            lemma_copy_side(m, i, src, dst);
        },
        _ => {},
    }
}

/// An upload's item is its event's copy, out of some range.
proof fn lemma_upload_copy<B: Backend>(
    m: WorkListInputs<B>,
    ws: Seq<EventWork>,
    i: int,
    e: SessionInput,
) -> (src: DevRange)
    requires
        0 <= i < ws.len(),
        work_right(m.d, m.q, m.pe, i, (m.at.0, m.at.1, e), ws[i]),
        ws[i].work is Upload,
    ensures
        copy_at(
            event_data(m.d, m.q, m.pe[i].unit as int, m.pe[i].local as int),
            m.at.0,
            owner_device_id(m.pe[i].owner),
            src,
            ws[i].work->Upload_dst,
        ),
{
    reveal(work_right);
    e->Slot_from
}

/// **The list fits the sides**: each event on its owner, each copy between its GPU and a slot, each
/// host unit on the home host of the GPU that it fills.
///
/// Two facts of the plan's list come from checks at open. Between a fill and its upload no other
/// fill is for that GPU and no other upload is on it, since the runner takes a GPU's slots from the
/// top. And a fill runs on the home host of the GPU that it feeds.
pub proof fn lemma_made_fits<B: Backend>(m: WorkListInputs<B>, ws: Seq<EventWork>)
    requires
        0 <= m.q < m.d.plans@.len() && input_bounds_ok(m.d) && copies_ok(m.d),
        events_match(m.d, m.q, m.reads, m.pe) && pairs_ok(m.pe) && one_fill_owner(m.pe),
        args_ok(m.d.den(), m.q as nat, frame_args(m.at.0)),
        indices_right(m.at.1, m.s),
        forall|x: int|
            0 <= x < m.s.devices().len() ==> is_device(
                m.d.den(),
                (#[trigger] m.s.devices()[x]).view().device,
            ),
        forall|x: int|
            0 <= x < m.s.hosts().len() ==> is_host(
                m.d.den().devices,
                (#[trigger] m.s.hosts()[x]).host(),
            ),
        list_made(m, ws),
        forall|k: int, j: int|
            #![trigger m.pe[k], m.pe[j]]
            0 <= k < m.pe.len() && (m.pe[k].doing matches PlanDoing::Host { feeds, .. } && k < j
                < feeds < m.pe.len()) ==> {
                let up = m.pe[m.pe[k].doing->Host_feeds as int].owner;
                &&& m.pe[j].doing matches PlanDoing::Host { feeds, .. } ==> feeds < m.pe.len()
                    ==> m.pe[feeds as int].owner != up
                &&& m.pe[j].doing is Upload ==> m.pe[j].owner != up
            },
        forall|k: int, x: int|
            #![trigger m.pe[k], m.s.devices()[x]]
            0 <= k < m.pe.len() && 0 <= x < m.s.devices().len() && (
            m.pe[k].doing matches PlanDoing::Host { feeds, .. } && feeds < m.pe.len()
                && m.s.devices()[x].view().device == DeviceId(
                owner_device_id(m.pe[feeds as int].owner) as nat,
            )) ==> m.s.devices()[x].view().host == DeviceId(owner_device_id(m.pe[k].owner) as nat),
    ensures
        works_fit(ws, m.n, m.s),
{
    assert(slots_alone(m.pe)) by {
        reveal(slots_alone);
    }
    assert(fills_home(m)) by {
        reveal(fills_home);
    }
    assert(fits_given(m, ws));
    assert forall|i1: int, i2: int|
        0 <= i1 < ws.len() && 0 <= i2 < ws.len() && (#[trigger] ws[i1]).work is Host && (
        #[trigger] ws[i2]).work is Host implies ws[i1].owner == ws[i2].owner by {
        lemma_item_kind(m, ws, i1);
        lemma_item_kind(m, ws, i2);
        lemma_fills_one_owner(m.pe, i1, i2);
        lemma_one_owner(
            m.at.1,
            m.s,
            (m.pe[i1].owner, m.pe[i2].owner),
            (ws[i1].owner, ws[i2].owner),
        );
    }
    assert forall|i: int| 0 <= i < ws.len() implies match (#[trigger] ws[i]).work {
        Doing::Host { dev, unit, from, .. } => ws[i].owner matches LogOwner::Host(j) && j
            < m.s.hosts().len() && dev < m.s.devices().len() && m.s.hosts()[j as int].host()
            == m.s.devices()[dev as int].view().host && unit < m.n && from.sid() == m.s.sid()
            && from.range().device() == m.s.devices()[dev as int].view().host,
        _ => ws[i].owner matches LogOwner::Device(d) && d < m.s.devices().len()
            && match ws[i].work {
            Doing::Upload { dst, fill } => dst.device() == m.s.devices()[d as int].view().device
                && fill_ok(ws, i, d, fill as int),
            Doing::Read { src, dst } => src.device() == m.s.devices()[d as int].view().device
                && dst.len() == src.len(),
            Doing::Keep { src, dst } => src.device() == m.s.devices()[d as int].view().device
                && dst.len() == src.len(),
            Doing::RestoreCopy { src, dst } => dst.device() == m.s.devices()[d as int].view().device
                && dst.len() == src.len(),
            _ => true,
        },
    } by {
        if ws[i].work is Host {
            lemma_host_fits(m, ws, i);
        } else {
            lemma_device_fits(m, ws, i);
        }
    }
}

/// **Each host unit is bound at the arguments**, said item by item.
pub proof fn lemma_hosts_bind_from<B: Backend, K: HostKernel<B>>(
    k: K,
    units: Seq<K::Unit>,
    ws: Seq<EventWork>,
    args: Args,
)
    requires
        forall|i: int|
            0 <= i < ws.len() ==> ((#[trigger] ws[i]).work matches Doing::Host {
                unit,
                from,
                dst,
                ..
            } ==> k.binds(units[unit as int], args, from.range(), dst)),
    ensures
        hosts_bind::<B, K>(k, units, ws, args),
{
}

/// **An upload moves as many bytes as the slot that its fill leaves.**
pub proof fn lemma_upload_len<B: Backend>(ws: Seq<EventWork>, n: nat, s: Sides<B>, i: int)
    requires
        works_fit(ws, n, s),
        0 <= i < ws.len(),
        ws[i].work is Upload,
    ensures
        ws[i].work matches Doing::Upload { dst, fill } && fill < i && (
        ws[fill as int].work matches Doing::Host { dst: slot, .. } && slot.len() == dst.len()),
{
}

} // verus!
