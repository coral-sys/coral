//! Every event touches memory of its own launches' devices only, or of the one device its copy
//! names as peer, and every contract cites only what its events touch (`events_touch_own_devices`).
//!
//! A unit is judged by its views: each lies in one buffer (`view_on`), and that buffer is the
//! plan's and on a device the event may touch (`home`).
#[cfg(verus_keep_ghost)]
use crate::buffers::index_free;
use crate::block::*;
use crate::copy::*;
#[cfg(verus_keep_ghost)]
use crate::deploy::{
    b_readback, client_of, d_split, host_place, lane, lemma_load_frame, lemma_serve_frame,
    lemma_split_contracts, lemma_split_frames, load_plan, own_alloc, own_buffer, p_hsb, p_posb,
    p_rowb, p_sb, p_wdb, read_contract, readback_copy, serve_plan, split_contracts, split_devices,
    RunShape,
};
use crate::full::*;
use crate::head_units::*;
use crate::ingress_copy::*;
use crate::joint::*;
use crate::local::*;
use crate::permute::*;
use crate::plain::*;
use crate::ranks::*;
#[cfg(verus_keep_ghost)]
use crate::record_names::{copy_unit_value, load_shard};
use crate::sampler::*;
use crate::startup_bind::*;
#[cfg(verus_keep_ghost)]
use crate::startup_frames::plan_buffer;
use crate::table::*;
use crate::terms::*;
use crate::tile::*;
use crate::token::*;
use crate::units::*;
use crate::uploads::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    AllocId, ArgFrame, buffer_device, cells_in, cites_its_events, collectives_call_every_device,
    contract_cites, contract_of, contract_stores, event_accesses, event_comm, event_launches_ok,
    event_on_devices, event_states, event_touches, events_read, events_write, fact_loads, is_host,
    joint_plain, joints_plain, launch_terms_static, launched_on, events_touch_own_devices,
    launches_on_host, launches_span_devices, may_touch, one_launch_each, operand_loads,
    output_loads, peers_copy_only, plan_event, port_loads, reaches, reads_and_writes_on,
    slot_names, view_loads, view_touches,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::{lemma_comms_whole, lemma_no_index_words};
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One view, one buffer
/// View `v` lies in buffer `b` and reads no index word.
#[verifier::opaque]
pub open spec fn view_on(v: View, b: BufferId) -> bool {
    &&& index_free(v) && v.cells.len() > 0
    &&& forall|k: int| 0 <= k < v.cells.len() ==> (#[trigger] v.cells[k]).buffer == b
    &&& forall|k: int| 0 <= k < v.write_units.len() ==> (#[trigger] v.write_units[k]).buffer == b
}

/// View `v` lies in buffer `b`, stores there, and reads no index word.
pub open spec fn stores_on(v: View, b: BufferId) -> bool {
    view_on(v, b) && v.write_units.len() > 0
}

/// A block lies in its buffer, read or written.
pub(crate) proof fn lemma_block_on(b: Block)
    ensures
        view_on(block_read(b), b.buffer),
        stores_on(block_write(b), b.buffer),
{
    reveal(view_on);
    lemma_block_view(b);
}

pub(crate) proof fn lemma_tile_on(t: Tile, codec: CodecId)
    ensures
        stores_on(tile_view(t, codec), t.buffer),
{
    reveal(view_on);
    lemma_tile_view(t, codec);
}

pub(crate) proof fn lemma_table_on(b: BufferId, width: nat, n: nat, codec: CodecId)
    ensures
        stores_on(table_view(b, width, n, codec), b),
{
    reveal(view_on);
    reveal(table_view);
}

proof fn lemma_row_on(r: nat, codec: CodecId)
    ensures
        stores_on(row_view(r, codec), b_acc(r)),
{
    reveal(view_on);
    lemma_row_view(r, codec);
}

proof fn lemma_rank_major_on(q: nat, codec: CodecId)
    ensures
        stores_on(rm_view(q, codec), b_gather(q)),
{
    reveal(view_on);
    lemma_rank_major_view(q, codec);
}

/// A view on `b` touches no other buffer.
pub(crate) proof fn lemma_on_touches(v: View, b: BufferId, x: BufferId)
    requires
        view_on(v, b),
        view_touches(v, x),
    ensures
        x == b,
{
    reveal(view_on);
}

/// A view on `b` touches `b`.
proof fn lemma_on_touched(v: View, b: BufferId)
    requires
        view_on(v, b),
    ensures
        view_touches(v, b),
{
    reveal(view_on);
    assert(v.cells[0].buffer == b);
}

// ---------------------------------------------------------------- An event and its devices
/// Launch `l` is handed a pointer to `b`, or runs on the host (devices 2 and 3, its two threads),
/// which is handed nothing.
pub open spec fn names(l: Launch, b: BufferId) -> bool {
    l.device.0 == 2 || l.device.0 == 3 || exists|s: int|
        0 <= s < l.slots.len() && #[trigger] l.slots[s] == ptr_to(b)
}

/// Argument `s` names its buffer.
proof fn lemma_names(l: Launch, s: int, b: BufferId)
    requires
        0 <= s < l.slots.len(),
        l.slots[s] == ptr_to(b),
    ensures
        names(l, b),
{
}

/// Some launch of the event that reaches `b`'s device names `b`.
pub open spec fn named(e: AtomicEvent, b: BufferId) -> bool {
    exists|l: int|
        0 <= l < e.launches.len() && names(#[trigger] e.launches[l], b) && reaches(
            e.launches[l],
            crate::deploy::buffer_device(b.0),
        )
}

/// Buffer `b` is plan `q`'s, on a device that event `e` may touch, and a launch there names it.
pub open spec fn home(q: nat, e: AtomicEvent, b: BufferId) -> bool {
    plan_buffer(q, b.0) && may_touch(e, crate::deploy::buffer_device(b.0)) && named(e, b)
}

/// Everything view `v` touches is.
#[verifier::opaque]
pub open spec fn view_home(q: nat, e: AtomicEvent, v: View) -> bool {
    forall|b: BufferId| #[trigger] view_touches(v, b) ==> home(q, e, b)
}

/// Everything fact `a` loads is.
#[verifier::opaque]
pub open spec fn fact_home(q: nat, e: AtomicEvent, a: MemAssert) -> bool {
    forall|b: BufferId| #[trigger] fact_loads(a, b) ==> home(q, e, b)
}

/// Everything the event touches or states a fact about is.
#[verifier::opaque]
pub open spec fn event_home(q: nat, e: AtomicEvent) -> bool {
    &&& forall|b: BufferId| #[trigger] event_touches(e, b) ==> home(q, e, b)
    &&& forall|b: BufferId| #[trigger] event_states(e, b) ==> home(q, e, b)
}

proof fn lemma_on_home(q: nat, e: AtomicEvent, v: View, b: BufferId)
    requires
        view_on(v, b),
        home(q, e, b),
    ensures
        view_home(q, e, v),
{
    reveal(view_home);
    assert forall|x: BufferId| #[trigger] view_touches(v, x) implies home(q, e, x) by {
        lemma_on_touches(v, b, x);
    }
}

proof fn lemma_long_home(q: nat, e: AtomicEvent, b: BufferId)
    requires
        home(q, e, b),
    ensures
        fact_home(q, e, long_fact(b)),
{
    reveal(fact_home);
}

/// The views and facts of `e` are home.
pub open spec fn parts_home(q: nat, e: AtomicEvent) -> bool {
    &&& forall|k: int| 0 <= k < e.reads.len() ==> view_home(q, e, #[trigger] e.reads[k])
    &&& forall|k: int| 0 <= k < e.writes.len() ==> view_home(q, e, #[trigger] e.writes[k])
    &&& forall|k: int| 0 <= k < e.int_pre.len() ==> fact_home(q, e, #[trigger] e.int_pre[k])
    &&& forall|k: int| 0 <= k < e.int_post.len() ==> fact_home(q, e, #[trigger] e.int_post[k])
}

proof fn lemma_event_home(q: nat, e: AtomicEvent)
    requires
        parts_home(q, e),
    ensures
        event_home(q, e),
{
    reveal(event_home);
    reveal(view_home);
    reveal(fact_home);
}

/// A launch's own device, and its peer when it is the event's only launch.
proof fn lemma_launch_touches(e: AtomicEvent, l: int)
    requires
        0 <= l < e.launches.len(),
    ensures
        may_touch(e, e.launches[l].device),
        e.launches.len() == 1 ==> (e.launches[l].peer matches Some(p) ==> may_touch(e, p)),
{
    assert(launched_on(e, e.launches[l].device));
}

// ---------------------------------------------------------------- A contract
/// `k`'s ports, counts and outputs read no index word, and its events read its ports' buffers and
/// write its outputs'.
pub open spec fn cites_plainly(k: KernelContract) -> bool {
    &&& plain_ports(k) && k.items.words.len() == 0
    &&& forall|p: int|
        0 <= p < k.inputs.len() ==> (#[trigger] k.inputs[p]).members.words.len() == 0 && view_read(
            k,
            k.inputs[p].view,
        )
    &&& forall|n: int| 0 <= n < k.body.len() ==> (#[trigger] k.body[n]).len.words.len() == 0
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).live.len() == 0 && index_free(
            k.outputs[o].view,
        ) && view_written(k, k.outputs[o].view)
}

/// `r` is the view `v`, or both lie in one buffer.
pub open spec fn reads_as(r: View, v: View) -> bool {
    r == v || exists|b: BufferId| #[trigger] view_on(r, b) && view_on(v, b)
}

/// `w` is the view `v`, or `w` stores in the buffer that `v` lies in.
pub open spec fn writes_as(w: View, v: View) -> bool {
    w == v || w.write_units.len() > 0 && exists|b: BufferId| #[trigger]
        view_on(w, b) && view_on(v, b)
}

/// Some event of `k` reads through `v`, or through a view of its buffer.
pub open spec fn view_read(k: KernelContract, v: View) -> bool {
    exists|j: int, r: int|
        0 <= j < k.events.len() && 0 <= r < k.events[j].reads.len() && reads_as(
            #[trigger] k.events[j].reads[r],
            v,
        )
}

/// Some event of `k` writes through `v`, or through a view of its buffer.
pub open spec fn view_written(k: KernelContract, v: View) -> bool {
    exists|j: int, r: int|
        0 <= j < k.events.len() && 0 <= r < k.events[j].writes.len() && writes_as(
            #[trigger] k.events[j].writes[r],
            v,
        )
}

proof fn lemma_read_from(k: KernelContract, v: View, b: BufferId)
    requires
        view_read(k, v),
        view_touches(v, b),
    ensures
        events_read(k, b),
{
    let (j, r) = choose|j: int, r: int|
        0 <= j < k.events.len() && 0 <= r < k.events[j].reads.len() && reads_as(
            #[trigger] k.events[j].reads[r],
            v,
        );
    let w = k.events[j].reads[r];
    if w != v {
        let x = choose|x: BufferId| #[trigger] view_on(w, x) && view_on(v, x);
        lemma_on_touches(v, x, b);
        lemma_on_touched(w, x);
    }
    assert(view_touches(k.events[j].reads[r], b));
}

proof fn lemma_written_to(k: KernelContract, v: View, b: BufferId)
    requires
        view_written(k, v),
        cells_in(v.write_units, b),
    ensures
        events_write(k, b),
{
    let (j, r) = choose|j: int, r: int|
        0 <= j < k.events.len() && 0 <= r < k.events[j].writes.len() && writes_as(
            #[trigger] k.events[j].writes[r],
            v,
        );
    let w = k.events[j].writes[r];
    if w != v {
        let x = choose|x: BufferId| #[trigger] view_on(w, x) && view_on(v, x);
        reveal(view_on);
        assert(w.write_units[0].buffer == b);
    }
    assert(cells_in(k.events[j].writes[r].write_units, b));
}

proof fn lemma_cites(k: KernelContract)
    requires
        cites_plainly(k),
    ensures
        cites_its_events(k),
{
    assert forall|b: BufferId| #[trigger] contract_cites(k, b) implies events_read(k, b) by {
        assert forall|n: int, a: int|
            0 <= n < k.body.len() && 0 <= a < k.body[n].args.len() implies !operand_loads(
            #[trigger] k.body[n].args[a],
            b,
        ) by {}
        let p = choose|p: int| 0 <= p < k.inputs.len() && port_loads(#[trigger] k.inputs[p], b);
        assert(0 <= p < k.inputs.len() && port_loads(k.inputs[p], b)) by {
            assert forall|o: int| 0 <= o < k.outputs.len() implies !output_loads(
                #[trigger] k.outputs[o],
                b,
            ) by {}
        }
        lemma_read_from(k, k.inputs[p].view, b);
    }
    assert forall|p: int, b: BufferId|
        0 <= p < k.inputs.len() && #[trigger] cells_in(
            k.inputs[p].view.cells,
            b,
        ) implies events_read(k, b) by {
        assert(port_loads(k.inputs[p], b));
        assert(contract_cites(k, b));
    }
    assert forall|b: BufferId| #[trigger] contract_stores(k, b) implies events_write(k, b) by {
        let o = choose|o: int|
            0 <= o < k.outputs.len() && cells_in((#[trigger] k.outputs[o]).view.write_units, b);
        lemma_written_to(k, k.outputs[o].view, b);
    }
}

/// The event reads through a view of buffer `b`, or stores through one.
pub open spec fn views_buffer(e: AtomicEvent, b: BufferId) -> bool {
    ||| exists|x: int| 0 <= x < e.reads.len() && #[trigger] view_on(e.reads[x], b)
    ||| exists|x: int|
        0 <= x < e.writes.len() && #[trigger] view_on(e.writes[x], b)
            && e.writes[x].write_units.len() > 0
}

/// Launch `l` of event `e`: it has no grid, and each argument points at a buffer the event reads or
/// writes, which is the plan's and on the launch's device or its peer, or says how many bytes a
/// copy moves.
pub open spec fn launch_fits(q: nat, e: AtomicEvent, l: Launch) -> bool {
    &&& l.grid.len() == 0 && l.block.len() == 0
    &&& forall|s: int| 0 <= s < l.slots.len() ==> slot_fits(q, e, l, #[trigger] l.slots[s])
}

pub open spec fn slot_fits(q: nat, e: AtomicEvent, l: Launch, s: ArgSlot) -> bool {
    match s {
        ArgSlot::Ptr { buffer, .. } => s == ptr_to(buffer) && views_buffer(e, buffer)
            && plan_buffer(q, buffer.0) && reaches(l, crate::deploy::buffer_device(buffer.0)),
        ArgSlot::Scalar { .. } => is_count(s),
        ArgSlot::Null => false,
    }
}

/// Argument `s` is a copy's byte count: the size of a shard or of a client value, or the eight
/// bytes of a token.
pub open spec fn is_count(s: ArgSlot) -> bool {
    ||| s == byte_count(param(p_sb())) || s == byte_count(param(p_hsb()))
    ||| s == byte_count(param(p_rowb())) || s == byte_count(param(p_wdb())) || s == byte_count(
        param(p_posb()),
    )
    ||| s == byte_count(lin(8, seq![]))
}

/// The event reads a buffer of plan `q` on device `dev`, and writes one there.
pub open spec fn both_on(q: nat, e: AtomicEvent, dev: DeviceId) -> bool {
    &&& exists|v: int, b: BufferId|
        0 <= v < e.reads.len() && #[trigger] view_on(e.reads[v], b) && plan_buffer(q, b.0)
            && crate::deploy::buffer_device(b.0) == dev
    &&& exists|v: int, b: BufferId|
        0 <= v < e.writes.len() && #[trigger] view_on(e.writes[v], b)
            && e.writes[v].write_units.len() > 0 && plan_buffer(q, b.0)
            && crate::deploy::buffer_device(b.0) == dev
}

/// The event's launches: each fits, and several are one collective over the GPUs, on one
/// communicator, each of which reads and writes its own device, and states no fact and loads no
/// word (`joint_quiet`).
#[verifier::opaque]
pub open spec fn launches_fit(q: nat, e: AtomicEvent) -> bool {
    &&& forall|l: int| 0 <= l < e.launches.len() ==> launch_fits(q, e, #[trigger] e.launches[l])
    &&& (e.launches.len() == 1 && e.launches[0].comm is None) || (e.launches.len() == 2
        && e.launches[0].device == DeviceId(0) && e.launches[1].device == DeviceId(1)
        && e.launches[0].comm is Some && e.launches[1].comm == e.launches[0].comm
        && e.launches[0].peer is None && e.launches[1].peer is None && both_on(
        q,
        e,
        e.launches[0].device,
    ) && both_on(q, e, e.launches[1].device) && joint_quiet(e))
}

/// The event states no integer fact, and none of its views loads a memory word.
pub open spec fn joint_quiet(e: AtomicEvent) -> bool {
    &&& e.int_pre.len() == 0 && e.int_post.len() == 0
    &&& forall|x: int| 0 <= x < e.reads.len() ==> index_free(#[trigger] e.reads[x])
    &&& forall|x: int| 0 <= x < e.writes.len() ==> index_free(#[trigger] e.writes[x])
}

/// The event accesses a buffer that it reads or stores through a view of.
proof fn lemma_views_access(e: AtomicEvent, b: BufferId)
    requires
        views_buffer(e, b),
    ensures
        event_accesses(e, b),
{
    reveal(event_accesses);
    reveal(view_on);
    if exists|x: int| 0 <= x < e.reads.len() && #[trigger] view_on(e.reads[x], b) {
        let x = choose|x: int| 0 <= x < e.reads.len() && #[trigger] view_on(e.reads[x], b);
        assert(e.reads[x].cells[0].buffer == b);
    } else {
        let x = choose|x: int|
            0 <= x < e.writes.len() && #[trigger] view_on(e.writes[x], b)
                && e.writes[x].write_units.len() > 0;
        assert(e.writes[x].write_units[0].buffer == b);
    }
}

/// Contract `k`, run by plan `q`, meets the device rule.
#[verifier::opaque]
pub open spec fn contract_home(q: nat, k: KernelContract) -> bool {
    &&& cites_its_events(k)
    &&& peers_copy_only(k)
    &&& forall|j: int|
        0 <= j < k.events.len() ==> event_home(q, #[trigger] k.events[j]) && launches_fit(
            q,
            k.events[j],
        )
}

/// A contract of one event.
proof fn lemma_one_event_home(q: nat, k: KernelContract)
    requires
        k.events.len() == 1,
        cites_plainly(k),
        parts_home(q, k.events[0]),
        launches_fit(q, k.events[0]),
        k.body.len() == 0 || forall|l: int|
            0 <= l < k.events[0].launches.len() ==> (
            #[trigger] k.events[0].launches[l]).peer is None,
    ensures
        contract_home(q, k),
{
    reveal(contract_home);
    lemma_cites(k);
    lemma_event_home(q, k.events[0]);
}

// ---------------------------------------------------------------- Local kernels
/// A local kernel runs one launch, on one device, over views of that device.
proof fn lemma_local_home(q: nat, l: Local)
    requires
        l.launch.peer is None,
        forall|e: AtomicEvent|
            #![trigger local_views_home(q, e, l)]
            e.launches == seq![l.launch] ==> local_views_home(q, e, l),
        index_free(l.out),
        forall|e: AtomicEvent|
            #![trigger launches_fit(q, e)]
            local_event(l, e) ==> launches_fit(q, e),
    ensures
        contract_home(q, local_contract(l)),
{
    let k = local_contract(l);
    lemma_local_contract(l);
    lemma_local_event(l);
    let e = k.events[0];
    assert(local_views_home(q, e, l));
    assert forall|p: int| 0 <= p < k.inputs.len() implies (
    #[trigger] k.inputs[p]).members.words.len() == 0 && view_read(k, k.inputs[p].view) by {
        lemma_local_port(l, p);
        assert(k.events[0].reads[p] == l.ins[p]);
    }
    assert(view_written(k, l.out)) by {
        assert(k.events[0].writes[0] == l.out);
    }
    assert forall|x: int| 0 <= x < e.reads.len() implies view_home(q, e, #[trigger] e.reads[x]) by {
        if x < l.ins.len() {
            assert(e.reads[x] == l.ins[x]);
        } else {
            assert(e.reads[x] == l.side_reads[x - l.ins.len()]);
        }
    }
    assert forall|x: int| 0 <= x < e.writes.len() implies view_home(
        q,
        e,
        #[trigger] e.writes[x],
    ) by {
        if x > 0 {
            assert(e.writes[x] == l.side_writes[x - 1]);
        }
    }
    assert(local_event(l, e));
    assert(launches_fit(q, e));
    lemma_one_event_home(q, k);
}

/// `e` is `l`'s event: its launch, and its views in order.
pub open spec fn local_event(l: Local, e: AtomicEvent) -> bool {
    e.launches == seq![l.launch] && e.reads == l.ins + l.side_reads && e.writes == seq![l.out]
        + l.side_writes
}

/// Every view of `l` is home for event `e`.
pub open spec fn local_views_home(q: nat, e: AtomicEvent, l: Local) -> bool {
    &&& forall|x: int| 0 <= x < l.ins.len() ==> view_home(q, e, #[trigger] l.ins[x])
    &&& forall|x: int| 0 <= x < l.side_reads.len() ==> view_home(q, e, #[trigger] l.side_reads[x])
    &&& forall|x: int| 0 <= x < l.side_writes.len() ==> view_home(q, e, #[trigger] l.side_writes[x])
    &&& view_home(q, e, l.out)
}

pub(crate) proof fn lemma_local_event(l: Local)
    ensures
        local_contract(l).events[0].launches == seq![l.launch],
        local_contract(l).events[0].int_post.len() == 0,
{
    reveal(local_contract);
    reveal(joint_contract);
}

/// A tile on device `dev` is home for an event that launches there.
proof fn lemma_tile_home(q: nat, e: AtomicEvent, t: Tile, codec: CodecId)
    requires
        e.launches.len() == 1,
        plan_buffer(q, t.buffer.0),
        e.launches[0].device == crate::deploy::buffer_device(t.buffer.0) || e.launches[0].peer
            == Some(crate::deploy::buffer_device(t.buffer.0)),
        names(e.launches[0], t.buffer),
    ensures
        view_home(q, e, tile_view(t, codec)),
        index_free(tile_view(t, codec)),
{
    lemma_launch_touches(e, 0);
    lemma_tile_on(t, codec);
    lemma_on_home(q, e, tile_view(t, codec), t.buffer);
    lemma_tile_view(t, codec);
}

proof fn lemma_table_home(q: nat, e: AtomicEvent, b: BufferId, width: nat, n: nat, codec: CodecId)
    requires
        e.launches.len() == 1,
        plan_buffer(q, b.0),
        e.launches[0].device == crate::deploy::buffer_device(b.0) || e.launches[0].peer == Some(
            crate::deploy::buffer_device(b.0),
        ),
        names(e.launches[0], b),
    ensures
        view_home(q, e, table_view(b, width, n, codec)),
        index_free(table_view(b, width, n, codec)),
{
    lemma_launch_touches(e, 0);
    lemma_table_on(b, width, n, codec);
    lemma_on_home(q, e, table_view(b, width, n, codec), b);
    lemma_table_plain(b, width, n, codec);
}

proof fn lemma_row_home(q: nat, e: AtomicEvent, r: nat, codec: CodecId)
    requires
        r < 2,
        q == 1,
        may_touch(e, DeviceId(r)),
        named(e, b_acc(r)),
    ensures
        view_home(q, e, row_view(r, codec)),
        index_free(row_view(r, codec)),
{
    lemma_row_view(r, codec);
    lemma_row_on(r, codec);
    lemma_on_home(q, e, row_view(r, codec), b_acc(r));
}

/// The norm's launch keeps each of its six slots on rank `r`'s side of the map.
proof fn lemma_norm_fit(r: nat, codec: CodecId, e: AtomicEvent)
    requires
        r < 2,
        local_event(norm_local(r, codec), e),
    ensures
        launches_fit(1, e),
{
    let l = norm_local(r, codec);
    lemma_names(l.launch, 0, t_x(r).buffer);
    lemma_names(l.launch, 1, t_resid(r).buffer);
    lemma_names(l.launch, 2, t_nweight(r).buffer);
    lemma_names(l.launch, 3, t_err(r).buffer);
    lemma_names(l.launch, 4, t_norm(r).buffer);
    lemma_names(l.launch, 5, t_resid_out(r).buffer);
    reveal(launches_fit);
    lemma_tile_on(t_x(r), row_codec(codec));
    assert(e.reads[0] == tile_view(t_x(r), row_codec(codec)) && view_on(e.reads[0], t_x(r).buffer));
    lemma_tile_on(t_resid(r), codec);
    assert(e.reads[1] == tile_view(t_resid(r), codec) && view_on(e.reads[1], t_resid(r).buffer));
    lemma_tile_on(t_nweight(r), codec);
    assert(e.reads[2] == tile_view(t_nweight(r), codec) && view_on(
        e.reads[2],
        t_nweight(r).buffer,
    ));
    lemma_tile_on(t_err(r), codec);
    assert(e.reads[3] == tile_view(t_err(r), codec) && view_on(e.reads[3], t_err(r).buffer));
    lemma_tile_on(t_norm(r), codec);
    assert(e.writes[0] == tile_view(t_norm(r), codec) && view_on(e.writes[0], t_norm(r).buffer));
    lemma_tile_on(t_resid_out(r), codec);
    assert(e.writes[1] == tile_view(t_resid_out(r), codec) && view_on(
        e.writes[1],
        t_resid_out(r).buffer,
    ));
    assert forall|s: int| 0 <= s < e.launches[0].slots.len() implies slot_fits(
        1,
        e,
        e.launches[0],
        #[trigger] e.launches[0].slots[s],
    ) by {
        assert(s == 0 || s == 1 || s == 2 || s == 3 || s == 4 || s == 5);
    }
}

proof fn lemma_norm_home(r: nat, codec: CodecId)
    requires
        r < 2,
    ensures
        contract_home(1, local_contract(norm_local(r, codec))),
{
    let l = norm_local(r, codec);
    lemma_names(l.launch, 0, t_x(r).buffer);
    lemma_names(l.launch, 1, t_resid(r).buffer);
    lemma_names(l.launch, 2, t_nweight(r).buffer);
    lemma_names(l.launch, 3, t_err(r).buffer);
    lemma_names(l.launch, 4, t_norm(r).buffer);
    lemma_names(l.launch, 5, t_resid_out(r).buffer);
    assert forall|e: AtomicEvent|
        #![trigger local_views_home(1, e, l)]
        e.launches == seq![l.launch] implies local_views_home(1, e, l) by {
        lemma_tile_home(1, e, t_x(r), row_codec(codec));
        lemma_tile_home(1, e, t_norm(r), codec);
        lemma_tile_home(1, e, t_resid(r), codec);
        lemma_tile_home(1, e, t_nweight(r), codec);
        lemma_tile_home(1, e, t_err(r), codec);
        lemma_tile_home(1, e, t_resid_out(r), codec);
    }
    lemma_tile_view(t_norm(r), codec);
    assert forall|e: AtomicEvent|
        #![trigger launches_fit(1, e)]
        local_event(l, e) implies launches_fit(1, e) by {
        lemma_norm_fit(r, codec, e);
    }
    lemma_local_home(1, l);
}

proof fn lemma_part_home(r: nat, codec: CodecId)
    requires
        r < 2,
    ensures
        contract_home(1, local_contract(part_local(r, codec))),
{
    let l = part_local(r, codec);
    reveal(part_local);
    lemma_names(l.launch, 0, t_slice(r).buffer);
    lemma_names(l.launch, 1, t_norm(r).buffer);
    lemma_names(l.launch, 2, b_acc(r));
    assert forall|e: AtomicEvent|
        #![trigger local_views_home(1, e, l)]
        e.launches == seq![l.launch] implies local_views_home(1, e, l) by {
        lemma_launch_touches(e, 0);
        assert(names(e.launches[0], b_acc(r)));
        lemma_tile_home(1, e, t_slice(r), codec);
        lemma_tile_home(1, e, t_norm(r), codec);
        lemma_row_home(1, e, r, codec);
    }
    lemma_row_view(r, codec);
    assert forall|e: AtomicEvent|
        #![trigger launches_fit(1, e)]
        local_event(l, e) implies launches_fit(1, e) by {
        reveal(launches_fit);
        lemma_tile_on(t_slice(r), codec);
        assert(e.reads[0] == tile_view(t_slice(r), codec) && view_on(
            e.reads[0],
            t_slice(r).buffer,
        ));
        lemma_tile_on(t_norm(r), codec);
        assert(e.reads[1] == tile_view(t_norm(r), codec) && view_on(e.reads[1], t_norm(r).buffer));
        lemma_row_on(r, codec);
        assert(e.writes[0] == row_view(r, codec) && view_on(e.writes[0], b_acc(r)));
        assert forall|s: int| 0 <= s < e.launches[0].slots.len() implies slot_fits(
            1,
            e,
            e.launches[0],
            #[trigger] e.launches[0].slots[s],
        ) by {
            assert(s == 0 || s == 1 || s == 2);
        }
    }
    lemma_local_home(1, l);
}

proof fn lemma_fnorm_home(r: nat, codec: CodecId)
    requires
        r < 2,
    ensures
        contract_home(1, local_contract(fnorm_local(r, codec))),
{
    let l = fnorm_local(r, codec);
    reveal(fnorm_local);
    lemma_names(l.launch, 0, b_acc(r));
    lemma_names(l.launch, 1, t_fnorm(r).buffer);
    assert forall|e: AtomicEvent|
        #![trigger local_views_home(1, e, l)]
        e.launches == seq![l.launch] implies local_views_home(1, e, l) by {
        lemma_launch_touches(e, 0);
        assert(names(e.launches[0], b_acc(r)));
        lemma_row_home(1, e, r, codec);
        lemma_tile_home(1, e, t_fnorm(r), codec);
    }
    lemma_tile_view(t_fnorm(r), codec);
    assert forall|e: AtomicEvent|
        #![trigger launches_fit(1, e)]
        local_event(l, e) implies launches_fit(1, e) by {
        reveal(launches_fit);
        lemma_row_on(r, codec);
        assert(e.reads[0] == row_view(r, codec) && view_on(e.reads[0], b_acc(r)));
        lemma_tile_on(t_fnorm(r), codec);
        assert(e.writes[0] == tile_view(t_fnorm(r), codec) && view_on(
            e.writes[0],
            t_fnorm(r).buffer,
        ));
        assert forall|s: int| 0 <= s < e.launches[0].slots.len() implies slot_fits(
            1,
            e,
            e.launches[0],
            #[trigger] e.launches[0].slots[s],
        ) by {
            assert(s == 0 || s == 1);
        }
    }
    lemma_local_home(1, l);
}

proof fn lemma_share_home(r: nat, codec: CodecId)
    requires
        r < 2,
    ensures
        contract_home(1, local_contract(share_local(r, codec))),
{
    let l = share_local(r, codec);
    reveal(share_local);
    lemma_names(l.launch, 0, t_hslice(r).buffer);
    lemma_names(l.launch, 1, t_fnorm(r).buffer);
    lemma_names(l.launch, 2, t_share(r).buffer);
    assert forall|e: AtomicEvent|
        #![trigger local_views_home(1, e, l)]
        e.launches == seq![l.launch] implies local_views_home(1, e, l) by {
        lemma_tile_home(1, e, t_hslice(r), codec);
        lemma_tile_home(1, e, t_fnorm(r), codec);
        lemma_tile_home(1, e, t_share(r), codec);
    }
    lemma_tile_view(t_share(r), codec);
    assert forall|e: AtomicEvent|
        #![trigger launches_fit(1, e)]
        local_event(l, e) implies launches_fit(1, e) by {
        reveal(launches_fit);
        lemma_tile_on(t_hslice(r), codec);
        assert(e.reads[0] == tile_view(t_hslice(r), codec) && view_on(
            e.reads[0],
            t_hslice(r).buffer,
        ));
        lemma_tile_on(t_fnorm(r), codec);
        assert(e.reads[1] == tile_view(t_fnorm(r), codec) && view_on(
            e.reads[1],
            t_fnorm(r).buffer,
        ));
        lemma_tile_on(t_share(r), codec);
        assert(e.writes[0] == tile_view(t_share(r), codec) && view_on(
            e.writes[0],
            t_share(r).buffer,
        ));
        assert forall|s: int| 0 <= s < e.launches[0].slots.len() implies slot_fits(
            1,
            e,
            e.launches[0],
            #[trigger] e.launches[0].slots[s],
        ) by {
            assert(s == 0 || s == 1 || s == 2);
        }
    }
    lemma_local_home(1, l);
}

/// A host cut reads the whole weight and writes the shard, both in host memory.
proof fn lemma_cut_home(u: int, codec: CodecId)
    requires
        0 <= u < 4,
    ensures
        contract_home(0, local_contract(shard_local(load_shard(u), codec))),
{
    let s = load_shard(u);
    let l = shard_local(s, codec);
    assert forall|e: AtomicEvent|
        #![trigger local_views_home(0, e, l)]
        e.launches == seq![l.launch] implies local_views_home(0, e, l) by {
        lemma_tile_home(0, e, s.src, codec);
        lemma_tile_home(0, e, s.cut, codec);
    }
    lemma_tile_view(s.cut, codec);
    assert forall|e: AtomicEvent|
        #![trigger launches_fit(0, e)]
        local_event(l, e) implies launches_fit(0, e) by {
        reveal(launches_fit);
    }
    lemma_local_home(0, l);
}

// ---------------------------------------------------------------- Copies
/// The event of copy `c` that promises the facts `post`.
pub open spec fn copy_event(c: Copy, post: Seq<MemAssert>) -> AtomicEvent {
    AtomicEvent {
        launches: seq![c.launch],
        preds: seq![],
        reads: seq![c.read],
        writes: seq![c.write],
        int_pre: seq![],
        int_post: post,
    }
}

/// The event's two views lie in the buffers of the port and of the output.
pub open spec fn follows(c: Copy) -> bool {
    reads_as(c.read, c.src) && writes_as(c.write, c.dst)
}

proof fn lemma_fact_copy_home(q: nat, c: Copy, post: Seq<MemAssert>)
    requires
        parts_home(q, copy_event(c, post)),
        launches_fit(q, copy_event(c, post)),
        index_free(c.dst),
        follows(c),
    ensures
        contract_home(q, fact_copy(c, post)),
{
    let k = fact_copy(c, post);
    lemma_fact_copy(c, post);
    lemma_copy_contract(c);
    assert(k.events[0] == copy_event(c, post));
    assert(k.events[0].reads[0] == c.read && k.events[0].writes[0] == c.write);
    lemma_one_event_home(q, k);
}

proof fn lemma_copy_home(q: nat, c: Copy)
    requires
        view_home(q, copy_event(c, seq![]), c.read),
        view_home(q, copy_event(c, seq![]), c.write),
        launches_fit(q, copy_event(c, seq![])),
        index_free(c.dst),
        follows(c),
    ensures
        contract_home(q, copy_contract(c)),
{
    let k = copy_contract(c);
    let e = copy_event(c, seq![]);
    lemma_copy_contract(c);
    assert(k.events[0] == e) by {
        reveal(copy_contract);
    }
    assert(k.events[0].reads[0] == c.read && k.events[0].writes[0] == c.write);
    lemma_one_event_home(q, k);
}

/// A copy from buffer `a` to buffer `b`, handed both, and a byte count unless it is a GPU kernel.
proof fn lemma_copy_fits(q: nat, c: Copy, post: Seq<MemAssert>, a: BufferId, b: BufferId)
    requires
        2 <= c.launch.slots.len() <= 3,
        c.launch.slots[0] == ptr_to(a),
        c.launch.slots[1] == ptr_to(b),
        c.launch.slots.len() == 3 ==> is_count(c.launch.slots[2]),
        c.launch.grid.len() == 0,
        c.launch.block.len() == 0,
        c.launch.comm is None,
        view_on(c.read, a),
        stores_on(c.write, b),
        plan_buffer(q, a.0),
        plan_buffer(q, b.0),
        reaches(c.launch, crate::deploy::buffer_device(a.0)),
        reaches(c.launch, crate::deploy::buffer_device(b.0)),
    ensures
        launches_fit(q, copy_event(c, post)),
        names(c.launch, a),
        names(c.launch, b),
{
    reveal(launches_fit);
    let e = copy_event(c, post);
    assert(e.reads[0] == c.read && e.writes[0] == c.write);
    assert(views_buffer(e, a) && views_buffer(e, b));
    lemma_names(c.launch, 0, a);
    lemma_names(c.launch, 1, b);
    assert forall|s: int| 0 <= s < c.launch.slots.len() implies slot_fits(
        q,
        e,
        c.launch,
        #[trigger] c.launch.slots[s],
    ) by {
        assert(s == 0 || s == 1 || s == 2);
    }
}

/// A block's views are at home where the event's one launch names its buffer.
proof fn lemma_block_home(q: nat, e: AtomicEvent, b: Block)
    requires
        e.launches.len() == 1,
        plan_buffer(q, b.buffer.0),
        e.launches[0].device == crate::deploy::buffer_device(b.buffer.0) || e.launches[0].peer
            == Some(crate::deploy::buffer_device(b.buffer.0)),
        names(e.launches[0], b.buffer),
    ensures
        view_home(q, e, block_read(b)),
        view_home(q, e, block_write(b)),
        view_on(block_read(b), b.buffer),
        stores_on(block_write(b), b.buffer),
{
    lemma_launch_touches(e, 0);
    lemma_block_on(b);
    lemma_on_home(q, e, block_read(b), b.buffer);
    lemma_on_home(q, e, block_write(b), b.buffer);
}

proof fn lemma_shard_home(u: int, codec: CodecId)
    requires
        0 <= u < 4,
    ensures
        contract_home(0, copy_contract(shard_copy(load_shard(u), codec))),
{
    let s = load_shard(u);
    let c = shard_copy(s, codec);
    let e = copy_event(c, seq![]);
    let (from, to) = (whole_of(s.cut.buffer, s.bytes), whole_of(s.dst.buffer, s.bytes));
    lemma_tile_on(s.cut, codec);
    lemma_tile_on(s.dst, codec);
    lemma_block_on(from);
    lemma_block_on(to);
    lemma_copy_fits(0, c, seq![], s.cut.buffer, s.dst.buffer);
    lemma_block_home(0, e, from);
    lemma_block_home(0, e, to);
    lemma_tile_home(0, e, s.dst, codec);
    assert(view_on(c.read, s.cut.buffer) && view_on(c.write, s.dst.buffer));
    lemma_copy_home(0, c);
}

proof fn lemma_permute_home(r: nat, codec: CodecId)
    requires
        r < 2,
    ensures
        contract_home(1, permute_contract(r, codec)),
{
    let c = permute_copy(r, codec);
    let e = copy_event(c, seq![]);
    lemma_permute_copy(r, codec);
    lemma_launch_touches(e, 0);
    lemma_rank_major_on(r, codec);
    lemma_tile_on(t_logits(r), codec);
    lemma_copy_fits(1, c, seq![], b_gather(r), b_logits(r));
    assert(names(e.launches[0], b_gather(r)));
    lemma_on_home(1, e, rm_view(r, codec), b_gather(r));
    lemma_tile_home(1, e, t_logits(r), codec);
    lemma_copy_home(1, c);
}

/// The host's reading thread loads the token from its own memory and stores nothing.
proof fn lemma_read_home(codec: CodecId)
    ensures
        contract_home(1, read_contract(codec)),
{
    let k = read_contract(codec);
    let e = k.events[0];
    reveal(read_contract);
    reveal(launches_fit);
    lemma_block_home(1, e, word_of(b_readback()));
    assert(e.reads[0] == block_read(word_of(b_readback())));
    lemma_one_event_home(1, k);
}

proof fn lemma_readback_home(codec: CodecId)
    ensures
        contract_home(1, copy_contract(readback_copy(codec))),
{
    let c = readback_copy(codec);
    let e = copy_event(c, seq![]);
    lemma_table_on(b_token(0), 8, 1, sample_codecs(codec).long);
    lemma_table_on(b_readback(), 8, 1, sample_codecs(codec).long);
    let (from, to) = (word_of(b_token(0)), word_of(b_readback()));
    lemma_block_on(from);
    lemma_block_on(to);
    lemma_copy_fits(1, c, seq![], b_token(0), b_readback());
    lemma_block_home(1, e, from);
    lemma_block_home(1, e, to);
    lemma_table_home(1, e, b_readback(), 8, 1, sample_codecs(codec).long);
    assert(view_on(c.read, b_token(0)) && view_on(c.write, b_readback()));
    lemma_copy_home(1, c);
}

pub(crate) proof fn lemma_feed_on(v: Client, b: BufferId, c: SampleCodecs)
    ensures
        stores_on(feed_at(v, b, c), b),
{
    match v {
        Client::Row => lemma_tile_on(t_row(b), c.word),
        Client::Words => lemma_table_on(b, 4, words(), c.word),
        Client::Pos => lemma_table_on(b, 8, 1, c.long),
    }
}

/// A client value's view over buffer `b`.
proof fn lemma_feed_home(e: AtomicEvent, v: Client, b: BufferId, c: SampleCodecs)
    requires
        e.launches.len() == 1,
        plan_buffer(1, b.0),
        e.launches[0].device == crate::deploy::buffer_device(b.0) || e.launches[0].peer == Some(
            crate::deploy::buffer_device(b.0),
        ),
        names(e.launches[0], b),
    ensures
        view_home(1, e, feed_at(v, b, c)),
        index_free(feed_at(v, b, c)),
        fact_home(1, e, long_fact(b)),
{
    lemma_launch_touches(e, 0);
    lemma_long_home(1, e, b);
    match v {
        Client::Row => lemma_tile_home(1, e, t_row(b), c.word),
        Client::Words => lemma_table_home(1, e, b, 4, words(), c.word),
        Client::Pos => lemma_table_home(1, e, b, 8, 1, c.long),
    }
}

/// Value `v`'s views over two buffers and the blocks that hold them lie in the same buffers.
proof fn lemma_feed_blocks(v: Client, from: BufferId, to: BufferId, c: SampleCodecs)
    ensures
        reads_as(block_read(whole_of(from, feed_bytes(v))), feed_at(v, from, c)),
        writes_as(block_write(whole_of(to, feed_bytes(v))), feed_at(v, to, c)),
        view_on(block_read(whole_of(from, feed_bytes(v))), from),
        stores_on(block_write(whole_of(to, feed_bytes(v))), to),
{
    lemma_feed_on(v, from, c);
    lemma_feed_on(v, to, c);
    lemma_block_on(whole_of(from, feed_bytes(v)));
    lemma_block_on(whole_of(to, feed_bytes(v)));
}

proof fn lemma_inbox_home(v: Client, r: nat, codec: CodecId)
    requires
        r < 2,
    ensures
        contract_home(1, inbox_contract(v, r, 0, sample_codecs(codec))),
{
    let s = sample_codecs(codec);
    let c = inbox_copy(feed(v, 0, s), r);
    let e = copy_event(c, seq![]);
    lemma_feed_blocks(v, b_inbox(v), b_stage(v, r), s);
    lemma_copy_fits(1, c, seq![], b_inbox(v), b_stage(v, r));
    lemma_feed_home(e, v, b_stage(v, r), s);
    lemma_block_home(1, e, whole_of(b_inbox(v), feed_bytes(v)));
    lemma_block_home(1, e, whole_of(b_stage(v, r), feed_bytes(v)));
    lemma_copy_home(1, c);
}

proof fn lemma_stage_home(v: Client, r: nat, codec: CodecId)
    requires
        r < 2,
    ensures
        contract_home(1, stage_contract(v, r, 0, sample_codecs(codec))),
{
    let s = sample_codecs(codec);
    let c = stage_copy(feed(v, 0, s), r);
    let post = feed_facts(v, b_rank(v, r));
    let e = copy_event(c, post);
    lemma_feed_blocks(v, b_stage(v, r), b_rank(v, r), s);
    lemma_copy_fits(1, c, post, b_stage(v, r), b_rank(v, r));
    lemma_feed_home(e, v, b_rank(v, r), s);
    lemma_block_home(1, e, whole_of(b_stage(v, r), feed_bytes(v)));
    lemma_block_home(1, e, whole_of(b_rank(v, r), feed_bytes(v)));
    lemma_fact_copy_home(1, c, post);
}

// ---------------------------------------------------------------- Joint events and the sampler
proof fn lemma_reduce_home(codec: CodecId)
    ensures
        contract_home(1, reduce_contract(codec)),
{
    let k = reduce_contract(codec);
    let e = reduce_event(codec);
    lemma_reduce_contract(codec);
    assert(e.launches[0].device == DeviceId(0) && e.launches[1].device == DeviceId(1));
    lemma_launch_touches(e, 0);
    lemma_launch_touches(e, 1);
    lemma_names(e.launches[0], 0, b_acc(0));
    lemma_names(e.launches[1], 0, b_acc(1));
    assert(named(e, b_acc(0)) && named(e, b_acc(1)));
    lemma_row_on(0, codec);
    lemma_row_on(1, codec);
    assert(launches_fit(1, e)) by {
        reveal(launches_fit);
        assert(view_on(e.reads[0], b_acc(0)) && view_on(e.reads[1], b_acc(1)));
        assert(view_on(e.writes[0], b_acc(0)) && view_on(e.writes[1], b_acc(1)));
        assert(both_on(1, e, DeviceId(0)) && both_on(1, e, DeviceId(1)));
        reveal(view_on);
    }
    lemma_row_home(1, e, 0, codec);
    lemma_row_home(1, e, 1, codec);
    assert(k.events[0].reads[0] == row_view(0, codec) && k.events[0].reads[1] == row_view(
        1,
        codec,
    ));
    assert(k.events[0].writes[0] == row_view(0, codec) && k.events[0].writes[1] == row_view(
        1,
        codec,
    ));
    lemma_no_pin();
    lemma_one_event_home(1, k);
}

/// Each rank's gather is handed that rank's share and its copy of the whole.
proof fn lemma_gather_fits(codec: CodecId)
    ensures
        launches_fit(1, gather_event(codec)),
{
    reveal(launches_fit);
    let e = gather_event(codec);
    lemma_tile_on(t_share(0), codec);
    lemma_tile_on(t_share(1), codec);
    lemma_rank_major_on(0, codec);
    lemma_rank_major_on(1, codec);
    assert(view_on(e.reads[0], b_share(0)) && view_on(e.reads[1], b_share(1)));
    assert(view_on(e.writes[0], b_gather(0)) && view_on(e.writes[1], b_gather(1)));
    assert(both_on(1, e, DeviceId(0)) && both_on(1, e, DeviceId(1)));
    assert(joint_quiet(e)) by {
        reveal(view_on);
    }
    assert forall|l: int, s: int|
        0 <= l < 2 && 0 <= s < e.launches[l].slots.len() implies slot_fits(
        1,
        e,
        e.launches[l],
        #[trigger] e.launches[l].slots[s],
    ) by {
        assert((l == 0 || l == 1) && (s == 0 || s == 1));
    }
}

proof fn lemma_gather_home(codec: CodecId)
    ensures
        contract_home(1, gather_contract(codec)),
{
    let k = gather_contract(codec);
    let e = gather_event(codec);
    lemma_gather_contract(codec);
    assert(e.launches[0].device == DeviceId(0) && e.launches[1].device == DeviceId(1));
    assert forall|r: nat| r < 2 implies view_home(1, e, #[trigger] tile_view(t_share(r), codec))
        && view_home(1, e, rm_view(r, codec)) && index_free(rm_view(r, codec)) by {
        lemma_launch_touches(e, r as int);
        lemma_names(e.launches[r as int], 0, b_share(r));
        lemma_names(e.launches[r as int], 1, b_gather(r));
        assert(named(e, b_share(r)) && named(e, b_gather(r)));
        lemma_tile_on(t_share(r), codec);
        lemma_on_home(1, e, tile_view(t_share(r), codec), b_share(r));
        lemma_rank_major_on(r, codec);
        lemma_on_home(1, e, rm_view(r, codec), b_gather(r));
        lemma_rank_major_view(r, codec);
    }
    assert(view_home(1, e, tile_view(t_share(0), codec)) && view_home(
        1,
        e,
        tile_view(t_share(1), codec),
    ));
    lemma_gather_fits(codec);
    assert(k.events[0].reads[0] == tile_view(t_share(0), codec) && k.events[0].reads[1]
        == tile_view(t_share(1), codec));
    assert(k.events[0].writes[0] == rm_view(0, codec) && k.events[0].writes[1] == rm_view(
        1,
        codec,
    ));
    lemma_no_pin();
    lemma_one_event_home(1, k);
}

/// Rank `r`'s launch of the sampler.
proof fn lemma_sample_event_home(r: nat, c: SampleCodecs)
    requires
        r < 2,
    ensures
        event_home(1, sampler_event(r, c)),
        launches_fit(1, sampler_event(r, c)),
        index_free(token_view(r, c)),
{
    let e = sampler_event(r, c);
    lemma_launch_touches(e, 0);
    lemma_names(e.launches[0], 0, b_logits(r));
    lemma_names(e.launches[0], 1, b_words(r));
    lemma_names(e.launches[0], 2, b_pos(r));
    lemma_names(e.launches[0], 3, b_token(r));
    lemma_tile_on(t_logits(r), c.real);
    lemma_table_on(b_words(r), 4, words(), c.word);
    lemma_table_on(b_pos(r), 8, 1, c.long);
    lemma_table_on(b_token(r), 8, 1, c.long);
    assert(launches_fit(1, e)) by {
        reveal(launches_fit);
        assert(view_on(e.reads[0], b_logits(r)) && view_on(e.reads[1], b_words(r)) && view_on(
            e.reads[2],
            b_pos(r),
        ) && view_on(e.writes[0], b_token(r)));
        assert forall|s: int| 0 <= s < 4 implies slot_fits(
            1,
            e,
            e.launches[0],
            #[trigger] e.launches[0].slots[s],
        ) by {
            assert(s == 0 || s == 1 || s == 2 || s == 3);
        }
    }
    lemma_tile_home(1, e, t_logits(r), c.real);
    lemma_table_home(1, e, b_words(r), 4, words(), c.word);
    lemma_table_home(1, e, b_pos(r), 8, 1, c.long);
    lemma_table_home(1, e, b_token(r), 8, 1, c.long);
    lemma_long_fact(r);
    lemma_long_home(1, e, b_pos(r));
    lemma_event_home(1, e);
}

/// The sampler reads each of its six input ports whole.
proof fn lemma_sampler_ports_read(c: SampleCodecs)
    ensures
        forall|p: int|
            0 <= p < 6 ==> (#[trigger] sampler_contract(c).inputs[p]).members.words.len() == 0
                && view_read(sampler_contract(c), sampler_contract(c).inputs[p].view),
{
    let k = sampler_contract(c);
    lemma_sampler_contract(c);
    assert forall|p: int| 0 <= p < 6 implies (#[trigger] k.inputs[p]).members.words.len() == 0
        && view_read(k, k.inputs[p].view) by {
        let (r, x) = (
            if p < 3 {
                0int
            } else {
                1int
            },
            if p < 3 {
                p
            } else {
                p - 3
            },
        );
        assert(k.events[r] == sampler_event(r as nat, c));
        assert(k.events[r].reads[x] == k.inputs[p].view);
    }
}

/// The sampler writes both token cells.
proof fn lemma_sampler_ports_written(c: SampleCodecs)
    ensures
        view_written(sampler_contract(c), token_view(0, c)),
        view_written(sampler_contract(c), token_view(1, c)),
{
    let k = sampler_contract(c);
    lemma_sampler_contract(c);
    assert(view_written(k, token_view(0, c))) by {
        assert(k.events[0].writes[0] == token_view(0, c));
    }
    assert(view_written(k, token_view(1, c))) by {
        assert(k.events[1].writes[0] == token_view(1, c));
    }
}

proof fn lemma_sampler_home(codec: CodecId)
    ensures
        contract_home(1, sampler_contract(sample_codecs(codec))),
{
    let c = sample_codecs(codec);
    let k = sampler_contract(c);
    lemma_sampler_contract(c);
    lemma_no_pin();
    lemma_sample_event_home(0, c);
    lemma_sample_event_home(1, c);
    lemma_sampler_ports_read(c);
    lemma_sampler_ports_written(c);
    lemma_cites(k);
    reveal(contract_home);
}

// ---------------------------------------------------------------- The two plans
proof fn lemma_load_home(codec: CodecId, u: int)
    requires
        0 <= u < 8,
    ensures
        contract_home(0, split_contracts(codec)[load_plan(codec).units[u].contract]),
{
    if host_place(u) {
        lemma_cut_home(lane(u), codec);
        lemma_load_cut_contract(codec, u);
    } else {
        lemma_shard_home(lane(u), codec);
        lemma_load_copy_contract(codec, u);
    }
}

proof fn lemma_load_cut_contract(codec: CodecId, u: int)
    requires
        0 <= u < 8,
        host_place(u),
    ensures
        split_contracts(codec)[load_plan(codec).units[u].contract] == local_contract(
            shard_local(load_shard(lane(u)), codec),
        ),
{
    crate::load_table::lemma_load_unit(codec, u);
    assert(load_shard(lane(u)) == crate::load_table::up_shard(lane(u)));
}

proof fn lemma_load_copy_contract(codec: CodecId, u: int)
    requires
        0 <= u < 8,
        !host_place(u),
    ensures
        split_contracts(codec)[load_plan(codec).units[u].contract] == copy_contract(
            shard_copy(load_shard(lane(u)), codec),
        ),
{
    crate::load_table::lemma_load_unit(codec, u);
    assert(load_shard(lane(u)) == crate::load_table::up_shard(lane(u)));
}

proof fn lemma_serve_copy_home(codec: CodecId, u: int)
    requires
        0 <= u < 12,
    ensures
        contract_home(1, split_contracts(codec)[serve_plan(codec).units[u].contract]),
{
    let (v, r) = (copy_unit_value(u), (u % 2) as nat);
    lemma_serve_plan_ingress(codec);
    crate::deploy::lemma_split_ingress_contracts(codec, v, r);
    if host_place(u) {
        assert(u == 4 * v + r);
        lemma_inbox_home(client_of(v), r, codec);
    } else {
        assert(u == 4 * v + 2 + r);
        lemma_stage_home(client_of(v), r, codec);
    }
}

proof fn lemma_serve_local_home(codec: CodecId, u: int)
    requires
        12 <= u < 21,
        u != 16,
    ensures
        contract_home(1, split_contracts(codec)[serve_plan(codec).units[u].contract]),
{
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    if u < 14 {
        lemma_norm_home((u - 12) as nat, codec);
    } else if u < 16 {
        lemma_part_home((u - 14) as nat, codec);
    } else if u < 19 {
        lemma_fnorm_home((u - 17) as nat, codec);
    } else {
        lemma_share_home((u - 19) as nat, codec);
    }
}

proof fn lemma_serve_collective_on_participants(codec: CodecId, u: int)
    requires
        u == 16 || 21 <= u < 27,
    ensures
        contract_home(1, split_contracts(codec)[serve_plan(codec).units[u].contract]),
{
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    if u == 16 {
        lemma_reduce_home(codec);
    } else if u == 21 {
        lemma_gather_home(codec);
    } else if u < 24 {
        lemma_permute_home((u - 22) as nat, codec);
    } else if u == 24 {
        lemma_sampler_home(codec);
    } else if u == 25 {
        lemma_readback_home(codec);
    } else {
        lemma_read_home(codec);
    }
}

pub proof fn lemma_unit_home(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: int,
    u: int,
)
    requires
        0 <= q < 2,
        0 <= u < d_split(g1, p, z, codec).plans[q].units.len(),
    ensures
        contract_home(q as nat, contract_of(d_split(g1, p, z, codec), q as nat, u)),
{
    let d = d_split(g1, p, z, codec);
    if q == 0 {
        assert(d.plans[q].units == load_plan(codec).units);
        lemma_load_plan_units(codec);
        lemma_load_home(codec, u);
    } else {
        assert(d.plans[q].units == serve_plan(codec).units);
        lemma_serve_plan_ingress(codec);
        if u < 12 {
            lemma_serve_copy_home(codec, u);
        } else if u < 21 && u != 16 {
            lemma_serve_local_home(codec, u);
        } else {
            lemma_serve_collective_on_participants(codec, u);
        }
    }
}

/// A plan's own buffer is in its frame, on the device the deployment gives it.
pub proof fn lemma_home_frame(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: int,
    b: BufferId,
)
    requires
        0 <= q < 2,
        plan_buffer(q as nat, b.0),
    ensures
        d_split(g1, p, z, codec).plans[q].frame.buffers.contains_key(b),
        coral_spec::execution::plan_verifier::buffer_device(
            d_split(g1, p, z, codec).plans[q].frame,
            b,
        ) == crate::deploy::buffer_device(b.0),
{
    lemma_split_frames(g1, p, z, codec);
    lemma_serve_frame(z);
    lemma_load_frame(z);
    let f = d_split(g1, p, z, codec).plans[q].frame;
    assert(f.buffers.contains_key(b) && f.buffers[b] == own_buffer(b.0));
    assert(f.allocs.contains_key(AllocId(b.0)) && f.allocs[AllocId(b.0)] == own_alloc(b.0));
}

/// **Every event of both plans touches memory of its own launches' devices only.**
pub proof fn lemma_split_launches(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        events_touch_own_devices(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    lemma_split_frames(g1, p, z, codec);
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies cites_its_events(
        #[trigger] contract_of(d, q as nat, u),
    ) && peers_copy_only(contract_of(d, q as nat, u)) by {
        lemma_unit_home(g1, p, z, codec, q, u);
        reveal(contract_home);
    }
    assert forall|q: int, u: int, j: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() implies event_on_devices(
        d.plans[q].frame,
        #[trigger] contract_of(d, q as nat, u).events[j],
    ) && contract_of(d, q as nat, u).events[j].launches.len() > 0 && event_launches_ok(
        d.devices,
        d.plans[q].frame,
        contract_of(d, q as nat, u).events[j],
    ) by {
        lemma_unit_home(g1, p, z, codec, q, u);
        lemma_home_on_devices(g1, p, z, codec, q, contract_of(d, q as nat, u), j);
        lemma_home_launches(g1, p, z, codec, q, contract_of(d, q as nat, u), j);
    }
}

/// **The two collectives of the serving plan are plain**: they state no fact, and their views read
/// no word.
pub proof fn lemma_split_joints(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        joints_plain(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    lemma_split_frames(g1, p, z, codec);
    reveal(joints_plain);
    reveal(joint_plain);
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() && contract_of(d, q, u).events[j].launches.len()
            > 1 implies joint_plain(d, q, contract_of(d, q, u).events[j]) by {
        let e = contract_of(d, q, u).events[j];
        lemma_unit_home(g1, p, z, codec, q as int, u);
        assert(launches_fit(q, e)) by {
            reveal(contract_home);
        }
        assert(joint_quiet(e)) by {
            reveal(launches_fit);
        }
        assert forall|k: int, b: BufferId| 0 <= k < e.reads.len() implies !#[trigger] view_loads(
            e.reads[k],
            b,
        ) by {
            assert(index_free(e.reads[k]));
        }
        assert forall|k: int, b: BufferId| 0 <= k < e.writes.len() implies !#[trigger] view_loads(
            e.writes[k],
            b,
        ) by {
            assert(index_free(e.writes[k]));
        }
        lemma_no_index_words(e.reads);
        lemma_no_index_words(e.writes);
    }
}

/// **The two collectives of the serving plan run on both GPUs, one launch on each**, and no other
/// event names a communicator.
pub proof fn lemma_split_comms(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        collectives_call_every_device(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    let on = ISet::new(|x: DeviceId| x.0 < 2);
    lemma_split_frames(g1, p, z, codec);
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies {
        let e = contract_of(d, q, u).events[j];
        one_launch_each(e) && (event_comm(e) is Some ==> forall|x: DeviceId| #[trigger]
            launched_on(e, x) <==> on.contains(x))
    } by {
        let e = contract_of(d, q, u).events[j];
        lemma_unit_home(g1, p, z, codec, q as int, u);
        assert(launches_fit(q, e)) by {
            reveal(contract_home);
        }
        lemma_fit_comm(q, e);
        assert forall|x: DeviceId|
            event_comm(e) is Some && on.contains(x) implies #[trigger] launched_on(e, x) by {
            assert(e.launches[x.0 as int].device == x);
        }
    }
    lemma_comms_whole(d, on);
}

/// An event has one launch and no communicator, or one launch on each of the two GPUs.
proof fn lemma_fit_comm(q: nat, e: AtomicEvent)
    requires
        launches_fit(q, e),
    ensures
        one_launch_each(e),
        event_comm(e) is Some ==> e.launches.len() == 2 && e.launches[0].device == DeviceId(0)
            && e.launches[1].device == DeviceId(1),
{
    reveal(launches_fit);
    reveal(one_launch_each);
}

/// Every launch of a home contract is well formed, as the core states it.
proof fn lemma_home_launches(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: int,
    k: KernelContract,
    j: int,
)
    requires
        0 <= q < 2,
        contract_home(q as nat, k),
        0 <= j < k.events.len(),
    ensures
        k.events[j].launches.len() > 0,
        event_launches_ok(split_devices(), d_split(g1, p, z, codec).plans[q].frame, k.events[j]),
{
    reveal(event_launches_ok);
    reveal(contract_home);
    let e = k.events[j];
    let f = d_split(g1, p, z, codec).plans[q].frame;
    assert(event_home(q as nat, e) && launches_fit(q as nat, e));
    lemma_fit_launches(q as nat, e);
    assert forall|l: int|
        0 <= l < e.launches.len() && launches_span_devices(
            e,
        ) implies #[trigger] reads_and_writes_on(f, e, e.launches[l].device) by {
        reveal(launches_fit);
        reveal(launches_span_devices);
        assert(both_on(q as nat, e, e.launches[l].device));
        lemma_both_ways(g1, p, z, codec, q, e, e.launches[l].device);
    }
    assert forall|l: int, s: int|
        0 <= l < e.launches.len() && 0 <= s
            < e.launches[l].slots.len() implies match #[trigger] e.launches[l].slots[s] {
        ArgSlot::Ptr { buffer, .. } => event_accesses(e, buffer) && reaches(
            e.launches[l],
            buffer_device(f, buffer),
        ),
        ArgSlot::Scalar { .. } | ArgSlot::Null => true,
    } by {
        reveal(launches_fit);
        let slot = e.launches[l].slots[s];
        assert(launch_fits(q as nat, e, e.launches[l]) && slot_fits(
            q as nat,
            e,
            e.launches[l],
            slot,
        ));
        if let ArgSlot::Ptr { buffer, .. } = slot {
            lemma_views_access(e, buffer);
            lemma_home_frame(g1, p, z, codec, q, buffer);
        }
    }
    if !launches_on_host(split_devices(), e) {
        assert forall|b: BufferId| #[trigger] event_touches(e, b) implies slot_names(e, f, b) by {
            reveal(event_home);
            assert(home(q as nat, e, b));
            lemma_home_frame(g1, p, z, codec, q, b);
            lemma_named_slot(e, f, b);
        }
    }
}

/// Reading and writing a plan's buffers there is doing so in its frame.
proof fn lemma_both_ways(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: int,
    e: AtomicEvent,
    dev: DeviceId,
)
    requires
        0 <= q < 2,
        both_on(q as nat, e, dev),
    ensures
        reads_and_writes_on(d_split(g1, p, z, codec).plans[q].frame, e, dev),
{
    reveal(reads_and_writes_on);
    let f = d_split(g1, p, z, codec).plans[q].frame;
    let (v, b) = choose|v: int, b: BufferId|
        0 <= v < e.reads.len() && #[trigger] view_on(e.reads[v], b) && plan_buffer(q as nat, b.0)
            && crate::deploy::buffer_device(b.0) == dev;
    lemma_home_frame(g1, p, z, codec, q, b);
    lemma_on_touched(e.reads[v], b);
    assert(view_touches(e.reads[v], b) && buffer_device(f, b) == dev);
    let (x, c) = choose|x: int, c: BufferId|
        0 <= x < e.writes.len() && #[trigger] view_on(e.writes[x], c)
            && e.writes[x].write_units.len() > 0 && plan_buffer(q as nat, c.0)
            && crate::deploy::buffer_device(c.0) == dev;
    lemma_home_frame(g1, p, z, codec, q, c);
    assert(cells_in(e.writes[x].write_units, c)) by {
        reveal(view_on);
        assert(e.writes[x].write_units[0].buffer == c);
    }
    assert(buffer_device(f, c) == dev);
}

/// The clauses that read the launches alone.
proof fn lemma_fit_launches(q: nat, e: AtomicEvent)
    requires
        launches_fit(q, e),
    ensures
        e.launches.len() > 0,
        launches_span_devices(e) ==> e.launches[0].comm is Some && forall|l: int|
            0 <= l < e.launches.len() ==> (#[trigger] e.launches[l]).comm == e.launches[0].comm,
        !launches_span_devices(e) ==> forall|l: int|
            0 <= l < e.launches.len() ==> (#[trigger] e.launches[l]).comm is None,
        forall|l: int|
            0 <= l < e.launches.len() && (#[trigger] e.launches[l]).peer is Some
                ==> e.launches.len() == 1,
        forall|l: int| 0 <= l < e.launches.len() ==> launch_terms_static(#[trigger] e.launches[l]),
{
    reveal(launches_fit);
    reveal(launches_span_devices);
    reveal(launch_terms_static);
    if e.launches.len() == 2 {
        assert(e.launches[0].device != e.launches[1].device);
        assert(launches_span_devices(e));
    }
    assert forall|l: int| 0 <= l < e.launches.len() implies launch_terms_static(
        #[trigger] e.launches[l],
    ) by {
        assert(launch_fits(q, e, e.launches[l]));
        assert forall|s: int|
            0 <= s < e.launches[l].slots.len() implies match #[trigger] e.launches[l].slots[s] {
            ArgSlot::Ptr { offset, .. } => offset.words.len() == 0,
            ArgSlot::Scalar { value, .. } => value.words.len() == 0,
            ArgSlot::Null => true,
        } by {
            assert(slot_fits(q, e, e.launches[l], e.launches[l].slots[s]));
        }
    }
}

/// A named buffer has a pointer slot, unless the launch is the host's.
proof fn lemma_named_slot(e: AtomicEvent, f: ArgFrame, b: BufferId)
    requires
        named(e, b),
        !launches_on_host(split_devices(), e),
        buffer_device(f, b) == crate::deploy::buffer_device(b.0),
    ensures
        slot_names(e, f, b),
{
    reveal(launches_on_host);
    reveal(slot_names);
    let l = choose|l: int|
        0 <= l < e.launches.len() && names(#[trigger] e.launches[l], b) && reaches(
            e.launches[l],
            crate::deploy::buffer_device(b.0),
        );
    assert(!is_host(split_devices(), e.launches[l].device));
    assert(split_devices()[2].kind is Host && split_devices()[3].kind is Host);
    let s = choose|s: int|
        0 <= s < e.launches[l].slots.len() && #[trigger] e.launches[l].slots[s] == ptr_to(b);
    assert(e.launches[l].slots[s] == ptr_to(b));
}

proof fn lemma_home_on_devices(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: int,
    k: KernelContract,
    j: int,
)
    requires
        0 <= q < 2,
        contract_home(q as nat, k),
        0 <= j < k.events.len(),
    ensures
        event_on_devices(d_split(g1, p, z, codec).plans[q].frame, k.events[j]),
{
    reveal(contract_home);
    reveal(event_home);
    let e = k.events[j];
    let f = d_split(g1, p, z, codec).plans[q].frame;
    assert(event_home(q as nat, e));
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies f.buffers.contains_key(b)
        && may_touch(e, coral_spec::execution::plan_verifier::buffer_device(f, b)) by {
        lemma_home_frame(g1, p, z, codec, q, b);
    }
    assert forall|b: BufferId| #[trigger] event_states(e, b) implies f.buffers.contains_key(b)
        && may_touch(e, coral_spec::execution::plan_verifier::buffer_device(f, b)) by {
        lemma_home_frame(g1, p, z, codec, q, b);
    }
}

} // verus!
