//! Two events that share no device (`share_card`) share no byte that one writes and the other
//! names, and what makes two events meet (`events_meet`). A plan orders only events that meet
//! (`plan_hb`, `hb_edge`, `plan_edge`), in one unit as between two. Of a pair on two devices this
//! file shows that it cannot conflict, and that a writer between a fact's source and its reader
//! misses the fact. Of a pair on one device that shares no tile the plan verifier shows it, from
//! its lists of tiles.
//!
//! Part 1 is about buffers alone (`lemma_shared_alloc_shares_card`); part 2 about bytes
//! (`lemma_apart_events_disjoint`), with the forms the reaching and conflict checks read
//! (`lemma_apart_writes_miss`, `lemma_unmet_events_write_apart`).
//!
//! Limits. All of it is inside one plan: between invocations the host side is
//! `host_buffers_ordered`'s and `slots_kept`'s. "On two devices" compares device numbers: two hosts
//! over one memory would share no peer, and two copies through them would count as apart. The check
//! at open (offsets over all hosts) is what excludes that.
#![allow(
    unused_imports,
    reason = "statements and proofs only: every item here is erased by plain cargo"
)]
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use crate::execution::run::host_static::*;
use coral_spec::execution::run::host_static::*;
use vstd::prelude::*;

verus! {

/// Event `at.1` of unit `at.0` of plan `q`.
// verus-lint: allow(no-new-open-spec-theorems): a name for contract_of(..).events[..], unfolded by its callers
pub open spec fn event_at(d: Deployment, q: nat, at: (int, int)) -> AtomicEvent {
    contract_of(d, q, at.0).events[at.1]
}

/// Two events of a plan that share no device, and the static facts the lemmas below rest on: every
/// event names only buffers on devices it may touch (`event_on_devices`), every copy's peer is a
/// host, no two copies on two devices share a host allocation one of them writes, and host bytes
/// stay in their buffers.
// verus-lint: allow(no-new-open-spec-theorems): the premise list of the lemmas below, which the plan verifier assembles
#[verifier::opaque]
pub open spec fn apart_pair(d: Deployment, q: nat, at: (int, int), at2: (int, int)) -> bool {
    &&& q < d.plans.len() && plan_event(d, q, at.0, at.1) && plan_event(d, q, at2.0, at2.1)
    &&& event_on_devices(d.plans[q as int].frame, event_at(d, q, at))
    &&& event_on_devices(d.plans[q as int].frame, event_at(d, q, at2))
    &&& copy_peers_host(d) && host_copies_meet(d) && host_bytes_in_buffers(d)
    &&& !share_card(event_at(d, q, at), event_at(d, q, at2))
}

/// Two events that may both touch device `x` and share none as `share_card` says are copies, one
/// launch each, with `x` as their peer, on two different devices; and `x` is a host.
proof fn lemma_apart_copies(d: Deployment, q: nat, at: (int, int), at2: (int, int), x: DeviceId)
    requires
        q < d.plans.len(),
        plan_event(d, q, at.0, at.1),
        plan_event(d, q, at2.0, at2.1),
        copy_peers_host(d),
        may_touch(event_at(d, q, at), x),
        may_touch(event_at(d, q, at2), x),
        !share_card(event_at(d, q, at), event_at(d, q, at2)),
    ensures
        event_at(d, q, at).launches.len() == 1 && event_at(d, q, at2).launches.len() == 1,
        event_at(d, q, at).launches[0].peer == Some(x) && event_at(d, q, at2).launches[0].peer
            == Some(x),
        event_at(d, q, at).launches[0].device != event_at(d, q, at2).launches[0].device,
        is_host(d.devices, x),
{
    let (e, e2) = (event_at(d, q, at), event_at(d, q, at2));
    reveal(share_card);
    if launched_on(e, x) {
        assert((launched_on(e, x) && may_touch(e2, x)) || (launched_on(e2, x) && may_touch(e, x)));
    }
    if launched_on(e2, x) {
        assert((launched_on(e, x) && may_touch(e2, x)) || (launched_on(e2, x) && may_touch(e, x)));
    }
    let y = e.launches[0].device;
    if y == e2.launches[0].device {
        assert(launched_on(e, y));
        assert(launched_on(e2, y));
        assert((launched_on(e, y) && may_touch(e2, y)) || (launched_on(e2, y) && may_touch(e, y)));
    }
    reveal(copy_peers_host);
    let qi = q as int;
    assert(contract_of(d, qi as nat, at.0) == contract_of(d, q, at.0));
    assert(0 <= qi < d.plans.len() && 0 <= at.0 < d.plans[qi].units.len() && 0 <= at.1
        < contract_of(d, qi as nat, at.0).events.len());
    assert(0 < contract_of(d, qi as nat, at.0).events[at.1].launches.len());
    assert(match (contract_of(d, qi as nat, at.0).events[at.1].launches[0]).peer {
        Some(p) => is_host(d.devices, p),
        None => true,
    });
}

/// Sharing a device is symmetric.
pub proof fn lemma_share_card_sym(a: AtomicEvent, b: AtomicEvent)
    requires
        share_card(a, b),
    ensures
        share_card(b, a),
{
    reveal(share_card);
    let x = choose|x: DeviceId|
        (launched_on(a, x) && may_touch(b, x)) || (launched_on(b, x) && may_touch(a, x));
    assert((launched_on(b, x) && may_touch(a, x)) || (launched_on(a, x) && may_touch(b, x)));
}

/// Meeting is symmetric.
pub proof fn lemma_events_meet_sym(f: ArgFrame, a: AtomicEvent, b: AtomicEvent)
    requires
        events_meet(f, a, b),
    ensures
        events_meet(f, b, a),
{
    reveal(events_meet);
    lemma_share_card_sym(a, b);
}

/// Two events that meet share a device.
pub proof fn lemma_meet_shares_card(f: ArgFrame, a: AtomicEvent, b: AtomicEvent)
    requires
        events_meet(f, a, b),
    ensures
        share_card(a, b),
{
    reveal(events_meet);
}

/// The event that leaves a fact and the one that asks it meet, on a device that they share.
pub proof fn lemma_fact_meets(f: ArgFrame, a: AtomicEvent, b: AtomicEvent, g: int, k: int)
    requires
        share_card(a, b),
        0 <= g < a.int_post.len(),
        0 <= k < b.int_pre.len(),
        a.int_post[g] == b.int_pre[k],
    ensures
        events_meet(f, a, b),
{
    reveal(events_meet);
    reveal(hands_a_fact);
}

/// An event that writes a tile and one whose contract names it meet, on a device that they share.
pub proof fn lemma_tile_meets(f: ArgFrame, a: AtomicEvent, b: AtomicEvent, x: BufferId, y: BufferId)
    requires
        share_card(a, b),
        event_writes_buffer(a, x),
        event_accesses(b, y),
        tiles_meet(f, x, y),
    ensures
        events_meet(f, a, b),
{
    reveal(events_meet);
    reveal(stores_where_read);
}

/// Two events that name one communicator meet, on a card that they share.
pub proof fn lemma_comm_meets(f: ArgFrame, a: AtomicEvent, b: AtomicEvent)
    requires
        share_card(a, b),
        event_comm(a) is Some && event_comm(a) == event_comm(b),
    ensures
        events_meet(f, a, b),
{
    reveal(events_meet);
}

/// Two events of several launches each meet, on a card that they share.
pub proof fn lemma_joints_meet(f: ArgFrame, a: AtomicEvent, b: AtomicEvent)
    requires
        share_card(a, b),
        a.launches.len() > 1 && b.launches.len() > 1,
    ensures
        events_meet(f, a, b),
{
    reveal(events_meet);
}

// ---------------------------------------------------------------- Part 1: buffers
/// **Two events of a plan where one writes an allocation the other touches or states a fact about
/// share a device** (no bytes: from the devices each may touch, the copies' host peers, and
/// `host_copies_meet`).
pub proof fn lemma_shared_alloc_shares_card(
    d: Deployment,
    q: nat,
    at: (int, int),
    at2: (int, int),
    b: BufferId,
    b2: BufferId,
)
    requires
        q < d.plans.len(),
        plan_event(d, q, at.0, at.1),
        plan_event(d, q, at2.0, at2.1),
        event_on_devices(d.plans[q as int].frame, event_at(d, q, at)),
        event_on_devices(d.plans[q as int].frame, event_at(d, q, at2)),
        copy_peers_host(d),
        host_copies_meet(d),
        d.plans[q as int].frame.buffers.contains_key(b),
        d.plans[q as int].frame.buffers.contains_key(b2),
        d.plans[q as int].frame.buffers[b].alloc == d.plans[q as int].frame.buffers[b2].alloc,
        event_writes_buffer(event_at(d, q, at), b),
        event_touches(event_at(d, q, at2), b2) || event_states(event_at(d, q, at2), b2),
    ensures
        share_card(event_at(d, q, at), event_at(d, q, at2)),
{
    let (e, e2) = (event_at(d, q, at), event_at(d, q, at2));
    let f = d.plans[q as int].frame;
    if !share_card(e, e2) {
        reveal(event_writes_buffer);
        // The writer touches its buffer: a write unit lies in it.
        let k = choose|k: int|
            0 <= k < e.writes.len() && cells_in(#[trigger] e.writes[k].write_units, b);
        let c = choose|c: int|
            0 <= c < e.writes[k].write_units.len() && (#[trigger] e.writes[k].write_units[c]).buffer
                == b;
        assert(cells_touch(e.writes[k].write_units, b));
        assert(view_touches(e.writes[k], b));
        assert(event_touches(e, b));
        let x = buffer_device(f, b);
        assert(buffer_device(f, b2) == x);
        lemma_apart_copies(d, q, at, at2, x);
        assert(copies_share_alloc(f, d.devices, e, e2, b, b2)) by {
            reveal(copies_share_alloc);
        }
        reveal(host_copies_meet);
        let qi = q as int;
        assert(contract_of(d, qi as nat, at.0) == contract_of(d, q, at.0));
        assert(contract_of(d, qi as nat, at2.0) == contract_of(d, q, at2.0));
        assert(plan_event(d, qi as nat, at.0, at.1) && plan_event(d, qi as nat, at2.0, at2.1));
        assert(!copies_share_alloc(
            d.plans[qi].frame,
            d.devices,
            contract_of(d, qi as nat, at.0).events[at.1],
            contract_of(d, qi as nat, at2.0).events[at2.1],
            b,
            b2,
        ));
    }
}

/// **Two events of a plan meet when one writes a buffer and the other's contract names one that
/// shares a tile with it.**
pub proof fn lemma_shared_tile_meets(
    d: Deployment,
    q: nat,
    at: (int, int),
    at2: (int, int),
    b: BufferId,
    b2: BufferId,
)
    requires
        q < d.plans.len(),
        plan_event(d, q, at.0, at.1),
        plan_event(d, q, at2.0, at2.1),
        event_on_devices(d.plans[q as int].frame, event_at(d, q, at)),
        event_on_devices(d.plans[q as int].frame, event_at(d, q, at2)),
        copy_peers_host(d),
        host_copies_meet(d),
        d.plans[q as int].frame.buffers.contains_key(b),
        d.plans[q as int].frame.buffers.contains_key(b2),
        tiles_meet(d.plans[q as int].frame, b, b2),
        event_writes_buffer(event_at(d, q, at), b),
        event_accesses(event_at(d, q, at2), b2),
    ensures
        events_meet(d.plans[q as int].frame, event_at(d, q, at), event_at(d, q, at2)),
{
    reveal(tiles_meet);
    lemma_access_touches(event_at(d, q, at2), b2);
    lemma_shared_alloc_shares_card(d, q, at, at2, b, b2);
    lemma_tile_meets(d.plans[q as int].frame, event_at(d, q, at), event_at(d, q, at2), b, b2);
}

// ---------------------------------------------------------------- Part 2: bytes
/// A byte event `at` of plan `q` names at memory `m`: its read views' footprint, its write views'
/// bytes and index words, and its `int_pre` and `int_post` footprints (what `host_bytes_in_buffers`
/// and `lemma_contract_bytes_on_devices` cover).
// verus-lint: allow(no-new-open-spec-theorems): five byte sets, which callers read as stated
pub open spec fn names_byte(
    d: Deployment,
    q: nat,
    at: (int, int),
    args: Args,
    m: Mem,
    x: Addr,
) -> bool {
    let e = event_at(d, q, at);
    ||| views_footprint(m, args, e.reads).contains(x)
    ||| views_write_bytes(m, args, e.writes).contains(x)
    ||| views_index_words(args, e.writes).contains(x)
    ||| asserts_footprint(m, args, e.int_pre).contains(x)
    ||| asserts_footprint(m, args, e.int_post).contains(x)
}

/// **Two events of a plan that share no device share no byte that the first writes and the second
/// names**, at any two memories, for every argument the plan's frame admits.
pub proof fn lemma_apart_events_disjoint(
    d: Deployment,
    q: nat,
    at: (int, int),
    at2: (int, int),
    args: Args,
    ms: (Mem, Mem),
    x: Addr,
)
    requires
        apart_pair(d, q, at, at2),
        args_ok(d, q, args),
        views_write_bytes(ms.0, args, event_at(d, q, at).writes).contains(x),
    ensures
        !names_byte(d, q, at2, args, ms.1, x),
{
    reveal(apart_pair);
    let (e, e2) = (event_at(d, q, at), event_at(d, q, at2));
    let (m1, m2) = ms;
    let f = d.plans[q as int].frame;
    if names_byte(d, q, at2, args, m2, x) {
        lemma_contract_bytes_on_devices(d, q, args, e, m1, x);
        lemma_contract_bytes_on_devices(d, q, args, e2, m2, x);
        lemma_apart_copies(d, q, at, at2, x.device);
        reveal(host_bytes_in_buffers);
        reveal(host_byte_in_buffer);
        assert(host_byte_in_buffer(d, q, args, contract_of(d, q, at.0).events[at.1], m1, x));
        assert(host_byte_in_buffer(d, q, args, contract_of(d, q, at2.0).events[at2.1], m2, x));
        let b = choose|b: BufferId|
            f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b)) && event_accesses(
                e,
                b,
            ) && #[trigger] buffer_bytes(args, f, b).contains(x) && (views_write_bytes(
                m1,
                args,
                e.writes,
            ).contains(x) ==> event_writes_buffer(e, b));
        let b2 = choose|b2: BufferId|
            f.buffers.contains_key(b2) && is_host(d.devices, buffer_device(f, b2))
                && event_accesses(e2, b2) && #[trigger] buffer_bytes(args, f, b2).contains(x) && (
            views_write_bytes(m2, args, e2.writes).contains(x) ==> event_writes_buffer(e2, b2));
        if f.buffers[b].alloc != f.buffers[b2].alloc {
            assert(buffer_bytes(args, f, b).disjoint(buffer_bytes(args, f, b2)));
        }
        lemma_access_touches(e2, b2);
        lemma_shared_alloc_shares_card(d, q, at, at2, b, b2);
    }
}

/// **A writer that shares no device with an event misses every integer fact that event states after
/// it** (`writes_disjoint_from_fact`): the reaching check's writer between a source and its reader.
pub proof fn lemma_apart_writes_miss(
    d: Deployment,
    q: nat,
    at: (int, int),
    at2: (int, int),
    args: Args,
    g: int,
)
    requires
        apart_pair(d, q, at, at2),
        args_ok(d, q, args),
        0 <= g < event_at(d, q, at2).int_post.len(),
    ensures
        writes_disjoint_from_fact(event_at(d, q, at), args, event_at(d, q, at2).int_post[g]),
{
    let (e, e2) = (event_at(d, q, at), event_at(d, q, at2));
    assert forall|m1: Mem, m2: Mem| #[trigger]
        ints_hold(e.int_pre, m1, args) implies views_write_bytes(m1, args, e.writes).disjoint(
        #[trigger] footprint(m2, args, e2.int_post[g]),
    ) by {
        assert forall|x: Addr| views_write_bytes(m1, args, e.writes).contains(x) implies !footprint(
            m2,
            args,
            e2.int_post[g],
        ).contains(x) by {
            lemma_apart_events_disjoint(d, q, at, at2, args, (m1, m2), x);
            if footprint(m2, args, e2.int_post[g]).contains(x) {
                assert(asserts_footprint(m2, args, e2.int_post).contains(x));
            }
        }
    }
}

/// **A writer that shares no device with an event writes none of its table bytes, `int_post` bytes,
/// read bytes or write bytes** (`spares_index_words_of` and `writes_disjoint_from`, at any two
/// memories): the conflict check's unordered pair.
pub proof fn lemma_unmet_events_write_apart(
    d: Deployment,
    q: nat,
    at: (int, int),
    at2: (int, int),
    args: Args,
    ms: (Mem, Mem),
)
    requires
        apart_pair(d, q, at, at2),
        args_ok(d, q, args),
    ensures
        spares_index_words_of(d, q, args, at.0, at.1, at2.0, at2.1, ms.0, ms.1),
        writes_disjoint_from(d, q, args, at.0, at.1, at2.0, at2.1, ms.0, ms.1),
{
    let (e, e2) = (event_at(d, q, at), event_at(d, q, at2));
    let (m1, m2) = ms;
    let w = views_write_bytes(m1, args, e.writes);
    assert forall|x: Addr| w.contains(x) implies !pre_tables(m2, args, e2).contains(x)
        && !asserts_footprint(m2, args, e2.int_post).contains(x) && !views_footprint(
        m2,
        args,
        e2.reads,
    ).contains(x) && !views_write_bytes(m2, args, e2.writes).contains(x) by {
        lemma_apart_events_disjoint(d, q, at, at2, args, ms, x);
        if views_index_words(args, e2.reads).contains(x) {
            let k = choose|k: int|
                0 <= k < e2.reads.len() && #[trigger] view_index_words(args, e2.reads[k]).contains(
                    x,
                );
            let pt = choose|pt: Point| #[trigger]
                in_box(args, pt, e2.reads[k].rank, e2.reads[k].bounds) && (guards_reads(
                    args,
                    pt,
                    e2.reads[k].guards,
                ).contains(x) || cells_reads(args, pt, e2.reads[k].cells).contains(x)
                    || cells_reads(args, pt, e2.reads[k].write_units).contains(x));
            assert(view_footprint(m2, args, e2.reads[k]).contains(x));
            assert(views_footprint(m2, args, e2.reads).contains(x));
        }
    }
    assert(w.disjoint(pre_tables(m2, args, e2)));
    assert(w.disjoint(asserts_footprint(m2, args, e2.int_post)));
    assert(w.disjoint(views_footprint(m2, args, e2.reads)));
    assert(w.disjoint(views_write_bytes(m2, args, e2.writes)));
}

} // verus!
