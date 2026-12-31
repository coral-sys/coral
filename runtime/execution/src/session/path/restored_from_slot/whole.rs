//! **A restore copies the whole slot** (`lemma_slot_whole`): the host memory that the event of a
//! copy out of a host cache slot names is exactly that slot. The copy reads the slot, so the slot
//! lies in the one host buffer that the event touches. That buffer lies in one home of its record.
//! The slot is itself a whole home made at startup, and those share no byte.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use {
    super::writers::{
        lemma_card_buffer, lemma_item, lemma_plan_checks, lemma_record, lemma_slot_home,
    },
    crate::session::args_given::{range_from_open, ranges_from_open},
    crate::session::control::built::{built_item, copy_right},
    crate::session::homes::opened::is_renamed_allocation_range,
    crate::session::homes::{
        buffer_placed, allocation_bytes, allocation_fits_range, allocation_ranges_ok,
        lemma_in_home, lemma_placed_named, one_memory_apart, placed,
    },
    crate::session::host_writes::{records_placed, SessionPlaces},
    crate::session::inbox_names::allocation_ranges_below,
    crate::session::kept_args::memory_of,
    crate::session::path::groups::{lemma_path, lemma_state, path_holds},
    crate::session::path::view::PathView,
    crate::session::rules::host_homes::buffer_allocation,
    crate::session::rules::kept_waits::event_at,
    coral_runtime_runner::runner::entries::lemma_launches_on_range,
    coral_runtime_runner::runner::record::last_use::uses,
    coral_runtime_runner::runner::record::{lemma_item_parts, owner_id, Doing},
    coral_plan_ir::data::FrameData,
    coral_plan_devices::copy::meets::named::lemma_copy_reads_named,
    coral_plan_devices::copy::meets::plan::lemma_copy_planned,
    coral_plan_devices::copy::meets::run::lemma_copy_touches,
    coral_plan_devices::devices::lemma_plan_den,
    coral_runtime_plugin::plugin::backend::{copy_sent, packs, Backend, DevRange, HostKernel},
    coral_theorems::execution::plan_verifier::lemma_access_touches,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::{views_footprint, views_write_bytes, Launch},
    coral_spec::execution::host::ptr_word,
    coral_spec::execution::memory::{Addr, Args, BufferId, DeviceId, Mem},
    coral_spec::execution::run::host_static::{
        host_buffer_users, host_buffers_have_one_use, host_byte_in_buffer, host_bytes_in_buffers,
        names_host_buffer,
    },
    coral_spec::execution::run::*,
};
use vstd::prelude::*;

verus! {

/// The arguments of a copy's one call: where it reads, and how many bytes.
proof fn lemma_copy_words<B: Backend>(
    ls: Seq<Launch>,
    x: DeviceId,
    args: Args,
    ends: (DevRange, DevRange),
    m: Mem,
)
    requires
        copy_right::<B>(ls, x, args, ends.0, ends.1) && ls.len() == 1,
    ensures
        received(ls[0], args, m)[0] == SlotWord::Ptr(Some(ends.0.addr())),
        received(ls[0], args, m)[2] == SlotWord::Scalar(Some(ends.0.len() as int), 8),
{
    let s = copy_sent(B::copy_code(), seq![ends]);
    assert(packs(ls, x, args, m, seq![s]));
    lemma_launches_on_range(ls, x);
    reveal(packs);
    assert(seq![s][0] == s);
    assert(launches_on(ls, x)[0] == 0);
    reveal(copy_sent);
    assert(seq![ends][0] == ends);
    assert(0int % 3 == 0 && 2int % 3 == 2 && 0int / 3 == 0 && 2int / 3 == 0);
    assert(s.words[0] == ptr_word(ends.0.addr()));
}

/// **A host byte that an event may read lies in a host buffer that it touches.**
proof fn lemma_read_buffer(d: Deployment, r: Run, e: EventRef, m: Mem, a: Addr) -> (b: BufferId)
    requires
        host_bytes_in_buffers(d) && host_buffers_have_one_use(d),
        is_event(d, r, e) && args_ok(
            d,
            r.invocations[e.step as int].plan,
            r.invocations[e.step as int].args,
        ),
        views_footprint(m, r.invocations[e.step as int].args, event_of(d, r, e).reads).contains(a)
            && is_host(d.devices, a.device),
    ensures
        event_touches(event_of(d, r, e), b) && is_host(
            d.devices,
            buffer_device(d.plans[r.invocations[e.step as int].plan as int].frame, b),
        ),
        buffer_bytes(
            r.invocations[e.step as int].args,
            d.plans[r.invocations[e.step as int].plan as int].frame,
            b,
        ).contains(a),
{
    let (q, args) = (r.invocations[e.step as int].plan, r.invocations[e.step as int].args);
    let (f, ev) = (d.plans[q as int].frame, event_of(d, r, e));
    assert(host_byte_in_buffer(d, q, args, ev, m, a)) by {
        reveal(host_bytes_in_buffers);
        assert(plan_event(d, q, e.unit as int, e.local as int));
    }
    reveal(host_byte_in_buffer);
    let b = choose|b: BufferId|
        f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b)) && event_accesses(
            ev,
            b,
        ) && #[trigger] buffer_bytes(args, f, b).contains(a) && (views_write_bytes(
            m,
            args,
            ev.writes,
        ).contains(a) ==> event_writes_buffer(ev, b));
    lemma_access_touches(ev, b);
    assert(names_host_buffer(d, q, e.unit as int, e.local as int, b)) by {
        reveal(names_host_buffer);
    }
    assert(host_buffer_users(d, q, b)) by {
        reveal(host_buffers_have_one_use);
    }
    reveal(host_buffer_users);
    b
}

/// A byte of a buffer lies in the home that its record gives the buffer, and on the buffer's
/// device.
proof fn lemma_byte_home(d: Deployment, r: Run, places: SessionPlaces, k: int, b: BufferId, a: Addr)
    requires
        records_placed(d, r, places),
        0 <= k < r.invocations.len(),
        buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(a),
    ensures
        allocation_bytes(buffer_allocation(r, places, k, b)).contains(a) && a.device
            == buffer_device(d.plans[r.invocations[k].plan as int].frame, b),
        ({
            let (fd, ats) = (
                places.frames[r.invocations[k].plan as int],
                (places.allocation_homes)(r.invocations[k].plan as int),
            );
            b.0 < fd.buffers@.len() && fd.buffers@[b.0 as int].alloc < ats.len()
                && ats[fd.buffers@[b.0 as int].alloc as int] < (places.invocation_homes)(k).len()
        }),
{
    let (q, args) = (r.invocations[k].plan as int, r.invocations[k].args);
    reveal(records_placed);
    let fd = places.frames[q];
    assert(fd.den() == d.plans[q].frame && args.base.contains_key(b));
    lemma_placed_named(fd, (places.invocation_homes)(k), (places.allocation_homes)(q), args, b);
    let bi = b.0 as int;
    assert(BufferId(bi as nat) == b);
    lemma_in_home(fd, (places.invocation_homes)(k), (places.allocation_homes)(q), args, bi);
    reveal(placed);
    assert(buffer_placed(fd, (places.invocation_homes)(k), (places.allocation_homes)(q), args, bi));
    reveal(buffer_placed);
    reveal(allocation_ranges_ok);
    assert(allocation_fits_range(
        fd,
        (places.invocation_homes)(k),
        (places.allocation_homes)(q),
        fd.buffers@[bi].alloc as int,
    ));
    reveal(FrameData::den);
}

/// **A record's home that shares a byte with a home made at startup is that home**: the homes made
/// at startup share no byte, and every name lies above them. `ki`: the record, and the index of the
/// home in its list.
pub proof fn lemma_home_entry<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    ki: (int, int),
    l: int,
    a: Addr,
)
    requires
        path_holds(p, d, r),
        0 <= ki.0 < r.invocations.len() && 0 <= ki.1 < (p.placed.invocation_homes)(ki.0).len() && 0
            <= l < p.homes.at_open().len(),
        allocation_bytes((p.placed.invocation_homes)(ki.0)[ki.1]).contains(a) && allocation_bytes(
            p.homes.at_open()[l],
        ).contains(a),
    ensures
        allocation_bytes((p.placed.invocation_homes)(ki.0)[ki.1]) == allocation_bytes(
            p.homes.at_open()[l],
        ),
{
    let (k, i) = ki;
    let (raw, made, h) = (p.opened.1.raw, p.homes.at_open(), (p.placed.invocation_homes)(k)[i]);
    lemma_path(p, d, r);
    lemma_state(p, d);
    assert(one_memory_apart(made) && allocation_ranges_below(made, p.placed.start)) by {
        reveal(records_placed);
        reveal(memory_of);
        assert(r.invocations[k] == r.invocations[k]);
        p.homes.lemma_fits(raw, r.invocations[k].plan as int);
    }
    assert((p.placed.invocation_homes)(k).len() == made.len() && range_from_open(
        raw,
        made,
        made[i],
        h,
        p.placed.start,
    )) by {
        reveal(ranges_from_open);
    }
    reveal(range_from_open);
    reveal(allocation_ranges_below);
    reveal(one_memory_apart);
    assert(made[l].first + made[l].size <= p.placed.start);
    if !is_renamed_allocation_range(raw, made[i], h, p.placed.start) {
        let j = if h == made[i] {
            i
        } else {
            choose|j: int| 0 <= j < made.len() && h == #[trigger] made[j]
        };
        assert(made[j] == h);
        if j < l {
            assert(made[j].first + made[j].size <= made[l].first || made[l].first + made[l].size
                <= made[j].first);
        } else if l < j {
            assert(made[l].first + made[l].size <= made[j].first || made[j].first + made[j].size
                <= made[l].first);
        }
    }
}

/// The one host buffer of copy `u` out of a slot. It holds byte `a` of the slot, and the event
/// touches no other buffer on a host.
proof fn lemma_slot_buffer<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    a: Addr,
) -> (b: BufferId)
    requires
        path_holds(p, d, r),
        0 <= u.0 < p.lists.0.len() && 0 <= u.1 < p.lists.0[u.0].ws.len(),
        p.lists.0[u.0].ws[u.1].work matches Doing::RestoreCopy { src, .. } && src.addrs().contains(
            a,
        ) && is_host(d.devices, a.device),
    ensures
        ({
            let (e, f) = (event_at(p.lists.0, u), d.plans[r.invocations[u.0].plan as int].frame);
            &&& event_touches(event_of(d, r, e), b) && is_host(d.devices, buffer_device(f, b))
                && buffer_bytes(r.invocations[u.0].args, f, b).contains(a)
            &&& forall|c: BufferId| #[trigger]
                event_touches(event_of(d, r, e), c) && is_host(d.devices, buffer_device(f, c)) ==> c
                    == b
        }),
{
    let (e, w, raw) = (event_at(p.lists.0, u), p.lists.0[u.0].ws[u.1], p.opened.1.raw);
    let (src, dst) = (w.work->RestoreCopy_src, w.work->RestoreCopy_dst);
    lemma_path(p, d, r);
    lemma_plan_checks(p, d);
    lemma_item(p, d, r, u);
    let (q, args, ev) = (
        r.invocations[u.0].plan as int,
        r.invocations[u.0].args,
        event_of(d, r, e),
    );
    let f = d.plans[q].frame;
    let x = owner_id(p.sides, w.owner);
    lemma_item_parts(p.sides, p.lists.0[u.0].k, w);
    assert(is_upload(d, r, e) && copy_right::<B>(ev.launches, x, args, src, dst)) by {
        reveal(built_item);
    }
    let c = lemma_card_buffer(d, r, e);
    assert(raw.den().plans[q] == raw.plans@[q].den());
    lemma_plan_den(raw.plans@[q]);
    assert(ev.launches.len() == 1 && ev.launches[0].peer is Some) by {
        reveal(is_upload);
        reveal(peer_is_host);
    }
    let (kd, fd, mv) = lemma_copy_planned(raw, q, e.unit as int, args, e.local as int);
    lemma_copy_touches(kd, mv);
    assert(ev == kd.den().events[0] && c == mv.destination);
    let m: Mem = arbitrary();
    lemma_copy_words::<B>(ev.launches, x, args, (src, dst), m);
    lemma_copy_reads_named(kd, args, m, src.addr(), src.len() as int);
    assert(views_footprint(m, args, ev.reads) == src.addrs());
    let b = lemma_read_buffer(d, r, e, m, a);
    assert(b == mv.source);
    b
}

/// **The host memory that the event of a copy out of a slot names is exactly the slot.** `a`: some
/// byte of the slot.
pub(super) proof fn lemma_slot_whole<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: ISet<Addr>,
    u: (int, int),
    a: Addr,
)
    requires
        path_holds(p, d, r),
        0 <= u.0 < p.lists.0.len() && 0 <= u.1 < p.lists.0[u.0].ws.len() && uses(p.lists.0, at, u),
        p.lists.0[u.0].ws[u.1].work matches Doing::RestoreCopy { src, .. } && src.addrs() == at,
        at.contains(a) && forall|z: Addr| #[trigger]
            at.contains(z) ==> is_host(d.devices, z.device),
    ensures
        host_bytes(d, r, event_at(p.lists.0, u)) == at,
{
    let (e, k) = (event_at(p.lists.0, u), u.0);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_item(p, d, r, u);
    lemma_record(p, d, r, k);
    let b = lemma_slot_buffer(p, d, r, u, a);
    let (q, args, ev) = (r.invocations[k].plan as int, r.invocations[k].args, event_of(d, r, e));
    let f = d.plans[q].frame;
    lemma_byte_home(d, r, p.placed, k, b, a);
    let l = lemma_slot_home(p, d, at, u);
    let i = (p.placed.allocation_homes)(
        q,
    )[p.placed.frames[q].buffers@[b.0 as int].alloc as int] as int;
    lemma_home_entry(p, d, r, (k, i), l, a);
    assert(allocation_bytes(buffer_allocation(r, p.placed, k, b)) == at);
    reveal(host_bytes);
    assert forall|x: Addr| #[trigger] host_bytes(d, r, e).contains(x) == at.contains(x) by {
        if at.contains(x) {
            let c = lemma_slot_buffer(p, d, r, u, x);
            assert(c == b);
            assert(event_touches(ev, b) && buffer_bytes(args, f, b).contains(x));
        }
        if host_bytes(d, r, e).contains(x) {
            let c = choose|c: BufferId| #[trigger]
                event_touches(ev, c) && buffer_bytes(args, f, c).contains(x);
            lemma_byte_home(d, r, p.placed, k, c, x);
            assert(c == b);
        }
    }
    assert(host_bytes(d, r, e) =~= at);
}

} // verus!
