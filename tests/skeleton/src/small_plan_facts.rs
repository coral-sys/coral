//! What holds of the small two-GPU plan (`small_plan`) whatever its submission logs say: its
//! launches touch only their own devices' memory, its arguments fit its frame, its fourteen events
//! stay inside their contracts, its memory is one chain, its four buffers have no address number in
//! common, and each staged upload stored the bytes the host staged.
#[cfg(verus_keep_ghost)]
use crate::small_plan::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Which buffers a unit touches
/// Buffer `b` is one that unit `u` uses.
pub(crate) open spec fn small_uses(u: nat, b: nat) -> bool {
    if u == 0 {
        b == 0
    } else if u < 3 {
        b == 0 || b == u
    } else if u == 3 {
        b == 1
    } else if u == 4 {
        b == 1 || b == 2
    } else {
        b == 3 || (u == 5 && b == 1)
    }
}

/// Buffer `b` is one that unit `u` writes.
pub(crate) open spec fn small_fills(u: nat, b: nat) -> bool {
    if u < 3 {
        b == u
    } else if u == 3 {
        b == 1
    } else if u == 4 {
        b == 1 || b == 2
    } else {
        u == 5 && b == 3
    }
}

/// A view of one cell in `b` that loads no word touches `b` and nothing else.
pub(crate) proof fn lemma_one_cell(v: View, cs: Seq<Cell>, b: BufferId, x: BufferId)
    requires
        v.guards.len() == 0,
        cs.len() == 1,
        cs[0].buffer == b,
        cs[0].offset.words.len() == 0,
        (v.cells == cs && v.write_units.len() == 0) || (v.write_units == cs && v.cells.len() == 0),
    ensures
        view_touches(v, x) <==> x == b,
        cells_in(v.write_units, x) <==> x == b && v.write_units == cs,
{
    assert(cells_touch(cs, b)) by {
        assert(cs[0].buffer == b);
    }
    if v.write_units == cs {
        assert(cells_in(cs, b)) by {
            assert(cs[0].buffer == b);
        }
    }
}

/// The two forms of view touch exactly their buffer.
proof fn lemma_view(b: nat, write: bool, x: BufferId)
    ensures
        view_touches(small_whole_view(b, write), x) <==> x == BufferId(b),
        view_touches(small_each_row(b, write), x) <==> x == BufferId(b),
        cells_in(small_whole_view(b, write).write_units, x) <==> write && x == BufferId(b),
        cells_in(small_each_row(b, write).write_units, x) <==> write && x == BufferId(b),
{
    let (v, w) = (small_whole_view(b, write), small_each_row(b, write));
    lemma_one_cell(
        v,
        if write {
            v.write_units
        } else {
            v.cells
        },
        BufferId(b),
        x,
    );
    lemma_one_cell(
        w,
        if write {
            w.write_units
        } else {
            w.cells
        },
        BufferId(b),
        x,
    );
}

/// Unit `u`'s event touches the buffers `small_uses` lists, and writes those `small_fills` lists.
pub(crate) proof fn lemma_unit_buffers(u: nat, x: BufferId)
    requires
        u < 7,
    ensures
        event_touches(small_contract(u).events[0], x) <==> small_uses(u, x.0),
        unit_touches(small_contract(u), x) <==> small_uses(u, x.0),
        events_write(small_contract(u), x) <==> small_fills(u, x.0),
        !event_states(small_contract(u).events[0], x),
{
    reveal(unit_touches);
    let (k, e) = (small_contract(u), small_contract(u).events[0]);
    assert(e.reads == small_reads(u) && e.writes == small_writes(u));
    assert forall|b: nat, write: bool|
        (view_touches(#[trigger] small_whole_view(b, write), x) <==> x == BufferId(b)) && (cells_in(
            small_whole_view(b, write).write_units,
            x,
        ) <==> write && x == BufferId(b)) by {
        lemma_view(b, write, x);
    }
    assert forall|b: nat, write: bool|
        (view_touches(#[trigger] small_each_row(b, write), x) <==> x == BufferId(b)) && (cells_in(
            small_each_row(b, write).write_units,
            x,
        ) <==> write && x == BufferId(b)) by {
        lemma_view(b, write, x);
    }
    if small_uses(u, x.0) {
        if small_fills(u, x.0) {
            let w = if u == 4 && x.0 == 2 {
                1int
            } else {
                0int
            };
            assert(view_touches(e.writes[w], x));
            assert(cells_in(k.events[0].writes[w].write_units, x));
        } else {
            assert(view_touches(e.reads[0], x));
        }
        assert(event_touches(k.events[0], x));
    }
}

// ---------------------------------------------------------------- launches_on_device
/// Unit `u`'s contract in the deployment.
pub(crate) proof fn lemma_contract_of(u: nat)
    requires
        u < 7,
    ensures
        contract_of(small_deployment(), 0, u as int) == small_contract(u),
        small_deployment().contracts.contains_key(ContractId(u)),
{
    assert(small_deployment().contracts.contains_key(ContractId(u)));
    assert(small_deployment().plans[0].units[u as int].contract == ContractId(u));
}

/// Unit `u`'s event touches only memory of its launches' devices, or of its one launch's peer.
proof fn lemma_small_event_on_devices(u: nat)
    requires
        u < 7,
    ensures
        event_on_devices(small_frame(), small_contract(u).events[0]),
{
    let e = small_contract(u).events[0];
    let f = small_frame();
    assert(e.launches == small_launches(u));
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies f.buffers.contains_key(b)
        && may_touch(e, buffer_device(f, b)) by {
        lemma_unit_buffers(u, b);
        assert(buffer_device(f, b) == DeviceId(b.0));
        if u == 4 {
            assert(e.launches[b.0 - 1].device == DeviceId(b.0));
        } else if (0 < u < 3 && b.0 == 0) || (u == 5 && b.0 == 3) {
            assert(e.launches[0].peer == Some(DeviceId(b.0)));
        } else {
            assert(e.launches[0].device == DeviceId(b.0));
        }
    }
    assert forall|b: BufferId| #[trigger] event_states(e, b) implies false by {
        lemma_unit_buffers(u, b);
    }
}

/// On each GPU the collective reads and writes that GPU's buffer.
proof fn lemma_collective_two_way()
    ensures
        reads_and_writes_on(small_frame(), small_contract(4).events[0], DeviceId(1)),
        reads_and_writes_on(small_frame(), small_contract(4).events[0], DeviceId(2)),
{
    reveal(reads_and_writes_on);
    let e = small_contract(4).events[0];
    assert forall|b: nat| b == 1 || b == 2 implies view_touches(
        #[trigger] small_each_row(b, false),
        BufferId(b),
    ) && cells_in(small_each_row(b, true).write_units, BufferId(b)) && buffer_device(
        small_frame(),
        BufferId(b),
    ) == DeviceId(b) by {
        lemma_view(b, false, BufferId(b));
        lemma_view(b, true, BufferId(b));
    }
    assert(e.reads[0] == small_each_row(1, false) && e.reads[1] == small_each_row(2, false));
    assert(e.writes[0] == small_each_row(1, true) && e.writes[1] == small_each_row(2, true));
}

/// Unit `u`'s launches are well formed: one communicator on the collective and none elsewhere, and
/// a pointer slot for every buffer the unit touches and for no other.
proof fn lemma_event_launches(u: nat)
    requires
        u < 7,
    ensures
        event_launches_ok(small_table(), small_frame(), small_contract(u).events[0]),
{
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(launches_on_host);
    reveal(launch_terms_static);
    reveal(slot_names);
    let (k, e) = (small_contract(u), small_contract(u).events[0]);
    assert(e.launches == small_launches(u));
    if u == 0 || u == 6 {
        assert(is_host(small_table(), e.launches[0].device));
        assert(launches_on_host(small_table(), e));
    }
    if u == 4 {
        assert(e.launches[0].device != e.launches[1].device);
        lemma_collective_two_way();
    }
    assert forall|b: BufferId| u > 0 && #[trigger] event_touches(e, b) implies u == 6 || slot_names(
        e,
        small_frame(),
        b,
    ) by {
        lemma_unit_buffers(u, b);
        assert(buffer_device(small_frame(), b) == DeviceId(b.0));
        let l = if u == 4 {
            b.0 - 1
        } else {
            0int
        };
        let s = if (u < 3 && b.0 != 0) || (u == 5 && b.0 == 3) {
            1int
        } else {
            0int
        };
        if u != 6 {
            assert(e.launches[l].slots[s] == small_ptr(b.0));
        }
    }
    assert forall|l: int, s: int|
        0 <= l < e.launches.len() && 0 <= s
            < e.launches[l].slots.len() implies match #[trigger] e.launches[l].slots[s] {
        ArgSlot::Ptr { buffer, .. } => event_accesses(e, buffer) && reaches(
            e.launches[l],
            buffer_device(small_frame(), buffer),
        ),
        ArgSlot::Scalar { .. } | ArgSlot::Null => true,
    } by {
        match e.launches[l].slots[s] {
            ArgSlot::Ptr { buffer, .. } => {
                lemma_unit_buffers(u, buffer);
                coral_theorems::execution::plan_verifier::lemma_touch_accesses(e, buffer);
                assert(buffer_device(small_frame(), buffer) == DeviceId(buffer.0));
            },
            ArgSlot::Scalar { .. } | ArgSlot::Null => {},
        }
    }
}

/// **Every launch of the plan touches only memory it may touch**, and every contract cites only
/// what its event does.
pub(crate) proof fn lemma_small_launches_on_device()
    ensures
        events_touch_own_devices(small_deployment()),
{
    let d = small_deployment();
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies cites_its_events(
        #[trigger] contract_of(d, q as nat, u),
    ) && peers_copy_only(contract_of(d, q as nat, u)) by {
        lemma_contract_of(u as nat);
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
        lemma_contract_of(u as nat);
        lemma_small_event_on_devices(u as nat);
        lemma_event_launches(u as nat);
    }
}

// ---------------------------------------------------------------- Arguments
/// Buffer `b` is the 16 bytes at offset 0 of device `b`.
pub(crate) proof fn lemma_buffer(k: nat, b: nat)
    requires
        b < 4,
    ensures
        buffer_span(small_args(k), small_frame(), small_frame().buffers[BufferId(b)]) == Some(
            (0int, small_buffer_bytes()),
        ),
        buffer_bytes(small_args(k), small_frame(), BufferId(b)) == small_bytes(
            b,
            small_buffer_bytes(),
        ),
{
    let (args, tiles) = (small_args(k), seq![small_linear(small_buffer_bytes())]);
    assert(eval_linear(args, Seq::empty(), small_linear(small_buffer_bytes())) == Some(
        small_buffer_bytes(),
    ));
    reveal_with_fuel(tile_offset, 3);
    assert(tile_offset(args, tiles, 0) == Some(0int));
    assert(tile_offset(args, tiles, 1) == Some(small_buffer_bytes()));
    assert(small_frame().allocs[AllocId(b)].tiles == tiles);
}

/// Record `k`'s arguments fit the frame, and no two buffers share a byte.
proof fn lemma_args(k: nat)
    ensures
        args_ok(small_deployment(), 0, small_args(k)),
        writes_apart(small_deployment(), 0, small_args(k)),
{
    reveal(writes_apart);
    let (d, f, args) = (small_deployment(), small_frame(), small_args(k));
    assert(d.plans[0].frame == f);
    assert forall|b: BufferId| b.0 < 4 implies #[trigger] buffer_bytes(args, f, b) == small_bytes(
        b.0,
        small_buffer_bytes(),
    ) by {
        lemma_buffer(k, b.0);
    }
    assert forall|b: BufferId| b.0 < 4 implies buffer_span(args, f, #[trigger] f.buffers[b])
        == Some((0int, small_buffer_bytes())) by {
        lemma_buffer(k, b.0);
    }
    assert forall|b1: BufferId, b2: BufferId|
        b1.0 < 4 && b2.0 < 4 && b1 != b2 implies #[trigger] buffer_bytes(args, f, b1).disjoint(
        #[trigger] buffer_bytes(args, f, b2),
    ) by {
        assert(b1 == BufferId(b1.0) && b2 == BufferId(b2.0));
    }
    assert forall|b: BufferId| #[trigger] f.buffers.contains_key(b) implies {
        &&& f.allocs.contains_key(f.buffers[b].alloc)
        &&& f.buffers[b].first + f.buffers[b].count <= f.allocs[f.buffers[b].alloc].tiles.len()
        &&& args.base.contains_key(b)
        &&& args.base[b].device == f.allocs[f.buffers[b].alloc].device
        &&& buffer_span(args, f, f.buffers[b]) is Some
    } by {
        assert(b == BufferId(b.0));
    }
    assert forall|u: int, b1: BufferId, b2: BufferId|
        #![trigger events_write(contract_of(d, 0, u), b1), unit_touches(contract_of(d, 0, u), b2)]
        0 <= u < d.plans[0].units.len() && b1 != b2 && events_write(contract_of(d, 0, u), b1)
            && unit_touches(contract_of(d, 0, u), b2) implies buffer_bytes(args, f, b1).disjoint(
        buffer_bytes(args, f, b2),
    ) by {
        lemma_contract_of(u as nat);
        lemma_unit_buffers(u as nat, b1);
        lemma_unit_buffers(u as nat, b2);
    }
}

/// A byte of buffer `b` is on device `b`, at one of the buffer's own numbers.
proof fn lemma_buffer_numbers(k: nat, b: BufferId, x: Addr)
    requires
        buffer_bytes(small_args(k), small_frame(), b).contains(x),
    ensures
        b.0 < 4,
        x.device == DeviceId(b.0) && small_buffer_base(b.0) <= x.offset < small_buffer_base(b.0)
            + small_buffer_bytes(),
{
    if b.0 < 4 {
        assert(b == BufferId(b.0));
        lemma_buffer(k, b.0);
    } else {
        assert(!small_args(k).base.contains_key(b));
    }
}

/// A byte of buffer `b` in the run's record `k` is on device `b`, at one of the buffer's own
/// numbers.
proof fn lemma_record_numbers(
    logs: IMap<DeviceId, SubmitLog>,
    captured: IMap<(DeviceId, nat), RecordedGraph>,
    k: int,
    b: BufferId,
    x: Addr,
)
    requires
        0 <= k < small_run(logs, captured).invocations.len(),
        buffer_bytes(
            small_run(logs, captured).invocations[k].args,
            small_deployment().plans[small_run(logs, captured).invocations[k].plan as int].frame,
            b,
        ).contains(x),
    ensures
        x.device == DeviceId(b.0) && small_buffer_base(b.0) <= x.offset < small_buffer_base(b.0)
            + small_buffer_bytes(),
{
    assert(small_run(logs, captured).invocations[k] == small_invocation(k as nat));
    lemma_buffer_numbers(k as nat, b, x);
}

/// Bytes of two buffers on different devices have different address numbers.
proof fn lemma_numbers_apart(b: BufferId, b2: BufferId, x: Addr, y: Addr)
    requires
        x.device == DeviceId(b.0) && small_buffer_base(b.0) <= x.offset < small_buffer_base(b.0)
            + small_buffer_bytes(),
        y.device == DeviceId(b2.0) && small_buffer_base(b2.0) <= y.offset < small_buffer_base(b2.0)
            + small_buffer_bytes(),
        x.device != y.device,
    ensures
        x.offset != y.offset,
{
}

/// The four buffers have no address number in common, in either record.
proof fn lemma_small_addresses(
    logs: IMap<DeviceId, SubmitLog>,
    captured: IMap<(DeviceId, nat), RecordedGraph>,
)
    ensures
        addresses_apart(small_deployment(), small_run(logs, captured)),
{
    reveal(addresses_apart);
    let (d, r) = (small_deployment(), small_run(logs, captured));
    assert forall|k: int, k2: int, b: BufferId, b2: BufferId, x: Addr, y: Addr|
        0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len() && #[trigger] buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(x) && #[trigger] buffer_bytes(
            r.invocations[k2].args,
            d.plans[r.invocations[k2].plan as int].frame,
            b2,
        ).contains(y) && x.device != y.device implies x.offset != y.offset by {
        lemma_record_numbers(logs, captured, k, b, x);
        lemma_record_numbers(logs, captured, k2, b2, y);
        lemma_numbers_apart(b, b2, x, y);
    }
}

/// Both records use memory the run was given, each GPU buffer from the start of its allocation.
pub(crate) proof fn lemma_small_given(
    logs: IMap<DeviceId, SubmitLog>,
    captured: IMap<(DeviceId, nat), RecordedGraph>,
)
    ensures
        buffers_aligned_in_allocations(small_deployment(), small_run(logs, captured)),
{
    reveal(buffers_aligned_in_allocations);
    reveal(bases_aligned);
    reveal(in_one_allocation);
    let (d, r, f) = (small_deployment(), small_run(logs, captured), small_frame());
    assert forall|k: int| 0 <= k < r.invocations.len() implies (#[trigger] r.invocations[k]).args
        == small_args(k as nat) && d.plans[r.invocations[k].plan as int].frame == f by {
        assert(r.invocations[k] == small_invocation(k as nat));
    }
    assert forall|k: int, b: BufferId|
        0 <= k < r.invocations.len() && #[trigger] is_placed_device_buffer(
            d,
            r,
            k,
            b,
        ) implies in_one_allocation(
        r,
        DeviceId(b.0),
        small_buffer_base(b.0),
        small_buffer_base(b.0) + small_buffer_bytes(),
    ) && buffer_span(r.invocations[k].args, f, f.buffers[b]) == Some(
        (0int, small_buffer_bytes()),
    ) by {
        assert(r.invocations[k].args == small_args(k as nat) && b == BufferId(b.0));
        lemma_buffer(k as nat, b.0);
        assert(b.0 == 1 || b.0 == 2);
        assert(r.given[b.0 - 1].0 == DeviceId(b.0));
    }
}

/// **Both records' arguments are good**, for any logs.
pub(crate) proof fn lemma_small_args_ok(
    logs: IMap<DeviceId, SubmitLog>,
    captured: IMap<(DeviceId, nat), RecordedGraph>,
)
    ensures
        invocations_args_ok(small_deployment(), small_run(logs, captured)),
{
    let (d, r) = (small_deployment(), small_run(logs, captured));
    lemma_small_addresses(logs, captured);
    lemma_small_given(logs, captured);
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_args_ok(
        d,
        #[trigger] r.invocations[k],
    ) by {
        assert(r.invocations[k] == small_invocation(k as nat));
        lemma_args(k as nat);
        assert forall|u: int| 0 <= u < r.invocations[k].units.len() implies (
        #[trigger] r.invocations[k].units[u]).events.len() == contract_of(d, 0, u).events.len() by {
            lemma_contract_of(u as nat);
        }
    }
}

// ---------------------------------------------------------------- Memory
/// Op `i` changes memory at its stores only, and initializes nothing new. The readback copies GPU
/// 1's buffer; every other op stores one value.
pub(crate) proof fn lemma_op_effect(i: nat)
    ensures
        same_outside(small_mem(i), small_mem(i + 1), small_stores(i)),
        forall|x: Addr|
            small_stores(i).contains(x) ==> #[trigger] small_mem(i + 1).bytes[x] == (
            if small_unit_of(i) == 5 {
                small_mem(i).bytes[small_readback_source(x)]
            } else {
                small_stored_byte(i)
            }),
{
    let (m0, m1) = (small_mem(i), small_mem(i + 1));
    let new = |x: Addr|
        if small_unit_of(i) == 5 {
            small_byte(i, small_readback_source(x))
        } else {
            small_stored_byte(i)
        };
    assert forall|x: Addr| #[trigger]
        small_byte(i + 1, x) == (if small_stores(i).contains(x) {
            new(x)
        } else {
            small_byte(i, x)
        }) by {}
    assert forall|x: Addr| #[trigger] small_stores(i).contains(x) implies m1.bytes.contains_key(x)
        && m1.bytes[x] == new(x) && (small_unit_of(i) == 5 ==> m0.bytes[small_readback_source(x)]
        == new(x)) by {
        assert(small_byte(i + 1, x) == new(x));
    }
    assert forall|x: Addr| #[trigger] small_stores(i).complement().contains(x) implies (
    m0.bytes.contains_key(x) <==> m1.bytes.contains_key(x)) && (m0.bytes.contains_key(x)
        ==> m0.bytes[x] == m1.bytes[x]) by {
        assert(small_byte(i + 1, x) == small_byte(i, x));
    }
}

/// **The trace is one chain of memories**, for any logs.
pub(crate) proof fn lemma_small_device_trace_wf()
    ensures
        device_trace_wf(small_device_trace()),
{
    let t = small_device_trace();
    assert forall|i: int| 0 <= i < t.ops.len() implies same_outside(
        #[trigger] t.ops[i].event.m0,
        t.ops[i].event.m1,
        t.ops[i].event.stores,
    ) by {
        lemma_op_effect(i as nat);
    }
}

/// The view of the whole buffer `b` covers its 16 bytes.
pub(crate) proof fn lemma_whole_bytes(k: nat, m: Mem, b: nat, write: bool)
    requires
        b < 4,
    ensures
        write ==> view_write_bytes(m, small_args(k), small_whole_view(b, write)) == small_bytes(
            b,
            small_buffer_bytes(),
        ),
        !write ==> view_footprint(m, small_args(k), small_whole_view(b, write)) == small_bytes(
            b,
            small_buffer_bytes(),
        ),
{
    let (args, v, pt) = (small_args(k), small_whole_view(b, write), Seq::<int>::empty());
    let cs = if write {
        v.write_units
    } else {
        v.cells
    };
    assert(eval_affine(m, args, pt, small_const(0)) == Some(0int));
    assert(cell_bytes(m, args, pt, cs[0]) =~= small_bytes(b, small_buffer_bytes()));
    assert(cells_bytes(m, args, pt, cs) =~= small_bytes(b, small_buffer_bytes()));
    assert(point_ok(m, args, v, pt));
    assert forall|p: Point| #[trigger] in_box(args, p, v.rank, v.bounds) implies p == pt by {
        assert(p =~= pt);
    }
    if write {
        assert(view_write_bytes(m, args, v) =~= small_bytes(b, small_buffer_bytes()));
    } else {
        assert(view_footprint(m, args, v) =~= small_bytes(b, small_buffer_bytes()));
    }
}

/// A term that is one variable has the variable's value.
pub(crate) proof fn lemma_one_var(args: Args, p: Point, v: Var, x: int)
    requires
        var_val(args, p, v) == Some(x),
    ensures
        eval_linear(
            args,
            p,
            Linear { constant: 0, terms: seq![(1int, v)], stride_terms: Seq::empty() },
        ) == Some(x),
{
    reveal_with_fuel(sum_terms, 2);
    let ts = seq![(1int, v)];
    assert(ts[0] == (1int, v));
    assert(sum_terms(args, p, ts, 0) == Some(0int));
    assert(sum_terms(args, p, ts, 1) == Some(0 + 1 * x));
}

/// The view of one byte a row of buffer `b` covers the record's rows.
pub(crate) proof fn lemma_row_bytes(k: nat, m: Mem, b: nat, write: bool)
    requires
        b < 4,
    ensures
        write ==> view_write_bytes(m, small_args(k), small_each_row(b, write)) == small_bytes(
            b,
            small_rows(k),
        ),
        !write ==> view_footprint(m, small_args(k), small_each_row(b, write)) == small_bytes(
            b,
            small_rows(k),
        ),
{
    let (args, v, n) = (small_args(k), small_each_row(b, write), small_rows(k));
    let cs = if write {
        v.write_units
    } else {
        v.cells
    };
    assert forall|p: Point| #[trigger] eval_linear(args, p, v.bounds[0]) == Some(n) by {
        lemma_one_var(args, p, Var::Param(ParamId(0)), n);
    }
    assert forall|p: Point| #[trigger]
        in_box(args, p, v.rank, v.bounds) <==> p.len() == 1 && 0 <= p[0] < n by {
        assert(eval_linear(args, p, v.bounds[0]) == Some(n));
    }
    assert forall|p: Point| p.len() == 1 implies #[trigger] cell_bytes(m, args, p, cs[0])
        == byte_range(Addr { device: DeviceId(b), offset: small_buffer_base(b) + p[0] }, 1) by {
        lemma_one_var(args, p, Var::Dim(DimId(0)), p[0]);
        assert(eval_affine(m, args, p, cs[0].offset) == Some(p[0]));
    }
    assert forall|x: Addr| small_bytes(b, n).contains(x) implies exists|p: Point| #[trigger]
        point_ok(m, args, v, p) && cells_bytes(m, args, p, cs).contains(x) by {
        let p: Point = seq![x.offset - small_buffer_base(b)];
        assert(in_box(args, p, v.rank, v.bounds));
        assert(point_ok(m, args, v, p));
        assert(cell_bytes(m, args, p, cs[0]).contains(x));
        assert(cells_bytes(m, args, p, cs).contains(x));
    }
    if write {
        assert(view_write_bytes(m, args, v) =~= small_bytes(b, n));
    } else {
        assert forall|x: Addr| small_bytes(b, n).contains(x) implies #[trigger] view_footprint(
            m,
            args,
            v,
        ).contains(x) by {
            let p = choose|p: Point| #[trigger]
                point_ok(m, args, v, p) && cells_bytes(m, args, p, cs).contains(x);
            assert(in_box(args, p, v.rank, v.bounds));
        }
        assert(view_footprint(m, args, v) =~= small_bytes(b, n));
    }
}

/// **Every op stays inside its contract's event**: what it loads and stores lies in the views, and
/// nothing else changes.
pub(crate) proof fn lemma_small_event_ok(i: nat)
    requires
        i < 14,
    ensures
        event_ok(
            small_contract(small_unit_of(i)).events[0],
            small_args(small_record_of(i)),
            small_event(i),
        ),
{
    let (u, k, m) = (small_unit_of(i), small_record_of(i), small_mem(i));
    let (e, args) = (small_contract(u).events[0], small_args(k));
    lemma_op_effect(i);
    if u < 3 {
        lemma_whole_bytes(k, m, u, true);
        assert(e.writes[0] == small_whole_view(u, true));
    } else if u == 5 {
        lemma_whole_bytes(k, m, 3, true);
        lemma_whole_bytes(k, m, 1, false);
        assert(e.writes[0] == small_whole_view(3, true) && e.reads[0] == small_whole_view(
            1,
            false,
        ));
    } else if u == 6 {
        lemma_whole_bytes(k, m, 3, false);
        assert(e.reads[0] == small_whole_view(3, false));
    } else {
        assert forall|g: nat, x: Addr| #[trigger]
            small_bytes(g, small_touched()).contains(x) implies small_bytes(
            g,
            small_rows(k),
        ).contains(x) by {}
        lemma_row_bytes(k, m, 1, true);
        lemma_row_bytes(k, m, 1, false);
        assert(e.writes[0] == small_each_row(1, true) && e.reads[0] == small_each_row(1, false));
        if u == 4 {
            lemma_row_bytes(k, m, 2, true);
            lemma_row_bytes(k, m, 2, false);
            assert(e.writes[1] == small_each_row(2, true) && e.reads[1] == small_each_row(
                2,
                false,
            ));
        }
    }
    if u == 3 || u == 4 {
        let se = small_event(i);
        assert forall|x: Addr| se.stores.contains(x) implies #[trigger] views_write_bytes(
            m,
            args,
            e.writes,
        ).contains(x) && #[trigger] views_footprint(m, args, e.reads).contains(x) by {
            let v = x.device.0 - 1;
            assert(view_write_bytes(m, args, e.writes[v]).contains(x));
            assert(view_footprint(m, args, e.reads[v]).contains(x));
        }
    }
}

/// **The kernels stayed inside their contracts, and so did our own work** (`ops_in_events`), for
/// any logs.
pub(crate) proof fn lemma_small_ops_event_ok(
    logs: IMap<DeviceId, SubmitLog>,
    captured: IMap<(DeviceId, nat), RecordedGraph>,
)
    ensures
        ops_event_ok(small_deployment(), small_run(logs, captured)),
        ops_in_events(small_deployment(), small_run(logs, captured)),
        host_built_physical_ok(small_deployment(), small_run(logs, captured)),
{
    reveal(ops_in_events);
    let (d, r) = (small_deployment(), small_run(logs, captured));
    assert forall|i: int| #![trigger r.trace.ops[i]] 0 <= i < r.trace.ops.len() implies event_ok(
        contract_of(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ).events[r.trace.ops[i].local as int],
        r.invocations[r.trace.ops[i].step as int].args,
        r.trace.ops[i].event,
    ) && finished(r.trace.ops[i]) by {
        lemma_small_event_ok(i as nat);
        lemma_contract_of(small_unit_of(i as nat));
        assert(r.invocations[small_record_of(i as nat) as int] == small_invocation(
            small_record_of(i as nat),
        ));
    }
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_event_ok(d, r, i) by {
        assert(finished(r.trace.ops[i]));
    }
}

/// **A staged op stored exactly the bytes the host staged**, and loaded none.
pub(crate) proof fn lemma_small_staged_ok(i: nat)
    requires
        i < 14,
    ensures
        staged_ok(small_op(i)),
{
    reveal(staged_ok);
    let (u, k) = (small_unit_of(i), small_record_of(i));
    lemma_op_effect(i);
    if u == 1 || u == 2 {
        assert(small_staged(k, u).bytes.dom() =~= small_stores(i));
    }
}

} // verus!
