//! **The run's arguments fit the plans' frames**: every record's integer arguments are the shape's
//! pinned values (one item), and every frame buffer has its own slot of its own size, on its
//! device, apart from every other buffer.
use crate::deploy::*;
use crate::full::WeightCuts;
use crate::head_units::*;
use crate::ranks::*;
use crate::serve_run::*;
use crate::terms::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    is_placed_device_buffer, buffers_aligned_in_allocations, in_one_allocation,
};
use vstd::prelude::*;

verus! {

/// The slot record `k` places buffer `b` at.
pub open spec fn slot(k: nat, b: nat) -> nat {
    rec_slot(k, b)
}

/// A one-tile buffer of size parameter `p` spans `[0, v)` when `p` is `v >= 0`.
pub(crate) proof fn lemma_one_span(args: Args, f: ArgFrame, k: nat, v: int)
    requires
        f.buffers.contains_key(BufferId(k)) && f.buffers[BufferId(k)] == own_buffer(k),
        f.allocs.contains_key(AllocId(k)) && f.allocs[AllocId(k)] == own_alloc(k),
        args.ints.contains_key(buffer_size(k)) && args.ints[buffer_size(k)] == v,
        v >= 0,
    ensures
        buffer_span(args, f, f.buffers[BufferId(k)]) == Some((0int, v)),
{
    let tiles = seq![param(buffer_size(k))];
    lemma_lin_var(args, Seq::empty(), Var::Param(buffer_size(k)), v);
    assert(tiles[0] == param(buffer_size(k)));
    reveal_with_fuel(tile_offset, 2);
    assert(tile_offset(args, tiles, 0) == Some(0int));
    assert(tile_offset(args, tiles, 1) == Some(v));
}

/// A frame buffer's size parameter is set to its size, in every record.
pub(crate) proof fn lemma_run_size(k: nat, b: nat)
    requires
        run_buffer(BufferId(b)),
    ensures
        run_args(k).ints.contains_key(buffer_size(b)) && run_args(k).ints[buffer_size(b)]
            == run_size(b),
        run_size(slot(k, b)) == run_size(b),
{
    lemma_run_ints(k);
    lemma_rec_slot(k, b);
}

/// Two different frame buffers' slots own disjoint bytes.
proof fn lemma_run_apart(k: nat, b1: nat, b2: nat)
    requires
        run_buffer(BufferId(b1)),
        run_buffer(BufferId(b2)),
        b1 != b2,
    ensures
        byte_range(run_addr(slot(k, b1)), run_size(b1) as nat).disjoint(
            byte_range(run_addr(slot(k, b2)), run_size(b2) as nat),
        ),
{
    let (r1, r2) = (
        byte_range(run_addr(slot(k, b1)), run_size(b1) as nat),
        byte_range(run_addr(slot(k, b2)), run_size(b2) as nat),
    );
    lemma_rec_slot(k, b1);
    lemma_rec_slot(k, b2);
    assert(slot(k, b1) != slot(k, b2));
    assert(run_size(b1) <= 32 && run_size(b2) <= 32);
    assert forall|x: Addr| #[trigger] r1.contains(x) implies !r2.contains(x) by {}
}

/// Record `k`'s arguments fit frame `f`, whose buffers are frame buffers with one allocation each.
proof fn lemma_run_fits(k: nat, f: ArgFrame, is_buf: spec_fn(BufferId) -> bool)
    requires
        forall|b: BufferId| #[trigger] f.buffers.contains_key(b) <==> is_buf(b),
        forall|b: BufferId| is_buf(b) ==> #[trigger] f.buffers[b] == own_buffer(b.0),
        forall|a: AllocId|
            is_buf(BufferId(a.0)) ==> #[trigger] f.allocs.contains_key(a) && f.allocs[a]
                == own_alloc(a.0),
        forall|b: BufferId| is_buf(b) ==> #[trigger] run_buffer(b),
        forall|b: BufferId| #[trigger] rec_buffer(k, b) <==> is_buf(b),
    ensures
        forall|b: BufferId| #[trigger]
            f.buffers.contains_key(b) ==> buffer_bytes(run_args(k), f, b) == byte_range(
                run_addr(slot(k, b.0)),
                run_size(b.0) as nat,
            ),
        forall|b: BufferId| #[trigger]
            f.buffers.contains_key(b) ==> {
                &&& f.allocs.contains_key(f.buffers[b].alloc)
                &&& f.buffers[b].first + f.buffers[b].count
                    <= f.allocs[f.buffers[b].alloc].tiles.len()
                &&& run_args(k).base.contains_key(b)
                &&& run_args(k).base[b].device == f.allocs[f.buffers[b].alloc].device
                &&& buffer_span(run_args(k), f, f.buffers[b]) is Some
            },
        forall|b1: BufferId, b2: BufferId| #[trigger]
            f.buffers.contains_key(b1) && #[trigger] f.buffers.contains_key(b2)
                && f.buffers[b1].alloc == f.buffers[b2].alloc ==> run_args(k).base[b1].offset
                - buffer_span(run_args(k), f, f.buffers[b1]).unwrap().0 == run_args(
                k,
            ).base[b2].offset - buffer_span(run_args(k), f, f.buffers[b2]).unwrap().0,
        forall|b1: BufferId, b2: BufferId| #[trigger]
            f.buffers.contains_key(b1) && #[trigger] f.buffers.contains_key(b2)
                && f.buffers[b1].alloc != f.buffers[b2].alloc ==> buffer_bytes(
                run_args(k),
                f,
                b1,
            ).disjoint(buffer_bytes(run_args(k), f, b2)),
{
    let a = run_args(k);
    lemma_run_base(k);
    assert forall|b: BufferId| #[trigger] f.buffers.contains_key(b) implies buffer_span(
        a,
        f,
        f.buffers[b],
    ) == Some((0int, run_size(b.0))) && a.base[b] == run_addr(slot(k, b.0)) && buffer_bytes(a, f, b)
        == byte_range(run_addr(slot(k, b.0)), run_size(b.0) as nat) && f.allocs.contains_key(
        AllocId(b.0),
    ) && a.base[b].device == crate::deploy::buffer_device(b.0) by {
        assert(f.allocs.contains_key(AllocId(b.0)));
        assert(run_buffer(b));
        lemma_run_size(k, b.0);
        lemma_one_span(a, f, b.0, run_size(b.0));
        lemma_rec_slot(k, b.0);
        assert(crate::deploy::buffer_device(b.0) == run_device(slot(k, b.0)));
    }
    assert forall|b1: BufferId, b2: BufferId| #[trigger]
        f.buffers.contains_key(b1) && #[trigger] f.buffers.contains_key(b2) && f.buffers[b1].alloc
            != f.buffers[b2].alloc implies buffer_bytes(a, f, b1).disjoint(
        buffer_bytes(a, f, b2),
    ) by {
        lemma_run_apart(k, b1.0, b2.0);
    }
}

/// A byte of a buffer record `k` places is in that buffer's slot, on the slot's device.
pub proof fn lemma_run_slot_bytes(g1: OperatorGraph, p: WeightCuts, k: nat, b: BufferId, x: Addr)
    requires
        k < 3,
        buffer_bytes(
            run_args(k),
            wit_d(g1, p).plans[if k == 0 {
                0int
            } else {
                1int
            }].frame,
            b,
        ).contains(x),
    ensures
        x.device == run_device(slot(k, b.0)),
        256 * slot(k, b.0) <= x.offset < 256 * slot(k, b.0) + 256,
{
    let z = run_shape();
    lemma_run_ints(k);
    lemma_run_base(k);
    lemma_split_frames(g1, p, z, wit_codec());
    let f = wit_d(g1, p).plans[if k == 0 {
        0int
    } else {
        1int
    }].frame;
    if k == 0 {
        lemma_load_frame(z);
        lemma_run_fits(k, load_frame(z), |c: BufferId| is_load_buffer(c));
    } else {
        lemma_serve_frame(z);
        lemma_run_fits(k, serve_frame(z), |c: BufferId| is_serve_buffer(c));
    }
    assert(run_args(k).base.contains_key(b));
    assert(f.buffers.contains_key(b));
    assert(run_buffer(b));
    assert(run_size(b.0) <= 32);
}

/// Record `k`'s arguments and plan.
proof fn lemma_run_step(k: nat)
    requires
        k < 3,
    ensures
        wit_run().invocations.len() == 3,
        wit_run().invocations[k as int].args == run_args(k),
        wit_run().invocations[k as int].plan == (if k == 0 {
            0nat
        } else {
            1nat
        }),
{
    lemma_wit_run();
    assert(k == 0 || k == 1 || k == 2);
    assert(wit_run().invocations[k as int] == wit_invocation(k));
}

/// **One byte, one name**: two buffers on different devices never share an address number (each
/// slot is its own 256 bytes, on one device).
pub proof fn lemma_run_addresses(g1: OperatorGraph, p: WeightCuts)
    ensures
        coral_spec::execution::run::addresses_apart(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_run_step(0);
    assert forall|k: int, k2: int, b: BufferId, b2: BufferId, x: Addr, y: Addr|
        0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len() && #[trigger] buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(x) && #[trigger] buffer_bytes(
            r.invocations[k2].args,
            d.plans[r.invocations[k2].plan as int].frame,
            b2,
        ).contains(y) && x.device != y.device && x.device.0 < d.devices.len() && y.device.0
            < d.devices.len() && d.devices[x.device.0 as int].node
            == d.devices[y.device.0 as int].node implies x.offset != y.offset by {
        lemma_run_step(k as nat);
        lemma_run_step(k2 as nat);
        lemma_run_slot_bytes(g1, p, k as nat, b, x);
        lemma_run_slot_bytes(g1, p, k2 as nat, b2, y);
        if x.offset == y.offset {
            assert(slot(k as nat, b.0) == slot(k2 as nat, b2.0));
        }
    }
    reveal(coral_spec::execution::run::addresses_apart);
}

/// Where record `k` places buffer `b` of its frame: at its slot's address, over the slot's size, on
/// the device its allocation is on.
pub(crate) proof fn lemma_run_place(g1: OperatorGraph, p: WeightCuts, k: nat, b: BufferId)
    requires
        k < 3,
        wit_d(g1, p).plans[if k == 0 {
            0int
        } else {
            1int
        }].frame.buffers.contains_key(b),
    ensures
        ({
            let f = wit_d(g1, p).plans[if k == 0 {
                0int
            } else {
                1int
            }].frame;
            &&& run_args(k).base[b] == run_addr(slot(k, b.0))
            &&& f.allocs[f.buffers[b].alloc].device == run_device(slot(k, b.0))
            &&& buffer_span(run_args(k), f, f.buffers[b]) == Some((0int, run_size(b.0)))
        }),
        is_witness_buffer(slot(k, b.0)),
        run_size(slot(k, b.0)) == run_size(b.0),
{
    let z = run_shape();
    lemma_split_frames(g1, p, z, wit_codec());
    lemma_load_frame(z);
    lemma_serve_frame(z);
    lemma_run_base(k);
    lemma_run_size(k, b.0);
    lemma_rec_slot(k, b.0);
    let f = if k == 0 {
        load_frame(z)
    } else {
        serve_frame(z)
    };
    assert(f.buffers.contains_key(b));
    assert(f.buffers[b] == own_buffer(b.0));
    assert(f.allocs.contains_key(AllocId(b.0)));
    assert(f.allocs[AllocId(b.0)] == own_alloc(b.0));
    lemma_one_span(run_args(k), f, b.0, run_size(b.0));
}

/// Record `k`'s buffer `b` starts at a multiple of 256, and if it is on a GPU it lies in one given
/// allocation.
#[verifier::opaque]
spec fn given_place(d: Deployment, r: Run, k: int, b: BufferId) -> bool {
    let f = d.plans[r.invocations[k].plan as int].frame;
    let args = r.invocations[k].args;
    let (a, e) = buffer_span(args, f, f.buffers[b])->Some_0;
    &&& args.base[b].offset % 256 == 0
    &&& !is_host(d.devices, f.allocs[f.buffers[b].alloc].device) ==> in_one_allocation(
        r,
        args.base[b].device,
        args.base[b].offset,
        args.base[b].offset + (e - a),
    )
}

/// `buffers_aligned_in_allocations` from its two facts for each buffer, for any deployment and run.
proof fn lemma_given_intro(d: Deployment, r: Run)
    requires
        forall|k: int, b: BufferId|
            0 <= k < r.invocations.len()
                && d.plans[r.invocations[k].plan as int].frame.buffers.contains_key(b)
                ==> #[trigger] given_place(d, r, k, b),
    ensures
        buffers_aligned_in_allocations(d, r),
{
    reveal(given_place);
    assert forall|k: int| 0 <= k < r.invocations.len() implies bases_aligned(
        #[trigger] r.invocations[k].args,
        d.plans[r.invocations[k].plan as int].frame,
        d.devices,
    ) by {
        reveal(bases_aligned);
        let (args, f) = (r.invocations[k].args, d.plans[r.invocations[k].plan as int].frame);
        assert forall|b: BufferId| f.buffers.contains_key(b) implies (
        #[trigger] args.base[b]).offset % 256 == 0 by {
            assert(given_place(d, r, k, b));
        }
    }
    assert forall|k: int, b: BufferId|
        0 <= k < r.invocations.len() && #[trigger] is_placed_device_buffer(d, r, k, b) implies ({
        let f = d.plans[r.invocations[k].plan as int].frame;
        let args = r.invocations[k].args;
        let (a, e) = buffer_span(args, f, f.buffers[b])->Some_0;
        in_one_allocation(
            r,
            args.base[b].device,
            args.base[b].offset,
            args.base[b].offset + (e - a),
        )
    }) by {
        assert(given_place(d, r, k, b));
    }
    reveal(buffers_aligned_in_allocations);
}

/// A range inside the given allocation number `g`.
proof fn lemma_in_given(r: Run, g: int, dev: DeviceId, lo: int, hi: int)
    requires
        0 <= g < r.given.len(),
        r.given[g].0 == dev,
        r.given[g].1 <= lo,
        hi <= r.given[g].1 + r.given[g].2,
    ensures
        in_one_allocation(r, dev, lo, hi),
{
    reveal(in_one_allocation);
}

/// A device of the run that is not a host is one of the two GPUs.
proof fn lemma_run_gpu(k: nat)
    ensures
        run_device(k).0 < 2 || is_host(split_devices(), run_device(k)),
{
}

/// One buffer of one record.
proof fn lemma_run_given_place(g1: OperatorGraph, p: WeightCuts, k: nat, b: BufferId)
    requires
        k < 3,
        wit_d(g1, p).plans[if k == 0 {
            0int
        } else {
            1int
        }].frame.buffers.contains_key(b),
    ensures
        given_place(wit_d(g1, p), wit_run(), k as int, b),
{
    let g = slot(k, b.0);
    let r = wit_run();
    lemma_run_step(k);
    lemma_wit_run();
    lemma_run_place(g1, p, k, b);
    lemma_run_gpu(g);
    let at = run_addr(g);
    assert(at.offset % 256 == 0);
    if run_device(g).0 < 2 {
        lemma_run_given_at(g);
        lemma_in_given(r, given_index(g), at.device, at.offset, at.offset + (run_size(b.0) - 0));
    }
    reveal(given_place);
}

/// **Every GPU buffer lies in memory the backend gave the run**, in one allocation, and starts at a
/// multiple of 256.
pub proof fn lemma_run_buffers_given(g1: OperatorGraph, p: WeightCuts)
    ensures
        buffers_aligned_in_allocations(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_run_step(0);
    assert forall|k: int, b: BufferId|
        0 <= k < r.invocations.len()
            && d.plans[r.invocations[k].plan as int].frame.buffers.contains_key(
            b,
        ) implies #[trigger] given_place(d, r, k, b) by {
        lemma_run_step(k as nat);
        lemma_run_given_place(g1, p, k as nat, b);
    }
    lemma_given_intro(d, r);
}

/// Each frame parameter's value lies in its range at the run's shape (the batch is one item).
pub(crate) proof fn lemma_run_value(k: nat, p: ParamId)
    requires
        is_serve_param(p) || is_load_param(p),
    ensures
        run_args(k).ints.contains_key(p),
        shape_range(run_shape(), p).lo <= run_args(k).ints[p] <= shape_range(run_shape(), p).hi,
{
    lemma_run_ints(k);
    let z = run_shape();
    if p == p_b() {
    } else if p == p_n() || p == p_h() || p == p_s() || p == p_share() || p == p_hs() {
        assert(shape_value(z, p) == 1);
    } else if p == p_w() || p == p_hw() || p == p_v() || p == p_errn() || p == p_world() {
        assert(shape_value(z, p) == 2);
    } else if p == p_row() || p == p_hrow() || p == p_shrow() {
        assert(shape_value(z, p) == elem_bytes());
    } else if p == p_xrow() || p == p_rowb() {
        assert(shape_value(z, p) == row_elem_bytes());
    } else if p == p_vrow() {
        assert(shape_value(z, p) == 2 * elem_bytes());
    } else if p == p_same() {
        assert(shape_value(z, p) == 0);
    } else if p == p_qstride() {
        assert((elem_bytes() as int) * 1 * (1 - 1) == 0);
        assert(shape_value(z, p) == (elem_bytes() as int) * 1 * (1 - 1));
    } else if p == p_nshare() {
        assert(shape_value(z, p) == -1);
    } else if p == p_ab() || p == p_xb() || p == p_sb() || p == p_hsb() || p == p_shb() || p
        == p_nwb() {
        assert(shape_value(z, p) == 2);
    } else if p == p_tb() || p == p_posb() {
        assert(shape_value(z, p) == 8);
    } else if p == p_wdb() {
        assert(shape_value(z, p) == 28);
    } else if p == p_wb() || p == p_hwb() || p == p_gb() || p == p_lb() || p == p_errb() {
        assert(shape_value(z, p) == 4);
    } else {
        // A parameter that no event reads.
        reveal(run_args);
        assert(shape_value(z, p) == elem_bytes());
    }
}

/// **Record `k`'s arguments fit its plan's frame**: the load record's the load plan's, a serving
/// record's the serving plan's.
pub proof fn lemma_run_frames(g1: OperatorGraph, p: WeightCuts, k: nat)
    requires
        k < 3,
    ensures
        coral_spec::execution::plan_verifier::args_ok(
            wit_d(g1, p),
            if k == 0 {
                0
            } else {
                1
            },
            run_args(k),
        ),
{
    let z = run_shape();
    lemma_run_ints(k);
    lemma_split_frames(g1, p, z, wit_codec());
    if k == 0 {
        lemma_load_frame(z);
        lemma_run_fits(k, load_frame(z), |b: BufferId| is_load_buffer(b));
        assert forall|q: ParamId| #[trigger] load_frame(z).params.contains_key(q) implies run_args(
            k,
        ).ints.contains_key(q) && load_frame(z).params[q].lo <= run_args(k).ints[q] <= load_frame(
            z,
        ).params[q].hi by {
            lemma_run_value(k, q);
        }
    } else {
        lemma_serve_frame(z);
        lemma_run_fits(k, serve_frame(z), |b: BufferId| is_serve_buffer(b));
        assert forall|q: ParamId| #[trigger] serve_frame(z).params.contains_key(q) implies run_args(
            k,
        ).ints.contains_key(q) && serve_frame(z).params[q].lo <= run_args(k).ints[q] <= serve_frame(
            z,
        ).params[q].hi by {
            lemma_run_value(k, q);
        }
    }
}

} // verus!
