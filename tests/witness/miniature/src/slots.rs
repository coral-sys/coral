//! Every kernel launch of the miniature receives its arguments (`events_touch_own_devices`'s
//! argument half, `event_launches_ok`): a pointer to each buffer its event touches, on its own
//! device or its peer's, and nothing that reads memory. The host's read of the token is our own
//! code and takes no argument list. The all-reduce's two launches share one communicator, and each
//! of them reads and writes on its own GPU.
#[cfg(verus_keep_ghost)]
use crate::chains::*;
#[cfg(verus_keep_ghost)]
use crate::contracts::*;
#[cfg(verus_keep_ghost)]
use crate::contracts_table_copy_head::*;
#[cfg(verus_keep_ghost)]
use crate::deployment::*;
#[cfg(verus_keep_ghost)]
use crate::launches::*;
#[cfg(verus_keep_ghost)]
use crate::layout::*;
#[cfg(verus_keep_ghost)]
use crate::terms::{aff, dim, lin};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a view touches
/// View `v` touches the buffers of `bs` and no other.
#[verifier::opaque]
pub open spec fn touches_these(v: View, bs: Seq<BufferId>) -> bool {
    forall|b: BufferId| #[trigger] view_touches(v, b) == bs.contains(b)
}

/// A view of one cell, read and written, with no guard: it touches the cell's buffer and what the
/// cell's offset loads.
proof fn lemma_one_cell(v: View, c: Cell, b: BufferId)
    requires
        v.cells == seq![c] && v.write_units == seq![c] && v.guards.len() == 0,
    ensures
        view_touches(v, b) == (c.buffer == b || affine_uses_buffer(c.offset, b)),
{
    if c.buffer == b || affine_uses_buffer(c.offset, b) {
        assert(v.cells[0] == c);
    }
}

/// A dense vector touches its buffer.
proof fn lemma_vec_touches(b: BufferId, len: nat)
    ensures
        touches_these(b1_v_vec(b, len), seq![b]),
{
    reveal(touches_these);
    let v = b1_v_vec(b, len);
    lemma_b1_v_vec(b, len);
    assert forall|x: BufferId| #[trigger] view_touches(v, x) == seq![b].contains(x) by {
        lemma_one_cell(v, b1_cell(b), x);
        assert(seq![b][0] == b);
    }
}

/// The page-table view touches the row.
proof fn lemma_table_touches()
    ensures
        touches_these(b1_v_pt(0), seq![b1_b_pt(0)]),
{
    reveal(touches_these);
    reveal(b1_v_pt);
    let v = b1_v_pt(0);
    assert forall|x: BufferId| #[trigger] view_touches(v, x) == seq![b1_b_pt(0)].contains(x) by {
        lemma_one_cell(v, v.cells[0], x);
        assert(seq![b1_b_pt(0)][0] == b1_b_pt(0));
    }
}

/// A view of KV cells touches the pool and the page-table row.
proof fn lemma_kv_touches(v: View, idx: Linear)
    requires
        v.cells == seq![b1_kv_cell(0, idx)] && v.write_units == seq![b1_kv_cell(0, idx)]
            && v.guards.len() == 0,
    ensures
        touches_these(v, seq![b1_b_kv(0), b1_b_pt(0)]),
{
    reveal(touches_these);
    let bs = seq![b1_b_kv(0), b1_b_pt(0)];
    assert forall|x: BufferId| #[trigger] view_touches(v, x) == bs.contains(x) by {
        lemma_one_cell(v, b1_kv_cell(0, idx), x);
        lemma_b1_kv_cell_loads(0, idx, x);
        assert(bs[0] == b1_b_kv(0) && bs[1] == b1_b_pt(0));
    }
}

/// Each view of the event names its cells once more as its write units, so what the event touches
/// it also accesses.
pub open spec fn views_alike(e: AtomicEvent) -> bool {
    &&& forall|k: int|
        0 <= k < e.reads.len() ==> (#[trigger] e.reads[k]).cells == e.reads[k].write_units
    &&& forall|k: int|
        0 <= k < e.writes.len() ==> (#[trigger] e.writes[k]).cells == e.writes[k].write_units
}

// ---------------------------------------------------------------- One launch
/// Event `e` is one launch, not the host's, with no communicator, whose arguments point at the
/// buffers of `bs`; and those are what `e` touches, each on the launch's device or its peer's.
#[verifier::opaque]
pub open spec fn one_launch_fits(e: AtomicEvent, n: nat, r: nat) -> bool {
    let (l, bs) = (e.launches[0], b1_handed(n, r));
    &&& e.launches.len() == 1 && l.device.0 < 2 && l.comm is None && l.slots == b1_ptrs(n, r)
    &&& l.grid == seq![b1_one()] && l.block == seq![b1_one()]
    &&& views_alike(e)
    &&& forall|b: BufferId| #[trigger] event_touches(e, b) == bs.contains(b)
    &&& forall|s: int| 0 <= s < bs.len() ==> reaches(l, buffer_device(b1_frame(), #[trigger] bs[s]))
}

/// Pointers at offset 0 read no memory, and neither do the miniature's grid and block.
proof fn lemma_static(l: Launch, n: nat, r: nat)
    requires
        l.slots == b1_ptrs(n, r) && l.grid == seq![b1_one()] && l.block == seq![b1_one()],
    ensures
        launch_terms_static(l),
{
    reveal(launch_terms_static);
}

/// One launch spans one device.
proof fn lemma_one_device(e: AtomicEvent)
    requires
        e.launches.len() == 1,
    ensures
        !launches_span_devices(e),
{
    reveal(launches_span_devices);
}

/// Such an event's launch is well formed.
proof fn lemma_one_launch(k: KernelContract, j: int, n: nat, r: nat)
    requires
        0 <= j < k.events.len(),
        one_launch_fits(k.events[j], n, r),
    ensures
        event_launches_ok(b1_devices(), b1_frame(), k.events[j]),
{
    let (e, f, bs) = (k.events[j], b1_frame(), b1_handed(n, r));
    let l = e.launches[0];
    reveal(one_launch_fits);
    reveal(event_launches_ok);
    lemma_one_device(e);
    lemma_static(l, n, r);
    assert forall|s: int| 0 <= s < l.slots.len() implies match #[trigger] l.slots[s] {
        ArgSlot::Ptr { buffer, .. } => event_accesses(e, buffer) && reaches(
            l,
            buffer_device(f, buffer),
        ),
        ArgSlot::Scalar { .. } | ArgSlot::Null => true,
    } by {
        assert(bs.contains(bs[s]));
        assert(event_touches(e, bs[s]));
        lemma_touch_accesses(e, bs[s]);
    }
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies slot_names(e, f, b) by {
        let s = choose|s: int| 0 <= s < bs.len() && bs[s] == b;
        assert(e.launches[0].slots[s] == (ArgSlot::Ptr {
            buffer: b,
            offset: aff(lin(0, Seq::empty()), Seq::empty()),
        }));
        reveal(slot_names);
    }
}

/// An event whose reads touch `rs` and whose writes touch `ws`, view by view.
proof fn lemma_event_touches(
    e: AtomicEvent,
    rs: Seq<Seq<BufferId>>,
    ws: Seq<Seq<BufferId>>,
    b: BufferId,
)
    requires
        rs.len() == e.reads.len() && ws.len() == e.writes.len(),
        forall|k: int| 0 <= k < rs.len() ==> touches_these(e.reads[k], #[trigger] rs[k]),
        forall|k: int| 0 <= k < ws.len() ==> touches_these(e.writes[k], #[trigger] ws[k]),
    ensures
        event_touches(e, b) == ((exists|k: int| 0 <= k < rs.len() && (#[trigger] rs[k]).contains(b))
            || (exists|k: int| 0 <= k < ws.len() && (#[trigger] ws[k]).contains(b))),
{
    reveal(touches_these);
    if event_touches(e, b) {
        if exists|k: int| 0 <= k < e.reads.len() && view_touches(#[trigger] e.reads[k], b) {
            let k = choose|k: int| 0 <= k < e.reads.len() && view_touches(#[trigger] e.reads[k], b);
            assert(rs[k].contains(b));
        } else {
            let k = choose|k: int|
                0 <= k < e.writes.len() && view_touches(#[trigger] e.writes[k], b);
            assert(ws[k].contains(b));
        }
    } else {
        if exists|k: int| 0 <= k < rs.len() && (#[trigger] rs[k]).contains(b) {
            let k = choose|k: int| 0 <= k < rs.len() && (#[trigger] rs[k]).contains(b);
            assert(view_touches(e.reads[k], b));
        }
        if exists|k: int| 0 <= k < ws.len() && (#[trigger] ws[k]).contains(b) {
            let k = choose|k: int| 0 <= k < ws.len() && (#[trigger] ws[k]).contains(b);
            assert(view_touches(e.writes[k], b));
        }
    }
}

/// `v` is the dense vector of buffer `b`, in some length.
#[verifier::opaque]
pub open spec fn is_vec(v: View, b: BufferId) -> bool {
    exists|len: nat| v == #[trigger] b1_v_vec(b, len)
}

/// Every dense vector is.
proof fn lemma_vecs()
    ensures
        forall|b: BufferId, len: nat| is_vec(#[trigger] b1_v_vec(b, len), b),
{
    reveal(is_vec);
}

/// The dense vectors of `bs`, in some length each.
#[verifier::opaque]
pub open spec fn vecs_of(vs: Seq<View>, bs: Seq<BufferId>) -> bool {
    vs.len() == bs.len() && forall|k: int| 0 <= k < vs.len() ==> is_vec(#[trigger] vs[k], bs[k])
}

/// Each buffer of `bs` is one of the miniature's, on device `l` runs on or its peer.
#[verifier::opaque]
pub open spec fn all_reached(l: Launch, bs: Seq<BufferId>) -> bool {
    forall|s: int|
        0 <= s < bs.len() ==> (#[trigger] bs[s]).0 < b1_nbuf() && reaches(
            l,
            b1_buffer(bs[s]).device,
        )
}

/// A launch over dense vectors, handed the buffers it reads and then those it writes.
proof fn lemma_dense_fits(e: AtomicEvent, n: nat, r: nat, rb: Seq<BufferId>, wb: Seq<BufferId>)
    requires
        e.launches.len() == 1 && e.launches[0].device.0 < 2 && e.launches[0].comm is None
            && e.launches[0].slots == b1_ptrs(n, r),
        e.launches[0].grid == seq![b1_one()] && e.launches[0].block == seq![b1_one()],
        vecs_of(e.reads, rb) && vecs_of(e.writes, wb),
        b1_handed(n, r) =~= rb + wb,
        all_reached(e.launches[0], rb + wb),
    ensures
        one_launch_fits(e, n, r),
{
    reveal(all_reached);
    reveal(vecs_of);
    reveal(one_launch_fits);
    reveal(is_vec);
    let (rs, ws, bs) = (
        Seq::new(rb.len(), |k: int| seq![rb[k]]),
        Seq::new(wb.len(), |k: int| seq![wb[k]]),
        rb + wb,
    );
    assert forall|k: int| 0 <= k < rs.len() implies touches_these(e.reads[k], #[trigger] rs[k]) by {
        let len = choose|len: nat| e.reads[k] == #[trigger] b1_v_vec(rb[k], len);
        lemma_vec_touches(rb[k], len);
    }
    assert forall|k: int| 0 <= k < ws.len() implies touches_these(
        e.writes[k],
        #[trigger] ws[k],
    ) by {
        let len = choose|len: nat| e.writes[k] == #[trigger] b1_v_vec(wb[k], len);
        lemma_vec_touches(wb[k], len);
    }
    assert(views_alike(e)) by {
        reveal(b1_v_vec);
        assert forall|k: int| 0 <= k < e.reads.len() implies (#[trigger] e.reads[k]).cells
            == e.reads[k].write_units by {
            assert(is_vec(e.reads[k], rb[k]));
        }
        assert forall|k: int| 0 <= k < e.writes.len() implies (#[trigger] e.writes[k]).cells
            == e.writes[k].write_units by {
            assert(is_vec(e.writes[k], wb[k]));
        }
    }
    assert forall|b: BufferId| #[trigger] event_touches(e, b) == bs.contains(b) by {
        lemma_event_touches(e, rs, ws, b);
        if bs.contains(b) {
            let s = choose|s: int| 0 <= s < bs.len() && bs[s] == b;
            if s < rb.len() {
                assert(rs[s][0] == b && rs[s].contains(b));
            } else {
                let i = s - rb.len();
                assert(bs[s] == wb[i]);
                assert(0 <= i < ws.len() && ws[i] == seq![b]);
                assert(seq![b][0] == b);
                assert(ws[i].contains(b));
            }
        }
        if exists|k: int| 0 <= k < rs.len() && (#[trigger] rs[k]).contains(b) {
            let k = choose|k: int| 0 <= k < rs.len() && (#[trigger] rs[k]).contains(b);
            assert(bs[k] == b);
        }
        if exists|k: int| 0 <= k < ws.len() && (#[trigger] ws[k]).contains(b) {
            let k = choose|k: int| 0 <= k < ws.len() && (#[trigger] ws[k]).contains(b);
            assert(bs[rb.len() + k] == b);
        }
    }
}

// ---------------------------------------------------------------- The contracts
/// The table.
proof fn lemma_fits_table_build()
    ensures
        one_launch_fits(b1_k_table().events[0], 0, 1),
{
    reveal(b1_launch);
    reveal(all_reached);
    reveal(vecs_of);
    reveal(b1_handed);
    lemma_vecs();
    lemma_b1_k_table();
    lemma_dense_fits(b1_k_table().events[0], 0, 1, Seq::empty(), seq![b1_b_table(1)]);
}

/// A norm copy.
proof fn lemma_fits_norm(r: nat)
    requires
        r < 2,
    ensures
        one_launch_fits(b1_k_norm(r).events[0], 1 + r, r),
{
    reveal(b1_launch);
    reveal(all_reached);
    reveal(vecs_of);
    reveal(b1_handed);
    lemma_vecs();
    lemma_b1_k_norm(r);
    lemma_dense_fits(
        b1_k_norm(r).events[0],
        1 + r,
        r,
        seq![b1_b_tok(r), b1_b_w_norm(r)],
        seq![b1_b_x(r)],
    );
}

/// The query.
proof fn lemma_fits_q()
    ensures
        one_launch_fits(b1_k_q().events[0], 4, 1),
{
    reveal(b1_launch);
    reveal(all_reached);
    reveal(vecs_of);
    reveal(b1_handed);
    lemma_vecs();
    lemma_b1_k_q();
    lemma_dense_fits(b1_k_q().events[0], 4, 1, seq![b1_b_x(1), b1_b_table(1)], seq![b1_b_q(1)]);
}

/// The query's copy.
proof fn lemma_fits_copy_q()
    ensures
        one_launch_fits(b1_k_copy_q().events[0], 5, 0),
{
    reveal(all_reached);
    reveal(b1_copy);
    reveal(b1_copy_launch);
    reveal(vecs_of);
    reveal(b1_handed);
    lemma_vecs();
    lemma_b1_k_copy_q();
    lemma_dense_fits(b1_k_copy_q().events[0], 5, 0, seq![b1_b_q(1)], seq![b1_b_q(0)]);
}

/// The fused unit.
proof fn lemma_fits_fused()
    ensures
        one_launch_fits(b1_k_fused().events[0], 7, 0),
{
    reveal(b1_launch);
    reveal(all_reached);
    reveal(vecs_of);
    reveal(b1_handed);
    lemma_vecs();
    lemma_b1_k_fused();
    lemma_dense_fits(
        b1_k_fused().events[0],
        7,
        0,
        seq![b1_b_tok(0), b1_b_att(0)],
        seq![b1_b_act(0)],
    );
}

/// The activation's copy.
proof fn lemma_fits_copy_act()
    ensures
        one_launch_fits(b1_k_copy_act().events[0], 8, 1),
{
    reveal(all_reached);
    reveal(b1_copy);
    reveal(b1_copy_launch);
    reveal(vecs_of);
    reveal(b1_handed);
    lemma_vecs();
    lemma_b1_k_copy_act();
    lemma_dense_fits(b1_k_copy_act().events[0], 8, 1, seq![b1_b_act(0)], seq![b1_b_act(1)]);
}

/// A part of the MLP.
proof fn lemma_fits_mlp_part(r: nat)
    requires
        r < 2,
    ensures
        one_launch_fits(b1_k_mlp_part(r).events[0], 9 + r, r),
{
    reveal(b1_launch);
    reveal(all_reached);
    reveal(vecs_of);
    reveal(b1_handed);
    lemma_vecs();
    lemma_b1_k_mlp_part(r);
    lemma_dense_fits(
        b1_k_mlp_part(r).events[0],
        9 + r,
        r,
        seq![b1_b_act(r), b1_b_w_mlp(r)],
        seq![b1_b_ar(r)],
    );
}

/// Contracts 0 to 10, but the KV write and the attention.
proof fn lemma_fits_low(n: nat)
    requires
        n < 11 && n != 3 && n != 6,
    ensures
        one_launch_fits(
            b1_contract_of(n).events[0],
            n,
            if n == 0 || n == 2 || n == 4 || n == 8 || n == 10 {
                1
            } else {
                0
            },
        ),
{
    reveal(b1_contract_of);
    if n == 0 {
        lemma_fits_table_build();
    } else if n < 3 {
        lemma_fits_norm((n - 1) as nat);
    } else if n == 4 {
        lemma_fits_q();
    } else if n == 5 {
        lemma_fits_copy_q();
    } else if n == 7 {
        lemma_fits_fused();
    } else if n == 8 {
        lemma_fits_copy_act();
    } else {
        lemma_fits_mlp_part((n - 9) as nat);
    }
}

/// Contracts 12, 13 and 15, and the attention's second launch.
proof fn lemma_fits_remaining_contracts(n: nat)
    requires
        n == 6 || n == 12 || n == 13 || n == 15,
    ensures
        n != 6 ==> one_launch_fits(b1_contract_of(n).events[0], n, 0),
        n == 6 ==> one_launch_fits(b1_contract_of(6).events[1], b1_kernel_attn_combine(), 0),
{
    reveal(all_reached);
    reveal(b1_launch);
    reveal(b1_readback_launch);
    reveal(vecs_of);
    reveal(b1_contract_of);
    reveal(b1_handed);
    lemma_vecs();
    if n == 12 {
        lemma_b1_k_logits();
        lemma_dense_fits(
            b1_contract_of(12).events[0],
            12,
            0,
            seq![b1_b_ar(0), b1_b_w_head(0)],
            seq![b1_b_log(0)],
        );
    } else if n == 13 {
        lemma_b1_k_next();
        lemma_dense_fits(
            b1_contract_of(13).events[0],
            13,
            0,
            seq![b1_b_log(0)],
            seq![b1_b_next(0)],
        );
    } else if n == 15 {
        lemma_b1_k_readback();
        lemma_dense_fits(
            b1_contract_of(15).events[0],
            15,
            0,
            seq![b1_b_next(0)],
            seq![b1_b_next_host()],
        );
    } else {
        lemma_b1_k_attn();
        lemma_dense_fits(
            b1_contract_of(6).events[1],
            b1_kernel_attn_combine(),
            0,
            seq![b1_b_scr(0)],
            seq![b1_b_att(0)],
        );
    }
}

/// The page-table write.
proof fn lemma_fits_table()
    ensures
        one_launch_fits(b1_contract_of(14).events[0], 14, 0),
{
    reveal(b1_launch);
    reveal(b1_contract_of);
    reveal(b1_handed);
    reveal(one_launch_fits);
    lemma_b1_k_pt();
    lemma_table_touches();
    lemma_vec_touches(b1_b_prefix(), 2);
    let (e, rs, ws) = (
        b1_contract_of(14).events[0],
        seq![seq![b1_b_prefix()]],
        seq![seq![b1_b_pt(0)]],
    );
    assert(views_alike(e)) by {
        reveal(b1_v_pt);
        reveal(b1_v_vec);
    }
    assert forall|b: BufferId| #[trigger] event_touches(e, b) == b1_handed(14, 0).contains(b) by {
        lemma_event_touches(e, rs, ws, b);
        let h = b1_handed(14, 0);
        assert(h[0] == b1_b_prefix() && h[1] == b1_b_pt(0));
        assert(rs[0][0] == b1_b_prefix() && ws[0][0] == b1_b_pt(0));
    }
}

/// The KV write: its write view also loads the page-table row, which it reads.
proof fn lemma_fits_kv()
    ensures
        one_launch_fits(b1_contract_of(3).events[0], 3, 0),
{
    reveal(b1_launch);
    reveal(b1_contract_of);
    reveal(b1_handed);
    reveal(one_launch_fits);
    lemma_b1_k_kv();
    lemma_b1_v_kv_write(0, 2);
    lemma_vec_touches(b1_b_x(0), 2);
    lemma_vec_touches(b1_b_w_attn(0), 4);
    lemma_table_touches();
    lemma_kv_touches(b1_v_kv_write(0, 2), b1_pos_lin());
    let (x, w, p, kv) = (b1_b_x(0), b1_b_w_attn(0), b1_b_pt(0), b1_b_kv(0));
    let (e, rs, ws, bs) = (
        b1_contract_of(3).events[0],
        seq![seq![x], seq![w], seq![p]],
        seq![seq![kv, p]],
        b1_handed(3, 0),
    );
    assert(views_alike(e)) by {
        reveal(b1_v_kv_write);
        reveal(b1_v_pt);
        reveal(b1_v_vec);
    }
    assert forall|b: BufferId| #[trigger] event_touches(e, b) == bs.contains(b) by {
        lemma_event_touches(e, rs, ws, b);
        assert(rs[0][0] == x && rs[1][0] == w && rs[2][0] == p && ws[0][0] == kv && ws[0][1] == p);
        assert(bs[0] == x && bs[1] == w && bs[2] == p && bs[3] == kv);
    }
}

/// The attention's first launch: the query, and the KV window with the row that places it.
proof fn lemma_fits_attn()
    ensures
        one_launch_fits(b1_contract_of(6).events[0], 6, 0),
{
    reveal(b1_launch);
    reveal(b1_contract_of);
    reveal(b1_handed);
    reveal(one_launch_fits);
    lemma_b1_k_attn();
    lemma_b1_v_kv_read(0, 2);
    lemma_vec_touches(b1_b_q(0), 2);
    lemma_vec_touches(b1_b_scr(0), 2);
    lemma_kv_touches(b1_v_kv_read(0, 2), lin(0, seq![(1int, dim(1))]));
    let (q, s, p, kv) = (b1_b_q(0), b1_b_scr(0), b1_b_pt(0), b1_b_kv(0));
    let (e, rs, ws, bs) = (
        b1_contract_of(6).events[0],
        seq![seq![q], seq![kv, p]],
        seq![seq![s]],
        b1_handed(6, 0),
    );
    assert(views_alike(e)) by {
        reveal(b1_v_kv_read);
        reveal(b1_v_pt);
        reveal(b1_v_vec);
    }
    assert forall|b: BufferId| #[trigger] event_touches(e, b) == bs.contains(b) by {
        lemma_event_touches(e, rs, ws, b);
        assert(rs[0][0] == q && rs[1][0] == kv && rs[1][1] == p && ws[0][0] == s);
        assert(bs[0] == q && bs[1] == kv && bs[2] == p && bs[3] == s);
    }
}

/// The all-reduce reads and writes on each rank's GPU.
proof fn lemma_sum_both_ways(r: nat)
    requires
        r < 2,
    ensures
        reads_and_writes_on(b1_frame(), b1_k_allreduce().events[0], DeviceId(r)),
{
    reveal(reads_and_writes_on);
    lemma_b1_k_allreduce();
    lemma_b1_v_vec(b1_b_ar(r), 2);
    let e = b1_k_allreduce().events[0];
    let b = b1_b_ar(r);
    assert(e.reads[r as int] == b1_v_vec(b, 2) && e.writes[r as int] == b1_v_vec(b, 2));
    assert(e.reads[r as int].cells[0].buffer == b && e.writes[r as int].write_units[0].buffer == b);
    assert(view_touches(e.reads[r as int], b) && cells_in(e.writes[r as int].write_units, b));
    assert(buffer_device(b1_frame(), b) == DeviceId(r));
}

/// The all-reduce touches the two sums, one on each GPU.
proof fn lemma_sum_touches(b: BufferId)
    ensures
        event_touches(b1_k_allreduce().events[0], b) == (b == b1_b_ar(0) || b == b1_b_ar(1)),
{
    lemma_b1_k_allreduce();
    lemma_vec_touches(b1_b_ar(0), 2);
    lemma_vec_touches(b1_b_ar(1), 2);
    let bs = seq![seq![b1_b_ar(0)], seq![b1_b_ar(1)]];
    lemma_event_touches(b1_k_allreduce().events[0], bs, bs, b);
    assert(bs[0][0] == b1_b_ar(0) && bs[1][0] == b1_b_ar(1));
}

/// The all-reduce's launches.
proof fn lemma_sum_launches()
    ensures
        event_launches_ok(b1_devices(), b1_frame(), b1_k_allreduce().events[0]),
{
    // Hidden: 430,163 with it, 335,158 without (dearest of four seeds).
    hide(event_touches);
    reveal(b1_launch);
    let (k, f) = (b1_k_allreduce(), b1_frame());
    let e = k.events[0];
    lemma_b1_k_allreduce();
    lemma_sum_both_ways(0);
    lemma_sum_both_ways(1);
    reveal(event_launches_ok);
    reveal(b1_handed);
    assert(views_alike(e)) by {
        reveal(b1_v_vec);
    }
    assert(launches_span_devices(e)) by {
        reveal(launches_span_devices);
        assert(e.launches[0].device != e.launches[1].device);
    }
    assert forall|l: int| 0 <= l < e.launches.len() implies launch_terms_static(
        #[trigger] e.launches[l],
    ) by {
        lemma_static(e.launches[l], 11, l as nat);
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
        lemma_sum_touches(b1_b_ar(l as nat));
        lemma_touch_accesses(e, b1_b_ar(l as nat));
    }
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies slot_names(e, f, b) by {
        lemma_sum_touches(b);
        let l: int = if b == b1_b_ar(0) {
            0
        } else {
            1
        };
        assert(e.launches[l].slots[0] == (ArgSlot::Ptr {
            buffer: b,
            offset: aff(lin(0, Seq::empty()), Seq::empty()),
        }));
        reveal(slot_names);
    }
}

/// The host's read is our own code: one launch, with no argument list.
proof fn lemma_host_launch()
    ensures
        event_launches_ok(b1_devices(), b1_frame(), b1_k_host_read().events[0]),
{
    reveal(b1_host_read_launch);
    lemma_b1_k_host_read();
    let e = b1_k_host_read().events[0];
    lemma_one_device(e);
    assert(is_host(b1_devices(), e.launches[0].device));
    assert(launches_on_host(b1_devices(), e)) by {
        reveal(launches_on_host);
    }
    reveal(event_launches_ok);
}

/// **Every event of every contract has well-formed launches**; only the all-reduce (contract 11)
/// has two.
pub proof fn lemma_b1_event_launches(n: nat, j: int)
    requires
        n < b1_n_contracts(),
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_contract_of(n).events[j].launches.len() > 0,
        n != 11 ==> b1_contract_of(n).events[j].launches.len() == 1,
        event_launches_ok(b1_devices(), b1_frame(), b1_contract_of(n).events[j]),
{
    let k = b1_contract_of(n);
    crate::conflicts::lemma_event_count(n);
    if n == 11 {
        reveal(b1_contract_of);
        lemma_b1_k_allreduce();
        lemma_sum_launches();
    } else if n == 16 {
        reveal(b1_contract_of);
        lemma_b1_k_host_read();
        lemma_host_launch();
    } else {
        let (m, r): (nat, nat) = if n == 6 && j == 1 {
            (b1_kernel_attn_combine(), 0)
        } else {
            (
                n,
                if n == 0 || n == 2 || n == 4 || n == 8 || n == 10 {
                    1
                } else {
                    0
                },
            )
        };
        if n == 3 {
            lemma_fits_kv();
        } else if n == 6 && j == 0 {
            lemma_fits_attn();
        } else if n == 14 {
            lemma_fits_table();
        } else if n < 11 && n != 6 {
            lemma_fits_low(n);
        } else {
            lemma_fits_remaining_contracts(n);
        }
        lemma_one_launch(k, j, m, r);
        assert(k.events[j].launches.len() == 1) by {
            reveal(one_launch_fits);
        }
    }
}

/// Unit `u` of plan `q` runs one of the miniature's contracts, on the miniature's devices and
/// frame.
pub proof fn lemma_unit_runs(q: int, u: int) -> (n: nat)
    requires
        0 <= q < b1_deployment().plans.len(),
        0 <= u < b1_deployment().plans[q].units.len(),
    ensures
        n < b1_n_contracts(),
        contract_of(b1_deployment(), q as nat, u) == b1_contract_of(n),
        b1_deployment().devices == b1_devices(),
        b1_deployment().plans[q].frame == b1_frame(),
{
    lemma_b1_deployment();
    lemma_b1_plans_have_contracts();
    let c = b1_deployment().plans[q].units[u].contract;
    assert(b1_deployment().contracts.contains_key(c));
    c.0
}

/// Unit `u` of plan `q`: its contract cites what its events touch, and its event `j` has
/// well-formed launches that touch their own devices.
proof fn lemma_unit_launches(q: int, u: int)
    requires
        0 <= q < b1_deployment().plans.len(),
        0 <= u < b1_deployment().plans[q].units.len(),
    ensures
        ({
            let (d, k) = (b1_deployment(), contract_of(b1_deployment(), q as nat, u));
            &&& cites_its_events(k) && peers_copy_only(k)
            &&& forall|j: int|
                0 <= j < k.events.len() ==> {
                    let e = #[trigger] k.events[j];
                    event_on_devices(d.plans[q].frame, e) && e.launches.len() > 0
                        && event_launches_ok(d.devices, d.plans[q].frame, e)
                }
        }),
{
    reveal(b1_launch_ok);
    let (d, k) = (b1_deployment(), contract_of(b1_deployment(), q as nat, u));
    let n = lemma_unit_runs(q, u);
    lemma_b1_contract_launch_ok(n);
    assert forall|j: int| 0 <= j < k.events.len() implies {
        let e = #[trigger] k.events[j];
        event_on_devices(d.plans[q].frame, e) && e.launches.len() > 0 && event_launches_ok(
            d.devices,
            d.plans[q].frame,
            e,
        )
    } by {
        lemma_b1_event_launches(n, j);
    }
}

/// **`events_touch_own_devices` holds on the miniature**: every event touches memory of its own
/// launches' devices only, its launches are well formed, and every contract cites only what its
/// events touch.
pub proof fn lemma_b1_launches_on_device()
    ensures
        events_touch_own_devices(b1_deployment()),
{
    let d = b1_deployment();
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies cites_its_events(
        #[trigger] contract_of(d, q as nat, u),
    ) && peers_copy_only(contract_of(d, q as nat, u)) by {
        lemma_unit_launches(q, u);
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
        lemma_unit_launches(q, u);
    }
}

/// **`joints_plain` holds on the miniature**: its one collective, the all-reduce, states no fact,
/// and its views read no word.
pub proof fn lemma_b1_joints_plain()
    ensures
        joints_plain(b1_deployment()),
{
    let d = b1_deployment();
    reveal(joints_plain);
    reveal(joint_plain);
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() && contract_of(d, q, u).events[j].launches.len()
            > 1 implies joint_plain(d, q, contract_of(d, q, u).events[j]) by {
        let n = lemma_unit_runs(q as int, u);
        lemma_b1_event_launches(n, j);
        reveal(b1_contract_of);
        lemma_b1_k_allreduce();
        let vs = seq![b1_v_ar(0, 2), b1_v_ar(1, 2)];
        assert forall|k: int, b: BufferId| 0 <= k < vs.len() implies !#[trigger] view_loads(
            vs[k],
            b,
        ) by {
            reveal(b1_v_vec);
            assert(vs[k] == b1_v_ar(k as nat, 2));
        }
        lemma_no_index_words(vs);
    }
}

/// **`collectives_call_every_device` holds on the miniature**: its one collective has one launch on
/// each of its two ranks, and no other event names a communicator.
pub proof fn lemma_b1_comms_whole()
    ensures
        collectives_call_every_device(b1_deployment()),
{
    let d = b1_deployment();
    let on = ISet::new(|x: DeviceId| x.0 < 2);
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies {
        let e = contract_of(d, q, u).events[j];
        one_launch_each(e) && (event_comm(e) is Some ==> forall|x: DeviceId| #[trigger]
            launched_on(e, x) <==> on.contains(x))
    } by {
        let e = contract_of(d, q, u).events[j];
        let n = lemma_unit_runs(q as int, u);
        lemma_b1_event_launches(n, j);
        if n == 11 {
            reveal(b1_contract_of);
            reveal(b1_launch);
            lemma_b1_k_allreduce();
            assert(e.launches[0].device == DeviceId(0) && e.launches[1].device == DeviceId(1)
                && e.launches.len() == 2);
            reveal(one_launch_each);
            assert forall|x: DeviceId| on.contains(x) implies #[trigger] launched_on(e, x) by {
                assert(e.launches[x.0 as int].device == x);
            }
        } else {
            lemma_lone_launch(e);
            assert(event_comm(e) is None) by {
                reveal(event_launches_ok);
                reveal(launches_span_devices);
                assert(!launches_span_devices(e));
            }
        }
    }
    lemma_comms_whole(d, on);
}

} // verus!
