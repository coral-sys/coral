//! Every event of every plan touches memory of its own launches' devices only, and every contract
//! cites only what its events read or write (`events_touch_own_devices`, a seal clause).
//!
//! The miniature's buffers are `b1_buf(kind, r)`, id `2 * kind + r`, on device `r`, but for the
//! host's copy of the token, on device 3. A dense view touches its one buffer; the KV views touch
//! rank `r`'s KV pool and, through their page-word offset, rank `r`'s page-table row.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use crate::layout::*;
use crate::terms::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::chains::*;
use crate::deployment::*;
use vstd::prelude::*;

verus! {

/// The device of buffer `b`: the host for the emitted token's copy, else its rank's GPU.
pub open spec fn b1_dev_no(b: BufferId) -> nat {
    if b == b1_b_next_host() {
        3
    } else {
        b.0 % 2
    }
}

/// Buffer `b` is one of the miniature's, on device `dev`.
pub open spec fn b1_on(b: BufferId, dev: nat) -> bool {
    b.0 < b1_nbuf() && b1_dev_no(b) == dev
}

/// Every buffer view `v` touches is one of the miniature's, on device `dev`.
#[verifier::opaque]
pub open spec fn b1_view_on(v: View, dev: nat) -> bool {
    forall|b: BufferId| #[trigger] view_touches(v, b) ==> b1_on(b, dev)
}

/// A buffer of the miniature is in the frame, on its own device.
pub proof fn lemma_b1_frame_device(b: BufferId, dev: nat)
    requires
        b1_on(b, dev),
    ensures
        b1_frame().buffers.contains_key(b),
        buffer_device(b1_frame(), b) == DeviceId(dev),
{
}

/// A dense view of `b1_buf(kind, r)` touches that buffer only and loads no index word.
pub proof fn lemma_b1_vec_on(kind: nat, r: nat, len: nat)
    requires
        kind < kind_next_host(),
        r < 2,
    ensures
        b1_view_on(b1_v_vec(b1_buf(kind, r), len), r),
        view_touches(b1_v_vec(b1_buf(kind, r), len), b1_buf(kind, r)),
        forall|b: BufferId| !view_loads(b1_v_vec(b1_buf(kind, r), len), b),
{
    reveal(b1_view_on);
    let v = b1_v_vec(b1_buf(kind, r), len);
    lemma_b1_v_vec(b1_buf(kind, r), len);
    assert(v.cells[0].buffer == b1_buf(kind, r));
    assert forall|b: BufferId| #[trigger] view_touches(v, b) implies b1_on(b, r) by {
        if cells_touch(v.cells, b) {
            let k = choose|k: int|
                0 <= k < v.cells.len() && ((#[trigger] v.cells[k]).buffer == b
                    || affine_uses_buffer(v.cells[k].offset, b));
            assert(k == 0);
        } else if cells_touch(v.write_units, b) {
            let k = choose|k: int|
                0 <= k < v.write_units.len() && ((#[trigger] v.write_units[k]).buffer == b
                    || affine_uses_buffer(v.write_units[k].offset, b));
            assert(k == 0);
        }
    }
}

/// The page-table view of rank `r` touches its row only and loads no index word.
pub proof fn lemma_b1_pt_on(r: nat)
    requires
        r < 2,
    ensures
        b1_view_on(b1_v_pt(r), r),
        view_touches(b1_v_pt(r), b1_b_pt(r)),
{
    reveal(b1_view_on);
    reveal(b1_v_pt);
    let v = b1_v_pt(r);
    assert(v.cells[0].buffer == b1_b_pt(r));
    assert forall|b: BufferId| #[trigger] view_touches(v, b) implies b1_on(b, r) by {
        if cells_touch(v.cells, b) {
            let k = choose|k: int|
                0 <= k < v.cells.len() && ((#[trigger] v.cells[k]).buffer == b
                    || affine_uses_buffer(v.cells[k].offset, b));
            assert(k == 0);
        } else if cells_touch(v.write_units, b) {
            let k = choose|k: int|
                0 <= k < v.write_units.len() && ((#[trigger] v.write_units[k]).buffer == b
                    || affine_uses_buffer(v.write_units[k].offset, b));
            assert(k == 0);
        }
    }
}

/// A KV cell of rank `r` lies in the KV pool and loads a word of the page-table row only.
pub proof fn lemma_b1_kv_cell_loads(r: nat, idx: Linear, b: BufferId)
    ensures
        b1_kv_cell(r, idx).buffer == b1_b_kv(r),
        affine_uses_buffer(b1_kv_cell(r, idx).offset, b) ==> b == b1_b_pt(r),
        affine_uses_buffer(b1_kv_cell(r, idx).offset, b1_b_pt(r)),
{
    let a = b1_kv_cell(r, idx).offset;
    assert(a.words[0].1.buffer == b1_b_pt(r));
    if affine_uses_buffer(a, b) {
        let k = choose|k: int| 0 <= k < a.words.len() && (#[trigger] a.words[k]).1.buffer == b;
        assert(k == 0);
    }
}

/// The KV window view of rank `r` touches the KV pool and the page-table row, and loads words of
/// the row only.
pub proof fn lemma_b1_kv_read_on(r: nat)
    requires
        r < 2,
    ensures
        b1_view_on(b1_v_kv_read(r, 2), r),
        forall|b: BufferId| view_loads(b1_v_kv_read(r, 2), b) ==> b == b1_b_pt(r),
{
    reveal(b1_view_on);
    lemma_b1_v_kv_read(r, 2);
    let v = b1_v_kv_read(r, 2);
    let c = b1_kv_cell(r, lin(0, seq![(1int, dim(1))]));
    assert forall|b: BufferId| #[trigger] view_touches(v, b) implies b1_on(b, r) by {
        lemma_b1_kv_cell_loads(r, lin(0, seq![(1int, dim(1))]), b);
        if cells_touch(v.cells, b) {
            let k = choose|k: int|
                0 <= k < v.cells.len() && ((#[trigger] v.cells[k]).buffer == b
                    || affine_uses_buffer(v.cells[k].offset, b));
            assert(k == 0 && v.cells[k] == c);
        } else if cells_touch(v.write_units, b) {
            let k = choose|k: int|
                0 <= k < v.write_units.len() && ((#[trigger] v.write_units[k]).buffer == b
                    || affine_uses_buffer(v.write_units[k].offset, b));
            assert(k == 0 && v.write_units[k] == c);
        }
    }
    assert forall|b: BufferId| view_loads(v, b) implies b == b1_b_pt(r) by {
        lemma_b1_kv_cell_loads(r, lin(0, seq![(1int, dim(1))]), b);
        if exists|k: int|
            0 <= k < v.cells.len() && affine_uses_buffer((#[trigger] v.cells[k]).offset, b) {
            let k = choose|k: int|
                0 <= k < v.cells.len() && affine_uses_buffer((#[trigger] v.cells[k]).offset, b);
            assert(k == 0 && v.cells[k] == c);
        } else if exists|k: int|
            0 <= k < v.write_units.len() && affine_uses_buffer(
                (#[trigger] v.write_units[k]).offset,
                b,
            ) {
            let k = choose|k: int|
                0 <= k < v.write_units.len() && affine_uses_buffer(
                    (#[trigger] v.write_units[k]).offset,
                    b,
                );
            assert(k == 0 && v.write_units[k] == c);
        }
    }
}

/// The KV write view of rank `r` touches the KV pool and the page-table row, and loads words of the
/// row only.
pub proof fn lemma_b1_kv_write_on(r: nat)
    requires
        r < 2,
    ensures
        b1_view_on(b1_v_kv_write(r, 2), r),
        forall|b: BufferId| view_loads(b1_v_kv_write(r, 2), b) ==> b == b1_b_pt(r),
        cells_in(b1_v_kv_write(r, 2).write_units, b1_b_kv(r)),
{
    reveal(b1_view_on);
    lemma_b1_v_kv_write(r, 2);
    let v = b1_v_kv_write(r, 2);
    let c = b1_kv_cell(r, b1_pos_lin());
    lemma_b1_kv_cell_loads(r, b1_pos_lin(), b1_b_kv(r));
    assert(v.write_units[0] == c);
    assert forall|b: BufferId| #[trigger] view_touches(v, b) implies b1_on(b, r) by {
        lemma_b1_kv_cell_loads(r, b1_pos_lin(), b);
        if cells_touch(v.cells, b) {
            let k = choose|k: int|
                0 <= k < v.cells.len() && ((#[trigger] v.cells[k]).buffer == b
                    || affine_uses_buffer(v.cells[k].offset, b));
            assert(k == 0 && v.cells[k] == c);
        } else if cells_touch(v.write_units, b) {
            let k = choose|k: int|
                0 <= k < v.write_units.len() && ((#[trigger] v.write_units[k]).buffer == b
                    || affine_uses_buffer(v.write_units[k].offset, b));
            assert(k == 0 && v.write_units[k] == c);
        }
    }
    assert forall|b: BufferId| view_loads(v, b) implies b == b1_b_pt(r) by {
        lemma_b1_kv_cell_loads(r, b1_pos_lin(), b);
        if exists|k: int|
            0 <= k < v.cells.len() && affine_uses_buffer((#[trigger] v.cells[k]).offset, b) {
            let k = choose|k: int|
                0 <= k < v.cells.len() && affine_uses_buffer((#[trigger] v.cells[k]).offset, b);
            assert(k == 0 && v.cells[k] == c);
        } else if exists|k: int|
            0 <= k < v.write_units.len() && affine_uses_buffer(
                (#[trigger] v.write_units[k]).offset,
                b,
            ) {
            let k = choose|k: int|
                0 <= k < v.write_units.len() && affine_uses_buffer(
                    (#[trigger] v.write_units[k]).offset,
                    b,
                );
            assert(k == 0 && v.write_units[k] == c);
        }
    }
}

/// Every dense view of a buffer of the miniature touches that buffer only, on its rank's device,
/// and loads no index word.
pub proof fn lemma_b1_all_vecs_on()
    ensures
        forall|kind: nat, r: nat, len: nat|
            kind < kind_next_host() && r < 2 ==> b1_view_on(
                #[trigger] b1_v_vec(b1_buf(kind, r), len),
                r,
            ) && view_touches(b1_v_vec(b1_buf(kind, r), len), b1_buf(kind, r)) && forall|
                b: BufferId,
            |
                !view_loads(b1_v_vec(b1_buf(kind, r), len), b),
{
    assert forall|kind: nat, r: nat, len: nat| kind < kind_next_host() && r < 2 implies b1_view_on(
        #[trigger] b1_v_vec(b1_buf(kind, r), len),
        r,
    ) && view_touches(b1_v_vec(b1_buf(kind, r), len), b1_buf(kind, r)) && forall|b: BufferId|
        !view_loads(b1_v_vec(b1_buf(kind, r), len), b) by {
        lemma_b1_vec_on(kind, r, len);
    }
}

/// An event touches only buffers of the miniature on devices it may touch, and states facts only
/// about such buffers. `rd[k]` / `buffer_word_term[k]` name the device of read / write view `k`;
/// `sd` the device of every buffer a fact loads.
pub proof fn lemma_b1_event_on(e: AtomicEvent, rd: Seq<nat>, wd: Seq<nat>, sd: nat)
    requires
        rd.len() == e.reads.len(),
        wd.len() == e.writes.len(),
        forall|k: int|
            0 <= k < e.reads.len() ==> may_touch(e, DeviceId(#[trigger] rd[k])) && b1_view_on(
                e.reads[k],
                rd[k],
            ),
        forall|k: int|
            0 <= k < e.writes.len() ==> may_touch(e, DeviceId(#[trigger] wd[k])) && b1_view_on(
                e.writes[k],
                wd[k],
            ),
        may_touch(e, DeviceId(sd)),
        forall|b: BufferId| #[trigger] event_states(e, b) ==> b1_on(b, sd),
    ensures
        event_on_devices(b1_frame(), e),
{
    reveal(b1_view_on);
    assert forall|b: BufferId| #[trigger]
        event_touches(e, b) implies b1_frame().buffers.contains_key(b) && may_touch(
        e,
        buffer_device(b1_frame(), b),
    ) by {
        if exists|k: int| 0 <= k < e.reads.len() && view_touches(#[trigger] e.reads[k], b) {
            let k = choose|k: int| 0 <= k < e.reads.len() && view_touches(#[trigger] e.reads[k], b);
            assert(may_touch(e, DeviceId(rd[k])) && b1_view_on(e.reads[k], rd[k]));
            lemma_b1_frame_device(b, rd[k]);
        } else {
            let k = choose|k: int|
                0 <= k < e.writes.len() && view_touches(#[trigger] e.writes[k], b);
            assert(may_touch(e, DeviceId(wd[k])) && b1_view_on(e.writes[k], wd[k]));
            lemma_b1_frame_device(b, wd[k]);
        }
    }
    assert forall|b: BufferId| #[trigger]
        event_states(e, b) implies b1_frame().buffers.contains_key(b) && may_touch(
        e,
        buffer_device(b1_frame(), b),
    ) by {
        lemma_b1_frame_device(b, sd);
    }
}

/// A contract cites only what its events read and stores only through what they write, when each
/// input port's view is read by an event (`ix[p]`) and each output's view is written by one
/// (`ox[o]`), with no index word in the counts, members, zero guards or live guards, and every word
/// an output loads read by an event.
pub proof fn lemma_b1_cites(k: KernelContract, ix: Seq<(int, int)>, ox: Seq<(int, int)>)
    requires
        k.items.words.len() == 0,
        forall|n: int| 0 <= n < k.body.len() ==> (#[trigger] k.body[n]).len.words.len() == 0,
        takes_no_other_item(k),
        ix.len() == k.inputs.len(),
        forall|p: int|
            0 <= p < k.inputs.len() ==> {
                let (j, r) = #[trigger] ix[p];
                &&& 0 <= j < k.events.len() && 0 <= r < k.events[j].reads.len()
                &&& k.events[j].reads[r] == k.inputs[p].view
                &&& k.inputs[p].members.words.len() == 0
                &&& k.inputs[p].zero.len() == 0
            },
        ox.len() == k.outputs.len(),
        forall|o: int|
            0 <= o < k.outputs.len() ==> {
                let (j, w) = #[trigger] ox[o];
                &&& 0 <= j < k.events.len() && 0 <= w < k.events[j].writes.len()
                &&& k.events[j].writes[w] == k.outputs[o].view
                &&& k.outputs[o].live.len() == 0
            },
        forall|o: int, b: BufferId|
            0 <= o < k.outputs.len() && #[trigger] view_loads(k.outputs[o].view, b) ==> events_read(
                k,
                b,
            ),
    ensures
        cites_its_events(k),
{
    assert forall|b: BufferId| #[trigger] contract_cites(k, b) implies events_read(k, b) by {
        assert forall|n: int, a: int|
            0 <= n < k.body.len() && 0 <= a < k.body[n].args.len() implies !operand_loads(
            #[trigger] k.body[n].args[a],
            b,
        ) by {}
        if exists|p: int| 0 <= p < k.inputs.len() && port_loads(#[trigger] k.inputs[p], b) {
            let p = choose|p: int| 0 <= p < k.inputs.len() && port_loads(#[trigger] k.inputs[p], b);
            let (j, r) = ix[p];
            assert(view_touches(k.events[j].reads[r], b));
        } else if exists|o: int|
            0 <= o < k.outputs.len() && output_loads(#[trigger] k.outputs[o], b) {
            let o = choose|o: int|
                0 <= o < k.outputs.len() && output_loads(#[trigger] k.outputs[o], b);
            let (j, w) = ox[o];
            assert(k.outputs[o].live.len() == 0);
            assert(view_loads(k.outputs[o].view, b));
        }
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
        let (j, w) = ox[o];
        assert(cells_in(k.events[j].writes[w].write_units, b));
    }
}

/// The page-table facts load words of rank `r`'s page-table row only.
pub proof fn lemma_b1_pt_facts_load(r: nat, b: BufferId)
    ensures
        fact_loads(b1_pt_in_range(r), b) ==> b == b1_b_pt(r),
        fact_loads(b1_pt_prefix_zero(r), b) ==> b == b1_b_pt(r),
        fact_loads(b1_pt_tail_nonzero(r), b) ==> b == b1_b_pt(r),
{
    reveal(b1_pt_in_range);
    reveal(b1_pt_prefix_zero);
    reveal(b1_pt_tail_nonzero);
    let (a1, a2, a3) = (b1_pt_in_range(r), b1_pt_prefix_zero(r), b1_pt_tail_nonzero(r));
    if fact_loads(a1, b) {
        let c = a1->AllHold_conclusion;
        let k = choose|k: int| 0 <= k < c.words.len() && (#[trigger] c.words[k]).1.buffer == b;
        assert(k == 0);
    }
    if fact_loads(a2, b) {
        let c = a2->AllHold_conclusion;
        let k = choose|k: int| 0 <= k < c.words.len() && (#[trigger] c.words[k]).1.buffer == b;
        assert(k == 0);
    }
    if fact_loads(a3, b) {
        let c = a3->AllHold_conclusion;
        let k = choose|k: int| 0 <= k < c.words.len() && (#[trigger] c.words[k]).1.buffer == b;
        assert(k == 0);
    }
}

/// Contract `k` meets `events_touch_own_devices`'s per-contract clauses on the miniature's frame.
#[verifier::opaque]
pub open spec fn b1_launch_ok(k: KernelContract) -> bool {
    &&& cites_its_events(k)
    &&& peers_copy_only(k)
    &&& forall|j: int|
        0 <= j < k.events.len() ==> event_on_devices(b1_frame(), #[trigger] k.events[j])
}

/// A dense contract of one event of one launch on rank `r`: it reads `reads` (its input ports, in
/// order) and writes `w` (its one output), all dense views on rank `r`, with no integer fact.
pub proof fn lemma_b1_dense_ok(k: KernelContract, n: nat, r: nat, reads: Seq<View>, w: View)
    requires
        r < 2,
        k.events == seq![b1_event(n, r, reads, seq![w], Seq::empty())],
        k.items == b1_one(),
        forall|bn: int| 0 <= bn < k.body.len() ==> (#[trigger] k.body[bn]).len.words.len() == 0,
        takes_no_other_item(k),
        k.inputs.len() == reads.len(),
        forall|p: int| 0 <= p < reads.len() ==> #[trigger] k.inputs[p] == b1_port(reads[p]),
        k.outputs.len() == 1,
        k.outputs[0].view == w,
        k.outputs[0].live.len() == 0,
        forall|p: int| 0 <= p < reads.len() ==> b1_view_on(#[trigger] reads[p], r),
        b1_view_on(w, r),
        forall|b: BufferId| !view_loads(w, b),
    ensures
        b1_launch_ok(k),
{
    reveal(b1_launch);
    reveal(b1_launch_ok);
    let e = k.events[0];
    let ix = Seq::new(reads.len(), |p: int| (0int, p));
    lemma_b1_cites(k, ix, seq![(0int, 0int)]);
    assert(e.launches[0].peer is None);
    assert(may_touch(e, DeviceId(r)));
    lemma_b1_event_on(e, Seq::new(reads.len(), |p: int| r), seq![r], r);
}

/// Contracts 0 to 3.
proof fn lemma_b1_launch_ok_contracts_0_to_3(n: nat)
    requires
        0 <= n <= 3,
    ensures
        b1_launch_ok(b1_contract_of(n)),
{
    reveal(b1_contract_of);
    lemma_b1_all_vecs_on();
    if n == 0 {
        lemma_b1_k_table();
        reveal(b1_k_table);
        lemma_b1_dense_ok(b1_k_table(), 0, 1, Seq::empty(), b1_v_table(1, 2));
    } else if n == 1 || n == 2 {
        let r = (n - 1) as nat;
        lemma_b1_k_norm(r);
        lemma_b1_dense_ok(
            b1_k_norm(r),
            1 + r,
            r,
            seq![b1_v_tok(r, 2), b1_v_w_norm(r, 2)],
            b1_v_x(r, 2),
        );
    } else {
        lemma_b1_kv_ok();
    }
}

/// Contracts 4 to 6.
proof fn lemma_b1_launch_ok_contracts_4_to_6(n: nat)
    requires
        4 <= n <= 6,
    ensures
        b1_launch_ok(b1_contract_of(n)),
{
    reveal(b1_contract_of);
    lemma_b1_all_vecs_on();
    if n == 4 {
        lemma_b1_k_q();
        lemma_b1_dense_ok(b1_k_q(), 4, 1, seq![b1_v_x(1, 2), b1_v_table(1, 2)], b1_v_q(1, 2));
    } else if n == 5 {
        lemma_b1_k_copy_q();
        lemma_b1_copy_ok(5, 0, kind_q());
    } else {
        lemma_b1_attn_ok();
    }
}

/// Contracts 7 to 10.
proof fn lemma_b1_launch_ok_contracts_7_to_10(n: nat)
    requires
        7 <= n <= 10,
    ensures
        b1_launch_ok(b1_contract_of(n)),
{
    reveal(b1_contract_of);
    lemma_b1_all_vecs_on();
    if n == 7 {
        lemma_b1_k_fused();
        lemma_b1_dense_ok(b1_k_fused(), 7, 0, seq![b1_v_tok(0, 2), b1_v_att(0, 2)], b1_v_act(0, 2));
    } else if n == 8 {
        lemma_b1_k_copy_act();
        lemma_b1_copy_ok(8, 1, kind_act());
    } else {
        let r = (n - 9) as nat;
        lemma_b1_k_mlp_part(r);
        lemma_b1_dense_ok(
            b1_k_mlp_part(r),
            9 + r,
            r,
            seq![b1_v_act(r, 2), b1_v_w_mlp(r, 4)],
            b1_v_ar(r, 2),
        );
    }
}

/// Contracts 11 to 13.
proof fn lemma_b1_launch_ok_contracts_11_to_13(n: nat)
    requires
        11 <= n <= 13,
    ensures
        b1_launch_ok(b1_contract_of(n)),
{
    reveal(b1_contract_of);
    lemma_b1_all_vecs_on();
    if n == 11 {
        lemma_b1_allreduce_ok();
    } else if n == 12 {
        lemma_b1_k_logits();
        lemma_b1_dense_ok(
            b1_k_logits(),
            12,
            0,
            seq![b1_v_ar(0, 2), b1_v_w_head(0, 4)],
            b1_v_log(0, 2),
        );
    } else {
        lemma_b1_k_next();
        lemma_b1_dense_ok(b1_k_next(), 13, 0, seq![b1_v_log(0, 2)], b1_v_next(0, 1));
    }
}

/// Every contract of the miniature meets `events_touch_own_devices`'s per-contract clauses.
pub proof fn lemma_b1_contract_launch_ok(n: nat)
    requires
        n < b1_n_contracts(),
    ensures
        b1_launch_ok(b1_contract_of(n)),
{
    reveal(b1_contract_of);
    if n < 4 {
        lemma_b1_launch_ok_contracts_0_to_3(n);
    } else if n < 7 {
        lemma_b1_launch_ok_contracts_4_to_6(n);
    } else if n < 11 {
        lemma_b1_launch_ok_contracts_7_to_10(n);
    } else if n < 14 {
        lemma_b1_launch_ok_contracts_11_to_13(n);
    } else if n == 15 {
        lemma_b1_readback_ok();
    } else if n == 16 {
        lemma_b1_host_read_ok();
    } else {
        lemma_b1_pt_on(0);
        lemma_b1_pt_ok();
    }
}

/// The KV write (contract 3): reads `x`, `w_attn` and the page-table row, writes the KV pool at
/// page `PT[pos]`.
pub proof fn lemma_b1_kv_ok()
    ensures
        b1_launch_ok(b1_k_kv()),
{
    reveal(b1_launch);
    reveal(b1_launch_ok);
    lemma_b1_all_vecs_on();
    lemma_b1_pt_on(0);
    lemma_b1_kv_write_on(0);
    lemma_b1_k_kv();
    let k = b1_k_kv();
    let e = k.events[0];
    assert forall|o: int, b: BufferId|
        0 <= o < k.outputs.len() && #[trigger] view_loads(k.outputs[o].view, b) implies events_read(
        k,
        b,
    ) by {
        assert(b == b1_b_pt(0));
        assert(view_touches(k.events[0].reads[2], b));
    }
    lemma_b1_cites(k, seq![(0int, 0int), (0int, 1int)], seq![(0int, 0int)]);
    assert forall|b: BufferId| #[trigger] event_states(e, b) implies b1_on(b, 0) by {
        lemma_b1_pt_facts_load(0, b);
        let q = choose|q: int| 0 <= q < e.int_pre.len() && fact_loads(#[trigger] e.int_pre[q], b);
        assert(q == 0);
    }
    assert(may_touch(e, DeviceId(0)));
    lemma_b1_event_on(e, seq![0nat, 0nat, 0nat], seq![0nat], 0);
}

/// A copy (contract `n`) on rank `r`: reads the other rank's buffer of kind `kind`, writes its own.
pub proof fn lemma_b1_copy_ok(n: nat, r: nat, kind: nat)
    requires
        r < 2,
        kind < kind_next_host(),
    ensures
        b1_launch_ok(
            b1_copy(n, r, b1_v_vec(b1_buf(kind, (1 - r) as nat), 2), b1_v_vec(b1_buf(kind, r), 2)),
        ),
{
    reveal(b1_copy_launch);
    reveal(b1_copy);
    reveal(b1_launch_ok);
    lemma_b1_all_vecs_on();
    let (src, dst) = (b1_v_vec(b1_buf(kind, (1 - r) as nat), 2), b1_v_vec(b1_buf(kind, r), 2));
    let k = b1_copy(n, r, src, dst);
    let e = k.events[0];
    lemma_b1_cites(k, seq![(0int, 0int)], seq![(0int, 0int)]);
    assert(may_touch(e, DeviceId(r)));
    assert(may_touch(e, DeviceId((1 - r) as nat)));
    lemma_b1_event_on(e, seq![(1 - r) as nat], seq![r], r);
}

/// The host's copy of the token is on the host, and its view loads no word.
proof fn lemma_b1_host_on()
    ensures
        b1_view_on(b1_v_next_host(), 3),
        view_touches(b1_v_next_host(), b1_b_next_host()),
        forall|b: BufferId| !view_loads(b1_v_next_host(), b),
{
    reveal(b1_view_on);
    let v = b1_v_next_host();
    lemma_b1_v_vec(b1_b_next_host(), 1);
    assert(v.cells[0].buffer == b1_b_next_host());
    assert forall|b: BufferId| #[trigger] view_touches(v, b) implies b1_on(b, 3) by {
        if cells_touch(v.cells, b) {
            let k = choose|k: int|
                0 <= k < v.cells.len() && ((#[trigger] v.cells[k]).buffer == b
                    || affine_uses_buffer(v.cells[k].offset, b));
            assert(k == 0);
        } else if cells_touch(v.write_units, b) {
            let k = choose|k: int|
                0 <= k < v.write_units.len() && ((#[trigger] v.write_units[k]).buffer == b
                    || affine_uses_buffer(v.write_units[k].offset, b));
            assert(k == 0);
        }
    }
}

/// The readback: launched on GPU 0, the host its peer; it reads the one and writes the other.
proof fn lemma_b1_readback_ok()
    ensures
        b1_launch_ok(b1_k_readback()),
{
    reveal(b1_launch_ok);
    reveal(b1_readback_launch);
    lemma_b1_k_readback();
    lemma_b1_vec_on(kind_next(), 0, 1);
    lemma_b1_host_on();
    let k = b1_k_readback();
    let e = k.events[0];
    assert(e.launches[0] == b1_readback_launch());
    lemma_b1_cites(k, seq![(0int, 0int)], seq![(0int, 0int)]);
    assert(may_touch(e, DeviceId(0)));
    assert(may_touch(e, DeviceId(3)));
    lemma_b1_event_on(e, seq![0nat], seq![3nat], 0);
}

/// The host's read: launched on the reading host thread, on the buffer it reads.
proof fn lemma_b1_host_read_ok()
    ensures
        b1_launch_ok(b1_k_host_read()),
{
    reveal(b1_host_read_launch);
    reveal(b1_launch_ok);
    lemma_b1_k_host_read();
    lemma_b1_host_on();
    let k = b1_k_host_read();
    let e = k.events[0];
    assert(e.launches[0] == b1_host_read_launch());
    lemma_b1_cites(k, Seq::empty(), Seq::empty());
    assert(may_touch(e, DeviceId(3)));
    lemma_b1_event_on(e, seq![3nat], Seq::empty(), 3);
}

/// The attention chain (contract 6): event 0 reads `q` and the KV window (with its page-table
/// words), event 1 combines the scratch.
pub proof fn lemma_b1_attn_ok()
    ensures
        b1_launch_ok(b1_k_attn()),
{
    reveal(b1_launch);
    reveal(b1_launch_ok);
    lemma_b1_all_vecs_on();
    lemma_b1_kv_read_on(0);
    lemma_b1_k_attn();
    let k = b1_k_attn();
    lemma_b1_cites(k, seq![(0int, 0int), (0int, 1int)], seq![(1int, 0int)]);
    let (e0, e1) = (k.events[0], k.events[1]);
    assert forall|b: BufferId| #[trigger] event_states(e0, b) implies b1_on(b, 0) by {
        lemma_b1_pt_facts_load(0, b);
        let q = choose|q: int| 0 <= q < e0.int_pre.len() && fact_loads(#[trigger] e0.int_pre[q], b);
        assert(q == 0);
    }
    assert(may_touch(e0, DeviceId(0)));
    assert(may_touch(e1, DeviceId(0)));
    lemma_b1_event_on(e0, seq![0nat, 0nat], seq![0nat], 0);
    lemma_b1_event_on(e1, seq![0nat], seq![0nat], 0);
}

/// The AllReduce (contract 11): one joint event of a launch on each rank, reading and writing both
/// ranks' sums.
pub proof fn lemma_b1_allreduce_ok()
    ensures
        b1_launch_ok(b1_k_allreduce()),
{
    reveal(b1_launch);
    reveal(b1_launch_ok);
    lemma_b1_all_vecs_on();
    lemma_b1_k_allreduce();
    let k = b1_k_allreduce();
    let e = k.events[0];
    lemma_b1_cites(k, seq![(0int, 0int), (0int, 1int)], seq![(0int, 0int), (0int, 1int)]);
    assert(may_touch(e, DeviceId(0)) && may_touch(e, DeviceId(1)));
    lemma_b1_event_on(e, seq![0nat, 1nat], seq![0nat, 1nat], 0);
}

/// The page-table write (contract 14): reads the prefix's page word, writes rank 0's page-table row
/// and states facts about the two.
pub proof fn lemma_b1_pt_ok()
    ensures
        b1_launch_ok(b1_k_pt()),
{
    reveal(b1_launch);
    reveal(b1_launch_ok);
    lemma_b1_pt_on(0);
    lemma_b1_vec_on(kind_table(), 0, 2);
    crate::prefix_word::lemma_prefix_uses();
    lemma_b1_k_pt();
    let k = b1_k_pt();
    let e = k.events[0];
    lemma_b1_cites(k, Seq::empty(), Seq::empty());
    assert forall|b: BufferId| #[trigger] event_states(e, b) implies b1_on(b, 0) by {
        lemma_b1_pt_facts_load(0, b);
        if exists|q: int| 0 <= q < e.int_post.len() && fact_loads(#[trigger] e.int_post[q], b) {
            let q = choose|q: int|
                0 <= q < e.int_post.len() && fact_loads(#[trigger] e.int_post[q], b);
            assert(q == 0 || q == 1 || q == 2);
        } else {
            let q = choose|q: int|
                0 <= q < e.int_pre.len() && fact_loads(#[trigger] e.int_pre[q], b);
            assert(q == 0);
        }
    }
    assert(may_touch(e, DeviceId(0)));
    lemma_b1_event_on(e, seq![0nat], seq![0nat], 0);
}

} // verus!
