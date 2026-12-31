//! Which of the miniature's events meet (`events_meet`): every two events where one writes a buffer
//! the other reads, writes or cites as the page table run on that buffer's device, or one of them
//! is a copy that names it as its peer. So the event-level filter on sync edges drops no order a
//! conflict rule reads (`lemma_b1_share_meets`).
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_writes_buffer;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::lemma_tile_meets;
use crate::layout::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::chains::*;
use crate::conflicts::*;
use crate::deployment::*;
use crate::launches::*;
use vstd::prelude::*;

verus! {

/// The device the events of contract `n` run on: the host for the token read, rank 1 for the table,
/// rank 1's norm, q, copy of the activation and MLP half, else rank 0 (the all-reduce runs on
/// both).
pub open spec fn b1_ev_dev(n: nat) -> nat {
    if n == 16 {
        3
    } else if n == 0 || n == 2 || n == 4 || n == 8 || n == 10 {
        1
    } else {
        0
    }
}

/// The peer of copy `n` (5, 8 and 15): the other rank, or the host for the readback.
pub open spec fn b1_ev_peer(n: nat) -> nat {
    if n == 5 {
        1
    } else if n == 8 {
        0
    } else {
        3
    }
}

/// Where event `j` of contract `n` runs and what it may touch beyond that. Only the all-reduce has
/// two launches, and it asks no fact.
pub open spec fn b1_ev_where(n: nat, j: int) -> bool {
    let e = b1_contract_of(n).events[j];
    &&& launched_on(e, DeviceId(b1_ev_dev(n)))
    &&& n == 11 ==> launched_on(e, DeviceId(1)) && e.int_pre.len() == 0
    &&& n != 11 ==> e.launches.len() == 1
    &&& (n == 5 || n == 8 || n == 15) ==> may_touch(e, DeviceId(b1_ev_peer(n)))
}

proof fn lemma_b1_where_contracts_0_to_4(n: nat, j: int)
    requires
        0 <= n <= 4,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_ev_where(n, j),
{
    reveal(b1_launch);
    reveal(b1_contract_of);
    reveal(b1_k_table);
    reveal(b1_k_norm);
    reveal(b1_k_kv);
    reveal(b1_k_q);
    let e = b1_contract_of(n).events[j];
    assert(e.launches[0].device == DeviceId(b1_ev_dev(n)));
}

proof fn lemma_b1_where_contracts_5_to_8(n: nat, j: int)
    requires
        5 <= n <= 8,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_ev_where(n, j),
{
    reveal(b1_copy_launch);
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_launch);
    reveal(b1_k_copy_q);
    reveal(b1_k_attn);
    reveal(b1_k_fused);
    reveal(b1_k_copy_act);
    let e = b1_contract_of(n).events[j];
    assert(e.launches[0].device == DeviceId(b1_ev_dev(n)));
}

proof fn lemma_b1_where_contracts_9_to_12(n: nat, j: int)
    requires
        9 <= n <= 12,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_ev_where(n, j),
{
    reveal(b1_contract_of);
    reveal(b1_launch);
    reveal(b1_k_mlp_part);
    reveal(b1_k_allreduce);
    reveal(b1_k_logits);
    let e = b1_contract_of(n).events[j];
    assert(e.launches[0].device == DeviceId(b1_ev_dev(n)));
    if n == 11 {
        assert(e.launches[1].device == DeviceId(1));
    }
}

proof fn lemma_b1_where_contracts_13_to_16(n: nat, j: int)
    requires
        13 <= n <= 16,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_ev_where(n, j),
{
    reveal(b1_contract_of);
    reveal(b1_launch);
    reveal(b1_readback_launch);
    reveal(b1_host_read_launch);
    reveal(b1_k_next);
    reveal(b1_k_pt);
    reveal(b1_k_readback);
    reveal(b1_k_host_read);
    let e = b1_contract_of(n).events[j];
    assert(e.launches[0].device == DeviceId(b1_ev_dev(n)));
}

/// Where every event of the miniature runs.
pub proof fn lemma_b1_where(n: nat, j: int)
    requires
        n < 17,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_ev_where(n, j),
{
    if n <= 4 {
        lemma_b1_where_contracts_0_to_4(n, j);
    } else if n <= 8 {
        lemma_b1_where_contracts_5_to_8(n, j);
    } else if n <= 12 {
        lemma_b1_where_contracts_9_to_12(n, j);
    } else {
        lemma_b1_where_contracts_13_to_16(n, j);
    }
}

/// The buffer a writer of contract `n` writes is on the device it runs on (or, for the readback,
/// its peer).
proof fn lemma_b1_write_dev(n: nat, j: int, b: BufferId)
    requires
        n < 17,
        writes_buf(n, j, b),
    ensures
        b1_dev_no(b) == b1_ev_dev(n) || (n == 15 && b1_dev_no(b) == 3) || (n == 11 && b1_dev_no(b)
            == 1),
{
    reveal(writes_buf);
}

/// Only the readback and the host's read use the token's host buffer.
proof fn lemma_b1_host_users(n: nat, j: int, b: BufferId)
    requires
        n < 17,
        b1_dev_no(b) == 3,
        reads_buf(n, j, b) || writes_buf(n, j, b) || cites_buf(n, j, b),
    ensures
        n == 15 || n == 16,
{
    reveal(writes_buf);
    reveal(reads_buf);
}

/// A buffer an event of contract `n` reads, writes or cites as the page table is on the device it
/// runs on, or on its copy's peer, or (the all-reduce) on rank 1.
proof fn lemma_b1_use_dev(n: nat, j: int, b: BufferId)
    requires
        n < 17,
        reads_buf(n, j, b) || writes_buf(n, j, b) || cites_buf(n, j, b),
    ensures
        b1_dev_no(b) == b1_ev_dev(n) || ((n == 5 || n == 8 || n == 15) && b1_dev_no(b)
            == b1_ev_peer(n)) || (n == 11 && b1_dev_no(b) == 1),
{
    reveal(writes_buf);
    reveal(reads_buf);
}

/// The first cell of each form of view, read or written, lies in the buffer that the view is of.
proof fn lemma_first_cells()
    ensures
        forall|b: BufferId, len: nat|
            (#[trigger] b1_v_vec(b, len)).cells.len() == 1 && b1_v_vec(b, len).cells[0].buffer == b
                && b1_v_vec(b, len).write_units.len() == 1 && b1_v_vec(b, len).write_units[0].buffer
                == b,
        b1_v_kv_read(0, 2).cells.len() == 1 && b1_v_kv_read(0, 2).cells[0].buffer == b1_b_kv(0),
        b1_v_kv_write(0, 2).write_units.len() == 1 && b1_v_kv_write(0, 2).write_units[0].buffer
            == b1_b_kv(0),
        b1_v_pt(0).cells.len() == 1 && b1_v_pt(0).cells[0].buffer == b1_b_pt(0),
        b1_v_pt(0).write_units.len() == 1 && b1_v_pt(0).write_units[0].buffer == b1_b_pt(0),
{
    reveal(b1_v_vec);
    reveal(b1_v_kv_read);
    reveal(b1_v_kv_write);
    reveal(b1_v_pt);
}

/// An event accesses the buffer of a read view's first cell.
proof fn lemma_read_named(e: AtomicEvent, k: int, b: BufferId)
    requires
        0 <= k < e.reads.len() && e.reads[k].cells.len() > 0 && e.reads[k].cells[0].buffer == b,
    ensures
        event_accesses(e, b),
{
    reveal(event_accesses);
    assert(cells_in(e.reads[k].cells, b));
}

/// An event writes the buffer of a write view's first unit, and accesses it.
proof fn lemma_write_named(e: AtomicEvent, k: int, b: BufferId)
    requires
        0 <= k < e.writes.len() && e.writes[k].write_units.len() > 0
            && e.writes[k].write_units[0].buffer == b,
    ensures
        event_writes_buffer(e, b) && event_accesses(e, b),
{
    reveal(event_accesses);
    reveal(event_writes_buffer);
    assert(cells_in(e.writes[k].write_units, b));
}

/// The tables say no more of buffer `b` than contract `n` does: an event writes what they call
/// written, and accesses what they call read, written or cited.
#[verifier::opaque]
spec fn b1_uses_right(n: nat, j: int, b: BufferId) -> bool {
    let e = b1_contract_of(n).events[j];
    &&& writes_buf(n, j, b) ==> event_writes_buffer(e, b) && b.0 < b1_nbuf()
    &&& reads_buf(n, j, b) || writes_buf(n, j, b) || cites_buf(n, j, b) ==> event_accesses(e, b)
}

proof fn lemma_b1_uses_0_to_4(n: nat, j: int, b: BufferId)
    requires
        0 <= n <= 4,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_uses_right(n, j, b),
{
    reveal(b1_contract_of);
    reveal(b1_uses_right);
    reveal(writes_buf);
    reveal(reads_buf);
    lemma_first_cells();
    let e = b1_contract_of(n).events[j];
    if n == 0 {
        lemma_b1_k_table();
        assert(j == 0);
        assert(e.writes[0] == b1_v_table(1, 2));
        lemma_write_named(e, 0, b1_b_table(1));
    } else if n == 1 {
        lemma_b1_k_norm(0);
        assert(j == 0);
        assert(e.reads[0] == b1_v_tok(0, 2));
        lemma_read_named(e, 0, b1_b_tok(0));
        assert(e.reads[1] == b1_v_w_norm(0, 2));
        lemma_read_named(e, 1, b1_b_w_norm(0));
        assert(e.writes[0] == b1_v_x(0, 2));
        lemma_write_named(e, 0, b1_b_x(0));
    } else if n == 2 {
        lemma_b1_k_norm(1);
        assert(j == 0);
        assert(e.reads[0] == b1_v_tok(1, 2));
        lemma_read_named(e, 0, b1_b_tok(1));
        assert(e.reads[1] == b1_v_w_norm(1, 2));
        lemma_read_named(e, 1, b1_b_w_norm(1));
        assert(e.writes[0] == b1_v_x(1, 2));
        lemma_write_named(e, 0, b1_b_x(1));
    } else if n == 3 {
        lemma_b1_k_kv();
        assert(j == 0);
        assert(e.reads[0] == b1_v_x(0, 2));
        lemma_read_named(e, 0, b1_b_x(0));
        assert(e.reads[1] == b1_v_w_attn(0, 4));
        lemma_read_named(e, 1, b1_b_w_attn(0));
        assert(e.reads[2] == b1_v_pt(0));
        lemma_read_named(e, 2, b1_b_pt(0));
        assert(e.writes[0] == b1_v_kv_write(0, 2));
        lemma_write_named(e, 0, b1_b_kv(0));
    } else {
        lemma_b1_k_q();
        assert(j == 0);
        assert(e.reads[0] == b1_v_x(1, 2));
        lemma_read_named(e, 0, b1_b_x(1));
        assert(e.reads[1] == b1_v_table(1, 2));
        lemma_read_named(e, 1, b1_b_table(1));
        assert(e.writes[0] == b1_v_q(1, 2));
        lemma_write_named(e, 0, b1_b_q(1));
    }
}

proof fn lemma_b1_uses_5_to_8(n: nat, j: int, b: BufferId)
    requires
        5 <= n <= 8,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_uses_right(n, j, b),
{
    reveal(b1_contract_of);
    reveal(b1_uses_right);
    reveal(writes_buf);
    reveal(reads_buf);
    lemma_first_cells();
    let e = b1_contract_of(n).events[j];
    if n == 5 {
        lemma_b1_k_copy_q();
        reveal(b1_copy);
        assert(j == 0);
        assert(e.reads[0] == b1_v_q(1, 2));
        lemma_read_named(e, 0, b1_b_q(1));
        assert(e.writes[0] == b1_v_q(0, 2));
        lemma_write_named(e, 0, b1_b_q(0));
    } else if n == 6 {
        lemma_b1_k_attn();
        if j == 0 {
            assert(e.reads[0] == b1_v_q(0, 2));
            lemma_read_named(e, 0, b1_b_q(0));
            assert(e.reads[1] == b1_v_kv_read(0, 2));
            lemma_read_named(e, 1, b1_b_kv(0));
            assert(e.writes[0] == b1_v_scr(0, 2));
            lemma_write_named(e, 0, b1_b_scr(0));
            // The window finds its pages by the table's words, and the event asks a fact of them.
            let f = b1_pt_in_range(0);
            assert(e.int_pre[0] == f);
            assert(event_accesses(e, b1_b_pt(0))) by {
                reveal(event_accesses);
                reveal(b1_pt_in_range);
                assert(f->AllHold_conclusion.words[0].1.buffer == b1_b_pt(0));
                assert(affine_uses_buffer(f->AllHold_conclusion, b1_b_pt(0)));
                assert(fact_loads(e.int_pre[0], b1_b_pt(0)));
                assert(event_states(e, b1_b_pt(0)));
            }
        } else {
            assert(e.reads[0] == b1_v_scr(0, 2));
            lemma_read_named(e, 0, b1_b_scr(0));
            assert(e.writes[0] == b1_v_att(0, 2));
            lemma_write_named(e, 0, b1_b_att(0));
        }
    } else if n == 7 {
        lemma_b1_k_fused();
        assert(j == 0);
        assert(e.reads[0] == b1_v_tok(0, 2));
        lemma_read_named(e, 0, b1_b_tok(0));
        assert(e.reads[1] == b1_v_att(0, 2));
        lemma_read_named(e, 1, b1_b_att(0));
        assert(e.writes[0] == b1_v_act(0, 2));
        lemma_write_named(e, 0, b1_b_act(0));
    } else {
        lemma_b1_k_copy_act();
        reveal(b1_copy);
        assert(j == 0);
        assert(e.reads[0] == b1_v_act(0, 2));
        lemma_read_named(e, 0, b1_b_act(0));
        assert(e.writes[0] == b1_v_act(1, 2));
        lemma_write_named(e, 0, b1_b_act(1));
    }
}

proof fn lemma_b1_uses_9_to_12(n: nat, j: int, b: BufferId)
    requires
        9 <= n <= 12,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_uses_right(n, j, b),
{
    reveal(b1_contract_of);
    reveal(b1_uses_right);
    reveal(writes_buf);
    reveal(reads_buf);
    lemma_first_cells();
    let e = b1_contract_of(n).events[j];
    if n == 9 {
        lemma_b1_k_mlp_part(0);
        assert(j == 0);
        assert(e.reads[0] == b1_v_act(0, 2));
        lemma_read_named(e, 0, b1_b_act(0));
        assert(e.reads[1] == b1_v_w_mlp(0, 4));
        lemma_read_named(e, 1, b1_b_w_mlp(0));
        assert(e.writes[0] == b1_v_ar(0, 2));
        lemma_write_named(e, 0, b1_b_ar(0));
    } else if n == 10 {
        lemma_b1_k_mlp_part(1);
        assert(j == 0);
        assert(e.reads[0] == b1_v_act(1, 2));
        lemma_read_named(e, 0, b1_b_act(1));
        assert(e.reads[1] == b1_v_w_mlp(1, 4));
        lemma_read_named(e, 1, b1_b_w_mlp(1));
        assert(e.writes[0] == b1_v_ar(1, 2));
        lemma_write_named(e, 0, b1_b_ar(1));
    } else if n == 11 {
        lemma_b1_k_allreduce();
        assert(j == 0);
        assert(e.reads[0] == b1_v_ar(0, 2));
        lemma_read_named(e, 0, b1_b_ar(0));
        assert(e.reads[1] == b1_v_ar(1, 2));
        lemma_read_named(e, 1, b1_b_ar(1));
        assert(e.writes[0] == b1_v_ar(0, 2));
        lemma_write_named(e, 0, b1_b_ar(0));
        assert(e.writes[1] == b1_v_ar(1, 2));
        lemma_write_named(e, 1, b1_b_ar(1));
    } else {
        lemma_b1_k_logits();
        assert(j == 0);
        assert(e.reads[0] == b1_v_ar(0, 2));
        lemma_read_named(e, 0, b1_b_ar(0));
        assert(e.reads[1] == b1_v_w_head(0, 4));
        lemma_read_named(e, 1, b1_b_w_head(0));
        assert(e.writes[0] == b1_v_log(0, 2));
        lemma_write_named(e, 0, b1_b_log(0));
    }
}

proof fn lemma_b1_uses_13_to_16(n: nat, j: int, b: BufferId)
    requires
        13 <= n <= 16,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_uses_right(n, j, b),
{
    reveal(b1_contract_of);
    reveal(b1_uses_right);
    reveal(writes_buf);
    reveal(reads_buf);
    lemma_first_cells();
    let e = b1_contract_of(n).events[j];
    if n == 13 {
        lemma_b1_k_next();
        assert(j == 0);
        assert(e.reads[0] == b1_v_log(0, 2));
        lemma_read_named(e, 0, b1_b_log(0));
        assert(e.writes[0] == b1_v_next(0, 1));
        lemma_write_named(e, 0, b1_b_next(0));
    } else if n == 14 {
        lemma_b1_k_pt();
        assert(j == 0);
        assert(e.reads[0] == b1_v_prefix());
        lemma_read_named(e, 0, b1_b_prefix());
        assert(e.writes[0] == b1_v_pt(0));
        lemma_write_named(e, 0, b1_b_pt(0));
    } else if n == 15 {
        lemma_b1_k_readback();
        assert(j == 0);
        assert(e.reads[0] == b1_v_next(0, 1));
        lemma_read_named(e, 0, b1_b_next(0));
        assert(e.writes[0] == b1_v_next_host());
        lemma_write_named(e, 0, b1_b_next_host());
    } else {
        lemma_b1_k_host_read();
        assert(j == 0);
        assert(e.reads[0] == b1_v_next_host());
        lemma_read_named(e, 0, b1_b_next_host());
    }
}

/// The tables are right of every event of the miniature.
proof fn lemma_b1_uses(n: nat, j: int, b: BufferId)
    requires
        n < 17,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        writes_buf(n, j, b) ==> event_writes_buffer(b1_contract_of(n).events[j], b) && b.0
            < b1_nbuf(),
        reads_buf(n, j, b) || writes_buf(n, j, b) || cites_buf(n, j, b) ==> event_accesses(
            b1_contract_of(n).events[j],
            b,
        ),
{
    reveal(b1_uses_right);
    if n <= 4 {
        lemma_b1_uses_0_to_4(n, j, b);
    } else if n <= 8 {
        lemma_b1_uses_5_to_8(n, j, b);
    } else if n <= 12 {
        lemma_b1_uses_9_to_12(n, j, b);
    } else {
        lemma_b1_uses_13_to_16(n, j, b);
    }
}

/// **Two events of the miniature where one writes a buffer the other reads, writes or cites as the
/// page table meet.**
pub proof fn lemma_b1_share_meets(n: nat, j: int, n2: nat, j2: int, b: BufferId)
    requires
        n < 17,
        n2 < 17,
        0 <= j < b1_contract_of(n).events.len(),
        0 <= j2 < b1_contract_of(n2).events.len(),
        writes_buf(n, j, b),
        reads_buf(n2, j2, b) || writes_buf(n2, j2, b) || cites_buf(n2, j2, b),
    ensures
        events_meet(b1_frame(), b1_contract_of(n).events[j], b1_contract_of(n2).events[j2]),
{
    lemma_b1_share_card(n, j, n2, j2, b);
    lemma_b1_uses(n, j, b);
    lemma_b1_uses(n2, j2, b);
    assert(tiles_meet(b1_frame(), b, b)) by {
        reveal(tiles_meet);
        assert(b1_frame().buffers.contains_key(b));
    }
    lemma_tile_meets(b1_frame(), b1_contract_of(n).events[j], b1_contract_of(n2).events[j2], b, b);
}

/// Such two events share a device.
proof fn lemma_b1_share_card(n: nat, j: int, n2: nat, j2: int, b: BufferId)
    requires
        n < 17,
        n2 < 17,
        0 <= j < b1_contract_of(n).events.len(),
        0 <= j2 < b1_contract_of(n2).events.len(),
        writes_buf(n, j, b),
        reads_buf(n2, j2, b) || writes_buf(n2, j2, b) || cites_buf(n2, j2, b),
    ensures
        share_card(b1_contract_of(n).events[j], b1_contract_of(n2).events[j2]),
{
    reveal(share_card);
    lemma_b1_where(n, j);
    lemma_b1_where(n2, j2);
    lemma_b1_write_dev(n, j, b);
    lemma_b1_use_dev(n2, j2, b);
    let a = b1_contract_of(n).events[j];
    let c = b1_contract_of(n2).events[j2];
    let x = DeviceId(b1_dev_no(b));
    let g = DeviceId(b1_ev_dev(n));
    if b1_ev_dev(n) == b1_ev_dev(n2) {
        assert(launched_on(a, g) && may_touch(c, g));
    } else if b1_dev_no(b) == b1_ev_dev(n) {
        // The reader does not run there, so it is a copy with that peer, or the all-reduce on
        // rank 1.
        assert(launched_on(a, x) && may_touch(c, x));
    } else if n == 11 && b1_dev_no(b) == 1 {
        assert(launched_on(a, x) && may_touch(c, x));
    } else {
        // The readback writes the host's token buffer; only the host's read uses it.
        assert(n == 15 && b1_dev_no(b) == 3);
        lemma_b1_host_users(n2, j2, b);
        assert(launched_on(c, x) && may_touch(a, x));
    }
}

} // verus!
