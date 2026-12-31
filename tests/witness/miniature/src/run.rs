//! The runs: the order of the two-GPU run's records and events, and each step's arguments.
//!
//! This file holds the shape both concrete runs share (`run_with.rs` builds them with real
//! memories): the plan of each record, the event numbering, that dependencies point forward in that
//! order, and that the arguments fit the frame.
//!
//! Records. One record per step: record `k` runs step `k` alone (its `steps` is `[k]`), plan 0
//! (load) for step 0, plan 1 (prefill) for step 1, plan 2 (decode) for steps 2 and 3, with
//! `b1_args(k)` and `b1_names(k)`.
//!
//! Events in submission order. Record `k`'s events are numbered `t = 0, 1, ...`: unit by unit, and
//! the attention chain (decode unit 6) has two events and every other unit one, so a decode record
//! has 17 (`b1_ev_at`, inverse `b1_ev_index`).
//!
//! Trace. Ops in submission order, record after record: record 0's one event, record 1's three,
//! record 2's 17, record 3's 17. The host waits for each op before it submits the next, so the log
//! orders any two of them (`log`).
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::run::*;
use crate::chains::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::deployment::*;
use crate::layout::*;
use crate::model::*;
use crate::plans::*;
use crate::steps::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

/// The plan record `k` runs: load, prefill, decode, decode.
pub open spec fn b1_plan_idx(k: nat) -> nat {
    if k == 0 {
        0
    } else if k == 1 {
        1
    } else {
        2
    }
}

pub open spec fn b1_n_units(k: nat) -> nat {
    if k == 0 {
        1
    } else if k == 1 {
        3
    } else {
        16
    }
}

/// The events of unit `u` of record `k`: two for the decode attention chain, one otherwise.
pub open spec fn b1_ev_count(k: nat, u: nat) -> nat {
    if k >= 2 && u == 6 {
        2
    } else {
        1
    }
}

/// The number of events of record `k`.
pub open spec fn b1_n_events(k: nat) -> nat {
    if k == 0 {
        1
    } else if k == 1 {
        3
    } else {
        17
    }
}

/// Event `t` of record `k`, as (unit, local event).
pub open spec fn b1_ev_at(k: nat, t: nat) -> (nat, nat) {
    if k <= 1 || t <= 6 {
        (t, 0)
    } else if t == 7 {
        (6, 1)
    } else {
        ((t - 1) as nat, 0)
    }
}

/// The submission index of (unit, local event) in record `k`.
pub open spec fn b1_ev_index(k: nat, u: nat, j: nat) -> nat {
    if k <= 1 || u < 6 {
        u
    } else if u == 6 {
        6 + j
    } else {
        u + 1
    }
}

pub open spec fn b1_n_device_trace() -> nat {
    38
}

pub proof fn lemma_b1_ev_at_index(k: nat, t: nat)
    requires
        k < 4,
        t < b1_n_events(k),
    ensures
        b1_ev_at(k, t).0 < b1_n_units(k),
        b1_ev_at(k, t).1 < b1_ev_count(k, b1_ev_at(k, t).0),
        b1_ev_index(k, b1_ev_at(k, t).0, b1_ev_at(k, t).1) == t,
{
}

pub proof fn lemma_b1_ev_index_at(k: nat, u: nat, j: nat)
    requires
        k < 4,
        u < b1_n_units(k),
        j < b1_ev_count(k, u),
    ensures
        b1_ev_index(k, u, j) < b1_n_events(k),
        b1_ev_at(k, b1_ev_index(k, u, j)) == (u, j),
{
}

// ---------------------------------------------------------------- Contracts per unit
/// The contract unit `u` of record `k` meets.
pub open spec fn b1_unit_contract(k: nat, u: nat) -> KernelContract {
    contract_of(b1_deployment(), b1_plan_idx(k), u as int)
}

/// The contract of each unit, by plan.
pub proof fn lemma_b1_unit_contract(k: nat, u: nat)
    requires
        k < 4,
        u < b1_n_units(k),
    ensures
        b1_unit_contract(k, u) == b1_contract_of(
            if k == 0 {
                0
            } else if k == 1 {
                b1_prefill_contract(u).0
            } else {
                b1_decode_contract(u).0
            },
        ),
        b1_deployment().plans.len() == 3,
        b1_deployment().plans[b1_plan_idx(k) as int].units.len() == b1_n_units(k),
{
    lemma_b1_deployment();
    let d = b1_deployment();
    assert(d.plans[0] == b1_plan_load() && d.plans[1] == b1_plan_prefill() && d.plans[2]
        == b1_plan_decode());
    if k == 0 {
        assert(plan_unit(d, 0, u as int).contract == ContractId(0));
    } else if k == 1 {
        assert(plan_unit(d, 1, u as int).contract == b1_prefill_contract(u));
    } else {
        assert(plan_unit(d, 2, u as int).contract == b1_decode_contract(u));
    }
}

/// How many events each unit's contract has.
pub proof fn lemma_b1_events_len(k: nat, u: nat)
    requires
        k < 4,
        u < b1_n_units(k),
    ensures
        b1_unit_contract(k, u).events.len() == b1_ev_count(k, u),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    lemma_b1_unit_contract(k, u);
    let n = if k == 0 {
        0
    } else if k == 1 {
        b1_prefill_contract(u).0
    } else {
        b1_decode_contract(u).0
    };
    if n == 0 {
        lemma_b1_k_table();
    } else if n == 1 {
        lemma_b1_k_norm(0);
    } else if n == 2 {
        lemma_b1_k_norm(1);
    } else if n == 3 {
        lemma_b1_k_kv();
    } else if n == 4 {
        lemma_b1_k_q();
    } else if n == 5 {
        lemma_b1_k_copy_q();
    } else if n == 6 {
        lemma_b1_k_attn();
    } else if n == 7 {
        lemma_b1_k_fused();
    } else if n == 8 {
        lemma_b1_k_copy_act();
    } else if n == 9 {
        lemma_b1_k_mlp_part(0);
    } else if n == 10 {
        lemma_b1_k_mlp_part(1);
    } else if n == 11 {
        lemma_b1_k_allreduce();
    } else if n == 12 {
        lemma_b1_k_logits();
    } else if n == 13 {
        lemma_b1_k_next();
    } else if n == 15 {
        lemma_b1_k_readback();
    } else if n == 16 {
        lemma_b1_k_host_read();
    } else {
        lemma_b1_k_pt();
    }
}

// ---------------------------------------------------------------- Happens-before runs forward in
// the trace
/// Only the attention chain's combine event has a predecessor (its first launch).
pub proof fn lemma_b1_preds(k: nat, u: nat, j: nat, x: nat)
    requires
        k < 4,
        u < b1_n_units(k),
        j < b1_ev_count(k, u),
        b1_unit_contract(k, u).events[j as int].preds.contains(EventId(x)),
    ensures
        k >= 2 && u == 6 && j == 1 && x == 0,
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    lemma_b1_unit_contract(k, u);
    let n = if k == 0 {
        0
    } else if k == 1 {
        b1_prefill_contract(u).0
    } else {
        b1_decode_contract(u).0
    };
    if n == 0 {
        lemma_b1_k_table();
    } else if n == 1 {
        lemma_b1_k_norm(0);
    } else if n == 2 {
        lemma_b1_k_norm(1);
    } else if n == 3 {
        lemma_b1_k_kv();
    } else if n == 4 {
        lemma_b1_k_q();
    } else if n == 5 {
        lemma_b1_k_copy_q();
    } else if n == 6 {
        lemma_b1_k_attn();
        if j == 0 {
            assert(b1_unit_contract(k, u).events[0].preds == Seq::<EventId>::empty());
        } else {
            assert(b1_unit_contract(k, u).events[1].preds == seq![EventId(0)]);
        }
    } else if n == 7 {
        lemma_b1_k_fused();
    } else if n == 8 {
        lemma_b1_k_copy_act();
    } else if n == 9 {
        lemma_b1_k_mlp_part(0);
    } else if n == 10 {
        lemma_b1_k_mlp_part(1);
    } else if n == 11 {
        lemma_b1_k_allreduce();
    } else if n == 12 {
        lemma_b1_k_logits();
    } else if n == 13 {
        lemma_b1_k_next();
    } else if n == 15 {
        lemma_b1_k_readback();
    } else if n == 16 {
        lemma_b1_k_host_read();
    } else {
        lemma_b1_k_pt();
    }
}

/// A plan's sync edges point forward in unit order.
pub proof fn lemma_b1_sync_forward(k: nat, u: nat, v: nat)
    requires
        k < 4,
        b1_deployment().plans[b1_plan_idx(k) as int].sync.contains((u, v)),
    ensures
        u < v,
{
    lemma_b1_deployment();
    lemma_b1_decode_sync_closed();
    let d = b1_deployment();
    assert(d.plans[0] == b1_plan_load() && d.plans[1] == b1_plan_prefill() && d.plans[2]
        == b1_plan_decode());
}

// ---------------------------------------------------------------- Arguments fit the frame
/// Every plan's frame is `b1_frame()`.
pub proof fn lemma_b1_frame_of(q: nat)
    requires
        q < 3,
    ensures
        b1_deployment().plans.len() == 3,
        b1_deployment().plans[q as int].frame == b1_frame(),
{
    lemma_b1_deployment();
    let d = b1_deployment();
    assert(d.plans[0] == b1_plan_load() && d.plans[1] == b1_plan_prefill() && d.plans[2]
        == b1_plan_decode());
}

/// One buffer's frame entry under step `k`'s arguments: its allocation, tile run, base device and
/// span.
pub proof fn lemma_b1_frame_buffer(k: nat, b: BufferId)
    requires
        k < 4,
        b.0 < b1_nbuf(),
    ensures
        b1_frame().buffers.contains_key(b),
        b1_frame().buffers[b].alloc == AllocId(b.0),
        b1_frame().allocs.contains_key(AllocId(b.0)),
        b1_frame().buffers[b].first + b1_frame().buffers[b].count <= b1_frame().allocs[AllocId(
            b.0,
        )].tiles.len(),
        b1_args(k).base.contains_key(b),
        b1_args(k).base[b].device == b1_frame().allocs[AllocId(b.0)].device,
        buffer_span(b1_args(k), b1_frame(), b1_frame().buffers[b]) == Some((0int, 256int)),
        buffer_bytes(b1_args(k), b1_frame(), b) == b1_region(b, k),
{
    lemma_b1_args(k);
    let f = b1_frame();
    assert(BufferId(b.0) == b);
    assert(b1_args(k).base.contains_key(b));
    assert(b1_args(k).base[b] == b1_base(b, k));
    assert(f.allocs[AllocId(b.0)].device == b1_buffer(b).device);
    let tiles = f.allocs[AllocId(b.0)].tiles;
    assert(tiles == seq![lin(b1_stripe() as int, Seq::<(int, Var)>::empty())]);
    assert(tiles[0] == lin(256, Seq::<(int, Var)>::empty()));
    assert(eval_linear(b1_args(k), Seq::<int>::empty(), tiles[0]) == Some(256int));
    assert(tile_offset(b1_args(k), tiles, 0) == Some(0int));
    assert(tile_offset(b1_args(k), tiles, 1) == Some(256int));
}

/// Step `k`'s arguments fit its plan's frame (`execution::plan_verifier::args_ok`).
pub proof fn lemma_b1_args_ok(k: nat)
    requires
        k < 4,
    ensures
        args_ok(b1_deployment(), b1_plan_idx(k), b1_args(k)),
{
    let q = b1_plan_idx(k);
    lemma_b1_frame_of(q);
    lemma_b1_args(k);
    let f = b1_frame();
    let args = b1_args(k);
    assert forall|p: ParamId| #[trigger] f.params.contains_key(p) implies args.ints.contains_key(p)
        && f.params[p].lo <= args.ints[p] <= f.params[p].hi by {}
    assert forall|b: BufferId| #[trigger] f.buffers.contains_key(b) implies {
        &&& f.allocs.contains_key(f.buffers[b].alloc)
        &&& f.buffers[b].first + f.buffers[b].count <= f.allocs[f.buffers[b].alloc].tiles.len()
        &&& args.base.contains_key(b)
        &&& args.base[b].device == f.allocs[f.buffers[b].alloc].device
        &&& buffer_span(args, f, f.buffers[b]) is Some
    } by {
        lemma_b1_frame_buffer(k, b);
    }
    assert forall|b1: BufferId, b2: BufferId| #[trigger]
        f.buffers.contains_key(b1) && #[trigger] f.buffers.contains_key(b2) && f.buffers[b1].alloc
            == f.buffers[b2].alloc implies args.base[b1].offset - buffer_span(
        args,
        f,
        f.buffers[b1],
    ).unwrap().0 == args.base[b2].offset - buffer_span(args, f, f.buffers[b2]).unwrap().0 by {
        lemma_b1_frame_buffer(k, b1);
        lemma_b1_frame_buffer(k, b2);
        assert(b1.0 == b2.0);
    }
    assert forall|b1: BufferId, b2: BufferId| #[trigger]
        f.buffers.contains_key(b1) && #[trigger] f.buffers.contains_key(b2) && f.buffers[b1].alloc
            != f.buffers[b2].alloc implies buffer_bytes(args, f, b1).disjoint(
        buffer_bytes(args, f, b2),
    ) by {
        lemma_b1_frame_buffer(k, b1);
        lemma_b1_frame_buffer(k, b2);
        lemma_b1_stripes_disjoint(b1, k, b2, k);
    }
}

} // verus!
