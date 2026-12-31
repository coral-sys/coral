//! The concrete runs, structural facts: `run_wf`, `device_trace_wf`, `invocations_args_ok` and
//! `invocations_replay` for `b1_run_with(clean)` (both values of `clean`).
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{lemma_lone_recorded, steps_lone};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use crate::deployment::*;
use crate::layout::*;
use crate::log::*;
use crate::model::*;
use crate::run::*;
use crate::run_with::*;
use crate::steps::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Records
/// Record `k` runs exactly step `k`.
pub proof fn lemma_b1_rw_in_record(clean: bool, k: int, s: StepId)
    ensures
        in_invocation(b1_run_with(clean), k, s) <==> (0 <= k < 4 && s == StepId(k as nat)),
{
    lemma_b1_run_with(clean);
    if 0 <= k < 4 {
        lemma_b1_rw_rec(clean, k as nat);
        assert(seq![StepId(k as nat)].contains(s) <==> s == StepId(k as nat)) by {
            if s == StepId(k as nat) {
                assert(seq![StepId(k as nat)][0] == s);
            }
        }
    }
}

pub proof fn lemma_b1_rw_shape_all(clean: bool)
    ensures
        forall|k: int|
            0 <= k < b1_run_with(clean).invocations.len() ==> invocation_shape_ok(
                b1_deployment(),
                #[trigger] b1_run_with(clean).invocations[k],
            ),
        forall|k: int|
            0 <= k < b1_run_with(clean).invocations.len() - 1 ==> invocation_exit(
                #[trigger] b1_run_with(clean).invocations[k],
            ) == invocation_entry(b1_run_with(clean).invocations[k + 1]),
{
    lemma_b1_run_with(clean);
    assert forall|k: int| 0 <= k < b1_run_with(clean).invocations.len() implies invocation_shape_ok(
        b1_deployment(),
        #[trigger] b1_run_with(clean).invocations[k],
    ) by {
        lemma_b1_rw_rec(clean, k as nat);
    }
    assert forall|k: int| 0 <= k < b1_run_with(clean).invocations.len() - 1 implies invocation_exit(
        #[trigger] b1_run_with(clean).invocations[k],
    ) == invocation_entry(b1_run_with(clean).invocations[k + 1]) by {
        lemma_b1_rw_rec(clean, k as nat);
        lemma_b1_rw_rec(clean, (k + 1) as nat);
        lemma_b1_sidx_next(k as nat, 0);
    }
}

/// Every step is run by exactly one record, after its parents, and a later record runs later steps.
pub proof fn lemma_b1_rw_partition(clean: bool)
    ensures
        forall|s: StepId|
            s.0 < b1_run_with(clean).step_graph.steps.len() ==> #[trigger] step_has_invocation(
                b1_run_with(clean),
                s,
            ),
        forall|k: int, k2: int, s: StepId| #[trigger]
            in_invocation(b1_run_with(clean), k, s) && #[trigger] in_invocation(
                b1_run_with(clean),
                k2,
                s,
            ) ==> k == k2,
        forall|k: int, s: StepId| #[trigger]
            in_invocation(b1_run_with(clean), k, s) ==> s.0 < b1_run_with(
                clean,
            ).step_graph.steps.len() && parents_not_later(b1_run_with(clean), k, s),
        forall|k: int, k2: int, s: StepId, s2: StepId| #[trigger]
            in_invocation(b1_run_with(clean), k, s) && #[trigger] in_invocation(
                b1_run_with(clean),
                k2,
                s2,
            ) && k < k2 ==> s.0 < s2.0,
{
    lemma_b1_run_with(clean);
    lemma_b1_step_graph_wf();
    let r = b1_run_with(clean);
    assert(b1_step_graph().steps.len() == 4);
    assert forall|s: StepId| s.0 < r.step_graph.steps.len() implies #[trigger] step_has_invocation(
        r,
        s,
    ) by {
        lemma_b1_rw_in_record(clean, s.0 as int, s);
    }
    assert forall|k: int, k2: int, s: StepId| #[trigger]
        in_invocation(r, k, s) && #[trigger] in_invocation(r, k2, s) implies k == k2 by {
        lemma_b1_rw_in_record(clean, k, s);
        lemma_b1_rw_in_record(clean, k2, s);
    }
    assert forall|k: int, k2: int, s: StepId, s2: StepId| #[trigger]
        in_invocation(r, k, s) && #[trigger] in_invocation(r, k2, s2) && k < k2 implies s.0
        < s2.0 by {
        lemma_b1_rw_in_record(clean, k, s);
        lemma_b1_rw_in_record(clean, k2, s2);
    }
    assert forall|k: int, s: StepId| #[trigger] in_invocation(r, k, s) implies s.0
        < r.step_graph.steps.len() && parents_not_later(r, k, s) by {
        lemma_b1_rw_in_record(clean, k, s);
        assert forall|e: EdgeId|
            #![trigger parent(r.step_graph, s, e)]
            match parent(r.step_graph, s, e) {
                Some(p) => forall|k2: int| #[trigger] in_invocation(r, k2, p) ==> k2 <= k,
                None => true,
            } by {
            match parent(r.step_graph, s, e) {
                Some(p) => {
                    assert forall|k2: int| #[trigger] in_invocation(r, k2, p) implies k2 <= k by {
                        lemma_b1_rw_in_record(clean, k2, p);
                    }
                },
                None => {},
            }
        }
    }
}

/// A record's names are steps of its own or earlier, so below every step of a later record.
pub proof fn lemma_b1_rw_names_below(clean: bool)
    ensures
        names_below_later(b1_run_with(clean)),
{
    reveal(names_below_later);
    lemma_b1_run_with(clean);
    let r = b1_run_with(clean);
    assert forall|k: int, k2: int, key: ItemKey, s2: StepId|
        0 <= k < k2 && #[trigger] r.invocations[k].names.contains_key(key)
            && #[trigger] in_invocation(r, k2, s2) implies r.invocations[k].names[key].0 < s2.0 by {
        lemma_b1_rw_in_record(clean, k2, s2);
        lemma_b1_rw_rec(clean, k as nat);
    }
}

pub proof fn lemma_b1_rw_names(clean: bool)
    ensures
        forall|k: int, key: ItemKey|
            0 <= k < b1_run_with(clean).invocations.len() && #[trigger] b1_run_with(
                clean,
            ).invocations[k].names.contains_key(key) ==> exists|k2: int|
                k2 <= k && #[trigger] in_invocation(
                    b1_run_with(clean),
                    k2,
                    b1_run_with(clean).invocations[k].names[key],
                ),
{
    lemma_b1_run_with(clean);
    let r = b1_run_with(clean);
    assert forall|k: int, key: ItemKey|
        0 <= k < r.invocations.len() && #[trigger] r.invocations[k].names.contains_key(
            key,
        ) implies exists|k2: int|
        k2 <= k && #[trigger] in_invocation(r, k2, r.invocations[k].names[key]) by {
        lemma_b1_rw_rec(clean, k as nat);
        let s = r.invocations[k].names[key];
        lemma_b1_rw_in_record(clean, s.0 as int, s);
        assert(in_invocation(r, s.0 as int, s));
    }
}

pub proof fn lemma_b1_rw_lens(clean: bool)
    ensures
        step_graph_wf(b1_run_with(clean).step_graph),
        b1_run_with(clean).step_graph.steps.len() == 4,
        b1_run_with(clean).invocations.len() == 4,
        fences_forward(b1_run_with(clean)),
{
    lemma_b1_run_fences(clean);
    lemma_b1_run_with(clean);
    lemma_b1_step_graph_wf();
    assert(b1_step_graph().steps.len() == 4);
}

/// `execution::run::run_wf` for the concrete runs.
pub proof fn lemma_b1_rw_run_wf(clean: bool)
    ensures
        invocations_ok(b1_deployment(), b1_run_with(clean)),
        run_wf(b1_deployment(), b1_run_with(clean)),
{
    lemma_b1_rw_no_pad(clean);
    lemma_b1_rw_replay(clean);
    lemma_b1_rw_lens(clean);
    lemma_b1_rw_partition(clean);
    lemma_b1_rw_shape_all(clean);
    lemma_b1_rw_names(clean);
    lemma_b1_rw_names_below(clean);
    assert(steps_lone(b1_run_with(clean).step_graph)) by {
        lemma_b1_run_with(clean);
        lemma_b1_lone();
    }
    lemma_lone_recorded(optimized_graph(b1_deployment()), b1_run_with(clean));
}

// ---------------------------------------------------------------- Trace
/// Trace position `n`: its record, unit and event, all in range; it is its record's event.
pub proof fn lemma_b1_rw_op(clean: bool, n: nat)
    requires
        n < 38,
    ensures
        b1_run_with(clean).trace.ops[n as int] == b1_run_trace_op(clean, n),
        b1_srec(n) < 4,
        b1_run_trace_op(clean, n).step == b1_srec(n),
        b1_run_trace_op(clean, n).plan == b1_plan_idx(b1_srec(n)),
        b1_run_trace_op(clean, n).unit < b1_n_units(b1_srec(n)),
        b1_run_trace_op(clean, n).local < b1_ev_count(b1_srec(n), b1_run_trace_op(clean, n).unit),
        b1_run_trace_op(clean, n).local < b1_unit_contract(
            b1_srec(n),
            b1_run_trace_op(clean, n).unit,
        ).events.len(),
        b1_ev_index(b1_srec(n), b1_run_trace_op(clean, n).unit, b1_run_trace_op(clean, n).local)
            == b1_st(n),
        b1_sidx(b1_srec(n), b1_st(n)) == n,
        b1_run_with(clean).invocations[b1_srec(n) as int] == b1_run_record(clean, b1_srec(n)),
        b1_run_record(clean, b1_srec(n)).units[b1_run_trace_op(
            clean,
            n,
        ).unit as int].events[b1_run_trace_op(clean, n).local as int] == b1_run_trace_op(
            clean,
            n,
        ).event,
        b1_run_trace_op(clean, n).event.m0 == b1_mem_at(clean, n),
        b1_run_trace_op(clean, n).event.m1 == b1_mem_at(clean, n + 1),
{
    lemma_b1_rw_op_key(clean, n);
    lemma_b1_rw_op_ev(clean, n);
}

/// A concrete event's memories: the image before and after its serial position.
pub proof fn lemma_b1_run_event_mem(clean: bool, k: nat, u: nat, j: nat)
    ensures
        b1_run_event(clean, k, u, j).m0 == b1_mem_at(clean, b1_sidx(k, b1_ev_index(k, u, j))),
        b1_run_event(clean, k, u, j).m1 == b1_mem_at(clean, b1_sidx(k, b1_ev_index(k, u, j)) + 1),
{
}

/// Trace position `n` is the run's op, and its event is its record's event, with the serial
/// memories.
pub proof fn lemma_b1_rw_op_ev(clean: bool, n: nat)
    requires
        n < 38,
    ensures
        b1_run_with(clean).trace.ops[n as int] == b1_run_trace_op(clean, n),
        b1_run_trace_op(clean, n).local < b1_unit_contract(
            b1_srec(n),
            b1_run_trace_op(clean, n).unit,
        ).events.len(),
        b1_run_with(clean).invocations[b1_srec(n) as int] == b1_run_record(clean, b1_srec(n)),
        b1_run_record(clean, b1_srec(n)).units[b1_run_trace_op(
            clean,
            n,
        ).unit as int].events[b1_run_trace_op(clean, n).local as int] == b1_run_trace_op(
            clean,
            n,
        ).event,
        b1_run_trace_op(clean, n).event.m0 == b1_mem_at(clean, n),
        b1_run_trace_op(clean, n).event.m1 == b1_mem_at(clean, n + 1),
{
    // Hidden: 138,600 with it, 148,188 without (dearest of four seeds).
    hide(b1_run_event);
    reveal(b1_run_trace_op);
    lemma_b1_run_with(clean);
    lemma_b1_sidx_inv(n);
    let k = b1_srec(n);
    let t = b1_st(n);
    lemma_b1_ev_at_index(k, t);
    let (u, j) = b1_ev_at(k, t);
    lemma_b1_events_len(k, u);
    assert(b1_run_record(clean, k).units[u as int] == b1_run_unit_event(clean, k, u));
    lemma_b1_run_event_mem(clean, k, u, j);
}

/// The concrete trace runs back to back, each op changing memory only at its stores.
pub proof fn lemma_b1_rw_device_trace_wf(clean: bool)
    ensures
        device_trace_wf(b1_run_with(clean).trace),
        b1_run_with(clean).trace.ops.len() > 0,
{
    lemma_b1_run_with(clean);
    let t = b1_run_with(clean).trace;
    lemma_b1_rw_op(clean, 0);
    assert forall|i: int| 0 <= i < t.ops.len() - 1 implies #[trigger] t.ops[i].event.m1 == t.ops[i
        + 1].event.m0 by {
        lemma_b1_rw_op(clean, i as nat);
        lemma_b1_rw_op(clean, (i + 1) as nat);
    }
    assert forall|i: int| 0 <= i < t.ops.len() implies same_outside(
        #[trigger] t.ops[i].event.m0,
        t.ops[i].event.m1,
        t.ops[i].event.stores,
    ) by {
        lemma_b1_rw_op(clean, i as nat);
        lemma_b1_mem_step(clean, i as nat);
        assert forall|x: Addr| #[trigger]
            t.ops[i].event.stores.contains(x) implies t.ops[i].event.m1.bytes.contains_key(x) by {
            reveal(b1_img);
        }
    }
}

pub proof fn lemma_b1_rw_ops_ok(clean: bool)
    ensures
        device_trace_ops_wf(b1_deployment(), b1_run_with(clean).trace),
{
    lemma_b1_run_with(clean);
    lemma_b1_plans_have_contracts();
    let d = b1_deployment();
    let t = b1_run_with(clean).trace;
    assert forall|i: int| 0 <= i < t.ops.len() implies op_in_plan(d, #[trigger] t.ops[i]) by {
        lemma_b1_rw_op(clean, i as nat);
        lemma_b1_unit_contract(b1_srec(i as nat), t.ops[i].unit);
    }
    assert forall|i: int, i2: int|
        0 <= i < t.ops.len() && 0 <= i2 < t.ops.len() && (#[trigger] t.ops[i]).step == (
        #[trigger] t.ops[i2]).step implies t.ops[i].plan == t.ops[i2].plan by {
        lemma_b1_rw_op(clean, i as nat);
        lemma_b1_rw_op(clean, i2 as nat);
    }
}

/// Trace position `n`'s record, unit and event only (no memories).
pub proof fn lemma_b1_rw_op_key(clean: bool, n: nat)
    requires
        n < 38,
    ensures
        b1_srec(n) < 4,
        b1_run_trace_op(clean, n).step == b1_srec(n),
        b1_run_trace_op(clean, n).plan == b1_plan_idx(b1_srec(n)),
        b1_run_trace_op(clean, n).unit < b1_n_units(b1_srec(n)),
        b1_run_trace_op(clean, n).local < b1_ev_count(b1_srec(n), b1_run_trace_op(clean, n).unit),
        b1_ev_index(b1_srec(n), b1_run_trace_op(clean, n).unit, b1_run_trace_op(clean, n).local)
            == b1_st(n),
        b1_sidx(b1_srec(n), b1_st(n)) == n,
{
    reveal(b1_run_trace_op);
    lemma_b1_sidx_inv(n);
    lemma_b1_ev_at_index(b1_srec(n), b1_st(n));
}

/// The op's place in the trace is its event's.
pub open spec fn b1_op_placed(o: DeviceOp, n: nat) -> bool {
    &&& o.step < 4 && o.plan == b1_plan_idx(o.step) && o.unit < b1_n_units(o.step) && o.local
        < b1_ev_count(o.step, o.unit)
    &&& b1_sidx(o.step, b1_ev_index(o.step, o.unit, o.local)) == n
}

/// Two placed ops, the first of an earlier event, stand in that order.
proof fn lemma_b1_placed_in_order(a: DeviceOp, b: DeviceOp, i: nat, i2: nat)
    requires
        b1_op_placed(a, i),
        b1_op_placed(b, i2),
        ref_lt(op_ref(a), op_ref(b)),
    ensures
        i < i2,
{
    reveal(b1_sidx);
}

/// An edge inside one record goes from an earlier event to a later one.
proof fn lemma_b1_plan_edge(a: DeviceOp, b: DeviceOp, i: nat, i2: nat)
    requires
        b1_op_placed(a, i),
        b1_op_placed(b, i2),
        a.step == b.step,
        (a.unit == b.unit && b1_unit_contract(a.step, a.unit).events[b.local as int].preds.contains(
            EventId(a.local),
        )) || b1_deployment().plans[a.plan as int].sync.contains((a.unit, b.unit)),
    ensures
        ref_lt(op_ref(a), op_ref(b)),
{
    if b1_deployment().plans[a.plan as int].sync.contains((a.unit, b.unit)) {
        lemma_b1_sync_forward(a.step, a.unit, b.unit);
    } else {
        lemma_b1_preds(a.step, b.unit, b.local, a.local);
    }
}

/// One happens-before edge of the concrete trace runs forward (its trace is the submission order).
pub proof fn lemma_b1_rw_hb_pair(clean: bool, i: nat, i2: nat)
    requires
        i < 38,
        i2 < 38,
        hb_edge(
            b1_deployment(),
            run_fences(b1_run_with(clean)),
            b1_run_trace_op(clean, i),
            b1_run_trace_op(clean, i2),
        ),
    ensures
        i < i2,
{
    lemma_b1_run_fences(clean);
    lemma_b1_rw_op_key(clean, i);
    lemma_b1_rw_op_key(clean, i2);
    let (a, b) = (b1_run_trace_op(clean, i), b1_run_trace_op(clean, i2));
    if !run_fences(b1_run_with(clean)).contains((op_ref(a), op_ref(b))) {
        lemma_b1_plan_edge(a, b, i, i2);
    }
    lemma_b1_placed_in_order(a, b, i, i2);
}

/// The serial position of event `j` of unit `u` of record `k`.
pub open spec fn b1_six(k: int, u: int, j: int) -> int {
    b1_sidx(k as nat, b1_ev_index(k as nat, u as nat, j as nat)) as int
}

pub proof fn lemma_b1_rw_cover_one(clean: bool, k: nat, u: nat, j: nat)
    requires
        k < 4,
        u < b1_n_units(k),
        j < b1_ev_count(k, u),
    ensures
        0 <= b1_six(k as int, u as int, j as int) < b1_run_with(clean).trace.ops.len(),
        b1_run_with(clean).trace.ops[b1_six(k as int, u as int, j as int)].step == k,
        b1_run_with(clean).trace.ops[b1_six(k as int, u as int, j as int)].unit == u,
        b1_run_with(clean).trace.ops[b1_six(k as int, u as int, j as int)].local == j,
{
    lemma_b1_run_with(clean);
    lemma_b1_ev_index_at(k, u, j);
    let t = b1_ev_index(k, u, j);
    lemma_b1_sidx(k, t);
    let n = b1_sidx(k, t);
    lemma_b1_rw_op(clean, n);
}

// ---------------------------------------------------------------- Arguments and replay
pub proof fn lemma_b1_rw_invocation_args_ok(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        invocation_args_ok(b1_deployment(), b1_run_with(clean).invocations[k as int]),
{
    lemma_b1_run_with(clean);
    let st = b1_run_with(clean).invocations[k as int];
    assert(st == b1_run_record(clean, k));
    lemma_b1_args_ok(k);
    lemma_b1_writes_apart(k);
    assert forall|u: int| 0 <= u < st.units.len() implies (#[trigger] st.units[u]).events.len()
        == contract_of(b1_deployment(), st.plan, u).events.len() by {
        assert(st.units[u] == b1_run_unit_event(clean, k, u as nat));
        lemma_b1_events_len(k, u as nat);
    }
}

/// `execution::run::invocations_args_ok` for the concrete runs.
pub proof fn lemma_b1_rw_invocations_args_ok(clean: bool)
    ensures
        invocations_args_ok(b1_deployment(), b1_run_with(clean)),
{
    lemma_b1_run_with(clean);
    assert forall|k: int| 0 <= k < b1_run_with(clean).invocations.len() implies invocation_args_ok(
        b1_deployment(),
        #[trigger] b1_run_with(clean).invocations[k],
    ) by {
        lemma_b1_rw_invocation_args_ok(clean, k as nat);
    }
    lemma_b1_addresses_apart(clean);
    lemma_b1_buffers_given(clean);
}

/// Each device's buffers take their addresses from its own range, so no address number names a byte
/// of two devices.
proof fn lemma_b1_addresses_apart(clean: bool)
    ensures
        addresses_apart(b1_deployment(), b1_run_with(clean)),
{
    reveal(addresses_apart);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_rw_fields(clean);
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
        lemma_b1_device_range(clean, k as nat, b, x);
        lemma_b1_device_range(clean, k2 as nat, b2, y);
    }
}

/// A byte of a buffer lies in its device's address range.
proof fn lemma_b1_device_range(clean: bool, k: nat, b: BufferId, x: Addr)
    requires
        k < 4,
        buffer_bytes(
            b1_run_with(clean).invocations[k as int].args,
            b1_deployment().plans[b1_run_with(clean).invocations[k as int].plan as int].frame,
            b,
        ).contains(x),
    ensures
        x.offset / 131072 == x.device.0,
{
    lemma_b1_run_with(clean);
    assert(b1_run_with(clean).invocations[k as int] == b1_run_record(clean, k));
    lemma_b1_frame_of(b1_plan_idx(k));
    if b.0 < b1_nbuf() {
        lemma_b1_frame_buffer(k, b);
        assert(b1_region(b, k).contains(x));
        assert(b1_kind(b) <= 17 && b1_slot(b, k) < 4);
    } else {
        reveal(b1_args);
        assert(!b1_args(k).base.contains_key(b));
    }
}

/// Every buffer starts at a multiple of 256, in its device's range.
proof fn lemma_b1_base_given(b: BufferId, k: nat)
    requires
        b.0 < b1_nbuf(),
        k < 4,
    ensures
        b1_base(b, k).offset % 256 == 0,
        131072 * b1_base(b, k).device.0 <= b1_base(b, k).offset,
        b1_base(b, k).offset + 256 <= 131072 * b1_base(b, k).device.0 + 131072,
{
    assert(b1_kind(b) <= 17 && b1_slot(b, k) < 4);
}

/// Step `k`'s buffers are aligned.
proof fn lemma_b1_step_aligned(k: nat)
    requires
        k < 4,
    ensures
        bases_aligned(b1_args(k), b1_frame(), b1_devices()),
{
    reveal(bases_aligned);
    lemma_b1_args(k);
    assert forall|b: BufferId|
        #![trigger b1_args(k).base[b]]
        b1_frame().buffers.contains_key(b) implies b1_args(k).base[b].offset % 256 == 0 by {
        assert(b1_args(k).base.contains_key(b));
        lemma_b1_base_given(b, k);
    }
}

/// A GPU buffer of step `k` lies in its GPU's one allocation.
proof fn lemma_b1_step_given(r: Run, k: nat, b: BufferId)
    requires
        r.given == b1_given(),
        k < 4,
        b.0 < b1_nbuf(),
        !is_host(b1_devices(), b1_base(b, k).device),
    ensures
        in_one_allocation(
            r,
            b1_base(b, k).device,
            b1_base(b, k).offset,
            b1_base(b, k).offset + 256,
        ),
{
    reveal(in_one_allocation);
    lemma_b1_base_given(b, k);
    let dev = b1_base(b, k).device;
    assert(dev.0 < 2);
    assert(r.given[dev.0 as int].0 == dev);
}

/// Record `k` runs with step `k`'s arguments, in the miniature's frame and on its devices, in the
/// memory the miniature was given.
proof fn lemma_b1_record_place(clean: bool, k: int)
    requires
        0 <= k < 4,
    ensures
        b1_run_with(clean).invocations.len() == 4,
        b1_run_with(clean).invocations[k].args == b1_args(k as nat),
        b1_deployment().plans[b1_run_with(clean).invocations[k].plan as int].frame == b1_frame(),
        b1_deployment().devices == b1_devices(),
        b1_run_with(clean).given == b1_given(),
{
    lemma_b1_rw_fields(clean);
    lemma_b1_rw_step(clean, k);
    lemma_b1_frame_of(b1_plan_idx(k as nat));
    lemma_b1_deployment();
    reveal(b1_run_with);
}

/// One GPU buffer of one record lies in the memory the run was given.
proof fn lemma_b1_record_given(clean: bool, k: int, b: BufferId)
    requires
        0 <= k < 4,
        is_placed_device_buffer(b1_deployment(), b1_run_with(clean), k, b),
    ensures
        ({
            let r = b1_run_with(clean);
            let args = r.invocations[k].args;
            let (a, e) = buffer_span(
                args,
                b1_deployment().plans[r.invocations[k].plan as int].frame,
                b1_deployment().plans[r.invocations[k].plan as int].frame.buffers[b],
            )->Some_0;
            in_one_allocation(
                r,
                args.base[b].device,
                args.base[b].offset,
                args.base[b].offset + (e - a),
            )
        }),
{
    lemma_b1_record_place(clean, k);
    assert(b.0 < b1_nbuf());
    lemma_b1_args(k as nat);
    lemma_b1_frame_buffer(k as nat, b);
    lemma_b1_step_given(b1_run_with(clean), k as nat, b);
}

/// **Every GPU buffer lies in the memory the run was given, 256-byte aligned**
/// (`buffers_aligned_in_allocations`).
pub proof fn lemma_b1_buffers_given(clean: bool)
    ensures
        buffers_aligned_in_allocations(b1_deployment(), b1_run_with(clean)),
{
    reveal(buffers_aligned_in_allocations);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_record_place(clean, 0);
    assert forall|k: int| 0 <= k < r.invocations.len() implies bases_aligned(
        #[trigger] r.invocations[k].args,
        d.plans[r.invocations[k].plan as int].frame,
        d.devices,
    ) by {
        lemma_b1_record_place(clean, k);
        lemma_b1_step_aligned(k as nat);
    }
    assert forall|k: int, b: BufferId|
        0 <= k < r.invocations.len() && #[trigger] is_placed_device_buffer(d, r, k, b) implies {
        let f = d.plans[r.invocations[k].plan as int].frame;
        let args = r.invocations[k].args;
        let (a, e) = buffer_span(args, f, f.buffers[b])->Some_0;
        in_one_allocation(
            r,
            args.base[b].device,
            args.base[b].offset,
            args.base[b].offset + (e - a),
        )
    } by {
        lemma_b1_record_given(clean, k, b);
    }
}

/// Applying an op's stores to its start memory gives its end memory (they agree outside the stores,
/// and every byte is initialized).
pub proof fn lemma_b1_rw_apply(clean: bool, n: nat)
    requires
        n < 38,
    ensures
        apply(b1_mem_at(clean, n), b1_run_trace_op(clean, n).event) == b1_mem_at(clean, n + 1),
{
    lemma_b1_rw_op(clean, n);
    lemma_b1_mem_step(clean, n);
    let m0 = b1_mem_at(clean, n);
    let m1 = b1_mem_at(clean, n + 1);
    let ev = b1_run_trace_op(clean, n).event;
    let a = apply(m0, ev);
    assert forall|x: Addr| #[trigger] a.bytes.contains_key(x) <==> m1.bytes.contains_key(x) by {
        lemma_b1_img(clean, n >= 17, n >= 34, x);
        lemma_b1_img(clean, n + 1 >= 17, n + 1 >= 34, x);
    }
    assert forall|x: Addr| #[trigger] a.bytes.contains_key(x) implies a.bytes[x] == m1.bytes[x] by {
        lemma_b1_img(clean, n >= 17, n >= 34, x);
        lemma_b1_img(clean, n + 1 >= 17, n + 1 >= 34, x);
        if !ev.stores.contains(x) {
            assert(ev.stores.complement().contains(x));
        }
    }
    assert(a.bytes =~= m1.bytes);
}

/// `execution::run::invocations_replay` for the concrete runs.
pub proof fn lemma_b1_rw_replay(clean: bool)
    ensures
        invocations_replay(b1_deployment(), b1_run_with(clean)),
{
    reveal(b1_sidx);
    lemma_b1_run_with(clean);
    lemma_b1_rw_rec(clean, 0);
    let r = b1_run_with(clean);
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step < r.invocations.len()
            && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
            && r.trace.ops[i].local
            < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len() implies {
        let e =
            r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events[r.trace.ops[i].local as int];
        &&& e.loads == r.trace.ops[i].event.loads
        &&& e.stores == r.trace.ops[i].event.stores
        &&& e.m1 == apply(e.m0, r.trace.ops[i].event)
    } by {
        lemma_b1_rw_op(clean, i as nat);
        lemma_b1_rw_apply(clean, i as nat);
    }
}

// ---------------------------------------------------------------- No padding
/// The miniature's optimized graph has no history, so no step of the run's step graph is a padding
/// step and the step graph's padding clauses hold.
pub proof fn lemma_b1_rw_no_pad(clean: bool)
    ensures
        step_graph_pads_ok(optimized_graph(b1_deployment()), b1_run_with(clean).step_graph),
        forall|s: StepId|
            !#[trigger] is_pad(optimized_graph(b1_deployment()), b1_run_with(clean).step_graph, s),
{
    lemma_b1_run_with(clean);
    lemma_b1_deployment();
    reveal(b1_reference_graph);
    let g = optimized_graph(b1_deployment());
    assert(g.padding == no_padding());
    assert forall|s: StepId| !#[trigger] is_pad(g, b1_run_with(clean).step_graph, s) by {}
    assert forall|s: StepId, e: EdgeId|
        #![trigger parent(b1_run_with(clean).step_graph, s, e)]
        s.0 < b1_run_with(clean).step_graph.steps.len() implies step_pads_ok(
        g,
        b1_run_with(clean).step_graph,
        s,
        e,
    ) by {
        assert(!g.padding.padded.contains_key(e));
    }
}

// ---------------------------------------------------------------- Writes apart
/// Two different buffers share no byte at any record's arguments: each in-frame buffer is its own
/// allocation (the frame's alloc-disjointness clause), and a buffer outside the frame has no base,
/// so no bytes.
pub proof fn lemma_b1_writes_apart(k: nat)
    requires
        k < 4,
    ensures
        writes_apart(b1_deployment(), b1_plan_idx(k), b1_args(k)),
{
    reveal(writes_apart);
    reveal(b1_args);
    lemma_b1_args_ok(k);
    lemma_b1_frame_of(b1_plan_idx(k));
    lemma_b1_args(k);
    let d = b1_deployment();
    let q = b1_plan_idx(k);
    let args = b1_args(k);
    let f = b1_frame();
    assert forall|u: int, x: BufferId, y: BufferId|
        #![trigger events_write(contract_of(d, q, u), x), unit_touches(contract_of(d, q, u), y)]
        0 <= u < d.plans[q as int].units.len() && x != y && events_write(contract_of(d, q, u), x)
            && unit_touches(contract_of(d, q, u), y) implies buffer_bytes(args, f, x).disjoint(
        buffer_bytes(args, f, y),
    ) by {
        if x.0 < b1_nbuf() && y.0 < b1_nbuf() {
            assert(f.buffers.contains_key(x) && f.buffers.contains_key(y));
            assert(f.buffers[x].alloc != f.buffers[y].alloc);
        } else if x.0 >= b1_nbuf() {
            assert(!args.base.contains_key(x));
            assert(buffer_bytes(args, f, x) == ISet::<Addr>::empty());
        } else {
            assert(!args.base.contains_key(y));
            assert(buffer_bytes(args, f, y) == ISet::<Addr>::empty());
        }
    }
}

} // verus!
