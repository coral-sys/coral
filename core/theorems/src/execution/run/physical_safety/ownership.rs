//! **What the ownership proof is stated over: the engine's order, the facts of the ops below an op,
//! and the integer carry.**
//!
//! `unordered_invocations_disjoint` speaks of real stores, and an op stores inside its contract
//! only when its `int_pre` held, so both are proved by one induction over the ops, each on its own
//! past (`past_induction`); `own_live` calls it. Here stand the words it and its givers use:
//! - `apart_ctx`, the engine's order (`parts_ordered`, `host_buffers_ordered`, `copy_peers_host`),
//!   and `contracts_apart` from it (`lemma_pair_shares`);
//! - `entry_facts_hold_below`, the ops below `n` met their `int_pre`; `host_built_given`, the
//!   engine's duty for its own ops up to such an `n`;
//! - `int_carry_next`, each integer entry fact of an invocation is an exit fact of the invocation
//!   before, from the plan check `entry_facts_at_exits` and the engine's `neighbour_args_agree`
//!   (`lemma_carry_next_from_plans`).
//!
//! `verify_plan` checks the static facts (`host_static`: `copy_peers_host`,
//! `host_bytes_in_buffers`, `no_host_word_facts`, `entry_facts_read_words`, `int_facts_defined`).
//! Copies between two GPUs are refused (`copy_peers_host`): `parts_ordered` orders the ops that
//! have a launch on one GPU, and says nothing of an op that only a copy's peer puts there.
#![allow(unused_imports)]
use coral_spec::execution::run::physical_safety::ownership::*;
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::host_static::*;
use coral_spec::execution::run::past_run::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;
use super::holds::*;
use coral_spec::execution::run::physical_safety::holds::*;
use super::int_pre_step::*;

verus! {

/// What `contracts_apart` reads: the engine's order, the plan verifier's static facts, the
/// invocations' arguments, and that every op names an event of its invocation. No fact about the
/// trace's memory, `device_trace_wf`, `device_trace_ok` or any device assumption about bytes. The
/// order it holds comes from the assumptions about what ran: `device_trace_logged`,
/// `device_respects_waits`, `completion_reports_truthful`, the launch half of
/// `device_ran_logged_calls`, and the order and "each host part is logged" of `host_thread_logged`.
/// None of these asks that no two calls race; the assumptions about bytes do
/// (`unordered_ops_apart_before`), `device_safe` and `host_memory_truthful` among them. So there is
/// no circle.
#[verifier::opaque]
pub open spec fn apart_ctx(d: Deployment, r: Run) -> bool {
    &&& parts_ordered(d, r)
    &&& joints_in_line(d, r)
    &&& host_buffers_ordered(d, r)
    &&& copy_peers_host(d)
    &&& host_bytes_in_buffers(d)
    &&& events_touch_own_devices(d)
    &&& invocations_args_ok(d, r)
    &&& ops_name_events(r)
    &&& forall|i: int| 0 <= i < r.trace.ops.len() ==> op_in_plan(d, #[trigger] r.trace.ops[i])
}

/// What one op's contract bytes read of `apart_ctx`: its invocation's arguments fit its plan's
/// frame, and its event is in the plan.
proof fn lemma_apart_op(d: Deployment, r: Run, i: int)
    requires
        apart_ctx(d, r),
        0 <= i < r.trace.ops.len(),
    ensures
        args_ok(d, r.trace.ops[i].plan, r.invocations[r.trace.ops[i].step as int].args),
        r.trace.ops[i].step < r.invocations.len(),
        r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan,
        r.trace.ops[i].plan < d.plans.len(),
        plan_event(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int, r.trace.ops[i].local as int),
{
    reveal(apart_ctx);
    reveal(ops_name_events);
    let o = r.trace.ops[i];
    let k = o.step as int;
    assert(op_in_plan(d, r.trace.ops[i]));
    assert(o.step < r.invocations.len() && o.plan == r.invocations[k].plan);
    assert(invocation_args_ok(d, r.invocations[k]));
}

/// One op below `n` met its integer precondition at its start memory, from
/// `entry_facts_hold_below`, with `op_entry_facts_hold` written out.
pub proof fn lemma_entry_facts_hold_at(d: Deployment, r: Run, n: int, i: int)
    requires
        entry_facts_hold_below(d, r, n),
        0 <= i < n,
    ensures
        ints_hold(
            contract_of(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int].int_pre,
            r.trace.ops[i].event.m0,
            r.invocations[r.trace.ops[i].step as int].args,
        ),
{
    reveal(entry_facts_hold_below);
    assert(op_entry_facts_hold(d, r, i));
}

/// `entry_facts_hold_below` at `n` gives it at every `n2 <= n`.
pub proof fn lemma_entry_facts_hold_below_smaller(d: Deployment, r: Run, n: int, n2: int)
    requires
        entry_facts_hold_below(d, r, n),
        n2 <= n,
    ensures
        entry_facts_hold_below(d, r, n2),
{
    reveal(entry_facts_hold_below);
    assert forall|i: int| 0 <= i < n2 implies #[trigger] op_entry_facts_hold(d, r, i) by {
        assert(op_entry_facts_hold(d, r, i));
    }
}

/// **The engine's duty for its own ops**, in the form of the device assumption `device_safe`, for
/// the ops that assumption leaves out: a part of an op the engine built that had ended before op
/// `n` started stayed in its contract on the op's own past, once every op below `n` met its entry
/// facts on its own past and no two that had started before `n` race. The two are exact complements
/// (`op_engine_built`).
#[verifier::opaque]
pub open spec fn host_built_given(d: Deployment, r: Run) -> bool {
    let p = past_run(d, r);
    forall|i: int, dev: DeviceId, n: int| #[trigger]
        part_before(d, r, i, dev, n) && op_engine_built(d, r.trace.ops[i])
            && entry_facts_hold_below(d, p, n) && unordered_ops_apart_before(d, p, n)
            ==> op_event_ok(d, #[trigger] part_run(d, p, i, dev), i)
}

/// **Integer facts come from the invocation just before** (it implies `int_carry_ok`:
/// `lemma_carry_next`): every integer entry fact of invocation `k` is carried from an exit fact of
/// invocation `k - 1`. A fact no plan touches is passed on by each plan at its exit; a parameter
/// fact needs no carry (`IntFactSource::Args`). With it no invocation lies between a fact's source
/// and its consumer, so `protected`, which speaks of invocation memory, is never needed.
#[verifier::opaque]
pub open spec fn int_carry_next(d: Deployment, r: Run) -> bool {
    forall|k: int, x: int|
        0 < k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && !((#[trigger] entry_of(
            d,
            r,
            k,
        )[x]) is Stores) ==> exists|y: int|
            0 <= y < exit_of(d, r, k - 1).len() && #[trigger] carried(d, r, k - 1, y, k, x)
}

/// **Neighbouring invocations agree on what an integer entry fact mentions** (the engine's: the
/// parameters and buffers a carried integer fact reads are the same in invocation `k - 1` and
/// invocation `k`; a parameter that changes from step to step belongs in an `IntFactSource::Args`
/// fact instead).
#[verifier::opaque]
pub open spec fn neighbour_args_agree(d: Deployment, r: Run) -> bool {
    forall|k: int, x: int|
        0 < k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && !((#[trigger] entry_of(
            d,
            r,
            k,
        )[x]) is Stores) ==> args_agree_for(
            entry_of(d, r, k)[x],
            r.invocations[k - 1].args,
            r.invocations[k].args,
        )
}

/// The plan check and the engine's equal arguments give `int_carry_next`: no invocation lies
/// between `k - 1` and `k`, so `protected` holds of nothing, and the fact is the same assertion on
/// both sides.
pub proof fn lemma_carry_next_from_plans(d: Deployment, r: Run)
    requires
        entry_facts_at_exits(d),
        neighbour_args_agree(d, r),
        forall|k: int|
            0 <= k < r.invocations.len() ==> #[trigger] r.invocations[k].plan < d.plans.len(),
    ensures
        int_carry_next(d, r),
{
    reveal(int_carry_next);
    reveal(entry_facts_at_exits);
    reveal(neighbour_args_agree);
    assert forall|k: int, x: int|
        0 < k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && !((#[trigger] entry_of(
            d,
            r,
            k,
        )[x]) is Stores) implies exists|y: int|
        0 <= y < exit_of(d, r, k - 1).len() && #[trigger] carried(d, r, k - 1, y, k, x) by {
        let q = r.invocations[k - 1].plan as int;
        let q2 = r.invocations[k].plan as int;
        assert(r.invocations[k - 1].plan < d.plans.len() && r.invocations[k].plan < d.plans.len());
        assert(d.plans[q2].entry[x] == entry_of(d, r, k)[x]);
        assert(in_exits(d.plans[q].exit, d.plans[q2].entry[x]));
        reveal(in_exits);
        let y = choose|y: int|
            0 <= y < d.plans[q].exit.len() && d.plans[q].exit[y] == d.plans[q2].entry[x];
        assert(exit_of(d, r, k - 1)[y] == entry_of(d, r, k)[x]);
        assert(protected(
            r,
            k - 1,
            k,
            footprint(
                invocation_exit(r.invocations[k - 1]),
                r.invocations[k - 1].args,
                exit_of(d, r, k - 1)[y],
            ),
        ));
        assert(carried(d, r, k - 1, y, k, x));
    }
}

/// Invocation `i` passes fact `a` through at arguments `args`: no event of its plan writes the fact
/// (at any memory), and its arguments agree with `args` on what the fact mentions.
pub open spec fn passes(d: Deployment, r: Run, i: int, a: MemAssert, args: Args) -> bool {
    &&& no_writer_after(d, r.invocations[i].plan, r.invocations[i].args, a, IntFactSource::Entry(0))
    &&& args_agree_for(a, r.invocations[i].args, args)
}

/// Every invocation strictly between `j` and `k` passes fact `a` through at `args`.
#[verifier::opaque]
pub open spec fn chain_from(
    d: Deployment,
    r: Run,
    j: int,
    k: int,
    a: MemAssert,
    args: Args,
) -> bool {
    forall|i: int| j < i < k ==> #[trigger] passes(d, r, i, a, args)
}

/// `int_carry_next` gives `int_carry_ok`.
pub proof fn lemma_carry_next(d: Deployment, r: Run)
    requires
        int_carry_next(d, r),
    ensures
        int_carry_ok(d, r),
{
    reveal(int_carry_next);
    assert forall|k: int, x: int|
        0 < k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && !((#[trigger] entry_of(
            d,
            r,
            k,
        )[x]) is Stores) implies exists|j: int, y: int|
        0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k, x) by {
        let y = choose|y: int|
            0 <= y < exit_of(d, r, k - 1).len() && #[trigger] carried(d, r, k - 1, y, k, x);
        assert(carried(d, r, k - 1, y, k, x));
    }
}

// ---------------------------------------------------------------- The order and the source
/// A host byte op `i`'s contract names lies in a host buffer of its plan that its event accesses,
/// writing it when the byte is in its write bytes.
proof fn lemma_host_accessed(d: Deployment, r: Run, i: int, x: Addr, w: bool) -> (b: BufferId)
    requires
        apart_ctx(d, r),
        0 <= i < r.trace.ops.len(),
        contract_consults(d, r, i).contains(x),
        w ==> contract_writes(d, r, i).contains(x),
        is_host(d.devices, x.device),
    ensures
        ({
            let o = r.trace.ops[i];
            let f = d.plans[o.plan as int].frame;
            let e = contract_of(d, o.plan, o.unit as int).events[o.local as int];
            &&& f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b))
            &&& event_accesses(e, b) && (w ==> event_writes_buffer(e, b))
            &&& buffer_bytes(r.invocations[o.step as int].args, f, b).contains(x)
        }),
{
    reveal(host_byte_in_buffer);
    lemma_apart_op(d, r, i);
    lemma_apart_host(d, r);
    let o = r.trace.ops[i];
    let q = o.plan;
    let args = r.invocations[o.step as int].args;
    let e = contract_of(d, q, o.unit as int).events[o.local as int];
    let f = d.plans[q as int].frame;
    let m = if !w && asserts_footprint(o.event.m1, args, e.int_post).contains(x) {
        o.event.m1
    } else {
        o.event.m0
    };
    lemma_host_static(d, q, o.unit as int, o.local as int, args, m, x);
    choose|b: BufferId|
        f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b)) && event_accesses(e, b)
            && #[trigger] buffer_bytes(args, f, b).contains(x) && (views_write_bytes(
            m,
            args,
            e.writes,
        ).contains(x) ==> event_writes_buffer(e, b))
}

/// The same, as `op_host_buffer` reads it.
proof fn lemma_host_buffer_of(d: Deployment, r: Run, i: int, x: Addr, w: bool)
    requires
        apart_ctx(d, r),
        0 <= i < r.trace.ops.len(),
        contract_consults(d, r, i).contains(x),
        w ==> contract_writes(d, r, i).contains(x),
        is_host(d.devices, x.device),
    ensures
        exists|b: BufferId| #[trigger] op_host_buffer(d, r, i, b, w, x),
{
    lemma_apart_op(d, r, i);
    let o = r.trace.ops[i];
    let b = lemma_host_accessed(d, r, i, x, w);
    lemma_access_touches(contract_of(d, o.plan, o.unit as int).events[o.local as int], b);
    assert(op_host_buffer(d, r, i, b, w, x));
}

/// Two different ops name two occurrences, one before the other.
proof fn lemma_apart_refs(d: Deployment, r: Run, i: int, i2: int)
    requires
        apart_ctx(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        i != i2,
    ensures
        ref_lt(op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2])) || ref_lt(
            op_ref(r.trace.ops[i2]),
            op_ref(r.trace.ops[i]),
        ),
{
    reveal(apart_ctx);
    reveal(ops_name_events);
    let (a, b) = if i < i2 {
        (i, i2)
    } else {
        (i2, i)
    };
    assert(r.trace.ops[a].step != r.trace.ops[b].step || r.trace.ops[a].unit != r.trace.ops[b].unit
        || r.trace.ops[a].local != r.trace.ops[b].local);
}

/// Two ops of one invocation whose contracts share host byte `x`, the first writing it: the plan
/// orders the two events, since they share a buffer one of them stores into
/// (`buffer_writers_ordered`), and an order of the plan is a direct happens-before edge.
proof fn lemma_host_invocation_ordered(d: Deployment, r: Run, i: int, i2: int, x: Addr)
    requires
        apart_ctx(d, r),
        buffer_writers_ordered(d),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        i != i2,
        r.trace.ops[i].step == r.trace.ops[i2].step,
        contract_writes(d, r, i).contains(x),
        contract_consults(d, r, i2).contains(x),
        is_host(d.devices, x.device),
    ensures
        hb(d, run_fences(r), r.trace, i, i2) || hb(d, run_fences(r), r.trace, i2, i),
{
    lemma_apart_op(d, r, i);
    lemma_apart_op(d, r, i2);
    assert(contract_consults(d, r, i).contains(x));
    let (o, o2) = (r.trace.ops[i], r.trace.ops[i2]);
    let q = o.plan;
    let args = r.invocations[o.step as int].args;
    let b = lemma_host_accessed(d, r, i, x, true);
    let b2 = lemma_host_accessed(d, r, i2, x, false);
    let f = d.plans[q as int].frame;
    assert(!buffer_bytes(args, f, b).disjoint(buffer_bytes(args, f, b2)));
    assert((o.unit as int, o.local as int) != (o2.unit as int, o2.local as int)) by {
        reveal(apart_ctx);
        reveal(ops_name_events);
        if i < i2 {
            assert(r.trace.ops[i].step == r.trace.ops[i2].step);
        } else {
            assert(r.trace.ops[i2].step == r.trace.ops[i].step);
        }
    }
    reveal(buffer_writers_ordered);
    assert(f.buffers.contains_key(b) && f.buffers.contains_key(b2));
    if plan_hb(d, q, o.unit as int, o.local as int, o2.unit as int, o2.local as int) {
        lemma_plan_hb_edge(d, r, i, i2);
        lemma_edge_hb(d, r, i, i2);
    } else {
        lemma_plan_hb_edge(d, r, i2, i);
        lemma_edge_hb(d, r, i2, i);
    }
}

/// One happens-before edge orders its two ops.
proof fn lemma_edge_hb(d: Deployment, r: Run, i: int, i2: int)
    requires
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[i2]),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    let path = seq![i, i2];
    assert(path.len() >= 2 && path[0] == i && path.last() == i2);
    assert(forall|k: int| 0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len());
    assert(forall|k: int|
        #![trigger path[k]]
        0 <= k < path.len() - 1 ==> hb_edge(
            d,
            run_fences(r),
            r.trace.ops[path[k]],
            r.trace.ops[path[k + 1]],
        ));
}

/// Two different ops whose contracts share byte `x`, the first writing it, are ordered: on a GPU by
/// `parts_ordered`, on a host by `host_buffers_ordered` (two invocations) or the plan (one
/// invocation). Or the byte is a GPU's, and the two stand on two streams of it or side by side in
/// one graph.
proof fn lemma_byte_ordered(d: Deployment, r: Run, i: int, i2: int, x: Addr)
    requires
        apart_ctx(d, r),
        buffer_writers_ordered(d),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        i != i2,
        contract_writes(d, r, i).contains(x),
        contract_consults(d, r, i2).contains(x),
    ensures
        hb(d, run_fences(r), r.trace, i, i2) || hb(d, run_fences(r), r.trace, i2, i) || two_lines(
            d,
            r,
            i,
            i2,
            x.device,
        ) || side_by_side(d, r, x.device, op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2])),
{
    assert(contract_consults(d, r, i).contains(x));
    reveal(apart_ctx);
    if !is_host(d.devices, x.device) {
        lemma_part_on_byte(d, r, i, x);
        lemma_part_on_byte(d, r, i2, x);
        reveal(parts_ordered);
        assert(parts(d, r, op_ref(r.trace.ops[i])).contains(x.device));
        assert(parts(d, r, op_ref(r.trace.ops[i2])).contains(x.device));
        lemma_apart_refs(d, r, i, i2);
        assert(two_lines(d, r, i, i2, x.device) == two_lines(d, r, i2, i, x.device)) by {
            reveal(one_line);
        }
        lemma_side_by_side_sym(d, r, x.device, op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
    } else if r.trace.ops[i].step == r.trace.ops[i2].step {
        lemma_host_invocation_ordered(d, r, i, i2, x);
    } else {
        lemma_host_buffer_of(d, r, i, x, true);
        lemma_host_buffer_of(d, r, i2, x, false);
        let b = choose|b: BufferId| #[trigger] op_host_buffer(d, r, i, b, true, x);
        let b2 = choose|b2: BufferId| #[trigger] op_host_buffer(d, r, i2, b2, false, x);
        reveal(host_buffers_ordered);
        if r.trace.ops[i].step < r.trace.ops[i2].step {
            assert(op_host_buffer(d, r, i, b, true, x) && op_host_buffer(d, r, i2, b2, false, x));
        } else {
            assert(op_host_buffer(d, r, i2, b2, false, x) && op_host_buffer(d, r, i, b, true, x));
        }
    }
}

/// **Two ops that nothing orders share a byte that one of them writes only on two streams of that
/// byte's GPU, or side by side in one graph there.** A GPU byte both contracts name is on a device
/// where both have a part (`lemma_contract_bytes_on_devices`, `copy_peers_host`), so
/// `parts_ordered` joins them unless they stand on two streams there or side by side in one graph;
/// a host byte lies in host buffers both touch, one writing, so `host_buffers_ordered` joins two
/// invocations, and the plan's own order (`buffer_writers_ordered`) two calls of one invocation. No
/// integer fact is used: a cell's address need not lie in its buffer on a GPU, and does not have
/// to.
pub(crate) proof fn lemma_pair_shares(d: Deployment, r: Run, i: int, i2: int, x: Addr)
    requires
        apart_ctx(d, r),
        buffer_writers_ordered(d),
        ops_unordered(d, r, i, i2),
        contract_writes(d, r, i).contains(x) && contract_consults(d, r, i2).contains(x),
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len(),
    ensures
        two_lines(d, r, i, i2, x.device) || side_by_side(
            d,
            r,
            x.device,
            op_ref(r.trace.ops[i]),
            op_ref(r.trace.ops[i2]),
        ),
{
    lemma_byte_ordered(d, r, i, i2, x);
}

/// The static half of `apart_ctx`.
proof fn lemma_apart_static(d: Deployment, r: Run)
    requires
        apart_ctx(d, r),
    ensures
        events_touch_own_devices(d),
        copy_peers_host(d),
        host_bytes_in_buffers(d),
{
    reveal(apart_ctx);
}

/// The host half of `apart_ctx`'s static facts, alone (no `events_touch_own_devices` in context).
proof fn lemma_apart_host(d: Deployment, r: Run)
    requires
        apart_ctx(d, r),
    ensures
        host_bytes_in_buffers(d),
{
    reveal(apart_ctx);
}

/// `host_bytes_in_buffers` at one event, memory and byte.
proof fn lemma_host_static(d: Deployment, q: nat, u: int, j: int, args: Args, m: Mem, x: Addr)
    requires
        host_bytes_in_buffers(d),
        q < d.plans.len(),
        plan_event(d, q, u, j),
        args_ok(d, q, args),
        is_host(d.devices, x.device),
        views_footprint(m, args, contract_of(d, q, u).events[j].reads).contains(x)
            || views_write_bytes(m, args, contract_of(d, q, u).events[j].writes).contains(x)
            || views_index_words(args, contract_of(d, q, u).events[j].writes).contains(x)
            || asserts_footprint(m, args, contract_of(d, q, u).events[j].int_pre).contains(x)
            || asserts_footprint(m, args, contract_of(d, q, u).events[j].int_post).contains(x),
    ensures
        host_byte_in_buffer(d, q, args, contract_of(d, q, u).events[j], m, x),
{
    reveal(host_byte_in_buffer);
    reveal(host_bytes_in_buffers);
}

/// One event of a plan: its contract bytes are on its devices' buffers (`events_touch_own_devices`)
/// and its copy peer, if any, is a host (`copy_peers_host`). Stated over an `int` plan index so the
/// two quantifiers' triggers match.
pub(crate) proof fn lemma_event_static(d: Deployment, q: int, u: int, j: int)
    requires
        events_touch_own_devices(d),
        copy_peers_host(d),
        0 <= q < d.plans.len(),
        0 <= u < d.plans[q].units.len(),
        0 <= j < contract_of(d, q as nat, u).events.len(),
    ensures
        event_on_devices(d.plans[q].frame, contract_of(d, q as nat, u).events[j]),
        contract_of(d, q as nat, u).events[j].launches.len() == 1 && contract_of(
            d,
            q as nat,
            u,
        ).events[j].launches[0].peer is Some ==> is_host(
            d.devices,
            contract_of(d, q as nat, u).events[j].launches[0].peer->Some_0,
        ),
{
    reveal(copy_peers_host);
    assert(event_on_devices(d.plans[q].frame, contract_of(d, q as nat, u).events[j]));
    if contract_of(d, q as nat, u).events[j].launches.len() == 1 {
        assert(match contract_of(d, q as nat, u).events[j].launches[0].peer {
            Some(p) => is_host(d.devices, p),
            None => true,
        });
    }
}

/// A GPU byte op `i`'s contract names is on a device where op `i` has a part:
/// `lemma_contract_bytes_on_devices` puts it on a device the event may touch, and `copy_peers_host`
/// rules out a copy's peer side.
pub(crate) proof fn lemma_part_on_byte(d: Deployment, r: Run, i: int, x: Addr)
    requires
        apart_ctx(d, r),
        0 <= i < r.trace.ops.len(),
        contract_consults(d, r, i).contains(x),
        !is_host(d.devices, x.device),
    ensures
        parts(d, r, op_ref(r.trace.ops[i])).contains(x.device),
{
    lemma_apart_op(d, r, i);
    lemma_apart_static(d, r);
    let o = r.trace.ops[i];
    let q = o.plan;
    let args = r.invocations[o.step as int].args;
    let e = contract_of(d, q, o.unit as int).events[o.local as int];
    lemma_event_static(d, q as int, o.unit as int, o.local as int);
    assert(event_on_devices(d.plans[q as int].frame, e));
    lemma_contract_bytes_on_devices(d, q, args, e, o.event.m0, x);
    lemma_contract_bytes_on_devices(d, q, args, e, o.event.m1, x);
    assert(may_touch(e, x.device));
    if !launched_on(e, x.device) {
        assert(e.launches.len() == 1 && e.launches[0].peer == Some(x.device));
    }
    assert(event_of(d, r, op_ref(o)) == e);
}

/// What the lemmas about an entry fact ask: fact `f` of op `n` is entry fact `x` of its plan with
/// no writer between.
#[verifier::opaque]
pub open spec fn entry_fact(d: Deployment, r: Run, n: int, f: int, x: nat) -> bool {
    let o = r.trace.ops[n];
    let a = contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre[f];
    &&& 0 <= n < r.trace.ops.len()
    &&& 0 <= f < contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre.len()
    &&& int_fact_source_valid(d, o.plan, o.unit as int, o.local as int, a, IntFactSource::Entry(x))
    &&& no_writer_between(
        d,
        o.plan,
        r.invocations[o.step as int].args,
        o.unit as int,
        o.local as int,
        a,
        IntFactSource::Entry(x),
    )
}

/// Fact `f` of op `n`'s integer precondition.
pub open spec fn n_fact(d: Deployment, r: Run, n: int, f: int) -> MemAssert {
    let o = r.trace.ops[n];
    contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre[f]
}

/// Op `n`'s arguments (its invocation's).
pub open spec fn n_args(r: Run, n: int) -> Args {
    r.invocations[r.trace.ops[n].step as int].args
}

/// Fact `f` of op `n` is an integer fact and holds at the memory op `n` starts from in `r`.
pub open spec fn op_entry_fact_holds(d: Deployment, r: Run, n: int, f: int) -> bool {
    !(n_fact(d, r, n, f) is Stores) && holds(
        no_codecs(),
        r.trace.ops[n].event.m0,
        n_args(r, n),
        IMap::empty(),
        n_fact(d, r, n, f),
        IMap::empty(),
    )
}

// ---------------------------------------------------------------- An op inside its contract
/// An op that met its `int_pre` stores inside its contract's write bytes and consults inside its
/// contract's bytes.
pub(crate) proof fn lemma_op_in_contract(d: Deployment, r: Run, i: int)
    requires
        0 <= i < r.trace.ops.len(),
        op_entry_facts_hold(d, r, i),
        event_partial_ok(
            contract_of(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int],
            r.invocations[r.trace.ops[i].step as int].args,
            r.trace.ops[i].event,
        ),
    ensures
        op_writes(d, r, i).subset_of(contract_writes(d, r, i)),
        op_consults(d, r, i).subset_of(contract_consults(d, r, i)),
{
    assert(r.trace.ops[i] == r.trace.ops[i]);
}

} // verus!
