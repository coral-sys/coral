//! **Lemmas over the past run** (`coral_spec::execution::run::past_run`): they carry
//! `contracts_apart`, `op_entry_facts_hold` and `op_event_ok` between the past run and the trace;
//! they show, op by op, that no two calls race (`lemma_apart_next`); and they say what the seal's
//! static check on collectives (`joints_plain`) gives.
//!
//! The submodules hold runs that are written out: `two_gpus`, a collective on two GPUs that meets
//! every duty of the device assumption and the assumption itself; `kept_slot`, a host slot that is
//! sent back to the card; `started_controls`, copies that run beside a step.
#![allow(
    unused_imports,
    reason = "statements and proofs only: every item here is erased by plain cargo"
)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::ev_of;
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::lemma_ints_back;
use coral_spec::execution::run::host_static::*;
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::physical_safety::{
    n_args, lemma_event_moves, lemma_hb_forward, lemma_ints_move, lemma_pair_shares,
    lemma_words_in_footprint,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::physical_safety::op_entry_facts_hold;
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::kept_slots_truthful;
use coral_spec::execution::host::HostWorkEntry;
use coral_spec::execution::run::*;
use vstd::prelude::*;

pub mod kept_slot;
mod started_controls;
pub mod two_gpus;

verus! {

/// Two traces of one length with the same edges have the same order.
proof fn lemma_hb_same(d: Deployment, f: Fences, t: DeviceTrace, t2: DeviceTrace, i: int, i2: int)
    requires
        hb(d, f, t, i, i2),
        t2.ops.len() == t.ops.len(),
        forall|a: int, b: int|
            0 <= a < t.ops.len() && 0 <= b < t.ops.len() ==> hb_edge(d, f, t2.ops[a], t2.ops[b])
                == hb_edge(d, f, #[trigger] t.ops[a], #[trigger] t.ops[b]),
    ensures
        hb(d, f, t2, i, i2),
{
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]));
    assert forall|k: int| #![trigger path[k]] 0 <= k < path.len() - 1 implies hb_edge(
        d,
        f,
        t2.ops[path[k]],
        t2.ops[path[k + 1]],
    ) by {
        let (a, b) = (path[k], path[k + 1]);
        assert(hb_edge(d, f, t.ops[a], t.ops[b]));
    }
    assert(path.len() >= 2 && path[0] == i);
}

/// The order does not look at memory: it is the same in the past run.
pub proof fn lemma_past_hb(d: Deployment, r: Run, i: int, i2: int)
    ensures
        hb(d, run_fences(past_run(d, r)), past_run(d, r).trace, i, i2) == hb(
            d,
            run_fences(r),
            r.trace,
            i,
            i2,
        ),
{
    let p = past_run(d, r);
    let f = run_fences(r);
    assert(run_fences(p) == f) by {
        reveal(run_fences);
    }
    assert forall|a: int, b: int|
        0 <= a < r.trace.ops.len() && 0 <= b < r.trace.ops.len() implies hb_edge(
        d,
        f,
        p.trace.ops[a],
        p.trace.ops[b],
    ) == hb_edge(d, f, #[trigger] r.trace.ops[a], #[trigger] r.trace.ops[b]) by {
        lemma_past_edge(d, r, a, b);
    }
    if hb(d, f, r.trace, i, i2) {
        lemma_hb_same(d, f, r.trace, p.trace, i, i2);
    }
    if hb(d, f, p.trace, i, i2) {
        lemma_hb_same(d, f, p.trace, r.trace, i, i2);
    }
}

/// One edge reads the two ops' names alone.
proof fn lemma_past_edge(d: Deployment, r: Run, a: int, b: int)
    requires
        0 <= a < r.trace.ops.len(),
        0 <= b < r.trace.ops.len(),
    ensures
        hb_edge(d, run_fences(r), past_run(d, r).trace.ops[a], past_run(d, r).trace.ops[b])
            == hb_edge(d, run_fences(r), r.trace.ops[a], r.trace.ops[b]),
{
    assert(past_run(d, r).trace.ops[a] == past_op(d, r, a) && past_run(d, r).trace.ops[b]
        == past_op(d, r, b));
}

/// The arguments and the given memory are the run's own.
proof fn lemma_past_args(d: Deployment, r: Run)
    requires
        invocations_args_ok(d, r),
    ensures
        invocations_args_ok(d, past_run(d, r)),
{
    let p = past_run(d, r);
    assert(p.invocations == r.invocations && p.given == r.given);
    assert forall|k: int| 0 <= k < p.invocations.len() implies invocation_args_ok(
        d,
        #[trigger] p.invocations[k],
    ) by {
        assert(invocation_args_ok(d, r.invocations[k]));
    }
    assert(addresses_apart(d, p)) by {
        reveal(addresses_apart);
    }
    assert(buffers_aligned_in_allocations(d, p)) by {
        reveal(buffers_aligned_in_allocations);
        reveal(in_one_allocation);
        assert forall|k: int, b: BufferId|
            0 <= k < p.invocations.len() && #[trigger] is_placed_device_buffer(d, p, k, b) implies (
        {
            let f = d.plans[p.invocations[k].plan as int].frame;
            let args = p.invocations[k].args;
            let (a, e) = buffer_span(args, f, f.buffers[b])->Some_0;
            in_one_allocation(
                p,
                args.base[b].device,
                args.base[b].offset,
                args.base[b].offset + (e - a),
            )
        }) by {
            assert(is_placed_device_buffer(d, r, k, b));
        }
    }
}

/// On which lines of a GPU two ops stand reads no memory.
proof fn lemma_past_side(d: Deployment, r: Run, i: int, i2: int, dev: DeviceId)
    requires
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
    ensures
        op_ref(past_run(d, r).trace.ops[i]) == op_ref(r.trace.ops[i]) && op_ref(
            past_run(d, r).trace.ops[i2],
        ) == op_ref(r.trace.ops[i2]),
        two_lines(d, past_run(d, r), i, i2, dev) == two_lines(d, r, i, i2, dev),
        side_by_side(d, past_run(d, r), dev, op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]))
            == side_by_side(d, r, dev, op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2])),
{
    let p = past_run(d, r);
    let (e, e2) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
    assert(p.invocations == r.invocations && p.logs == r.logs);
    assert(p.trace.ops[i] == past_op(d, r, i) && p.trace.ops[i2] == past_op(d, r, i2));
    assert(two_lines(d, p, i, i2, dev) == two_lines(d, r, i, i2, dev)) by {
        reveal(one_line);
    }
    assert(plan_ordered(d, p, e, e2) == plan_ordered(d, r, e, e2)) by {
        reveal(plan_ordered);
    }
    assert(side_by_side(d, p, dev, e, e2) == side_by_side(d, r, dev, e, e2)) by {
        reveal(side_by_side);
    }
}

/// The order of the parts reads no memory.
proof fn lemma_past_parts_ordered(d: Deployment, r: Run)
    requires
        parts_ordered(d, r),
    ensures
        parts_ordered(d, past_run(d, r)),
{
    hide(hb);
    let p = past_run(d, r);
    assert forall|i: int, i2: int, dev: DeviceId|
        0 <= i < p.trace.ops.len() && 0 <= i2 < p.trace.ops.len() && ref_lt(
            op_ref(p.trace.ops[i]),
            op_ref(p.trace.ops[i2]),
        ) && #[trigger] parts(d, p, op_ref(p.trace.ops[i])).contains(dev) && #[trigger] parts(
            d,
            p,
            op_ref(p.trace.ops[i2]),
        ).contains(dev) && !two_lines(d, p, i, i2, dev) && !side_by_side(
            d,
            p,
            dev,
            op_ref(p.trace.ops[i]),
            op_ref(p.trace.ops[i2]),
        ) implies hb(d, run_fences(p), p.trace, i, i2) by {
        lemma_past_side(d, r, i, i2, dev);
        assert(parts(d, r, op_ref(r.trace.ops[i])).contains(dev) && parts(
            d,
            r,
            op_ref(r.trace.ops[i2]),
        ).contains(dev));
        assert(hb(d, run_fences(r), r.trace, i, i2)) by {
            reveal(parts_ordered);
        }
        lemma_past_hb(d, r, i, i2);
    }
    reveal(parts_ordered);
}

/// Nor does the order of the collectives.
proof fn lemma_past_joints(d: Deployment, r: Run)
    requires
        joints_in_line(d, r),
    ensures
        joints_in_line(d, past_run(d, r)),
{
    let p = past_run(d, r);
    assert forall|i: int, i2: int, dev: DeviceId|
        0 <= i < p.trace.ops.len() && 0 <= i2 < p.trace.ops.len() && ev_of(d, p, i).launches.len()
            > 1 && ev_of(d, p, i2).launches.len() > 1 implies !#[trigger] two_lines(
        d,
        p,
        i,
        i2,
        dev,
    ) && !side_by_side(d, p, dev, op_ref(p.trace.ops[i]), op_ref(p.trace.ops[i2])) by {
        lemma_past_side(d, r, i, i2, dev);
        assert(ev_of(d, r, i).launches.len() > 1 && ev_of(d, r, i2).launches.len() > 1);
        assert(!two_lines(d, r, i, i2, dev) && !side_by_side(
            d,
            r,
            dev,
            op_ref(r.trace.ops[i]),
            op_ref(r.trace.ops[i2]),
        )) by {
            reveal(joints_in_line);
        }
    }
    reveal(joints_in_line);
}

/// **What the order says of two calls reads no memory**, so it holds of the past run too.
proof fn lemma_past_ctx(d: Deployment, r: Run)
    requires
        apart_ctx(d, r),
    ensures
        apart_ctx(d, past_run(d, r)),
{
    let p = past_run(d, r);
    reveal(apart_ctx);
    assert forall|i: int, i2: int| #[trigger]
        hb(d, run_fences(p), p.trace, i, i2) == hb(d, run_fences(r), r.trace, i, i2) by {
        lemma_past_hb(d, r, i, i2);
    }
    lemma_past_parts_ordered(d, r);
    lemma_past_joints(d, r);
    assert(host_buffers_ordered(d, p)) by {
        reveal(host_buffers_ordered);
        assert forall|i: int, b: BufferId, w: bool, x: Addr|
            0 <= i < r.trace.ops.len() implies #[trigger] op_host_buffer(d, p, i, b, w, x)
            == op_host_buffer(d, r, i, b, w, x) by {}
    }
    lemma_past_args(d, r);
    assert(ops_name_events(p)) by {
        reveal(ops_name_events);
    }
    assert forall|i: int| 0 <= i < p.trace.ops.len() implies op_in_plan(
        d,
        #[trigger] p.trace.ops[i],
    ) by {
        assert(op_in_plan(d, r.trace.ops[i]));
    }
}

/// **Before the first op none race**: of two collectives, which alone may have started, the
/// engine's order says it.
pub proof fn lemma_apart_none(d: Deployment, r: Run)
    requires
        apart_ctx(d, r),
        buffer_writers_ordered(d),
    ensures
        unordered_ops_apart_before(d, past_run(d, r), 0),
{
    let p = past_run(d, r);
    lemma_past_ctx(d, r);
    reveal(unordered_ops_apart_before);
    assert forall|i: int, i2: int|
        0 <= i < p.trace.ops.len() && 0 <= i2 < p.trace.ops.len() && #[trigger] ops_unordered(
            d,
            p,
            i,
            i2,
        ) && started_by(d, p, i, 0) && started_by(d, p, i2, 0) implies contract_writes(
        d,
        p,
        i,
    ).disjoint(contract_consults(d, p, i2)) by {
        assert forall|x: Addr| contract_writes(d, p, i).contains(x) implies !contract_consults(
            d,
            p,
            i2,
        ).contains(x) by {
            if contract_consults(d, p, i2).contains(x) {
                lemma_pair_shares(d, p, i, i2, x);
                assert(joints_in_line(d, p)) by {
                    reveal(apart_ctx);
                }
                reveal(joints_in_line);
            }
        }
    }
}

/// **The step: op `n` races with none that may have started before it**, once it met its facts. On
/// one line the engine's order says it, on two streams of a GPU `cross_stream_conflict_free`, side
/// by side in one graph `graphs_apart`.
pub proof fn lemma_apart_next(d: Deployment, r: Run, n: int)
    requires
        apart_ctx(d, r),
        buffer_writers_ordered(d),
        cross_stream_conflict_free(d, r) && graphs_apart(d, r),
        0 <= n < r.trace.ops.len(),
        entry_facts_hold_below(d, past_run(d, r), n + 1),
        unordered_ops_apart_before(d, past_run(d, r), n),
    ensures
        unordered_ops_apart_before(d, past_run(d, r), n + 1),
{
    let p = past_run(d, r);
    lemma_past_ctx(d, r);
    reveal(unordered_ops_apart_before);
    assert forall|i: int, i2: int|
        0 <= i < p.trace.ops.len() && 0 <= i2 < p.trace.ops.len() && #[trigger] ops_unordered(
            d,
            p,
            i,
            i2,
        ) && started_by(d, p, i, n + 1) && started_by(d, p, i2, n + 1) implies contract_writes(
        d,
        p,
        i,
    ).disjoint(contract_consults(d, p, i2)) by {
        if !(started_by(d, p, i, n) && started_by(d, p, i2, n)) {
            assert forall|x: Addr| contract_writes(d, p, i).contains(x) implies !contract_consults(
                d,
                p,
                i2,
            ).contains(x) by {
                if contract_consults(d, p, i2).contains(x) {
                    lemma_next_shares(d, r, n, (i, i2), x);
                }
            }
        }
    }
}

/// **So a run whose every op met its facts has no two calls that race.**
pub proof fn lemma_apart_all(d: Deployment, r: Run, n: int)
    requires
        apart_ctx(d, r),
        buffer_writers_ordered(d),
        cross_stream_conflict_free(d, r) && graphs_apart(d, r),
        0 <= n <= r.trace.ops.len(),
        entry_facts_hold_below(d, past_run(d, r), n),
    ensures
        unordered_ops_apart_before(d, past_run(d, r), n),
    decreases n,
{
    if n == 0 {
        lemma_apart_none(d, r);
    } else {
        lemma_entry_facts_hold_below_smaller(d, past_run(d, r), n, n - 1);
        lemma_apart_all(d, r, n - 1);
        lemma_apart_next(d, r, n - 1);
    }
}

/// What places the loads and stores of op `i` is known on its own past, for an op that may have
/// started before `n`: up to `n` each met its facts, and a later one is a collective.
proof fn lemma_past_placed(d: Deployment, r: Run, i: int, n: int)
    requires
        0 <= i < r.trace.ops.len(),
        i <= n || ev_of(d, r, i).launches.len() > 1,
        entry_facts_hold_below(d, past_run(d, r), n + 1),
    ensures
        facts_place(ev_of(d, r, i), past_mem(d, r, i), n_args(r, i)),
{
    if i <= n {
        assert(op_entry_facts_hold(d, past_run(d, r), i)) by {
            reveal(entry_facts_hold_below);
        }
        assert(past_run(d, r).trace.ops[i] == past_op(d, r, i));
    }
}

/// Op `i` is an event of its invocation's plan, at arguments that fit the plan.
spec fn op_placed(d: Deployment, r: Run, i: int) -> bool {
    let o = r.trace.ops[i];
    &&& o.step < r.invocations.len() && o.plan == r.invocations[o.step as int].plan
    &&& args_ok(d, o.plan, r.invocations[o.step as int].args)
    &&& plan_event(d, o.plan, o.unit as int, o.local as int)
}

/// **Of two calls of one invocation that the plan leaves unordered the first writes nothing that
/// the second's contract consults**, each on its own past (`unordered_spare_index_words`,
/// `unordered_writes_disjoint`).
proof fn lemma_unplanned_misses(d: Deployment, r: Run, i: int, i2: int)
    requires
        plan_accesses_safe(d),
        op_placed(d, r, i) && op_placed(d, r, i2),
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len(),
        op_ref(r.trace.ops[i]) != op_ref(r.trace.ops[i2]) && r.trace.ops[i].step
            == r.trace.ops[i2].step,
        !plan_ordered(d, r, op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2])),
        facts_place(ev_of(d, r, i), past_mem(d, r, i), n_args(r, i)),
        facts_place(ev_of(d, r, i2), past_mem(d, r, i2), n_args(r, i2)),
    ensures
        contract_writes(d, past_run(d, r), i).disjoint(contract_consults(d, past_run(d, r), i2)),
{
    let p = past_run(d, r);
    let (o, o2) = (r.trace.ops[i], r.trace.ops[i2]);
    let (q, args) = (o.plan, n_args(r, i));
    let (u, j, u2, j2) = (o.unit as int, o.local as int, o2.unit as int, o2.local as int);
    let (m, e2) = (past_mem(d, r, i), ev_of(d, r, i2));
    let (a, b) = (past_op(d, r, i2).event.m0, past_op(d, r, i2).event.m1);
    assert(p.trace.ops[i] == past_op(d, r, i) && p.trace.ops[i2] == past_op(d, r, i2));
    assert(o2.plan == q && n_args(r, i2) == args);
    assert(plan_unordered(d, q, u, j, u2, j2)) by {
        reveal(plan_ordered);
    }
    lemma_unordered_spare_index_words(d, q, args, u, j, u2, j2, m, a);
    lemma_unordered_spare_index_words(d, q, args, u, j, u2, j2, m, b);
    lemma_unordered_writes_disjoint(d, q, args, u, j, u2, j2, m, a);
    let w = contract_writes(d, p, i);
    assert forall|x: Addr|
        !(#[trigger] w.contains(x) && contract_consults(d, p, i2).contains(x)) by {
        if w.contains(x) && contract_consults(d, p, i2).contains(x) {
            assert(views_footprint(a, args, e2.reads).contains(x) || views_write_bytes(
                a,
                args,
                e2.writes,
            ).contains(x) || pre_tables(a, args, e2).contains(x) || asserts_footprint(
                b,
                args,
                e2.int_post,
            ).contains(x));
        }
    }
}

/// **Two calls that stand side by side in one graph race nowhere** (`graphs_apart`): the plan
/// orders neither before the other, so its conflict check keeps them apart, each read on its own
/// past where what places it is known. No order between other calls is used, and no word on what
/// memory the two have in common.
pub proof fn lemma_graphs_apart(d: Deployment, r: Run)
    requires
        seal_physical(d),
        run_wf(d, r),
        invocations_args_ok(d, r),
        submission_prefix_rules(d, r),
        device_trace_ops_wf(d, r.trace),
    ensures
        graphs_apart(d, r),
{
    let p = past_run(d, r);
    lemma_ops_name_events(d, r);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_placed(d, r, i) by {
        let k = r.trace.ops[i].step as int;
        assert(op_in_plan(d, r.trace.ops[i]));
        assert(invocations_ok(d, r));
        assert(invocation_shape_ok(d, r.invocations[k]) && invocation_args_ok(d, r.invocations[k]));
    }
    assert forall|i: int, n: int, x: Addr|
        0 <= i < r.trace.ops.len() && 0 <= n < r.trace.ops.len() && i != n && started_by(d, p, i, n)
            && ops_unordered(d, p, i, n) && side_by_side(
            d,
            r,
            x.device,
            op_ref(r.trace.ops[i]),
            op_ref(r.trace.ops[n]),
        ) && entry_facts_hold_below(d, p, n + 1) && unordered_ops_apart_before(d, p, n)
            && #[trigger] contract_consults(d, p, i).contains(x) && #[trigger] contract_consults(
            d,
            p,
            n,
        ).contains(x) implies !contract_writes(d, p, i).contains(x) && !contract_writes(
        d,
        p,
        n,
    ).contains(x) by {
        assert(ev_of(d, p, i) == ev_of(d, r, i)) by {
            assert(p.trace.ops[i] == past_op(d, r, i));
        }
        assert(op_placed(d, r, i) && op_placed(d, r, n));
        lemma_past_placed(d, r, i, n);
        lemma_past_placed(d, r, n, n);
        reveal(side_by_side);
        lemma_plan_ordered_sym(d, r, op_ref(r.trace.ops[i]), op_ref(r.trace.ops[n]));
        lemma_unplanned_misses(d, r, i, n);
        lemma_unplanned_misses(d, r, n, i);
    }
    reveal(graphs_apart);
}

/// Two calls that nothing orders share byte `x`, and one of them writes it: so says the engine's
/// order of where they stand (`lemma_pair_shares`). One of them is `n`, and the other may have
/// started before it: neither two streams nor one graph lets that be.
proof fn lemma_next_apart(d: Deployment, r: Run, i: int, n: int, x: Addr)
    requires
        cross_stream_conflict_free(d, r) && graphs_apart(d, r),
        0 <= n < r.trace.ops.len() && 0 <= i < r.trace.ops.len() && i != n,
        entry_facts_hold_below(d, past_run(d, r), n + 1) && unordered_ops_apart_before(
            d,
            past_run(d, r),
            n,
        ),
        ops_unordered(d, past_run(d, r), i, n) && started_by(d, past_run(d, r), i, n),
        two_lines(d, r, i, n, x.device) || side_by_side(
            d,
            r,
            x.device,
            op_ref(r.trace.ops[i]),
            op_ref(r.trace.ops[n]),
        ),
        contract_consults(d, past_run(d, r), i).contains(x) && contract_consults(
            d,
            past_run(d, r),
            n,
        ).contains(x),
    ensures
        !contract_writes(d, past_run(d, r), i).contains(x) && !contract_writes(
            d,
            past_run(d, r),
            n,
        ).contains(x),
{
    if two_lines(d, r, i, n, x.device) {
        reveal(cross_stream_conflict_free);
    } else {
        reveal(graphs_apart);
    }
}

/// Of two calls that nothing orders one of which is `n`, neither writes byte `x` which both name.
proof fn lemma_next_shares(d: Deployment, r: Run, n: int, at: (int, int), x: Addr)
    requires
        apart_ctx(d, past_run(d, r)),
        buffer_writers_ordered(d),
        cross_stream_conflict_free(d, r) && graphs_apart(d, r),
        0 <= n < r.trace.ops.len() && 0 <= at.0 < r.trace.ops.len() && 0 <= at.1
            < r.trace.ops.len(),
        entry_facts_hold_below(d, past_run(d, r), n + 1) && unordered_ops_apart_before(
            d,
            past_run(d, r),
            n,
        ),
        ops_unordered(d, past_run(d, r), at.0, at.1),
        started_by(d, past_run(d, r), at.0, n + 1) && started_by(d, past_run(d, r), at.1, n + 1),
        !(started_by(d, past_run(d, r), at.0, n) && started_by(d, past_run(d, r), at.1, n)),
        contract_writes(d, past_run(d, r), at.0).contains(x) && contract_consults(
            d,
            past_run(d, r),
            at.1,
        ).contains(x),
    ensures
        false,
{
    hide(hb);
    let p = past_run(d, r);
    let (i, i2) = at;
    lemma_pair_shares(d, p, i, i2, x);
    lemma_past_side(d, r, i, i2, x.device);
    assert(contract_consults(d, p, i).contains(x));
    if i == n {
        assert(ops_unordered(d, p, i2, i));
        assert(two_lines(d, r, i, i2, x.device) == two_lines(d, r, i2, i, x.device)) by {
            reveal(one_line);
        }
        lemma_side_by_side_sym(d, r, x.device, op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
        lemma_next_apart(d, r, i2, n, x);
    } else {
        assert(i2 == n && started_by(d, p, i, n));
        lemma_next_apart(d, r, i, n, x);
    }
}

/// A run whose GPUs all use the one stream `s` meets `at_most_two_streams`.
pub proof fn lemma_one_stream(d: Deployment, r: Run, s: nat)
    requires
        forall|dev: DeviceId, n: int|
            r.logs.contains_key(dev) && !is_host(d.devices, dev) && 0 <= n < r.logs[dev].len() && !(
            r.logs[dev][n] is Saw) ==> entry_stream(#[trigger] r.logs[dev][n]) == Some(s),
    ensures
        at_most_two_streams(d, r),
{
    reveal(at_most_two_streams);
    assert forall|dev: DeviceId| #[trigger]
        r.logs.contains_key(dev) && !is_host(d.devices, dev) implies exists|steps: nat, copies: nat|

        two_streams(d, r, dev, steps, copies) by {
        assert(two_streams(d, r, dev, s, s)) by {
            reveal(two_streams);
        }
    }
}

/// A run in which no two calls race has none that race as far as `n`, for every `n`.
pub proof fn lemma_unordered_ops_apart_before(d: Deployment, r: Run)
    requires
        contracts_apart(d, r),
    ensures
        forall|n: int| #[trigger] unordered_ops_apart_before(d, r, n),
{
    reveal(contracts_apart);
    reveal(unordered_ops_apart_before);
}

/// Up to the end of the trace it is `contracts_apart`.
pub proof fn lemma_apart_whole(d: Deployment, r: Run)
    requires
        unordered_ops_apart_before(d, r, r.trace.ops.len() as int),
    ensures
        contracts_apart(d, r),
{
    reveal(contracts_apart);
    reveal(unordered_ops_apart_before);
}

/// So a run in which two calls race has two that race as far as its end.
pub proof fn lemma_race_whole(d: Deployment, r: Run)
    requires
        !contracts_apart(d, r),
    ensures
        !unordered_ops_apart_before(d, r, r.trace.ops.len() as int),
{
    if unordered_ops_apart_before(d, r, r.trace.ops.len() as int) {
        lemma_apart_whole(d, r);
    }
}

/// What holds up to `n` holds up to every operation before it.
pub proof fn lemma_apart_less(d: Deployment, r: Run, n: int, m: int)
    requires
        unordered_ops_apart_before(d, r, n) && m <= n,
    ensures
        unordered_ops_apart_before(d, r, m),
{
    reveal(unordered_ops_apart_before);
}

/// As far as `n`, so as far as any op before it.
pub proof fn lemma_met_below(d: Deployment, r: Run, n: int, m: int)
    requires
        in_order_before(d, r, n) && m <= n,
    ensures
        in_order_before(d, r, m),
{
    lemma_entry_facts_hold_below_smaller(d, past_run(d, r), n, m);
    lemma_apart_less(d, past_run(d, r), n, m);
}

/// The two memories agree on any set `c` that no unordered op below `i` stored into.
proof fn lemma_past_agrees(d: Deployment, r: Run, i: int, k: int, c: ISet<Addr>)
    requires
        0 <= k <= i < r.trace.ops.len(),
        device_trace_wf(r.trace),
        forall|w: int|
            0 <= w < i && !hb(d, run_fences(r), r.trace, w, i) ==> (
            #[trigger] r.trace.ops[w]).event.stores.disjoint(c),
    ensures
        agree_on(past_mem_of_ops_below(d, r, i, k), r.trace.ops[k].event.m0, c),
    decreases k,
{
    if k > 0 {
        let w = k - 1;
        lemma_past_agrees(d, r, i, w, c);
        assert(r.trace.ops[w].event.m1 == r.trace.ops[w + 1].event.m0);
        if hb(d, run_fences(r), r.trace, w, i) {
            lemma_both(past_mem_of_ops_below(d, r, i, w), r.trace.ops[w].event, c);
        } else {
            lemma_missed(past_mem_of_ops_below(d, r, i, w), r.trace.ops[w].event, c);
        }
    }
}

/// **`past_mem(i)` and the trace's memory at `i` agree on what op `i`'s contract consults** (at `k
/// == i`), once every op stored only inside its contract on its own past. Of the trace's own
/// memories it asks `device_trace_wf` alone, which `back_to_back` and `host_back_to_back` give.
pub proof fn lemma_past_is_device_trace(d: Deployment, r: Run, i: int, k: int)
    requires
        unordered_ops_apart_before(d, past_run(d, r), i + 1),
        0 <= k <= i < r.trace.ops.len(),
        device_trace_wf(r.trace),
        forall|b: int| #[trigger] hb(d, run_fences(r), r.trace, i, b) ==> i < b,
        (forall|w: int|
            0 <= w < i ==> #[trigger] op_writes(d, r, w).subset_of(
                contract_writes(d, past_run(d, r), w),
            )),
    ensures
        agree_on(
            past_mem_of_ops_below(d, r, i, k),
            r.trace.ops[k].event.m0,
            contract_consults(d, past_run(d, r), i),
        ),
{
    let c = contract_consults(d, past_run(d, r), i);
    assert forall|w: int| 0 <= w < i && !hb(d, run_fences(r), r.trace, w, i) implies (
    #[trigger] r.trace.ops[w]).event.stores.disjoint(c) by {
        lemma_apart_at(d, r, w, i);
        assert(op_writes(d, r, w).subset_of(contract_writes(d, past_run(d, r), w)));
    }
    lemma_past_agrees(d, r, i, k, c);
}

/// Two calls the order leaves apart: `unordered_ops_apart_before` of the past run at them.
proof fn lemma_apart_at(d: Deployment, r: Run, w: int, i: int)
    requires
        unordered_ops_apart_before(d, past_run(d, r), i + 1),
        0 <= w < i < r.trace.ops.len(),
        !hb(d, run_fences(r), r.trace, w, i),
        !hb(d, run_fences(r), r.trace, i, w),
    ensures
        contract_writes(d, past_run(d, r), w).disjoint(contract_consults(d, past_run(d, r), i)),
{
    reveal(unordered_ops_apart_before);
    lemma_past_hb(d, r, w, i);
    lemma_past_hb(d, r, i, w);
    assert(ops_unordered(d, past_run(d, r), w, i));
}

/// One call replayed on two memories that agree on `c` leaves them agreeing on it.
proof fn lemma_both(m: Mem, e: EventExecution, c: ISet<Addr>)
    requires
        agree_on(m, e.m0, c),
        same_outside(e.m0, e.m1, e.stores),
    ensures
        agree_on(apply(m, e), e.m1, c),
{
    assert forall|x: Addr| #[trigger] c.contains(x) implies (apply(m, e).bytes.contains_key(x)
        <==> e.m1.bytes.contains_key(x)) && (apply(m, e).bytes.contains_key(x) ==> apply(
        m,
        e,
    ).bytes[x] == e.m1.bytes[x]) by {
        if !e.stores.contains(x) {
            assert(e.stores.complement().contains(x));
        }
    }
}

/// A call that stores nowhere in `c` leaves it as it was.
proof fn lemma_missed(m: Mem, e: EventExecution, c: ISet<Addr>)
    requires
        agree_on(m, e.m0, c),
        same_outside(e.m0, e.m1, e.stores),
        e.stores.disjoint(c),
    ensures
        agree_on(m, e.m1, c),
{
    assert forall|x: Addr| #[trigger] c.contains(x) implies (m.bytes.contains_key(x)
        <==> e.m1.bytes.contains_key(x)) && (m.bytes.contains_key(x) ==> m.bytes[x]
        == e.m1.bytes[x]) by {
        assert(e.stores.complement().contains(x));
    }
}

/// **`collective_facts_hold` is no premise**: the static check and the invocations' arguments give
/// it.
pub proof fn lemma_param_facts(d: Deployment, r: Run)
    requires
        joints_plain(d),
        invocations_args_ok(d, r),
    ensures
        collective_facts_hold(d, r),
{
    reveal(joints_plain);
    reveal(joint_plain);
    reveal(collective_facts_hold);
    reveal(args_fact);
    assert forall|k: int, u: int, j: int, f: int, m: Mem|
        0 <= k < r.invocations.len() && #[trigger] plan_event(d, r.invocations[k].plan, u, j)
            && contract_of(d, r.invocations[k].plan, u).events[j].launches.len() > 1 && 0 <= f
            < contract_of(d, r.invocations[k].plan, u).events[j].int_pre.len() && !key_only_fact(
            d.plans[r.invocations[k].plan as int].frame,
            contract_of(d, r.invocations[k].plan, u).events[j],
            contract_of(d, r.invocations[k].plan, u).events[j].int_pre[f],
        ) implies #[trigger] holds(
        no_codecs(),
        m,
        r.invocations[k].args,
        IMap::empty(),
        contract_of(d, r.invocations[k].plan, u).events[j].int_pre[f],
        IMap::empty(),
    ) by {
        assert(invocation_args_ok(d, r.invocations[k]));
        assert(args_fact(
            d,
            r.invocations[k].plan,
            contract_of(d, r.invocations[k].plan, u).events[j].int_pre[f],
        ));
    }
}

/// **The parts of a collective make up the whole**: each part stayed in the contract on its device,
/// no byte is off the devices that take part, and a collective states no exit fact. So the whole op
/// stayed in its contract, in the form `lemma_event_at_device_trace` reads.
pub proof fn lemma_recombine_collective_past(d: Deployment, r: Run, i: int)
    requires
        joints_plain(d),
        ops_name_events(r),
        op_in_plan(d, r.trace.ops[i]),
        collective_on_participants(d, r, i),
        is_joint(d, r, i),
        forall|dev: DeviceId| #[trigger]
            parts(d, r, op_ref(r.trace.ops[i])).contains(dev) ==> op_event_ok(
                d,
                part_run(d, past_run(d, r), i, dev),
                i,
            ),
    ensures
        op_event_ok(d, past_run(d, r), i),
{
    reveal(joints_plain);
    reveal(joint_plain);
    reveal(collective_on_participants);
    reveal(ops_name_events);
    let p = past_run(d, r);
    let (o, e, args) = (
        p.trace.ops[i],
        ev_of(d, r, i),
        r.invocations[r.trace.ops[i].step as int].args,
    );
    let ps = parts(d, r, op_ref(r.trace.ops[i]));
    assert(p.trace.ops[i] == past_op(d, r, i));
    assert(plan_event(
        d,
        r.trace.ops[i].plan,
        r.trace.ops[i].unit as int,
        r.trace.ops[i].local as int,
    ));
    assert(e.int_post.len() == 0);
    if ints_hold(e.int_pre, o.event.m0, args) {
        assert forall|x: Addr| #[trigger] o.event.loads.contains(x) implies views_footprint(
            o.event.m0,
            args,
            e.reads,
        ).contains(x) by {
            assert(r.trace.ops[i].event.loads.contains(x));
            assert(ps.contains(x.device));
            assert(part_run(d, p, i, x.device).trace.ops[i].event.loads.contains(x));
        }
        assert forall|x: Addr| #[trigger] o.event.stores.contains(x) implies views_write_bytes(
            o.event.m0,
            args,
            e.writes,
        ).contains(x) && o.event.m1.bytes.contains_key(x) by {
            assert(r.trace.ops[i].event.stores.contains(x));
            assert(ps.contains(x.device));
            let q = part_run(d, p, i, x.device).trace.ops[i].event;
            assert(q.stores.contains(x));
            assert(q.m1.bytes.contains_key(x));
        }
    }
}

/// A sealed plan's event has a launch.
pub(crate) proof fn lemma_event_launched(d: Deployment, q: int, u: int, j: int)
    requires
        events_touch_own_devices(d),
        0 <= q < d.plans.len(),
        0 <= u < d.plans[q].units.len(),
        0 <= j < contract_of(d, q as nat, u).events.len(),
    ensures
        contract_of(d, q as nat, u).events[j].launches.len() > 0,
{
}

/// **The assumption at the end of the run gives the whole contract of every op that the engine did
/// not build**, on the op's own past, collective or not.
pub proof fn lemma_whole_ops(d: Deployment, r: Run, i: int)
    requires
        device_safe(d, r),
        engine_duties(d, r) && contracts_apart(d, past_run(d, r)),
        entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int),
        0 <= i < r.trace.ops.len(),
        !op_engine_built(d, r.trace.ops[i]),
        op_in_plan(d, r.trace.ops[i]),
    ensures
        op_event_ok(d, past_run(d, r), i),
{
    reveal(device_safe);
    lemma_unordered_ops_apart_before(d, past_run(d, r));
    let p = past_run(d, r);
    let n = r.trace.ops.len() as int;
    let e = ev_of(d, r, i);
    assert(ops_name_events(r)) by {
        reveal(submission_prefix_rules);
    }
    assert(e == event_of(d, r, op_ref(r.trace.ops[i]))) by {
        reveal(ops_name_events);
    }
    assert(e.launches.len() > 0) by {
        lemma_event_launched(
            d,
            r.trace.ops[i].plan as int,
            r.trace.ops[i].unit as int,
            r.trace.ops[i].local as int,
        );
    }
    assert forall|dev: DeviceId| #[trigger]
        parts(d, r, op_ref(r.trace.ops[i])).contains(dev) implies op_event_ok(
        d,
        part_run(d, p, i, dev),
        i,
    ) by {
        assert(part_before(d, r, i, dev, n));
    }
    if e.launches.len() > 1 {
        assert(is_joint(d, r, i));
        assert(op_before(d, r, i, n));
        lemma_recombine_collective_past(d, r, i);
    } else {
        let dev = e.launches[0].device;
        assert(launched_on(e, dev));
        assert(parts(d, r, op_ref(r.trace.ops[i])).contains(dev));
        assert(part_run(d, p, i, dev).trace.ops[i].event == p.trace.ops[i].event);
    }
}

/// **`op_event_ok` and `op_entry_facts_hold` in the trace's memory follow** for an op that stayed
/// inside its contract on its own past, once the two memories agree on what it consults
/// (`lemma_past_is_device_trace`). Beside that agreement it asks one thing of the trace's memory:
/// the op changed nothing but its stores (`same_outside`).
pub proof fn lemma_event_at_device_trace(d: Deployment, r: Run, i: int)
    requires
        0 <= i < r.trace.ops.len(),
        op_entry_facts_hold(d, past_run(d, r), i),
        op_event_ok(d, past_run(d, r), i),
        same_outside(r.trace.ops[i].event.m0, r.trace.ops[i].event.m1, r.trace.ops[i].event.stores),
        agree_on(
            past_mem(d, r, i),
            r.trace.ops[i].event.m0,
            contract_consults(d, past_run(d, r), i),
        ),
    ensures
        op_entry_facts_hold(d, r, i),
        op_event_ok(d, r, i),
{
    let p = past_run(d, r);
    let (o, pm, c) = (r.trace.ops[i], past_mem(d, r, i), contract_consults(d, past_run(d, r), i));
    let (e, args) = (ev_of(d, r, i), r.invocations[o.step as int].args);
    assert(p.trace.ops[i] == past_op(d, r, i));
    let m1 = apply(pm, o.event);
    lemma_words_in_footprint(pm, args, e.reads);
    assert(agree_on(pm, o.event.m0, views_index_words(args, e.reads))) by {
        assert forall|x: Addr| #[trigger]
            views_index_words(args, e.reads).contains(x) implies c.contains(x) by {
            assert(views_footprint(pm, args, e.reads).contains(x));
        }
    }
    assert(agree_on(pm, o.event.m0, views_index_words(args, e.writes))) by {
        assert forall|x: Addr| #[trigger]
            views_index_words(args, e.writes).contains(x) implies c.contains(x) by {}
    }
    lemma_event_moves(pm, o.event.m0, args, e);
    assert(agree_on(pm, o.event.m0, asserts_footprint(pm, args, e.int_pre))) by {
        assert forall|x: Addr| #[trigger]
            asserts_footprint(pm, args, e.int_pre).contains(x) implies c.contains(x) by {}
    }
    lemma_ints_move(e.int_pre, pm, o.event.m0, args);
    if finished(o) {
        lemma_both(pm, o.event, c);
        assert(agree_on(m1, o.event.m1, asserts_footprint(m1, args, e.int_post))) by {
            assert forall|x: Addr| #[trigger]
                asserts_footprint(m1, args, e.int_post).contains(x) implies c.contains(x) by {}
        }
        lemma_ints_move(e.int_post, m1, o.event.m1, args);
    }
}

/// **A contract names in the trace's memory what it names on the op's own past**, once the two
/// memories agree on that.
pub proof fn lemma_contract_at_device_trace(d: Deployment, r: Run, i: int)
    requires
        0 <= i < r.trace.ops.len(),
        same_outside(r.trace.ops[i].event.m0, r.trace.ops[i].event.m1, r.trace.ops[i].event.stores),
        agree_on(
            past_mem(d, r, i),
            r.trace.ops[i].event.m0,
            contract_consults(d, past_run(d, r), i),
        ),
    ensures
        contract_writes(d, r, i).subset_of(contract_writes(d, past_run(d, r), i)),
        contract_consults(d, r, i).subset_of(contract_consults(d, past_run(d, r), i)),
{
    let p = past_run(d, r);
    let (o, pm, c) = (r.trace.ops[i], past_mem(d, r, i), contract_consults(d, past_run(d, r), i));
    let (e, args) = (ev_of(d, r, i), r.invocations[o.step as int].args);
    assert(p.trace.ops[i] == past_op(d, r, i));
    let m1 = apply(pm, o.event);
    assert(c == contract_reads(e, args, pm, m1));
    lemma_words_in_footprint(pm, args, e.reads);
    assert forall|x: Addr| #[trigger]
        views_index_words(args, e.reads).contains(x) implies c.contains(x) by {
        assert(views_footprint(pm, args, e.reads).contains(x));
    }
    assert forall|x: Addr| #[trigger]
        views_index_words(args, e.writes).contains(x) implies c.contains(x) by {}
    assert(agree_on(o.event.m0, pm, views_index_words(args, e.reads)) && agree_on(
        o.event.m0,
        pm,
        views_index_words(args, e.writes),
    ));
    lemma_event_moves(o.event.m0, pm, args, e);
    lemma_both(pm, o.event, c);
    lemma_facts_at(e.int_pre, pm, o.event.m0, args, c);
    lemma_facts_at(e.int_post, m1, o.event.m1, args, c);
}

/// Facts read the same bytes at two memories that agree on what they read at the first.
proof fn lemma_facts_at(s: Seq<MemAssert>, m: Mem, m2: Mem, args: Args, c: ISet<Addr>)
    requires
        agree_on(m, m2, c),
        asserts_footprint(m, args, s).subset_of(c),
    ensures
        asserts_footprint(m2, args, s).subset_of(asserts_footprint(m, args, s)),
{
    assert forall|x: Addr| #[trigger]
        asserts_footprint(m2, args, s).contains(x) implies asserts_footprint(m, args, s).contains(
        x,
    ) by {
        let k = choose|k: int| 0 <= k < s.len() && #[trigger] footprint(m2, args, s[k]).contains(x);
        assert forall|y: Addr| #[trigger] footprint(m, args, s[k]).contains(y) implies c.contains(
            y,
        ) by {
            assert(asserts_footprint(m, args, s).contains(y));
        }
        lemma_footprint_agree(m, m2, args, s[k]);
        assert(footprint(m, args, s[k]).contains(x));
    }
}

/// Two events with one contract, one set of loads and one set of stores, whose start memories agree
/// on what the first consults: what the first's contract says holds of the second, when the second
/// ends in its start memory with the first's stores applied.
pub proof fn lemma_event_to(ae: AtomicEvent, args: Args, ev: EventExecution, m: Mem)
    requires
        same_outside(ev.m0, ev.m1, ev.stores),
        ints_hold(ae.int_pre, m, args),
        agree_on(m, ev.m0, contract_reads(ae, args, m, apply(m, ev))),
    ensures
        event_ok(ae, args, ev) ==> event_ok(
            ae,
            args,
            EventExecution { m0: m, m1: apply(m, ev), ..ev },
        ),
        event_partial_ok(ae, args, ev) ==> event_partial_ok(
            ae,
            args,
            EventExecution { m0: m, m1: apply(m, ev), ..ev },
        ),
{
    let c = contract_reads(ae, args, m, apply(m, ev));
    let m1 = apply(m, ev);
    lemma_both(m, ev, c);
    lemma_words_in_footprint(m, args, ae.reads);
    assert forall|x: Addr| #[trigger]
        views_index_words(args, ae.reads).contains(x) implies c.contains(x) by {
        assert(views_footprint(m, args, ae.reads).contains(x));
    }
    assert forall|x: Addr| #[trigger]
        views_index_words(args, ae.writes).contains(x) implies c.contains(x) by {}
    assert forall|x: Addr| #[trigger]
        asserts_footprint(m, args, ae.int_pre).contains(x) implies c.contains(x) by {}
    assert forall|x: Addr| #[trigger]
        asserts_footprint(m1, args, ae.int_post).contains(x) implies c.contains(x) by {}
    assert(agree_on(ev.m0, m, views_index_words(args, ae.reads)) && agree_on(
        ev.m0,
        m,
        views_index_words(args, ae.writes),
    ));
    lemma_event_moves(ev.m0, m, args, ae);
    lemma_ints_move(ae.int_pre, m, ev.m0, args);
    if ints_hold(ae.int_post, ev.m1, args) {
        lemma_ints_back(ae.int_post, m1, ev.m1, args, c);
    }
}

/// What `contract_consults` names, for one event at given start and end memories.
pub open spec fn contract_reads(ae: AtomicEvent, args: Args, m0: Mem, m1: Mem) -> ISet<Addr> {
    views_footprint(m0, args, ae.reads).union(views_write_bytes(m0, args, ae.writes)).union(
        views_index_words(args, ae.writes),
    ).union(asserts_footprint(m0, args, ae.int_pre)).union(asserts_footprint(m1, args, ae.int_post))
}

/// Up to `t`, an op that kept its contract in the trace's memory kept it on its own past, given the
/// facts below `n`.
proof fn lemma_events_on_past(d: Deployment, r: Run, n: int, t: int)
    requires
        unordered_ops_apart_before(d, past_run(d, r), n),
        device_trace_wf(r.trace),
        forall|a: int, b: int| #[trigger] hb(d, run_fences(r), r.trace, a, b) ==> a < b,
        0 <= t <= n <= r.trace.ops.len(),
        entry_facts_hold_below(d, past_run(d, r), n),
        forall|w: int| 0 <= w < r.trace.ops.len() ==> #[trigger] op_event_ok(d, r, w),
    ensures
        forall|w: int| 0 <= w < t ==> #[trigger] op_event_ok(d, past_run(d, r), w),
    decreases t,
{
    if t > 0 {
        let w = t - 1;
        let p = past_run(d, r);
        lemma_events_on_past(d, r, n, w);
        assert forall|v: int| 0 <= v < w implies #[trigger] op_writes(d, r, v).subset_of(
            contract_writes(d, p, v),
        ) by {
            assert(op_event_ok(d, p, v));
            assert(op_entry_facts_hold(d, p, v)) by {
                reveal(entry_facts_hold_below);
            }
        }
        lemma_apart_less(d, p, n, w + 1);
        lemma_past_is_device_trace(d, r, w, w);
        assert(op_entry_facts_hold(d, p, w)) by {
            reveal(entry_facts_hold_below);
        }
        assert(op_event_ok(d, r, w));
        let (o, pm) = (r.trace.ops[w], past_mem(d, r, w));
        let (ae, args) = (ev_of(d, r, w), r.invocations[o.step as int].args);
        assert(p.trace.ops[w] == past_op(d, r, w));
        assert(contract_consults(d, p, w) == contract_reads(ae, args, pm, apply(pm, o.event)));
        lemma_event_to(ae, args, o.event, pm);
    }
}

/// **`past_mem(i)` is the trace's memory, as far as op `i`'s contract looks**, for an op ordered
/// before a cut `n` (or `n` the end of the trace) below which every op met its entry facts, in a
/// run whose ops stayed in their events. Op `i` met its own facts, and every op below `i` stored
/// inside its contract on its own past and does not come after `i`.
pub proof fn lemma_past_at_cut(d: Deployment, r: Run, i: int, n: int)
    requires
        unordered_ops_apart_before(d, past_run(d, r), n),
        device_trace_wf(r.trace),
        device_trace_linearizes_hb(d, r),
        ops_in_events(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= n <= r.trace.ops.len(),
        n == r.trace.ops.len() || hb(d, run_fences(r), r.trace, i, n),
        entry_facts_hold_below(d, past_run(d, r), n),
    ensures
        op_entry_facts_hold(d, past_run(d, r), i),
        agree_on(
            past_mem(d, r, i),
            r.trace.ops[i].event.m0,
            contract_consults(d, past_run(d, r), i),
        ),
        forall|j: int| 0 <= j < i ==> !#[trigger] hb(d, run_fences(r), r.trace, i, j),
        forall|j: int|
            0 <= j < i ==> #[trigger] op_writes(d, r, j).subset_of(
                contract_writes(d, past_run(d, r), j),
            ),
{
    // The proof uses `hb` by name only. With its paths open, the check that these requires are not
    // contradictory (`ci/vacuity_verdict.py`) has no verdict. Hiding `hb` costs that check nothing:
    // a contradiction needs both cases of `n` to be false, and the case `n` at the end says nothing
    // of `hb`.
    hide(hb);
    reveal(ops_in_events);
    let p = past_run(d, r);
    assert forall|a: int, b: int| #[trigger] hb(d, run_fences(r), r.trace, a, b) implies a < b by {
        lemma_hb_forward(d, r, a, b);
    }
    assert(i < n);
    lemma_events_on_past(d, r, n, n);
    assert(op_entry_facts_hold(d, p, i)) by {
        reveal(entry_facts_hold_below);
    }
    assert forall|j: int| 0 <= j < i implies #[trigger] op_writes(d, r, j).subset_of(
        contract_writes(d, p, j),
    ) by {
        assert(op_event_ok(d, p, j));
        assert(op_entry_facts_hold(d, p, j)) by {
            reveal(entry_facts_hold_below);
        }
    }
    lemma_apart_less(d, p, n, i + 1);
    lemma_past_is_device_trace(d, r, i, i);
}

/// The same at the end of the trace.
pub proof fn lemma_past_at_device_trace(d: Deployment, r: Run, i: int)
    requires
        contracts_apart(d, past_run(d, r)),
        device_trace_wf(r.trace),
        device_trace_linearizes_hb(d, r),
        ops_in_events(d, r),
        entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int),
        0 <= i < r.trace.ops.len(),
    ensures
        agree_on(
            past_mem(d, r, i),
            r.trace.ops[i].event.m0,
            contract_consults(d, past_run(d, r), i),
        ),
        forall|j: int| 0 <= j < i ==> !#[trigger] hb(d, run_fences(r), r.trace, i, j),
        forall|j: int|
            0 <= j < i ==> #[trigger] op_writes(d, r, j).subset_of(
                contract_writes(d, past_run(d, r), j),
            ),
{
    lemma_unordered_ops_apart_before(d, past_run(d, r));
    lemma_past_at_cut(d, r, i, r.trace.ops.len() as int);
}

/// The part of op `i` on `dev` stayed in the contract on `i`'s own past when the whole op did,
/// given the op's entry facts there.
proof fn lemma_part_of_whole(d: Deployment, r: Run, i: int, dev: DeviceId)
    requires
        joints_plain(d),
        0 <= i < r.trace.ops.len(),
        op_in_plan(d, r.trace.ops[i]),
        op_event_ok(d, past_run(d, r), i),
        op_entry_facts_hold(d, past_run(d, r), i),
    ensures
        op_event_ok(d, part_run(d, past_run(d, r), i, dev), i),
{
    reveal(joints_plain);
    reveal(joint_plain);
    let p = past_run(d, r);
    let o = r.trace.ops[i];
    let q = part_run(d, p, i, dev).trace.ops[i];
    assert(p.trace.ops[i] == past_op(d, r, i));
    assert(ev_of(d, p, i) == ev_of(d, r, i));
    if ev_of(d, r, i).launches.len() > 1 {
        assert(plan_event(d, o.plan, o.unit as int, o.local as int));
        assert(ev_of(d, r, i).int_post.len() == 0);
        assert(q.event.loads.subset_of(p.trace.ops[i].event.loads) && q.event.stores.subset_of(
            p.trace.ops[i].event.stores,
        ));
        assert(same_outside(q.event.m0, q.event.m1, q.event.stores));
    } else {
        assert(q.event == p.trace.ops[i].event);
    }
}

/// **A collective that stayed in its event keeps to its devices**: every buffer that an event of a
/// sealed plan reads or writes is on a device it may touch (`events_touch_own_devices`), which for
/// an event of several launches is a device of one of them.
pub proof fn lemma_collective_on_participants(d: Deployment, r: Run, i: int)
    requires
        seal_physical(d),
        invocations_args_ok(d, r),
        ops_name_events(r),
        device_trace_ops_wf(d, r.trace),
        is_joint(d, r, i) ==> op_event_ok(d, r, i) && op_entry_facts_hold(d, r, i),
    ensures
        collective_on_participants(d, r, i),
{
    reveal(collective_on_participants);
    if is_joint(d, r, i) {
        assert forall|x: Addr| #[trigger] r.trace.ops[i].event.loads.contains(x) implies parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(x.device) by {
            lemma_joint_byte(d, r, i, x);
        }
        assert forall|x: Addr| #[trigger] r.trace.ops[i].event.stores.contains(x) implies parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(x.device) by {
            lemma_joint_byte(d, r, i, x);
        }
    }
}

/// One byte of it.
proof fn lemma_joint_byte(d: Deployment, r: Run, i: int, x: Addr)
    requires
        seal_physical(d),
        invocations_args_ok(d, r),
        ops_name_events(r),
        device_trace_ops_wf(d, r.trace),
        is_joint(d, r, i),
        op_event_ok(d, r, i),
        op_entry_facts_hold(d, r, i),
        r.trace.ops[i].event.loads.contains(x) || r.trace.ops[i].event.stores.contains(x),
    ensures
        parts(d, r, op_ref(r.trace.ops[i])).contains(x.device),
{
    reveal(ops_name_events);
    let o = r.trace.ops[i];
    let (q, args, e) = (o.plan, r.invocations[o.step as int].args, ev_of(d, r, i));
    assert(op_in_plan(d, o));
    assert(invocation_args_ok(d, r.invocations[o.step as int]));
    lemma_sealed_event_on_devices(d, q as int, o.unit as int, o.local as int);
    lemma_contract_bytes_on_devices(d, q, args, e, o.event.m0, x);
    assert(may_touch(e, x.device));
    assert(event_of(d, r, op_ref(o)) == e);
}

/// One event of a sealed plan names buffers only on devices that it may touch: those of its
/// launches, and a copy's peer. Over an `int` plan index, so that its trigger matches.
proof fn lemma_sealed_event_on_devices(d: Deployment, q: int, u: int, j: int)
    requires
        events_touch_own_devices(d),
        0 <= q < d.plans.len(),
        0 <= u < d.plans[q].units.len(),
        0 <= j < contract_of(d, q as nat, u).events.len(),
    ensures
        event_on_devices(d.plans[q].frame, contract_of(d, q as nat, u).events[j]),
{
}

/// **The assumption says no more than `op_event_ok` of every op**: a run whose every op stayed in
/// its contract in the trace's memory meets it, when its collectives met their entry facts. The
/// example runs of the test crates use it.
pub proof fn lemma_safe_from_events(d: Deployment, r: Run)
    requires
        device_trace_wf(r.trace),
        device_trace_linearizes_hb(d, r),
        device_trace_ops_wf(d, r.trace),
        ops_in_events(d, r),
        forall|i: int| #[trigger] is_joint(d, r, i) ==> op_entry_facts_hold(d, r, i),
    ensures
        device_safe(d, r),
{
    reveal(ops_in_events);
    reveal(device_safe);
    let p = past_run(d, r);
    if engine_duties(d, r) {
        assert(ops_name_events(r)) by {
            reveal(submission_prefix_rules);
        }
        assert forall|i: int, n: int| #[trigger]
            op_before(d, r, i, n) && entry_facts_hold_below(
                d,
                p,
                n,
            ) implies collective_on_participants(d, r, i) by {
            lemma_collective_on_participants(d, r, i);
        }
        assert forall|a: int, b: int| #[trigger] hb(d, run_fences(r), r.trace, a, b) implies a
            < b by {
            lemma_hb_forward(d, r, a, b);
        }
        assert forall|i: int, dev: DeviceId, n: int| #[trigger]
            part_before(d, r, i, dev, n) && !op_engine_built(d, r.trace.ops[i])
                && entry_facts_hold_below(d, p, n) && unordered_ops_apart_before(
                d,
                p,
                n,
            ) implies op_event_ok(d, #[trigger] part_run(d, p, i, dev), i) by {
            lemma_events_on_past(d, r, n, n);
            assert(op_event_ok(d, p, i));
            assert(op_in_plan(d, r.trace.ops[i]));
            assert(op_entry_facts_hold(d, p, i)) by {
                reveal(entry_facts_hold_below);
            }
            lemma_part_of_whole(d, r, i, dev);
        }
    }
}

/// **A finished run that meets the premises of `lemma_physical_safety` meets the device
/// assumption**: that lemma gives every op's entry facts.
pub proof fn lemma_finished_run_safe(d: Deployment, r: Run)
    requires
        seal_physical(d),
        run_wf(d, r),
        device_trace_ok(d, r),
        ops_in_events(d, r),
        startup_ints_ok(d, r),
        invocations_args_ok(d, r),
        int_carry_ok(d, r),
        unordered_invocations_disjoint(d, r),
    ensures
        device_safe(d, r),
{
    lemma_physical_safety(d, r);
    lemma_device_trace_linearizes(d, r);
    lemma_device_trace_ops_wf(d, r);
    lemma_device_trace_wf(d, r);
    assert forall|i: int| #[trigger] is_joint(d, r, i) implies op_entry_facts_hold(d, r, i) by {
        assert(r.trace.ops[i] == r.trace.ops[i]);
    }
    lemma_safe_from_events(d, r);
}

/// **The contract writes of the past run miss `src`, for every op**: also for one whose entry facts
/// are not known to hold.
pub proof fn lemma_sources_miss_past(d: Deployment, r: Run, src: ISet<Addr>, j: int)
    requires
        writes_miss_any(d, r, src),
        ops_name_events(r),
        0 <= j < r.trace.ops.len(),
        op_in_plan(d, r.trace.ops[j]),
    ensures
        contract_writes(d, past_run(d, r), j).disjoint(src),
{
    reveal(writes_miss_any);
    reveal(ops_name_events);
    let o = r.trace.ops[j];
    assert(plan_event(d, r.invocations[o.step as int].plan, o.unit as int, o.local as int));
    assert(past_run(d, r).trace.ops[j] == past_op(d, r, j));
    assert(views_write_bytes(
        past_mem(d, r, j),
        r.invocations[o.step as int].args,
        contract_of(
            d,
            r.invocations[o.step as int].plan,
            o.unit as int,
        ).events[o.local as int].writes,
    ).disjoint(src));
}

// ---------------------------------------------------------------- A fact over parameters is not
// for names only
/// The constant `c`, over no variable.
pub open spec fn constant_linear(c: int) -> Linear {
    Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// `l`, reading no word.
pub open spec fn plain(l: Linear) -> Affine {
    Affine { linear: l, words: Seq::empty() }
}

/// `c + s * Param(0) >= 0`: at `(0, 1)` it says `0 <= Param(0)`, at `(16, -1)` it says
/// `Param(0) <= 16`.
pub open spec fn param_fact(c: int, s: int) -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: plain(
            Linear {
                constant: c,
                terms: seq![(s, Var::Param(ParamId(0)))],
                stride_terms: Seq::empty(),
            },
        ),
    }
}

/// **`0 <= Param(0) <= 16` is not for names only**, whatever the event: neither half reads a word.
/// So `joints_plain` asks `args_fact` of it and `collective_facts_hold` states it.
pub proof fn lemma_param_only_not_name_fact(f: ArgFrame, e: AtomicEvent, c: int, s: int)
    ensures
        !key_only_fact(f, e, param_fact(c, s)),
{
    reveal(key_only_fact);
    assert forall|b: BufferId| !#[trigger] fact_loads(param_fact(c, s), b) by {}
}

/// **A word that the event may use under another buffer's name**: a fact that reads a word of `b`
/// is not for names only when the event uses a buffer of `b`'s allocation.
pub proof fn lemma_shared_alloc_not_name_fact(
    f: ArgFrame,
    e: AtomicEvent,
    a: MemAssert,
    b: BufferId,
    b2: BufferId,
)
    requires
        fact_loads(a, b),
        event_uses_buffer(e, b2),
        f.buffers[b].alloc == f.buffers[b2].alloc,
    ensures
        !key_only_fact(f, e, a),
{
    reveal(key_only_fact);
}

/// **A bound on a parameter that the event uses**: a fact that reads it is not for names only,
/// whatever words it reads beside it (`word >= 0` as a guard of `16 - Param(0) >= 0`, or a word
/// times 0).
pub proof fn lemma_used_param_not_name_fact(f: ArgFrame, e: AtomicEvent, a: MemAssert, p: ParamId)
    requires
        assert_uses_param(a, p),
        event_uses_param(e, p),
    ensures
        !key_only_fact(f, e, a),
{
    reveal(key_only_fact);
}

/// What `param_fact` says at a value of the parameter.
proof fn lemma_param_fact_value(m: Mem, args: Args, c: int, s: int)
    requires
        args.ints.contains_key(ParamId(0)),
    ensures
        holds(no_codecs(), m, args, IMap::empty(), param_fact(c, s), IMap::empty()) <==> c + s
            * args.ints[ParamId(0)] >= 0,
{
    let l = Linear {
        constant: c,
        terms: seq![(s, Var::Param(ParamId(0)))],
        stride_terms: Seq::empty(),
    };
    assert forall|pt: Point| #[trigger]
        eval_affine(m, args, pt, plain(l)) == Some(c + s * args.ints[ParamId(0)]) by {
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        reveal_with_fuel(sum_words, 1);
        assert(l.terms[0] == (s, Var::Param(ParamId(0))));
    }
    let v = c + s * args.ints[ParamId(0)];
    let a = param_fact(c, s);
    let pt: Point = Seq::empty();
    assert(a->AllHold_conclusion == plain(l));
    assert(in_box(args, pt, a->AllHold_rank, a->AllHold_bounds));
    assert(guards_hold(m, args, pt, a->AllHold_guards));
    assert(eval_affine(m, args, pt, plain(l)) == Some(v));
    if holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty()) {
        assert(v >= 0);
    }
    if v >= 0 {
        assert forall|p: Point| #[trigger]
            in_box(args, p, a->AllHold_rank, a->AllHold_bounds) implies guards_defined(
            m,
            args,
            p,
            a->AllHold_guards,
        ) && (guards_hold(m, args, p, a->AllHold_guards) ==> match eval_affine(
            m,
            args,
            p,
            a->AllHold_conclusion,
        ) {
            Some(x) => x >= 0,
            None => false,
        }) by {
            assert(eval_affine(m, args, p, plain(l)) == Some(v));
        }
    }
}

// ---------------------------------------------------------------- What went back from a kept slot
/// The assumption about slots that a card filled says nothing of a run that sends no such slot
/// back, so it holds of that run.
pub proof fn lemma_none_sent_back(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        forall|x: DeviceId, n: int, e: EventRef| !#[trigger] kept_upload(d, r, x, n, e),
    ensures
        kept_slots_truthful(d, r, ran),
{
    reveal(kept_slots_truthful);
}

} // verus!
