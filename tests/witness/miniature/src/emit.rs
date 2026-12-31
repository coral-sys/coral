//! Every emission of the miniature's two concrete runs is backed (`emission_backed`): the client
//! received the bytes the emitting record stored for the next token, the token is an output of the
//! decode stage, and the host read those bytes back.
//!
//! Each decode step ends with two events: a copy of the token from GPU 0 to the host, and the
//! host's read of that copy. The read starts in the memory in which the record ends; of the step's
//! other events only the copy writes the host's buffer (`conflicts`), and the plan orders it before
//! the read.
#[cfg(verus_keep_ghost)]
use crate::bind_paged::*;
#[cfg(verus_keep_ghost)]
use crate::bindings::*;
#[cfg(verus_keep_ghost)]
use crate::conflicts::*;
#[cfg(verus_keep_ghost)]
use crate::chains::*;
#[cfg(verus_keep_ghost)]
use crate::contracts::*;
#[cfg(verus_keep_ghost)]
use crate::contracts_table_copy_head::*;
#[cfg(verus_keep_ghost)]
use crate::deployment::*;
#[cfg(verus_keep_ghost)]
use crate::device::*;
#[cfg(verus_keep_ghost)]
use crate::optimized_graph::*;
#[cfg(verus_keep_ghost)]
use crate::layout::*;
#[cfg(verus_keep_ghost)]
use crate::meets::*;
#[cfg(verus_keep_ghost)]
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::ownership::*;
#[cfg(verus_keep_ghost)]
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use crate::run::*;
#[cfg(verus_keep_ghost)]
use crate::run_with::*;
#[cfg(verus_keep_ghost)]
use crate::steps::*;
#[cfg(verus_keep_ghost)]
use crate::carry::{lemma_aff_elem, lemma_aff_konst, lemma_aff_pos};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Request `k`'s next token at decode step `k`.
pub open spec fn b1_next_id(k: nat) -> ValueId {
    ValueId { step: StepId(k), node: b1_n_next() }
}

/// The emission of decode record `k`.
pub open spec fn b1_emission(k: nat) -> Emission {
    Emission {
        value: b1_next_id(k),
        out: b1_next_real(k),
        invocation: k,
        via: 0,
        read: b1_read_of(k),
    }
}

/// A dense point at a serving step names the element of the running step's value.
pub proof fn lemma_b1_e_target(m: Mem, k: nat, node: GraphNodeId, pt: Point)
    requires
        k >= 1,
        pt.len() == 3,
    ensures
        target_id(m, b1_args(k), b1_names(k), b1_t_cur(node), pt) == Some(
            (ValueId { step: StepId(k), node }, pt[2]),
        ),
{
    lemma_b1_t_cur(node);
    lemma_b1_names(k);
    lemma_aff_konst(m, b1_args(k), pt, 0);
    lemma_aff_pos(m, k, pt);
    lemma_aff_elem(m, b1_args(k), pt);
}

/// The one point of the next token's view, and what it holds when record `k` ends.
pub proof fn lemma_b1_e_point(clean: bool, n: nat, k: nat) -> (pt: Point)
    requires
        k == 2 || k == 3,
        !b1_faulted(clean, k),
    ensures
        pt.len() == 3 && pt[2] == 0,
        point_ok(b1_mem_at(clean, n), b1_args(k), b1_v_next_host(), pt),
        view_scalar(b1_codecs(), b1_mem_at(clean, n), b1_args(k), b1_v_next_host(), pt) == Some(
            Scalar::Finite(b1_next_real(k)[0]),
        ),
{
    let (m, args) = (b1_mem_at(clean, n), b1_args(k));
    let pt: Point = seq![0int, 0int, 0int];
    lemma_b1_d_next_host(clean, n, k);
    lemma_b1_vec_point(m, args, b1_b_next_host(), 1, pt);
    lemma_b1_vec_stored(
        b1_codecs(),
        m,
        args,
        b1_b_next_host(),
        1,
        Operand::Body(0),
        b1_next_real(k),
    );
    assert(point_ok(m, args, out(b1_v_vec(b1_b_next_host(), 1), Operand::Body(0)).view, pt));
    pt
}

/// The next token is the one output of the decode stage in the optimized graph, with its length in
/// the reference graph.
pub proof fn lemma_b1_e_graph(k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_step_graph().steps.len() == 4 && b1_step_graph().steps[k as int].stage
            == b1_stage_decode(),
        optimized_graph(b1_deployment()).outputs.contains_key(b1_stage_decode()),
        optimized_graph(b1_deployment()).outputs[b1_stage_decode()].len() == 1,
        optimized_graph(b1_deployment()).outputs[b1_stage_decode()][0] == b1_n_next(),
        (optimized_graph(b1_deployment()).lens)(b1_next_id(k)) == 1,
{
    reveal(b1_width_of);
    lemma_b1_deployment();
    lemma_b1_reference_graph_stage(b1_stage_decode(), b1_n_next());
    lemma_b1_reference_graph_lens();
}

/// The first of the decode plan's two exit facts: the next token, stored in its buffer.
pub proof fn lemma_b1_e_exit(clean: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        exit_of(b1_deployment(), b1_run_with(clean), k as int).len() == 2,
        exit_of(b1_deployment(), b1_run_with(clean), k as int)[0] == (MemAssert::Stores {
            view: b1_v_next_host(),
            target: b1_t_cur(b1_n_next()),
        }),
{
    lemma_b1_e_plan(clean, k);
    lemma_b1_deployment();
    assert(b1_deployment().plans[2] == b1_plan_decode());
}

/// Decode record `k` runs plan 2.
pub proof fn lemma_b1_e_plan(clean: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_run_with(clean).invocations[k as int].plan == 2,
{
    reveal(b1_run_with);
    assert(b1_run_with(clean).invocations[k as int] == b1_run_record(clean, k));
}

/// What `emission_backed` reads of decode record `k`: its one step, its exit memory, arguments and
/// names.
pub proof fn lemma_b1_e_rec(clean: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_run_with(clean).invocations.len() == 4,
        b1_run_with(clean).step_graph == b1_step_graph(),
        b1_run_with(clean).invocations[k as int].steps.contains(StepId(k)),
        invocation_exit(b1_run_with(clean).invocations[k as int]) == b1_mem_at(
            clean,
            b1_sidx(k, b1_n_events(k)),
        ),
        b1_run_with(clean).invocations[k as int].args == b1_args(k),
        b1_run_with(clean).invocations[k as int].names == b1_names(k),
{
    lemma_b1_rw_rec(clean, k);
    reveal(b1_run_with);
    let rec = b1_run_record(clean, k);
    assert(rec.steps[0] == StepId(k));
}

// ---------------------------------------------------------------- The host's read
/// Trace position of decode record `k`'s host read, the record's last op.
pub open spec fn b1_read_at(k: nat) -> nat {
    b1_sidx(k, 16)
}

/// The host buffer that holds the next token.
pub open spec fn next_host_buf() -> spec_fn(BufferId) -> bool {
    |b: BufferId| b == b1_b_next_host()
}

/// The host read of decode record `k`: the op its emission names, which finished and loaded the
/// token from the memory in which the record ends.
proof fn lemma_read_op(clean: bool, k: nat)
    requires
        2 <= k <= 3,
    ensures
        ({
            let o = b1_run_with(clean).trace.ops[b1_read_at(k) as int];
            let m = b1_mem_at(clean, b1_read_at(k));
            &&& 4 <= b1_read_at(k) < 38
            &&& op_ref(o) == b1_read_of(k) && finished(o)
            &&& o.event.m0 == m
            &&& b1_mem_at(clean, b1_sidx(k, b1_n_events(k))) == m
            &&& o.event.loads == views_footprint(m, b1_args(k), seq![b1_v_next_host()])
        }),
{
    reveal(b1_run_trace_op);
    reveal(b1_contract_of);
    reveal(b1_sidx);
    reveal(b1_srec);
    reveal(b1_st);
    let i = b1_read_at(k);
    lemma_op_at(clean, i);
    lemma_b1_k_host_read();
    lemma_b1_unit_contract(k, 15);
    assert(b1_ev_at(k, 16) == (15nat, 0nat));
    assert(b1_srec(i) == k && b1_st(i) == 16);
    assert(b1_contract_of(16) == b1_k_host_read());
}

/// The event that the emission names has one launch, on the reading host thread.
proof fn lemma_read_event(clean: bool, k: nat)
    requires
        2 <= k <= 3,
    ensures
        event_of(b1_deployment(), b1_run_with(clean), b1_read_of(k)).launches == seq![
            b1_host_read_launch(),
        ],
{
    reveal(b1_contract_of);
    lemma_b1_e_plan(clean, k);
    lemma_b1_unit_contract(k, 15);
    lemma_b1_k_host_read();
    assert(b1_contract_of(16) == b1_k_host_read());
}

/// Of a decode step's events, only the readback writes the host's copy of the token.
proof fn lemma_others_miss(n: nat, j: int, k: nat, m: Mem)
    requires
        2 <= k <= 3,
        1 <= n < 17,
        n != 15,
        0 <= j < b1_contract_of(n).events.len(),
        b1_pt_row_stored(m, 0, k),
    ensures
        views_write_bytes(m, b1_args(k), b1_contract_of(n).events[j].writes).disjoint(
            rooms(b1_args(k), next_host_buf()),
        ),
{
    reveal(writes_buf);
    reveal(rooms);
    let args = b1_args(k);
    let vs = b1_contract_of(n).events[j].writes;
    lemma_args_layout(k);
    lemma_event_count(n);
    if n == 3 {
        lemma_kv_lists();
        assert forall|x: Addr| #[trigger] views_write_bytes(m, args, vs).contains(x) implies !rooms(
            args,
            next_host_buf(),
        ).contains(x) by {
            lemma_b1_kv_write_in_perm(m, k, 0, 2, x);
            if rooms(args, next_host_buf()).contains(x) {
                assert(b1_region(b1_b_next_host(), k).contains(x));
                assert(b1_kind(b1_b_next_host()) == kind_next_host());
            }
        }
    } else if n == 6 && j == 0 {
        let p = |b: BufferId| b == b1_b_scr(0);
        lemma_lists_of_contract_6_event_0();
        lemma_vec_in(m, args, b1_b_scr(0), 2, p);
        lemma_rooms_apart(args, p, next_host_buf());
        reveal(write_in);
    } else {
        lemma_event_free(n, j, m, args);
        lemma_event_bytes(n, j, m, args);
        lemma_rooms_apart(args, written_bufs(n, j), next_host_buf());
    }
}

/// One direct edge is a happens-before chain.
proof fn lemma_edge_hb(d: Deployment, fences: Fences, t: DeviceTrace, i: int, i2: int)
    requires
        0 <= i < t.ops.len() && 0 <= i2 < t.ops.len(),
        hb_edge(d, fences, t.ops[i], t.ops[i2]),
    ensures
        hb(d, fences, t, i, i2),
{
    hide(hb_edge);
    let path = seq![i, i2];
    assert(path.len() == 2 && path[0] == i && path.last() == i2);
}

/// The decode plan orders its readback before the host's read.
proof fn lemma_sync_edge(fences: Fences, a: DeviceOp, o: DeviceOp)
    requires
        a.step == o.step && a.plan == 2 && o.plan == 2 && a.unit == 14 && o.unit == 15 && a.local
            == 0 && o.local == 0,
    ensures
        hb_edge(b1_deployment(), fences, a, o),
{
    reveal(b1_decode_before);
    lemma_b1_deployment();
    assert(b1_deployment().plans[2] == b1_plan_decode());
    assert(b1_deployment().plans[2].sync.contains((14nat, 15nat)));
    // The readback writes the token's host buffer, which the host's read reads: they meet on the
    // host.
    crate::views_any::lemma_b1_unit_cid(2, 14);
    crate::views_any::lemma_b1_unit_cid(2, 15);
    assert(crate::views_any::b1_unit_cid(2, 14) == 15 && crate::views_any::b1_unit_cid(2, 15)
        == 16);
    lemma_b1_k_readback();
    lemma_b1_k_host_read();
    assert(b1_contract_of(15) == b1_k_readback() && b1_contract_of(16) == b1_k_host_read()) by {
        reveal(b1_contract_of);
    }
    assert(writes_buf(15, 0, b1_b_next_host())) by {
        reveal(writes_buf);
    }
    assert(reads_buf(16, 0, b1_b_next_host())) by {
        reveal(reads_buf);
    }
    crate::meet::lemma_b1_share_meets(15, 0, 16, 0, b1_b_next_host());
}

/// The readback's op is event 0 of its unit.
proof fn lemma_op_local(clean: bool, i2: nat)
    requires
        4 <= i2 < 38,
        b1_run_with(clean).trace.ops[i2 as int].unit == 14,
    ensures
        b1_run_with(clean).trace.ops[i2 as int].local == 0,
{
    hide(b1_run_event);
    reveal(b1_run_trace_op);
    reveal(b1_srec);
    lemma_b1_run_with(clean);
}

/// An op of record `k` that is not the readback misses the token's bytes.
proof fn lemma_op_misses(clean: bool, k: nat, i2: nat)
    requires
        2 <= k <= 3,
        4 <= i2 < 38,
        b1_run_with(clean).trace.ops[i2 as int].step == k,
        b1_run_with(clean).trace.ops[i2 as int].unit != 14,
    ensures
        b1_run_with(clean).trace.ops[i2 as int].event.stores.disjoint(
            rooms(b1_args(k), next_host_buf()),
        ),
{
    lemma_op_at(clean, i2);
    lemma_mem_rows(clean, i2, k);
    let a = b1_run_trace_op(clean, i2);
    lemma_others_miss(b1_decode_contract(a.unit).0, a.local as int, k, a.event.m0);
}

/// Every op of a decode record runs the decode plan.
proof fn lemma_op_plan(clean: bool, i2: nat)
    requires
        4 <= i2 < 38,
    ensures
        b1_run_with(clean).trace.ops[i2 as int].plan == 2,
{
    reveal(b1_run_trace_op);
    reveal(b1_srec);
    lemma_b1_run_with(clean);
}

/// The host is an entry of the device table.
proof fn lemma_host()
    ensures
        is_host(b1_deployment().devices, b1_host_dev()),
{
    reveal(b1_deployment);
}

/// A run has 38 ops.
proof fn lemma_op_count(clean: bool)
    ensures
        b1_run_with(clean).trace.ops.len() == 38,
{
    reveal(b1_run_with);
}

/// An op of record `k` that stores into the token's host bytes happens before the host's read.
proof fn lemma_read_after(clean: bool, k: nat, i2: int)
    requires
        2 <= k <= 3,
        0 <= i2 < b1_run_with(clean).trace.ops.len(),
        b1_run_with(clean).trace.ops[i2].step == k,
        !b1_run_with(clean).trace.ops[i2].event.stores.disjoint(rooms(b1_args(k), next_host_buf())),
    ensures
        hb(
            b1_deployment(),
            run_fences(b1_run_with(clean)),
            b1_run_with(clean).trace,
            i2,
            b1_read_at(k) as int,
        ),
{
    let r = b1_run_with(clean);
    let i = b1_read_at(k) as int;
    lemma_op_count(clean);
    lemma_decode_op(clean, i2 as nat);
    lemma_op_plan(clean, i2 as nat);
    if r.trace.ops[i2].unit != 14 {
        lemma_op_misses(clean, k, i2 as nat);
    }
    lemma_read_op(clean, k);
    lemma_op_local(clean, i2 as nat);
    lemma_op_plan(clean, i as nat);
    lemma_sync_edge(run_fences(r), r.trace.ops[i2], r.trace.ops[i]);
    lemma_edge_hb(b1_deployment(), run_fences(r), r.trace, i2, i);
}

/// Op `i` is the op that emission `e` names: it finished, and it loads what `view` reads, from the
/// memory in which `e`'s record ends.
#[verifier::opaque]
pub open spec fn read_op_ok(r: Run, e: Emission, view: View, i: int) -> bool {
    let (o, rec) = (r.trace.ops[i], r.invocations[e.invocation as int]);
    &&& 0 <= i < r.trace.ops.len() && op_ref(o) == e.read && finished(o)
    &&& o.event.m0 == invocation_exit(rec)
    &&& o.event.loads == views_footprint(invocation_exit(rec), rec.args, seq![view])
}

/// Intro for `emission_read` from the op that did the read, launched on host `host`.
proof fn lemma_read_intro(d: Deployment, r: Run, e: Emission, view: View, i: int, l: Launch)
    requires
        read_op_ok(r, e, view, i),
        e.read.step == e.invocation,
        event_of(d, r, e.read).launches == seq![l] && is_host(d.devices, l.device),
        forall|x: Addr| #[trigger]
            view_footprint(
                invocation_exit(r.invocations[e.invocation as int]),
                r.invocations[e.invocation as int].args,
                view,
            ).contains(x) ==> x.device == l.device,
        forall|i2: int|
            0 <= i2 < r.trace.ops.len() && (#[trigger] r.trace.ops[i2]).step == e.invocation
                && !r.trace.ops[i2].event.stores.disjoint(
                view_footprint(
                    invocation_exit(r.invocations[e.invocation as int]),
                    r.invocations[e.invocation as int].args,
                    view,
                ),
            ) ==> hb(d, run_fences(r), r.trace, i2, i),
    ensures
        emission_read(d, r, e, view),
{
    reveal(read_op_ok);
    let vs = seq![view];
    assert(vs[0] == view);
    assert(view_footprint(
        invocation_exit(r.invocations[e.invocation as int]),
        r.invocations[e.invocation as int].args,
        view,
    ).subset_of(r.trace.ops[i].event.loads));
}

/// The host read of decode record `k` is the op its emission names.
proof fn lemma_read_named(clean: bool, k: nat)
    requires
        2 <= k <= 3,
    ensures
        read_op_ok(b1_run_with(clean), b1_emission(k), b1_v_next_host(), b1_read_at(k) as int),
{
    reveal(read_op_ok);
    lemma_b1_e_rec(clean, k);
    lemma_read_op(clean, k);
    lemma_op_count(clean);
}

/// Decode record `k` ends in the memory its readback starts in, with its step's arguments.
proof fn lemma_read_exit(clean: bool, k: nat)
    requires
        2 <= k <= 3,
    ensures
        invocation_exit(b1_run_with(clean).invocations[k as int]) == b1_mem_at(
            clean,
            b1_read_at(k),
        ),
        b1_run_with(clean).invocations[k as int].args == b1_args(k),
{
    reveal(b1_sidx);
    lemma_b1_e_rec(clean, k);
}

/// The token's footprint stays in its buffer, so on the reading host thread.
proof fn lemma_next_room(k: nat, m: Mem)
    requires
        2 <= k <= 3,
    ensures
        view_footprint(m, b1_args(k), b1_v_next_host()).subset_of(
            rooms(b1_args(k), next_host_buf()),
        ),
        forall|x: Addr| #[trigger]
            view_footprint(m, b1_args(k), b1_v_next_host()).contains(x) ==> x.device
                == b1_host_dev(),
{
    reveal(rooms);
    lemma_args_layout(k);
    lemma_vec_in(m, b1_args(k), b1_b_next_host(), 1, next_host_buf());
    reveal(read_in);
}

/// Every op of record `k` that stores into the token's footprint happens before the host's read.
proof fn lemma_read_ordered(clean: bool, k: nat, m: Mem)
    requires
        2 <= k <= 3,
    ensures
        ({
            let r = b1_run_with(clean);
            forall|i2: int|
                0 <= i2 < r.trace.ops.len() && (#[trigger] r.trace.ops[i2]).step == k
                    && !r.trace.ops[i2].event.stores.disjoint(
                    view_footprint(m, b1_args(k), b1_v_next_host()),
                ) ==> hb(b1_deployment(), run_fences(r), r.trace, i2, b1_read_at(k) as int)
        }),
{
    let r = b1_run_with(clean);
    let bytes = view_footprint(m, b1_args(k), b1_v_next_host());
    lemma_next_room(k, m);
    assert forall|i2: int|
        0 <= i2 < r.trace.ops.len() && (#[trigger] r.trace.ops[i2]).step == k
            && !r.trace.ops[i2].event.stores.disjoint(bytes) implies hb(
        b1_deployment(),
        run_fences(r),
        r.trace,
        i2,
        b1_read_at(k) as int,
    ) by {
        lemma_read_after(clean, k, i2);
    }
}

/// **The host read decode record `k`'s token back**: in its own memory, after the copy that stored
/// it there.
pub proof fn lemma_b1_e_read(clean: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        emission_read(b1_deployment(), b1_run_with(clean), b1_emission(k), b1_v_next_host()),
{
    reveal(b1_host_read_launch);
    let i = b1_read_at(k);
    lemma_read_named(clean, k);
    lemma_read_exit(clean, k);
    lemma_read_event(clean, k);
    lemma_next_room(k, b1_mem_at(clean, i));
    lemma_read_ordered(clean, k, b1_mem_at(clean, i));
    lemma_host();
    lemma_read_intro(
        b1_deployment(),
        b1_run_with(clean),
        b1_emission(k),
        b1_v_next_host(),
        i as int,
        b1_host_read_launch(),
    );
}

/// Intro for `emission_backed` when the emission has one element: the exit assert at `via` is a
/// `Stores` literal and one point backs element 0. Stated over parameters so the core's match and
/// inner exists are proved in a small context, away from the literals of the miniature.
pub proof fn lemma_backed_one(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    e: Emission,
    view: View,
    target: TargetName,
    pt: Point,
)
    requires
        0 <= e.invocation as int && (e.invocation as int) < r.invocations.len(),
        r.invocations[e.invocation as int].steps.contains(e.value.step),
        (e.value.step.0 as int) < r.step_graph.steps.len(),
        e.out.len() == (optimized_graph(d).lens)(e.value),
        e.out.len() == 1,
        optimized_graph(d).outputs.contains_key(r.step_graph.steps[e.value.step.0 as int].stage),
        0 < optimized_graph(d).outputs[r.step_graph.steps[e.value.step.0 as int].stage].len(),
        optimized_graph(d).outputs[r.step_graph.steps[e.value.step.0 as int].stage][0]
            == e.value.node,
        e.via < exit_of(d, r, e.invocation as int).len(),
        exit_of(d, r, e.invocation as int)[e.via as int] == (MemAssert::Stores { view, target }),
        target.node == e.value.node,
        point_ok(
            invocation_exit(r.invocations[e.invocation as int]),
            r.invocations[e.invocation as int].args,
            view,
            pt,
        ),
        target_id(
            invocation_exit(r.invocations[e.invocation as int]),
            r.invocations[e.invocation as int].args,
            r.invocations[e.invocation as int].names,
            target,
            pt,
        ) == Some((e.value, 0int)),
        view_scalar(
            cx,
            invocation_exit(r.invocations[e.invocation as int]),
            r.invocations[e.invocation as int].args,
            view,
            pt,
        ) == Some(Scalar::Finite(e.out[0])),
        emission_read(d, r, e, view),
    ensures
        emission_backed(cx, d, r, e),
{
    let k = e.invocation as int;
    let st = r.step_graph.steps[e.value.step.0 as int].stage;
    assert(exists|i: int|
        0 <= i < optimized_graph(d).outputs[st].len() && #[trigger] optimized_graph(
            d,
        ).outputs[st][i] == e.value.node);
    // The match binds `view` and `target` by field access on the exit fact; those terms occur only
    // under the quantifier, so state them as ground terms equal to the parameters.
    let ex = exit_of(d, r, k)[e.via as int];
    assert(ex->Stores_view == view && ex->Stores_target == target);
    assert(emission_read(d, r, e, ex->Stores_view));
    assert forall|el: int| 0 <= el < e.out.len() implies #[trigger] element_backed(
        cx,
        r.invocations[k],
        ex->Stores_view,
        ex->Stores_target,
        e,
        el,
    ) by {
        reveal(element_backed);
        assert(point_ok(
            invocation_exit(r.invocations[k]),
            r.invocations[k].args,
            ex->Stores_view,
            pt,
        ));
    }
}

/// A clean decode record backs its emission: the header facts and one witness point, through
/// `lemma_backed_one`.
pub proof fn lemma_b1_e_backed(clean: bool, k: nat)
    requires
        k == 2 || k == 3,
        !b1_faulted(clean, k),
    ensures
        emission_backed(b1_codecs(), b1_deployment(), b1_run_with(clean), b1_emission(k)),
{
    lemma_b1_e_head(clean, k);
    let pt = lemma_b1_e_wit(clean, k);
    lemma_b1_e_read(clean, k);
    lemma_backed_one(
        b1_codecs(),
        b1_deployment(),
        b1_run_with(clean),
        b1_emission(k),
        b1_v_next_host(),
        b1_t_cur(b1_n_next()),
        pt,
    );
}

/// The header facts `lemma_backed_one` needs about decode record `k`'s emission.
pub proof fn lemma_b1_e_head(clean: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        ({
            let (d, r, e) = (b1_deployment(), b1_run_with(clean), b1_emission(k));
            &&& 0 <= e.invocation as int && (e.invocation as int) < r.invocations.len()
            &&& r.invocations[e.invocation as int].steps.contains(e.value.step)
            &&& (e.value.step.0 as int) < r.step_graph.steps.len()
            &&& e.out.len() == (optimized_graph(d).lens)(e.value)
            &&& e.out.len() == 1
            &&& optimized_graph(d).outputs.contains_key(
                r.step_graph.steps[e.value.step.0 as int].stage,
            )
            &&& 0 < optimized_graph(
                d,
            ).outputs[r.step_graph.steps[e.value.step.0 as int].stage].len()
            &&& optimized_graph(d).outputs[r.step_graph.steps[e.value.step.0 as int].stage][0]
                == e.value.node
            &&& e.via < exit_of(d, r, e.invocation as int).len()
            &&& exit_of(d, r, e.invocation as int)[e.via as int] == (MemAssert::Stores {
                view: b1_v_next_host(),
                target: b1_t_cur(b1_n_next()),
            })
        }),
{
    lemma_b1_e_rec(clean, k);
    lemma_b1_e_graph(k);
    lemma_b1_e_exit(clean, k);
}

/// The witness point facts `lemma_backed_one` needs: at the record's exit memory, the next token's
/// view holds the emitted value at a point naming element 0 of the emitted value.
pub proof fn lemma_b1_e_wit(clean: bool, k: nat) -> (pt: Point)
    requires
        k == 2 || k == 3,
        !b1_faulted(clean, k),
    ensures
        ({
            let (r, e) = (b1_run_with(clean), b1_emission(k));
            let rec = r.invocations[k as int];
            &&& b1_t_cur(b1_n_next()).node == e.value.node
            &&& point_ok(invocation_exit(rec), rec.args, b1_v_next_host(), pt)
            &&& target_id(invocation_exit(rec), rec.args, rec.names, b1_t_cur(b1_n_next()), pt)
                == Some((e.value, 0int))
            &&& view_scalar(b1_codecs(), invocation_exit(rec), rec.args, b1_v_next_host(), pt)
                == Some(Scalar::Finite(e.out[0]))
        }),
{
    let n = b1_sidx(k, b1_n_events(k));
    let m = b1_mem_at(clean, n);
    lemma_b1_e_rec(clean, k);
    let pt = lemma_b1_e_point(clean, n, k);
    lemma_b1_e_target(m, k, b1_n_next(), pt);
    lemma_b1_t_cur(b1_n_next());
    pt
}

/// Every emission of the concrete run is backed: request 1's token in both runs, and request 0's in
/// the clean run.
pub proof fn lemma_b1_rw_emission_backed(clean: bool)
    ensures
        forall|i: int|
            0 <= i < b1_run_with(clean).emitted.len() ==> emission_backed(
                b1_codecs(),
                b1_deployment(),
                b1_run_with(clean),
                #[trigger] b1_run_with(clean).emitted[i],
            ),
{
    lemma_b1_run_with(clean);
    let es = b1_run_with(clean).emitted;
    assert forall|i: int| 0 <= i < es.len() implies emission_backed(
        b1_codecs(),
        b1_deployment(),
        b1_run_with(clean),
        #[trigger] es[i],
    ) by {
        if clean && i == 0 {
            assert(es[i] == b1_emission(2));
            lemma_b1_e_backed(clean, 2);
        } else {
            assert(es[i] == b1_emission(3));
            lemma_b1_e_backed(clean, 3);
        }
    }
}

} // verus!
