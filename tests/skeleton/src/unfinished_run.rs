//! A run with one complete record and a second one still being handed over, which meets
//! `unfinished_physical`: the premise of the cut lemma. So that lemma says something about a run
//! that is under way, not only about finished runs. The two records do not overlap here: record 0
//! has finished when record 1 starts.
//!
//! The plan has no integer fact, the calls hold no token, no part waits on another device, no unit
//! is the host's, and one stream a GPU leaves no two ops unordered. So four parts of the premise
//! hold here because they have nothing to say: `unordered_invocations_disjoint`,
//! `int_carry_ok_through`, `startup_ints_ok` and `completion_reports_truthful`. That a stopped run
//! with integer facts, tokens and host reads can meet them is not shown.
#[cfg(verus_keep_ghost)]
use crate::no_kept_uploads::lemma_cards_kept;
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::run_prefix_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_order_controls::lemma_part_logged;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{lemma_lone_recorded, steps_lone};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::is_joint;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::lemma_safe_from_events;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The run
/// The four bytes of the buffer on GPU 1 and the four on GPU 2.
spec fn half_bytes() -> ISet<Addr> {
    byte_range(cut_base(0), 4).union(byte_range(cut_base(1), 4))
}

/// They are zero, all through the run: an all-reduce adds zeros.
#[verifier::opaque]
spec fn half_mem() -> Mem {
    Mem { bytes: IMap::new(|x: Addr| half_bytes().contains(x), |x: Addr| 0u8) }
}

/// What unit `u` did: an all-reduce loaded and stored both buffers, the kernel touched nothing.
spec fn half_event(u: nat) -> EventExecution {
    let bytes = if u == 1 {
        ISet::empty()
    } else {
        half_bytes()
    };
    EventExecution { m0: half_mem(), m1: half_mem(), loads: bytes, stores: bytes }
}

/// GPU `g` was handed its part of `e`. In record 0 that is every part. In record 1, GPU 1 has the
/// first all-reduce and the kernel, and GPU 2 has both all-reduces, so the second all-reduce lacks
/// GPU 1's part.
spec fn half_handed(e: EventRef, g: nat) -> bool {
    e.step < 2 && e.unit < 3 && e.local == 0 && ((g == 1 && !(e.step == 1 && e.unit == 2)) || (g
        == 2 && e.unit != 1))
}

/// Its place in that GPU's log: the parts were handed over in the plan's order.
spec fn half_place(e: EventRef, g: nat) -> int {
    if g == 1 {
        3 * (e.step as int) + e.unit
    } else {
        2 * (e.step as int) + e.unit / 2
    }
}

/// The event at place `n` of GPU `g`'s log.
spec fn half_at(g: nat, n: int) -> EventRef {
    if g == 1 {
        at((n / 3) as nat, (n % 3) as nat)
    } else {
        at((n / 2) as nat, (2 * (n % 2)) as nat)
    }
}

/// The entry there: one call on the GPU's one stream, no wait, no token.
spec fn half_entry(g: nat, n: int) -> Submission {
    let e = half_at(g, n);
    Submission::Op {
        at: e,
        num: 3 * e.step + e.unit + 1,
        stream: 0,
        sent: seq![cut_call(e.unit, g)],
        staged: None,
        waits: ISet::empty(),
        known: ISet::empty(),
    }
}

/// A record of the plan, with what its three units do.
spec fn half_invocation() -> PlanInvocation {
    PlanInvocation {
        steps: Seq::empty(),
        plan: 0,
        args: cut_args(),
        names: IMap::empty(),
        units: Seq::new(
            3,
            |u: int|
                UnitEvent {
                    args: cut_args(),
                    events: seq![half_event(u as nat)],
                    body_values: IMap::empty(),
                },
        ),
    }
}

/// Op `i` of the trace: record 0's three events, then the first all-reduce of record 1, which GPU 2
/// is still running, and GPU 1's kernel of record 1. The second all-reduce of record 1 has not
/// started everywhere, so it is no op.
spec fn half_op(i: int) -> DeviceOp {
    let u = (i % 3) as nat;
    DeviceOp {
        step: (i / 3) as nat,
        plan: 0,
        unit: u,
        local: 0,
        sent: IMap::new(|l: nat| l < cut_launches(u).len(), |l: nat| cut_call(u, l + 1)),
        staged: None,
        event: half_event(u),
        unfinished: if i == 3 {
            only(dev(2))
        } else {
            ISet::empty()
        },
    }
}

/// The run. It computes no values, so its value graph has no steps. Opaque: read through
/// `lemma_half_parts` and the lemmas on its logs.
#[verifier::opaque]
spec fn half_run() -> Run {
    Run {
        step_graph: StepGraph { steps: Seq::empty(), group: EdgeId(0) },
        invocations: seq![half_invocation(), half_invocation()],
        trace: DeviceTrace { mem0: half_mem(), ops: Seq::new(5, |i: int| half_op(i)) },
        given: cut_given(),
        ..run_of(
            two_logs(
                Seq::new(5, |n: int| half_entry(1, n)),
                Seq::new(4, |n: int| half_entry(2, n)),
            ),
        )
    }
}

// ---------------------------------------------------------------- What the logs and the records
// are
/// The records and the ops.
proof fn lemma_half_parts()
    ensures
        ({
            let r = half_run();
            &&& r.invocations.len() == 2 && r.invocations[0] == half_invocation()
                && r.invocations[1] == half_invocation()
            &&& r.trace.ops.len() == 5 && r.trace.mem0 == half_mem() && r.step_graph.steps.len()
                == 0
            &&& forall|i: int|
                0 <= i < 5 ==> #[trigger] r.trace.ops[i] == half_op(i) && op_ref(r.trace.ops[i])
                    == half_at(1, i)
        }),
{
    reveal(half_run);
}

/// Entry `n` of a GPU's log holds `e` exactly when `e` was handed to it and `n` is its place.
proof fn lemma_half_logged(x: DeviceId, n: int, e: EventRef)
    ensures
        logged(half_run().logs, x, n, e) <==> (x == dev(1) || x == dev(2)) && half_handed(e, x.0)
            && n == half_place(e, x.0),
        logged(half_run().logs, x, n, e) ==> half_run().logs[x][n] == half_entry(x.0, n) && e
            == half_at(x.0, n),
{
    reveal(entry_has);
    reveal(half_run);
    let logs = half_run().logs;
    if x == dev(1) && 0 <= n < 5 {
        assert(logs[x][n] == half_entry(1, n));
    }
    if x == dev(2) && 0 <= n < 4 {
        assert(logs[x][n] == half_entry(2, n));
    }
}

/// Every log entry is one of those, with no token and no wait.
proof fn lemma_half_entry(x: DeviceId, n: int)
    requires
        half_run().logs.contains_key(x),
        0 <= n < half_run().logs[x].len(),
    ensures
        x == dev(1) || x == dev(2),
        half_run().logs[x][n] == half_entry(x.0, n),
        half_handed(half_at(x.0, n), x.0),
        n == half_place(half_at(x.0, n), x.0),
{
    reveal(half_run);
}

/// No call held a token.
proof fn lemma_half_no_token(x: DeviceId, n: int, k: Know)
    ensures
        !knew(half_run(), x, n, k),
{
    if knew(half_run(), x, n, k) {
        lemma_half_entry(x, n);
    }
}

/// The events of the run and their launches.
proof fn lemma_half_events(e: EventRef)
    ensures
        is_event(cut_deployment(), half_run(), e) <==> e.step < 2 && e.unit < 3 && e.local == 0,
        e.step < 2 && e.unit < 3 && e.local == 0 ==> event_of(cut_deployment(), half_run(), e)
            == cut_contract(e.unit).events[0] && cut_deployment().contracts.contains_key(
            plan_unit(cut_deployment(), 0, e.unit as int).contract,
        ),
        !is_host(cut_deployment().devices, dev(1)) && !is_host(cut_deployment().devices, dev(2)),
{
    lemma_cut_units();
    lemma_half_parts();
    let (d, r) = (cut_deployment(), half_run());
    if e.step < 2 {
        assert(r.invocations[e.step as int] == half_invocation());
        if e.unit < 3 {
            assert(r.invocations[e.step as int].units[e.unit as int].events.len() == 1);
            assert(contract_of(d, 0, e.unit as int) == cut_contract(e.unit));
        }
    }
}

/// The participants of unit `u`'s event: both GPUs for an all-reduce, GPU 1 for the kernel.
proof fn lemma_half_who(e: EventRef, x: DeviceId)
    requires
        e.step < 2 && e.unit < 3 && e.local == 0,
    ensures
        parts(cut_deployment(), half_run(), e).contains(x) <==> x == dev(1) || (x == dev(2)
            && e.unit != 1),
{
    lemma_half_events(e);
    let ls = event_of(cut_deployment(), half_run(), e).launches;
    assert(ls == cut_launches(e.unit));
    assert(ls[0].device == dev(1));
    if e.unit != 1 {
        assert(ls[1].device == dev(2));
    }
}

/// The calls GPU `g` was handed for `e` are what the launch there expects.
proof fn lemma_half_calls(e: EventRef, g: nat)
    requires
        half_handed(e, g),
        g == 1 || g == 2,
    ensures
        calls_match_launches(cut_deployment(), half_run(), e, dev(g), seq![cut_call(e.unit, g)]),
{
    reveal(calls_match_launches);
    reveal(sent_matches);
    lemma_half_events(e);
    lemma_half_parts();
    let (d, r) = (cut_deployment(), half_run());
    let l = if g == 2 {
        1int
    } else {
        0int
    };
    assert(event_of(d, r, e).launches == cut_launches(e.unit));
    assert(r.invocations[e.step as int] == half_invocation());
    lemma_cut_launch(e.unit, g);
    lemma_cut_words(e.unit, g, half_mem());
    assert(sent_matches(d, r, e, l, cut_call(e.unit, g)));
}

// ---------------------------------------------------------------- Orders
/// Part `b` waits for part `a` exactly when both were handed to one GPU, `a` first.
spec fn half_waits(a: (EventRef, DeviceId), b: (EventRef, DeviceId)) -> bool {
    &&& a.1 == b.1 && (a.1 == dev(1) || a.1 == dev(2))
    &&& half_handed(a.0, a.1.0) && half_handed(b.0, b.1.0) && ref_lt(a.0, b.0)
}

/// Those are the only waits.
proof fn lemma_half_waits(a: (EventRef, DeviceId), b: (EventRef, DeviceId))
    ensures
        waits_for(half_run().logs, a, b) <==> half_waits(a, b),
        device_order_wait(half_run().logs, a, b) <==> half_waits(a, b),
        stream_wait(half_run().logs, a, b) <==> half_waits(a, b),
{
    reveal(waits_for);
    reveal(wait_kind);
    let logs = half_run().logs;
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(logs, x, n, e) implies logs[x][n] == half_entry(x.0, n) && (x == dev(1) || x == dev(
        2,
    )) && half_handed(e, x.0) && n == half_place(e, x.0) by {
        lemma_half_logged(x, n, e);
    }
    assert(stream_wait(logs, a, b) <==> half_waits(a, b)) by {
        reveal(stream_wait);
        if half_waits(a, b) {
            let (n1, n2) = (half_place(a.0, a.1.0), half_place(b.0, b.1.0));
            lemma_half_logged(a.1, n1, a.0);
            lemma_half_logged(b.1, n2, b.0);
            assert(n1 < n2);
            assert(logged(logs, a.1, n1, a.0) && logged(logs, b.1, n2, b.0));
            assert(entry_stream(logs[a.1][n1]) == entry_stream(logs[a.1][n2]));
        }
    }
    assert(!captured_wait(logs, a, b)) by {
        reveal(captured_wait);
    }
    assert(!device_wait(logs, a, b)) by {
        reveal(device_wait);
    }
    assert(!host_seen_wait(logs, a, b)) by {
        reveal(host_seen_wait);
        assert forall|n: int| 0 <= n < logs[b.1].len() && logs.contains_key(b.1) implies entry_saw(
            #[trigger] logs[b.1][n],
        ) == ISet::<EventRef>::empty() by {
            lemma_half_entry(b.1, n);
        }
    }
}

/// Every op has a part on GPU 1, whose one stream runs them in the trace's order: an earlier op is
/// a fence of a later one.
proof fn lemma_half_fence(i: int, i2: int)
    requires
        0 <= i < 5,
        0 <= i2 < 5,
    ensures
        run_fences(half_run()).contains((half_at(1, i), half_at(1, i2))) <==> i < i2,
{
    reveal(run_fences);
    reveal(submitted_waits);
    let logs = half_run().logs;
    let p = (half_at(1, i), half_at(1, i2));
    if i < i2 {
        lemma_half_waits((p.0, dev(1)), (p.1, dev(1)));
        assert(waits_for(logs, (p.0, dev(1)), (p.1, dev(1))));
    }
    if run_fences(half_run()).contains(p) {
        let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger]
            waits_for(logs, (p.0, x), (p.1, y));
        lemma_half_waits((p.0, x), (p.1, y));
    }
}

/// A direct happens-before edge joins op `a` to op `b` exactly when `a < b`.
proof fn lemma_half_edge(a: int, b: int)
    requires
        0 <= a < 5,
        0 <= b < 5,
    ensures
        hb_edge(
            cut_deployment(),
            run_fences(half_run()),
            half_run().trace.ops[a],
            half_run().trace.ops[b],
        ) <==> a < b,
{
    lemma_half_parts();
    lemma_cut_units();
    lemma_half_fence(a, b);
    let u = half_op(a).unit;
    assert(contract_of(cut_deployment(), 0, u as int) == cut_contract(u));
}

/// One direct edge is happens-before, in any trace.
proof fn lemma_edge_is_hb(d: Deployment, f: Fences, t: DeviceTrace, i: int, i2: int)
    requires
        0 <= i < t.ops.len(),
        0 <= i2 < t.ops.len(),
        hb_edge(d, f, t.ops[i], t.ops[i2]),
    ensures
        hb(d, f, t, i, i2),
{
    let path = seq![i, i2];
    assert(path.len() >= 2 && path[0] == i && path.last() == i2);
}

/// Every step of `path` is a direct happens-before edge. Opaque: the quantifier matches `path[k]`
/// and names `path[k + 1]`, so it feeds itself; only a proof that takes one step opens it.
#[verifier::opaque]
spec fn edges_along(d: Deployment, f: Fences, t: DeviceTrace, path: Seq<int>) -> bool {
    forall|k: int|
        #![trigger path[k]]
        0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]])
}

/// Happens-before, opened: a path of direct edges.
proof fn lemma_hb_path(d: Deployment, f: Fences, t: DeviceTrace, i: int, i2: int) -> (path: Seq<
    int,
>)
    requires
        hb(d, f, t, i, i2),
    ensures
        path.len() >= 2 && path[0] == i && path[path.len() - 1] == i2,
        forall|k: int| 0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len(),
        edges_along(d, f, t, path),
{
    reveal(edges_along);
    choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]))
}

/// In trace `t` a direct edge joins op `a` to op `b` exactly when `a < b`.
#[verifier::opaque]
spec fn edges_are_order(d: Deployment, f: Fences, t: DeviceTrace) -> bool {
    forall|a: int, b: int|
        0 <= a < t.ops.len() && 0 <= b < t.ops.len() ==> (#[trigger] hb_edge(
            d,
            f,
            t.ops[a],
            t.ops[b],
        ) <==> a < b)
}

/// Then a path of edges goes up.
proof fn lemma_order_path_up(d: Deployment, f: Fences, t: DeviceTrace, path: Seq<int>, k: int)
    requires
        edges_are_order(d, f, t),
        edges_along(d, f, t, path),
        forall|j: int| 0 <= j < path.len() ==> 0 <= #[trigger] path[j] < t.ops.len(),
        1 <= k < path.len(),
    ensures
        path[0] < path[k],
    decreases k,
{
    let j = k - 1;
    assert(0 <= path[j] < t.ops.len() && 0 <= path[k] < t.ops.len());
    assert(hb_edge(d, f, t.ops[path[j]], t.ops[path[j + 1]])) by {
        reveal(edges_along);
    }
    assert(path[j] < path[k]) by {
        reveal(edges_are_order);
    }
    if k > 1 {
        lemma_order_path_up(d, f, t, path, j);
    }
}

/// And `i` happens before `i2` exactly when `i < i2`.
proof fn lemma_order_hb(d: Deployment, f: Fences, t: DeviceTrace, i: int, i2: int)
    requires
        edges_are_order(d, f, t),
        0 <= i < t.ops.len(),
        0 <= i2 < t.ops.len(),
    ensures
        hb(d, f, t, i, i2) <==> i < i2,
{
    if i < i2 {
        assert(hb_edge(d, f, t.ops[i], t.ops[i2])) by {
            reveal(edges_are_order);
        }
        lemma_edge_is_hb(d, f, t, i, i2);
    }
    if hb(d, f, t, i, i2) {
        let path = lemma_hb_path(d, f, t, i, i2);
        lemma_order_path_up(d, f, t, path, path.len() - 1);
    }
}

/// The run's five ops are in that order.
proof fn lemma_half_edges()
    ensures
        half_run().trace.ops.len() == 5,
        edges_are_order(cut_deployment(), run_fences(half_run()), half_run().trace),
{
    let (d, f, t) = (cut_deployment(), run_fences(half_run()), half_run().trace);
    assert(t.ops.len() == 5) by {
        lemma_half_parts();
    }
    assert forall|a: int, b: int| 0 <= a < t.ops.len() && 0 <= b < t.ops.len() implies (
    #[trigger] hb_edge(d, f, t.ops[a], t.ops[b]) <==> a < b) by {
        lemma_half_edge(a, b);
    }
    reveal(edges_are_order);
}

/// So the trace is ordered: `i` happens before `i2` exactly when `i < i2`.
proof fn lemma_half_hb(i: int, i2: int)
    requires
        0 <= i < 5,
        0 <= i2 < 5,
    ensures
        hb(cut_deployment(), run_fences(half_run()), half_run().trace, i, i2) <==> i < i2,
{
    lemma_half_edges();
    lemma_order_hb(cut_deployment(), run_fences(half_run()), half_run().trace, i, i2);
}

/// So nothing races: no two different ops are unordered.
proof fn lemma_half_apart()
    ensures
        contracts_apart(cut_deployment(), half_run()),
{
    reveal(contracts_apart);
    lemma_half_parts();
    let (d, r) = (cut_deployment(), half_run());
    assert forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() implies !#[trigger] ops_unordered(
        d,
        r,
        i,
        i2,
    ) by {
        lemma_half_hb(i, i2);
        lemma_half_hb(i2, i);
    }
}

/// A part of the run touches its own GPU only: no launch has a peer.
proof fn lemma_half_touch(e: EventRef, x: DeviceId)
    requires
        e.step < 2 && e.unit < 3 && e.local == 0,
    ensures
        touches(cut_deployment(), half_run(), e, x) == only(x),
        half_run().invocations[e.step as int].plan == 0
            && half_run().invocations[e.step as int].args == cut_args(),
{
    let (d, r) = (cut_deployment(), half_run());
    lemma_half_events(e);
    lemma_half_parts();
    assert(r.invocations[e.step as int] == half_invocation());
    assert(event_of(d, r, e).launches == cut_launches(e.unit));
    assert(touches(d, r, e, x) =~= only(x));
}

/// Two parts that need an order are on one GPU: no launch has a peer, and the plan's buffers are
/// all on GPUs.
proof fn lemma_half_meet(a: (EventRef, DeviceId), b: (EventRef, DeviceId))
    requires
        a.0.step < 2 && a.0.unit < 3 && a.0.local == 0,
        b.0.step < 2 && b.0.unit < 3 && b.0.local == 0,
        order_meet(cut_deployment(), half_run(), a, b),
    ensures
        a.1 == b.1,
{
    lemma_half_touch(a.0, a.1);
    lemma_half_touch(b.0, b.1);
    lemma_cut_order_meet(half_run(), a, b);
}

/// A part handed to a GPU after another has a path of waits from it.
proof fn lemma_half_part_path(a: (EventRef, DeviceId), b: (EventRef, DeviceId))
    requires
        half_waits(a, b),
    ensures
        part_path(half_run().logs, a, b),
{
    lemma_half_waits(a, b);
    lemma_one_step(half_run().logs, a, b);
}

/// The waits cover the plan's order: an event that is fully handed over has a part on GPU 1, whose
/// one stream has every event before it in the plan first.
proof fn lemma_half_plan_edges()
    ensures
        plan_edges_logged(cut_deployment(), half_run()),
{
    reveal(plan_edges_logged);
    let (d, r) = (cut_deployment(), half_run());
    lemma_half_parts();
    lemma_cut_units();
    assert forall|e1: EventRef, e2: EventRef| #[trigger]
        plan_edge(d, r, e1, e2) && fully_logged(d, r, e2) implies fence_chain(
        run_fences(r),
        e1,
        e2,
    ) by {
        lemma_half_events(e1);
        lemma_half_events(e2);
        assert(contract_of(d, 0, e2.unit as int) == cut_contract(e2.unit));
        assert(e1.unit < e2.unit);
        lemma_half_who(e2, dev(1));
        assert(half_handed(e2, 1)) by {
            reveal(fully_logged);
            assert(parts(d, r, e2).contains(dev(1)));
            let n = choose|n: int| #[trigger] logged(r.logs, dev(1), n, e2);
            lemma_half_logged(dev(1), n, e2);
        }
        let (i, i2) = (half_place(e1, 1), half_place(e2, 1));
        assert(half_at(1, i) == e1 && half_at(1, i2) == e2);
        lemma_half_fence(i, i2);
        lemma_fence_chain_one(run_fences(r), e1, e2);
    }
}

/// Two parts of ordered ops that may meet are joined by a path of waits.
proof fn lemma_half_joined(i: int, i2: int, d1: DeviceId, d2: DeviceId)
    requires
        0 <= i < i2 < 5,
        parts(cut_deployment(), half_run(), half_at(1, i)).contains(d1),
        parts(cut_deployment(), half_run(), half_at(1, i2)).contains(d2),
        order_meet(cut_deployment(), half_run(), (half_at(1, i), d1), (half_at(1, i2), d2)),
    ensures
        part_path(half_run().logs, (half_at(1, i), d1), (half_at(1, i2), d2)),
{
    let (a, b) = (half_at(1, i), half_at(1, i2));
    lemma_half_who(a, d1);
    lemma_half_who(b, d2);
    lemma_half_meet((a, d1), (b, d2));
    lemma_half_part_path((a, d1), (b, d2));
}

/// The waits order every pair of parts that may meet.
proof fn lemma_half_parts_waited()
    ensures
        ordered_parts_have_waits(cut_deployment(), half_run()),
{
    reveal(ordered_parts_have_waits);
    lemma_half_parts();
    let (d, r) = (cut_deployment(), half_run());
    assert(run_fences(r) == submitted_waits(r.logs)) by {
        reveal(run_fences);
    }
    assert forall|i: int, i2: int, d1: DeviceId, d2: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] hb(
            d,
            submitted_waits(r.logs),
            r.trace,
            i,
            i2,
        ) && parts(d, r, op_ref(r.trace.ops[i])).contains(d1) && parts(
            d,
            r,
            op_ref(r.trace.ops[i2]),
        ).contains(d2) && part_logged(r.logs, (op_ref(r.trace.ops[i]), d1)) && part_logged(
            r.logs,
            (op_ref(r.trace.ops[i2]), d2),
        ) && #[trigger] order_meet(
            d,
            r,
            (op_ref(r.trace.ops[i]), d1),
            (op_ref(r.trace.ops[i2]), d2),
        ) implies part_path(
        r.logs,
        (op_ref(r.trace.ops[i]), d1),
        (op_ref(r.trace.ops[i2]), d2),
    ) by {
        lemma_half_hb(i, i2);
        lemma_half_joined(i, i2, d1, d2);
    }
}

/// Every fence points forward.
proof fn lemma_half_forward()
    ensures
        fences_forward(half_run()),
{
    reveal(run_fences);
    reveal(submitted_waits);
    let logs = half_run().logs;
    assert forall|e: EventRef, e2: EventRef| #[trigger]
        run_fences(half_run()).contains((e, e2)) implies ref_lt(e, e2) by {
        let p = (e, e2);
        let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger]
            waits_for(logs, (p.0, x), (p.1, y));
        lemma_half_waits((e, x), (e2, y));
    }
}

// ---------------------------------------------------------------- The submission rules
/// Every entry made so far is right.
proof fn lemma_half_submitted()
    ensures
        submitted_launches_ok(cut_deployment(), half_run()),
{
    lemma_half_parts();
    let (d, r) = (cut_deployment(), half_run());
    assert forall|x: DeviceId, n: int|
        #![trigger r.logs[x][n]]
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies {
        let e = half_at(x.0, n);
        &&& r.logs[x][n] == half_entry(x.0, n)
        &&& is_event(d, r, e) && parts(d, r, e).contains(x) && calls_match_launches(
            d,
            r,
            e,
            x,
            seq![cut_call(e.unit, x.0)],
        )
        &&& d.contracts.contains_key(plan_unit(d, 0, e.unit as int).contract) && plan_unit(
            d,
            0,
            e.unit as int,
        ).stream == 0
        &&& r.invocations[e.step as int].plan == 0
    } by {
        let e = half_at(x.0, n);
        lemma_half_entry(x, n);
        lemma_half_events(e);
        lemma_half_who(e, x);
        lemma_half_calls(e, x.0);
        assert(d.plans[0].units[e.unit as int].stream == 0);
    }
}

/// Once each, in order; no waits, no tokens, no replay.
proof fn lemma_half_logs_ok()
    ensures
        submissions_at_most_once(half_run()),
        logs_ordered(half_run()),
        tokens_ok(half_run()),
        waits_named(cut_deployment(), half_run()),
        waits_backed_by_tokens(cut_deployment(), half_run()),
        replays_match(cut_deployment(), half_run()),
{
    let r = half_run();
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger] logged(r.logs, x, n, e) implies (x
        == dev(1) || x == dev(2)) && half_handed(e, x.0) && n == half_place(e, x.0) by {
        lemma_half_logged(x, n, e);
    }
    assert forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies #[trigger] r.logs[x][n]
        == half_entry(x.0, n) by {
        lemma_half_entry(x, n);
    }
    assert forall|x: DeviceId, n: int, k: Know| !#[trigger] knew(r, x, n, k) by {
        lemma_half_no_token(x, n, k);
    }
    assert(submissions_at_most_once(r)) by {
        reveal(submissions_at_most_once);
    }
    assert(logs_ordered(r)) by {
        reveal(logs_ordered);
    }
    assert(tokens_ok(r)) by {
        reveal(tokens_ok);
        assert forall|x: DeviceId, n: int, n2: int|
            r.logs.contains_key(x) && 0 <= n < n2 < r.logs[x].len() implies entry_num(
            #[trigger] r.logs[x][n],
        ) < entry_num(#[trigger] r.logs[x][n2]) by {
            lemma_half_entry(x, n);
            lemma_half_entry(x, n2);
        }
    }
    reveal(waits_named);
    reveal(waits_backed_by_tokens);
    reveal(replays_match);
    reveal(replay_ok);
}

/// Nothing is uploaded and no work is the host's.
proof fn lemma_half_no_host()
    ensures
        uploads_staged(cut_deployment(), half_run()),
        slots_kept(cut_deployment(), half_run()),
        host_order_ok(cut_deployment(), half_run()),
        host_waits_ran(cut_deployment(), half_run()),
        host_parts_logged(cut_deployment(), half_run()),
{
    lemma_half_parts();
    let (d, r) = (cut_deployment(), half_run());
    assert forall|e: EventRef| !#[trigger] is_upload(d, r, e) || !is_event(d, r, e) by {
        reveal(is_upload);
        lemma_half_events(e);
    }
    assert forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies #[trigger] r.logs[x][n]
        == half_entry(x.0, n) && !staged_at(r, x, n) by {
        lemma_half_entry(x, n);
    }
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger] logged(r.logs, x, n, e) implies (x
        == dev(1) || x == dev(2)) && 0 <= n < r.logs[x].len() && r.logs.contains_key(x) by {
        lemma_half_logged(x, n, e);
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId|
        !#[trigger] knew_done(r, x, n, e, y) by {
        reveal(knew_done);
        assert forall|k: Know| !#[trigger] knew(r, x, n, k) by {
            lemma_half_no_token(x, n, k);
        }
    }
    assert forall|i: int| 0 <= i < 5 implies !op_on_host(d, #[trigger] r.trace.ops[i]) by {
        reveal(op_on_host);
        lemma_half_events(half_at(1, i));
    }
    assert(uploads_staged(d, r)) by {
        reveal(uploads_staged);
    }
    assert(slots_kept(d, r)) by {
        reveal(slots_kept);
    }
    lemma_half_events(at(0, 0));
    reveal(host_order_ok);
    reveal(host_waits_ran);
    reveal(host_parts_logged);
    assert forall|i: int, x: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(
            x,
        ) implies !is_host(d.devices, x) by {
        lemma_half_who(half_at(1, i), x);
    }
}

/// All-reduces run in one order on both GPUs: each GPU's log has them in the plan's order.
proof fn lemma_half_comm()
    ensures
        comm_ordered(cut_deployment(), half_run()),
{
    reveal(comm_ordered);
    let (d, r) = (cut_deployment(), half_run());
    assert forall|e1: EventRef, e2: EventRef, y: DeviceId|
        #![trigger parts(d, r, e1).contains(y), parts(d, r, e2).contains(y)]
        ref_lt(e1, e2) && is_event(d, r, e1) && is_event(d, r, e2) && comm_of(d, r, e1) is Some
            && comm_of(d, r, e1) == comm_of(d, r, e2) && parts(d, r, e1).contains(y) && parts(
            d,
            r,
            e2,
        ).contains(y) && !is_host(d.devices, y) && part_logged(r.logs, (e2, y)) implies part_logged(
        r.logs,
        (e1, y),
    ) && call_path(r.logs, (e1, y), (e2, y)) by {
        lemma_half_events(e1);
        lemma_half_events(e2);
        lemma_half_who(e1, y);
        lemma_half_part_logged(e1, y);
        lemma_half_part_logged(e2, y);
        lemma_half_waits((e1, y), (e2, y));
        lemma_stream_calls(r.logs, (e1, y), (e2, y));
    }
}

/// A part is in a log exactly when it was handed over.
proof fn lemma_half_part_logged(e: EventRef, x: DeviceId)
    ensures
        part_logged(half_run().logs, (e, x)) <==> (x == dev(1) || x == dev(2)) && half_handed(
            e,
            x.0,
        ),
{
    reveal(part_logged);
    let logs = half_run().logs;
    if (x == dev(1) || x == dev(2)) && half_handed(e, x.0) {
        lemma_half_logged(x, half_place(e, x.0), e);
        lemma_part_logged(logs, (e, x), half_place(e, x.0));
    }
    assert forall|n: int| #[trigger] logged(logs, x, n, e) implies (x == dev(1) || x == dev(2))
        && half_handed(e, x.0) by {
        lemma_half_logged(x, n, e);
    }
}

/// The one part that is logged while its event has no op yet: GPU 2's of record 1's second
/// all-reduce.
proof fn lemma_half_early(e: EventRef, x: DeviceId)
    requires
        part_logged(half_run().logs, (e, x)) && is_event(cut_deployment(), half_run(), e)
            && !op_present(half_run(), e),
    ensures
        e == at(1, 2) && x == dev(2),
{
    lemma_half_part_logged(e, x);
    if e != at(1, 2) {
        lemma_half_present(e);
    }
}

/// It waits for the ops of the other record that ran on its GPU.
proof fn lemma_half_waits_other(e: EventRef, x: DeviceId, i: int)
    requires
        part_logged(half_run().logs, (e, x)) && is_event(cut_deployment(), half_run(), e)
            && !op_present(half_run(), e),
        0 <= i < half_run().trace.ops.len(),
        half_run().trace.ops[i].step != e.step,
    ensures
        forall|y: DeviceId|
            parts(cut_deployment(), half_run(), op_ref(half_run().trace.ops[i])).contains(y)
                && #[trigger] order_meet(
                cut_deployment(),
                half_run(),
                (op_ref(half_run().trace.ops[i]), y),
                (e, x),
            ) ==> !part_logged(half_run().logs, (op_ref(half_run().trace.ops[i]), y)) || part_path(
                half_run().logs,
                (op_ref(half_run().trace.ops[i]), y),
                (e, x),
            ),
{
    let (d, r) = (cut_deployment(), half_run());
    lemma_half_early(e, x);
    lemma_half_parts();
    let a = half_at(1, i);
    assert forall|y: DeviceId|
        parts(d, r, a).contains(y) && #[trigger] order_meet(d, r, (a, y), (e, x)) implies part_path(
        r.logs,
        (a, y),
        (e, x),
    ) by {
        lemma_half_who(a, y);
        lemma_half_meet((a, y), (e, x));
        lemma_half_part_path((a, y), (e, x));
    }
}

/// And for the ops of its own record that the plan puts before it.
proof fn lemma_half_waits_own(e: EventRef, x: DeviceId, i: int)
    requires
        part_logged(half_run().logs, (e, x)) && is_event(cut_deployment(), half_run(), e)
            && !op_present(half_run(), e),
        0 <= i < half_run().trace.ops.len(),
        half_run().trace.ops[i].step == e.step && plan_ordered(
            cut_deployment(),
            half_run(),
            e,
            op_ref(half_run().trace.ops[i]),
        ),
    ensures
        forall|y: DeviceId|
            parts(cut_deployment(), half_run(), op_ref(half_run().trace.ops[i])).contains(y)
                && #[trigger] order_meet(
                cut_deployment(),
                half_run(),
                (op_ref(half_run().trace.ops[i]), y),
                (e, x),
            ) ==> !part_logged(half_run().logs, (op_ref(half_run().trace.ops[i]), y)) || part_path(
                half_run().logs,
                (op_ref(half_run().trace.ops[i]), y),
                (e, x),
            ),
{
    let (d, r) = (cut_deployment(), half_run());
    lemma_half_early(e, x);
    lemma_half_parts();
    let a = half_at(1, i);
    assert forall|y: DeviceId|
        parts(d, r, a).contains(y) && #[trigger] order_meet(d, r, (a, y), (e, x)) && part_logged(
            r.logs,
            (a, y),
        ) implies part_path(r.logs, (a, y), (e, x)) by {
        lemma_half_who(a, y);
        lemma_half_part_logged(a, y);
        lemma_cut_order_meet(r, (a, y), (e, x));
        lemma_half_events(a);
        lemma_half_events(e);
        assert(touches(d, r, a, y) =~= only(y));
        assert(touches(d, r, e, x) =~= only(x));
        lemma_half_part_path((a, y), (e, x));
    }
}

/// Every op names its event.
proof fn lemma_half_names()
    ensures
        ops_name_events(half_run()),
{
    lemma_half_parts();
    reveal(ops_name_events);
    assert(half_invocation().units[0].events.len() == 1 && half_invocation().units[1].events.len()
        == 1 && half_invocation().units[2].events.len() == 1);
}

/// Five ops, five events. The early part, GPU 2's of record 1's second all-reduce, waits for
/// everything of record 0 that ran on GPU 2, and for record 1's first all-reduce, which the plan
/// puts before it.
proof fn lemma_half_ops()
    ensures
        ops_name_events(half_run()),
        early_parts_apart(cut_deployment(), half_run()),
{
    lemma_half_names();
    let (d, r) = (cut_deployment(), half_run());
    reveal(early_parts_apart);
    assert forall|e: EventRef, x: DeviceId, i: int|
        #![trigger part_logged(r.logs, (e, x)), r.trace.ops[i]]
        part_logged(r.logs, (e, x)) && is_event(d, r, e) && !op_present(r, e) && 0 <= i
            < r.trace.ops.len() && r.trace.ops[i].step != e.step implies event_write_bytes(
        d,
        r,
        e,
    ).disjoint(contract_consults(d, r, i)) || forall|y: DeviceId|
        parts(d, r, op_ref(r.trace.ops[i])).contains(y) && #[trigger] order_meet(
            d,
            r,
            (op_ref(r.trace.ops[i]), y),
            (e, x),
        ) ==> !part_logged(r.logs, (op_ref(r.trace.ops[i]), y)) || part_path(
            r.logs,
            (op_ref(r.trace.ops[i]), y),
            (e, x),
        ) || part_path(r.logs, (e, x), (op_ref(r.trace.ops[i]), y)) by {
        lemma_half_waits_other(e, x, i);
    }
    assert forall|e: EventRef, x: DeviceId, i: int|
        #![trigger part_logged(r.logs, (e, x)), r.trace.ops[i]]
        part_logged(r.logs, (e, x)) && is_event(d, r, e) && !op_present(r, e) && 0 <= i
            < r.trace.ops.len() && r.trace.ops[i].step == e.step && plan_ordered(
            d,
            r,
            e,
            op_ref(r.trace.ops[i]),
        ) implies event_write_bytes(d, r, e).disjoint(contract_consults(d, r, i)) || forall|
        y: DeviceId,
    |
        parts(d, r, op_ref(r.trace.ops[i])).contains(y) && #[trigger] order_meet(
            d,
            r,
            (op_ref(r.trace.ops[i]), y),
            (e, x),
        ) ==> !part_logged(r.logs, (op_ref(r.trace.ops[i]), y)) || part_path(
            r.logs,
            (op_ref(r.trace.ops[i]), y),
            (e, x),
        ) || part_path(r.logs, (e, x), (op_ref(r.trace.ops[i]), y)) by {
        lemma_half_waits_own(e, x, i);
    }
}

/// Every event has its op but record 1's second all-reduce.
proof fn lemma_half_present(e: EventRef)
    requires
        e.step < 2 && e.unit < 3 && e.local == 0,
        e != at(1, 2),
    ensures
        op_present(half_run(), e),
{
    reveal(op_present);
    lemma_half_parts();
    let i = 3 * e.step + e.unit;
    assert(half_at(1, i as int) == e);
    assert(op_ref(half_run().trace.ops[i as int]) == e);
}

/// **Every submission rule holds** of what was handed over.
proof fn lemma_half_rules()
    ensures
        submission_prefix_rules(cut_deployment(), half_run()),
{
    reveal(submission_prefix_rules);
    lemma_half_submitted();
    lemma_half_logs_ok();
    lemma_half_comm();
    lemma_half_no_host();
    lemma_half_plan_edges();
    lemma_half_parts_waited();
    lemma_half_forward();
    lemma_half_ops();
    lemma_cards_kept(cut_deployment(), half_run());
}

// ---------------------------------------------------------------- Records and memory
/// Both records have the plan's arguments, which fit its frame at addresses of their own, in the
/// memory the run was given.
proof fn lemma_half_args()
    ensures
        invocations_args_ok(cut_deployment(), half_run()),
        buffers_aligned_in_allocations(cut_deployment(), half_run()),
        args_ok(cut_deployment(), 0, cut_args()),
{
    lemma_half_parts();
    lemma_cut_record_args(half_invocation());
    lemma_cut_addresses(half_run());
    assert(half_run().given == cut_given()) by {
        reveal(half_run);
    }
    lemma_cut_given(half_run());
}

/// Record 0 is complete: every part of it was handed over, every event has an op, and every op
/// finished.
proof fn lemma_half_complete()
    ensures
        invocations_complete(cut_deployment(), half_run(), 0),
        !invocations_complete(cut_deployment(), half_run(), 1),
{
    reveal(invocations_complete);
    lemma_half_parts();
    let (d, r) = (cut_deployment(), half_run());
    assert(half_invocation().units[0].events.len() == 1 && half_invocation().units[1].events.len()
        == 1 && half_invocation().units[2].events.len() == 1);
    assert forall|k2: int, u: int, j: int, x: DeviceId|
        0 <= k2 <= 0 && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= j
            < r.invocations[k2].units[u].events.len() && #[trigger] parts(
            d,
            r,
            EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
        ).contains(x) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }) by {
        let e = at(0, u as nat);
        lemma_half_who(e, x);
        lemma_half_logged(x, half_place(e, x.0), e);
    }
    assert forall|k2: int, u: int, j: int|
        0 <= k2 <= 0 && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= j
            < r.invocations[k2].units[u].events.len() implies #[trigger] has_op(r, k2, u, j) by {
        reveal(has_op);
        assert(r.trace.ops[u] == half_op(u));
        assert(r.trace.ops[u].step == k2);
    }
    let e = at(1, 2);
    lemma_half_who(e, dev(1));
    assert forall|n: int| !#[trigger] logged(r.logs, dev(1), n, e) by {
        lemma_half_logged(dev(1), n, e);
    }
    assert(parts(
        d,
        r,
        EventRef { step: 1int as nat, unit: 2int as nat, local: 0int as nat },
    ).contains(dev(1)));
}

/// Applying one of the run's events leaves memory as it is.
proof fn lemma_half_still(u: nat)
    ensures
        apply(half_mem(), half_event(u)) == half_mem(),
        same_outside(half_mem(), half_mem(), half_event(u).stores),
{
    reveal(half_mem);
    assert(apply(half_mem(), half_event(u)).bytes =~= half_mem().bytes);
}

/// The records are the plan's, and record 0 replays its ops.
proof fn lemma_half_run_wf()
    ensures
        run_wf_through(cut_deployment(), half_run(), 0),
        device_trace_ops_wf(cut_deployment(), half_run().trace),
{
    reveal(run_wf_through);
    reveal(names_below_later);
    lemma_half_parts();
    lemma_cut_units();
    let (d, r) = (cut_deployment(), half_run());
    assert(half_invocation().units.len() == 3);
    assert(invocations_ok_through(d, r, 0)) by {
        reveal(invocations_ok_through);
        assert(invocation_shape_ok(d, half_invocation()));
        assert forall|k: int, s: StepId| !#[trigger] in_invocation(r, k, s) by {
            if 0 <= k < 2 {
                assert(r.invocations[k] == half_invocation());
            }
        }
        assert(steps_lone(r.step_graph)) by {
            reveal(steps_lone);
        }
        lemma_lone_recorded(optimized_graph(d), r);
    }
    assert(invocations_replay_through(d, r, 0)) by {
        reveal(invocations_replay_through);
        assert(invocation_entry(r.invocations[0]) == half_mem());
        assert forall|i: int|
            #![trigger r.trace.ops[i]]
            0 <= i < r.trace.ops.len() && r.trace.ops[i].step <= 0 implies {
            let e =
                r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events[r.trace.ops[i].local as int];
            e == half_event(i as nat) && r.trace.ops[i].event == half_event(i as nat) && e.m1
                == apply(e.m0, r.trace.ops[i].event)
        } by {
            assert(r.trace.ops[i] == half_op(i));
            lemma_half_still(i as nat);
        }
    }
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies op_in_plan(
        d,
        #[trigger] r.trace.ops[i],
    ) by {
        let u = half_op(i).unit;
        assert(contract_of(d, 0, u as int) == cut_contract(u));
    }
}

/// An all-reduce's read views cover both buffers, and so do its write views.
proof fn lemma_half_covers(b: nat, x: Addr)
    requires
        b < 2,
        byte_range(cut_base(b), 4).contains(x),
    ensures
        views_footprint(half_mem(), cut_args(), cut_contract(0).events[0].reads).contains(x),
        views_write_bytes(half_mem(), cut_args(), cut_contract(0).events[0].writes).contains(x),
{
    // Which bytes a view covers is `lemma_half_view`'s; here it only has to be one of the event's
    // views.
    hide(view_footprint);
    let (e, m, args) = (cut_contract(0).events[0], half_mem(), cut_args());
    lemma_half_view(b);
    assert(e.reads[b as int] == ex_view(b, false) && e.writes[b as int] == ex_view(b, true));
    assert(view_footprint(m, args, e.reads[b as int]).contains(x));
    assert(view_write_bytes(m, args, e.writes[b as int]).contains(x));
}

/// Each view is its buffer's four bytes.
proof fn lemma_half_view(b: nat)
    requires
        b < 2,
    ensures
        view_footprint(half_mem(), cut_args(), ex_view(b, false)) == byte_range(cut_base(b), 4),
        view_write_bytes(half_mem(), cut_args(), ex_view(b, true)) == byte_range(cut_base(b), 4),
{
    lemma_cut_record_args(half_invocation());
    lemma_cut_view(cut_args(), half_mem(), b, false);
    lemma_cut_view(cut_args(), half_mem(), b, true);
    lemma_cut_buffer(cut_args(), b);
}

/// Every op stayed inside its contract's event.
proof fn lemma_half_event_ok(u: nat)
    requires
        u < 3,
    ensures
        event_ok(cut_contract(u).events[0], cut_args(), half_event(u)),
        event_partial_ok(cut_contract(u).events[0], cut_args(), half_event(u)),
{
    lemma_half_still(u);
    if u != 1 {
        let (e, m, args) = (cut_contract(u).events[0], half_mem(), cut_args());
        assert(e.reads == cut_contract(0).events[0].reads && e.writes == cut_contract(
            0,
        ).events[0].writes);
        assert forall|x: Addr| half_bytes().contains(x) implies #[trigger] views_footprint(
            m,
            args,
            e.reads,
        ).contains(x) by {
            lemma_half_covers(
                if byte_range(cut_base(0), 4).contains(x) {
                    0
                } else {
                    1
                },
                x,
            );
        }
        assert forall|x: Addr| half_bytes().contains(x) implies #[trigger] views_write_bytes(
            m,
            args,
            e.writes,
        ).contains(x) by {
            lemma_half_covers(
                if byte_range(cut_base(0), 4).contains(x) {
                    0
                } else {
                    1
                },
                x,
            );
        }
    }
}

/// Each operation of the half run leaves every byte it does not store.
proof fn lemma_half_wf_dev()
    ensures
        back_to_back(cut_deployment(), half_run()),
        host_back_to_back(cut_deployment(), half_run()),
        unfinished_in_parts(cut_deployment(), half_run()),
{
    lemma_half_parts();
    let (d, r) = (cut_deployment(), half_run());
    assert(unfinished_in_parts(d, r)) by {
        reveal(unfinished_in_parts);
    }
    assert(back_to_back(d, r) && host_back_to_back(d, r)) by {
        reveal(back_to_back);
        reveal(host_back_to_back);
        assert forall|i: int| 0 <= i < 5 implies same_outside(
            (#[trigger] r.trace.ops[i]).event.m0,
            r.trace.ops[i].event.m1,
            r.trace.ops[i].event.stores,
        ) by {
            lemma_half_still(half_op(i).unit);
        }
    }
}

/// Every wait of one device's order names an operation that ran before.
proof fn lemma_half_waits_ran()
    ensures
        device_waits_ran(cut_deployment(), half_run()),
{
    lemma_half_parts();
    let (d, r) = (cut_deployment(), half_run());
    assert(device_waits_ran(d, r)) by {
        reveal(device_waits_ran);
        assert forall|i2: int, e: EventRef, d1: DeviceId, d2: DeviceId|
            0 <= i2 < r.trace.ops.len() && !is_host(d.devices, d1) && !is_host(d.devices, d2)
                && #[trigger] device_order_wait(
                r.logs,
                (e, d1),
                (op_ref(r.trace.ops[i2]), d2),
            ) implies exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(d1) by {
            lemma_half_waits((e, d1), (op_ref(r.trace.ops[i2]), d2));
            assert(r.trace.ops[i2] == half_op(i2));
            let j: int = if e.step == 0 {
                e.unit as int
            } else {
                3 + e.unit as int
            };
            assert(0 <= j < i2);
            assert(r.trace.ops[j] == half_op(j));
            assert(op_ref(r.trace.ops[j]) == e);
            assert(device_order_wait(
                r.logs,
                (op_ref(r.trace.ops[j]), d1),
                (op_ref(r.trace.ops[i2]), d2),
            ));
        }
    }
}

/// No token of the half run says that a launch is done.
proof fn lemma_half_known()
    ensures
        completion_reports_truthful(cut_deployment(), half_run()),
{
    lemma_half_parts();
    let (d, r) = (cut_deployment(), half_run());
    assert(completion_reports_truthful(d, r)) by {
        reveal(completion_reports_truthful);
        reveal(knew_done);
        assert forall|x: DeviceId, n: int, k: Know| !#[trigger] knew(r, x, n, k) by {
            lemma_half_no_token(x, n, k);
        }
    }
}

// ---------------------------------------------------------------- The device rows
/// What the devices did fits what they were handed and in which order.
proof fn lemma_half_rows()
    ensures
        device_trace_wf_ok(cut_deployment(), half_run()),
        host_back_to_back(cut_deployment(), half_run()),
        back_to_back(cut_deployment(), half_run()),
        device_ran_logged_calls(cut_deployment(), half_run()),
        staged_ops_ok(cut_deployment(), half_run()),
        device_respects_waits(cut_deployment(), half_run()),
        completion_reports_truthful(cut_deployment(), half_run()),
        ops_in_events(cut_deployment(), half_run()),
        host_built_physical_ok(cut_deployment(), half_run()),
{
    reveal(ops_in_events);
    lemma_half_parts();
    let (d, r) = (cut_deployment(), half_run());
    lemma_half_wf_dev();
    lemma_half_launches();
    assert forall|i: int, i2: int, d1: DeviceId, d2: DeviceId|
        0 <= i < 5 && 0 <= i2 < 5 && #[trigger] device_order_wait(
            r.logs,
            (op_ref(r.trace.ops[i]), d1),
            (op_ref(r.trace.ops[i2]), d2),
        ) implies i < i2 && !r.trace.ops[i].unfinished.contains(d1) by {
        lemma_half_waits((half_at(1, i), d1), (half_at(1, i2), d2));
    }
    lemma_half_waits_ran();
    lemma_half_known();
    assert forall|i: int| 0 <= i < 5 implies #[trigger] op_event_ok(d, r, i) by {
        lemma_half_op_ok(i);
    }
}

/// One call, received by launch `l`.
proof fn lemma_one_received(o: DeviceOp, call: Sent, l: int)
    requires
        l >= 0,
        o.sent.contains_key(l as nat),
        o.sent[l as nat] == call,
    ensures
        calls_received(o, seq![call], seq![l]),
{
    reveal(calls_received);
}

/// Op `i`'s part on GPU `x` ran the entry it was handed.
proof fn lemma_half_entry_ran(i: int, x: DeviceId)
    requires
        0 <= i < 5,
        x == dev(1) || (x == dev(2) && i % 3 != 1),
    ensures
        ({
            let (n, o) = (half_place(half_at(1, i), x.0), half_op(i));
            logged(half_run().logs, x, n, op_ref(o)) && entry_ran(
                cut_deployment(),
                half_run(),
                x,
                n,
                o,
            )
        }),
{
    let (e, o) = (half_at(1, i), half_op(i));
    let n = half_place(e, x.0);
    let l = if x.0 == 2 {
        1int
    } else {
        0int
    };
    lemma_half_logged(x, n, e);
    lemma_half_events(e);
    lemma_cut_launch(e.unit, x.0);
    lemma_one_received(o, cut_call(e.unit, x.0), l);
    assert(half_at(x.0, n) == e);
    assert(half_run().logs[x][n] == half_entry(x.0, n));
    reveal(entry_ran);
}

/// The device rows on what the ops ran.
proof fn lemma_half_launches()
    ensures
        device_ran_logged_calls(cut_deployment(), half_run()),
        staged_ops_ok(cut_deployment(), half_run()),
{
    reveal(staged_partial_ok);
    reveal(staged_ops_ok);
    reveal(staged_ok);
    lemma_half_parts();
    let (d, r) = (cut_deployment(), half_run());
    assert forall|i: int, x: DeviceId|
        0 <= i < 5 && #[trigger] parts(d, r, op_ref(#[trigger] r.trace.ops[i])).contains(
            x,
        ) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, op_ref(r.trace.ops[i])) && entry_ran(d, r, x, n, r.trace.ops[i]) by {
        lemma_half_who(half_at(1, i), x);
        lemma_half_entry_ran(i, x);
    }
}

/// Op `i` stayed inside its contract, finished or not.
proof fn lemma_half_op_ok(i: int)
    requires
        0 <= i < 5,
    ensures
        op_event_ok(cut_deployment(), half_run(), i),
{
    lemma_half_parts();
    lemma_cut_units();
    let (d, r, o) = (cut_deployment(), half_run(), half_op(i));
    lemma_half_event_ok(o.unit);
    assert(r.trace.ops[i] == o);
    assert(r.invocations[o.step as int] == half_invocation());
    assert(contract_of(d, 0, o.unit as int) == cut_contract(o.unit));
}

// ---------------------------------------------------------------- The premise
/// **A run that is under way meets the cut lemma's premise.** Record 0 is complete. Record 1 is
/// half handed over: its first all-reduce still runs on GPU 2, and GPU 1 was not handed its part of
/// the second.
proof fn example_unfinished_run()
    ensures
        unfinished_physical(cut_deployment(), half_run(), 0),
        !invocations_complete(cut_deployment(), half_run(), 1),
        !unfinished_physical(cut_deployment(), half_run(), 1),
{
    reveal(unfinished_physical);
    reveal(int_carry_ok_through);
    let (d, r) = (cut_deployment(), half_run());
    lemma_half_parts();
    lemma_cut_seal();
    lemma_half_rules();
    lemma_half_complete();
    lemma_half_run_wf();
    lemma_half_apart();
    lemma_half_rows();
    lemma_half_args();
    assert(d.plans[0].entry.len() == 0);
    assert forall|i: int, i2: int| 0 <= i < 5 && 0 <= i2 < 5 implies !#[trigger] unordered(
        d,
        r,
        i,
        i2,
    ) by {
        lemma_half_hb(i, i2);
        lemma_half_hb(i2, i);
    }
}

// ---------------------------------------------------------------- Writing is no race
/// An all-reduce at the run's arguments writes the first byte of GPU 1's buffer.
proof fn lemma_half_page(m: Mem)
    ensures
        views_write_bytes(m, cut_args(), cut_contract(0).events[0].writes).contains(cut_base(0)),
{
    lemma_cut_page(m);
    let ws = cut_contract(0).events[0].writes;
    assert(ws.len() == 2 && view_write_bytes(m, cut_args(), ws[0]).contains(cut_base(0)));
}

/// An op's contract writes what its event's views write at its start memory and its record's
/// arguments.
proof fn lemma_writes_from(d: Deployment, r: Run, i: int, e: AtomicEvent, args: Args, x: Addr)
    requires
        contract_of(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ).events[r.trace.ops[i].local as int] == e,
        r.invocations[r.trace.ops[i].step as int].args == args,
        views_write_bytes(r.trace.ops[i].event.m0, args, e.writes).contains(x),
    ensures
        contract_writes(d, r, i).contains(x),
        contract_consults(d, r, i).contains(x),
{
}

/// So do the all-reduces that ops 0, 2 and 3 ran, and each consults what it writes.
proof fn lemma_half_writes(i: int)
    requires
        i == 0 || i == 2 || i == 3,
    ensures
        contract_writes(cut_deployment(), half_run(), i).contains(cut_base(0)),
        contract_consults(cut_deployment(), half_run(), i).contains(cut_base(0)),
{
    lemma_half_parts();
    lemma_cut_units();
    let o = half_op(i);
    assert(half_run().trace.ops[i] == o);
    assert(cut_contract(2) == cut_contract(0));
    lemma_half_page(o.event.m0);
    lemma_writes_from(
        cut_deployment(),
        half_run(),
        i,
        cut_contract(0).events[0],
        cut_args(),
        cut_base(0),
    );
}

/// **`contracts_apart` holds of a run that writes**: two records, two all-reduces of record 0 (ops
/// 0 and 2) and one of record 1 (op 3) that all write the first byte of GPU 1's buffer, one after
/// the other. **And it holds only because an op is not asked to be apart from itself**: op 0 writes
/// a byte that it consults, and nothing orders it before itself.
proof fn example_apart_with_writes()
    ensures
        ({
            let (d, r, x) = (cut_deployment(), half_run(), cut_base(0));
            &&& contracts_apart(d, r)
            &&& r.trace.ops[0].step == 0 && r.trace.ops[2].step == 0 && r.trace.ops[3].step == 1
            &&& contract_writes(d, r, 0).contains(x) && contract_writes(d, r, 2).contains(x)
                && contract_writes(d, r, 3).contains(x)
            &&& contract_consults(d, r, 0).contains(x) && !hb(d, run_fences(r), r.trace, 0, 0)
        }),
{
    lemma_half_apart();
    lemma_half_hb(0, 0);
    lemma_half_writes(0);
    lemma_half_writes(2);
    lemma_half_writes(3);
    lemma_half_parts();
    assert(half_run().trace.ops[0] == half_op(0) && half_run().trace.ops[2] == half_op(2)
        && half_run().trace.ops[3] == half_op(3));
}

/// Op 0 is a collective, and every collective of the run met its entry facts: an all-reduce's
/// contract asks none.
proof fn lemma_half_joints()
    ensures
        is_joint(cut_deployment(), half_run(), 0),
        forall|i: int| #[trigger]
            is_joint(cut_deployment(), half_run(), i) ==> op_entry_facts_hold(
                cut_deployment(),
                half_run(),
                i,
            ),
{
    let (d, r) = (cut_deployment(), half_run());
    lemma_half_parts();
    lemma_cut_units();
    assert forall|i: int| #[trigger] is_joint(d, r, i) implies op_entry_facts_hold(d, r, i) by {
        assert(r.trace.ops[i] == half_op(i));
    }
    assert(r.trace.ops[0] == half_op(0));
}

/// **The device row holds of a run that is under way** (`device_safe`): three all-reduces of two
/// GPUs that read and write the same bytes, the last still running on one of them.
proof fn example_device_safe_half()
    ensures
        device_safe(cut_deployment(), half_run()),
        is_joint(cut_deployment(), half_run(), 0),
{
    let (d, r) = (cut_deployment(), half_run());
    lemma_half_joints();
    lemma_half_rows();
    lemma_half_run_wf();
    assert(device_trace_wf(r.trace)) by {
        lemma_device_trace_wf(d, r);
    }
    assert(device_trace_linearizes_hb(d, r)) by {
        lemma_cut_seal();
        lemma_half_rules();
        lemma_half_args();
        lemma_device_trace_linearizes_hb(d, r);
    }
    lemma_safe_from_events(d, r);
}

} // verus!
