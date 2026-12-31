//! The miniature's submission record: what the host handed each device, and the proof that it meets
//! the submission rules and the device rows (`device_trace_ok`).
//!
//! The host is serial: before it submits trace op `i` it has seen every earlier op complete. The
//! miniature therefore shows that the premises hold together for a serial host; it does not
//! exercise device waits, `Submitted` tokens or two records in flight. Every device's log has the
//! same layout, five entries per trace op `i` (entry number = position `5 i + s`):
//! - `s = 0..3`: a `Saw` of the events of record `s` that come before op `i` in the trace, holding
//!   a `Done` token for every part of each (number `5 j + 4`, the entry that ran part `j` on its
//!   device);
//! - `s = 4`: the `Op` for op `i` if the device takes part in it (its unit's stream, one call per
//!   launch on the device, nothing staged, no waits, no tokens), else an empty `Saw`.
//!
//! So the run's fences are every earlier event before every later one (`b1_order`), and every part
//! path is one wait.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::deployment::*;
use crate::devices::*;
use crate::layout::*;
use crate::run::*;
use crate::run_with::*;
use crate::run_with_wf::*;
use crate::plans::*;
use crate::chains::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Names
/// The run's session.
pub open spec fn b1_sid() -> SessionId {
    0
}

/// The event occurrence of trace op `n`.
pub open spec fn b1_ref(n: nat) -> EventRef {
    EventRef {
        step: b1_srec(n),
        unit: b1_ev_at(b1_srec(n), b1_st(n)).0,
        local: b1_ev_at(b1_srec(n), b1_st(n)).1,
    }
}

/// The contract event trace op `n` runs.
pub open spec fn b1_ev_of(n: nat) -> AtomicEvent {
    b1_unit_contract(b1_ref(n).step, b1_ref(n).unit).events[b1_ref(n).local as int]
}

/// Device `dev` takes part in trace op `n`.
pub open spec fn b1_on(n: nat, dev: DeviceId) -> bool {
    launched_on(b1_ev_of(n), dev)
}

/// The call that launch `n` of `ls` receives in record `k` at memory `m`: its digest, its slots'
/// words, grid and block `[1]`.
pub open spec fn b1_sent(ls: Seq<Launch>, n: int, k: nat, m: Mem) -> Sent {
    let l = ls[n];
    Sent {
        code: l.digest,
        words: received(l, b1_args(k), m),
        grid: seq![1int],
        block: seq![1int],
        comm: comm_at(ls, n),
    }
}

/// Trace op `n`'s calls, by launch index. Opaque: only `device_ran_logged_calls` reads it.
#[verifier::opaque]
pub open spec fn b1_op_sent(clean: bool, n: nat) -> IMap<nat, Sent> {
    IMap::new(
        |l: nat| l < b1_ev_of(n).launches.len(),
        |l: nat| b1_sent(b1_ev_of(n).launches, l as int, b1_srec(n), b1_mem_at(clean, n)),
    )
}

/// The calls of device `dev`'s part of trace op `n`, in contract order.
pub open spec fn b1_part_sent(clean: bool, n: nat, dev: DeviceId) -> Seq<Sent> {
    launches_on(b1_ev_of(n).launches, dev).map_values(
        |l: int| b1_sent(b1_ev_of(n).launches, l, b1_srec(n), b1_mem_at(clean, n)),
    )
}

// ---------------------------------------------------------------- The logs
/// The events of record `s` that come before trace op `i`.
#[verifier::opaque]
pub open spec fn b1_saw_refs(i: nat, s: nat) -> ISet<EventRef> {
    ISet::new(|e: EventRef| exists|j: nat| j < i && #[trigger] b1_ref(j) == e && e.step == s)
}

/// A `Done` token for every part of every event of `b1_saw_refs(i, s)`, numbered by the entry that
/// ran it.
#[verifier::opaque]
pub open spec fn b1_saw_known(i: nat, s: nat) -> ISet<Know> {
    ISet::new(
        |kn: Know|
            exists|j: nat, x: DeviceId|
                j < i && b1_ref(j).step == s && #[trigger] b1_on(j, x) && kn == Know::Done(
                    b1_sid(),
                    5 * j + 4,
                    b1_ref(j),
                    x,
                ),
    )
}

/// Entry `n` of device `dev`'s log.
#[verifier::opaque]
pub open spec fn b1_entry(clean: bool, dev: DeviceId, n: nat) -> Submission {
    let i = n / 5;
    let s = n % 5;
    if s < 4 {
        Submission::Saw { refs: b1_saw_refs(i, s), num: n, known: b1_saw_known(i, s) }
    } else if b1_on(i, dev) {
        Submission::Op {
            at: b1_ref(i),
            num: n,
            stream: plan_unit(
                b1_deployment(),
                b1_plan_idx(b1_ref(i).step),
                b1_ref(i).unit as int,
            ).stream,
            sent: b1_part_sent(clean, i, dev),
            staged: None,
            waits: ISet::empty(),
            known: ISet::empty(),
        }
    } else {
        Submission::Saw { refs: ISet::empty(), num: n, known: ISet::empty() }
    }
}

/// Every device's log: five entries per trace op. Opaque; read through `lemma_b1_log_at`.
#[verifier::opaque]
pub open spec fn b1_logs(clean: bool) -> IMap<DeviceId, SubmitLog> {
    IMap::new(
        |dev: DeviceId| dev.0 < 4,
        |dev: DeviceId| Seq::new(5 * b1_n_device_trace(), |n: int| b1_entry(clean, dev, n as nat)),
    )
}

/// Every earlier event of the run before every later one.
#[verifier::opaque]
pub open spec fn b1_order() -> Fences {
    ISet::new(
        |p: (EventRef, EventRef)|
            exists|j: nat, i: nat|
                j < i < b1_n_device_trace() && p == (#[trigger] b1_ref(j), #[trigger] b1_ref(i)),
    )
}

// ---------------------------------------------------------------- The trace is in submission order
/// Within a record, a later event number is a later (unit, event) pair.
proof fn lemma_b1_ev_at_lt(k: nat, t: nat, t2: nat)
    requires
        t < t2 < b1_n_events(k),
    ensures
        b1_ev_at(k, t).0 < b1_ev_at(k, t2).0 || (b1_ev_at(k, t).0 == b1_ev_at(k, t2).0 && b1_ev_at(
            k,
            t,
        ).1 < b1_ev_at(k, t2).1),
{
}

/// A later trace op is a later occurrence.
pub proof fn lemma_b1_ref_lt(n: nat, n2: nat)
    requires
        n < n2 < b1_n_device_trace(),
    ensures
        ref_lt(b1_ref(n), b1_ref(n2)),
{
    reveal(b1_srec);
    reveal(b1_st);
    lemma_b1_sidx_inv(n);
    lemma_b1_sidx_inv(n2);
    if b1_srec(n) == b1_srec(n2) {
        lemma_b1_ev_at_lt(b1_srec(n), b1_st(n), b1_st(n2));
    }
}

/// Distinct trace ops are distinct occurrences.
pub proof fn lemma_b1_ref_inj(n: nat, n2: nat)
    requires
        n < b1_n_device_trace(),
        n2 < b1_n_device_trace(),
        n != n2,
    ensures
        b1_ref(n) != b1_ref(n2),
{
    if n < n2 {
        lemma_b1_ref_lt(n, n2);
    } else {
        lemma_b1_ref_lt(n2, n);
    }
}

/// Trace op `n` of the run runs occurrence `b1_ref(n)`.
pub proof fn lemma_b1_op_ref(clean: bool, n: nat)
    ensures
        op_ref(b1_run_trace_op(clean, n)) == b1_ref(n),
{
    reveal(b1_run_trace_op);
}

// ---------------------------------------------------------------- Launch shapes
/// Trace op `n`'s event has a launch, and each of its launches is on one of the four devices.
pub proof fn lemma_b1_op_launch(n: nat)
    requires
        n < b1_n_device_trace(),
    ensures
        b1_ev_of(n).launches.len() >= 1,
        forall|l: int|
            0 <= l < b1_ev_of(n).launches.len() ==> (#[trigger] b1_ev_of(n).launches[l]).device.0
                < 4,
{
    reveal(b1_host_read_launch);
    reveal(b1_contract_of);
    lemma_b1_sidx_inv(n);
    let e = b1_ref(n);
    lemma_b1_ev_at_index(e.step, b1_st(n));
    lemma_b1_events_len(e.step, e.unit);
    lemma_b1_unit_contract(e.step, e.unit);
    let c = if e.step == 0 {
        0
    } else if e.step == 1 {
        b1_prefill_contract(e.unit).0
    } else {
        b1_decode_contract(e.unit).0
    };
    if c < 16 {
        lemma_b1_contract_on_gpus(c);
        reveal(b1_contract_on_gpus);
        lemma_b1_launches_some(c, e.local as int);
    } else {
        lemma_b1_k_host_read();
    }
}

/// Every event of contracts 0 to 3 has a launch.
proof fn lemma_b1_launches_contracts_0_to_3(n: nat, j: int)
    requires
        0 <= n <= 3,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_contract_of(n).events[j].launches.len() >= 1,
{
    reveal(b1_contract_of);
    reveal(b1_k_table);
    reveal(b1_k_norm);
    reveal(b1_k_kv);
}

/// Every event of contracts 4 to 7 has a launch.
proof fn lemma_b1_launches_contracts_4_to_7(n: nat, j: int)
    requires
        4 <= n <= 7,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_contract_of(n).events[j].launches.len() >= 1,
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_k_q);
    reveal(b1_k_copy_q);
    reveal(b1_k_attn);
    reveal(b1_k_fused);
}

/// Every event of contracts 8 to 11 has a launch.
proof fn lemma_b1_launches_contracts_8_to_11(n: nat, j: int)
    requires
        8 <= n <= 11,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_contract_of(n).events[j].launches.len() >= 1,
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_k_copy_act);
    reveal(b1_k_mlp_part);
    reveal(b1_k_allreduce);
}

/// Every event of contracts 12 to 15 has a launch.
proof fn lemma_b1_launches_contracts_12_to_15(n: nat, j: int)
    requires
        12 <= n <= 15,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_contract_of(n).events[j].launches.len() >= 1,
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_k_logits);
    reveal(b1_k_next);
    reveal(b1_k_pt);
    reveal(b1_k_readback);
}

/// Every event of a GPU contract has a launch.
proof fn lemma_b1_launches_some(n: nat, j: int)
    requires
        n < 16,
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        b1_contract_of(n).events[j].launches.len() >= 1,
{
    if n <= 3 {
        lemma_b1_launches_contracts_0_to_3(n, j);
    } else if n <= 7 {
        lemma_b1_launches_contracts_4_to_7(n, j);
    } else if n <= 11 {
        lemma_b1_launches_contracts_8_to_11(n, j);
    } else {
        lemma_b1_launches_contracts_12_to_15(n, j);
    }
}

/// Trace op `n`'s event has a participant among the four devices.
pub proof fn lemma_b1_some_part(n: nat) -> (x: DeviceId)
    requires
        n < b1_n_device_trace(),
    ensures
        b1_on(n, x),
        x.0 < 4,
{
    lemma_b1_op_launch(n);
    let x = b1_ev_of(n).launches[0].device;
    assert(launched_on(b1_ev_of(n), x));
    x
}

/// A participant of trace op `n` is one of the four devices.
pub proof fn lemma_b1_part_dev(n: nat, x: DeviceId)
    requires
        n < b1_n_device_trace(),
        b1_on(n, x),
    ensures
        x.0 < 4,
{
    lemma_b1_op_launch(n);
}

// ---------------------------------------------------------------- What the logs hold
/// The logs' entries, opened.
pub proof fn lemma_b1_log_at(clean: bool, dev: DeviceId, n: int)
    requires
        dev.0 < 4,
        0 <= n < 5 * b1_n_device_trace(),
    ensures
        b1_logs(clean).contains_key(dev),
        b1_logs(clean)[dev].len() == 5 * b1_n_device_trace(),
        b1_logs(clean)[dev][n] == b1_entry(clean, dev, n as nat),
{
    reveal(b1_logs);
}

/// Entry `n` of `dev`'s log holds a part of `e` exactly when it is the `Op` of trace op `n / 5` and
/// `dev` takes part.
pub proof fn lemma_b1_logged(clean: bool, dev: DeviceId, n: int, e: EventRef)
    ensures
        logged(b1_logs(clean), dev, n, e) <==> (dev.0 < 4 && 0 <= n < 5 * b1_n_device_trace() && n
            % 5 == 4 && b1_on((n / 5) as nat, dev) && e == b1_ref((n / 5) as nat)),
{
    reveal(b1_entry);
    reveal(b1_srec);
    reveal(b1_st);
    reveal(entry_has);
    reveal(b1_logs);
}

// ---------------------------------------------------------------- The fences
/// Every wait of the logs runs from an earlier trace op to a later one.
proof fn lemma_b1_wait_forward(clean: bool, a: EventRef, x: DeviceId, b: EventRef, y: DeviceId)
    requires
        waits_for(b1_logs(clean), (a, x), (b, y)),
    ensures
        b1_order().contains((a, b)),
{
    reveal(b1_entry);
    reveal(b1_srec);
    reveal(b1_st);
    reveal(b1_saw_refs);
    reveal(b1_order);
    reveal(waits_for);
    reveal(wait_kind);
    let logs = b1_logs(clean);
    if stream_wait(logs, (a, x), (b, y)) {
        reveal(stream_wait);
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(logs, x, n1, a) && #[trigger] logged(logs, y, n2, b)
                && entry_stream(logs[x][n1]) == entry_stream(logs[x][n2]);
        lemma_b1_logged(clean, x, n1, a);
        lemma_b1_logged(clean, y, n2, b);
        let (j, i) = ((n1 / 5) as nat, (n2 / 5) as nat);
        assert(j < i);
        assert(b1_order().contains((b1_ref(j), b1_ref(i))));
    } else if captured_wait(logs, (a, x), (b, y)) {
        reveal(captured_wait);
        let n = choose|n: int| #[trigger]
            logged(logs, x, n, a) && logged(logs, x, n, b) && entry_edges(logs[x][n]).contains(
                (a, b),
            );
        lemma_b1_logged(clean, x, n, a);
        lemma_b1_log_at(clean, x, n);
    } else if device_wait(logs, (a, x), (b, y)) {
        reveal(device_wait);
        let n = choose|n: int| #[trigger]
            logged(logs, y, n, b) && entry_waits(logs[y][n]).contains(Wait::Device(a, x));
        lemma_b1_logged(clean, y, n, b);
        lemma_b1_log_at(clean, y, n);
    } else {
        reveal(host_seen_wait);
        let n = choose|n: int| #[trigger]
            logged(logs, y, n, b) && (entry_waits(logs[y][n]).contains(Wait::HostObserved(a, x))
                || exists|n0: int| 0 <= n0 < n && #[trigger] entry_saw(logs[y][n0]).contains(a));
        lemma_b1_logged(clean, y, n, b);
        lemma_b1_log_at(clean, y, n);
        let n0 = choose|n0: int| 0 <= n0 < n && #[trigger] entry_saw(logs[y][n0]).contains(a);
        lemma_b1_log_at(clean, y, n0);
        let j = choose|j: nat|
            j < (n0 / 5) as nat && #[trigger] b1_ref(j) == a && a.step == (n0 % 5) as nat;
        let i = (n / 5) as nat;
        assert(j < i);
        assert(b1_order().contains((b1_ref(j), b1_ref(i))));
    }
}

/// For trace ops `j < i` and a participant `y` of op `i`, the `Saw` of record `j`'s events before
/// op `i` in `y`'s log orders part `(j, x)` before part `(i, y)`, for any `x`.
pub proof fn lemma_b1_saw_wait(clean: bool, j: nat, i: nat, x: DeviceId, y: DeviceId)
    requires
        j < i < b1_n_device_trace(),
        b1_on(i, y),
    ensures
        waits_for(b1_logs(clean), (b1_ref(j), x), (b1_ref(i), y)),
{
    reveal(b1_entry);
    reveal(b1_srec);
    reveal(b1_st);
    reveal(b1_saw_refs);
    reveal(waits_for);
    reveal(wait_kind);
    reveal(host_seen_wait);
    let logs = b1_logs(clean);
    lemma_b1_part_dev(i, y);
    lemma_b1_sidx_inv(j);
    let s = b1_ref(j).step;
    assert(s < 4);
    let n = 5 * i + 4;
    let n0 = 5 * i + s;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(n as int, 5, i as int, 4);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(n0 as int, 5, i as int, s as int);
    assert(n < 5 * b1_n_device_trace());
    lemma_b1_logged(clean, y, n as int, b1_ref(i));
    assert(logged(logs, y, n as int, b1_ref(i)));
    lemma_b1_log_at(clean, y, n0 as int);
    assert(b1_saw_refs(i, s).contains(b1_ref(j)));
    assert(entry_saw(logs[y][n0 as int]).contains(b1_ref(j)));
    assert(0 <= n0 < n);
    let (pa, pb): (Part, Part) = ((b1_ref(j), x), (b1_ref(i), y));
    assert(logged(logs, pb.1, n as int, pb.0) && (entry_waits(logs[pb.1][n as int]).contains(
        Wait::HostObserved(pa.0, pa.1),
    ) || exists|m0: int|
        0 <= m0 < n as int && #[trigger] entry_saw(logs[pb.1][m0]).contains(pa.0)));
    assert(host_seen_wait(logs, pa, pb));
}

/// The run's fences are `b1_order()`.
pub proof fn lemma_b1_submitted_waits(clean: bool)
    ensures
        submitted_waits(b1_logs(clean)) == b1_order(),
{
    reveal(b1_order);
    reveal(submitted_waits);
    let logs = b1_logs(clean);
    assert forall|p: (EventRef, EventRef)| #[trigger]
        submitted_waits(logs).contains(p) implies b1_order().contains(p) by {
        let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger]
            waits_for(logs, (p.0, x), (p.1, y));
        lemma_b1_wait_forward(clean, p.0, x, p.1, y);
    }
    assert forall|p: (EventRef, EventRef)| #[trigger]
        b1_order().contains(p) implies submitted_waits(logs).contains(p) by {
        let (j, i) = choose|j: nat, i: nat|
            j < i < b1_n_device_trace() && p == (#[trigger] b1_ref(j), #[trigger] b1_ref(i));
        let y = lemma_b1_some_part(i);
        lemma_b1_saw_wait(clean, j, i, DeviceId(0), y);
        assert(waits_for(logs, (p.0, DeviceId(0)), (p.1, y)));
    }
    assert(submitted_waits(logs) =~= b1_order());
}

/// The run's fences point forward.
pub proof fn lemma_b1_order_forward()
    ensures
        forall|e: EventRef, e2: EventRef| #[trigger] b1_order().contains((e, e2)) ==> ref_lt(e, e2),
{
    reveal(b1_order);
    assert forall|e: EventRef, e2: EventRef| #[trigger] b1_order().contains((e, e2)) implies ref_lt(
        e,
        e2,
    ) by {
        let (j, i) = choose|j: nat, i: nat|
            j < i < b1_n_device_trace() && (e, e2) == (#[trigger] b1_ref(j), #[trigger] b1_ref(i));
        lemma_b1_ref_lt(j, i);
    }
}

/// The run's fences: every earlier trace op's occurrence before every later one's.
pub proof fn lemma_b1_run_fences(clean: bool)
    ensures
        run_fences(b1_run_with(clean)) == b1_order(),
        fences_forward(b1_run_with(clean)),
{
    reveal(run_fences);
    reveal(b1_run_with);
    lemma_b1_submitted_waits(clean);
    lemma_b1_order_forward();
}

/// Trace op `j` happens before trace op `i` whenever `j < i`: one fence.
pub proof fn lemma_b1_happens_before(clean: bool, j: int, i: int)
    requires
        0 <= j < i < b1_n_device_trace(),
    ensures
        hb(b1_deployment(), run_fences(b1_run_with(clean)), b1_run_with(clean).trace, j, i),
{
    reveal(b1_order);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_fences(clean);
    lemma_b1_run_with(clean);
    lemma_b1_op_ref(clean, j as nat);
    lemma_b1_op_ref(clean, i as nat);
    assert(b1_order().contains((b1_ref(j as nat), b1_ref(i as nat))));
    assert(hb_edge(d, run_fences(r), r.trace.ops[j], r.trace.ops[i]));
    let path = seq![j, i];
    assert(path.len() == 2 && path[0] == j && path.last() == i && path[1] == i);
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

} // verus!
