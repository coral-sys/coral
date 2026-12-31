//! **The host's work in the trace**: each host operation did what its log entry records.
use super::build::*;
use super::rows::*;
use super::scene::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_physical::work_fits;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_rows::host_units_unmixed;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::{on_host, on_device};
use coral_runtime_plugin::plugin::backend::*;
use coral_runtime_plugin::plugin::host::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::on_past::did_in_device_trace;
use coral_spec::execution::host::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::ev_of;

verus! {

// ---------------------------------------------------------------- One host entry an event
/// **A host entry of `e` is the only one**: a host-built unit's event has one launch, and a
/// device's log holds an event once.
proof fn lemma_host_entry_alone(
    c: SerialRunInputs,
    e: EventRef,
    at: (DeviceId, int),
    at2: (DeviceId, int),
)
    requires
        log_rules(c.d, c.r) && host_units_launch_once(c.d),
        host_entry(c, e, at) && host_entry(c, e, at2),
    ensures
        at == at2,
{
    lemma_logged_part(c.d, c.r, at.0, at.1, e);
    lemma_logged_part(c.d, c.r, at2.0, at2.1, e);
    lemma_entry_event(c.d, c.r, at.0, at.1, e);
    let (q, u, j) = (c.r.invocations[e.step as int].plan, e.unit as int, e.local as int);
    let ls = contract_of(c.d, q, u).events[j].launches;
    let (a, b) = (
        choose|l: int| 0 <= l < ls.len() && (#[trigger] ls[l]).device == at.0,
        choose|l: int| 0 <= l < ls.len() && (#[trigger] ls[l]).device == at2.0,
    );
    assert(is_host(c.d.devices, contract_of(c.d, q, u).events[j].launches[a].device));
    assert(plan_event(c.d, q, u, j) && unit_host_built(c.d, q, u));
    assert(ls.len() == 1) by {
        reveal(host_units_launch_once);
    }
    assert(a == 0 && b == 0);
    reveal(logs_ordered);
    if at.1 < at2.1 {
        assert(ref_lt(e, e));
    } else if at2.1 < at.1 {
        assert(ref_lt(e, e));
    }
}

/// What a log names is an event.
proof fn lemma_entry_event(d: Deployment, r: Run, x: DeviceId, n: int, e: EventRef)
    requires
        submitted_launches_ok(d, r) && logged(r.logs, x, n, e),
    ensures
        is_event(d, r, e),
{
    reveal(entry_has);
    match r.logs[x][n] {
        Submission::Op { at, .. } => {},
        Submission::Replay { launches: at, .. } => {
            let j = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e;
            assert(is_event(d, r, at[j].0));
        },
        Submission::Saw { .. } => {},
    }
}

/// The host work of `e` is that of its entry.
pub proof fn lemma_work_for(c: SerialRunInputs, e: EventRef, at: (DeviceId, int))
    requires
        log_rules(c.d, c.r) && host_units_launch_once(c.d) && host_entry(c, e, at),
    ensures
        work_for(c, e) == Some(c.ran[at]),
{
    reveal(work_for);
    let at2 = choose|at: (DeviceId, int)| host_entry(c, e, at);
    lemma_host_entry_alone(c, e, at, at2);
}

// ---------------------------------------------------------------- What the work did
/// The effect of host work is that work.
proof fn lemma_work_kept(w: HostWorkEntry)
    ensures
        event_if_complete(work_effect(w)) == work_effect(w),
{
    reveal(work_effect);
    reveal(event_if_complete);
}

/// The op at a host entry did the entry's work, from memory `o.event.m0`.
proof fn lemma_op_worked(o: DeviceOp, w: HostWorkEntry, m: Mem, named: bool)
    requires
        o.event == moved(work_effect(w), m) && slot_filled(w),
        w matches HostWorkEntry::Read { src, bytes } ==> holds_at(m, src, bytes),
        named ==> (w matches HostWorkEntry::Unit { src, from, .. } ==> holds_at(m, src, from)),
    ensures
        host_work_did(w, o, named),
{
    reveal(work_effect);
    reveal(host_work_did);
    match w {
        HostWorkEntry::Unit { src, from, dst, after } => {
            assert(holds_at(o.event.m1, dst, after)) by {
                reveal(holds_at);
                assert forall|i: int| 0 <= i < after.len() implies o.event.m1.bytes.contains_key(
                    Addr { device: dst.device(), offset: dst.base() + i },
                ) && #[trigger] o.event.m1.bytes[Addr {
                    device: dst.device(),
                    offset: dst.base() + i,
                }] == after[i] by {
                    assert(dst.addrs().contains(
                        Addr { device: dst.device(), offset: dst.base() + i },
                    ));
                }
            }
        },
        HostWorkEntry::Read { src, bytes } => {
            assert(o.event.m1.bytes =~= m.bytes);
            assert(o.event.stores =~= ISet::<Addr>::empty());
        },
        HostWorkEntry::Saw => {},
    }
}

// ---------------------------------------------------------------- A source stays as it was given
/// A byte that no op before `i` stored is the first memory's.
proof fn lemma_byte_kept(t: DeviceTrace, a: Addr, i: int)
    requires
        device_trace_wf(t) && 0 <= i < t.ops.len(),
        forall|j: int| 0 <= j < i ==> !(#[trigger] t.ops[j].event.stores.contains(a)),
    ensures
        same_at(t.mem0, t.ops[i].event.m0, a),
    decreases i,
{
    if i > 0 {
        lemma_byte_kept(t, a, i - 1);
        let e = t.ops[i - 1].event;
        assert(e.m1 == t.ops[i - 1 + 1].event.m0);
        assert(!e.stores.contains(a));
        assert(e.stores.complement().contains(a));
    }
}

/// The source of a unit held what the unit was given, when it started.
proof fn lemma_source_held(c: SerialRunInputs, w: Run, mem0: Mem, k: (DeviceId, int), i: int)
    requires
        device_trace_wf(w.trace) && w.trace.mem0 == mem0 && 0 <= i < w.trace.ops.len(),
        c.ran.contains_key(k) && names_honest(c.ran) && holds_sources(c.d, c.ran, mem0)
            && source_unwritten(w, c.ran[k], i),
    ensures
        c.ran[k] matches HostWorkEntry::Unit { src, from, .. } ==> holds_at(
            w.trace.ops[i].event.m0,
            src,
            from,
        ),
{
    if let HostWorkEntry::Unit { src, from, .. } = c.ran[k] {
        let m = w.trace.ops[i].event.m0;
        assert(unit_sized(c.ran[k])) by {
            reveal(names_honest);
        }
        assert forall|b: int| 0 <= b < from.len() implies same_byte(
            m,
            Addr { device: src.device(), offset: src.base() + b },
            #[trigger] from[b],
        ) by {
            let a = Addr { device: src.device(), offset: src.base() + b };
            assert(src.addrs().contains(a));
            assert(source_byte(c.ran[k], a) == Some(from[b]));
            assert(same_byte(mem0, a, from[b])) by {
                reveal(holds_sources);
            }
            assert forall|j: int| 0 <= j < i implies !(
            #[trigger] w.trace.ops[j].event.stores.contains(a)) by {
                reveal(source_unwritten);
            }
            lemma_byte_kept(w.trace, a, i);
        }
        lemma_holds_from(m, src, from);
    }
}

/// Byte `v` is at `a`.
spec fn same_byte(m: Mem, a: Addr, v: u8) -> bool {
    m.bytes.contains_key(a) && m.bytes[a] == v
}

/// `holds_at`, byte by byte. The two halves are said apart: the solver meets the byte's value only
/// after it knows that the byte is there.
proof fn lemma_holds_from(m: Mem, r: MemRange, b: Seq<u8>)
    requires
        b.len() == r.len,
        forall|i: int|
            0 <= i < b.len() ==> same_byte(
                m,
                Addr { device: r.device(), offset: r.base() + i },
                #[trigger] b[i],
            ),
    ensures
        holds_at(m, r, b),
{
    assert forall|i: int| 0 <= i < b.len() implies #[trigger] m.bytes.contains_key(
        Addr { device: r.device(), offset: r.base() + i },
    ) by {
        assert(same_byte(m, Addr { device: r.device(), offset: r.base() + i }, b[i]));
    }
    assert forall|i: int| 0 <= i < b.len() implies #[trigger] m.bytes[Addr {
        device: r.device(),
        offset: r.base() + i,
    }] == b[i] by {
        assert(same_byte(m, Addr { device: r.device(), offset: r.base() + i }, b[i]));
    }
    reveal(holds_at);
}

/// The ops of `w` run back to back from `mem0`.
proof fn lemma_over_memory(c: SerialRunInputs, w: Run, mem0: Mem)
    requires
        over(c, w, mem0),
    ensures
        device_trace_wf(w.trace) && w.trace.mem0 == mem0 && w.logs == c.r.logs && log_rules(
            c.d,
            c.r,
        ),
{
    reveal(over);
    let (es, pick) = (events_of(c), can_run(c.d, c.r));
    let act = does(c);
    lemma_does_whole(c);
    lemma_serial_memory(c.d, c.r, pick, act, mem0);
}

/// **The trust assumptions about the host, from the log entries** (`host_did`): each host op did
/// its entry's work, a unit's source held what it was given, and a read found what it brought back
/// (`host_reads_match_run`).
pub(crate) proof fn lemma_host_did(c: SerialRunInputs, w: Run, mem0: Mem)
    requires
        over(c, w, mem0),
        host_units_launch_once(c.d) && names_honest(c.ran),
        holds_sources(c.d, c.ran, mem0) && host_reads_match_run(c, mem0),
        // Each entry of a host's log has its work, and a unit left as many bytes as its slot has.
        forall|h: DeviceId, n: int, e: EventRef|
            is_host(c.d.devices, h) && #[trigger] logged(w.logs, h, n, e) ==> c.ran.contains_key(
                (h, n),
            ),
        forall|k: (DeviceId, int)| #[trigger] c.ran.contains_key(k) ==> slot_filled(c.ran[k]),
    ensures
        host_did(c.d, w, c.ran),
{
    lemma_over_memory(c, w, mem0);
    assert forall|h: DeviceId, e: int, i: int|
        is_host(c.d.devices, h) && 0 <= i < w.trace.ops.len() && #[trigger] logged(
            w.logs,
            h,
            e,
            op_ref(w.trace.ops[i]),
        ) && c.ran.contains_key((h, e)) implies did_in_device_trace(w, c.ran, (h, e), i) by {
        lemma_did_at(c, w, mem0, (h, e), i);
    }
    reveal(host_did);
}

/// One host op did its entry's work.
proof fn lemma_did_at(c: SerialRunInputs, w: Run, mem0: Mem, k: (DeviceId, int), i: int)
    requires
        over(c, w, mem0),
        host_units_launch_once(c.d) && names_honest(c.ran),
        holds_sources(c.d, c.ran, mem0) && host_reads_match_run(c, mem0),
        0 <= i < w.trace.ops.len() && is_host(c.d.devices, k.0) && logged(
            w.logs,
            k.0,
            k.1,
            op_ref(w.trace.ops[i]),
        ),
        c.ran.contains_key(k) && slot_filled(c.ran[k]),
    ensures
        did_in_device_trace(w, c.ran, k, i),
{
    reveal(effect);
    lemma_over_memory(c, w, mem0);
    let n = lemma_op_at(c, w, mem0, i);
    let (o, e, m) = (w.trace.ops[i], events_of(c)[n], stand_at(c, mem0, n as nat));
    assert(op_ref(o) == e);
    assert(host_entry(c, e, k));
    lemma_work_for(c, e, k);
    lemma_work_kept(c.ran[k]);
    assert(o.event == moved(work_effect(c.ran[k]), m));
    assert(host_read_matches(c, m, e)) by {
        reveal(host_reads_match_run);
    }
    let named = names_honest(c.ran) && source_unwritten(w, c.ran[k], i) && sources_apart(c.ran);
    if named {
        lemma_source_held(c, w, mem0, k, i);
    }
    lemma_op_worked(o, c.ran[k], m, named);
}

/// **Host work stayed inside its event's bytes** (`works_fit`, the session's clause).
pub(crate) proof fn lemma_host_stayed(c: SerialRunInputs, w: Run, mem0: Mem, i: int)
    requires
        over(c, w, mem0) && works_fit(c.d, w, c.ran),
        host_units_launch_once(c.d),
        forall|h: DeviceId, n: int, e: EventRef|
            is_host(c.d.devices, h) && #[trigger] logged(w.logs, h, n, e) ==> c.ran.contains_key(
                (h, n),
            ),
        0 <= i < w.trace.ops.len() && unit_host_built(
            c.d,
            w.trace.ops[i].plan,
            w.trace.ops[i].unit as int,
        ),
        host_units_unmixed(c.d),
    ensures
        op_stayed(c.d, w, i),
{
    reveal(effect);
    lemma_over_memory(c, w, mem0);
    let k = lemma_host_work(c, w, mem0, i);
    let n = lemma_op_at(c, w, mem0, i);
    let (o, e, m) = (w.trace.ops[i], events_of(c)[n], stand_at(c, mem0, n as nat));
    assert(op_ref(o) == e);
    lemma_work_kept(c.ran[k]);
    assert(logged(w.logs, k.0, k.1, e));
    assert(w.invocations[e.step as int].plan == c.r.invocations[e.step as int].plan) by {
        reveal(over);
    }
    let (ae, args) = (ev_of(c.d, w, i), w.invocations[o.step as int].args);
    assert(work_fits(c.ran[k], event_of(c.d, w, e), args, m)) by {
        reveal(works_fit);
    }
    assert(work_in_views(c.ran[k], ae, args, m)) by {
        reveal(work_fits);
    }
    lemma_inside_views(o.event, c.ran[k], ae, args, m);
}

/// **An op of a host-built unit has its work**: that of the one host entry that holds its event.
pub proof fn lemma_host_work(c: SerialRunInputs, w: Run, mem0: Mem, i: int) -> (k: (DeviceId, int))
    requires
        over(c, w, mem0) && host_units_launch_once(c.d) && host_units_unmixed(c.d),
        forall|h: DeviceId, n: int, e: EventRef|
            is_host(c.d.devices, h) && #[trigger] logged(w.logs, h, n, e) ==> c.ran.contains_key(
                (h, n),
            ),
        0 <= i < w.trace.ops.len() && unit_host_built(
            c.d,
            w.trace.ops[i].plan,
            w.trace.ops[i].unit as int,
        ),
    ensures
        host_entry(c, op_ref(w.trace.ops[i]), k) && work_for(c, op_ref(w.trace.ops[i])) == Some(
            c.ran[k],
        ),
{
    lemma_over_memory(c, w, mem0);
    let n = lemma_op_at(c, w, mem0, i);
    let e = events_of(c)[n];
    assert(op_ref(w.trace.ops[i]) == e);
    let (p, u) = (c.r.invocations[e.step as int].plan, e.unit as int);
    let h = lemma_host_launch(c.d, p, u, e.local as int);
    assert(parts(c.d, c.r, e).contains(h)) by {
        assert(event_of(c.d, c.r, e).launches[0].device == h);
    }
    assert(part_logged(c.r.logs, (e, h)));
    reveal(part_logged);
    let x = choose|x: int| #[trigger] logged(c.r.logs, h, x, e);
    assert(logged(w.logs, h, x, e));
    lemma_work_for(c, e, (h, x));
    (h, x)
}

/// Work inside the event's views is an op inside its event.
proof fn lemma_inside_views(x: EventExecution, w: HostWorkEntry, e: AtomicEvent, a: Args, m: Mem)
    requires
        x == moved(work_effect(w), m) && work_in_views(w, e, a, m),
    ensures
        event_partial_ok(e, a, x),
{
    reveal(work_effect);
    reveal(work_in_views);
}

/// Each launch of a host-built unit is on one host.
proof fn lemma_host_launch(d: Deployment, p: nat, u: int, j: int) -> (h: DeviceId)
    requires
        host_units_unmixed(d) && unit_host_built(d, p, u),
        p < d.plans.len() && 0 <= u < d.plans[p as int].units.len() && 0 <= j < contract_of(
            d,
            p,
            u,
        ).events.len(),
    ensures
        is_host(d.devices, h) && contract_of(d, p, u).events[j].launches.len() > 0 && contract_of(
            d,
            p,
            u,
        ).events[j].launches[0].device == h,
{
    let k = contract_of(d, p, u);
    let (e, l) = choose|e: int, l: int|
        0 <= e < k.events.len() && 0 <= l < k.events[e].launches.len() && is_host(
            d.devices,
            (#[trigger] k.events[e].launches[l]).device,
        );
    let h = k.events[e].launches[l].device;
    assert(on_device(d, p, u, h)) by {
        reveal(on_device);
    }
    assert(on_host(d, p, u, h)) by {
        reveal(host_units_unmixed);
    }
    reveal(on_host);
    assert(k.events[j].launches.len() > 0);
    assert(k.events[j].launches[0].device == h);
    h
}

} // verus!
