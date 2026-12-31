//! The submission invocation: what the host handed each device (per-device logs of `Submission`
//! entries, the calls each received, the tokens each call held), the duties our submit code owes
//! over them (`submission_prefix_rules`), and the device assumptions about what ran and in which
//! order. Each of these assumptions has an entry in the premise ledger (`core/spec/premises`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec and proof items, erased by plain cargo")
)]
use crate::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use crate::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::host_static::host_buffers_have_one_use;
#[cfg(verus_keep_ghost)]
use crate::execution::run::plan_edges::plan_edges_logged;
use crate::execution::run::past_run::*;
use crate::execution::run::*;
use vstd::prelude::*;

pub mod comm_order;
pub mod kept;
pub mod slots;
pub use comm_order::*;
pub use kept::*;
pub use slots::*;

verus! {

/// Entry `s` holds a part of occurrence `e` (an `Op` at `e`, or a replay op at `e`).
#[verifier::opaque]
pub open spec fn entry_has(s: Submission, e: EventRef) -> bool {
    match s {
        Submission::Op { at, .. } => at == e,
        Submission::Replay { launches: at, .. } => exists|j: int|
            0 <= j < at.len() && (#[trigger] at[j]).0 == e,
        Submission::Saw { .. } => false,
    }
}

/// An entry's ghost number.
pub open spec fn entry_num(s: Submission) -> nat {
    match s {
        Submission::Op { num, .. } => num,
        Submission::Replay { num, .. } => num,
        Submission::Saw { num, .. } => num,
    }
}

/// The tokens handed to an entry's call.
pub open spec fn entry_known(s: Submission) -> ISet<Know> {
    match s {
        Submission::Op { known, .. } => known,
        Submission::Replay { known, .. } => known,
        Submission::Saw { known, .. } => known,
    }
}

/// The stream an entry was handed to (`None` for a `Saw`).
pub open spec fn entry_stream(s: Submission) -> Option<nat> {
    match s {
        Submission::Op { stream, .. } => Some(stream),
        Submission::Replay { stream, .. } => Some(stream),
        Submission::Saw { .. } => None,
    }
}

/// What an entry waits on.
pub open spec fn entry_waits(s: Submission) -> ISet<Wait> {
    match s {
        Submission::Op { waits, .. } => waits,
        Submission::Replay { waits, .. } => waits,
        Submission::Saw { .. } => ISet::empty(),
    }
}

/// A replay entry's edges (none for any other entry).
pub open spec fn entry_edges(s: Submission) -> ISet<(EventRef, EventRef)> {
    match s {
        Submission::Replay { edges, .. } => edges,
        _ => ISet::empty(),
    }
}

/// The occurrences a `Saw` entry holds (none for any other entry).
pub open spec fn entry_saw(s: Submission) -> ISet<EventRef> {
    match s {
        Submission::Saw { refs, .. } => refs,
        _ => ISet::empty(),
    }
}

/// Entry `n` of device `dev`'s log holds a part of occurrence `e`.
pub open spec fn logged(
    logs: IMap<DeviceId, SubmitLog>,
    dev: DeviceId,
    n: int,
    e: EventRef,
) -> bool {
    logs.contains_key(dev) && 0 <= n < logs[dev].len() && entry_has(logs[dev][n], e)
}

/// Part `b` waits on part `a` through two entries of one device's log on one stream, `a`'s first.
#[verifier::opaque]
pub open spec fn stream_wait(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part) -> bool {
    a.1 == b.1 && exists|n1: int, n2: int|
        n1 < n2 && #[trigger] logged(logs, a.1, n1, a.0) && #[trigger] logged(logs, b.1, n2, b.0)
            && entry_stream(logs[a.1][n1]) == entry_stream(logs[a.1][n2])
}

/// Part `b` waits on part `a` through an edge of one replayed graph on their device.
#[verifier::opaque]
pub open spec fn captured_wait(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part) -> bool {
    a.1 == b.1 && exists|n: int| #[trigger]
        logged(logs, a.1, n, a.0) && logged(logs, a.1, n, b.0) && entry_edges(
            logs[a.1][n],
        ).contains((a.0, b.0))
}

/// Part `b`'s entry waits on the device for part `a`.
#[verifier::opaque]
pub open spec fn device_wait(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part) -> bool {
    exists|n: int| #[trigger]
        logged(logs, b.1, n, b.0) && entry_waits(logs[b.1][n]).contains(Wait::Device(a.0, a.1))
}

/// Part `b`'s entry waits on the host's observation of part `a`, or an earlier `Saw` in `b`'s log
/// holds `a`'s occurrence.
#[verifier::opaque]
pub open spec fn host_seen_wait(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part) -> bool {
    exists|n: int| #[trigger]
        logged(logs, b.1, n, b.0) && (entry_waits(logs[b.1][n]).contains(
            Wait::HostObserved(a.0, a.1),
        ) || exists|n0: int| 0 <= n0 < n && #[trigger] entry_saw(logs[b.1][n0]).contains(a.0))
}

/// Why part `b` cannot start before part `a` ends, read off the logs.
#[verifier::opaque]
pub open spec fn wait_kind(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part) -> Option<WaitKind> {
    if stream_wait(logs, a, b) {
        Some(WaitKind::Stream)
    } else if captured_wait(logs, a, b) {
        Some(WaitKind::Captured)
    } else if device_wait(logs, a, b) {
        Some(WaitKind::Device)
    } else if host_seen_wait(logs, a, b) {
        Some(WaitKind::HostSeen)
    } else {
        None
    }
}

/// Part `b` waits on part `a` (some `WaitKind`). Opaque: proofs about orders read it without
/// unfolding the logs.
#[verifier::opaque]
pub open spec fn waits_for(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part) -> bool {
    wait_kind(logs, a, b) is Some
}

/// A chain of waits from part `a` to part `b`. It leaves each event from the very part it entered.
pub open spec fn part_path(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part) -> bool {
    exists|path: Seq<Part>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
            0 <= k < path.len() - 1 ==> #[trigger] part_link(logs, path, k)
}

/// Step `k` of a part path is a wait. (A function of its own, so the path's quantifier triggers on
/// it and not on `path[k]`, which the step mentions at `k + 1`.)
pub open spec fn part_link(logs: IMap<DeviceId, SubmitLog>, path: Seq<Part>, k: int) -> bool {
    waits_for(logs, path[k], path[k + 1])
}

/// The same waits between occurrences, with the parts forgotten: core's fence set.
#[verifier::opaque]
pub open spec fn submitted_waits(logs: IMap<DeviceId, SubmitLog>) -> Fences {
    ISet::new(
        |p: (EventRef, EventRef)|
            exists|x: DeviceId, y: DeviceId| #[trigger] waits_for(logs, (p.0, x), (p.1, y)),
    )
}

/// The run's fence set: its submitted waits. Opaque, so a proof that only passes the fence set
/// along does not pay for the logs.
#[verifier::opaque]
pub open spec fn run_fences(r: Run) -> Fences {
    submitted_waits(r.logs)
}

/// `e` names an event of the run's invocations.
pub open spec fn is_event(d: Deployment, r: Run, e: EventRef) -> bool {
    let k = e.step as int;
    &&& k < r.invocations.len() && e.unit < r.invocations[k].units.len() && e.local
        < r.invocations[k].units[e.unit as int].events.len()
    &&& r.invocations[k].plan < d.plans.len() && e.unit
        < d.plans[r.invocations[k].plan as int].units.len()
    &&& e.local < contract_of(d, r.invocations[k].plan, e.unit as int).events.len()
}

/// The contract event occurrence `e` runs (meaningful when `is_event`).
pub open spec fn event_of(d: Deployment, r: Run, e: EventRef) -> AtomicEvent {
    contract_of(d, r.invocations[e.step as int].plan, e.unit as int).events[e.local as int]
}

/// The participants of `e`: the devices of its contract event's launches, read from the sealed plan
/// (never from the logs, so a missing part is noticed).
pub open spec fn parts(d: Deployment, r: Run, e: EventRef) -> ISet<DeviceId> {
    ISet::new(|dev: DeviceId| launched_on(event_of(d, r, e), dev))
}

/// `e` is an event of `r` with at least one participant, and every participant's part of it was
/// observed in session `sid`.
#[verifier::opaque]
pub open spec fn complete(
    d: Deployment,
    r: Run,
    sid: SessionId,
    seen: ISet<SessionPart>,
    e: EventRef,
) -> bool {
    &&& is_event(d, r, e)
    &&& event_of(d, r, e).launches.len() > 0
    &&& forall|dev: DeviceId| #[trigger]
        parts(d, r, e).contains(dev) ==> seen.contains((sid, e, dev))
}

/// The submit call that made entry `n` of device `dev`'s log held token `k`.
pub open spec fn knew(r: Run, dev: DeviceId, n: int, k: Know) -> bool {
    r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && entry_known(r.logs[dev][n]).contains(
        k,
    )
}

/// The submit call of entry `n` of `dev`'s log held completion evidence for part `(e, x)`, in this
/// run's session.
#[verifier::opaque]
pub open spec fn knew_done(r: Run, dev: DeviceId, n: int, e: EventRef, x: DeviceId) -> bool {
    exists|num: nat| #[trigger] knew(r, dev, n, Know::Done(r.sid, num, e, x))
}

/// The parts that call held completion evidence for, in this run's session.
pub open spec fn done_at(r: Run, dev: DeviceId, n: int) -> ISet<SessionPart> {
    ISet::new(|p: SessionPart| p.0 == r.sid && knew_done(r, dev, n, p.1, p.2))
}

/// The devices whose memory part `(e, dev)` reads or writes: `dev`, and the peer of its launch on
/// `dev` (the host for an upload, a staged one included, and for a readback).
pub open spec fn touches(d: Deployment, r: Run, e: EventRef, dev: DeviceId) -> ISet<DeviceId> {
    ISet::new(
        |x: DeviceId|
            x == dev || exists|l: int|
                0 <= l < event_of(d, r, e).launches.len() && (#[trigger] event_of(
                    d,
                    r,
                    e,
                ).launches[l]).device == dev && event_of(d, r, e).launches[l].peer == Some(x),
    )
}

/// The host bytes event `e` may read or write: the host part of every buffer its contract event
/// touches, at its invocation's arguments (launch arguments, so known at submission).
#[verifier::opaque]
pub open spec fn host_bytes(d: Deployment, r: Run, e: EventRef) -> ISet<Addr> {
    let k = e.step as int;
    ISet::new(
        |x: Addr|
            is_host(d.devices, x.device) && exists|b: BufferId| #[trigger]
                event_touches(event_of(d, r, e), b) && buffer_bytes(
                    r.invocations[k].args,
                    d.plans[r.invocations[k].plan as int].frame,
                    b,
                ).contains(x),
    )
}

/// The host bytes event `e` may load, store or state a fact about: the host part of every buffer
/// its contract event accesses (`event_accesses`), at its invocation's arguments. `host_bytes` with
/// accesses in place of touches: a buffer that a view only names (a write view's cell, a read
/// view's write unit) is not in it, and a buffer that only an integer fact reads is.
#[verifier::opaque]
pub open spec fn host_access_bytes(d: Deployment, r: Run, e: EventRef) -> ISet<Addr> {
    let k = e.step as int;
    ISet::new(
        |x: Addr|
            is_host(d.devices, x.device) && exists|b: BufferId| #[trigger]
                event_accesses(event_of(d, r, e), b) && buffer_bytes(
                    r.invocations[k].args,
                    d.plans[r.invocations[k].plan as int].frame,
                    b,
                ).contains(x),
    )
}

/// Parts `a` and `b` may touch common memory: their `touches` share a GPU, or both touch the host
/// and their host bytes overlap.
#[verifier::opaque]
pub open spec fn meet(d: Deployment, r: Run, a: Part, b: Part) -> bool {
    ||| exists|x: DeviceId|
        !is_host(d.devices, x) && #[trigger] touches(d, r, a.0, a.1).contains(x) && touches(
            d,
            r,
            b.0,
            b.1,
        ).contains(x)
    ||| ((exists|h: DeviceId|
        is_host(d.devices, h) && #[trigger] touches(d, r, a.0, a.1).contains(h) && touches(
            d,
            r,
            b.0,
            b.1,
        ).contains(h)) && !host_bytes(d, r, a.0).disjoint(host_bytes(d, r, b.0)))
}

/// The host bytes event `e` may write: the host part of every buffer its contract event writes
/// (`event_writes_buffer`), at its invocation's arguments. `host_bytes` with writes in place of
/// touches.
#[verifier::opaque]
pub open spec fn host_write_bytes(d: Deployment, r: Run, e: EventRef) -> ISet<Addr> {
    let k = e.step as int;
    ISet::new(
        |x: Addr|
            is_host(d.devices, x.device) && exists|b: BufferId| #[trigger]
                event_writes_buffer(event_of(d, r, e), b) && buffer_bytes(
                    r.invocations[k].args,
                    d.plans[r.invocations[k].plan as int].frame,
                    b,
                ).contains(x),
    )
}

/// Parts `a` and `b` share memory that needs an order: their `touches` share a GPU, or one event
/// may write a host byte the other accesses (`host_access_bytes`): `lemma_order_meet_covers` shows
/// that no pair with a common host byte is left out. Two readers of one host image share nothing
/// here. The host half does not ask, as `meet` does, that both parts touch the host: a shared host
/// byte carries its host's own device number, so the bytes alone say it.
#[verifier::opaque]
pub open spec fn order_meet(d: Deployment, r: Run, a: Part, b: Part) -> bool {
    ||| exists|x: DeviceId|
        !is_host(d.devices, x) && #[trigger] touches(d, r, a.0, a.1).contains(x) && touches(
            d,
            r,
            b.0,
            b.1,
        ).contains(x)
    ||| !host_write_bytes(d, r, a.0).disjoint(host_access_bytes(d, r, b.0))
    ||| !host_write_bytes(d, r, b.0).disjoint(host_access_bytes(d, r, a.0))
}

/// `e1` and `e2` are of one invocation, and that invocation's plan orders them, one way or the
/// other (`plan_hb`).
#[verifier::opaque]
pub open spec fn plan_ordered(d: Deployment, r: Run, e1: EventRef, e2: EventRef) -> bool {
    let q = r.invocations[e1.step as int].plan;
    &&& e1.step == e2.step
    &&& plan_hb(d, q, e1.unit as int, e1.local as int, e2.unit as int, e2.local as int) || plan_hb(
        d,
        q,
        e2.unit as int,
        e2.local as int,
        e1.unit as int,
        e1.local as int,
    )
}

/// For every pair happens-before orders, each part of the first and each part of the second that
/// need an order are joined by a part path, once both have been handed over. Two parts need an
/// order when they share a GPU, or one event may write a host byte the other accesses
/// (`order_meet`): two copies that only read one host image need none. A joint event ordered
/// through one of its parts orders nothing on its others. `meet` is not asked beside it: a host
/// word that a part reads only as an index, or that only a fact reads, is in `order_meet` and can
/// be missing from `meet`.
///
/// Only handed-over parts are asked about (`part_logged`), because a part path ends at a log entry,
/// and that every part of a trace op has one is `device_ran_logged_calls`'s and
/// `host_parts_logged`'s to say, not the runner's: `device_ran_logged_calls` is itself conditional
/// on the submission rules.
#[verifier::opaque]
pub open spec fn ordered_parts_have_waits(d: Deployment, r: Run) -> bool {
    forall|i: int, i2: int, d1: DeviceId, d2: DeviceId|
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
        ) ==> part_path(r.logs, (op_ref(r.trace.ops[i]), d1), (op_ref(r.trace.ops[i2]), d2))
}

/// Engine half, Obligation: the runner's ordering duty, over the parts of both events. Every plan
/// edge into an occurrence that is fully handed over is covered by the submitted waits
/// (`plan_edges_logged`), and every pair of handed-over parts that happens-before orders and that
/// needs an order has a part path (`ordered_parts_have_waits`).
pub open spec fn waits_cover_hb(d: Deployment, r: Run) -> bool {
    &&& plan_edges_logged(d, r)
    &&& ordered_parts_have_waits(d, r)
}

/// Engine half, Obligation: every wait is backed by a token the submit call held. A device wait on
/// `(e, x)` needs `Submitted` for it. A `HostObserved(e, x)` wait of work on `x` itself needs
/// `Done` for that part; on any other device it needs `e` complete (`Done` for every participant).
/// So does every occurrence in a `Saw`.
#[verifier::opaque]
pub open spec fn waits_backed_by_tokens(d: Deployment, r: Run) -> bool {
    &&& forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_waits(
            r.logs[dev][n],
        ).contains(Wait::Device(e, x)) ==> exists|num: nat| #[trigger]
            knew(r, dev, n, Know::Submitted(r.sid, num, e, x))
    &&& forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_waits(
            r.logs[dev][n],
        ).contains(Wait::HostObserved(e, x)) ==> if x == dev {
            knew_done(r, dev, n, e, dev)
        } else {
            complete(d, r, r.sid, done_at(r, dev, n), e)
        }
    &&& forall|dev: DeviceId, n: int, e: EventRef|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_saw(
            r.logs[dev][n],
        ).contains(e) ==> complete(d, r, r.sid, done_at(r, dev, n), e)
}

/// Engine half, Obligation: the order between submit calls, with no global counter. Entry numbers
/// grow along each log. Every token an entry's call held is of this run's session and names a part
/// `x`'s log holds at an entry with the token's number, smaller than the holding entry's. So the
/// numbers order every call after every call whose token it holds. A call holds `Done` only for an
/// occurrence earlier than everything its entry and the later entries of its log hold, so every
/// order the tokens give points forward. A token is about a whole entry: a call that holds one for
/// an occurrence of entry `num` of `x`'s log holds the same kind for every occurrence that entry
/// holds (the invocations crate hands one ticket per entry). A token is made only by the functions
/// of runtime/submission, which are public; the two submit-invocations lint rules, in this
/// repository only, limit who calls them.
#[verifier::opaque]
pub open spec fn tokens_ok(r: Run) -> bool {
    &&& forall|dev: DeviceId, n: int, n2: int|
        r.logs.contains_key(dev) && 0 <= n < n2 < r.logs[dev].len() ==> entry_num(
            #[trigger] r.logs[dev][n],
        ) < entry_num(#[trigger] r.logs[dev][n2])
    &&& forall|dev: DeviceId, n: int, k: Know| #[trigger]
        knew(r, dev, n, k) ==> match k {
            Know::Submitted(s, num, e, x) => s == r.sid && num < entry_num(r.logs[dev][n])
                && exists|n0: int| #[trigger]
                logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num,
            Know::Done(s, num, e, x) => s == r.sid && num < entry_num(r.logs[dev][n]) && exists|
                n0: int,
            | #[trigger]
                logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num,
        }
    &&& forall|
        dev: DeviceId,
        n: int,
        n2: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        x: DeviceId,
        e2: EventRef,
    | #[trigger]
        knew(r, dev, n, Know::Done(s, num, e, x)) && n <= n2 && #[trigger] logged(
            r.logs,
            dev,
            n2,
            e2,
        ) ==> ref_lt(e, e2)
    &&& forall|
        dev: DeviceId,
        n: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        x: DeviceId,
        n0: int,
        e2: EventRef,
    | #[trigger]
        knew(r, dev, n, Know::Submitted(s, num, e, x)) && #[trigger] logged(r.logs, x, n0, e2)
            && entry_num(r.logs[x][n0]) == num ==> knew(r, dev, n, Know::Submitted(s, num, e2, x))
    &&& forall|
        dev: DeviceId,
        n: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        x: DeviceId,
        n0: int,
        e2: EventRef,
    | #[trigger]
        knew(r, dev, n, Know::Done(s, num, e, x)) && #[trigger] logged(r.logs, x, n0, e2)
            && entry_num(r.logs[x][n0]) == num ==> knew(r, dev, n, Know::Done(s, num, e2, x))
}

/// Trusted (the driver, and the trusted call that minted the token), conditional on our duties
/// (`submission_prefix_rules`, `invocations_args_ok`, `seal_physical`), for parts on devices: a
/// part the driver reported complete while the session's abort flag was still down (only then is a
/// `Done` given) is a part of an op in the trace that finished there; and before an entry was
/// submitted, a host entry's included, it has its effects before every op of that entry and of
/// every later entry of the log, when the part is the entry's own device's or the call held `Done`
/// for every part of the occurrence (a `Done` for one part of a joint event says nothing about its
/// other parts). For a host entry this rests jointly on the driver's report and on our wrapper
/// running the host work only after holding the token (assumption `run-host`). Tokens about host
/// work are assumption `run-host-truthful`'s (`host_order_ok`). (Control: a backend that
/// invocations `Done` before the driver reports it.)
#[verifier::opaque]
pub open spec fn completion_reports_truthful(d: Deployment, r: Run) -> bool {
    submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d) ==> {
        &&& forall|dev: DeviceId, n: int, n2: int, e: EventRef, x: DeviceId, i: int, i2: int|
         #[trigger]
            knew_done(r, dev, n, e, x) && !is_host(d.devices, x) && (x == dev || complete(
                d,
                r,
                r.sid,
                done_at(r, dev, n),
                e,
            )) && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && op_ref(
                #[trigger] r.trace.ops[i],
            ) == e && n <= n2 && #[trigger] logged(r.logs, dev, n2, op_ref(r.trace.ops[i2])) ==> i
                < i2 && !r.trace.ops[i].unfinished.contains(x)
        &&& forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId| #[trigger]
            knew_done(r, dev, n, e, x) && !is_host(d.devices, x) ==> exists|i: int|
                0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
                    && !r.trace.ops[i].unfinished.contains(x)
    }
}

/// Op `o` has a launch on a host: host work, which our own code runs.
#[verifier::opaque]
pub open spec fn op_on_host(d: Deployment, o: DeviceOp) -> bool {
    exists|l: int|
        0 <= l < contract_of(d, o.plan, o.unit as int).events[o.local as int].launches.len()
            && is_host(
            d.devices,
            (#[trigger] contract_of(
                d,
                o.plan,
                o.unit as int,
            ).events[o.local as int].launches[l]).device,
        )
}

/// The order of host work, given by assumption `run-host-truthful` (the first conjunct of
/// `coral_spec::execution::host::host_thread_logged`): host work runs on our own thread with no
/// vendor between. A host part reported done (by the trusted function that runs host work, appends
/// its entry and returns its `Done`) had finished and has its effects before every op of the entry
/// whose call held that `Done`, and of every later entry of that log; and a host log runs in order,
/// each entry finished before the next starts. It says nothing of memory, so no race can break it:
/// what a host op left in memory is `host_back_to_back`. (A device part's `Done` held by a host
/// entry is `completion_reports_truthful`'s.)
#[verifier::opaque]
pub open spec fn host_order_ok(d: Deployment, r: Run) -> bool {
    &&& forall|dev: DeviceId, n: int, n2: int, e: EventRef, x: DeviceId, i: int, i2: int|
     #[trigger]
        knew_done(r, dev, n, e, x) && is_host(d.devices, x) && (x == dev || complete(
            d,
            r,
            r.sid,
            done_at(r, dev, n),
            e,
        )) && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && op_ref(
            #[trigger] r.trace.ops[i],
        ) == e && n <= n2 && #[trigger] logged(r.logs, dev, n2, op_ref(r.trace.ops[i2])) ==> i < i2
            && !r.trace.ops[i].unfinished.contains(x)
    &&& forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId| #[trigger]
        knew_done(r, dev, n, e, x) && is_host(d.devices, x) ==> exists|i: int|
            0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(x)
    &&& forall|h: DeviceId, n: int, n2: int, i: int, i2: int|
        is_host(d.devices, h) && n < n2 && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len()
            && #[trigger] logged(r.logs, h, n, op_ref(r.trace.ops[i])) && #[trigger] logged(
            r.logs,
            h,
            n2,
            op_ref(r.trace.ops[i2]),
        ) ==> i < i2 && !r.trace.ops[i].unfinished.contains(h)
}

/// The trace's host half: a host op changes memory only at its stores. Given by assumption
/// `run-host-truthful` (`coral_spec::execution::host::host_memory_truthful`) under its conditions,
/// that no two calls race (`unordered_ops_apart_before`) among them: a GPU write that lands while
/// the host op runs changes memory outside the host op's stores. The device half is `back_to_back`.
#[verifier::opaque]
pub open spec fn host_back_to_back(d: Deployment, r: Run) -> bool {
    forall|i: int|
        0 <= i < r.trace.ops.len() && op_on_host(d, #[trigger] r.trace.ops[i]) ==> same_outside(
            r.trace.ops[i].event.m0,
            r.trace.ops[i].event.m1,
            r.trace.ops[i].event.stores,
        )
}

/// A log of a host names trace op `i`.
#[verifier::opaque]
pub open spec fn host_named(d: Deployment, r: Run, i: int) -> bool {
    exists|h: DeviceId, n: int|
        is_host(d.devices, h) && #[trigger] logged(r.logs, h, n, op_ref(r.trace.ops[i]))
}

/// The host twin of the device's waits: an earlier entry of a host log whose later entry's op is in
/// the trace ran, so its op is in the trace before that op, finished on that host. Given by
/// assumption `run-host-truthful`: a host entry is made only after the work of the entry before it
/// returned, and work that unwinds ends the session.
#[verifier::opaque]
pub open spec fn host_waits_ran(d: Deployment, r: Run) -> bool {
    forall|h: DeviceId, n: int, n2: int, e: EventRef, i2: int|
        is_host(d.devices, h) && n < n2 && 0 <= i2 < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            e,
        ) && #[trigger] logged(r.logs, h, n2, op_ref(r.trace.ops[i2])) ==> exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(h)
}

/// Every host part of a trace op is named in that host's log (assumption `run-host-truthful`'s
/// second conjunct).
#[verifier::opaque]
pub open spec fn host_parts_logged(d: Deployment, r: Run) -> bool {
    forall|i: int, dev: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(dev)
            && is_host(d.devices, dev) ==> exists|n: int| #[trigger]
            logged(r.logs, dev, n, op_ref(r.trace.ops[i]))
}

/// Part `dev` of trace op `o` ran entry `n` of `dev`'s log: an `Op` at `o`'s occurrence whose calls
/// received what the op's launches on `dev` received, with the same staged bytes; or a replay
/// listing them, whose read-back nodes are what those launches received (and no staged bytes).
#[verifier::opaque]
pub open spec fn entry_ran(d: Deployment, r: Run, dev: DeviceId, n: int, o: DeviceOp) -> bool {
    let idx = launches_on(event_of(d, r, op_ref(o)).launches, dev);
    match r.logs[dev][n] {
        Submission::Op { at, sent, staged, .. } => at == op_ref(o) && staged == o.staged
            && sent.len() == idx.len() && calls_received(o, sent, idx),
        Submission::Replay { launches: at, graph, node_of, .. } => o.staged is None
            && r.captured.contains_key((dev, graph)) && replay_received(
            r,
            dev,
            graph,
            node_of,
            at,
            o,
        ),
        Submission::Saw { .. } => false,
    }
}

/// Call `t` of an entry received what launch `idx[t]` of op `o` received, for every call. Opaque:
/// named so a proof can establish it on its own.
#[verifier::opaque]
pub open spec fn calls_received(o: DeviceOp, sent: Seq<Sent>, idx: Seq<int>) -> bool {
    forall|t: int|
        0 <= t < sent.len() ==> #[trigger] sent[t] == o.sent[idx[t] as nat] && o.sent.contains_key(
            idx[t] as nat,
        )
}

/// Every launch of op `o` that replay `at` lists has a read-back node of captured graph `graph` on
/// `dev`, which is what the launch received. Opaque: named so a proof can establish it on its own.
#[verifier::opaque]
pub open spec fn replay_received(
    r: Run,
    dev: DeviceId,
    graph: nat,
    node_of: Seq<nat>,
    at: Seq<(EventRef, nat)>,
    o: DeviceOp,
) -> bool {
    forall|j: int|
        0 <= j < at.len() && (#[trigger] at[j]).0 == op_ref(o) ==> j < node_of.len() && node_of[j]
            < r.captured[(dev, graph)].nodes.len() && o.sent.contains_key(at[j].1)
            && o.sent[at[j].1] == r.captured[(dev, graph)].nodes[node_of[j] as int]
}

/// A staged op so far, running or done: it loaded nothing and stored only bytes its staged bytes
/// cover, and each byte it stored is there afterwards. In this model the staged bytes stand for the
/// copy's host source, so a staged copy reads no modelled byte, while it runs or after. (That it
/// changed nothing else is `back_to_back`'s, for every device op.) `staged_ok` adds what a finished
/// one did.
#[verifier::opaque]
pub open spec fn staged_partial_ok(o: DeviceOp) -> bool {
    match o.staged {
        Some(b) => o.event.loads == ISet::<Addr>::empty() && o.event.stores.subset_of(b.bytes.dom())
            && forall|x: Addr| #[trigger]
            o.event.stores.contains(x) ==> o.event.m1.bytes.contains_key(x),
        None => true,
    }
}

/// A finished staged op stores exactly its staged bytes and loads none.
#[verifier::opaque]
pub open spec fn staged_ok(o: DeviceOp) -> bool {
    match o.staged {
        Some(b) => o.event.loads == ISet::<Addr>::empty() && o.event.stores == b.bytes.dom()
            && forall|x: Addr| #[trigger]
            b.bytes.contains_key(x) ==> o.event.m1.bytes.contains_key(x) && o.event.m1.bytes[x]
                == b.bytes[x],
        None => true,
    }
}

/// Device half, Trusted (the vendor), conditional on our duties (`submission_prefix_rules`,
/// `invocations_args_ok`, `seal_physical`): every device part (not host work, which is ours) of
/// every op ran the call one entry of its device's log recorded (for a replay, the call its capture
/// recorded for the node, assumption `record-capture`; `replays_match` makes it equal to the
/// expected call); and, up to a cut as in `device_safe`, what a staged upload did. Under what every
/// assumption about bytes asks (`engine_duties`, among them no data race: a kernel that writes the
/// target during the copy would make it false) and if no call with a false integer fact started
/// before op `n`, a staged op with no host launch that had to finish before `n` loaded nothing and
/// stored only inside its staged bytes, and each byte it stored is in memory (`staged_partial_ok`:
/// the vendor's copy never writes outside its destination), and a finished one stored exactly its
/// bytes (`staged_ok`: the vendor did the copy; a host op's memory is assumption
/// `run-host-truthful`'s). For `n` at the end of the trace that is every staged op, running or done
/// (`staged_ops_ok`). That "before" and "started" are read off the trace is a convention of how a
/// run is written down, said at `ops_name_events`. That the log records the calls made is trusted:
/// assumptions `record-op`, `record-replay`, `record-saw` and `record-capture`. All of it is said
/// of logs written by our wrapper, which hands over only an all-reduce sum or an all-gather of at
/// least one element, so no half ends before all have started unless an abort ends it.
pub open spec fn device_ran_logged_calls(d: Deployment, r: Run) -> bool {
    &&& submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d) ==> forall|
        i: int,
        dev: DeviceId,
    |
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(dev)
            && !is_host(d.devices, dev) ==> exists|n: int| #[trigger]
            logged(r.logs, dev, n, op_ref(r.trace.ops[i])) && entry_ran(
                d,
                r,
                dev,
                n,
                r.trace.ops[i],
            )
    &&& engine_duties(d, r) ==> forall|i: int, dev: DeviceId, n: int| #[trigger]
        part_before(d, r, i, dev, n) && !op_on_host(d, r.trace.ops[i]) && entry_facts_hold_below(
            d,
            past_run(d, r),
            n,
        ) && unordered_ops_apart_before(d, past_run(d, r), n) ==> staged_op_ok(r.trace.ops[i])
}

/// What a staged op's own bytes say of it, running or done: `staged_partial_ok`, and `staged_ok`
/// once it finished. An op that is not staged meets it. It reads the op's stores and what they left
/// there, not the memory the op started from, so it says the same of the op on its own past
/// (`past_op`).
pub open spec fn staged_op_ok(o: DeviceOp) -> bool {
    staged_partial_ok(o) && (finished(o) ==> staged_ok(o))
}

/// Every op with no host launch did what its staged bytes say: what the staged half of
/// `device_ran_logged_calls` gives once every op met its entry facts (`lemma_ownership_live`).
#[verifier::opaque]
pub open spec fn staged_ops_ok(d: Deployment, r: Run) -> bool {
    forall|i: int|
        0 <= i < r.trace.ops.len() && !op_on_host(d, #[trigger] r.trace.ops[i]) ==> staged_op_ok(
            r.trace.ops[i],
        )
}

/// Part `b` waits on part `a` through the device alone: one stream of one log, an edge of one
/// replay, or a device wait.
pub open spec fn device_order_wait(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part) -> bool {
    stream_wait(logs, a, b) || captured_wait(logs, a, b) || device_wait(logs, a, b)
}

/// Device half, Trusted (the vendor), conditional on our duties (`submission_prefix_rules`,
/// `invocations_args_ok`, `seal_physical`), between parts on devices (host order is
/// `host_order_ok`, assumption `run-host-truthful`'s): two entries of one log on one stream run in
/// log order (the copies of one list are written down so: assumption `device-runs`); a replay runs
/// the graph its capture recorded, so its edges order its ops; a device wait runs after the part it
/// names (its ticket existed: `Submitted`, `waits_backed_by_tokens`); and a part some started op
/// waits on had finished: it is in the trace, before the op (`device_waits_ran`). Host-seen order
/// is `completion_reports_truthful`'s.
pub open spec fn device_respects_waits(d: Deployment, r: Run) -> bool {
    submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d) ==> (forall|
        i: int,
        i2: int,
        d1: DeviceId,
        d2: DeviceId,
    |
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && !is_host(d.devices, d1)
            && !is_host(d.devices, d2) && #[trigger] device_order_wait(
            r.logs,
            (op_ref(r.trace.ops[i]), d1),
            (op_ref(r.trace.ops[i2]), d2),
        ) ==> i < i2 && !r.trace.ops[i].unfinished.contains(d1)) && device_waits_ran(d, r)
}

/// A part that an op of the trace waits on through the device is in the trace before it, finished
/// on its device: the stream, the graph's edge or the event lets the op start only once that part
/// has finished, and a part that finished has started. For a joint event (a synchronizing
/// collective of at least one element; in the trace only once every part has started) this rests on
/// the vendor sentence that no part of a joint event finishes before all have started, unless an
/// abort ends it, and then what stands after it is in no trace (assumption `device-runs`). The
/// entry tried just before a vendor error is waited on by nothing: its handle is dead and takes no
/// later entry, and a wait from another device needs its ticket, which was never given. (Control: a
/// stream's second op in the trace without the first is refused.)
#[verifier::opaque]
pub open spec fn device_waits_ran(d: Deployment, r: Run) -> bool {
    forall|i2: int, e: EventRef, d1: DeviceId, d2: DeviceId|
        0 <= i2 < r.trace.ops.len() && !is_host(d.devices, d1) && !is_host(d.devices, d2)
            && #[trigger] device_order_wait(r.logs, (e, d1), (op_ref(r.trace.ops[i2]), d2))
            ==> exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(d1)
}

/// `dims` are the values of the affine terms `terms` at memory `m` and arguments `args`, each at
/// least 1 and below 2^32.
pub open spec fn dims_eval(m: Mem, args: Args, terms: Seq<Affine>, dims: Seq<int>) -> bool {
    &&& dims.len() == terms.len()
    &&& forall|g: int|
        0 <= g < terms.len() ==> eval_affine(m, args, Seq::empty(), #[trigger] terms[g]) == Some(
            dims[g],
        ) && 1 <= dims[g] < 0x1_0000_0000
}

/// The indices of the launches of `ls` on device `dev`, in contract order.
pub open spec fn launches_on(ls: Seq<Launch>, dev: DeviceId) -> Seq<int> {
    Seq::new(ls.len(), |i: int| i).filter(|i: int| ls[i].device == dev)
}

/// `s` is the call expected for launch `l` of occurrence `e`: its code, its communicator and its
/// device's rank and group size there (`comm_at`), the words its slots give, its grid and block, at
/// its invocation's arguments and the event's start memory (a grid or a scalar may read a table
/// word), all words defined and fitting.
#[verifier::opaque]
pub open spec fn sent_matches(d: Deployment, r: Run, e: EventRef, l: int, s: Sent) -> bool {
    let k = e.step as int;
    let m = r.invocations[k].units[e.unit as int].events[e.local as int].m0;
    let launch = event_of(d, r, e).launches[l];
    &&& 0 <= l < event_of(d, r, e).launches.len()
    &&& s.code == launch.digest
    &&& s.comm == comm_at(event_of(d, r, e).launches, l)
    &&& s.words == received(launch, r.invocations[k].args, m)
    &&& slot_words_valid(s.words)
    &&& dims_eval(m, r.invocations[k].args, launch.grid, s.grid)
    &&& dims_eval(m, r.invocations[k].args, launch.block, s.block)
}

/// `ss` are the calls expected for part `dev` of occurrence `e`: one per launch of `e` on `dev`, in
/// contract order.
#[verifier::opaque]
pub open spec fn calls_match_launches(
    d: Deployment,
    r: Run,
    e: EventRef,
    dev: DeviceId,
    ss: Seq<Sent>,
) -> bool {
    let idx = launches_on(event_of(d, r, e).launches, dev);
    ss.len() == idx.len() && forall|t: int|
        0 <= t < ss.len() ==> sent_matches(d, r, e, idx[t], #[trigger] ss[t])
}

/// Engine half, Obligation: every entry is right. An `Op` names an occurrence of the run that its
/// device takes part in, and its calls received what that part's launches expect
/// (`calls_match_launches`); only an upload from the host is staged. The entry's stream is not
/// compared with the plan unit's: the plan's stream is a name for an order inside the plan; which
/// stream of the device carries it is the runner's choice, and `waits_cover_hb` checks the order
/// (`plan_edges_logged` holds every plan sync edge; in a deployment made from plan data, two units
/// on one plan stream are joined by one). A replay is in no host's log. It lists, for occurrences
/// of one invocation, every launch on its device, in order (by occurrence, then by launch), and its
/// edges join two of its occurrences, the first earlier. A `Saw` names occurrences of one
/// invocation.
pub open spec fn submitted_launches_ok(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n: int|
        #![trigger r.logs[dev][n]]
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() ==> match r.logs[dev][n] {
            Submission::Op { at, stream, sent, staged, .. } => {
                &&& is_event(d, r, at)
                &&& d.contracts.contains_key(
                    plan_unit(d, r.invocations[at.step as int].plan, at.unit as int).contract,
                )
                &&& parts(d, r, at).contains(dev)
                &&& calls_match_launches(d, r, at, dev, sent)
                &&& staged is Some ==> is_upload(d, r, at)
            },
            Submission::Replay { launches: at, edges, .. } => {
                &&& !is_host(d.devices, dev)
                &&& forall|j: int|
                    0 <= j < at.len() ==> is_event(d, r, (#[trigger] at[j]).0)
                        && d.contracts.contains_key(
                        plan_unit(
                            d,
                            r.invocations[at[j].0.step as int].plan,
                            at[j].0.unit as int,
                        ).contract,
                    ) && at[j].1 < event_of(d, r, at[j].0).launches.len() && event_of(
                        d,
                        r,
                        at[j].0,
                    ).launches[at[j].1 as int].device == dev && at[j].0.step == at[0].0.step
                &&& forall|j: int, l: int|
                    0 <= j < at.len() && 0 <= l < event_of(d, r, at[j].0).launches.len()
                        && #[trigger] event_of(d, r, at[j].0).launches[l].device == dev ==> exists|
                        j2: int,
                    |
                        0 <= j2 < at.len() && #[trigger] at[j2] == (at[j].0, l as nat)
                &&& forall|j: int, j2: int|
                    0 <= j < j2 < at.len() ==> ref_lt((#[trigger] at[j]).0, (#[trigger] at[j2]).0)
                        || (at[j].0 == at[j2].0 && at[j].1 < at[j2].1)
                &&& forall|e: EventRef, e2: EventRef| #[trigger]
                    edges.contains((e, e2)) ==> ref_lt(e, e2) && entry_has(r.logs[dev][n], e)
                        && entry_has(r.logs[dev][n], e2)
            },
            Submission::Saw { refs, .. } => forall|e: EventRef, e2: EventRef| #[trigger]
                refs.contains(e) && #[trigger] refs.contains(e2) ==> e.step == e2.step,
        }
}

/// Engine half, Obligation: each device's log lists its occurrences in increasing `EventRef` order
/// across entries, so the ops of one replay are a contiguous range of that device's events; and a
/// `Saw` names only occurrences some device's log holds, each before every later entry of its own
/// log.
#[verifier::opaque]
pub open spec fn logs_ordered(r: Run) -> bool {
    &&& forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        n1 < n2 && #[trigger] logged(r.logs, dev, n1, e1) && #[trigger] logged(r.logs, dev, n2, e2)
            ==> ref_lt(e1, e2)
    &&& forall|dev: DeviceId, n: int, n2: int, e: EventRef, e2: EventRef|
        r.logs.contains_key(dev) && 0 <= n < n2 && #[trigger] entry_saw(r.logs[dev][n]).contains(e)
            && #[trigger] logged(r.logs, dev, n2, e2) ==> ref_lt(e, e2)
    &&& forall|dev: DeviceId, n: int, e: EventRef|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_saw(
            r.logs[dev][n],
        ).contains(e) ==> exists|dev2: DeviceId, n2: int| #[trigger] logged(r.logs, dev2, n2, e)
}

/// Engine half, Obligation: every wait names a real part: an occurrence of the run, a participant
/// of it, and an entry of that participant's own log holds it. A device wait names a device part
/// (host work has no ticket), and a host entry waits only on parts whose `Done` its call holds.
/// (That a device wait's ticket was recorded before the waiting entry was submitted is the
/// backend's ticket type: `device_respects_waits`'s assumption.)
#[verifier::opaque]
pub open spec fn waits_named(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n: int, w: Wait|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_waits(
            r.logs[dev][n],
        ).contains(w) ==> is_event(d, r, wait_ref(w)) && parts(d, r, wait_ref(w)).contains(
            wait_dev(w),
        ) && (exists|n0: int| #[trigger] logged(r.logs, wait_dev(w), n0, wait_ref(w))) && (
        w is Device ==> !is_host(d.devices, wait_dev(w))) && (is_host(d.devices, dev)
            ==> w is HostObserved)
}

/// The occurrence a wait names.
pub open spec fn wait_ref(w: Wait) -> EventRef {
    match w {
        Wait::Device(e, _) => e,
        Wait::HostObserved(e, _) => e,
    }
}

/// The device whose part a wait names.
pub open spec fn wait_dev(w: Wait) -> DeviceId {
    match w {
        Wait::Device(_, x) => x,
        Wait::HostObserved(_, x) => x,
    }
}

/// Step `k` of a node path is an edge of the read-back graph. (A function of its own, so the path's
/// quantifier triggers on it.)
pub open spec fn node_link(c: RecordedGraph, path: Seq<nat>, k: int) -> bool {
    c.edges.contains((path[k], path[k + 1]))
}

/// Node `b` of a read-back graph comes after node `a`: a chain of its edges joins them.
#[verifier::opaque]
pub open spec fn node_before(c: RecordedGraph, a: nat, b: nat) -> bool {
    exists|path: Seq<nat>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
            0 <= k < path.len() - 1 ==> #[trigger] node_link(c, path, k)
}

/// **Nothing of a captured graph runs beside a collective**: of a collective and any other call,
/// the earlier in the graph's list of nodes ends before the later starts. A plan orders two
/// launches where they share memory, so it does not ask for this; the backend does.
#[verifier::opaque]
pub open spec fn nothing_beside_a_collective(c: RecordedGraph) -> bool {
    forall|a: nat, b: nat|
        #![trigger node_before(c, a, b)]
        a < b < c.nodes.len() && (c.nodes[a as int].comm is Some || c.nodes[b as int].comm is Some)
            ==> node_before(c, a, b)
}

/// **The calls of a vendor's library run one after the other in a captured graph**: of two nodes
/// that the graph marks as such (`RecordedGraph::library`), the earlier in the list of nodes ends
/// before the later starts. No contract names the state that a library may keep between its calls,
/// so no plan asks for this; the backend does.
#[verifier::opaque]
pub open spec fn library_calls_in_line(c: RecordedGraph) -> bool {
    forall|a: nat, b: nat|
        #![trigger node_before(c, a, b)]
        a < b < c.nodes.len() && c.library.contains(a) && c.library.contains(b) ==> node_before(
            c,
            a,
            b,
        )
}

/// Entry `s` of device `dev`'s log is, if a replay, its graph as the backend recorded it. `node_of`
/// maps the entry's launches one to one onto the graph's nodes; node `node_of[j]` is the call
/// expected for launch `at[j]` (`sent_matches`: compared on what the call receives, so one capture
/// serves invocations whose other arguments differ, such as the count of live items); every edge
/// joins two nodes; and when the entry claims `(e, e2)`, every node of `e` comes before every node
/// of `e2` along the graph's edges. The graph may hold more edges than the entry claims (a
/// collective library adds one between consecutive collectives on a communicator): more order can
/// only help, so edge lists are never compared for equality. Consecutive launches of one event on
/// this device keep their contract order in the graph, and nothing runs beside a collective there
/// (`nothing_beside_a_collective`), nor one call of a vendor's library beside another
/// (`library_calls_in_line`). One node per launch: the invocation has one node a call, however many
/// the vendor's library added for it (assumption `record-capture`).
#[verifier::opaque]
pub open spec fn replay_ok(d: Deployment, r: Run, dev: DeviceId, s: Submission) -> bool {
    match s {
        Submission::Replay { launches: at, graph, node_of, edges, .. } => {
            let c = r.captured[(dev, graph)];
            &&& r.captured.contains_key((dev, graph))
            &&& c.nodes.len() == at.len() && node_of.len() == at.len()
            &&& nothing_beside_a_collective(c)
            &&& library_calls_in_line(c)
            &&& forall|j: int| 0 <= j < at.len() ==> #[trigger] node_of[j] < c.nodes.len()
            &&& forall|j: int, j2: int|
                0 <= j < at.len() && 0 <= j2 < at.len() && j != j2 ==> #[trigger] node_of[j]
                    != #[trigger] node_of[j2]
            &&& forall|a: nat, b: nat| #[trigger]
                c.edges.contains((a, b)) ==> a < c.nodes.len() && b < c.nodes.len()
            &&& forall|j: int|
                0 <= j < at.len() ==> sent_matches(
                    d,
                    r,
                    (#[trigger] at[j]).0,
                    at[j].1 as int,
                    c.nodes[node_of[j] as int],
                )
            &&& forall|j: int, j2: int|
                0 <= j < at.len() && 0 <= j2 < at.len() && #[trigger] edges.contains(
                    (at[j].0, at[j2].0),
                ) ==> node_before(c, node_of[j], node_of[j2])
            &&& forall|j: int|
                0 <= j < at.len() - 1 && (#[trigger] at[j]).0 == at[j + 1].0 ==> node_before(
                    c,
                    node_of[j],
                    node_of[j + 1],
                )
        },
        _ => true,
    }
}

/// Engine half, Obligation: every replay entry matches its graph as the backend recorded it
/// (`replay_ok`).
#[verifier::opaque]
pub open spec fn replays_match(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n: int|
        #![trigger r.logs[dev][n]]
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() ==> replay_ok(
            d,
            r,
            dev,
            r.logs[dev][n],
        )
}

/// The communicator of occurrence `e`'s collective, if it is one (its first launch's).
pub open spec fn comm_of(d: Deployment, r: Run, e: EventRef) -> Option<CommId> {
    event_comm(event_of(d, r, e))
}

/// Part `p` has been handed over: some entry of its device's log holds it.
#[verifier::opaque]
pub open spec fn part_logged(logs: IMap<DeviceId, SubmitLog>, p: Part) -> bool {
    exists|n: int| #[trigger] logged(logs, p.1, n, p.0)
}

/// Launch `l`'s peer is a host (an upload or a readback).
pub open spec fn peer_is_host(d: Deployment, l: Launch) -> bool {
    match l.peer {
        Some(h) => is_host(d.devices, h),
        None => false,
    }
}

/// Occurrence `e` is an upload from the host: one launch on a device whose peer is a host, and the
/// contract's writes name a buffer that is not on a host (decided from the contract, not from the
/// bytes one invocation writes, so a copy of no items is still what its contract says). A copy with
/// a host peer that writes host buffers only is a readback.
#[verifier::opaque]
pub open spec fn is_upload(d: Deployment, r: Run, e: EventRef) -> bool {
    let f = d.plans[r.invocations[e.step as int].plan as int].frame;
    &&& event_of(d, r, e).launches.len() == 1
    &&& peer_is_host(d, event_of(d, r, e).launches[0])
    &&& !is_host(d.devices, event_of(d, r, e).launches[0].device)
    &&& exists|w: int, b: BufferId|
        0 <= w < event_of(d, r, e).writes.len() && #[trigger] cells_in(
            event_of(d, r, e).writes[w].write_units,
            b,
        ) && !is_host(d.devices, buffer_device(f, b))
}

/// The bytes occurrence `e`'s write views cover at its invocation's arguments and its start memory.
#[verifier::opaque]
pub open spec fn event_write_bytes(d: Deployment, r: Run, e: EventRef) -> ISet<Addr> {
    let k = e.step as int;
    ISet::new(
        |x: Addr|
            exists|w: int|
                0 <= w < event_of(d, r, e).writes.len() && #[trigger] view_write_bytes(
                    r.invocations[k].units[e.unit as int].events[e.local as int].m0,
                    r.invocations[k].args,
                    event_of(d, r, e).writes[w],
                ).contains(x),
    )
}

/// Engine half, Obligation: every upload is an `Op` whose bytes the host staged, every staged `Op`
/// covers exactly the copy's write range, and no replay holds an upload. That holds of every
/// invocation, the weight load's (invocation 0) too: so the integer facts after an upload are
/// always the engine's to check (`entries_checked`), and none is left to a device assumption. (That
/// a staging slot is unchanged until its copy is observed done is the runner's host waits:
/// `host_buffers_ordered`.)
#[verifier::opaque]
pub open spec fn uploads_staged(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n: int|
        #![trigger r.logs[dev][n]]
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() ==> match r.logs[dev][n] {
            Submission::Op { at, staged, .. } => is_event(d, r, at) && (staged is Some || is_upload(
                d,
                r,
                at,
            )) ==> match staged {
                Some(b) => b.bytes.dom() == event_write_bytes(d, r, at),
                None => false,
            },
            Submission::Replay { launches: at, .. } => forall|j: int|
                0 <= j < at.len() ==> !is_upload(d, r, (#[trigger] at[j]).0),
            Submission::Saw { .. } => true,
        }
}

/// The submitter's rules over every entry made so far (the run may stop anywhere, even inside an
/// invocation): each entry is right, no part is handed over twice, the submitted waits imply
/// happens-before (per part too), every host-seen wait has the answers it needs, and every wait
/// points forward (`fences_forward`: a wait on something later could hang a device, which would
/// make every device assumption false). Three members are not the runner's duty: `host_order_ok`,
/// `host_waits_ran` and `host_parts_logged` say what host work did, and the trusted assumption
/// `run-host-truthful` gives them (`host_thread_logged`). They stand here because the runner's
/// duties mean something about the trace only together with them (`lemma_plan_edges_closed`). For
/// these three that assumption asks at most `submissions_at_most_once` and `host_entries_own`,
/// never these rules as a whole, so there is no circle. Opaque: a proof that reads one of them
/// reveals it; proofs that only pass `device_trace_submits_ok` along do not pay for its
/// quantifiers.
#[verifier::opaque]
pub open spec fn submission_prefix_rules(d: Deployment, r: Run) -> bool {
    &&& submitted_launches_ok(d, r)
    &&& submissions_at_most_once(r)
    &&& logs_ordered(r)
    &&& waits_named(d, r)
    &&& replays_match(d, r)
    &&& comm_ordered(d, r)
    &&& uploads_staged(d, r)
    &&& kept_uploads_ok(d, r)
    &&& tokens_ok(r)
    &&& slots_kept(d, r)
    &&& host_order_ok(d, r)
    &&& host_waits_ran(d, r)
    &&& host_parts_logged(d, r)
    &&& waits_cover_hb(d, r)
    &&& waits_backed_by_tokens(d, r)
    &&& fences_forward(r)
    &&& ops_name_events(r)
    &&& early_parts_apart(d, r)
}

/// No part is handed over twice: a participant's part of an event is in at most one entry of its
/// log.
#[verifier::opaque]
pub open spec fn submissions_at_most_once(r: Run) -> bool {
    forall|dev: DeviceId, n: int, n2: int, e: EventRef| #[trigger]
        logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, dev, n2, e) ==> n == n2
}

/// Some op of the trace is event `j` of unit `u` of invocation `k2`. Opaque: `lemma_event_op` reads
/// it.
#[verifier::opaque]
pub open spec fn has_op(r: Run, k2: int, u: int, j: int) -> bool {
    exists|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k2 && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == j
}

/// Invocations `0..=k` ran to the end: every participant's part of each of their events was handed
/// over, each of their events has a trace op, and none of those ops is unfinished. A run observed
/// while a later invocation is under way meets this for the invocations before it.
#[verifier::opaque]
pub open spec fn invocations_complete(d: Deployment, r: Run, k: int) -> bool {
    let ops = forall|k2: int, u: int, j: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= j
            < r.invocations[k2].units[u].events.len() ==> #[trigger] has_op(r, k2, u, j);
    &&& forall|k2: int, u: int, j: int, dev: DeviceId|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= j
            < r.invocations[k2].units[u].events.len() && #[trigger] parts(
            d,
            r,
            EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
        ).contains(dev) ==> exists|n: int| #[trigger]
            logged(r.logs, dev, n, EventRef { step: k2 as nat, unit: u as nat, local: j as nat })
    &&& ops
    &&& forall|i: int|
        0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step <= k ==> finished(
            r.trace.ops[i],
        )
}

/// Engine half, Obligation: a part handed over whose op is not in the trace yet, and which may have
/// stored something all the same (`runs_early`: an early part of a joint op whose other parts have
/// not all started, or work of the host's own that ended before it was done), keeps off what other
/// invocations' trace ops name: for every trace op `i` of another invocation, the contract's write
/// bytes of its event (at its invocation's start memory and arguments, not the stores observed,
/// which only a device assumption could vouch for) miss the bytes that `i`'s contract names
/// (`contract_consults`), unless every part of `i` that may meet it is ordered with it by the logs:
/// a part path between the two, in either direction, or that part of `i` is in no log. Vacuous on a
/// run whose invocations all ran to the end. From the same leases as
/// `unordered_invocations_disjoint`: a launch holds the bytes its contract may write from the
/// moment it is handed over.
///
/// In both clauses the parts that need the path are those that share a GPU, or whose events share a
/// host byte one of them may write (`order_meet`). `lemma_order_meet_covers` shows that no host
/// byte is lost by that choice. The host half speaks of the two events and not of the parts; in an
/// accepted plan an event that names a host buffer has one part (`host_buffers_have_one_use`,
/// checked at open).
///
/// The first clause speaks of trace ops of other invocations. The second asks the same of trace ops
/// of the early part's own invocation, for the pairs that invocation's plan orders
/// (`plan_ordered`). It does not ask it of two events of one invocation that the plan leaves
/// unordered, two that do not meet among them, also when one names the other: `plan_accesses_safe`
/// covers those (its "unordered" is `plan_hb` neither way: such an event writes nothing the other
/// reads or writes). `plan_accesses_safe` is a part of `seal_physical`, which stands beside these
/// rules wherever a device assumption asks them.
///
/// A collective of which only one device's half was handed over, and another event of its
/// invocation:
/// - The other event is in no log: it was not handed over, so nothing races.
/// - It is in the trace, on another device: the half asks nothing of it there, because no part of a
///   joint event runs ahead of the others (the vendor sentence at `device_waits_ran`, said of logs
///   written by our wrapper, which hands over only an all-reduce sum or an all-gather of at least
///   one element, so no half ends before all have started unless an abort ends it); the missing
///   half will stand after it in that device's log.
/// - The host half of `order_meet` is per event, not per part. It asks no path of one half of a
///   collective, because an event with a host byte has one part (the engine's
///   `lemma_host_event_one_part`). A plan with a collective over host memory would need this rule
///   per part first.
///
/// This state can last: if the other device's hand-over fails, one half of the collective stays
/// logged and the plan's earlier event never is. These rules hold of such a run, so the device
/// assumptions are trusted of it too; the final claim drops that last invocation.
///
/// It is proved from no device assumption that asks the submission rules, since it is one of these
/// rules. Two of its cases cannot occur on a real run, and a proof that reads it could refute them
/// from the device assumptions: a path from the early part to a part of `i` (`i` cannot start
/// before the early part ends, and that part runs only once every part of its event has started,
/// which puts the event in the trace: `device_waits_ran`), and a part of `i` in no log (every GPU
/// part of a trace op is named in its device's log: `device_ran_logged_calls`; a host part:
/// `host_thread_logged`).
#[verifier::opaque]
pub open spec fn early_parts_apart(d: Deployment, r: Run) -> bool {
    &&& forall|e: EventRef, x: DeviceId, i: int|
        #![trigger part_logged(r.logs, (e, x)), r.trace.ops[i]]
        part_logged(r.logs, (e, x)) && is_event(d, r, e) && runs_early(d, event_of(d, r, e))
            && !op_present(r, e) && 0 <= i < r.trace.ops.len() && r.trace.ops[i].step != e.step
            ==> event_write_bytes(d, r, e).disjoint(contract_consults(d, r, i)) || forall|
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
            ) || part_path(r.logs, (e, x), (op_ref(r.trace.ops[i]), y))
    &&& forall|e: EventRef, x: DeviceId, i: int|
        #![trigger part_logged(r.logs, (e, x)), r.trace.ops[i]]
        part_logged(r.logs, (e, x)) && is_event(d, r, e) && runs_early(d, event_of(d, r, e))
            && !op_present(r, e) && 0 <= i < r.trace.ops.len() && r.trace.ops[i].step == e.step
            && plan_ordered(d, r, e, op_ref(r.trace.ops[i])) ==> event_write_bytes(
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
            ) || part_path(r.logs, (e, x), (op_ref(r.trace.ops[i]), y))
}

/// Work of event `e` that is in no trace may have stored something: a half of a collective runs
/// before the other has started, and our own host code may stop part way. A call of one launch on a
/// GPU stands in the trace from the moment it starts, so one that is in none has stored nothing.
/// One more shape is left out, which may have stored something: a host call of one launch with a
/// peer, another host thread's copy. `host_memory_truthful` refuses such a run, since a host buffer
/// has one use; the device assumptions do not ask that. No run of ours has one: the runner's copies
/// are a GPU's.
pub open spec fn runs_early(d: Deployment, e: AtomicEvent) -> bool {
    e.launches.len() > 1 || host_static::host_run(d, e)
}

/// Occurrence `e` has an op in the trace.
#[verifier::opaque]
pub open spec fn op_present(r: Run, e: EventRef) -> bool {
    exists|j: int| 0 <= j < r.trace.ops.len() && #[trigger] op_ref(r.trace.ops[j]) == e
}

/// Every trace op names an event of the invocations, with that invocation's plan, and no two ops
/// name the same one. True at every moment of a run: an op enters the trace only once all its parts
/// have been handed over and have started. The trace lists the ops in the order in which their last
/// parts started. That is a convention of how a run is written down: no formula says it of ops that
/// nothing orders, and what the assumptions say of "before op `n`" rests on it. The trace of a
/// session that began an abort: assumption `device-runs`, "Which runs".
#[verifier::opaque]
pub open spec fn ops_name_events(r: Run) -> bool {
    &&& forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() ==> r.trace.ops[i].step < r.invocations.len()
            && r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan
            && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
            && r.trace.ops[i].local
            < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len()
    &&& forall|i: int, i2: int|
        0 <= i < i2 < r.trace.ops.len() ==> (#[trigger] r.trace.ops[i]).step != (
        #[trigger] r.trace.ops[i2]).step || r.trace.ops[i].unit != r.trace.ops[i2].unit
            || r.trace.ops[i].local != r.trace.ops[i2].local
}

/// Trace op `i` is named by an `Op` or `Replay` entry of some log. Named so that
/// `device_trace_logged`'s first clause has a ground trigger: a proof reveals it and gives the
/// witness per op; a reader reveals it at the op it has.
#[verifier::opaque]
pub open spec fn op_logged(r: Run, i: int) -> bool {
    exists|x: DeviceId, n: int| #[trigger] logged(r.logs, x, n, op_ref(r.trace.ops[i]))
}

/// Device half, Trusted (the vendor runs only what a log entry handed over; our wrapper logs every
/// call it makes, the entry of a call that returned an error and may be in flight included; a
/// host's op runs only inside HostSide's calls, which log it): every op of the trace is named by an
/// `Op` or `Replay` entry of some log; its plan number is its invocation's plan (a name we give
/// it); and no two ops of the trace name one occurrence, if each occurrence is the work of one op.
/// That takes the facts below, each proved without this assumption:
/// - no log holds an occurrence in two entries (`submissions_at_most_once`);
/// - every entry hands over its device's own part of the event, and a replay lists each launch once
///   (`submitted_launches_ok`);
/// - a replayed graph has one node for each launch its entry lists (`replays_match`);
/// - an event with launches on several devices names one communicator on each (`seal_physical`),
///   and none of those devices is a host (`host_buffers_have_one_use`: an event on several devices
///   uses a buffer on each, and an event that uses a host buffer has one launch), so its parts are
///   one collective call and one op;
/// - every GPU makes its calls on a communicator in one order and skips none (`comm_ordered`), so
///   the calls that the library joins are the parts of one event, since each event makes one call
///   on each GPU of its communicator (`seal_physical`, its clause `collectives_call_every_device`).
///   That these GPUs joined one vendor group of their own is said of our wrapper (the Limit at
///   `comm_ordered`).
///
/// The first counts one log at a time. Alone it allows two GPUs that each run a kernel of their own
/// under one name (`lemma_two_gpus_one_name`), a graph that runs one launch twice
/// (`lemma_replay_one_name_twice`), two hosts that each run their part of one event
/// (`lemma_two_hosts_one_name`), and two GPUs whose n-th calls are for two events
/// (`lemma_skipped_call`, `lemma_swapped_calls`, and with other plans `lemma_two_launches_one_gpu`,
/// `lemma_other_gpus`): `core/theorems/src/execution/run/submit/one_op_controls.rs`. The first two
/// clauses read no op's parts, so they cover an op whose name is out of range too.
#[verifier::opaque]
pub open spec fn device_trace_logged(d: Deployment, r: Run) -> bool {
    let once = submissions_at_most_once(r) && submitted_launches_ok(d, r) && replays_match(d, r)
        && comm_ordered(d, r) && seal_physical(d) && host_buffers_have_one_use(d);
    &&& forall|i: int| 0 <= i < r.trace.ops.len() ==> #[trigger] op_logged(r, i)
    &&& forall|i: int|
        0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step < r.invocations.len()
            ==> r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan
    &&& once ==> forall|i: int, i2: int|
        0 <= i < i2 < r.trace.ops.len() ==> op_ref(#[trigger] r.trace.ops[i]) != op_ref(
            #[trigger] r.trace.ops[i2],
        )
}

/// The submitted event occurrences of the invocations and the trace's ops correspond one to one:
/// every entry made is right (`submission_prefix_rules`, which also says each op names one event of
/// the invocations) and every invocation ran to the end (`invocations_complete`), so every event
/// has a finished op. No byte or access-set equality (`invocations_replay` relates the bytes). An
/// obligation of the submitter (never Trusted).
pub open spec fn device_trace_submits_ok(d: Deployment, r: Run) -> bool {
    &&& submission_prefix_rules(d, r)
    &&& invocations_complete(d, r, r.invocations.len() - 1)
}

/// The ghost invocations are the submission-order replay of the device trace: the trace starts from
/// the first invocation's entry memory, and every op's invocation event has the op's loads and
/// stores and ends in its start memory with the op's stores applied. A conjunct of `run_wf`: the
/// invocations are a ghost function of the trace (built by replaying it, with `invocations_ok`
/// chaining them), so no theorem takes it as a separate premise. Any trace has such invocations; it
/// needs no race freedom and claims nothing about the device.
pub open spec fn invocations_replay(d: Deployment, r: Run) -> bool {
    &&& r.invocations.len() > 0 ==> r.trace.mem0 == invocation_entry(r.invocations[0])
    &&& forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step < r.invocations.len()
            && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
            && r.trace.ops[i].local
            < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len()
            ==> op_replayed(r, i)
}

/// Op `i`'s invocation event has the op's loads and stores and ends in its start memory with the
/// op's stores applied.
pub open spec fn op_replayed(r: Run, i: int) -> bool {
    let e =
        r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events[r.trace.ops[i].local as int];
    &&& e.loads == r.trace.ops[i].event.loads
    &&& e.stores == r.trace.ops[i].event.stores
    &&& e.m1 == apply(e.m0, r.trace.ops[i].event)
}

/// The trace's device half: ops run back to back from the first memory, and each op with no host
/// launch changes memory only at its stores.
#[verifier::opaque]
pub open spec fn back_to_back(d: Deployment, r: Run) -> bool {
    &&& r.trace.ops.len() > 0 ==> r.trace.ops[0].event.m0 == r.trace.mem0
    &&& forall|i: int|
        0 <= i < r.trace.ops.len() - 1 ==> #[trigger] r.trace.ops[i].event.m1 == r.trace.ops[i
            + 1].event.m0
    &&& forall|i: int|
        0 <= i < r.trace.ops.len() && !op_on_host(d, #[trigger] r.trace.ops[i]) ==> same_outside(
            r.trace.ops[i].event.m0,
            r.trace.ops[i].event.m1,
            r.trace.ops[i].event.stores,
        )
}

/// An op's unfinished devices are devices of its parts (its parts still running). What an op lists,
/// not a fact about memory: no race can break it.
#[verifier::opaque]
pub open spec fn unfinished_in_parts(d: Deployment, r: Run) -> bool {
    forall|i: int|
        0 <= i < r.trace.ops.len() ==> (#[trigger] r.trace.ops[i]).unfinished.subset_of(
            parts(d, r, op_ref(r.trace.ops[i])),
        )
}

/// Trusted (the device), conditional on our duties (`submission_prefix_rules`,
/// `invocations_args_ok`, `seal_physical`): an op's running parts are parts of it
/// (`unfinished_in_parts`), and, under what every assumption about bytes asks (`engine_duties`,
/// among them no data race) and with every call's integer facts met (`entry_facts_hold_below` of
/// the whole past run), the trace's device half (`back_to_back`): two calls that write one byte at
/// a time fit no order of whole calls, and a call with a false fact may write outside its contract
/// while another runs. The proof of those facts reads each op on its own past and never this half,
/// so it is read after them. Host ops are assumption `run-host-truthful`'s (`host_back_to_back`).
/// Host writes the log cannot see are not excluded by any rule here: that the host writes modelled
/// memory only through logged work rests on types of the engine: the host fills a slot only by the
/// call that logs the fill, in a log of the slot's own session, and the runner is made of all of
/// the session's logs. All memory is given out before the first submission by a `requires` of
/// `Sides::new`, and by type only an open arena can ask a handle for memory (`AllocPermit`). That
/// it rewrites a staging slot only after its copy's `Done` rests on the copy's ticket, which holds
/// the slot until then (the trust assumption of each backend's memory). Two parts of it speak of
/// host ops too: that an op starts from the memory the op before it left, and that a running part
/// is a part of its op. Of those, that no host write is missing from the logs is ours, by the types
/// above. All of it is said of logs written by our wrapper, which hands over only an all-reduce sum
/// or an all-gather of at least one element, so no half ends before all have started unless an
/// abort ends it.
pub open spec fn device_trace_wf_ok(d: Deployment, r: Run) -> bool {
    &&& submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
        ==> unfinished_in_parts(d, r)
    &&& engine_duties(d, r) && entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int)
        && unordered_ops_apart_before(d, past_run(d, r), r.trace.ops.len() as int) ==> back_to_back(
        d,
        r,
    )
}

/// Device semantics: given our duties, the trace is well formed, its host ops included
/// (`host_back_to_back`, trusted, our own host work); the device ran what each log entry handed
/// over and honoured its order (Trusted, the vendor); the tokens each submit call recorded are true
/// (Trusted, the backend wrapper and the driver); and our duties hold (`device_trace_submits_ok`,
/// Obligation: the submitter's), with no data race between what the submitted calls name
/// (`contracts_apart`, Obligation: the engine's order).
pub open spec fn device_trace_ok(d: Deployment, r: Run) -> bool {
    &&& device_trace_wf_ok(d, r)
    &&& back_to_back(d, r)
    &&& host_back_to_back(d, r)
    &&& device_ran_logged_calls(d, r)
    &&& staged_ops_ok(d, r)
    &&& device_respects_waits(d, r)
    &&& completion_reports_truthful(d, r)
    &&& device_trace_submits_ok(d, r)
    &&& contracts_apart(d, r)
}

} // verus!
