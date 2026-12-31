//! **What the proofs about each operation share**: the events in their one order, the trace that
//! runs them in it, and records written over that trace. Each proof has its own file: `received`
//! (what each GPU call received), `host` (the host's work), `records` (the records), `units` (the
//! kernels), `staged` (staged copies).
use super::build::*;
use super::rows::*;
use super::*;
use coral_spec::execution::run::written::*;
use coral_runtime_plugin::plugin::host::*;
use coral_spec::execution::host::*;

verus! {

/// The events of the session, in order.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where records, units, host, staged and join read its body.
pub open(super) spec fn events_of(c: SerialRunInputs) -> Seq<EventRef> {
    run_events(c.r.invocations, c.r.invocations.len())
}

/// The trace: all that can run, each event with its effect, from `mem0`.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where join read its body.
pub open(super) spec fn device_trace_of(c: SerialRunInputs, mem0: Mem) -> DeviceTrace {
    serial_device_trace(c.r, can_run(c.d, c.r), does(c), mem0)
}

/// The memory before event `n`.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where records, units, host and staged read its body.
pub open(super) spec fn stand_at(c: SerialRunInputs, mem0: Mem, n: nat) -> Mem {
    stand(c, events_of(c), can_run(c.d, c.r), mem0, n)
}

/// The run's records are written from a list of submitted ones and the run's trace.
#[verifier::opaque]
pub open spec fn written_so(d: Deployment, w: Run) -> bool {
    exists|l: Seq<SubmittedInvocation>, bodies: BodyValues|
        plans_run(d, l) && w.invocations == #[trigger] written(d, l, w.trace, bodies)
}

/// **`w` is a run of the same session over that trace.**
#[verifier::opaque]
pub open spec fn over(c: SerialRunInputs, w: Run, mem0: Mem) -> bool {
    &&& w.trace == device_trace_of(c, mem0) && alike(c.r, w) && w.captured == c.r.captured
    &&& log_rules(c.d, c.r) && log_rules(c.d, w) && submissions_at_most_once(w)
    &&& written_so(c.d, w) && ops_name_events(w)
    &&& forall|k: int|
        0 <= k < w.invocations.len() ==> (#[trigger] w.invocations[k]).args
            == c.r.invocations[k].args
}

/// Op `i` of `w` is the op of event `n`: what it is, and from what memory.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where each caller of `lemma_op_at` read its body.
pub open(super) spec fn op_is_at(c: SerialRunInputs, w: Run, mem0: Mem, i: int, n: int) -> bool {
    let (es, pick) = (events_of(c), can_run(c.d, c.r));
    let e = es[n];
    &&& 0 <= n < es.len() && pick(e) && all_parts(c.d, c.r, e)
    &&& w.trace.ops[i] == (DeviceOp {
        event: moved(effect(c, e), stand_at(c, mem0, n as nat)),
        ..bare_op(c, e, sent_for(c, e), staged_for(c, e))
    })
}

/// Which event op `i` is.
pub proof fn lemma_op_at(c: SerialRunInputs, w: Run, mem0: Mem, i: int) -> (n: int)
    requires
        over(c, w, mem0) && 0 <= i < w.trace.ops.len(),
    ensures
        op_is_at(c, w, mem0, i, n),
{
    reveal(over);
    lemma_can_run_closed(c.d, c.r);
    lemma_op_stands(c, can_run(c.d, c.r), mem0, i)
}

/// Op `i`'s record is the op: the same memory before and after, the same loads and stores.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where staged and units read its body.
pub open(super) spec fn rec_is_op(w: Run, i: int) -> bool {
    let o = w.trace.ops[i];
    w.invocations[o.step as int].units[o.unit as int].events[o.local as int] == o.event
}

/// The first memory holds each source of the host's work, and nothing on a GPU.
#[verifier::opaque]
pub open spec fn holds_sources(
    d: Deployment,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    m: Mem,
) -> bool {
    &&& forall|k: (DeviceId, int), a: Addr|
        ran.contains_key(k) && #[trigger] source_byte(ran[k], a) is Some ==> m.bytes.contains_key(a)
            && Some(m.bytes[a]) == source_byte(ran[k], a)
    &&& forall|a: Addr| #[trigger] m.bytes.contains_key(a) ==> is_host(d.devices, a.device)
}

/// **(b) The bytes that the host reads brought back are the ones that this run had there**: each
/// read's answer comes from the events before it.
#[verifier::opaque]
pub open spec fn host_reads_match_run(c: SerialRunInputs, mem0: Mem) -> bool {
    forall|n: int|
        0 <= n < events_of(c).len() && can_run(c.d, c.r)(#[trigger] events_of(c)[n])
            ==> host_read_matches(c, stand_at(c, mem0, n as nat), events_of(c)[n])
}

/// **(c) What the session sent back from a kept slot is what this run's copy had left there**, in
/// each run over this job. The bytes sent are the session's own, while the run comes from the given
/// results. So, as with the host reads, this asks of the results that they left exactly these
/// bytes.
#[verifier::opaque]
pub open spec fn kept_slots_match_run(c: SerialRunInputs, mem0: Mem) -> bool {
    forall|w: Run| #[trigger] over(c, w, mem0) ==> kept_left(c.d, w)
}

/// If `e` is a host read, its answer is what `m` holds there.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where host and told read its body.
pub open(super) spec fn host_read_matches(c: SerialRunInputs, m: Mem, e: EventRef) -> bool {
    work_for(c, e) matches Some(HostWorkEntry::Read { src, bytes }) ==> holds_at(m, src, bytes)
}

} // verus!
