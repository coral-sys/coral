//! **What a device that runs compiled programs did, as the trace that the claim speaks of.** The
//! device keeps no bytes at addresses, so nobody can point at its trace. This module writes one
//! down from what there is: the arrays that lay on it at the start, and for each call that began,
//! in order, the arrays that it gave (`History`, `trace_of`). The theorem is that this trace meets
//! every assumption of `execution_assumptions` that speaks of the device
//! (`theorem_device_assumptions`), if each call kept to its event and the device ran its one queue
//! in order. So these assumptions can be true of a real run, and what they rest on is said in the
//! words of such a device.
//!
//! The log may be longer than the history: a launch that waits behind another one is logged and has
//! not begun, and so is a last one that failed. The last call that began may still run, or have
//! failed in the middle. Until a call has ended, no byte of its results is anyone's to read, so it
//! stored none yet.
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::{
    contract_reads, lemma_apart_less, lemma_event_to, lemma_past_is_device_trace,
};
use crate::laid::*;
#[cfg(verus_keep_ghost)]
use crate::program::*;
pub use variants::CallEffect;
use vstd::prelude::*;

verus! {

/// One call that began: which event of the plan it was for, and what it did.
pub ghost struct BegunCall {
    /// The occurrence.
    pub at: EventRef,
    /// The plan of its invocation.
    pub plan: nat,
    /// The contract event that it ran.
    pub event: AtomicEvent,
    /// The arguments of its invocation.
    pub args: Args,
    /// What its vendor call received.
    pub sent: IMap<nat, Sent>,
    /// The arrays that the backend held when it made the call, of the device's and of its own
    /// copies on the host. They make up the memory (`held_is_memory`), and need not be the arrays
    /// that the calls gave one by one: one that is wholly covered may be dropped
    /// (`lemma_drop_unseen`), and parts that uploads laid may be put together and sent as one array
    /// later (`lemma_lay_same`). From an upload on, the bytes of the memory are its bytes, whenever
    /// they are sent.
    pub held: Seq<Laid>,
    /// What it did, once it has ended.
    pub work: CallEffect,
    /// The devices on which it has not ended: none, or the one on which it runs or failed.
    pub running: ISet<DeviceId>,
}

/// The calls that began, in the order in which they did, over the arrays that lay there before the
/// first.
pub ghost struct History {
    /// The arrays at the start. **A range that the session was given and that nothing was laid over
    /// yet holds zeros, and stands here so**: the device hands zeros to a program that takes such a
    /// range in place, and what comes back would else be bytes that nobody stored.
    pub start: Seq<Laid>,
    /// The calls.
    pub acts: Seq<BegunCall>,
}

/// The results of a call.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn results_of(w: CallEffect) -> Seq<ProgramResult> {
    match w {
        CallEffect::Program(gives, _) => gives,
        CallEffect::Upload(a) => seq![ProgramResult { array: a, from: ResultFrom::Fresh }],
        CallEffect::Read(a) => seq![ProgramResult { array: a, from: ResultFrom::Fresh }],
        CallEffect::Host(gives, _) => gives,
    }
}

/// The call has ended.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn ended(a: BegunCall) -> bool {
    a.running == ISet::<DeviceId>::empty()
}

/// **The arrays that lay there when call `i` began**: those of the start, or what the calls before
/// it left. A call that has not ended left nothing.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn laid_before(h: History, i: int) -> Seq<Laid>
    decreases i,
{
    if i <= 0 {
        h.start
    } else if ended(h.acts[i - 1]) {
        run_of_act(h.acts[i - 1]).after()
    } else {
        laid_before(h, i - 1)
    }
}

/// A call as a run of a program over the arrays that were held. An upload, a read and the host's
/// work give arrays too.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn run_of_act(a: BegunCall) -> ProgramRun {
    let used_up = match a.work {
        CallEffect::Program(_, used_up) => used_up,
        _ => ISet::empty(),
    };
    ProgramRun { before: a.held, gives: results_of(a.work), used_up }
}

/// The staged bytes of an upload.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn staged_of(w: CallEffect) -> Option<Mem> {
    match w {
        CallEffect::Upload(a) => Some(mem_of(seq![a])),
        _ => None,
    }
}

/// What a call loaded: a program and a read as much as the event may; an upload nothing, since its
/// bytes come from the log; and the host's own work what was noted of it.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn loads_of(a: BegunCall, m0: Mem) -> ISet<Addr> {
    match a.work {
        CallEffect::Upload(_) => ISet::empty(),
        CallEffect::Host(_, read) => read,
        _ => views_footprint(m0, a.args, a.event.reads),
    }
}

/// The bytes of this call are the engine's, not a program's or a copy's of the device: an upload
/// lays bytes that the host staged, and the host's own work is ours.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn is_engines(w: CallEffect) -> bool {
    w is Upload || w is Host
}

/// What a call stored so far: nothing until it has ended.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn stores_of(a: BegunCall) -> ISet<Addr> {
    if !ended(a) {
        ISet::empty()
    } else if is_engines(a.work) {
        ranges(run_of_act(a).given())
    } else {
        stored_by(a.event, a.args, run_of_act(a))
    }
}

/// Call `i` as an execution of its event: the memory that it began with and the one that the next
/// call finds, and what it loaded and stored.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn execution_of(h: History, i: int) -> EventExecution {
    let a = h.acts[i];
    let m0 = mem_of(laid_before(h, i));
    EventExecution {
        m0,
        m1: mem_of(laid_before(h, i + 1)),
        loads: loads_of(a, m0),
        stores: stores_of(a),
    }
}

/// Call `i` as an op of the trace.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn op_of(h: History, i: int) -> DeviceOp {
    let (a, event) = (h.acts[i], execution_of(h, i));
    let (step, unit, local) = (a.at.step, a.at.unit, a.at.local);
    let staged = staged_of(a.work);
    DeviceOp { step, plan: a.plan, unit, local, sent: a.sent, staged, event, unfinished: a.running }
}

/// **The trace that the history tells.**
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn trace_of(h: History) -> DeviceTrace {
    DeviceTrace { mem0: mem_of(h.start), ops: Seq::new(h.acts.len(), |i: int| op_of(h, i)) }
}

// ---------------------------------------------------------------- What is asked of it
/// **Every call that has ended kept to its event.** Of a program and of a read it is all that the
/// event says (`act_keeps_event`). Of an upload and of the host's own work it is only that they
/// covered bytes that the event writes (`stays_in_writes`). That the event's facts hold after these
/// two is the engine's to show, and the engine shows it from the very assumptions that this module
/// is about: so it is not asked here, and none of them needs it.
#[verifier::opaque]
pub open spec fn acts_keep_events(h: History) -> bool {
    forall|i: int|
        0 <= i < h.acts.len() && ended(#[trigger] h.acts[i]) ==> if is_engines(h.acts[i].work) {
            stays_in_writes(h.acts[i])
        } else {
            act_keeps_event(h, i)
        }
}

/// Call `i`, of a program or a read, did what is believed of it (`program_ok`), and the arrays that
/// it took in place were the memory's (`handed_over`).
#[verifier::opaque]
pub open spec fn act_keeps_event(h: History, i: int) -> bool {
    let (a, p) = (h.acts[i], run_of_act(h.acts[i]));
    handed_over(p) && program_ok(a.event, a.args, p)
}

/// The arrays of call `a` cover only bytes that its event writes, at every memory where the event's
/// facts about whole numbers hold. It is said as of the host's work in general (`work_in_views`).
#[verifier::opaque]
pub open spec fn stays_in_writes(a: BegunCall) -> bool {
    forall|m: Mem|
        ints_hold(a.event.int_pre, m, a.args) ==> ranges(run_of_act(a).given()).subset_of(
            #[trigger] views_write_bytes(m, a.args, a.event.writes),
        )
}

/// **The arrays that the backend held at each call made up the memory**: those that lay there when
/// the call began, or others with the same bytes.
#[verifier::opaque]
pub open spec fn held_is_memory(h: History) -> bool {
    forall|i: int|
        0 <= i < h.acts.len() ==> mem_of((#[trigger] h.acts[i]).held) == mem_of(laid_before(h, i))
}

/// The names of call `a` are those of run `r`: an occurrence of it, with its plan, its event and
/// its arguments. The event is one launch, since such a device joins no other, and what still runs
/// of it is its own. It is the host's own work if and only if that launch is on a host.
#[verifier::opaque]
pub open spec fn act_named(d: Deployment, r: Run, a: BegunCall) -> bool {
    &&& is_event(d, r, a.at) && a.event == event_of(d, r, a.at) && a.event.launches.len() == 1
    &&& a.plan == r.invocations[a.at.step as int].plan && a.args
        == r.invocations[a.at.step as int].args
    &&& a.running.subset_of(parts(d, r, a.at))
    &&& a.work is Host <==> is_host(d.devices, a.event.launches[0].device)
}

/// **Run `r` is the run of the history**: its trace is the history's, each call has its names
/// there, each is in a log, and no two are of one occurrence.
#[verifier::opaque]
pub open spec fn tells(d: Deployment, r: Run, h: History) -> bool {
    &&& r.trace == trace_of(h)
    &&& forall|i: int|
        0 <= i < h.acts.len() ==> act_named(d, r, #[trigger] h.acts[i]) && exists|
            x: DeviceId,
            n: int,
        | #[trigger]
            logged(r.logs, x, n, h.acts[i].at)
    &&& forall|i: int, j: int|
        0 <= i < j < h.acts.len() ==> (#[trigger] h.acts[i]).at != (#[trigger] h.acts[j]).at
}

/// **The deployment and the logs are of one device, `dev`, beside the hosts**, and it captured no
/// graph. A mesh of chips is one device. Which stream an entry names does not matter: there is one
/// queue.
#[verifier::opaque]
pub open spec fn one_queue(d: Deployment, r: Run, dev: DeviceId) -> bool {
    &&& !is_host(d.devices, dev)
    &&& forall|x: DeviceId| #[trigger] r.logs.contains_key(x) && !is_host(d.devices, x) ==> x == dev
    &&& forall|e: EventRef, x: DeviceId|
        is_event(d, r, e) && #[trigger] parts(d, r, e).contains(x) && !is_host(d.devices, x) ==> x
            == dev
    &&& forall|g: nat| !#[trigger] r.captured.contains_key((dev, g))
}

/// Every launch of every plan is on `dev` or on a host: a fact of the plan data.
#[verifier::opaque]
pub open spec fn plans_on_one_device(d: Deployment, dev: DeviceId) -> bool {
    forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() ==> (
        #[trigger] contract_of(d, q as nat, u).events[j].launches[l]).device == dev || is_host(
            d.devices,
            contract_of(d, q as nat, u).events[j].launches[l].device,
        )
}

/// **`one_queue` of a session over an `EagerBackend`**: its plans are on one device, it has a
/// handle for that device alone, and such a backend captures nothing (`EagerBackend::wf`).
pub proof fn lemma_one_queue(d: Deployment, r: Run, dev: DeviceId)
    requires
        !is_host(d.devices, dev),
        plans_on_one_device(d, dev),
        forall|x: DeviceId| #[trigger]
            r.logs.contains_key(x) && !is_host(d.devices, x) ==> x == dev,
        r.captured == IMap::<(DeviceId, nat), RecordedGraph>::empty(),
    ensures
        one_queue(d, r, dev),
{
    reveal(plans_on_one_device);
    reveal(one_queue);
    assert forall|e: EventRef, x: DeviceId|
        is_event(d, r, e) && #[trigger] parts(d, r, e).contains(x) && !is_host(
            d.devices,
            x,
        ) implies x == dev by {
        let q = r.invocations[e.step as int].plan as int;
        let ls = event_of(d, r, e).launches;
        let l = choose|l: int| 0 <= l < ls.len() && (#[trigger] ls[l]).device == x;
        assert(q as nat == r.invocations[e.step as int].plan);
        assert(contract_of(d, q as nat, e.unit as int).events[e.local as int].launches[l].device
            == x);
    }
}

/// **The run is written down in the order of the log**: the calls that stand here are the first
/// entries of the device's log, and each but the last has ended.
///
/// It is a way to write a run down, and nothing that the chip is believed to do. On the chip a call
/// waits for those whose arrays it takes, and two that share none may run in either order or at
/// once, a read and the next step for one. Nobody can tell the difference. What a call gives
/// depends on its arguments alone, and an array does not change while anyone holds it. Which array
/// is the newest over a range the backend decides as it makes the calls, in the order of the log.
/// And where two calls cover no byte in common, their results make the same memory in either order
/// (`lemma_either_order`).
///
/// **It asks one thing of the backend: an end is reported only when every earlier call of the log
/// has ended without an error.** So of a run whose later call ended first, the calls up to the
/// first that still runs stand here, and nobody was told of the others. A backend that told would
/// make this and `ends_reported_late` false together.
#[verifier::opaque]
pub open spec fn queue_in_order(r: Run, h: History, dev: DeviceId) -> bool {
    forall|j: int, n: int, n2: int, e: EventRef|
        0 <= j < h.acts.len() && n < n2 && #[trigger] logged(r.logs, dev, n, e)
            && #[trigger] logged(r.logs, dev, n2, h.acts[j].at) ==> exists|i: int|
            0 <= i < j && #[trigger] h.acts[i].at == e && ended(h.acts[i])
}

/// **The log notes what was sent**: each call of the device received what its entry says, with the
/// entry's staged bytes.
#[verifier::opaque]
pub open spec fn log_notes_calls(d: Deployment, r: Run, h: History, dev: DeviceId) -> bool {
    forall|i: int|
        0 <= i < h.acts.len() && parts(d, r, (#[trigger] h.acts[i]).at).contains(dev) ==> exists|
            n: int,
        | #[trigger]
            logged(r.logs, dev, n, h.acts[i].at) && entry_ran(d, r, dev, n, op_of(h, i))
}

/// **An end is reported only once it has come.** `made`: how many calls had begun when entry `n` of
/// log `x` was made. Whatever is run of that entry or a later one of the log begins after them, and
/// each call of the device that is reported to have ended is one of them, and has.
#[verifier::opaque]
pub open spec fn ends_reported_late(
    d: Deployment,
    r: Run,
    h: History,
    dev: DeviceId,
    made: spec_fn(DeviceId, int) -> int,
) -> bool {
    &&& forall|x: DeviceId, n: int, n2: int, j: int|
        #![trigger logged(r.logs, x, n2, h.acts[j].at), made(x, n)]
        0 <= j < h.acts.len() && 0 <= n <= n2 && logged(r.logs, x, n2, h.acts[j].at) ==> made(x, n)
            <= j
    &&& forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) && !is_host(d.devices, y) ==> y == dev && exists|i: int|
            0 <= i < h.acts.len() && i < made(x, n) && #[trigger] h.acts[i].at == e && ended(
                h.acts[i],
            )
}

/// All that is asked of a history and its run.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn history_right(
    d: Deployment,
    r: Run,
    h: History,
    dev: DeviceId,
    made: spec_fn(DeviceId, int) -> int,
) -> bool {
    &&& tells(d, r, h) && one_queue(d, r, dev)
    &&& acts_keep_events(h) && held_is_memory(h)
    &&& queue_in_order(r, h, dev) && log_notes_calls(d, r, h, dev) && ends_reported_late(
        d,
        r,
        h,
        dev,
        made,
    )
}

/// **The assumptions about the device hold of the trace that the history tells**: each conjunct of
/// `execution_assumptions` that is not about the host's own work.
pub proof fn theorem_device_assumptions(
    d: Deployment,
    r: Run,
    h: History,
    dev: DeviceId,
    made: spec_fn(DeviceId, int) -> int,
)
    requires
        history_right(d, r, h, dev, made),
    ensures
        device_trace_wf_ok(d, r),
        device_ran_logged_calls(d, r),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        device_safe(d, r),
        device_trace_logged(d, r),
{
    lemma_ops(d, r, h);
    lemma_back_to_back(d, r, h);
    theorem_trace_logged(d, r, h);
    lemma_ran(d, r, h, dev);
    lemma_waits(d, r, h, dev);
    lemma_reports(d, r, h, dev, made);
    lemma_safe(d, r, h);
}

// ---------------------------------------------------------------- Its proof
/// One op of the trace: its names, what it is of the run, and that it changes memory only at its
/// stores.
proof fn lemma_op(d: Deployment, r: Run, h: History, i: int)
    requires
        tells(d, r, h),
        acts_keep_events(h),
        held_is_memory(h),
        0 <= i < h.acts.len(),
    ensures
        r.trace.ops.len() == h.acts.len(),
        r.trace.ops[i] == op_of(h, i),
        op_ref(r.trace.ops[i]) == h.acts[i].at,
        act_named(d, r, h.acts[i]),
        !is_engines(h.acts[i].work) ==> op_event_ok(d, r, i),
        staged_op_ok(r.trace.ops[i]),
        same_outside(r.trace.ops[i].event.m0, r.trace.ops[i].event.m1, r.trace.ops[i].event.stores),
{
    reveal(tells);
    reveal(act_named);
    let a = h.acts[i];
    let before = laid_before(h, i);
    let p = run_of_act(a);
    let o = op_of(h, i);
    assert(mem_of(p.before) == mem_of(before)) by {
        reveal(held_is_memory);
    }
    assert(act_named(d, r, a));
    assert(r.trace.ops[i] == o);
    assert(contract_of(d, o.plan, o.unit as int).events[o.local as int] == a.event);
    if ended(a) {
        reveal(acts_keep_events);
        assert(laid_before(h, i + 1) == p.after());
        lemma_lay_all(p.before, p.given());
        if !is_engines(a.work) {
            assert(act_keeps_event(h, i));
            reveal(act_keeps_event);
            lemma_program_frame(a.event, a.args, p);
            theorem_program_event(a.event, a.args, p);
        }
        reveal(staged_ok);
        reveal(staged_partial_ok);
        if let CallEffect::Upload(l) = a.work {
            assert(p.given() =~= seq![l]);
            assert(ranges(seq![l]) =~= mem_of(seq![l]).bytes.dom());
        }
    } else {
        assert(laid_before(h, i + 1) == before);
        reveal(staged_partial_ok);
        assert(!finished(o));
    }
}

/// The same of all ops.
proof fn lemma_ops(d: Deployment, r: Run, h: History)
    requires
        tells(d, r, h),
        acts_keep_events(h),
        held_is_memory(h),
    ensures
        r.trace == trace_of(h),
        staged_ops_ok(d, r),
        unfinished_in_parts(d, r),
{
    reveal(tells);
    reveal(staged_ops_ok);
    reveal(unfinished_in_parts);
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && !op_on_host(
            d,
            #[trigger] r.trace.ops[i],
        ) implies staged_op_ok(r.trace.ops[i]) by {
        lemma_op(d, r, h, i);
    }
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies (
    #[trigger] r.trace.ops[i]).unfinished.subset_of(parts(d, r, op_ref(r.trace.ops[i]))) by {
        lemma_op(d, r, h, i);
        reveal(act_named);
    }
}

/// The ops stand back to back.
proof fn lemma_back_to_back(d: Deployment, r: Run, h: History)
    requires
        tells(d, r, h),
        acts_keep_events(h),
        held_is_memory(h),
    ensures
        device_trace_wf(r.trace),
        back_to_back(d, r),
        device_trace_wf_ok(d, r),
{
    lemma_ops(d, r, h);
    reveal(back_to_back);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies same_outside(
        #[trigger] r.trace.ops[i].event.m0,
        r.trace.ops[i].event.m1,
        r.trace.ops[i].event.stores,
    ) by {
        lemma_op(d, r, h, i);
    }
}

/// **The history gives `device_trace_logged` by itself**: every op is in a log, once. It asks
/// nothing of what the calls did, so what the session proves from this one assumption may be used
/// to show the rest.
pub proof fn theorem_trace_logged(d: Deployment, r: Run, h: History)
    requires
        tells(d, r, h),
    ensures
        device_trace_logged(d, r),
{
    reveal(tells);
    reveal(act_named);
    reveal(device_trace_logged);
    reveal(op_logged);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_logged(r, i) by {
        assert(act_named(d, r, h.acts[i]));
        assert(op_ref(r.trace.ops[i]) == h.acts[i].at);
    }
    assert forall|i: int, i2: int| 0 <= i < i2 < r.trace.ops.len() implies op_ref(
        #[trigger] r.trace.ops[i],
    ) != op_ref(#[trigger] r.trace.ops[i2]) by {
        assert(h.acts[i].at != h.acts[i2].at);
    }
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step
            < r.invocations.len() implies r.trace.ops[i].plan
        == r.invocations[r.trace.ops[i].step as int].plan by {
        assert(act_named(d, r, h.acts[i]));
    }
}

/// Every op of the device ran what its entry says.
proof fn lemma_ran(d: Deployment, r: Run, h: History, dev: DeviceId)
    requires
        tells(d, r, h),
        acts_keep_events(h),
        held_is_memory(h),
        log_notes_calls(d, r, h, dev),
        one_queue(d, r, dev),
    ensures
        device_ran_logged_calls(d, r),
{
    lemma_ops(d, r, h);
    reveal(log_notes_calls);
    reveal(one_queue);
    assert forall|i: int, x: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(x)
            && !is_host(d.devices, x) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, op_ref(r.trace.ops[i])) && entry_ran(d, r, x, n, r.trace.ops[i]) by {
        lemma_op(d, r, h, i);
        reveal(act_named);
        assert(is_event(d, r, h.acts[i].at));
        assert(x == dev);
    }
    assert forall|i: int, x: DeviceId, n: int| #[trigger]
        part_before(d, r, i, x, n) implies staged_op_ok(r.trace.ops[i]) by {
        lemma_op(d, r, h, i);
    }
}

/// A stream's wait is between two entries of the one log, the earlier first.
proof fn lemma_stream_entries(d: Deployment, r: Run, dev: DeviceId, a: Part, b: Part) -> (ns: (
    int,
    int,
))
    requires
        one_queue(d, r, dev),
        !is_host(d.devices, a.1),
        stream_wait(r.logs, a, b),
    ensures
        a.1 == dev && b.1 == dev,
        ns.0 < ns.1 && logged(r.logs, dev, ns.0, a.0) && logged(r.logs, dev, ns.1, b.0),
{
    reveal(one_queue);
    reveal(stream_wait);
    choose|n1: int, n2: int|
        n1 < n2 && #[trigger] logged(r.logs, a.1, n1, a.0) && #[trigger] logged(
            r.logs,
            b.1,
            n2,
            b.0,
        ) && entry_stream(r.logs[a.1][n1]) == entry_stream(r.logs[a.1][n2])
}

/// No graph was captured, so no wait is an edge of one.
proof fn lemma_no_captured_wait(d: Deployment, r: Run, dev: DeviceId, a: Part, b: Part)
    requires
        one_queue(d, r, dev),
        replays_match(d, r),
        !is_host(d.devices, a.1),
    ensures
        !captured_wait(r.logs, a, b),
{
    reveal(one_queue);
    reveal(captured_wait);
    if captured_wait(r.logs, a, b) {
        let n = choose|n: int| #[trigger]
            logged(r.logs, a.1, n, a.0) && logged(r.logs, a.1, n, b.0) && entry_edges(
                r.logs[a.1][n],
            ).contains((a.0, b.0));
        reveal(replays_match);
        reveal(replay_ok);
        assert(replay_ok(d, r, dev, r.logs[dev][n]));
    }
}

/// A wait for a ticket is for an earlier entry of the one log: the ticket's number is smaller than
/// that of the entry that waits.
proof fn lemma_ticket_entries(d: Deployment, r: Run, dev: DeviceId, a: Part, b: Part) -> (ns: (
    int,
    int,
))
    requires
        one_queue(d, r, dev),
        tokens_ok(r),
        waits_backed_by_tokens(d, r),
        !is_host(d.devices, a.1),
        !is_host(d.devices, b.1),
        device_wait(r.logs, a, b),
    ensures
        a.1 == dev && b.1 == dev,
        ns.0 < ns.1 && logged(r.logs, dev, ns.0, a.0) && logged(r.logs, dev, ns.1, b.0),
{
    reveal(one_queue);
    reveal(device_wait);
    let (e, x, y) = (a.0, a.1, b.1);
    let n = choose|n: int| #[trigger]
        logged(r.logs, y, n, b.0) && entry_waits(r.logs[y][n]).contains(Wait::Device(e, x));
    assert(exists|num: nat| #[trigger] knew(r, y, n, Know::Submitted(r.sid, num, e, x))) by {
        reveal(waits_backed_by_tokens);
    }
    let num = choose|num: nat| #[trigger] knew(r, y, n, Know::Submitted(r.sid, num, e, x));
    reveal(tokens_ok);
    let n0 = choose|n0: int| #[trigger] logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num;
    if n0 > n {
        assert(entry_num(r.logs[dev][n]) < entry_num(r.logs[dev][n0]));
    }
    (n0, n)
}

/// What an op waits on through the device was run before it, and has ended.
proof fn lemma_waited(
    d: Deployment,
    r: Run,
    h: History,
    dev: DeviceId,
    a: Part,
    j: int,
    y: DeviceId,
) -> (i: int)
    requires
        one_queue(d, r, dev),
        queue_in_order(r, h, dev),
        submission_prefix_rules(d, r),
        0 <= j < h.acts.len(),
        !is_host(d.devices, a.1),
        !is_host(d.devices, y),
        device_order_wait(r.logs, a, (h.acts[j].at, y)),
    ensures
        0 <= i < j,
        h.acts[i].at == a.0,
        ended(h.acts[i]),
{
    lemma_submission_prefix_rules(d, r);
    let b = (h.acts[j].at, y);
    lemma_no_captured_wait(d, r, dev, a, b);
    let (n1, n2) = if stream_wait(r.logs, a, b) {
        lemma_stream_entries(d, r, dev, a, b)
    } else {
        lemma_ticket_entries(d, r, dev, a, b)
    };
    reveal(queue_in_order);
    assert(logged(r.logs, dev, n1, a.0) && logged(r.logs, dev, n2, h.acts[j].at));
    choose|i: int| 0 <= i < j && #[trigger] h.acts[i].at == a.0 && ended(h.acts[i])
}

/// The device keeps the order that the logs ask for.
proof fn lemma_waits(d: Deployment, r: Run, h: History, dev: DeviceId)
    requires
        tells(d, r, h),
        one_queue(d, r, dev),
        queue_in_order(r, h, dev),
    ensures
        device_respects_waits(d, r),
{
    reveal(tells);
    if submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d) {
        assert forall|i: int, i2: int, d1: DeviceId, d2: DeviceId|
            0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && !is_host(d.devices, d1)
                && !is_host(d.devices, d2) && #[trigger] device_order_wait(
                r.logs,
                (op_ref(r.trace.ops[i]), d1),
                (op_ref(r.trace.ops[i2]), d2),
            ) implies i < i2 && !r.trace.ops[i].unfinished.contains(d1) by {
            assert(op_ref(r.trace.ops[i]) == h.acts[i].at && op_ref(r.trace.ops[i2])
                == h.acts[i2].at);
            let w = lemma_waited(d, r, h, dev, (h.acts[i].at, d1), i2, d2);
            assert(w == i) by {
                if w < i {
                    assert(h.acts[w].at != h.acts[i].at);
                } else if i < w {
                    assert(h.acts[i].at != h.acts[w].at);
                }
            }
        }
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
            assert(op_ref(r.trace.ops[i2]) == h.acts[i2].at);
            let w = lemma_waited(d, r, h, dev, (e, d1), i2, d2);
            assert(op_ref(r.trace.ops[w]) == h.acts[w].at);
        }
    }
}

/// What was reported to have ended had.
proof fn lemma_reports(
    d: Deployment,
    r: Run,
    h: History,
    dev: DeviceId,
    made: spec_fn(DeviceId, int) -> int,
)
    requires
        tells(d, r, h),
        ends_reported_late(d, r, h, dev, made),
    ensures
        completion_reports_truthful(d, r),
{
    reveal(tells);
    reveal(ends_reported_late);
    reveal(completion_reports_truthful);
    assert forall|x: DeviceId, n: int, n2: int, e: EventRef, y: DeviceId, i: int, i2: int|
     #[trigger]
        knew_done(r, x, n, e, y) && !is_host(d.devices, y) && 0 <= i < r.trace.ops.len() && 0 <= i2
            < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e && n <= n2
            && #[trigger] logged(r.logs, x, n2, op_ref(r.trace.ops[i2])) implies i < i2
        && !r.trace.ops[i].unfinished.contains(y) by {
        assert(0 <= n) by {
            reveal(knew_done);
        }
        assert(op_ref(r.trace.ops[i]) == h.acts[i].at && op_ref(r.trace.ops[i2]) == h.acts[i2].at);
        let w = choose|w: int|
            0 <= w < h.acts.len() && w < made(x, n) && #[trigger] h.acts[w].at == e && ended(
                h.acts[w],
            );
        assert(w == i) by {
            if w < i {
                assert(h.acts[w].at != h.acts[i].at);
            } else if i < w {
                assert(h.acts[i].at != h.acts[w].at);
            }
        }
        assert(logged(r.logs, x, n2, h.acts[i2].at));
        assert(made(x, n) <= i2);
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) && !is_host(d.devices, y) implies exists|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(y) by {
        let w = choose|w: int|
            0 <= w < h.acts.len() && w < made(x, n) && #[trigger] h.acts[w].at == e && ended(
                h.acts[w],
            );
        assert(op_ref(r.trace.ops[w]) == h.acts[w].at);
    }
}

/// The order of the ops runs forward in the trace, along each path of its edges.
proof fn lemma_path_rises(d: Deployment, r: Run, path: Seq<int>, k: int)
    requires
        device_trace_linearizes_hb(d, r),
        0 < k < path.len(),
        forall|n: int| 0 <= n < path.len() ==> 0 <= #[trigger] path[n] < r.trace.ops.len(),
        forall|n: int|
            #![trigger path[n]]
            0 <= n < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[n]],
                r.trace.ops[path[n + 1]],
            ),
    ensures
        path[0] < path[k],
    decreases k,
{
    assert(hb_edge(d, run_fences(r), r.trace.ops[path[k - 1]], r.trace.ops[path[k]]));
    if k > 1 {
        lemma_path_rises(d, r, path, k - 1);
    }
}

/// So an op comes after each op that is ordered before it.
proof fn lemma_order_rises(d: Deployment, r: Run, a: int, b: int)
    requires
        device_trace_linearizes_hb(d, r),
        hb(d, run_fences(r), r.trace, a, b),
    ensures
        a < b,
{
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == a && path.last() == b && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[k]],
                r.trace.ops[path[k + 1]],
            ));
    lemma_path_rises(d, r, path, path.len() - 1);
}

/// **On its own past too** each op below `n` stored only bytes that its event writes there, and a
/// program or a read kept to its event, if every op below `n` met its facts on its own past and no
/// two of them race.
proof fn lemma_on_past(d: Deployment, r: Run, h: History, n: int, t: int)
    requires
        tells(d, r, h),
        acts_keep_events(h),
        held_is_memory(h),
        device_trace_wf(r.trace),
        device_trace_linearizes_hb(d, r),
        unordered_ops_apart_before(d, past_run(d, r), n),
        entry_facts_hold_below(d, past_run(d, r), n),
        0 <= t <= n <= r.trace.ops.len(),
    ensures
        forall|w: int|
            0 <= w < t ==> #[trigger] op_writes(d, r, w).subset_of(
                contract_writes(d, past_run(d, r), w),
            ),
        forall|w: int|
            0 <= w < t && !is_engines(h.acts[w].work) ==> #[trigger] op_event_ok(
                d,
                past_run(d, r),
                w,
            ),
    decreases t,
{
    if t > 0 {
        let w = t - 1;
        lemma_on_past(d, r, h, n, w);
        lemma_op_on_past(d, r, h, n, w);
    }
}

/// The step of `lemma_on_past`: op `w`.
proof fn lemma_op_on_past(d: Deployment, r: Run, h: History, n: int, w: int)
    requires
        tells(d, r, h),
        acts_keep_events(h),
        held_is_memory(h),
        device_trace_wf(r.trace),
        device_trace_linearizes_hb(d, r),
        unordered_ops_apart_before(d, past_run(d, r), n),
        entry_facts_hold_below(d, past_run(d, r), n),
        0 <= w < n <= r.trace.ops.len(),
        forall|v: int|
            0 <= v < w ==> #[trigger] op_writes(d, r, v).subset_of(
                contract_writes(d, past_run(d, r), v),
            ),
    ensures
        op_writes(d, r, w).subset_of(contract_writes(d, past_run(d, r), w)),
        !is_engines(h.acts[w].work) ==> op_event_ok(d, past_run(d, r), w),
{
    assert(r.trace.ops.len() == h.acts.len()) by {
        reveal(tells);
    }
    lemma_op(d, r, h, w);
    reveal(act_named);
    let p = past_run(d, r);
    let a = h.acts[w];
    let (o, pm) = (r.trace.ops[w], past_mem(d, r, w));
    assert(p.trace.ops[w] == past_op(d, r, w));
    assert(contract_writes(d, p, w) == views_write_bytes(pm, a.args, a.event.writes));
    assert(op_entry_facts_hold(d, p, w)) by {
        reveal(entry_facts_hold_below);
    }
    if is_engines(a.work) {
        if ended(a) {
            assert(stays_in_writes(a)) by {
                reveal(acts_keep_events);
            }
            reveal(stays_in_writes);
            assert(ints_hold(a.event.int_pre, pm, a.args));
        }
    } else {
        assert forall|b: int| #[trigger] hb(d, run_fences(r), r.trace, w, b) implies w < b by {
            lemma_order_rises(d, r, w, b);
        }
        lemma_apart_less(d, p, n, w + 1);
        lemma_past_is_device_trace(d, r, w, w);
        assert(contract_consults(d, p, w) == contract_reads(
            a.event,
            a.args,
            pm,
            apply(pm, o.event),
        ));
        lemma_event_to(a.event, a.args, o.event, pm);
    }
}

/// Every call of the device kept to its bytes on its own past too.
proof fn lemma_safe(d: Deployment, r: Run, h: History)
    requires
        tells(d, r, h),
        acts_keep_events(h),
        held_is_memory(h),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        device_ran_logged_calls(d, r),
    ensures
        device_safe(d, r),
{
    reveal(device_safe);
    if engine_duties(d, r) {
        lemma_submission_prefix_rules(d, r);
        theorem_trace_logged(d, r, h);
        lemma_ops_in_plan_by_logs(d, r);
        lemma_device_trace_linearizes_hb(d, r);
        lemma_back_to_back(d, r, h);
        lemma_ops(d, r, h);
        let p = past_run(d, r);
        assert forall|i: int, n: int| #[trigger]
            op_before(d, r, i, n) implies collective_on_participants(d, r, i) by {
            lemma_op(d, r, h, i);
            lemma_one_launch(d, r, h, i);
            reveal(collective_on_participants);
        }
        assert forall|i: int, dev: DeviceId, n: int| #[trigger]
            part_before(d, r, i, dev, n) && !op_engine_built(d, r.trace.ops[i])
                && entry_facts_hold_below(d, p, n) && unordered_ops_apart_before(
                d,
                p,
                n,
            ) implies op_event_ok(d, #[trigger] part_run(d, p, i, dev), i) by {
            lemma_op(d, r, h, i);
            lemma_one_launch(d, r, h, i);
            if n < r.trace.ops.len() {
                lemma_order_rises(d, r, i, n);
            }
            lemma_on_past(d, r, h, n, n);
            assert(op_event_ok(d, p, i));
            assert(p.trace.ops[i] == past_op(d, r, i));
            assert(ev_of(d, p, i) == ev_of(d, r, i));
            assert(part_run(d, p, i, dev).trace.ops[i] == p.trace.ops[i]);
        }
    }
}

/// **An op that had ended before op `n` stood on its own past as in the trace**, if every op below
/// `n` met its facts on its own past and no two of them race: that past has the bytes of the
/// trace's memory wherever the op's contract looks, and what the ops before it stored lies in what
/// their contracts write there. It is said of every op, a program's and the host's own alike.
pub proof fn lemma_past_at(d: Deployment, r: Run, h: History, i: int, n: int)
    requires
        tells(d, r, h),
        acts_keep_events(h),
        held_is_memory(h),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        device_ran_logged_calls(d, r),
        engine_duties(d, r),
        entry_facts_hold_below(d, past_run(d, r), n),
        unordered_ops_apart_before(d, past_run(d, r), n),
        op_before(d, r, i, n),
    ensures
        device_trace_wf(r.trace),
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
        !is_engines(h.acts[i].work) ==> op_event_ok(d, past_run(d, r), i),
        op_writes(d, r, i).subset_of(contract_writes(d, past_run(d, r), i)),
{
    lemma_submission_prefix_rules(d, r);
    theorem_trace_logged(d, r, h);
    lemma_ops_in_plan_by_logs(d, r);
    lemma_device_trace_linearizes_hb(d, r);
    lemma_back_to_back(d, r, h);
    let p = past_run(d, r);
    if n < r.trace.ops.len() {
        lemma_order_rises(d, r, i, n);
    }
    assert(op_entry_facts_hold(d, p, i)) by {
        reveal(entry_facts_hold_below);
    }
    lemma_on_past(d, r, h, n, i + 1);
    assert forall|b: int| #[trigger] hb(d, run_fences(r), r.trace, i, b) implies i < b by {
        lemma_order_rises(d, r, i, b);
    }
    lemma_apart_less(d, p, n, i + 1);
    lemma_past_is_device_trace(d, r, i, i);
}

/// An op is one launch, and one whose bytes are the engine's is told apart by the launch or the
/// staged bytes.
proof fn lemma_one_launch(d: Deployment, r: Run, h: History, i: int)
    requires
        tells(d, r, h),
        acts_keep_events(h),
        held_is_memory(h),
        0 <= i < h.acts.len(),
    ensures
        ev_of(d, r, i).launches.len() == 1,
        is_engines(h.acts[i].work) ==> op_engine_built(d, r.trace.ops[i]),
{
    lemma_op(d, r, h, i);
    reveal(act_named);
    let a = h.acts[i];
    assert(ev_of(d, r, i) == a.event);
    if a.work is Host {
        let c = contract_of(d, a.plan, a.at.unit as int);
        assert(is_host(d.devices, c.events[a.at.local as int].launches[0].device));
    }
}

} // verus!
/// The enum whose variants carry data, apart so that the lint exception below covers only the
/// accessors Verus generates for them; plain cargo, which has no accessors, still denies a missing
/// variant or field doc.
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use crate::laid::Laid;
    use crate::program::ProgramResult;
    use coral_spec::execution::memory::Addr;
    use vstd::prelude::*;

    verus! {

/// What one call did.
pub enum CallEffect {
    /// It ran a program, which gave these results and used up these arguments (`ProgramRun`).
    Program(Seq<ProgramResult>, ISet<int>),
    /// It laid an array of the host's bytes over a range of the device. The range may be a part of
    /// one that a later program takes whole (`BegunCall::held`).
    Upload(Laid),
    /// It laid an array over a range of the host, whole. That its bytes are those of the device's
    /// range is an exact copy, which the assumption about kernels says (`device_ok`) and nothing
    /// here.
    Read(Laid),
    /// Our own code on the host did it: it gave these arrays and loaded these bytes. It is in no
    /// program and on no device, and it stands here because the trace has one order for all.
    Host(Seq<ProgramResult>, ISet<Addr>),
}

} // verus!
}
