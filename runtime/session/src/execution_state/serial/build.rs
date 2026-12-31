//! **Operations that do what their log entries and contracts say.**
//!
//! Each event gets one effect: the bytes that it loads and stores, and what it leaves there. For
//! host work it is what the entry records, for a staged copy the staged bytes, and for a kernel's
//! unit the result that is given for it (`SerialRunInputs::given`). Nothing here picks a result.
//! That a given result is right is asked where the unit starts (`units::results_right`), of the
//! GPUs' memory alone (`gpu_part`). Two sessions that were given the same results up to a point
//! have the same memory up to that point (`lemma_step_by_step`).
use super::rows::*;
use super::*;
use coral_runtime_plugin::plugin::backend::*;
use coral_runtime_plugin::plugin::host::*;
use coral_spec::execution::host::*;
use coral_spec::model::eval::*;
use coral_spec::execution::run::written::*;

verus! {

// ---------------------------------------------------------------- What a kernel can do
/// `x`'s loads and stores, from memory `m`.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where records, units, host and received read its body.
pub open(super) spec fn moved(x: EventExecution, m: Mem) -> EventExecution {
    EventExecution { m0: m, m1: apply(m, x), loads: x.loads, stores: x.stores }
}

/// The first `n` events of `xs`, one after another from `m`.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where units and can read its body.
pub open(super) spec fn chain(xs: Seq<EventExecution>, m: Mem, n: nat) -> Seq<EventExecution>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        let b = chain(xs, m, (n - 1) as nat);
        b.push(
            moved(
                xs[n - 1],
                if n == 1 {
                    m
                } else {
                    b.last().m1
                },
            ),
        )
    }
}

/// What one unit did: the bytes of each event, and its inner values.
pub struct UnitResult {
    /// Loads, stores, and what the stores left (`m1` at `stores`).
    pub events: Seq<EventExecution>,
    /// The inner values.
    pub body: IMap<(int, int), Tensor>,
}

/// The unit's record if it started from `m`.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where units, good and can read its body.
pub open(super) spec fn unit_at(args: Args, did: UnitResult, m: Mem) -> UnitEvent {
    UnitEvent { args, events: chain(did.events, m, did.events.len()), body_values: did.body }
}

/// The GPUs' bytes of `m`.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where units, good and can read its body.
pub open(super) spec fn gpu_part(d: Deployment, m: Mem) -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr| !is_host(d.devices, x.device) && m.bytes.contains_key(x),
            |x: Addr| m.bytes[x],
        ),
    }
}

/// The event stays within its contract's bytes, whatever its integer facts say, and a collective
/// within its devices.
#[verifier::opaque]
pub open spec fn inside(e: AtomicEvent, args: Args, se: EventExecution) -> bool {
    &&& se.loads.subset_of(views_footprint(se.m0, args, e.reads)) && se.stores.subset_of(
        views_write_bytes(se.m0, args, e.writes),
    )
    &&& same_outside(se.m0, se.m1, se.stores)
    &&& e.launches.len() > 1 ==> forall|x: Addr| #[trigger]
        se.loads.contains(x) ==> launched_on(e, x.device)
    &&& e.launches.len() > 1 ==> forall|x: Addr| #[trigger]
        se.stores.contains(x) ==> launched_on(e, x.device)
}

/// The result `did`, started from `m`, meets the unit's contract, and each event stays within its
/// own.
#[verifier::opaque]
pub open spec fn did_at(
    sem: Sem,
    d: Deployment,
    q: nat,
    u: int,
    args: Args,
    m: Mem,
    did: UnitResult,
) -> bool {
    let (k, ue) = (contract_of(d, q, u), unit_at(args, did, m));
    meets(k, sem, ue) && forall|j: int|
        0 <= j < k.events.len() ==> inside(k.events[j], args, #[trigger] ue.events[j])
}

/// The result meets the contract from every memory with the GPU bytes `g`: a kernel does not look
/// at the host's memory.
#[verifier::opaque]
pub open(super) spec fn did_right(
    sem: Sem,
    d: Deployment,
    q: nat,
    u: int,
    args: Args,
    g: Mem,
    did: UnitResult,
) -> bool {
    &&& did.events.len() == contract_of(d, q, u).events.len()
    &&& forall|m: Mem| gpu_part(d, m) == g ==> #[trigger] did_at(sem, d, q, u, args, m, did)
}

/// **No result that the unit computes is stored as a NaN or an infinity**, where the integer facts
/// of its events hold; the engine's theorem says that they do in every run of a session. Like
/// `numbers_stay`, it asks nothing of a contract that computes nothing: a copy passes on what it
/// finds, and the cached positions of a page that no step has written may hold any bytes.
#[verifier::opaque]
pub open spec fn did_finite(
    sem: Sem,
    d: Deployment,
    q: nat,
    u: int,
    args: Args,
    g: Mem,
    did: UnitResult,
) -> bool {
    contract_of(d, q, u).body.len() > 0 ==> forall|m: Mem, i: int|
        gpu_part(d, m) == g && all_int_pre(contract_of(d, q, u), unit_at(args, did, m))
            ==> !#[trigger] output_nonfinite(
            sem.codecs,
            contract_of(d, q, u),
            unit_at(args, did, m),
            i,
        )
}

/// Event `e` of plan `q` copies from the host to a GPU (`is_upload`, over the plan).
#[verifier::opaque]
pub open spec fn event_uploads(d: Deployment, q: nat, e: AtomicEvent) -> bool {
    let f = d.plans[q as int].frame;
    &&& e.launches.len() == 1 && peer_is_host(d, e.launches[0]) && !is_host(
        d.devices,
        e.launches[0].device,
    )
    &&& exists|w: int, b: BufferId|
        0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, b) && !is_host(
            d.devices,
            buffer_device(f, b),
        )
}

/// The unit is a kernel's: neither host code nor a staged copy does it.
#[verifier::opaque]
pub open(super) spec fn is_kernel_unit(d: Deployment, q: nat, u: int) -> bool {
    !unit_host_built(d, q, u) && forall|j: int|
        0 <= j < contract_of(d, q, u).events.len() ==> !event_uploads(
            d,
            q,
            #[trigger] contract_of(d, q, u).events[j],
        )
}

// ---------------------------------------------------------------- Each event's effect
/// The result of each kernel's unit, by the record and the unit's number in it.
pub type GivenResults = IMap<(nat, nat), UnitResult>;

/// A session's run as these proofs read it: the deployment, its meaning, a run of the session for
/// its logs and records, the host's work, and the kernels' results.
pub struct SerialRunInputs {
    /// The deployment.
    pub d: Deployment,
    /// What its kernels mean.
    pub sem: Sem,
    /// Any run of the session: its logs, and its records' plans and arguments.
    pub r: Run,
    /// The work of each host entry.
    pub ran: IMap<(DeviceId, int), HostWorkEntry>,
    /// **What each kernel's unit did.** The user of the theorems gives it. They ask that it is
    /// right, and that the host read it.
    pub given: GivenResults,
}

/// Entry `at` is an entry of `e` in a host's log, with its work.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where host, units, received and told read its body.
pub open(super) spec fn host_entry(c: SerialRunInputs, e: EventRef, at: (DeviceId, int)) -> bool {
    is_host(c.d.devices, at.0) && logged(c.r.logs, at.0, at.1, e) && c.ran.contains_key(at)
}

/// The host work of `e`.
#[verifier::opaque]
pub open(super) spec fn work_for(c: SerialRunInputs, e: EventRef) -> Option<HostWorkEntry> {
    if exists|at: (DeviceId, int)| host_entry(c, e, at) {
        Some(c.ran[choose|at: (DeviceId, int)| host_entry(c, e, at)])
    } else {
        None
    }
}

/// An entry of `e` that holds staged bytes.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where received, staged and units read its body.
pub open(super) spec fn is_staged_entry_of(
    c: SerialRunInputs,
    e: EventRef,
    at: (DeviceId, int),
) -> bool {
    logged(c.r.logs, at.0, at.1, e) && (c.r.logs[at.0][at.1] matches Submission::Op {
        staged: Some(_),
        ..
    })
}

/// The staged bytes of `e`.
#[verifier::opaque]
pub open(super) spec fn staged_for(c: SerialRunInputs, e: EventRef) -> Option<Mem> {
    if exists|at: (DeviceId, int)| is_staged_entry_of(c, e, at) {
        let at = choose|at: (DeviceId, int)| is_staged_entry_of(c, e, at);
        c.r.logs[at.0][at.1]->Op_staged
    } else {
        None
    }
}

/// Nothing loaded, nothing stored.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where received and can read its body.
pub open(super) spec fn nothing() -> EventExecution {
    EventExecution {
        m0: Mem { bytes: IMap::empty() },
        m1: Mem { bytes: IMap::empty() },
        loads: ISet::empty(),
        stores: ISet::empty(),
    }
}

/// The effect of host work `w`.
#[verifier::opaque]
pub open(super) spec fn work_effect(w: HostWorkEntry) -> EventExecution {
    match w {
        HostWorkEntry::Unit { src, from, dst, after } => EventExecution {
            m0: Mem { bytes: IMap::empty() },
            m1: Mem {
                bytes: IMap::new(
                    |x: Addr| dst.addrs().contains(x),
                    |x: Addr| after[x.offset - dst.base()],
                ),
            },
            loads: src.addrs(),
            stores: dst.addrs(),
        },
        HostWorkEntry::Read { src, bytes } => EventExecution { loads: src.addrs(), ..nothing() },
        HostWorkEntry::Saw => nothing(),
    }
}

/// `x` if it left a value at each byte that it stored, and otherwise nothing.
#[verifier::opaque]
pub open(super) spec fn event_if_complete(x: EventExecution) -> EventExecution {
    if forall|a: Addr| #[trigger] x.stores.contains(a) ==> x.m1.bytes.contains_key(a) {
        x
    } else {
        nothing()
    }
}

/// `e`'s effect.
#[verifier::opaque]
pub open(super) spec fn effect(c: SerialRunInputs, e: EventRef) -> EventExecution {
    event_if_complete(
        match work_for(c, e) {
            Some(w) => work_effect(w),
            None => match staged_for(c, e) {
                Some(b) => EventExecution { m1: b, stores: b.bytes.dom(), ..nothing() },
                None => c.given[(e.step, e.unit)].events[e.local as int],
            },
        },
    )
}

/// **The memory before event `n` of `es`**: a function of the first memory and of the events before
/// `n`.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where scene and records read its body.
pub open(super) spec fn stand(
    c: SerialRunInputs,
    es: Seq<EventRef>,
    pick: spec_fn(EventRef) -> bool,
    mem0: Mem,
    n: nat,
) -> Mem
    decreases n,
{
    if n == 0 {
        mem0
    } else {
        let (m, e) = (stand(c, es, pick, mem0, (n - 1) as nat), es[n - 1]);
        if pick(e) {
            apply(m, effect(c, e))
        } else {
            m
        }
    }
}

/// The place of `e` in `es`.
pub closed spec fn place(es: Seq<EventRef>, e: EventRef) -> int {
    es.index_of(e)
}

/// What each launch of `e` received, as the logs hold it.
#[verifier::opaque]
pub open(super) spec fn sent_fits(
    c: SerialRunInputs,
    e: EventRef,
    sent: IMap<nat, Sent>,
    staged: Option<Mem>,
) -> bool {
    forall|dev: DeviceId| #[trigger]
        parts(c.d, c.r, e).contains(dev) && !is_host(c.d.devices, dev) && part_logged(
            c.r.logs,
            (e, dev),
        ) ==> exists|n: int| #[trigger]
            logged(c.r.logs, dev, n, e) && entry_ran(c.d, c.r, dev, n, bare_op(c, e, sent, staged))
}

/// The op of `e` before it did anything.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where received and scene read its body.
pub open(super) spec fn bare_op(
    c: SerialRunInputs,
    e: EventRef,
    sent: IMap<nat, Sent>,
    staged: Option<Mem>,
) -> DeviceOp {
    DeviceOp {
        step: e.step,
        plan: c.r.invocations[e.step as int].plan,
        unit: e.unit,
        local: e.local,
        sent,
        staged,
        unfinished: ISet::empty(),
        event: nothing(),
    }
}

/// What the launches of `e` received.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where received and scene read its body.
pub open(super) spec fn sent_for(c: SerialRunInputs, e: EventRef) -> IMap<nat, Sent> {
    choose|sent: IMap<nat, Sent>| sent_fits(c, e, sent, staged_for(c, e))
}

/// **What each event does**, as `serial_device_trace` takes it.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where received, records, host and join read its body.
pub open(super) spec fn does(c: SerialRunInputs) -> Act {
    |e: EventRef, m: Mem|
        DeviceOp {
            event: moved(effect(c, e), m),
            ..bare_op(c, e, sent_for(c, e), staged_for(c, e))
        }
}

// ---------------------------------------------------------------- The trace is the one of the
// order
/// An effect changes memory at its stores alone.
pub proof fn lemma_moved(x: EventExecution, m: Mem)
    ensures
        same_outside(m, moved(event_if_complete(x), m).m1, moved(event_if_complete(x), m).stores),
{
    reveal(event_if_complete);
}

/// Each op is that of its event, and ends.
pub proof fn lemma_does_whole(c: SerialRunInputs)
    ensures
        whole_ops(c.r, does(c)),
{
    reveal(effect);
    let act = does(c);
    assert forall|e: EventRef, m: Mem| in_range(c.r.invocations, e) implies {
        let o = #[trigger] act(e, m);
        &&& op_ref(o) == e && o.plan == c.r.invocations[e.step as int].plan && o.unfinished
            == ISet::<DeviceId>::empty()
        &&& o.event.m0 == m && same_outside(m, o.event.m1, o.event.stores)
    } by {
        let raw = match work_for(c, e) {
            Some(w) => work_effect(w),
            None => match staged_for(c, e) {
                Some(b) => EventExecution { m1: b, stores: b.bytes.dom(), ..nothing() },
                None => c.given[(e.step, e.unit)].events[e.local as int],
            },
        };
        lemma_moved(raw, m);
    }
}

/// In a rising list, the place of element `i` is `i`.
pub proof fn lemma_place(es: Seq<EventRef>, i: int)
    requires
        rising(es) && 0 <= i < es.len(),
    ensures
        place(es, es[i]) == i,
{
    let j = place(es, es[i]);
    assert(es[i] == es[i]);
    assert(0 <= j < es.len() && es[j] == es[i]);
    if j < i {
        assert(ref_lt(es[j], es[i]));
    } else if i < j {
        assert(ref_lt(es[i], es[j]));
    }
}

/// `mem_after` reads the first `n` alone.
proof fn lemma_mem_prefix(act: Act, a: Seq<EventRef>, b: Seq<EventRef>, mem0: Mem, n: nat)
    requires
        n <= a.len() <= b.len(),
        forall|i: int| 0 <= i < a.len() ==> #[trigger] a[i] == b[i],
    ensures
        mem_after(act, a, mem0, n) == mem_after(act, b, mem0, n),
    decreases n,
{
    if n > 0 {
        lemma_mem_prefix(act, a, b, mem0, (n - 1) as nat);
        assert(a[n - 1] == b[n - 1]);
    }
}

/// The events picked up to `n` are a prefix of those picked up to a later place.
proof fn lemma_picked_prefix(es: Seq<EventRef>, pick: spec_fn(EventRef) -> bool, n: nat, m: nat)
    requires
        n <= m,
    ensures
        picked(es, pick, n).len() <= picked(es, pick, m).len(),
        forall|i: int|
            0 <= i < picked(es, pick, n).len() ==> #[trigger] picked(es, pick, n)[i] == picked(
                es,
                pick,
                m,
            )[i],
    decreases m,
{
    if n < m {
        lemma_picked_prefix(es, pick, n, (m - 1) as nat);
    }
}

/// **The memory of the trace is `stand`.**
proof fn lemma_mem_stands(
    c: SerialRunInputs,
    es: Seq<EventRef>,
    pick: spec_fn(EventRef) -> bool,
    mem0: Mem,
    n: nat,
)
    requires
        n <= es.len(),
    ensures
        mem_after(does(c), picked(es, pick, n), mem0, picked(es, pick, n).len()) == stand(
            c,
            es,
            pick,
            mem0,
            n,
        ),
    decreases n,
{
    if n > 0 {
        let (act, m, e) = (does(c), (n - 1) as nat, es[n - 1]);
        lemma_mem_stands(c, es, pick, mem0, m);
        let (a, b) = (picked(es, pick, m), picked(es, pick, n));
        if pick(e) {
            assert(b == a.push(e));
            lemma_mem_prefix(act, a, b, mem0, a.len());
            assert(b[b.len() - 1] == e);
            let s = stand(c, es, pick, mem0, m);
            assert(mem_after(act, b, mem0, b.len()) == act(e, s).event.m1);
            assert(apply(s, moved(effect(c, e), s)).bytes =~= apply(s, effect(c, e)).bytes);
        }
    }
}

/// Op `i` of the trace: which event, from what memory, and what it did.
pub proof fn lemma_op_stands(
    c: SerialRunInputs,
    pick: spec_fn(EventRef) -> bool,
    mem0: Mem,
    i: int,
) -> (n: int)
    requires
        0 <= i < ran(c.r, pick).len(),
    ensures
        ({
            let es = run_events(c.r.invocations, c.r.invocations.len());
            let o = serial_device_trace(c.r, pick, does(c), mem0).ops[i];
            &&& 0 <= n < es.len() && pick(es[n]) && es[n] == ran(c.r, pick)[i]
            &&& o == (DeviceOp {
                event: moved(effect(c, es[n]), stand(c, es, pick, mem0, n as nat)),
                ..bare_op(c, es[n], sent_for(c, es[n]), staged_for(c, es[n]))
            })
        }),
{
    let es = run_events(c.r.invocations, c.r.invocations.len());
    let act = does(c);
    let l = ran(c.r, pick);
    lemma_run_events(c.r.invocations, c.r.invocations.len());
    lemma_picked(es, pick, es.len());
    lemma_ran(c.r, pick);
    assert(l.contains(l[i]));
    let n = choose|n: int| 0 <= n < es.len() && #[trigger] es[n] == l[i];
    let (a, b) = (picked(es, pick, n as nat), picked(es, pick, (n + 1) as nat));
    assert(b == a.push(es[n]));
    lemma_picked_prefix(es, pick, (n + 1) as nat, es.len());
    lemma_picked_prefix(es, pick, n as nat, es.len());
    assert(b[a.len() as int] == es[n]);
    assert(l[a.len() as int] == l[i]);
    lemma_place(l, i);
    lemma_place(l, a.len() as int);
    lemma_mem_stands(c, es, pick, mem0, n as nat);
    lemma_mem_prefix(act, a, l, mem0, a.len());
    n
}

// ---------------------------------------------------------------- Step by step
/// Two sessions agree on event `e`: it is the same call, with the same result given, the same work
/// and the same staged bytes, and it was submitted in both. Or the first did not submit it, and in
/// the second it is a host read, which changes nothing.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where later read its body.
pub open(super) spec fn runs_agree_on_event(
    c: SerialRunInputs,
    c2: SerialRunInputs,
    pick: spec_fn(EventRef) -> bool,
    pick2: spec_fn(EventRef) -> bool,
    e: EventRef,
) -> bool {
    let quiet = |w: Option<HostWorkEntry>| w matches Some(HostWorkEntry::Read { .. });
    &&& c.r.invocations[e.step as int].plan == c2.r.invocations[e.step as int].plan
        && c.r.invocations[e.step as int].args == c2.r.invocations[e.step as int].args
    &&& c.given[(e.step, e.unit)] == c2.given[(e.step, e.unit)]
    &&& (pick(e) == pick2(e) && work_for(c, e) == work_for(c2, e) && staged_for(c, e) == staged_for(
        c2,
        e,
    )) || (!pick(e) && quiet(work_for(c2, e)))
}

/// **The memory depends only on the events before it.** Take a session that went on, with more
/// records, inputs and answers, and that was given the same results for the calls of the shorter
/// one. It has the same memory up to the place where the shorter one ends, except for the bytes of
/// the inputs that it was given since (`mem0`, on the host).
pub proof fn lemma_step_by_step(
    c: SerialRunInputs,
    c2: SerialRunInputs,
    es: Seq<EventRef>,
    es2: Seq<EventRef>,
    picks: (spec_fn(EventRef) -> bool, spec_fn(EventRef) -> bool),
    mems: (Mem, Mem),
    n: nat,
)
    requires
        c.d == c2.d && c.sem == c2.sem,
        n <= es.len() <= es2.len(),
        forall|i: int|
            0 <= i < n ==> #[trigger] es[i] == es2[i] && runs_agree_on_event(
                c,
                c2,
                picks.0,
                picks.1,
                es[i],
            ),
        gpu_part(c.d, mems.0) == gpu_part(c.d, mems.1),
    ensures
        gpu_part(c.d, stand(c, es, picks.0, mems.0, n)) == gpu_part(
            c.d,
            stand(c2, es2, picks.1, mems.1, n),
        ),
        forall|x: Addr| #[trigger]
            same_at(mems.0, mems.1, x) ==> same_at(
                stand(c, es, picks.0, mems.0, n),
                stand(c2, es2, picks.1, mems.1, n),
                x,
            ),
    decreases n,
{
    if n > 0 {
        let m = (n - 1) as nat;
        lemma_step_by_step(c, c2, es, es2, picks, mems, m);
        let (s, s2, e) = (
            stand(c, es, picks.0, mems.0, m),
            stand(c2, es2, picks.1, mems.1, m),
            es[n - 1],
        );
        assert(e == es2[n - 1] && runs_agree_on_event(c, c2, picks.0, picks.1, e));
        let (t, t2) = (stand(c, es, picks.0, mems.0, n), stand(c2, es2, picks.1, mems.1, n));
        assert forall|x: Addr| #[trigger] same_at(s, s2, x) implies same_at(t, t2, x) by {
            if picks.0(e) {
                assert(effect(c, e) == effect(c2, e)) by {
                    reveal(effect);
                }
            } else if picks.1(e) {
                // A host read that the shorter session did not submit. It stores nothing.
                assert(effect(c2, e).stores == nothing().stores) by {
                    reveal(effect);
                    reveal(work_effect);
                    reveal(event_if_complete);
                }
            }
        }
        assert forall|x: Addr| #[trigger] same_at(mems.0, mems.1, x) implies same_at(t, t2, x) by {
            assert(same_at(s, s2, x));
        }
        assert forall|x: Addr| !is_host(c.d.devices, x.device) implies #[trigger] same_at(
            t,
            t2,
            x,
        ) by {
            let (g, g2) = (gpu_part(c.d, s), gpu_part(c.d, s2));
            assert(g.bytes.contains_key(x) == g2.bytes.contains_key(x));
            if s.bytes.contains_key(x) {
                assert(g.bytes[x] == s.bytes[x] && g2.bytes[x] == s2.bytes[x]);
            }
            assert(same_at(s, s2, x));
        }
        let (a, b) = (gpu_part(c.d, t).bytes, gpu_part(c.d, t2).bytes);
        assert forall|x: Addr| #[trigger]
            a.contains_key(x) == b.contains_key(x) && (a.contains_key(x) ==> a[x] == b[x]) by {
            if !is_host(c.d.devices, x.device) {
                assert(same_at(t, t2, x));
            }
        }
        assert(a =~= b);
    }
}

/// The two memories hold the same at `x`.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where host, told and later read its body.
pub open(super) spec fn same_at(a: Mem, b: Mem, x: Addr) -> bool {
    a.bytes.contains_key(x) == b.bytes.contains_key(x) && (a.bytes.contains_key(x) ==> a.bytes[x]
        == b.bytes[x])
}

} // verus!
