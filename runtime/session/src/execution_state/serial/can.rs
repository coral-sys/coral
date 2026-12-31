//! **A rule about one kernel's unit at a time** (`every_unit_can`): from whatever the GPUs hold,
//! some result of it is right, and finite where the unit's facts hold. `told` makes a session's run
//! of it.
//!
//! `lemma_unit_can` lets somebody outside of this crate show the rule for a unit whose last event
//! does the work. `lemma_unit_gives` lets them show more of a unit of one event: that it can also
//! take the memory to one of which they know something (`can_give`).
use super::super::checked_execution::CheckedExecution;
#[cfg(verus_keep_ghost)]
use super::super::theorem::{checkpoint_of, last_collected, lemma_last_collected};
use super::super::theorem::startup_known;
use super::build::*;
use super::join::*;
use super::not_back::*;
#[cfg(verus_keep_ghost)]
use super::reads_stay::lemma_none_read;
use super::scene::*;
use super::units::*;
use super::values::*;
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::clauses::numbers_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{groups::path_state, load_read::lemma_records_whole};
#[cfg(verus_keep_ghost)]
use super::super::steps::lines::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup_gives::sem_of;
use coral_plan_verifier::verify::VerifiedDeployment;
use coral_runtime_plugin::plugin::backend::*;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
use coral_spec::execution::host::*;
use coral_spec::execution::run::host_static::*;
use coral_spec::model::eval::*;

verus! {

/// The GPUs' bytes of `m` are `g`.
pub closed spec fn gpus_hold(d: Deployment, m: Mem, g: Mem) -> bool {
    gpu_part(d, m) == g
}

/// Every memory has some bytes on the GPUs.
pub proof fn lemma_gpus_there(d: Deployment, m: Mem) -> (g: Mem)
    ensures
        gpus_hold(d, m, g),
{
    gpu_part(d, m)
}

/// And one set of them alone.
pub proof fn lemma_one_gpus(d: Deployment, m: Mem, g: Mem, g2: Mem)
    requires
        gpus_hold(d, m, g) && gpus_hold(d, m, g2),
    ensures
        g == g2,
{
}

/// Two memories whose GPUs hold the same agree on every byte that is on a GPU.
pub proof fn lemma_gpus_agree(d: Deployment, m: Mem, m2: Mem, g: Mem, near: ISet<DeviceId>)
    requires
        gpus_hold(d, m, g) && gpus_hold(d, m2, g),
        forall|x: DeviceId| #[trigger] near.contains(x) ==> !is_host(d.devices, x),
    ensures
        agree_on(m, m2, ISet::new(|x: Addr| near.contains(x.device))),
{
    let (a, b) = (gpu_part(d, m), gpu_part(d, m2));
    let on = ISet::new(|x: Addr| near.contains(x.device));
    assert forall|x: Addr| #[trigger] on.contains(x) implies (m.bytes.contains_key(x)
        <==> m2.bytes.contains_key(x)) && (m.bytes.contains_key(x) ==> m.bytes[x]
        == m2.bytes[x]) by {
        assert(!is_host(d.devices, x.device));
        assert(a.bytes.contains_key(x) == m.bytes.contains_key(x) && b.bytes.contains_key(x)
            == m2.bytes.contains_key(x));
        if m.bytes.contains_key(x) {
            assert(a.bytes[x] == m.bytes[x] && b.bytes[x] == m2.bytes[x]);
        }
    }
}

/// The event that does nothing.
// verus-lint: allow(no-new-open-spec): the form in which `lemma_unit_can` takes a result
pub open spec fn idle(m: Mem) -> EventExecution {
    EventExecution { m0: m, m1: m, loads: ISet::empty(), stores: ISet::empty() }
}

/// The event `x`, done from memory `m`.
// verus-lint: allow(no-new-open-spec): the form in which `lemma_unit_can` takes a result
pub open spec fn done_from(x: EventExecution, m: Mem) -> EventExecution {
    EventExecution { m0: m, m1: apply(m, x), loads: x.loads, stores: x.stores }
}

/// A unit of `n` events with the inner values `vals`, run from memory `m`: the last one does `x`,
/// and the ones before it nothing.
// verus-lint: allow(no-new-open-spec): the form in which `lemma_unit_can` takes a result
pub open spec fn unit_from(
    n: nat,
    x: EventExecution,
    args: Args,
    vals: IMap<(int, int), Tensor>,
    m: Mem,
) -> UnitEvent {
    let does = |j: int|
        if j == n - 1 {
            done_from(x, m)
        } else {
            idle(m)
        };
    UnitEvent { args, events: Seq::new(n, does), body_values: vals }
}

/// The unit is right for the contract `k` from memory `m`: it meets the contract, each event stays
/// within its bytes, and it stores numbers where the facts hold.
// verus-lint: allow(no-new-open-spec): what `lemma_unit_can` asks
#[verifier::opaque]
pub open spec fn one_is_good(
    sem: Sem,
    k: KernelContract,
    args: Args,
    x: EventExecution,
    vals: IMap<(int, int), Tensor>,
    m: Mem,
) -> bool {
    let ue = unit_from(k.events.len(), x, args, vals, m);
    &&& meets(k, sem, ue)
    &&& forall|j: int|
        0 <= j < k.events.len() ==> inside(k.events[j], args, #[trigger] ue.events[j])
    &&& k.body.len() > 0 && all_int_pre(k, ue) ==> forall|i: int|
        !#[trigger] output_nonfinite(sem.codecs, k, ue, i)
}

/// Its events as a result that somebody gives.
spec fn events_of_last(n: nat, x: EventExecution) -> Seq<EventExecution> {
    Seq::new(
        n,
        |j: int|
            if j == n - 1 {
                x
            } else {
                idle(Mem { bytes: IMap::empty() })
            },
    )
}

/// Run one after the other from `m`, they are the unit's.
proof fn lemma_chain_of_last(
    n: nat,
    x: EventExecution,
    args: Args,
    vals: IMap<(int, int), Tensor>,
    m: Mem,
    i: nat,
)
    requires
        i <= n,
    ensures
        ({
            let (c, u) = (chain(events_of_last(n, x), m, i), unit_from(n, x, args, vals, m));
            &&& c.len() == i && forall|j: int| 0 <= j < i ==> #[trigger] c[j] == u.events[j]
            &&& 0 < i < n ==> c.last().m1 == m
        }),
    decreases i,
{
    if i > 0 {
        lemma_chain_of_last(n, x, args, vals, m, (i - 1) as nat);
        let y = idle(Mem { bytes: IMap::empty() });
        assert(apply(m, y).bytes =~= m.bytes);
    }
}

/// **A unit whose last event does the work** has a result that is right and finite from the GPUs'
/// bytes `g`, if it is good from every memory that has them.
proof fn lemma_did_well(
    sem: Sem,
    (d, q, u): (Deployment, nat, int),
    args: Args,
    g: Mem,
    x: EventExecution,
    vals: IMap<(int, int), Tensor>,
) -> (did: UnitResult)
    requires
        contract_of(d, q, u).events.len() >= 1,
        forall|m: Mem| #[trigger]
            gpus_hold(d, m, g) ==> one_is_good(sem, contract_of(d, q, u), args, x, vals, m),
    ensures
        did_right(sem, d, q, u, args, g, did) && did_finite(sem, d, q, u, args, g, did),
        did.events == events_of_last(contract_of(d, q, u).events.len(), x),
{
    let k = contract_of(d, q, u);
    let n = k.events.len();
    let did = UnitResult { events: events_of_last(n, x), body: vals };
    assert forall|m: Mem| unit_at(args, did, m) == #[trigger] unit_from(n, x, args, vals, m) by {
        lemma_chain_of_last(n, x, args, vals, m, n);
        assert(chain(did.events, m, n) =~= unit_from(n, x, args, vals, m).events);
    }
    assert(did_right(sem, d, q, u, args, g, did)) by {
        assert forall|m: Mem| gpu_part(d, m) == g implies #[trigger] did_at(
            sem,
            d,
            q,
            u,
            args,
            m,
            did,
        ) by {
            assert(gpus_hold(d, m, g));
            assert(unit_at(args, did, m) == unit_from(n, x, args, vals, m));
            reveal(one_is_good);
            reveal(did_at);
        }
        reveal(did_right);
    }
    assert(did_finite(sem, d, q, u, args, g, did)) by {
        assert forall|m: Mem, i: int|
            k.body.len() > 0 && gpu_part(d, m) == g && all_int_pre(
                k,
                unit_at(args, did, m),
            ) implies !#[trigger] output_nonfinite(sem.codecs, k, unit_at(args, did, m), i) by {
            assert(gpus_hold(d, m, g));
            assert(unit_at(args, did, m) == unit_from(n, x, args, vals, m));
            reveal(one_is_good);
        }
        reveal(did_finite);
    }
    did
}

/// **Such a unit can go on well** from the GPUs' bytes `g`.
pub proof fn lemma_unit_can(
    sem: Sem,
    (d, q, u): (Deployment, nat, int),
    args: Args,
    g: Mem,
    x: EventExecution,
    vals: IMap<(int, int), Tensor>,
)
    requires
        contract_of(d, q, u).events.len() >= 1,
        forall|m: Mem| #[trigger]
            gpus_hold(d, m, g) ==> one_is_good(sem, contract_of(d, q, u), args, x, vals, m),
    ensures
        can_good(sem, d, q, u, args, g),
{
    let did = lemma_did_well(sem, (d, q, u), args, g, x, vals);
    reveal(can_good);
}

/// The event left a value at each byte that it stored.
// verus-lint: allow(no-new-open-spec): one line, what `lemma_unit_gives` asks of an event
pub open spec fn left_all(x: EventExecution) -> bool {
    x.stores.subset_of(x.m1.bytes.dom())
}

/// The result is of one event, which takes the memory `m` to one where `next` holds.
// verus-lint: allow(no-new-open-spec): three lines, open in serial/ alone, where told reads its body
pub open(super) spec fn gives(did: UnitResult, m: Mem, next: spec_fn(Mem) -> bool) -> bool {
    did.events.len() == 1 && left_all(did.events[0]) && next(apply(m, did.events[0]))
}

/// **From the memory `m` the unit can go on well to a memory where `next` holds.**
#[verifier::opaque]
pub open(super) spec fn can_give(
    sem: Sem,
    d: Deployment,
    q: nat,
    u: int,
    args: Args,
    m: Mem,
    next: spec_fn(Mem) -> bool,
) -> bool {
    exists|did: UnitResult|
        did_right(sem, d, q, u, args, gpu_part(d, m), did) && did_finite(
            sem,
            d,
            q,
            u,
            args,
            gpu_part(d, m),
            did,
        ) && #[trigger] gives(did, m, next)
}

/// **A unit of one event can go on so**, if the event is good from every memory whose GPUs hold
/// what those of `m` hold, and takes `m` to such a memory.
pub proof fn lemma_unit_gives(
    sem: Sem,
    (d, q, u): (Deployment, nat, int),
    args: Args,
    (m, next): (Mem, spec_fn(Mem) -> bool),
    x: EventExecution,
    vals: IMap<(int, int), Tensor>,
)
    requires
        contract_of(d, q, u).events.len() == 1,
        forall|m2: Mem, g: Mem|
            gpus_hold(d, m, g) && #[trigger] gpus_hold(d, m2, g) ==> one_is_good(
                sem,
                contract_of(d, q, u),
                args,
                x,
                vals,
                m2,
            ),
        left_all(x) && next(apply(m, x)),
    ensures
        can_give(sem, d, q, u, args, m, next),
{
    let g = gpu_part(d, m);
    assert(gpus_hold(d, m, g));
    let did = lemma_did_well(sem, (d, q, u), args, g, x, vals);
    assert(did.events[0] == x);
    assert(gives(did, m, next));
    reveal(can_give);
}

/// **Each kernel's unit of each plan can go on well**, at every argument that the plan admits and
/// whatever the GPUs hold.
#[verifier::opaque]
pub open spec fn every_unit_can(sem: Sem, d: Deployment) -> bool {
    forall|q: nat, u: int, args: Args, g: Mem|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && args_ok(d, q, args)
            && is_gpu_unit(d, q, u) ==> #[trigger] can_good(sem, d, q, u, args, g)
}

/// The unit is a kernel's: neither host code nor a staged copy does it.
// verus-lint: allow(no-new-open-spec): one name, open in serial/ alone, where told reads its body
pub open(super) spec fn is_gpu_unit(d: Deployment, q: nat, u: int) -> bool {
    is_kernel_unit(d, q, u)
}

/// A unit whose first launch is on a host, or whose only event copies from a host, is no kernel's.
pub proof fn lemma_gpu_unit(d: Deployment, q: nat, u: int)
    requires
        is_gpu_unit(d, q, u) && contract_of(d, q, u).events.len() == 1,
    ensures
        !unit_host_built(d, q, u) && !event_uploads(d, q, contract_of(d, q, u).events[0]),
{
    reveal(is_kernel_unit);
}

/// A unit of one launch on a GPU is a kernel's, if no host is the launch's peer or all that the
/// event writes is on a host.
pub proof fn lemma_is_gpu_unit(d: Deployment, q: nat, u: int)
    requires
        ({
            let (k, f) = (contract_of(d, q, u), d.plans[q as int].frame);
            let e = k.events[0];
            &&& k.events.len() == 1 && e.launches.len() == 1 && !is_host(
                d.devices,
                e.launches[0].device,
            )
            &&& e.launches[0].peer is None || forall|w: int, x: int|
                0 <= w < e.writes.len() && 0 <= x < e.writes[w].write_units.len() ==> is_host(
                    d.devices,
                    buffer_device(f, (#[trigger] e.writes[w].write_units[x]).buffer),
                )
        }),
    ensures
        is_gpu_unit(d, q, u),
{
    let (k, f) = (contract_of(d, q, u), d.plans[q as int].frame);
    assert(!event_uploads(d, q, k.events[0])) by {
        reveal(event_uploads);
        let e = k.events[0];
        assert forall|w: int, b: BufferId|
            0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, b)
                && e.launches[0].peer is Some implies is_host(d.devices, buffer_device(f, b)) by {
            let k = choose|k: int|
                0 <= k < e.writes[w].write_units.len() && (
                #[trigger] e.writes[w].write_units[k]).buffer == b;
            assert(is_host(d.devices, buffer_device(f, e.writes[w].write_units[k].buffer)));
        }
    }
    reveal(is_kernel_unit);
}

/// No plan sends a kept slot back to a GPU.
#[verifier::opaque]
pub open spec fn none_sent_back(d: Deployment) -> bool {
    forall|q: nat, b: BufferId| !#[trigger] kept_source(d, q, b)
}

/// While nothing stopped the session, its last hand-over placed all of its events.
pub(super) proof fn lemma_last_placed<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        s.holds() && s.stopped_for() is None,
    ensures
        last_record_placed(s.session().lists.0),
{
    let (p, d) = (s.path.view(), s.path.startup().served().d());
    assert(path_state(p, d) && numbers_right(s.reads, p, false)) by {
        reveal(ExecutionState::state_holds);
    }
    reveal(numbers_right);
    lemma_records_whole(p, d);
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// The accepted deployment that the session serves.
    pub fn deployment(&self) -> (r: &VerifiedDeployment<'a, L>)
        ensures
            *r == self.execution_state().startup().served(),
    {
        self.state_ref().path.startup_ref().deployment()
    }
}

} // verus!
