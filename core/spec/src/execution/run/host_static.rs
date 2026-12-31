//! Static facts about host memory and integer facts, over the plans alone. The proof that no two
//! ops race (`lemma_ownership_live`, coral-theorems) reads them; the plan verifier checks them once
//! at start-up, most of them in `host_static` of `coral-plan-devices`.
#![allow(
    unused_imports,
    reason = "statements only: every item here is erased by plain cargo"
)]
use crate::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use crate::execution::memory::*;
use crate::execution::run::*;
use vstd::prelude::*;

verus! {

/// Every copy's peer is a host: no device-to-device copy, so a byte on a GPU is touched only by
/// events with a part there (static, over every launch of every plan).
#[verifier::opaque]
pub open spec fn copy_peers_host(d: Deployment) -> bool {
    forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() ==> match (
        #[trigger] contract_of(d, q as nat, u).events[j].launches[l]).peer {
            Some(p) => is_host(d.devices, p),
            None => true,
        }
}

/// A host byte event `e`'s contract names at memory `m` lies in a host buffer the event accesses
/// (`event_accesses`), inside the buffer's whole range at `args`; a byte its write views may store
/// lies in a buffer it writes.
#[verifier::opaque]
pub open spec fn host_byte_in_buffer(
    d: Deployment,
    q: nat,
    args: Args,
    e: AtomicEvent,
    m: Mem,
    x: Addr,
) -> bool {
    let f = d.plans[q as int].frame;
    exists|b: BufferId|
        f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b)) && event_accesses(e, b)
            && #[trigger] buffer_bytes(args, f, b).contains(x) && (views_write_bytes(
            m,
            args,
            e.writes,
        ).contains(x) ==> event_writes_buffer(e, b))
}

/// **Host bytes stay in their buffers** (static; the plan verifier's check that views and facts on
/// host buffers are word-free and inside the buffer for every argument): at every memory and every
/// argument the frame admits, every host byte an event's contract names lies in one of its host
/// buffers (`host_byte_in_buffer`).
#[verifier::opaque]
pub open spec fn host_bytes_in_buffers(d: Deployment) -> bool {
    forall|q: nat, u: int, j: int, args: Args, m: Mem, x: Addr|
        q < d.plans.len() && plan_event(d, q, u, j) && args_ok(d, q, args) && is_host(
            d.devices,
            x.device,
        ) && (views_footprint(m, args, contract_of(d, q, u).events[j].reads).contains(x)
            || views_write_bytes(m, args, contract_of(d, q, u).events[j].writes).contains(x)
            || views_index_words(args, contract_of(d, q, u).events[j].writes).contains(x)
            || asserts_footprint(m, args, contract_of(d, q, u).events[j].int_pre).contains(x)
            || asserts_footprint(m, args, contract_of(d, q, u).events[j].int_post).contains(x))
            ==> #[trigger] host_byte_in_buffer(d, q, args, contract_of(d, q, u).events[j], m, x)
}

/// Two different events of a plan, one of which stores into a buffer that shares a byte with a
/// buffer the other accesses, for some arguments the frame admits: one comes before the other in
/// the plan. The conflict check gives it (`verify_plan`), and `lemma_apart_next` reads it for host
/// memory, where a contract's bytes lie in its buffers.
#[verifier::opaque]
pub open spec fn buffer_writers_ordered(d: Deployment) -> bool {
    forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, b: BufferId, b2: BufferId|
        #![trigger args_ok(d, q, args), plan_event(d, q, u, j), plan_event(d, q, u2, j2), d.plans[q as int].frame.buffers.contains_key(b), d.plans[q as int].frame.buffers.contains_key(b2)]
        args_ok(d, q, args) && plan_event(d, q, u, j) && plan_event(d, q, u2, j2) && (u, j) != (
            u2,
            j2,
        ) && d.plans[q as int].frame.buffers.contains_key(b)
            && d.plans[q as int].frame.buffers.contains_key(b2) && event_writes_buffer(
            contract_of(d, q, u).events[j],
            b,
        ) && event_accesses(contract_of(d, q, u2).events[j2], b2) && !buffer_bytes(
            args,
            d.plans[q as int].frame,
            b,
        ).disjoint(buffer_bytes(args, d.plans[q as int].frame, b2)) ==> plan_hb(d, q, u, j, u2, j2)
            || plan_hb(d, q, u2, j2, u, j)
}

/// **The plan orders every two of its events that may be parts of collectives and share a card**:
/// two events of several launches each that meet come one before the other. A card makes its
/// collective calls in the plan's order, so two cards never wait for each other, and none runs
/// beside another. The plan verifier checks it (`joints_ordered` there).
#[verifier::opaque]
pub open spec fn joints_ordered(d: Deployment) -> bool {
    forall|q: nat, u: int, j: int, u2: int, j2: int|
        #![trigger plan_event(d, q, u, j), plan_event(d, q, u2, j2)]
        q < d.plans.len() && plan_event(d, q, u, j) && plan_event(d, q, u2, j2) && (u, j) != (
            u2,
            j2,
        ) && contract_of(d, q, u).events[j].launches.len() > 1 && contract_of(
            d,
            q,
            u2,
        ).events[j2].launches.len() > 1 && events_meet(
            d.plans[q as int].frame,
            contract_of(d, q, u).events[j],
            contract_of(d, q, u2).events[j2],
        ) ==> plan_hb(d, q, u, j, u2, j2) || plan_hb(d, q, u2, j2, u, j)
}

/// **No integer fact that an event asks reads a host word** (static, one check beside
/// `host_bytes_in_buffers`): an event's `int_pre` facts load words of buffers that are on no host,
/// so a fact's source and its consumer always share a device part. Of a fact after an event
/// (`int_post`) it says nothing: a copy to a host states facts about the words it moved there.
#[verifier::opaque]
pub open spec fn no_host_word_facts(d: Deployment) -> bool {
    forall|q: int, u: int, j: int, f: int, b: BufferId|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= f < contract_of(d, q as nat, u).events[j].int_pre.len()
            && #[trigger] fact_loads(contract_of(d, q as nat, u).events[j].int_pre[f], b)
            ==> !is_host(d.devices, buffer_device(d.plans[q].frame, b))
}

/// **Every integer entry fact reads a word** (static, beside `no_host_word_facts`): a fact with no
/// word goes through `IntFactSource::Args`. With a word, a fact's source and its consumer share a
/// byte at some live point (so they are ordered), or no point of its box is live and the fact holds
/// with nothing to show.
#[verifier::opaque]
pub open spec fn entry_facts_read_words(d: Deployment) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans.len() && 0 <= x < d.plans[q].entry.len() && !(
        #[trigger] d.plans[q].entry[x] is Stores) ==> exists|b: BufferId| #[trigger]
            fact_loads(d.plans[q].entry[x], b)
}

/// Memory `m` has every byte.
#[verifier::opaque]
pub open spec fn full_mem(m: Mem) -> bool {
    forall|x: Addr| #[trigger] m.bytes.contains_key(x)
}

/// Integer fact `a`'s terms evaluate at every point of its box(es) at `m` and `args`: the guards
/// are defined and the conclusion or value evaluates.
#[verifier::opaque]
pub open spec fn int_fact_defined(m: Mem, args: Args, a: MemAssert) -> bool {
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => forall|pt: Point| #[trigger]
            in_box(args, pt, rank, bounds) ==> guards_defined(m, args, pt, guards) && eval_affine(
                m,
                args,
                pt,
                conclusion,
            ) is Some,
        MemAssert::Distinct { rank, bounds, guards, value } => forall|pt: Point| #[trigger]
            in_box(args, pt, rank, bounds) ==> guards_defined(m, args, pt, guards) && eval_affine(
                m,
                args,
                pt,
                value,
            ) is Some,
        MemAssert::Apart { left, right } => (forall|pt: Point| #[trigger]
            in_box(args, pt, left.rank, left.bounds) ==> guards_defined(m, args, pt, left.guards)
                && eval_affine(m, args, pt, left.value) is Some) && (forall|pt: Point| #[trigger]
            in_box(args, pt, right.rank, right.bounds) ==> guards_defined(m, args, pt, right.guards)
                && eval_affine(m, args, pt, right.value) is Some),
        MemAssert::Stores { .. } => true,
    }
}

/// **Every integer entry fact's terms are closed** (static, by meaning; the plan verifier's check
/// proves it from the syntax: parameters of the frame, coordinates below the rank, buffers of the
/// frame): at every argument the frame admits and a memory that has every byte, each point of the
/// fact's box has defined guards and an evaluating conclusion or value. So a guard that reads no
/// byte is defined at every memory, and a fact with no live point holds with nothing to show.
#[verifier::opaque]
pub open spec fn int_facts_defined(d: Deployment) -> bool {
    forall|q: int, x: int, args: Args, m: Mem|
        0 <= q < d.plans.len() && 0 <= x < d.plans[q].entry.len() && args_ok(d, q as nat, args)
            && full_mem(m) ==> #[trigger] int_fact_defined(m, args, d.plans[q].entry[x])
}

// ---------------------------------------------------------------- One use a host buffer
/// Our own host code runs the event: one launch, on a host, with no peer.
pub open spec fn host_run(d: Deployment, e: AtomicEvent) -> bool {
    e.launches.len() == 1 && is_host(d.devices, e.launches[0].device) && e.launches[0].peer is None
}

/// A driver copy between a device and a host: one launch on a device, with a host as its peer.
pub open spec fn driver_copy(d: Deployment, e: AtomicEvent) -> bool {
    &&& e.launches.len() == 1 && !is_host(d.devices, e.launches[0].device)
    &&& e.launches[0].peer matches Some(p) && is_host(d.devices, p)
}

/// Event `j` of unit `u` of plan `q` names host buffer `b`: it reads, writes or loads a word of it,
/// or states a fact about it (`op_host_buffer`, without a run).
#[verifier::opaque]
pub open spec fn names_host_buffer(d: Deployment, q: nat, u: int, j: int, b: BufferId) -> bool {
    let (f, e) = (d.plans[q as int].frame, contract_of(d, q, u).events[j]);
    &&& q < d.plans.len() && plan_event(d, q, u, j)
    &&& f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b))
    &&& event_touches(e, b) || event_states(e, b)
}

/// Some event of plan `q` that names host buffer `b` writes it, run by host code (`host`) or by a
/// driver copy.
#[verifier::opaque]
pub open spec fn host_buffer_written(d: Deployment, q: nat, b: BufferId, host: bool) -> bool {
    exists|u: int, j: int| #[trigger]
        names_host_buffer(d, q, u, j, b) && event_writes_buffer(contract_of(d, q, u).events[j], b)
            && (if host {
            host_run(d, contract_of(d, q, u).events[j])
        } else {
            driver_copy(d, contract_of(d, q, u).events[j])
        })
}

/// Event `e` of plan `q` writes a buffer that is on no host: with a host as the peer of its one
/// launch, that makes it an upload (`is_upload` says the same of a run's event).
#[verifier::opaque]
pub open spec fn writes_device_buffer(d: Deployment, q: nat, e: AtomicEvent) -> bool {
    exists|b: BufferId| #[trigger]
        event_writes_buffer(e, b) && !is_host(d.devices, buffer_device(d.plans[q as int].frame, b))
}

/// Host buffer `b` of plan `q` is for the driver's copies of one card alone: some event names it,
/// and each that does is a driver copy on card `dev`. It writes the buffer if `out`; else it reads
/// it and is an upload: a copy that read the buffer and wrote no card would stand outside the rule
/// about what an upload sends.
#[verifier::opaque]
pub open spec fn copies_only(d: Deployment, q: nat, b: BufferId, dev: DeviceId, out: bool) -> bool {
    &&& exists|u: int, j: int| #[trigger] names_host_buffer(d, q, u, j, b)
    &&& forall|u: int, j: int| #[trigger]
        names_host_buffer(d, q, u, j, b) ==> {
            let e = contract_of(d, q, u).events[j];
            driver_copy(d, e) && e.launches[0].device == dev && event_touches(e, b)
                && event_writes_buffer(e, b) == out && (out || writes_device_buffer(d, q, e))
        }
}

/// Buffers `b` of plan `q` and `b2` of plan `q2` have one size, whatever the arguments of their
/// invocations. Of a plan that no arguments fit it says nothing, so `copies_fit` asks beside it
/// that the plan which fills the slot can run.
#[verifier::opaque]
pub open spec fn same_size(d: Deployment, q: nat, b: BufferId, q2: nat, b2: BufferId) -> bool {
    let (f, f2) = (d.plans[q as int].frame, d.plans[q2 as int].frame);
    forall|a: Args, a2: Args| #[trigger]
        args_ok(d, q, a) && #[trigger] args_ok(d, q2, a2) ==> match (
            buffer_span(a, f, f.buffers[b]),
            buffer_span(a2, f2, f2.buffers[b2]),
        ) {
            (Some(s), Some(s2)) => s.1 - s.0 == s2.1 - s2.0,
            _ => false,
        }
}

/// Some arguments fit plan `q`: it can run at all.
#[verifier::opaque]
pub open spec fn can_run(d: Deployment, q: nat) -> bool {
    exists|a: Args| #[trigger] args_ok(d, q, a)
}

/// A card, a plan, and a host buffer of it.
pub ghost struct ReadbackBuffer {
    /// The card.
    pub dev: DeviceId,
    /// The plan.
    pub q: nat,
    /// The buffer.
    pub b: BufferId,
}

/// The copies `s` of the deployment fill such a slot as plan `q` sends from: on the same card, on
/// the same host, of the same size, in a plan that can run.
#[verifier::opaque]
pub open spec fn copies_fit(d: Deployment, q: nat, b: BufferId, s: ReadbackBuffer) -> bool {
    &&& s.q < d.plans.len() && copies_only(d, q, b, s.dev, false) && copies_only(
        d,
        s.q,
        s.b,
        s.dev,
        true,
    )
    &&& buffer_device(d.plans[q as int].frame, b) == buffer_device(d.plans[s.q as int].frame, s.b)
        && same_size(d, q, b, s.q, s.b)
    &&& can_run(d, s.q)
}

/// **A kept source**: only uploads of one card name host buffer `b` of plan `q`, and some plan of
/// the deployment has readbacks of that card that fill such a slot. What an upload sends from it is
/// what one such readback left there: that is a rule about the run
/// (`submit::kept::kept_uploads_ok`). A buffer that nobody fills, an inbox, is none.
#[verifier::opaque]
pub open spec fn kept_source(d: Deployment, q: nat, b: BufferId) -> bool {
    exists|s: ReadbackBuffer| #[trigger] copies_fit(d, q, b, s)
}

/// Only host code and driver copies name host buffer `b`, and they state a fact about it only when
/// they read or write it (a copy says that each word it moved is the word it read). What a driver
/// copy reads there, host code of the same plan wrote, or the buffer is a kept source
/// (`kept_source`). (That the write comes first is the order rule's to say.)
#[verifier::opaque]
pub open spec fn host_buffer_users(d: Deployment, q: nat, b: BufferId) -> bool {
    forall|u: int, j: int| #[trigger]
        names_host_buffer(d, q, u, j, b) ==> {
            let e = contract_of(d, q, u).events[j];
            &&& host_run(d, e) || driver_copy(d, e)
            &&& event_touches(e, b)
            &&& driver_copy(d, e) && !event_writes_buffer(e, b) ==> host_buffer_written(
                d,
                q,
                b,
                true,
            ) || kept_source(d, q, b)
        }
}

/// Any two events that name host buffer `b` differ in who runs them exactly when they differ in
/// writing it. Host code uses it from one host.
#[verifier::opaque]
pub open spec fn host_buffer_one_use(d: Deployment, q: nat, b: BufferId) -> bool {
    forall|u: int, j: int, u2: int, j2: int|
        #![trigger names_host_buffer(d, q, u, j, b), names_host_buffer(d, q, u2, j2, b)]
        names_host_buffer(d, q, u, j, b) && names_host_buffer(d, q, u2, j2, b) ==> {
            let (e, e2) = (contract_of(d, q, u).events[j], contract_of(d, q, u2).events[j2]);
            &&& (host_run(d, e) <==> host_run(d, e2)) <==> (event_writes_buffer(e, b)
                <==> event_writes_buffer(e2, b))
            &&& host_run(d, e) && host_run(d, e2) ==> e.launches[0].device == e2.launches[0].device
        }
}

/// **A host buffer has one use** (static, over all plans), read from what the units do with it and
/// never from a name:
/// - a staging slot: host code writes it, driver copies read it;
/// - an outbox: driver copies write it, host code reads it, or nobody does in this plan;
/// - a kept source: only uploads of one card read it, and what one reads a readback of an earlier
///   invocation left there (`kept_source`);
/// - an inbox: no unit writes it, and only host code reads it (a client's input, or a weight's
///   bytes).
///
/// It speaks of the buffers of one plan. That a slot's address in one invocation is no outbox's in
/// another is the runner's to show, from the slots it hands out.
#[verifier::opaque]
pub open spec fn host_buffers_have_one_use(d: Deployment) -> bool {
    forall|q: nat, b: BufferId|
        q < d.plans.len() ==> #[trigger] host_buffer_users(d, q, b) && host_buffer_one_use(d, q, b)
}

/// The launch, when it runs on a device, has no pointer into a host buffer of plan `q` that is an
/// inbox: every host buffer it points into is written by a unit of the plan, or is a kept source,
/// whose address is a slot's.
#[verifier::opaque]
pub open spec fn launch_off_inboxes(d: Deployment, q: nat, l: Launch) -> bool {
    let f = d.plans[q as int].frame;
    forall|t: int|
        0 <= t < l.slots.len() && !is_host(d.devices, l.device) ==> (
        #[trigger] l.slots[t] matches ArgSlot::Ptr { buffer, .. } ==> (f.buffers.contains_key(
            buffer,
        ) && is_host(d.devices, buffer_device(f, buffer)) ==> host_buffer_written(
            d,
            q,
            buffer,
            true,
        ) || host_buffer_written(d, q, buffer, false) || kept_source(d, q, buffer)))
}

/// **No driver gets an inbox's address** (static, over all plans): the engine may name an inbox by
/// a number of its own.
#[verifier::opaque]
pub open spec fn inboxes_off_drivers(d: Deployment) -> bool {
    forall|q: nat, u: int, j: int, l: int|
        #![trigger contract_of(d, q, u).events[j].launches[l]]
        q < d.plans.len() && plan_event(d, q, u, j) && 0 <= l < contract_of(
            d,
            q,
            u,
        ).events[j].launches.len() ==> launch_off_inboxes(
            d,
            q,
            contract_of(d, q, u).events[j].launches[l],
        )
}

// ---------------------------------------------------------------- One launch an event in host
// units
/// **A unit with work on a host has one launch an event** (static, over all plans): once some
/// launch of its contract runs on a host, every event of the contract has exactly one launch, the
/// ones that run on a device too. The engine answers for such a unit whole (`unit_host_built`), so
/// a collective in it would be in no assumption about the devices.
#[verifier::opaque]
pub open spec fn host_units_launch_once(d: Deployment) -> bool {
    forall|q: nat, u: int, j: int|
        q < d.plans.len() && #[trigger] plan_event(d, q, u, j) && unit_host_built(d, q, u)
            ==> contract_of(d, q, u).events[j].launches.len() == 1
}

} // verus!
