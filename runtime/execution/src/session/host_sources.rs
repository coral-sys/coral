//! **No op's contract writes the source of a host unit** (`lemma_sources_ready`,
//! `host_physical::sources_ready`).
//!
//! One rule about records gives it, through two facts about `src`, the session's inboxes and the
//! host buffers of the weights:
//!
//! `unit_sources_in`: every byte that a logged host unit reads as its source is a host byte of
//! `src`. The record builder names the source: the host buffer of a weight for the load, and the
//! record's inbox for the other records.
//!
//! `writes_miss_any`: no event of any record writes a byte of `src`, at any memory.
//! `host_writes::lemma_writes_miss` shows it from where the session puts written host buffers and
//! from the check at startup; a write on a GPU reaches no host byte.
//!
//! This covers the same record, other records, and a source that two units read. That a source
//! keeps the bytes that the unit was given until the unit runs is a separate fact, about the names
//! and the inbox.
//!
//! These facts assume nothing about what an op met or stored, so the induction over the past run
//! may use them at any op.
#[cfg(verus_keep_ghost)]
use super::host_physical::{op_args, op_event, sources_ready};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{names_honest, source_byte, source_contract_unwritten, HostWorkEntry};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::{past_run, writes_miss_any};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::lemma_sources_miss_past;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ints_hold, views_write_bytes};
use vstd::prelude::*;

verus! {

/// `src` contains every byte that a host unit read as its source, for all host work that `ran`
/// names, also if the trace does not show it.
#[verifier::opaque]
pub open spec fn all_sources_in(
    d: Deployment,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    src: ISet<Addr>,
) -> bool {
    forall|x: (DeviceId, int), a: Addr|
        ran.contains_key(x) && #[trigger] source_byte(ran[x], a) is Some ==> src.contains(a)
            && is_host(d.devices, a.device)
}

/// If `src` contains the sources of all host work, it contains those of the units that the trace
/// shows.
pub proof fn lemma_shown_sources(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    src: ISet<Addr>,
)
    requires
        all_sources_in(d, ran, src),
    ensures
        unit_sources_in(d, r, ran, src),
{
    reveal(all_sources_in);
    reveal(unit_sources_in);
    assert forall|h: DeviceId, n: int, i: int, a: Addr|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, n)) && #[trigger] source_byte(
            ran[(h, n)],
            a,
        ) is Some implies src.contains(a) && is_host(d.devices, a.device) by {
        let x = (h, n);
        assert(ran.contains_key(x) && source_byte(ran[x], a) is Some);
    }
}

/// For every host unit entry that `ran` names and that is logged for an op of the trace, each
/// source byte is a byte of `src` on a host. `src` is the session's inboxes and the host
/// buffers of the weights. The running session shows it from what its hosts ran
/// (`execution_state/needs_proof/host_lines.rs`).
#[verifier::opaque]
pub open spec fn unit_sources_in(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    src: ISet<Addr>,
) -> bool {
    forall|h: DeviceId, n: int, i: int, a: Addr|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, n)) && #[trigger] source_byte(ran[(h, n)], a) is Some
            ==> src.contains(a) && is_host(d.devices, a.device)
}

/// No event of any record writes a byte of `src`: for every record of the run and every event of
/// its plan, at every memory where the event's integer precondition holds, its write bytes at the
/// record's arguments are disjoint from `src`. `host_writes::lemma_writes_miss` shows it: every
/// written host buffer lies in a home, slot or outbox that the session made at startup, and by the
/// check at startup these end below the names of inboxes and weights; a write on a GPU reaches no
/// host byte.
#[verifier::opaque]
pub open spec fn writes_miss(d: Deployment, r: Run, src: ISet<Addr>) -> bool {
    forall|k: int, u: int, j: int, m: Mem|
        0 <= k < r.invocations.len() && plan_event(d, r.invocations[k].plan, u, j) && ints_hold(
            contract_of(d, r.invocations[k].plan, u).events[j].int_pre,
            m,
            r.invocations[k].args,
        ) ==> (#[trigger] views_write_bytes(
            m,
            r.invocations[k].args,
            contract_of(d, r.invocations[k].plan, u).events[j].writes,
        )).disjoint(src)
}

/// An op that met its integer precondition and stayed in its event stored only inside the write
/// bytes of its event.
proof fn lemma_stores_in_writes(d: Deployment, r: Run, j: int)
    requires
        0 <= j < r.trace.ops.len(),
        op_event_ok(d, r, j),
        ints_hold(op_event(d, r, j).int_pre, r.trace.ops[j].event.m0, op_args(r, j)),
    ensures
        r.trace.ops[j].event.stores.subset_of(
            views_write_bytes(r.trace.ops[j].event.m0, op_args(r, j), op_event(d, r, j).writes),
        ),
{
}

/// The contract of an op that met its integer precondition writes no byte of `src`.
proof fn lemma_op_writes_miss(d: Deployment, r: Run, src: ISet<Addr>, j: int)
    requires
        writes_miss(d, r, src),
        device_trace_ops_wf(d, r.trace),
        ops_name_events(r),
        0 <= j < r.trace.ops.len(),
        ints_hold(op_event(d, r, j).int_pre, r.trace.ops[j].event.m0, op_args(r, j)),
    ensures
        views_write_bytes(
            r.trace.ops[j].event.m0,
            op_args(r, j),
            op_event(d, r, j).writes,
        ).disjoint(src),
{
    let o = r.trace.ops[j];
    assert(op_in_plan(d, o));
    assert(o.step < r.invocations.len() && o.plan == r.invocations[o.step as int].plan) by {
        reveal(ops_name_events);
    }
    assert(plan_event(d, o.plan, o.unit as int, o.local as int));
    reveal(writes_miss);
    assert(views_write_bytes(
        o.event.m0,
        r.invocations[o.step as int].args,
        contract_of(
            d,
            r.invocations[o.step as int].plan,
            o.unit as int,
        ).events[o.local as int].writes,
    ).disjoint(src));
}

/// **An op that met its integer precondition and stayed in its event stored no byte of `src`.** So
/// the source of a host unit stays as it was filled until the unit runs. The caller has the
/// precondition of op `j` from the run's entry facts (`entry_facts_hold_below`).
pub proof fn lemma_op_stores_miss(d: Deployment, r: Run, src: ISet<Addr>, j: int, a: Addr)
    requires
        writes_miss(d, r, src),
        device_trace_ops_wf(d, r.trace),
        ops_name_events(r),
        0 <= j < r.trace.ops.len(),
        op_event_ok(d, r, j),
        ints_hold(op_event(d, r, j).int_pre, r.trace.ops[j].event.m0, op_args(r, j)),
        src.contains(a),
    ensures
        !r.trace.ops[j].event.stores.contains(a),
{
    lemma_stores_in_writes(d, r, j);
    lemma_op_writes_miss(d, r, src, j);
}

/// **`sources_ready`**: the names are honest, and no op's contract writes a byte that a host unit
/// reads as its source.
pub proof fn lemma_sources_ready(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    src: ISet<Addr>,
)
    requires
        names_honest(ran),
        unit_sources_in(d, r, ran, src),
        writes_miss_any(d, r, src),
        device_trace_ops_wf(d, r.trace),
        ops_name_events(r),
    ensures
        sources_ready(d, r, ran),
{
    reveal(sources_ready);
    assert forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, n)) implies source_contract_unwritten(d, r, ran[(h, n)], i) by {
        reveal(source_contract_unwritten);
        assert forall|j: int, a: Addr|
            0 <= j < r.trace.ops.len() && j != i && !hb(d, run_fences(r), r.trace, i, j)
                && #[trigger] source_byte(ran[(h, n)], a) is Some implies !(
        #[trigger] contract_writes(d, past_run(d, r), j).contains(a)) by {
            reveal(unit_sources_in);
            assert(op_in_plan(d, r.trace.ops[j]));
            lemma_sources_miss_past(d, r, src, j);
        }
    }
}

} // verus!
