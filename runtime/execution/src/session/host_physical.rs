//! **Every op that the engine built stays inside its contract event** (`lemma_host_built_given`).
//!
//! The engine built an op (`op_engine_built`) if its unit is host-built, that is, host work run
//! through `run_host`, or if it is a staged upload, whose bytes the host staged. For host work, the
//! trusted statement `run-host-truthful` (`host_thread_logged`, `host_memory_truthful`) says what
//! each host op did to memory. For a staged upload the statement about the GPU does
//! (`device_ran_logged_calls`, with `staged_partial_ok` and `staged_ok`). This file names each fact
//! that is needed to derive the op's contract event from these:
//!
//! `host_ops_on_host`: an op of a host-built unit has a part on a host. `open_host_units`
//! refuses a mixed unit.
//!
//! `host_works_fit`: the work that a host entry ran reads only inside its event's read views and
//! writes exactly its write extent, and the bytes that it leaves meet the integer postcondition. It
//! comes from the session's invariant about the kernel's unit (what it binds, what it ran, its
//! contract) and each kernel's `HostKernel::lemma_fits`.
//!
//! `sources_ready`: the condition of the clause about sources at every host op: the names are
//! honest, and no op that does not come after the host op has a contract write in its source. It
//! follows from the names that the session chooses, and because no plan writes an inbox.
//!
//! `host_entries_own`: a host entry names an event whose only part is on that host.
//! `run-host-truthful` asks for it, together with `submissions_at_most_once`. It follows from
//! `submitted_launches_ok` and because a host event has one launch.
//!
//! `sources_apart`: the condition on the names in the clause about sources: no source is in a slot.
//!
//! `staged_writes_fit`: the staged bytes of an upload are exactly the write bytes of its event, at
//! every memory. It follows from `uploads_staged` at the record's memory, and from the copy check:
//! the write views of an upload read no word.
//!
//! `upload_ends_fit`: the integer postcondition of a finished upload holds at the end of the op on
//! its own past. It is proved here from three facts (`lemma_upload_ends_fit`, `upload_fit.rs`): the
//! result of the record check for each entry (`entries_checked`); the fill and the copy call of
//! each upload (`uploads_filled`, from the session); and what the order of the slots depends on
//! (`slot_order_ctx`: the submission rules, the runner's touches, and the plan checks
//! `host_writes_fixed` and `host_buffer_one_writer`).
//!
//! The conclusion is `host_built_given`, which the induction over the past run uses
//! (`lemma_ownership_live`). To avoid a circular argument, what this file asks about a part that
//! had ended before op `n` started depends at most on the ops below `n` having met their integer
//! preconditions on their own pasts (`entry_facts_hold_below` of `past_run` at `n`). It never
//! depends on `unordered_invocations_disjoint`, `host_built_physical_ok`, the trace's own memory,
//! or the precondition of an op `j >= n`. What host work did in the trace's memory
//! (`lemma_host_works_did`) is used only after the induction.
mod cut;

#[cfg(verus_keep_ghost)]
use self::cut::{lemma_work_at_device_trace, lemma_work_in_event};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::{Touches, SlotUses};
#[cfg(verus_keep_ghost)]
use crate::session::host_work_facts::{host_works_fit, lemma_works_in_views};
#[cfg(verus_keep_ghost)]
use crate::session::slot_order::slot_order_ctx;
#[cfg(verus_keep_ghost)]
use crate::session::upload_checks::entries_checked;
#[cfg(verus_keep_ghost)]
use crate::session::upload_fit::{
    copy_stream_uploads_restore, restore_upload_states_no_fact, lemma_upload_ends_fit,
    uploads_filled,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    HostWorkEntry, holds_at, host_entries_own, host_memory_truthful, host_thread_logged,
    host_work_did, host_works_in_views, names_honest, source_byte, source_contract_unwritten,
    sources_apart, work_in_views,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::{host_works_did, source_unwritten};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{copy_peers_host, host_buffers_have_one_use};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::host_static::built_launch_once;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::{ev_of, part_before, part_run, past_run};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::{
    lemma_unordered_ops_apart_before, lemma_past_at_device_trace,
};
#[cfg(verus_keep_ghost)]
use crate::session::concurrent_copies::copies_off_staged;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// The contract event of trace op `i`.
// verus-lint: allow(no-new-open-spec): a name for the event `op_event_ok` reads, so the named facts below say the same
pub open spec fn op_event(d: Deployment, r: Run, i: int) -> AtomicEvent {
    contract_of(
        d,
        r.trace.ops[i].plan,
        r.trace.ops[i].unit as int,
    ).events[r.trace.ops[i].local as int]
}

/// The arguments of the record to which trace op `i` belongs.
// verus-lint: allow(no-new-open-spec): a name for the arguments `op_event_ok` reads, so the named facts below say the same
pub open spec fn op_args(r: Run, i: int) -> Args {
    r.invocations[r.trace.ops[i].step as int].args
}

/// Every op of a host-built unit has a part on a host. It follows from the startup check of
/// the host units, which refuses a unit with launches both on a host and on a GPU
/// (`MixedOwners`).
#[verifier::opaque]
pub open spec fn host_ops_on_host(d: Deployment, r: Run) -> bool {
    forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && unit_host_built(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ) ==> exists|h: DeviceId|
            is_host(d.devices, h) && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(h)
}

/// The work `w` that a host entry ran fits event `e` at arguments `a` from memory `m0`, if the
/// event's integer precondition holds there. The work keeps to the event's views (`work_in_views`,
/// which `run-host-truthful` asks for). The source and the slot of a unit share no byte. Any memory
/// that equals `m0` outside the slot, holds the bytes that the unit left there and holds its source
/// bytes meets the integer postcondition (`HostKernel::lemma_fits`). The event of a read has no
/// integer postcondition. A `Saw` fits no event: no op is logged at a `Saw` entry, since it names
/// none. So a proof of `host_works_fit` must show that the `Saw` entries of `ran` are those of the
/// log.
#[verifier::opaque]
pub open spec fn work_fits(w: HostWorkEntry, e: AtomicEvent, a: Args, m0: Mem) -> bool {
    &&& work_in_views(w, e, a, m0)
    &&& ints_hold(e.int_pre, m0, a) ==> match w {
        HostWorkEntry::Unit { src, from, dst, after } => src.addrs().disjoint(dst.addrs())
            && forall|m1: Mem|
            same_outside(m0, m1, dst.addrs()) && #[trigger] holds_at(m1, dst, after) && holds_at(
                m1,
                src,
                from,
            ) ==> ints_hold(e.int_post, m1, a),
        HostWorkEntry::Read { .. } => e.int_post.len() == 0,
        HostWorkEntry::Saw => false,
    }
}

/// The names of the sources of host units are honest, and no op that does not come after a host op
/// has a contract write in the source of its unit. This is what the clause about sources in
/// `run-host-truthful` asks at that op. It follows from the names that the session chooses
/// (`names_honest`), from the plans never writing an inbox (`host_writes`), and because the name of
/// an inbox lies in no home, slot, outbox or other inbox.
#[verifier::opaque]
pub open spec fn sources_ready(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& names_honest(ran)
    &&& forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, n)) ==> source_contract_unwritten(d, r, ran[(h, n)], i)
}

/// For an op with staged bytes of a unit that is not host-built, these bytes are exactly the write
/// bytes of its event, at every memory (`staged_writes::lemma_staged_writes_fit`). It follows from
/// `uploads_staged` at the record's memory and from the copy check: the write views of an upload
/// read no word, so they are the same at every memory.
#[verifier::opaque]
pub open spec fn staged_writes_fit(d: Deployment, r: Run) -> bool {
    forall|i: int, m: Mem|
        0 <= i < r.trace.ops.len() && r.trace.ops[i].staged is Some && !unit_host_built(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ) ==> r.trace.ops[i].staged->Some_0.bytes.dom() == #[trigger] views_write_bytes(
            m,
            op_args(r, i),
            op_event(d, r, i).writes,
        )
}

/// A finished staged op of a unit that is not host-built, of which a part had ended before op `n`
/// started, meets its integer postcondition at the end of the op on its own past. This assumes that
/// the op and every op below `n` met their integer preconditions on their own pasts. It follows
/// from the record check at submission, whose facts hold at every memory that has the staged bytes
/// at the destination and in the slot. And the slot still holds what its fill left when the upload
/// starts, by the order of the slots and because every op ordered before the upload stays in its
/// event.
#[verifier::opaque]
pub open spec fn upload_ends_fit(d: Deployment, r: Run) -> bool {
    let p = past_run(d, r);
    forall|i: int, dev: DeviceId, n: int| #[trigger]
        part_before(d, r, i, dev, n) && in_order_before(d, r, n) && r.trace.ops[i].staged is Some
            && finished(r.trace.ops[i]) && !unit_host_built(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ) && op_entry_facts_hold(d, p, i) ==> ints_hold(
            op_event(d, r, i).int_post,
            p.trace.ops[i].event.m1,
            op_args(r, i),
        )
}

/// An op of a unit that is not host-built has no launch on a host.
proof fn lemma_not_on_host(d: Deployment, o: DeviceOp)
    requires
        !unit_host_built(d, o.plan, o.unit as int),
        o.local < contract_of(d, o.plan, o.unit as int).events.len(),
    ensures
        !op_on_host(d, o),
{
    reveal(op_on_host);
    if op_on_host(d, o) {
        let l = choose|l: int|
            0 <= l < contract_of(d, o.plan, o.unit as int).events[o.local as int].launches.len()
                && is_host(
                d.devices,
                (#[trigger] contract_of(
                    d,
                    o.plan,
                    o.unit as int,
                ).events[o.local as int].launches[l]).device,
            );
        assert(host_built(contract_of(d, o.plan, o.unit as int), d.devices));
    }
}

/// An op that the engine built has one launch, so its part on that device is the whole op.
proof fn lemma_part_is_whole(d: Deployment, r: Run, i: int, dev: DeviceId)
    requires
        0 <= i < r.trace.ops.len(),
        op_engine_built(d, r.trace.ops[i]),
        built_launch_once(d, r),
    ensures
        part_run(d, past_run(d, r), i, dev).trace.ops[i] == past_run(d, r).trace.ops[i],
        part_run(d, past_run(d, r), i, dev).invocations == r.invocations,
{
    reveal(built_launch_once);
    let p = past_run(d, r);
    assert(ev_of(d, p, i) == ev_of(d, r, i));
}

/// **A part of a host op stays in its event on the op's own past**: the work of its entry did what
/// `run-host-truthful` says, and that work fits at every memory.
proof fn lemma_host_op_ok(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
    dev: DeviceId,
    n: int,
)
    requires
        part_before(d, r, i, dev, n),
        in_order_before(d, r, n),
        unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int),
        host_thread_logged(d, r, ran),
        host_memory_truthful(d, r, ran),
        engine_duties(d, r),
        host_buffers_have_one_use(d),
        host_ops_on_host(d, r),
        host_works_fit(d, r, ran),
        sources_ready(d, r, ran),
        sources_apart(ran),
        host_entries_own(d, r),
        built_launch_once(d, r),
        device_trace_ops_wf(d, r.trace),
    ensures
        op_event_ok(d, part_run(d, past_run(d, r), i, dev), i),
{
    let p = past_run(d, r);
    let o = p.trace.ops[i];
    let (e, a) = (op_event(d, r, i), op_args(r, i));
    lemma_works_in_views(d, r, ran);
    reveal(host_ops_on_host);
    assert(op_ref(r.trace.ops[i]) == op_ref(o));
    let h = choose|h: DeviceId|
        is_host(d.devices, h) && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(h);
    reveal(host_thread_logged);
    let t = choose|t: int| #[trigger]
        logged(r.logs, h, t, op_ref(r.trace.ops[i])) && ran.contains_key((h, t));
    let w = ran[(h, t)];
    assert(names_honest(ran) && source_contract_unwritten(d, r, w, i)) by {
        reveal(sources_ready);
    }
    assert(dev == h) by {
        reveal(host_entries_own);
    }
    assert(host_work_did(w, o, true)) by {
        reveal(host_memory_truthful);
    }
    assert(work_fits(w, e, a, o.event.m0)) by {
        reveal(host_works_fit);
    }
    lemma_work_in_event(w, o, e, a);
    lemma_part_is_whole(d, r, i, dev);
}

/// **A staged upload stays in its event on its own past.** By the trusted statement about the GPU
/// it read nothing and stored only inside its staged bytes, which are its write bytes. A finished
/// one stored exactly these bytes, so its postcondition holds.
proof fn lemma_staged_op_ok(d: Deployment, r: Run, i: int, dev: DeviceId, n: int)
    requires
        part_before(d, r, i, dev, n),
        in_order_before(d, r, n),
        r.trace.ops[i].staged is Some,
        !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int),
        engine_duties(d, r),
        device_ran_logged_calls(d, r),
        staged_writes_fit(d, r),
        upload_ends_fit(d, r),
        built_launch_once(d, r),
        device_trace_ops_wf(d, r.trace),
    ensures
        op_event_ok(d, part_run(d, past_run(d, r), i, dev), i),
{
    reveal(staged_partial_ok);
    let p = past_run(d, r);
    let (o, q) = (r.trace.ops[i], p.trace.ops[i].event);
    let (e, a, b) = (op_event(d, r, i), op_args(r, i), o.staged->Some_0);
    assert(op_in_plan(d, o));
    lemma_not_on_host(d, o);
    assert(staged_op_ok(o));
    assert(same_outside(q.m0, q.m1, q.stores));
    assert(b.bytes.dom() == views_write_bytes(q.m0, a, e.writes)) by {
        reveal(staged_writes_fit);
    }
    if finished(o) && ints_hold(e.int_pre, q.m0, a) {
        assert(op_entry_facts_hold(d, p, i));
        assert(ints_hold(e.int_post, q.m1, a)) by {
            reveal(upload_ends_fit);
        }
    }
    lemma_part_is_whole(d, r, i, dev);
}

/// **A part of an op that the engine built stayed inside its contract event on the op's own past**,
/// if it had ended before op `n` started and the ops below `n` met their integer preconditions on
/// their own pasts (`host_built_given`). `side`: the runner's touches and uses, on which the order
/// of the slots depends.
pub proof fn lemma_host_built_given(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
)
    requires
        host_thread_logged(d, r, ran),
        host_memory_truthful(d, r, ran),
        engine_duties(d, r),
        host_buffers_have_one_use(d),
        host_ops_on_host(d, r),
        host_works_fit(d, r, ran),
        sources_ready(d, r, ran),
        sources_apart(ran),
        host_entries_own(d, r),
        // The kernels' ops between the fill of a slot and its upload.
        device_safe(d, r),
        device_ran_logged_calls(d, r),
        built_launch_once(d, r),
        staged_writes_fit(d, r),
        slot_order_ctx(d, r, side.0, side.1),
        uploads_filled(d, r, ran),
        restore_upload_states_no_fact(d, r),
        entries_checked(d, r),
        // What the facts of an upload read besides its slot: the words that earlier uploads in the
        // log of its GPU left there.
        parts_ordered(d, r),
        copies_off_staged(d, r) && copy_stream_uploads_restore(d, r),
        copy_peers_host(d),
        unfinished_in_parts(d, r),
        device_trace_ops_wf(d, r.trace),
    ensures
        host_built_given(d, r),
{
    lemma_works_in_views(d, r, ran);
    lemma_upload_ends_fit(d, r, ran, side);
    reveal(host_built_given);
    let p = past_run(d, r);
    assert forall|i: int, dev: DeviceId, n: int| #[trigger]
        part_before(d, r, i, dev, n) && op_engine_built(d, r.trace.ops[i]) && in_order_before(
            d,
            r,
            n,
        ) implies op_event_ok(d, #[trigger] part_run(d, p, i, dev), i) by {
        if unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int) {
            lemma_host_op_ok(d, r, ran, i, dev, n);
        } else {
            lemma_staged_op_ok(d, r, i, dev, n);
        }
    }
}

/// **Every op with a part on a host has its entry in that device's log, and `ran` names the
/// work of the entry.** This is what `host_thread_logged` says about the log. A proof that needs
/// the work of an op uses this statement instead of the trusted one.
#[verifier::opaque]
pub closed spec fn host_ops_named(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    forall|h: DeviceId, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(h) ==> exists|n: int| #[trigger]
            logged(r.logs, h, n, op_ref(r.trace.ops[i])) && ran.contains_key((h, n))
}

/// `host_ops_named` follows from the trusted statement.
pub proof fn lemma_host_ops_named(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        host_thread_logged(d, r, ran),
    ensures
        host_ops_named(d, r, ran),
{
    reveal(host_thread_logged);
    reveal(host_ops_named);
}

/// The entry of host op `i` on host `h`.
pub proof fn lemma_named_entry(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    h: DeviceId,
    i: int,
) -> (n: int)
    requires
        host_ops_named(d, r, ran),
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(h),
    ensures
        logged(r.logs, h, n, op_ref(r.trace.ops[i])) && ran.contains_key((h, n)),
{
    reveal(host_ops_named);
    choose|n: int| #[trigger]
        logged(r.logs, h, n, op_ref(r.trace.ops[i])) && ran.contains_key((h, n))
}

/// **What the host work did, in the trace's own memory** (`host_works_did`), if every op of the run
/// met its integer precondition on its own past and stayed in its event. Then `past_mem(i)` and the
/// trace's memory agree on everything that the contract of op `i` reads
/// (`lemma_past_is_device_trace`), and host work kept to the views of its event.
pub proof fn lemma_host_works_did(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int),
        ops_in_events(d, r),
        host_thread_logged(d, r, ran),
        host_memory_truthful(d, r, ran),
        engine_duties(d, r) && contracts_apart(d, past_run(d, r)),
        host_buffers_have_one_use(d),
        host_ops_on_host(d, r),
        host_works_fit(d, r, ran),
        sources_ready(d, r, ran),
        sources_apart(ran),
        host_entries_own(d, r),
        device_trace_ops_wf(d, r.trace),
        device_trace_wf(r.trace),
        device_trace_linearizes_hb(d, r),
        fences_forward(r),
    ensures
        host_works_did(d, r, ran),
{
    reveal(ops_in_events);
    let (p, len) = (past_run(d, r), r.trace.ops.len() as int);
    lemma_works_in_views(d, r, ran);
    lemma_unordered_ops_apart_before(d, past_run(d, r));
    reveal(host_works_did);
    assert forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, n)) implies host_work_did(ran[(h, n)], r.trace.ops[i], true)
        && source_unwritten(r, ran[(h, n)], i) by {
        let (w, o) = (ran[(h, n)], r.trace.ops[i]);
        let (e, a, m) = (op_event(d, r, i), op_args(r, i), p.trace.ops[i].event.m0);
        assert(names_honest(ran) && source_contract_unwritten(d, r, w, i)) by {
            reveal(sources_ready);
        }
        assert(part_before(d, r, i, h, len)) by {
            reveal(host_entries_own);
        }
        assert(host_work_did(w, p.trace.ops[i], true)) by {
            reveal(host_memory_truthful);
        }
        assert(work_in_views(w, e, a, m)) by {
            reveal(host_works_in_views);
        }
        lemma_entry_facts_hold_at(d, p, len, i);
        lemma_past_at_device_trace(d, r, i);
        lemma_work_at_device_trace(w, o, m, e, a, contract_consults(d, p, i));
        assert(source_unwritten(r, w, i)) by {
            reveal(source_unwritten);
            reveal(source_contract_unwritten);
            assert forall|j: int, x: Addr|
                0 <= j < i && #[trigger] source_byte(w, x) is Some implies !(
            #[trigger] r.trace.ops[j].event.stores.contains(x)) by {
                assert(!hb(d, run_fences(r), r.trace, i, j));
                assert(op_writes(d, r, j).subset_of(contract_writes(d, p, j)));
                assert(!contract_writes(d, p, j).contains(x));
            }
        }
    }
}

} // verus!
