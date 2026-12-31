//! **A finished staged upload meets its integer postcondition** (`lemma_upload_ends_fit`).
//!
//! A staged upload is one copy call from a staging slot (`copy_entry`). Before the record was
//! submitted, the record check said: take any memory that meets the upload's integer precondition
//! and holds the staged bytes at the slot. Then every memory with those bytes at the destination
//! and the same bytes elsewhere meets the integer postcondition (`entries_checked`,
//! `upload_checked`). It remains to show that the upload starts from such a memory, on its own
//! past. That memory holds what the entries before the upload on its GPU's log left there, a block
//! table among them (`log_there.rs`). The slot also still holds the staged bytes (`cut.rs`). The
//! slot's fill, ordered before the upload, left them (trusted assumption `run-host-truthful`), and
//! no op between the fill and the upload may write the slot (`lemma_slot_unwritten`). Every op
//! ordered in between stored within its contract, so it leaves them in place.
//!
//! A copy out of a host cache slot is a staged op too, and it may run on the copy stream, where the
//! log says nothing of it. Such an op states no fact, so it has none to meet
//! (`restore_upload_states_no_fact`), and every upload that states one is on the steps' queue
//! (`copy_stream_uploads_restore`).
//!
//! The session gives `uploads_filled`: every finished staged upload of a unit that is not
//! host-built, and not out of a host cache slot, has a fill (`fill_of`) and an entry `u`
//! (`upload_entry`), and that entry is one copy call of the bytes that its fill left, from the
//! fill's slot (`copy_entry`). The upload's entry waits on its fill's `Done`, and the entry says
//! which copy it makes (`entry_says`).
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::{Touches, SlotUses};
#[cfg(verus_keep_ghost)]
use crate::session::host_physical::{host_ops_on_host, op_args, op_event, upload_ends_fit};
#[cfg(verus_keep_ghost)]
use crate::session::host_work_facts::host_works_fit;
#[cfg(verus_keep_ghost)]
use crate::session::rules::uploads_staged::no_kept_source;
#[cfg(verus_keep_ghost)]
use crate::session::slot_order::{fill_of, slot_order_ctx, upload_entry, work_left, work_slot};
#[cfg(verus_keep_ghost)]
use crate::session::upload_checks::{copy_entry, entries_checked, lemma_checked_after};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{staged_mem, DevRange};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    HostWorkEntry, holds_at, host_entries_own, host_memory_truthful, host_thread_logged,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{copy_peers_host, host_buffers_have_one_use, kept_source};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::host_static::built_launch_once;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::{part_before, past_mem, past_op, past_run};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::off_step_stream;
#[cfg(verus_keep_ghost)]
use crate::session::concurrent_copies::copies_off_staged;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

pub(in crate::session) mod cut;
pub(crate) mod no_facts_after_restore_upload;
pub mod log_there;
pub(crate) mod off_staged;
#[cfg(verus_keep_ghost)]
use cut::{lemma_off_host, lemma_pre_below, lemma_slot_at_start, stores_ctx};
#[cfg(verus_keep_ghost)]
use log_there::{gpu_order_ctx, lemma_log_there};

verus! {

/// Memory `m` holds trace op `i`'s staged bytes.
#[verifier::opaque]
pub open spec fn staged_held(r: Run, i: int, m: Mem) -> bool {
    forall|x: Addr| #[trigger]
        r.trace.ops[i].staged->Some_0.bytes.contains_key(x) ==> m.bytes.contains_key(x)
            && m.bytes[x] == r.trace.ops[i].staged->Some_0.bytes[x]
}

/// Log entry `u` is one copy call (`copy_entry`) from the slot of host entry `k`, and it copies the
/// bytes that the work of `k` left there. `c`: the copy's code, the slot and the destination.
// verus-lint: allow(no-new-open-spec): the fill and the entry of one upload, which `uploads_filled` gives
// verus-lint: allow(bytes): the copy's code, as the log keeps it
pub open spec fn upload_copies(
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: (DeviceId, int),
    u: (DeviceId, int),
    c: (Seq<u8>, DevRange, DevRange),
) -> bool {
    &&& r.logs.contains_key(u.0) && 0 <= u.1 < r.logs[u.0].len()
    &&& c.1@ == work_slot(ran[k]) && copy_entry(r.logs[u.0][u.1], c.0, c.1, c.2, work_left(ran[k]))
}

/// Op `i` copies out of a host cache slot: its event touches a kept source of its plan. An earlier
/// record filled that slot, and no host code did. So `kept_uploads_ok` and the trusted premise
/// `kept_slots_truthful` (assumption `record-op`) say what such a copy sent.
// verus-lint: allow(no-new-open-spec): one word, by which `uploads_filled` and `uploads_from` leave these copies out
pub open spec fn is_restore_upload(d: Deployment, r: Run, i: int) -> bool {
    let e = op_ref(r.trace.ops[i]);
    !no_kept_source(d, r.invocations[e.step as int].plan, e.unit as int, e.local as int)
}

/// **A copy out of a host cache slot states no fact after it**, so it has none to meet, whatever
/// bytes it sent. Given by the session (`no_facts_after_restore_upload`): only a plan that copies
/// has such an op, and such a plan states no fact.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; its giver is in `no_facts_after_restore_upload`, one lemma here reads it
#[verifier::opaque]
pub open spec fn restore_upload_states_no_fact(d: Deployment, r: Run) -> bool {
    forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].staged is Some && !unit_host_built(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ) && is_restore_upload(d, r, i) ==> op_event(d, r, i).int_post.len() == 0
}

/// **An op on the copy stream that stages bytes copies out of a host cache slot.** Given by the
/// session (`off_staged`): the copy stream has only copies between a page and the host's memory.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; its giver is in `off_staged`, one lemma here reads it
#[verifier::opaque]
pub open spec fn copy_stream_uploads_restore(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && !is_host(d.devices, dev) && 0 <= n < r.logs[dev].len()
            && off_step_stream(#[trigger] r.logs[dev][n]) && r.logs[dev][n] is Op
            && r.logs[dev][n]->Op_staged is Some ==> {
            let e = r.logs[dev][n]->Op_at;
            !no_kept_source(d, r.invocations[e.step as int].plan, e.unit as int, e.local as int)
        }
}

/// Every finished staged upload of a unit that is not host-built, and not out of a host cache slot
/// (`is_restore_upload`), has a fill (`fill_of`) and an entry (`upload_entry`), and that entry
/// copies what the fill left in its slot (`upload_copies`). Given by the session: the upload's
/// entry waits on its fill's `Done`, and `entry_says` gives the copy call that it records. That the
/// fill's slot is the upload's host bytes (the last clause of `fill_of`) comes from how the record
/// builder binds the slot, not from anything that the run does. It is only about uploads that ran
/// and finished, so it also holds for a record cut short. It says nothing of an op of a host-built
/// unit, since nothing says that a trace has no staged bytes there.
#[verifier::opaque]
pub open spec fn uploads_filled(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].staged is Some && finished(r.trace.ops[i])
            && !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int)
            && !is_restore_upload(d, r, i) ==> exists|
            f: int,
            k: (DeviceId, int),
            u: (DeviceId, int),
            c: (Seq<u8>, DevRange, DevRange),
        | #[trigger]
            fill_of(d, r, ran, i, f, k) && upload_entry(r, i, u) && #[trigger] upload_copies(
                r,
                ran,
                k,
                u,
                c,
            )
}

/// Control: an upload of the record's own that nobody filled is refused, also in a deployment that
/// has host cache slots (`kept_buffer`: a plan and its kept source). `is_restore_upload` leaves out
/// only a copy that itself reads such a slot.
proof fn lemma_unfilled_refused(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
    kept_buffer: (nat, BufferId),
)
    requires
        kept_source(d, kept_buffer.0, kept_buffer.1),
        0 <= i < r.trace.ops.len() && r.trace.ops[i].staged is Some && finished(r.trace.ops[i]),
        !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int),
        ({
            let e = op_ref(r.trace.ops[i]);
            no_kept_source(d, r.invocations[e.step as int].plan, e.unit as int, e.local as int)
        }),
        forall|f: int, k: (DeviceId, int)| !#[trigger] fill_of(d, r, ran, i, f, k),
    ensures
        !uploads_filled(d, r, ran),
{
    reveal(uploads_filled);
    assert(r.trace.ops[i] == r.trace.ops[i]);
}

/// The staged bytes of a copy call are the bytes of its destination: their domain is the
/// destination, and a memory that holds them holds `bytes` at `dst`.
proof fn lemma_staged_dst(r: Run, i: int, dst: DevRange, bytes: Seq<u8>, m: Mem)
    requires
        r.trace.ops[i].staged == Some(staged_mem(dst, bytes)),
        bytes.len() == dst.len(),
        staged_held(r, i, m),
    ensures
        r.trace.ops[i].staged->Some_0.bytes.dom() == dst.addrs(),
        holds_at(m, dst@, bytes),
{
    let b = r.trace.ops[i].staged->Some_0;
    assert(b.bytes.dom() =~= dst.addrs());
    reveal(staged_held);
    reveal(holds_at);
    assert(dst.device() == dst@.device() && dst.base() == dst@.base());
    assert forall|k: int| 0 <= k < bytes.len() implies #[trigger] m.bytes.contains_key(
        Addr { device: dst.device(), offset: dst.base() + k },
    ) by {
        let x = Addr { device: dst.device(), offset: dst.base() + k };
        assert(dst.addrs().contains(x));
        assert(r.trace.ops[i].staged->Some_0.bytes.contains_key(x));
    }
    assert forall|k: int| 0 <= k < bytes.len() implies #[trigger] m.bytes[Addr {
        device: dst.device(),
        offset: dst.base() + k,
    }] == bytes[k] by {
        let x = Addr { device: dst.device(), offset: dst.base() + k };
        assert(dst.addrs().contains(x));
        assert(r.trace.ops[i].staged->Some_0.bytes.contains_key(x));
        assert(m.bytes[x] == b.bytes[x]);
        assert(x.offset - dst.base() == k);
        assert(b.bytes[x] == bytes[k]);
    }
    assert(bytes.len() == dst.len());
    assert(holds_at(m, dst@, bytes));
}

/// **The staged bytes of upload `i` are those of its entry.** Entry `u` holds its occurrence and
/// stages bytes, so it is an upload whose one part is on a GPU (`submitted_launches_ok`). By
/// `device_ran_logged_calls` that part ran the call of entry `u`, the only entry for the occurrence
/// in that log (`submissions_at_most_once`), and the staged bytes of the call are the op's.
pub proof fn lemma_entry_staged(d: Deployment, r: Run, i: int, u: (DeviceId, int))
    requires
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        device_ran_logged_calls(d, r),
        0 <= i < r.trace.ops.len(),
        upload_entry(r, i, u),
    ensures
        r.logs[u.0][u.1] is Op,
        r.logs[u.0][u.1]->Op_at == op_ref(r.trace.ops[i]),
        r.trace.ops[i].staged == r.logs[u.0][u.1]->Op_staged,
{
    let o = r.trace.ops[i];
    let e = op_ref(o);
    reveal(entry_has);
    assert(logged(r.logs, u.0, u.1, e) && staged_at(r, u.0, u.1));
    lemma_submission_prefix_rules(d, r);
    assert(r.logs[u.0][u.1] == r.logs[u.0][u.1]);
    assert(parts(d, r, e).contains(u.0) && is_upload(d, r, e));
    reveal(is_upload);
    assert(launched_on(event_of(d, r, e), u.0));
    reveal(launched_on);
    assert(!is_host(d.devices, u.0));
    assert(r.trace.ops[i] == o);
    let n = choose|n: int| #[trigger]
        logged(r.logs, u.0, n, op_ref(r.trace.ops[i])) && entry_ran(d, r, u.0, n, r.trace.ops[i]);
    reveal(submissions_at_most_once);
    assert(n == u.1);
    assert(entry_ran(d, r, u.0, u.1, o));
    reveal(entry_ran);
    let s = r.logs[u.0][u.1];
    match s {
        Submission::Op { at, staged, .. } => {
            assert(at == op_ref(o) && staged == o.staged);
        },
        _ => {
            assert(false);
        },
    }
}

/// **One finished staged upload meets its integer postcondition** on its own past: its fill left
/// the bytes in the slot, no op ordered in between writes the slot, and the record check holds for
/// those bytes.
proof fn lemma_upload_one(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
    at: (int, DeviceId, int),
)
    requires
        slot_order_ctx(d, r, side.0, side.1),
        stores_ctx(d, r, ran),
        gpu_order_ctx(d, r),
        uploads_filled(d, r, ran),
        restore_upload_states_no_fact(d, r) && copy_stream_uploads_restore(d, r),
        entries_checked(d, r),
        part_before(d, r, at.0, at.1, at.2),
        in_order_before(d, r, at.2),
        r.trace.ops[at.0].staged is Some,
        finished(r.trace.ops[at.0]),
        !unit_host_built(d, r.trace.ops[at.0].plan, r.trace.ops[at.0].unit as int),
        op_entry_facts_hold(d, past_run(d, r), at.0),
    ensures
        ints_hold(
            op_event(d, r, at.0).int_post,
            past_run(d, r).trace.ops[at.0].event.m1,
            op_args(r, at.0),
        ),
{
    let i = at.0;
    let o = r.trace.ops[i];
    if is_restore_upload(d, r, i) {
        assert(op_event(d, r, i).int_post.len() == 0) by {
            reveal(restore_upload_states_no_fact);
            assert(r.trace.ops[i] == o);
        }
        return;
    }
    reveal(uploads_filled);
    assert(r.trace.ops[i] == r.trace.ops[i]);
    let (f, k, u, c) = choose|
        f: int,
        k: (DeviceId, int),
        u: (DeviceId, int),
        c: (Seq<u8>, DevRange, DevRange),
    | #[trigger]
        fill_of(d, r, ran, i, f, k) && upload_entry(r, i, u) && #[trigger] upload_copies(
            r,
            ran,
            k,
            u,
            c,
        );
    let (slot, after, dst) = (c.1, work_left(ran[k]), c.2);
    assert(submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
        && device_ran_logged_calls(d, r)) by {
        reveal(stores_ctx);
    }
    lemma_entry_staged(d, r, i, u);
    assert(!off_step_stream(r.logs[u.0][u.1])) by {
        lemma_submission_prefix_rules(d, r);
        assert(is_upload(d, r, op_ref(o)) && parts(d, r, op_ref(o)).contains(u.0));
        reveal(is_upload);
        assert(launched_on(event_of(d, r, op_ref(o)), u.0));
        assert(!is_host(d.devices, u.0));
        reveal(copy_stream_uploads_restore);
    }
    lemma_pre_below(d, r, side, i, at.2);
    lemma_slot_at_start(d, r, ran, side, (i, f, k), u);
    lemma_log_there(d, r, ran, side, i, u);
    // The entry's staged bytes are the op's, and the op left them at its destination.
    assert(o.staged == Some(staged_mem(dst, after)) && after.len() == dst.len());
    let (m0, m1) = (past_mem(d, r, i), apply(past_mem(d, r, i), o.event));
    assert(past_run(d, r).trace.ops[i] == past_op(d, r, i));
    lemma_staged_ends(d, r, ran, at);
    lemma_staged_dst(r, i, dst, after, m1);
    // The record check.
    lemma_ops_name_events(d, r);
    lemma_checked_after(d, r, u, (c.0, slot, dst, after), m0, m1);
}

/// **A finished staged upload left its staged bytes, and nothing else, on its own past** (the
/// staged half of `device_ran_logged_calls`).
proof fn lemma_staged_ends(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    at: (int, DeviceId, int),
)
    requires
        stores_ctx(d, r, ran),
        part_before(d, r, at.0, at.1, at.2),
        in_order_before(d, r, at.2),
        r.trace.ops[at.0].staged is Some,
        finished(r.trace.ops[at.0]),
        !unit_host_built(d, r.trace.ops[at.0].plan, r.trace.ops[at.0].unit as int),
    ensures
        staged_held(r, at.0, apply(past_mem(d, r, at.0), r.trace.ops[at.0].event)),
        same_outside(
            past_mem(d, r, at.0),
            apply(past_mem(d, r, at.0), r.trace.ops[at.0].event),
            r.trace.ops[at.0].staged->Some_0.bytes.dom(),
        ),
{
    let o = r.trace.ops[at.0];
    assert(staged_ok(o)) by {
        lemma_off_host(d, r, ran, at.0);
        reveal(stores_ctx);
    }
    reveal(staged_ok);
    reveal(staged_held);
}

/// **`upload_ends_fit`**: every finished staged upload of a unit that is not host-built meets its
/// integer postcondition on its own past, if a part of it had ended before an op `n` whose
/// predecessors in the trace met their integer preconditions.
pub proof fn lemma_upload_ends_fit(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
)
    requires
        slot_order_ctx(d, r, side.0, side.1),
        // The stores of kernels, copies, uploads and the host.
        engine_duties(d, r),
        device_safe(d, r),
        device_ran_logged_calls(d, r),
        host_thread_logged(d, r, ran),
        host_memory_truthful(d, r, ran),
        host_works_fit(d, r, ran),
        host_ops_on_host(d, r),
        host_entries_own(d, r),
        host_buffers_have_one_use(d),
        built_launch_once(d, r),
        device_trace_ops_wf(d, r.trace),
        // The order of the ops of one GPU.
        parts_ordered(d, r),
        copies_off_staged(d, r),
        copy_peers_host(d),
        unfinished_in_parts(d, r),
        uploads_filled(d, r, ran),
        restore_upload_states_no_fact(d, r) && copy_stream_uploads_restore(d, r),
        entries_checked(d, r),
    ensures
        upload_ends_fit(d, r),
{
    assert(stores_ctx(d, r, ran)) by {
        reveal(stores_ctx);
    }
    assert(gpu_order_ctx(d, r)) by {
        reveal(gpu_order_ctx);
    }
    reveal(upload_ends_fit);
    let p = past_run(d, r);
    assert forall|i: int, dev: DeviceId, n: int| #[trigger]
        part_before(d, r, i, dev, n) && in_order_before(d, r, n) && r.trace.ops[i].staged is Some
            && finished(r.trace.ops[i]) && !unit_host_built(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ) && op_entry_facts_hold(d, p, i) implies ints_hold(
        op_event(d, r, i).int_post,
        p.trace.ops[i].event.m1,
        op_args(r, i),
    ) by {
        lemma_upload_one(d, r, ran, side, (i, dev, n));
    }
}

} // verus!
