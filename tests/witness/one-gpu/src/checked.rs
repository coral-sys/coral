//! **Three conditions of the claim's rows, true of a session's run on this deployment**
//! (`lemma_lines_of_session`): every log entry is its plan's (`submitted_launches_ok`), every entry
//! passed the record check (`entries_checked`), and the host's work kept to the bytes that its
//! events name (`host_works_in_views`). A row that is stated under a false condition says nothing,
//! so the example shows them true.
//!
//! An upload may state integer facts after it, and then the record check had something to look at:
//! `lemma_leaves` (`stated`) finds what they are about in the bytes that the upload staged. No fact
//! here is about a table that an earlier upload left (`log_left`).
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::control::PageReusePolicy,
    coral_runtime_execution::session::path::groups::path_state,
    coral_runtime_execution::session::upload_checks::{
        copy_entry, entries_checked, entry_checked, upload_checked,
    },
    coral_runtime_staged_copies::log::log_left,
    coral_runtime_plugin::plugin::backend::{Backend, DevRange},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    super::deploy::*,
    super::fits::lemma_runs_on,
    super::host::{lemma_range, on_host, work_of},
    super::is_run::{session_run, OneParts},
    super::like::*,
    super::plans::*,
    super::ran::{lemma_session_fits, logs_values},
    super::rules::*,
    super::run::*,
    super::stated::{lemma_leaves, leaves_there},
    super::world::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{holds_at, host_works_in_views, work_in_views, HostWorkEntry};
use vstd::prelude::*;

verus! {

/// **An entry's check passes**: only an upload staged bytes, and the facts after it hold where they
/// lie.
proof fn lemma_entry(d: Deployment, r: Run, x: DeviceId, n: int)
    requires
        runs_on(d) && run_like(r),
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && r.logs[x][n] is Op,
    ensures
        entry_checked(d, r, x, n),
{
    let s = r.logs[x][n];
    let at = s->Op_at;
    let j = index_of(at);
    assert(entry_fits(r, s, x)) by {
        reveal(logs_fit);
    }
    lemma_unit_at(at.step, at.unit);
    assert(at == ref_of(j));
    lemma_event_in(d, r, j);
    let (e, a) = (event_in(d, j), run_args(record_of(j)));
    reveal(entry_checked);
    assert forall|code: Seq<u8>, slot: DevRange, dst: DevRange, bytes: Seq<u8>| #[trigger]
        copy_entry(s, code, slot, dst, bytes) implies upload_checked(
        e,
        a,
        slot,
        dst,
        bytes,
        log_left(d, r, x, n),
    ) by {
        assert(is_upload_at(j));
        reveal(upload_checked);
        assert forall|m0: Mem, m1: Mem|
            #![trigger ints_hold(e.int_pre, m0, a), ints_hold(e.int_post, m1, a)]
            holds_at(m0, slot@, bytes) && same_outside(m0, m1, dst.addrs()) && holds_at(
                m1,
                dst@,
                bytes,
            ) implies ints_hold(e.int_post, m1, a) by {
            lemma_leaves(j, code, (slot, dst), bytes, (m0, m1));
            assert(event_right(d, j));
            reveal(event_right);
        }
    }
}

/// **Every entry of the logs passed the record check.**
pub proof fn lemma_checked(d: Deployment, r: Run)
    requires
        runs_on(d) && run_like(r),
    ensures
        entries_checked(d, r),
{
    reveal(entries_checked);
    assert forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && (
        #[trigger] r.logs[x][n]) is Op implies entry_checked(d, r, x, n) by {
        lemma_entry(d, r, x, n);
    }
}

/// The work of event `j` of a host row lies in the bytes that the event names: a fill reads its
/// record's name and writes its whole staging slot, a read reads the outbox.
proof fn lemma_work_in_views(d: Deployment, j: nat, m: Mem)
    requires
        runs_on(d),
        j < n_events() && on_host(j),
    ensures
        work_in_views(work_of(j), event_in(d, j), run_args(record_of(j)), m),
{
    lemma_event_at(j);
    lemma_event_bytes(d, j, m);
    reveal(work_in_views);
    if is_fill_at(j) {
        let (src, dst) = (name_slot(record_of(j)), writes_slot(j)->0);
        lemma_range(src);
        lemma_range(dst);
        assert(loads_of(j) =~= slot_bytes(src));
    } else {
        let k = outbox_of(record_of(j));
        lemma_range(k);
        assert(loads_of(j) =~= slot_bytes(k));
    }
}

/// **The host's work kept to its events' bytes**, at any memory.
pub proof fn lemma_works_in_views(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        runs_on(d) && run_like(r) && ran_fits(r, ran),
    ensures
        host_works_in_views(d, r, ran),
{
    reveal(host_works_in_views);
    assert forall|x: DeviceId, n: int, i: int|
        is_host(d.devices, x) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            x,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((x, n)) implies forall|m: Mem| #[trigger]
        work_in_views(
            ran[(x, n)],
            contract_of(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int],
            r.invocations[r.trace.ops[i].step as int].args,
            m,
        ) by {
        let j = i as nat;
        lemma_op_done(i);
        lemma_op_event(j);
        lemma_event_at(j);
        lemma_event_in(d, r, j);
        lemma_like_entry(r, x, n, ref_of(j));
        assert(ran[(x, n)] == work_of(j)) by {
            reveal(ran_fits);
        }
        assert forall|m: Mem| #[trigger]
            work_in_views(work_of(j), event_in(d, j), run_args(record_of(j)), m) by {
            lemma_work_in_views(d, j, m);
        }
    }
}

/// **The three conditions, of the run of the session's state `x`.**
pub proof fn lemma_lines_of_session<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>)
    requires
        path_state(x.path, one_d()),
        logs_values(x),
    ensures
        submitted_launches_ok(one_d(), session_run(x)),
        entries_checked(one_d(), session_run(x)),
        host_works_in_views(one_d(), session_run(x), x.path.sides.ran()),
{
    let (d, r) = (one_d(), session_run(x));
    lemma_runs_on();
    lemma_session_fits(x);
    lemma_submitted(d, r);
    lemma_checked(d, r);
    lemma_works_in_views(d, r, x.path.sides.ran());
}

} // verus!
