//! **What the trust files believe of the host holds of the run that is written down**
//! (`lemma_thread_logged`, `lemma_memory_truthful`). The history has the whole of the hosts' logs,
//! in the order of the entries' numbers, with just the bytes that the session noted. So here it is
//! shown and asked of nobody, but for one sentence that no log carries: that a read of a slot gives
//! what was last put there (`reads_give_what_was_put`, assumption `record-op`).
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::ends::ended_as;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::known::{last_put, put_on_host, InLog, reads_give_what_was_put};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::noted::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::serial::can::none_sent_back;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::on_past::{did_in_device_trace, lemma_host_work_on_past};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::source_unwritten;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::lemma_none_sent_back;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::host_work::*;
#[cfg(verus_keep_ghost)]
use crate::made::{host_logs_noted, sources_lie, written_in_full};
#[cfg(verus_keep_ghost)]
use crate::sorted::lemma_number_rises;
// The types that a ghost struct is made of: plain cargo reads it too.
use coral_backend_compiled_model::{history::History, told::ToldDevice};
use coral_spec::execution::{
    host::HostWorkEntry, memory::DeviceId, plan_verifier::Deployment, run::Run,
};
use vstd::prelude::*;

verus! {

/// **The history `h` of run `r` has the hosts' logs, whole, as the session noted them**, and the
/// session kept its rules about them.
#[verifier::opaque]
pub open spec fn hosts_written(
    d: Deployment,
    t: ToldDevice,
    r: Run,
    h: History,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& tells(d, r, h) && follows(t, h) && calls_in_log(t, r, h) && one_queue(d, r, t.dev)
    &&& host_work_noted(d, r, h, ran) && written_in_full(d, t, r, h) && sources_lie(
        d,
        r,
        ran,
        mem_of(h.start),
    )
    &&& host_logs_noted(d, r, ran) && host_entries_own(d, r)
    &&& tokens_ok(r) && submissions_at_most_once(r) && submitted_launches_ok(d, r)
}

/// What is written down, with where it comes from: the plan `d`, the device's story `t`, the run
/// `r`, its history `h`, and what the session noted of its hosts' work.
ghost struct Written {
    d: Deployment,
    t: ToldDevice,
    r: Run,
    h: History,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
}

impl Written {
    /// `hosts_written`, of these.
    spec fn holds(self) -> bool {
        hosts_written(self.d, self.t, self.r, self.h, self.ran)
    }
}

// ---------------------------------------------------------------- Order and log
/// A log that has a part on a host is that host's own.
proof fn lemma_own_log(d: Deployment, r: Run, h: DeviceId, n: int, e: EventRef, x: DeviceId)
    requires
        host_entries_own(d, r),
        is_host(d.devices, h),
        logged(r.logs, h, n, e),
        parts(d, r, e).contains(x),
    ensures
        x == h,
{
    reveal(host_entries_own);
}

/// The call of the history that an entry of a host's log is, ended; and it is the host's own work.
proof fn lemma_host_call(all: Written, x: DeviceId, n: int, e: EventRef) -> (i: int)
    requires
        all.holds(),
        is_host(all.d.devices, x),
        logged(all.r.logs, x, n, e),
    ensures
        all.r.trace.ops.len() == all.h.acts.len(),
        ended_as(all.h, i, e) && op_ref(all.r.trace.ops[i]) == e,
        all.r.trace.ops[i].unfinished == ISet::<DeviceId>::empty(),
        forall|j: int|
            0 <= j < all.r.trace.ops.len() && op_ref(#[trigger] all.r.trace.ops[j]) == e ==> j == i,
{
    let (r, h) = (all.r, all.h);
    reveal(hosts_written);
    reveal(written_in_full);
    reveal(tells);
    let i = choose|i: int| #[trigger] ended_as(h, i, e);
    assert(r.trace.ops[i] == op_of(h, i));
    assert forall|j: int|
        0 <= j < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[j]) == e implies j == i by {
        assert(h.acts[j].at == e && h.acts[i].at == e);
    }
    i
}

/// Of two calls that stand in logs, the one with the smaller number stands first.
proof fn lemma_smaller_first(all: Written, i: int, x: DeviceId, n: int, j: int, y: DeviceId, m: int)
    requires
        all.holds(),
        0 <= i < all.h.acts.len() && 0 <= j < all.h.acts.len(),
        logged(all.r.logs, x, n, all.h.acts[i].at),
        logged(all.r.logs, y, m, all.h.acts[j].at),
        entry_num(all.r.logs[x][n]) < entry_num(all.r.logs[y][m]),
    ensures
        i <= j,
{
    let r = all.r;
    if j < i {
        reveal(hosts_written);
        reveal(written_in_full);
        assert(entry_num(r.logs[y][m]) <= entry_num(r.logs[x][n]));
    }
}

/// What a log knew of the end of a host's work: that work stands before each call that the log has
/// from there on.
proof fn lemma_known_host_first(
    all: Written,
    dev: DeviceId,
    n: int,
    e: EventRef,
    x: DeviceId,
) -> (i: int)
    requires
        all.holds(),
        knew_done(all.r, dev, n, e, x),
        is_host(all.d.devices, x),
    ensures
        all.r.trace.ops.len() == all.h.acts.len(),
        ended_as(all.h, i, e) && op_ref(all.r.trace.ops[i]) == e,
        all.r.trace.ops[i].unfinished == ISet::<DeviceId>::empty(),
        forall|j: int|
            0 <= j < all.r.trace.ops.len() && op_ref(#[trigger] all.r.trace.ops[j]) == e ==> j == i,
        forall|n2: int, i2: int|
            n <= n2 && 0 <= i2 < all.h.acts.len() && #[trigger] logged(
                all.r.logs,
                dev,
                n2,
                all.h.acts[i2].at,
            ) ==> i < i2,
{
    let (d, r, h) = (all.d, all.r, all.h);
    let num = choose|num: nat| #[trigger] knew(r, dev, n, Know::Done(r.sid, num, e, x));
    assert(knew(r, dev, n, Know::Done(r.sid, num, e, x))) by {
        reveal(knew_done);
    }
    assert(tokens_ok(r) && submissions_at_most_once(r) && host_entries_own(d, r)) by {
        reveal(hosts_written);
    }
    assert(num < entry_num(r.logs[dev][n]) && exists|n0: int| #[trigger]
        logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num) by {
        reveal(tokens_ok);
    }
    let n0 = choose|n0: int| #[trigger] logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num;
    let i = lemma_host_call(all, x, n0, e);
    assert forall|n2: int, i2: int|
        n <= n2 && 0 <= i2 < h.acts.len() && #[trigger] logged(
            r.logs,
            dev,
            n2,
            h.acts[i2].at,
        ) implies i < i2 by {
        if n < n2 {
            lemma_number_rises(r, dev, n, n2);
        }
        lemma_smaller_first(all, i, x, n0, i2, dev, n2);
        if i2 == i {
            lemma_one_log(all, i, x, n0, dev, n2);
        }
    }
    i
}

/// A host's call stands in one log, once.
proof fn lemma_one_log(all: Written, i: int, x: DeviceId, n: int, y: DeviceId, m: int)
    requires
        all.holds(),
        0 <= i < all.h.acts.len(),
        is_host(all.d.devices, x),
        logged(all.r.logs, x, n, all.h.acts[i].at),
        logged(all.r.logs, y, m, all.h.acts[i].at),
    ensures
        y == x && m == n,
        all.h.acts[i].work is Host,
{
    let (d, t, r, h) = (all.d, all.t, all.r, all.h);
    reveal(hosts_written);
    let a = h.acts[i];
    assert(act_named(d, r, a)) by {
        reveal(tells);
    }
    reveal(act_named);
    let ls = event_of(d, r, a.at).launches;
    assert(parts(d, r, a.at).contains(ls[0].device));
    lemma_own_log(d, r, x, n, a.at, ls[0].device);
    assert(a.work is Host);
    if y != x {
        if is_host(d.devices, y) {
            lemma_own_log(d, r, y, m, a.at, x);
        } else {
            assert(y == t.dev) by {
                reveal(one_queue);
            }
            reveal(calls_in_log);
        }
    }
    reveal(submissions_at_most_once);
}

/// **The thread's half**: the order of the hosts' work, that each of it is logged with its note,
/// and that no occurrence ran twice.
pub proof fn lemma_thread_logged(
    d: Deployment,
    t: ToldDevice,
    r: Run,
    h: History,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        hosts_written(d, t, r, h, ran),
    ensures
        host_thread_logged(d, r, ran),
{
    let all = Written { d, t, r, h, ran };
    lemma_order(all);
    lemma_all_ran(all);
    assert(tells(d, r, h) && submissions_at_most_once(r)) by {
        reveal(hosts_written);
    }
    assert forall|dev: DeviceId, i: int|
        is_host(d.devices, dev) && 0 <= i < r.trace.ops.len() && #[trigger] parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(dev) implies exists|n: int| #[trigger]
        logged(r.logs, dev, n, op_ref(r.trace.ops[i])) && ran.contains_key((dev, n)) by {
        assert(r.trace.ops.len() == h.acts.len() && op_ref(r.trace.ops[i]) == h.acts[i].at
            && act_named(d, r, h.acts[i])) by {
            reveal(tells);
        }
        let a = h.acts[i];
        assert(a.work is Host) by {
            reveal(act_named);
            let ls = event_of(d, r, a.at).launches;
            let l = choose|l: int| 0 <= l < ls.len() && (#[trigger] ls[l]).device == dev;
            assert(l == 0);
        }
        let (x, n) = lemma_note_of(all, i);
        assert(host_entries_own(d, r)) by {
            reveal(hosts_written);
        }
        lemma_own_log(d, r, x, n, a.at, dev);
    }
    assert forall|i: int, i2: int|
        0 <= i < i2 < r.trace.ops.len() && host_named(d, r, i) implies op_ref(
        #[trigger] r.trace.ops[i],
    ) != op_ref(#[trigger] r.trace.ops[i2]) by {
        reveal(tells);
        assert(h.acts[i].at != h.acts[i2].at);
    }
    reveal(host_thread_logged);
}

/// The note of a host's call.
proof fn lemma_note_of(all: Written, i: int) -> (at: (DeviceId, int))
    requires
        all.holds(),
        0 <= i < all.h.acts.len(),
        all.h.acts[i].work is Host,
    ensures
        logged(all.r.logs, at.0, at.1, all.h.acts[i].at) && is_host(all.d.devices, at.0),
        all.ran.contains_key(at) && all.h.acts[i].work == noted_effect(all.ran[at]),
{
    let (d, r, h, ran) = (all.d, all.r, all.h, all.ran);
    reveal(hosts_written);
    reveal(host_work_noted);
    let (x, n) = choose|x: DeviceId, n: int| #[trigger]
        logged(r.logs, x, n, h.acts[i].at) && is_host(d.devices, x) && ran.contains_key((x, n))
            && h.acts[i].work == noted_effect(ran[(x, n)]);
    (x, n)
}

/// A host's log ran in order, and what a call knew to be done had been done.
proof fn lemma_order(all: Written)
    requires
        all.holds(),
    ensures
        host_order_ok(all.d, all.r),
{
    let (d, r, h) = (all.d, all.r, all.h);
    assert(tells(d, r, h) && tokens_ok(r)) by {
        reveal(hosts_written);
    }
    assert(r.trace.ops.len() == h.acts.len() && forall|i: int|
        0 <= i < h.acts.len() ==> op_ref(#[trigger] r.trace.ops[i]) == h.acts[i].at) by {
        reveal(tells);
    }
    assert forall|dev: DeviceId, n: int, n2: int, e: EventRef, x: DeviceId, i: int, i2: int|
     #[trigger]
        knew_done(r, dev, n, e, x) && is_host(d.devices, x) && 0 <= i < r.trace.ops.len() && 0 <= i2
            < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e && n <= n2
            && #[trigger] logged(r.logs, dev, n2, op_ref(r.trace.ops[i2])) implies i < i2
        && !r.trace.ops[i].unfinished.contains(x) by {
        let k = lemma_known_host_first(all, dev, n, e, x);
        assert(k == i);
        assert(logged(r.logs, dev, n2, h.acts[i2].at));
    }
    assert forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId| #[trigger]
        knew_done(r, dev, n, e, x) && is_host(d.devices, x) implies exists|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(x) by {
        let k = lemma_known_host_first(all, dev, n, e, x);
        assert(op_ref(r.trace.ops[k]) == e);
    }
    assert forall|x: DeviceId, n: int, n2: int, i: int, i2: int|
        is_host(d.devices, x) && n < n2 && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len()
            && #[trigger] logged(r.logs, x, n, op_ref(r.trace.ops[i])) && #[trigger] logged(
            r.logs,
            x,
            n2,
            op_ref(r.trace.ops[i2]),
        ) implies i < i2 && !r.trace.ops[i].unfinished.contains(x) by {
        let k = lemma_host_call(all, x, n, op_ref(r.trace.ops[i]));
        assert(k == i);
        lemma_number_rises(r, x, n, n2);
        lemma_smaller_first(all, i, x, n, i2, x, n2);
        if i == i2 {
            lemma_one_log(all, i, x, n, x, n2);
        }
    }
    reveal(host_order_ok);
}

/// Each earlier entry of a host's log has its op before.
proof fn lemma_all_ran(all: Written)
    requires
        all.holds(),
    ensures
        host_waits_ran(all.d, all.r),
{
    let (d, r, h) = (all.d, all.r, all.h);
    assert(tells(d, r, h) && tokens_ok(r)) by {
        reveal(hosts_written);
    }
    assert forall|x: DeviceId, n: int, n2: int, e: EventRef, i2: int|
        is_host(d.devices, x) && n < n2 && 0 <= i2 < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            x,
            n,
            e,
        ) && #[trigger] logged(r.logs, x, n2, op_ref(r.trace.ops[i2])) implies exists|i: int|
        0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(x) by {
        assert(op_ref(r.trace.ops[i2]) == h.acts[i2].at) by {
            reveal(tells);
        }
        let i = lemma_host_call(all, x, n, e);
        lemma_number_rises(r, x, n, n2);
        lemma_smaller_first(all, i, x, n, i2, x, n2);
        if i == i2 {
            lemma_one_log(all, i, x, n, x, n2);
        }
        assert(op_ref(r.trace.ops[i]) == e);
    }
    reveal(host_waits_ran);
}

// ---------------------------------------------------------------- Memory
/// Where no op below `k` stored a byte, the memory there is the first one's.
proof fn lemma_unstored(t: DeviceTrace, a: Addr, k: int)
    requires
        device_trace_wf(t),
        0 <= k < t.ops.len(),
        forall|j: int| 0 <= j < k ==> !(#[trigger] t.ops[j].event.stores.contains(a)),
        t.mem0.bytes.contains_key(a),
    ensures
        t.ops[k].event.m0.bytes.contains_key(a),
        t.ops[k].event.m0.bytes[a] == t.mem0.bytes[a],
    decreases k,
{
    if k > 0 {
        lemma_unstored(t, a, k - 1);
        let e = t.ops[k - 1].event;
        assert(!e.stores.contains(a));
        assert(e.stores.complement().contains(a));
        assert(same_outside(e.m0, e.m1, e.stores));
        assert(t.ops[k - 1].event.m1 == t.ops[k - 1 + 1].event.m0);
    }
}

/// What call `j` of the history put on a host is what its entry says (`put_on_host`), and it laid
/// nothing else there.
proof fn lemma_puts(all: Written, j: int) -> (at: (DeviceId, int))
    requires
        all.holds(),
        story_right(all.t.table, all.t.calls, all.t.dev, all.t.story),
        0 <= j < all.h.acts.len(),
    ensures
        logged(all.r.logs, at.0, at.1, all.h.acts[j].at),
        put_on_host(all.r, all.t, all.ran, at.0, at.1) matches Some(a) ==> run_of_act(
            all.h.acts[j],
        ).given() == seq![a],
        put_on_host(all.r, all.t, all.ran, at.0, at.1) is None ==> forall|k: int|
            0 <= k < run_of_act(all.h.acts[j]).given().len() ==> (#[trigger] run_of_act(
                all.h.acts[j],
            ).given()[k]).at.device == all.t.dev,
{
    let (t, r, h, ran) = (all.t, all.r, all.h, all.ran);
    let a = h.acts[j];
    let gives = run_of_act(a).given();
    if a.work is Host {
        let at = lemma_note_of(all, j);
        lemma_noted_gives(a, ran[at]);
        assert(at.0 != t.dev && r.logs[at.0][at.1] is Op) by {
            reveal(hosts_written);
            reveal(one_queue);
            reveal(entry_has);
            reveal(submitted_launches_ok);
            assert(!(r.logs[at.0][at.1] is Saw));
        }
        reveal(put_on_host);
        assert(ran[at] == ran[(at.0, at.1)]);
        at
    } else {
        reveal(hosts_written);
        let k = entries_before(h, j);
        let n = choose|n: int| #[trigger]
            logged(r.logs, t.dev, n, a.at) && ops_before(r.logs[t.dev], n) == k;
        assert(logged(r.logs, t.dev, n, a.at) && ops_before(r.logs[t.dev], n) == k) by {
            reveal(calls_in_log);
        }
        assert(r.logs[t.dev][n] is Op) by {
            reveal(calls_in_log);
            reveal(log_tells);
            reveal(entry_has);
        }
        assert(is_entry(t, h, j, k)) by {
            reveal(follows);
        }
        reveal(is_entry);
        lemma_gives_on_device(t, k);
        let e = t.story.entries[k];
        assert(gives =~= lays(e.note));
        reveal(put_on_host);
        (t.dev, n)
    }
}

/// What an entry of a right story lays lies on the device, but for a read-back's.
proof fn lemma_gives_on_device(t: ToldDevice, k: int)
    requires
        story_right(t.table, t.calls, t.dev, t.story),
        0 <= k < t.story.entries.len(),
    ensures
        !(t.story.entries[k].note is ReadBack) ==> forall|i: int|
            0 <= i < lays(t.story.entries[k].note).len() ==> (#[trigger] lays(
                t.story.entries[k].note,
            )[i]).at.device == t.dev,
        t.story.entries[k].note matches EntryNote::ReadBack { to, .. } ==> to.at.device != t.dev,
{
    reveal(story_right);
    reveal(entry_right);
    let e = t.story.entries[k];
    assert(entry_right(t.table, t.calls, t.dev, mem_of(laid_at(t.story, k)), e));
    if let EntryNote::Launch(l) = e.note {
        reveal(launch_right);
        reveal(lies_right);
        reveal(dealt);
        let p = t.table[l.program];
        assert forall|i: int| 0 <= i < l.gives.len() implies (#[trigger] l.gives[i]).at.device
            == t.dev by {
            assert(at_pointer(e.sent, t.dev, p.gives[i], l.gives[i]));
        }
    }
}

/// **Once an array was put over a range of a host, it stays the memory's there while nothing else
/// is put over a byte of it.**
proof fn lemma_put_stays(t: ToldDevice, h: History, a: Laid, j: int, i: int)
    requires
        follows(t, h),
        story_right(t.table, t.calls, t.dev, t.story),
        0 <= j < i <= h.acts.len(),
        ended(h.acts[j]) && run_of_act(h.acts[j]).given() == seq![a],
        forall|k: int|
            j < k < i ==> ranges(run_of_act(#[trigger] h.acts[k]).given()).disjoint(a.at.addrs()),
    ensures
        forall|x: Addr| #[trigger]
            covers(a, x) ==> mem_of(laid_before(h, i)).bytes.contains_key(x) && mem_of(
                laid_before(h, i),
            ).bytes[x] == byte_at(a, x),
    decreases i,
{
    let act = h.acts[i - 1];
    let (was, now) = (laid_before(h, i - 1), laid_before(h, i));
    if i == j + 1 {
        assert(now == act.held + seq![a]);
        assert(now =~= act.held.push(a));
        lemma_lay(act.held, a);
    } else {
        lemma_put_stays(t, h, a, j, i - 1);
        if ended(act) {
            theorem_held(t, h);
            let gives = run_of_act(act).given();
            assert(now == act.held + gives);
            assert(mem_of(act.held) == mem_of(was)) by {
                reveal(held_is_memory);
            }
            lemma_lay_all(act.held, gives);
            assert forall|x: Addr| #[trigger] covers(a, x) implies mem_of(now).bytes.contains_key(x)
                && mem_of(now).bytes[x] == byte_at(a, x) by {
                assert(!ranges(gives).contains(x));
                assert(ranges(gives).complement().contains(x));
                assert(mem_of(was).bytes.contains_key(x));
            }
        }
    }
}

/// A call of the history has one place in the logs.
proof fn lemma_one_place(all: Written, j: int, x: DeviceId, n: int, y: DeviceId, m: int)
    requires
        all.holds(),
        0 <= j < all.h.acts.len(),
        logged(all.r.logs, x, n, all.h.acts[j].at),
        logged(all.r.logs, y, m, all.h.acts[j].at),
    ensures
        y == x && m == n,
{
    let (d, t) = (all.d, all.t);
    if is_host(d.devices, x) {
        lemma_one_log(all, j, x, n, y, m);
    } else if is_host(d.devices, y) {
        lemma_one_log(all, j, y, m, x, n);
    } else {
        reveal(hosts_written);
        reveal(one_queue);
        reveal(submissions_at_most_once);
        assert(x == t.dev && y == t.dev);
    }
}

/// What was put into a slot before a read is a call of the history, and an array of whole bytes on
/// a host.
proof fn lemma_put_there(all: Written, x: DeviceId, n: int, a: Laid, y: DeviceId, m: int) -> (j:
    int)
    requires
        all.holds(),
        story_right(all.t.table, all.t.calls, all.t.dev, all.t.story),
        last_put(all.r, all.t, all.ran, InLog { log: x, n }, a, InLog { log: y, n: m }),
    ensures
        0 <= j < all.h.acts.len(),
        ended(all.h.acts[j]),
        logged(all.r.logs, y, m, all.h.acts[j].at),
        run_of_act(all.h.acts[j]).given() == seq![a],
        laid_whole(a) && a.at.device != all.t.dev,
{
    let (d, t, r, h) = (all.d, all.t, all.r, all.h);
    reveal(last_put);
    let s = r.logs[y][m];
    let e = s->Op_at;
    assert(s is Op) by {
        reveal(put_on_host);
    }
    assert(logged(r.logs, y, m, e)) by {
        reveal(entry_has);
    }
    assert(y == t.dev || is_host(d.devices, y)) by {
        reveal(hosts_written);
        reveal(one_queue);
    }
    let j = choose|j: int| #[trigger] ended_as(h, j, e);
    assert(ended_as(h, j, e)) by {
        reveal(hosts_written);
        reveal(written_in_full);
    }
    let at = lemma_puts(all, j);
    lemma_one_place(all, j, y, m, at.0, at.1);
    lemma_put_whole(all, y, m, a);
    j
}

/// What an entry put on a host is a whole array, and lies on no device.
proof fn lemma_put_whole(all: Written, y: DeviceId, m: int, a: Laid)
    requires
        all.holds(),
        story_right(all.t.table, all.t.calls, all.t.dev, all.t.story),
        all.r.logs.contains_key(y) && 0 <= m < all.r.logs[y].len(),
        put_on_host(all.r, all.t, all.ran, y, m) == Some(a),
    ensures
        laid_whole(a) && a.at.device != all.t.dev,
{
    let (d, t, r) = (all.d, all.t, all.r);
    reveal(put_on_host);
    reveal(hosts_written);
    let k = ops_before(r.logs[y], m);
    if y == t.dev {
        lemma_ops_count(r.logs[y], m);
        reveal(story_right);
        reveal(entry_right);
        reveal(holds_at);
        assert(entry_right(
            t.table,
            t.calls,
            t.dev,
            mem_of(laid_at(t.story, k)),
            t.story.entries[k],
        ));
    } else {
        reveal(one_queue);
        assert(is_host(d.devices, y));
        assert(logged(r.logs, y, m, r.logs[y][m]->Op_at)) by {
            reveal(entry_has);
        }
        reveal(host_logs_noted);
    }
}

/// Between the put and the read nothing put a byte into the slot.
proof fn lemma_between(
    all: Written,
    to: (DeviceId, int),
    i: int,
    a: Laid,
    from: (DeviceId, int),
    j: int,
    k: int,
)
    requires
        all.holds(),
        story_right(all.t.table, all.t.calls, all.t.dev, all.t.story),
        last_put(
            all.r,
            all.t,
            all.ran,
            InLog { log: to.0, n: to.1 },
            a,
            InLog { log: from.0, n: from.1 },
        ),
        0 <= j < k < i < all.h.acts.len(),
        logged(all.r.logs, from.0, from.1, all.h.acts[j].at),
        logged(all.r.logs, to.0, to.1, all.h.acts[i].at),
        a.at.device != all.t.dev,
    ensures
        ranges(run_of_act(all.h.acts[k]).given()).disjoint(a.at.addrs()),
{
    let ((x, n), (y, m)) = (to, from);
    let (t, r, h, ran) = (all.t, all.r, all.h, all.ran);
    let (at, gives) = (lemma_puts(all, k), run_of_act(h.acts[k]).given());
    assert(entry_num(r.logs[y][m]) <= entry_num(r.logs[at.0][at.1]) <= entry_num(r.logs[x][n])) by {
        reveal(hosts_written);
        reveal(written_in_full);
    }
    assert(!(at.0 == y && at.1 == m)) by {
        if at.0 == y && at.1 == m {
            reveal(last_put);
            reveal(put_on_host);
            reveal(entry_has);
            reveal(hosts_written);
            reveal(tells);
            assert(h.acts[j].at == h.acts[k].at);
        }
    }
    reveal(last_put);
    assert forall|b: Addr| ranges(gives).contains(b) implies !a.at.addrs().contains(b) by {
        lemma_newest(gives, b);
        let g = newest(gives, b)->0;
        assert(covers(gives[g], b));
        assert(put_on_host(r, t, ran, at.0, at.1) == put_on_host(r, t, ran, at.0, at.1));
    }
}

/// A memory that has every byte of a whole array holds it at its range.
proof fn lemma_holds(m: Mem, a: Laid)
    requires
        laid_whole(a),
        forall|x: Addr| #[trigger]
            covers(a, x) ==> m.bytes.contains_key(x) && m.bytes[x] == byte_at(a, x),
    ensures
        holds_at(m, a.at, a.bytes),
{
    let (r, b) = (a.at, a.bytes);
    assert(holds_at(m, r, b)) by {
        reveal(holds_at);
        assert(b.len() == r.len);
        assert forall|i: int| 0 <= i < b.len() implies #[trigger] m.bytes.contains_key(
            Addr { device: r.device(), offset: r.base() + i },
        ) by {
            assert(covers(a, Addr { device: r.device(), offset: r.base() + i }));
        }
        assert forall|i: int| 0 <= i < b.len() implies m.bytes[Addr {
            device: r.device(),
            offset: r.base() + i,
        }] == #[trigger] b[i] by {
            let x = Addr { device: r.device(), offset: r.base() + i };
            assert(covers(a, x));
            assert(byte_at(a, x) == b[i]) by {
                assert(x.offset - a.at.base == i);
            }
        }
    }
}

/// **A host's read finds in its slot the bytes that it gave**, by what is believed of slots.
proof fn lemma_read_finds(all: Written, i: int, x: DeviceId, n: int)
    requires
        all.holds(),
        story_right(all.t.table, all.t.calls, all.t.dev, all.t.story),
        reads_give_what_was_put(all.r, all.t, all.ran),
        0 <= i < all.h.acts.len(),
        is_host(all.d.devices, x),
        logged(all.r.logs, x, n, all.h.acts[i].at),
        all.ran.contains_key((x, n)),
        all.ran[(x, n)] is Read,
    ensures
        all.ran[(x, n)] matches HostWorkEntry::Read { src, bytes } ==> holds_at(
            mem_of(laid_before(all.h, i)),
            src,
            bytes,
        ),
{
    let (d, t, r, h, ran) = (all.d, all.t, all.r, all.h, all.ran);
    let (src, bytes) = match ran[(x, n)] {
        HostWorkEntry::Read { src, bytes } => (src, bytes),
        _ => arbitrary(),
    };
    let a = Laid { at: src, bytes };
    let read = InLog { log: x, n };
    assert(exists|put: InLog| #[trigger] last_put(r, t, ran, read, a, put)) by {
        reveal(reads_give_what_was_put);
    }
    let put = choose|put: InLog| #[trigger] last_put(r, t, ran, read, a, put);
    let (y, m) = (put.log, put.n);
    assert(put == InLog { log: y, n: m });
    assert(follows(t, h) && one_queue(d, r, t.dev)) by {
        reveal(hosts_written);
    }
    let j = lemma_put_there(all, x, n, a, y, m);
    assert(entry_num(r.logs[y][m]) < entry_num(r.logs[x][n])) by {
        reveal(last_put);
    }
    lemma_smaller_first(all, j, y, m, i, x, n);
    if j == i {
        lemma_one_place(all, i, x, n, y, m);
    }
    assert forall|k: int| j < k < i implies ranges(
        run_of_act(#[trigger] h.acts[k]).given(),
    ).disjoint(a.at.addrs()) by {
        lemma_between(all, (x, n), i, a, (y, m), j, k);
    }
    lemma_put_stays(t, h, a, j, i);
    lemma_holds(mem_of(laid_before(h, i)), a);
}

/// **What host call `i` did in the memory of the trace is what its note says**: it loaded and
/// stored just the bytes of its ranges, a unit found the bytes of its source, if the names are
/// honest and nothing wrote there, and a read those of its slot.
proof fn lemma_did(all: Written, i: int, x: DeviceId, n: int)
    requires
        all.holds(),
        story_right(all.t.table, all.t.calls, all.t.dev, all.t.story),
        reads_give_what_was_put(all.r, all.t, all.ran),
        device_trace_wf(all.r.trace),
        0 <= i < all.h.acts.len(),
        is_host(all.d.devices, x),
        logged(all.r.logs, x, n, all.h.acts[i].at),
        all.ran.contains_key((x, n)),
    ensures
        did_in_device_trace(all.r, all.ran, (x, n), i),
        all.h.acts[i].work == noted_effect(all.ran[(x, n)]),
{
    let (r, h, ran) = (all.r, all.h, all.ran);
    lemma_one_log(all, i, x, n, x, n);
    let at = lemma_note_of(all, i);
    lemma_one_place(all, i, x, n, at.0, at.1);
    assert(at == (x, n));
    let (w, a, o) = (ran[(x, n)], h.acts[i], r.trace.ops[i]);
    lemma_noted_gives(a, w);
    let got = lemma_host_call(all, x, n, a.at);
    assert(o == op_of(h, i)) by {
        reveal(hosts_written);
        reveal(tells);
    }
    assert(got == i && ended(a));
    let (m0, m1) = (mem_of(laid_before(h, i)), mem_of(laid_before(h, i + 1)));
    assert(a.held == laid_before(h, i)) by {
        reveal(hosts_written);
        reveal(follows);
    }
    assert(laid_before(h, i + 1) == a.held + run_of_act(a).given());
    lemma_lay_all(a.held, run_of_act(a).given());
    reveal(host_work_did);
    match w {
        HostWorkEntry::Unit { src, from, dst, after } => {
            lemma_unit_left(all, i, x, n);
            if names_honest(ran) && source_unwritten(r, w, i) {
                lemma_unit_finds(all, i, x, n);
            }
        },
        HostWorkEntry::Read { src, bytes } => {
            assert(laid_before(h, i + 1) =~= laid_before(h, i));
            lemma_read_finds(all, i, x, n);
        },
        HostWorkEntry::Saw => {},
    }
}

/// A unit left its slot's bytes.
proof fn lemma_unit_left(all: Written, i: int, x: DeviceId, n: int)
    requires
        all.holds(),
        0 <= i < all.h.acts.len(),
        ended(all.h.acts[i]),
        is_host(all.d.devices, x),
        logged(all.r.logs, x, n, all.h.acts[i].at),
        all.h.acts[i].work == noted_effect(all.ran[(x, n)]),
    ensures
        all.ran[(x, n)] matches HostWorkEntry::Unit { dst, after, .. } ==> holds_at(
            mem_of(laid_before(all.h, i + 1)),
            dst,
            after,
        ),
{
    let (h, ran) = (all.h, all.ran);
    if let HostWorkEntry::Unit { dst, after, .. } = ran[(x, n)] {
        let (a, one) = (h.acts[i], Laid { at: dst, bytes: after });
        lemma_noted_gives(a, ran[(x, n)]);
        assert(laid_before(h, i + 1) =~= a.held.push(one));
        lemma_lay(a.held, one);
        assert(after.len() == dst.len) by {
            reveal(hosts_written);
            reveal(host_logs_noted);
        }
        lemma_holds(mem_of(laid_before(h, i + 1)), one);
    }
}

/// A unit found its source's bytes, where the names are honest and no op before it stored there.
proof fn lemma_unit_finds(all: Written, i: int, x: DeviceId, n: int)
    requires
        all.holds(),
        device_trace_wf(all.r.trace),
        0 <= i < all.h.acts.len(),
        is_host(all.d.devices, x),
        logged(all.r.logs, x, n, all.h.acts[i].at),
        all.ran.contains_key((x, n)),
        names_honest(all.ran),
        source_unwritten(all.r, all.ran[(x, n)], i),
    ensures
        all.ran[(x, n)] matches HostWorkEntry::Unit { src, from, .. } ==> holds_at(
            all.r.trace.ops[i].event.m0,
            src,
            from,
        ),
{
    let (d, r, h, ran) = (all.d, all.r, all.h, all.ran);
    let w = ran[(x, n)];
    if let HostWorkEntry::Unit { src, from, .. } = w {
        assert(unit_sized(w)) by {
            reveal(names_honest);
        }
        assert(r.trace == trace_of(h) && sources_lie(d, r, ran, mem_of(h.start))) by {
            reveal(hosts_written);
            reveal(tells);
        }
        let (m, one) = (r.trace.ops[i].event.m0, Laid { at: src, bytes: from });
        assert forall|a: Addr| #[trigger] covers(one, a) implies m.bytes.contains_key(a)
            && m.bytes[a] == byte_at(one, a) by {
            assert(source_byte(w, a) == Some(byte_at(one, a)));
            assert(r.trace.mem0.bytes.contains_key(a) && r.trace.mem0.bytes[a] == byte_at(one, a))
                by {
                reveal(sources_lie);
            }
            assert forall|j: int| 0 <= j < i implies !(
            #[trigger] r.trace.ops[j].event.stores.contains(a)) by {
                reveal(source_unwritten);
            }
            lemma_unstored(r.trace, a, i);
        }
        lemma_holds(m, one);
    }
}

/// **The memory's half**: each host op of the run did on its own past what its note says, and
/// changed memory only at its stores.
///
/// What a host reads out of a slot is what was put there is believed (`reads_give_what_was_put`,
/// `record-op`); from it, and from the history, `host_memory_truthful` follows. The rest, what the
/// host's units wrote and that nothing else changed, is proved from the history alone.
pub proof fn lemma_memory_truthful(
    d: Deployment,
    t: ToldDevice,
    r: Run,
    h: History,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        hosts_written(d, t, r, h, ran),
        story_right(t.table, t.calls, t.dev, t.story),
        reads_give_what_was_put(r, t, ran),
        acts_keep_events(h),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        device_ran_logged_calls(d, r),
    ensures
        host_memory_truthful(d, r, ran),
{
    let all = Written { d, t, r, h, ran };
    let p = past_run(d, r);
    let len = r.trace.ops.len() as int;
    assert(tells(d, r, h) && follows(t, h)) by {
        reveal(hosts_written);
    }
    theorem_held(t, h);
    assert forall|x: DeviceId, e: int, i: int, n: int|
        engine_duties(d, r) && host_works_in_views(d, r, ran) && is_host(d.devices, x)
            && #[trigger] part_before(d, r, i, x, n) && entry_facts_hold_below(d, p, n)
            && unordered_ops_apart_before(d, p, n) && #[trigger] logged(
            r.logs,
            x,
            e,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((x, e)) implies host_work_did(
        ran[(x, e)],
        p.trace.ops[i],
        names_honest(ran) && source_contract_unwritten(d, r, ran[(x, e)], i) && sources_apart(ran),
    ) by {
        lemma_did_on_past(all, i, n, x, e);
    }
    if engine_duties(d, r) && entry_facts_hold_below(d, p, len) && unordered_ops_apart_before(
        d,
        p,
        len,
    ) {
        assert(host_back_to_back(d, r)) by {
            reveal(host_back_to_back);
            if len > 0 {
                assert(op_before(d, r, 0, len));
                lemma_past_at(d, r, h, 0, len);
            }
        }
    }
    reveal(host_memory_truthful);
}

/// **No upload sends a page back that a read-back left on the host**, since no plan of the
/// deployment does. So the row about such a slot asks nothing here.
pub proof fn lemma_no_page_back(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        none_sent_back(d),
    ensures
        kept_slots_truthful(d, r, ran),
{
    assert forall|x: DeviceId, n: int, e: EventRef| !#[trigger] kept_upload(d, r, x, n, e) by {
        reveal(kept_upload);
        reveal(none_sent_back);
    }
    lemma_none_sent_back(d, r, ran);
}

/// One host op kept to the bytes of its event so far, in the trace's memory.
proof fn lemma_in_event(all: Written, i: int, x: DeviceId, e: int)
    requires
        all.holds(),
        host_works_in_views(all.d, all.r, all.ran),
        device_trace_wf(all.r.trace),
        0 <= i < all.r.trace.ops.len() && all.r.trace.ops.len() == all.h.acts.len(),
        all.r.trace.ops[i] == op_of(all.h, i),
        act_named(all.d, all.r, all.h.acts[i]),
        is_host(all.d.devices, x),
        logged(all.r.logs, x, e, op_ref(all.r.trace.ops[i])),
        all.ran.contains_key((x, e)),
        all.h.acts[i].work == noted_effect(all.ran[(x, e)]),
    ensures
        event_partial_ok(
            ev_of(all.d, all.r, i),
            all.r.invocations[all.r.trace.ops[i].step as int].args,
            all.r.trace.ops[i].event,
        ),
{
    let (d, r, h, ran) = (all.d, all.r, all.h, all.ran);
    let (a, o, w) = (h.acts[i], r.trace.ops[i], ran[(x, e)]);
    lemma_noted_gives(a, w);
    let _i = lemma_host_call(all, x, e, a.at);
    assert(ev_of(d, r, i) == a.event && r.invocations[o.step as int].args == a.args) by {
        reveal(act_named);
    }
    assert(same_outside(o.event.m0, o.event.m1, o.event.stores));
    if ints_hold(a.event.int_pre, o.event.m0, a.args) {
        assert(work_in_views(w, a.event, a.args, o.event.m0)) by {
            reveal(host_works_in_views);
        }
        reveal(work_in_views);
    }
}

/// One host op, on its own past.
proof fn lemma_did_on_past(all: Written, i: int, n: int, x: DeviceId, e: int)
    requires
        all.holds(),
        story_right(all.t.table, all.t.calls, all.t.dev, all.t.story),
        reads_give_what_was_put(all.r, all.t, all.ran),
        acts_keep_events(all.h),
        held_is_memory(all.h),
        device_respects_waits(all.d, all.r),
        completion_reports_truthful(all.d, all.r),
        device_ran_logged_calls(all.d, all.r),
        engine_duties(all.d, all.r),
        host_works_in_views(all.d, all.r, all.ran),
        entry_facts_hold_below(all.d, past_run(all.d, all.r), n),
        unordered_ops_apart_before(all.d, past_run(all.d, all.r), n),
        is_host(all.d.devices, x),
        part_before(all.d, all.r, i, x, n),
        logged(all.r.logs, x, e, op_ref(all.r.trace.ops[i])),
        all.ran.contains_key((x, e)),
    ensures
        host_work_did(
            all.ran[(x, e)],
            past_run(all.d, all.r).trace.ops[i],
            names_honest(all.ran) && source_contract_unwritten(all.d, all.r, all.ran[(x, e)], i)
                && sources_apart(all.ran),
        ),
{
    let (d, t, r, h, ran) = (all.d, all.t, all.r, all.h, all.ran);
    assert(tells(d, r, h) && follows(t, h)) by {
        reveal(hosts_written);
    }
    let (a, o) = (h.acts[i], r.trace.ops[i]);
    assert(r.trace.ops.len() == h.acts.len() && o == op_of(h, i) && op_ref(o) == a.at && act_named(
        d,
        r,
        a,
    )) by {
        reveal(tells);
    }
    assert(op_before(d, r, i, n));
    lemma_past_at(d, r, h, i, n);
    lemma_did(all, i, x, e);
    lemma_in_event(all, i, x, e);
    lemma_host_work_on_past(d, r, ran, (x, e), i);
}

} // verus!
