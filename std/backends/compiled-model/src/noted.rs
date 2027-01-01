//! **The device's log and the story are one list** (`log_tells`): each op of the log is the entry
//! whose turn it is, and says what that entry received. Two of the five statements of the history
//! follow: the run stands in the order of the log (`theorem_order`), and the log notes what was
//! sent (`theorem_noted`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::calls::*;
#[cfg(verus_keep_ghost)]
use crate::history::*;
#[cfg(verus_keep_ghost)]
use crate::laid::*;
#[cfg(verus_keep_ghost)]
use crate::story::*;
#[cfg(verus_keep_ghost)]
use crate::told::*;
use vstd::prelude::*;

verus! {

/// How many ops stand before entry `n` of the log.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn ops_before(log: SubmitLog, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else if log[n - 1] is Op {
        ops_before(log, n - 1) + 1
    } else {
        ops_before(log, n - 1)
    }
}

/// The staged bytes that the log notes of an entry.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn staged_by(n: EntryNote) -> Option<Mem> {
    match n {
        EntryNote::Upload { to } => Some(mem_of(seq![to])),
        _ => None,
    }
}

/// **Each op of the log is the entry of the story whose turn it is**, with what it received and
/// staged. Nothing was replayed. An op behind the story's last entry is a call that may have run:
/// nothing is told of it, and it stands in no history.
#[verifier::opaque]
pub open spec fn log_tells(t: ToldDevice, log: SubmitLog) -> bool {
    forall|n: int|
        0 <= n < log.len() ==> match #[trigger] log[n] {
            Submission::Op { sent, staged, .. } => ops_before(log, n) < t.story.entries.len() ==> {
                let e = t.story.entries[ops_before(log, n)];
                sent == seq![e.sent] && staged == staged_by(e.note)
            },
            Submission::Replay { .. } => false,
            Submission::Saw { .. } => true,
        }
}

/// The ops of a log stand in front of what was put behind it.
proof fn lemma_ops_front(log: SubmitLog, more: SubmitLog, n: int)
    requires
        n <= log.len(),
    ensures
        ops_before(log + more, n) == ops_before(log, n),
    decreases n,
{
    if n > 0 {
        lemma_ops_front(log, more, n - 1);
        assert((log + more)[n - 1] == log[n - 1]);
    }
}

/// Further on in a log no fewer ops stand before.
proof fn lemma_ops_rise(log: SubmitLog, n: int, n2: int)
    requires
        0 <= n <= n2,
    ensures
        ops_before(log, n) <= ops_before(log, n2),
    decreases n2,
{
    if n < n2 {
        lemma_ops_rise(log, n, n2 - 1);
    }
}

/// **What a failed call may have left behind the log takes nothing from the story**, where each
/// entry of it stands in the log.
pub proof fn lemma_log_and_more(t: ToldDevice, log: SubmitLog, more: SubmitLog)
    requires
        log_tells(t, log),
        ops_before(log, log.len() as int) == t.story.entries.len(),
        forall|i: int| 0 <= i < more.len() ==> !(#[trigger] more[i] is Replay),
    ensures
        log_tells(t, log + more),
{
    reveal(log_tells);
    let all = log + more;
    lemma_ops_front(log, more, log.len() as int);
    assert forall|n: int| 0 <= n < all.len() implies match #[trigger] all[n] {
        Submission::Op { sent, staged, .. } => ops_before(all, n) < t.story.entries.len() ==> {
            let e = t.story.entries[ops_before(all, n)];
            sent == seq![e.sent] && staged == staged_by(e.note)
        },
        Submission::Replay { .. } => false,
        Submission::Saw { .. } => true,
    } by {
        if n < log.len() {
            lemma_ops_front(log, more, n);
            assert(all[n] == log[n]);
        } else {
            assert(all[n] == more[n - log.len()]);
            lemma_ops_rise(all, log.len() as int, n);
        }
    }
}

/// **The calls of the history stand in the device's log**, each at the op whose turn it is, and the
/// host's own work does not.
#[verifier::opaque]
pub open spec fn calls_in_log(t: ToldDevice, r: Run, h: History) -> bool {
    &&& r.logs.contains_key(t.dev) && log_tells(t, r.logs[t.dev])
    &&& forall|i: int|
        0 <= i < h.acts.len() && !((#[trigger] h.acts[i]).work is Host) ==> exists|n: int|
         #[trigger]
            logged(r.logs, t.dev, n, h.acts[i].at) && ops_before(r.logs[t.dev], n)
                == entries_before(h, i)
    &&& forall|i: int, n: int|
        0 <= i < h.acts.len() && (#[trigger] h.acts[i]).work is Host ==> !#[trigger] logged(
            r.logs,
            t.dev,
            n,
            h.acts[i].at,
        )
}

/// What stands in a log that tells the story under a name is an op of that name.
proof fn lemma_is_op(t: ToldDevice, r: Run, n: int, e: EventRef)
    requires
        r.logs.contains_key(t.dev),
        log_tells(t, r.logs[t.dev]),
        logged(r.logs, t.dev, n, e),
    ensures
        r.logs[t.dev][n] is Op,
        r.logs[t.dev][n]->Op_at == e,
{
    reveal(log_tells);
    reveal(entry_has);
    match r.logs[t.dev][n] {
        Submission::Op { .. } => {},
        Submission::Replay { .. } => {},
        Submission::Saw { .. } => {},
    }
}

/// More of the log, no fewer ops; and past an op, one more.
pub proof fn lemma_ops_grow(log: SubmitLog, n: int, n2: int)
    requires
        0 <= n < n2 <= log.len(),
        log[n] is Op,
    ensures
        0 <= ops_before(log, n) < ops_before(log, n2),
    decreases n2,
{
    lemma_ops_count(log, n);
    if n2 > n + 1 {
        lemma_ops_grow(log, n, n2 - 1);
    }
}

/// A count is no negative number.
pub proof fn lemma_ops_count(log: SubmitLog, n: int)
    ensures
        0 <= ops_before(log, n),
    decreases n,
{
    if n > 0 {
        lemma_ops_count(log, n - 1);
    }
}

/// Before call `j`, whose turn is `k2`, stands one for each earlier turn.
proof fn lemma_turn(h: History, j: int, k: int) -> (i: int)
    requires
        0 <= j <= h.acts.len(),
        0 <= k < entries_before(h, j),
    ensures
        0 <= i < j,
        !(h.acts[i].work is Host),
        entries_before(h, i) == k,
    decreases j,
{
    if !(h.acts[j - 1].work is Host) && entries_before(h, j - 1) == k {
        j - 1
    } else {
        lemma_turn(h, j - 1, k)
    }
}

/// Call `i` stands at the one op of the log that has its name.
proof fn lemma_at(t: ToldDevice, r: Run, h: History, i: int, n: int)
    requires
        calls_in_log(t, r, h),
        submissions_at_most_once(r),
        0 <= i < h.acts.len(),
        logged(r.logs, t.dev, n, h.acts[i].at),
    ensures
        !(h.acts[i].work is Host),
        ops_before(r.logs[t.dev], n) == entries_before(h, i),
        r.logs[t.dev][n] is Op,
{
    reveal(calls_in_log);
    reveal(submissions_at_most_once);
    lemma_is_op(t, r, n, h.acts[i].at);
}

/// **The run stands in the order of the log** (`queue_in_order`): of a call that stands in the
/// history, every earlier op of the log stands before it, and has ended.
pub proof fn theorem_order(t: ToldDevice, r: Run, h: History)
    requires
        follows(t, h),
        calls_in_log(t, r, h),
        submissions_at_most_once(r),
    ensures
        queue_in_order(r, h, t.dev),
{
    reveal(queue_in_order);
    let log = r.logs[t.dev];
    assert forall|j: int, n: int, n2: int, e: EventRef|
        0 <= j < h.acts.len() && n < n2 && #[trigger] logged(r.logs, t.dev, n, e)
            && #[trigger] logged(r.logs, t.dev, n2, h.acts[j].at) implies exists|i: int|
        0 <= i < j && #[trigger] h.acts[i].at == e && ended(h.acts[i]) by {
        lemma_at(t, r, h, j, n2);
        assert(log_tells(t, log) && r.logs.contains_key(t.dev)) by {
            reveal(calls_in_log);
        }
        lemma_is_op(t, r, n, e);
        lemma_ops_grow(log, n, n2);
        let i = lemma_turn(h, j, ops_before(log, n));
        reveal(calls_in_log);
        let m = choose|m: int| #[trigger]
            logged(r.logs, t.dev, m, h.acts[i].at) && ops_before(log, m) == entries_before(h, i);
        lemma_at(t, r, h, i, m);
        lemma_is_op(t, r, m, h.acts[i].at);
        if m < n {
            lemma_ops_grow(log, m, n);
        } else if n < m {
            lemma_ops_grow(log, n, m);
        }
        assert(h.acts[i].at == e);
        reveal(follows);
        let _ = h.acts[j];
    }
}

/// **The log notes what was sent** (`log_notes_calls`): each call of the device received what its
/// entry of the log says, with its staged bytes.
pub proof fn theorem_noted(d: Deployment, t: ToldDevice, r: Run, h: History)
    requires
        follows(t, h),
        calls_in_log(t, r, h),
        tells(d, r, h),
        !is_host(d.devices, t.dev),
    ensures
        log_notes_calls(d, r, h, t.dev),
{
    reveal(log_notes_calls);
    assert forall|i: int|
        0 <= i < h.acts.len() && parts(d, r, (#[trigger] h.acts[i]).at).contains(
            t.dev,
        ) implies exists|n: int| #[trigger]
        logged(r.logs, t.dev, n, h.acts[i].at) && entry_ran(d, r, t.dev, n, op_of(h, i)) by {
        let a = h.acts[i];
        assert(act_named(d, r, a)) by {
            reveal(tells);
        }
        reveal(act_named);
        let ls = a.event.launches;
        assert(ls[0].device == t.dev && !(a.work is Host));
        reveal(calls_in_log);
        let log = r.logs[t.dev];
        let n = choose|n: int| #[trigger]
            logged(r.logs, t.dev, n, a.at) && ops_before(log, n) == entries_before(h, i);
        lemma_one_launch(ls, t.dev);
        lemma_is_op(t, r, n, a.at);
        reveal(log_tells);
        reveal(follows);
        reveal(is_entry);
        let e = t.story.entries[entries_before(h, i)];
        let o = op_of(h, i);
        assert(op_ref(o) == a.at);
        assert(o.staged == staged_by(e.note));
        assert(log[n] is Op);
        reveal(entry_ran);
        reveal(calls_received);
        assert(o.sent[0] == e.sent && o.sent.contains_key(0));
        assert(entry_ran(d, r, t.dev, n, o));
    }
}

/// The launches of an event of one launch on its own device: that one.
proof fn lemma_one_launch(ls: Seq<Launch>, dev: DeviceId)
    requires
        ls.len() == 1,
        ls[0].device == dev,
    ensures
        launches_on(ls, dev) == seq![0int],
{
    let all = Seq::new(ls.len(), |i: int| i);
    assert(all =~= Seq::<int>::empty().push(0));
    reveal_with_fuel(Seq::filter, 2);
    assert(all.drop_last() =~= Seq::<int>::empty());
    assert(launches_on(ls, dev) =~= seq![0int]);
}

} // verus!
