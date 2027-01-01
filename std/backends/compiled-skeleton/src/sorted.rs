//! **The entries of all logs in one list, by their numbers** (`lemma_all_listed`): each entry of a
//! host's log, and each of the device's log that a history may have. A number grows along each log
//! (`tokens_ok`), so the list has each log's own order.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::{
    history::one_queue,
    noted::{lemma_ops_count, lemma_ops_grow, ops_before},
    story::entry_over,
    told::ToldDevice,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{plan_verifier::*, run::*};
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

verus! {

/// An entry of a log, by its place.
pub ghost struct LogPlace {
    /// The device whose log it is.
    pub log: DeviceId,
    /// Which entry.
    pub n: int,
}

/// The entry at place `p`.
// verus-lint: allow(no-new-open-spec): a name for a place in the logs
pub open spec fn entry_at(r: Run, p: LogPlace) -> Submission {
    r.logs[p.log][p.n]
}

/// Which entry of the story the op at place `p` of the device's log is.
// verus-lint: allow(no-new-open-spec): a name for a count
pub open spec fn turn(t: ToldDevice, r: Run, p: LogPlace) -> int {
    ops_before(r.logs[t.dev], p.n)
}

/// All entries of the story before entry `k` are over.
#[verifier::opaque]
pub open spec fn over_before(t: ToldDevice, k: int) -> bool {
    forall|j: int| 0 <= j < k ==> entry_over(t.calls, #[trigger] t.story.entries[j].note)
}

/// **The entry at place `p` stands in the history**: it is an op, and if it is the device's, the
/// story tells of it and all before it are over.
#[verifier::opaque]
pub open spec fn stands(t: ToldDevice, r: Run, p: LogPlace) -> bool {
    &&& r.logs.contains_key(p.log) && 0 <= p.n < r.logs[p.log].len() && entry_at(r, p) is Op
    &&& p.log == t.dev ==> turn(t, r, p) < t.story.entries.len() && over_before(t, turn(t, r, p))
}

/// The list has each place once, by rising numbers.
#[verifier::opaque]
pub open spec fn in_order(r: Run, ps: Seq<LogPlace>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < ps.len() ==> entry_num(entry_at(r, #[trigger] ps[i])) <= entry_num(
            entry_at(r, #[trigger] ps[j]),
        ) && ps[i] != ps[j]
}

/// What a list has once one more is put behind it.
proof fn lemma_behind(ps: Seq<LogPlace>, p: LogPlace)
    ensures
        forall|q: LogPlace| #[trigger] ps.push(p).contains(q) <==> ps.contains(q) || q == p,
{
    let out = ps.push(p);
    assert forall|q: LogPlace| #[trigger] out.contains(q) <==> ps.contains(q) || q == p by {
        if out.contains(q) {
            let i = choose|i: int| 0 <= i < out.len() && out[i] == q;
            if i < ps.len() {
                assert(ps[i] == q);
            }
        }
        if ps.contains(q) {
            let i = choose|i: int| 0 <= i < ps.len() && ps[i] == q;
            assert(out[i] == q);
        }
        assert(out[ps.len() as int] == p);
    }
}

/// One more place, put where its number belongs.
proof fn lemma_insert(r: Run, ps: Seq<LogPlace>, p: LogPlace) -> (out: Seq<LogPlace>)
    requires
        in_order(r, ps),
        !ps.contains(p),
    ensures
        in_order(r, out),
        forall|q: LogPlace| #[trigger] out.contains(q) <==> ps.contains(q) || q == p,
    decreases ps.len(),
{
    if ps.len() == 0 || entry_num(entry_at(r, ps.last())) <= entry_num(entry_at(r, p)) {
        let out = ps.push(p);
        lemma_behind(ps, p);
        assert(in_order(r, out)) by {
            reveal(in_order);
            assert forall|i: int, j: int| 0 <= i < j < out.len() implies entry_num(
                entry_at(r, #[trigger] out[i]),
            ) <= entry_num(entry_at(r, #[trigger] out[j])) && out[i] != out[j] by {
                assert(out[i] == ps[i] && ps.contains(ps[i]));
                if j < ps.len() {
                    assert(out[j] == ps[j]);
                } else if i < ps.len() - 1 {
                    assert(entry_num(entry_at(r, ps[i])) <= entry_num(
                        entry_at(r, ps[ps.len() - 1]),
                    ));
                }
            }
        }
        out
    } else {
        let (front, last) = (ps.drop_last(), ps.last());
        assert(front.push(last) =~= ps);
        lemma_behind(front, last);
        assert(in_order(r, front)) by {
            reveal(in_order);
            assert forall|i: int, j: int| 0 <= i < j < front.len() implies entry_num(
                entry_at(r, #[trigger] front[i]),
            ) <= entry_num(entry_at(r, #[trigger] front[j])) && front[i] != front[j] by {
                assert(front[i] == ps[i] && front[j] == ps[j]);
            }
        }
        let mid = lemma_insert(r, front, p);
        let out = mid.push(last);
        lemma_behind(mid, last);
        assert(in_order(r, out)) by {
            reveal(in_order);
            assert forall|i: int, j: int| 0 <= i < j < out.len() implies entry_num(
                entry_at(r, #[trigger] out[i]),
            ) <= entry_num(entry_at(r, #[trigger] out[j])) && out[i] != out[j] by {
                assert(out[i] == mid[i] && mid.contains(mid[i]));
                if j < mid.len() {
                    assert(out[j] == mid[j]);
                } else if mid[i] != p {
                    let k = choose|k: int| 0 <= k < front.len() && front[k] == mid[i];
                    assert(ps[k] == mid[i] && ps[ps.len() - 1] == last);
                } else {
                    assert(ps.contains(last));
                }
            }
        }
        out
    }
}

/// The first `n` entries of the log of `x` join a list that has none of it.
proof fn lemma_log_listed(t: ToldDevice, r: Run, ps: Seq<LogPlace>, x: DeviceId, n: int) -> (out:
    Seq<LogPlace>)
    requires
        in_order(r, ps),
        forall|q: LogPlace| #[trigger] ps.contains(q) ==> q.log != x,
        0 <= n,
    ensures
        in_order(r, out),
        forall|q: LogPlace| #[trigger]
            out.contains(q) <==> ps.contains(q) || (q.log == x && q.n < n && stands(t, r, q)),
    decreases n,
{
    if n == 0 {
        reveal(stands);
        ps
    } else {
        let mid = lemma_log_listed(t, r, ps, x, n - 1);
        let p = LogPlace { log: x, n: n - 1 };
        let out = if stands(t, r, p) {
            lemma_insert(r, mid, p)
        } else {
            mid
        };
        assert forall|q: LogPlace| #[trigger]
            out.contains(q) <==> ps.contains(q) || (q.log == x && q.n < n && stands(t, r, q)) by {
            assert(q == p <==> q.log == x && q.n == n - 1);
            assert(mid.contains(q) <==> ps.contains(q) || (q.log == x && q.n < n - 1 && stands(
                t,
                r,
                q,
            )));
        }
        out
    }
}

/// The logs of the device and of the first `k` devices of the table.
proof fn lemma_logs_listed(t: ToldDevice, r: Run, k: nat) -> (out: Seq<LogPlace>)
    requires
        r.logs.contains_key(t.dev),
    ensures
        in_order(r, out),
        forall|q: LogPlace| #[trigger]
            out.contains(q) <==> stands(t, r, q) && (q.log == t.dev || q.log.0 < k),
    decreases k,
{
    if k == 0 {
        let none = Seq::<LogPlace>::empty();
        assert(in_order(r, none)) by {
            reveal(in_order);
        }
        let out = lemma_log_listed(t, r, none, t.dev, r.logs[t.dev].len() as int);
        reveal(stands);
        out
    } else {
        let mid = lemma_logs_listed(t, r, (k - 1) as nat);
        let x = DeviceId((k - 1) as nat);
        assert forall|q: LogPlace| (#[trigger] q.log).0 == k - 1 implies q.log == x by {}
        let out = if x == t.dev || !r.logs.contains_key(x) {
            mid
        } else {
            lemma_log_listed(t, r, mid, x, r.logs[x].len() as int)
        };
        assert forall|q: LogPlace| #[trigger]
            out.contains(q) <==> stands(t, r, q) && (q.log == t.dev || q.log.0 < k) by {
            assert(mid.contains(q) <==> stands(t, r, q) && (q.log == t.dev || q.log.0 < k - 1));
            assert(q.log.0 == k - 1 ==> q.log == x);
            if stands(t, r, q) && q.log == x {
                reveal(stands);
            }
        }
        out
    }
}

/// **All entries that stand in the history, in one list by their numbers.**
pub proof fn lemma_all_listed(d: Deployment, t: ToldDevice, r: Run) -> (ps: Seq<LogPlace>)
    requires
        r.logs.contains_key(t.dev),
        one_queue(d, r, t.dev),
    ensures
        in_order(r, ps),
        forall|q: LogPlace| #[trigger] ps.contains(q) <==> stands(t, r, q),
{
    let ps = lemma_logs_listed(t, r, d.devices.len());
    assert forall|q: LogPlace| #[trigger] ps.contains(q) <==> stands(t, r, q) by {
        if stands(t, r, q) {
            assert(r.logs.contains_key(q.log)) by {
                reveal(stands);
            }
            reveal(one_queue);
            assert(q.log == t.dev || is_host(d.devices, q.log));
        }
    }
    ps
}

/// Two entries of one log: the later has the larger number.
pub proof fn lemma_number_rises(r: Run, x: DeviceId, n: int, n2: int)
    requires
        tokens_ok(r),
        r.logs.contains_key(x),
        0 <= n < n2 < r.logs[x].len(),
    ensures
        entry_num(r.logs[x][n]) < entry_num(r.logs[x][n2]),
{
    reveal(tokens_ok);
}

/// Two ops of the device with one turn are one.
pub proof fn lemma_one_turn(t: ToldDevice, r: Run, p: LogPlace, q: LogPlace)
    requires
        stands(t, r, p) && stands(t, r, q),
        p.log == t.dev && q.log == t.dev,
        turn(t, r, p) == turn(t, r, q),
    ensures
        p == q,
{
    reveal(stands);
    let log = r.logs[t.dev];
    if p.n < q.n {
        lemma_ops_grow(log, p.n, q.n);
    } else if q.n < p.n {
        lemma_ops_grow(log, q.n, p.n);
    }
}

/// Before op `n` of a log stands one op for each smaller turn.
proof fn lemma_op_of_turn(log: SubmitLog, n: int, k: int) -> (m: int)
    requires
        0 <= n <= log.len(),
        0 <= k < ops_before(log, n),
    ensures
        0 <= m < n && log[m] is Op && ops_before(log, m) == k,
    decreases n,
{
    lemma_ops_count(log, n - 1);
    if log[n - 1] is Op && ops_before(log, n - 1) == k {
        n - 1
    } else {
        lemma_op_of_turn(log, n - 1, k)
    }
}

/// Before an entry of the device that stands in the history stands one for each smaller turn, with
/// a smaller number.
pub proof fn lemma_earlier_turn(t: ToldDevice, r: Run, p: LogPlace, k: int) -> (q: LogPlace)
    requires
        tokens_ok(r),
        stands(t, r, p),
        p.log == t.dev,
        0 <= k < turn(t, r, p),
    ensures
        stands(t, r, q) && q.log == t.dev && turn(t, r, q) == k,
        entry_num(entry_at(r, q)) < entry_num(entry_at(r, p)),
{
    reveal(stands);
    let m = lemma_op_of_turn(r.logs[t.dev], p.n, k);
    let q = LogPlace { log: t.dev, n: m };
    assert(over_before(t, k)) by {
        reveal(over_before);
    }
    lemma_number_rises(r, t.dev, m, p.n);
    q
}

} // verus!
