//! `tokens_inv` from its clauses, for a proof outside this file. It is for one use alone: the check
//! that a session's open premises do not contradict each other. A session's proof uses the lemmas
//! of the calls instead.
use super::*;

verus! {

/// **What the logs and the session of `r` keep**, from the clauses of `tokens_inv` and of
/// `entries_hold` in it.
pub proof fn lemma_tokens_inv_intro(r: Run)
    requires
        tokens_ok(r),
        waits_name_earlier(r),
        waits_backed(r),
        forall|x: DeviceId, n: int|
            r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && !((
            #[trigger] r.logs[x][n]) is Saw) ==> exists|f: EventRef| entry_has(r.logs[x][n], f),
        forall|x: DeviceId, n: int, t: Know|
            r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && (#[trigger] r.logs[x][n]) is Saw
                && #[trigger] entry_known(r.logs[x][n]).contains(t) ==> (match t {
                Know::Submitted(_, _, _, y) => y == x,
                Know::Done(_, _, _, y) => y == x,
            }) && exists|m: int|
                m < n && #[trigger] logged(r.logs, x, m, tok_ref(t)) && entry_num(r.logs[x][m])
                    == coral_runtime_submission::tokens::token_num(t),
    ensures
        tokens_inv(r.logs, r.sid),
{
    let r0 = log_run(r.logs, r.sid);
    reveal(tokens_inv);
    assert forall|x: DeviceId, n: int, t: Know| #[trigger]
        knew(r0, x, n, t) <==> knew(r, x, n, t) by {}
    assert(tokens_ok(r0)) by {
        reveal(tokens_ok);
    }
    assert(waits_name_earlier(r0)) by {
        reveal(waits_name_earlier);
    }
    assert(waits_backed(r0)) by {
        reveal(waits_backed);
        assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId|
            r0.logs.contains_key(x) && 0 <= n < r0.logs[x].len() && #[trigger] entry_waits(
                r0.logs[x][n],
            ).contains(Wait::Device(e, y)) implies exists|num: nat| #[trigger]
            knew(r0, x, n, Know::Submitted(r0.sid, num, e, y)) by {
            let num = choose|num: nat| #[trigger] knew(r, x, n, Know::Submitted(r.sid, num, e, y));
            assert(knew(r0, x, n, Know::Submitted(r0.sid, num, e, y)));
        }
        assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId|
            r0.logs.contains_key(x) && 0 <= n < r0.logs[x].len() && #[trigger] entry_waits(
                r0.logs[x][n],
            ).contains(Wait::HostObserved(e, y)) implies exists|num: nat| #[trigger]
            knew(r0, x, n, Know::Done(r0.sid, num, e, y)) by {
            let num = choose|num: nat| #[trigger] knew(r, x, n, Know::Done(r.sid, num, e, y));
            assert(knew(r0, x, n, Know::Done(r0.sid, num, e, y)));
        }
    }
    assert(entries_hold(r.logs)) by {
        reveal(entries_hold);
        assert forall|x: DeviceId, n: int, t: Know|
            r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && (#[trigger] r.logs[x][n]) is Saw
                && #[trigger] entry_known(r.logs[x][n]).contains(t) implies tok_dev(t) == x
            && exists|m: int| 0 <= m < n && #[trigger] tok_of(r.logs, t, m) by {
            let m = choose|m: int|
                m < n && #[trigger] logged(r.logs, x, m, tok_ref(t)) && entry_num(r.logs[x][m])
                    == coral_runtime_submission::tokens::token_num(t);
            assert(tok_of(r.logs, t, m));
        }
    }
}

} // verus!
