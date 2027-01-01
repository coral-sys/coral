//! **Where a record stands in a GPU's log** (`record_pos`): a position with entries of earlier
//! records (and its own) before it and of later records (and its own) from it on. Each log lists
//! occurrences in order (`logs_ordered`) and an entry holds occurrences of one record
//! (`submitted_launches_ok`), so every record has one in each log (`lemma_record_pos`); an `Op`
//! entry of the record is one (`runs::lemma_op_stands` in the session crate).
//!
//! These rest on the submission rules alone, not on a finished record's memory: the producers of
//! a staged table's channel and the landings at a record's events both use them.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::lemma_submission_prefix_rules;
use vstd::prelude::*;

verus! {

/// **Log position `n` of GPU `g` is where record `k` stands**: an entry before `n` holds
/// occurrences of records up to `k`, and one from `n` on holds occurrences of records from `k` on.
#[verifier::opaque]
pub open spec fn record_pos(r: Run, g: DeviceId, n: int, k: nat) -> bool {
    &&& r.logs.contains_key(g) && 0 <= n <= r.logs[g].len()
    &&& forall|t: int, f: EventRef|
        0 <= t < n && #[trigger] entry_has(r.logs[g][t], f) ==> f.step <= k
    &&& forall|t: int, f: EventRef|
        n <= t < r.logs[g].len() && #[trigger] entry_has(r.logs[g][t], f) ==> f.step >= k
}

/// **An entry holds occurrences of one record**: an `Op` holds one, a replay lists occurrences of
/// one invocation (`submitted_launches_ok`), and a `Saw` holds none.
pub proof fn lemma_entry_one_record(
    d: Deployment,
    r: Run,
    g: DeviceId,
    t: int,
    f1: EventRef,
    f2: EventRef,
)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, g, t, f1),
        entry_has(r.logs[g][t], f2),
    ensures
        f1.step == f2.step,
{
    reveal(entry_has);
    let s = r.logs[g][t];
    assert(s == r.logs[g][t]);
    if s is Replay {
        let at = s->Replay_launches;
        let j1 = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == f1;
        let j2 = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == f2;
        assert(at[j1].0.step == at[0].0.step && at[j2].0.step == at[0].0.step);
    }
}

/// The first `l` entries of `g`'s log: those before `n` hold records before `k`, the rest records
/// from `k` on.
spec fn record_pos_upto(r: Run, g: DeviceId, n: int, l: int, k: nat) -> bool {
    &&& 0 <= n <= l
    &&& forall|t: int, f: EventRef|
        0 <= t < n && #[trigger] entry_has(r.logs[g][t], f) ==> f.step < k
    &&& forall|t: int, f: EventRef|
        n <= t < l && #[trigger] entry_has(r.logs[g][t], f) ==> f.step >= k
}

proof fn lemma_record_pos_upto(d: Deployment, r: Run, g: DeviceId, l: int, k: nat) -> (n: int)
    requires
        submitted_launches_ok(d, r),
        logs_ordered(r),
        r.logs.contains_key(g) && 0 <= l <= r.logs[g].len(),
    ensures
        record_pos_upto(r, g, n, l, k),
    decreases l,
{
    if l == 0 {
        0
    } else {
        let n0 = lemma_record_pos_upto(d, r, g, l - 1, k);
        let s = r.logs[g][l - 1];
        if exists|f: EventRef| #[trigger] entry_has(s, f) && f.step < k {
            let f = choose|f: EventRef| #[trigger] entry_has(s, f) && f.step < k;
            assert(logged(r.logs, g, l - 1, f));
            assert forall|t: int, f1: EventRef|
                0 <= t < l && #[trigger] entry_has(r.logs[g][t], f1) implies f1.step < k by {
                if t < l - 1 {
                    assert(logged(r.logs, g, t, f1));
                    assert(ref_lt(f1, f)) by {
                        reveal(logs_ordered);
                    }
                } else {
                    lemma_entry_one_record(d, r, g, l - 1, f, f1);
                }
            }
            l
        } else {
            n0
        }
    }
}

/// **Every record has a place in each log**, before which only earlier records' entries stand.
pub proof fn lemma_record_pos(d: Deployment, r: Run, g: DeviceId, k: nat) -> (n: int)
    requires
        submission_prefix_rules(d, r),
        r.logs.contains_key(g),
    ensures
        record_pos(r, g, n, k),
        forall|t: int, f: EventRef|
            0 <= t < n && #[trigger] entry_has(r.logs[g][t], f) ==> f.step < k,
{
    lemma_submission_prefix_rules(d, r);
    let n = lemma_record_pos_upto(d, r, g, r.logs[g].len() as int, k);
    reveal(record_pos);
    n
}

} // verus!
