//! The cut's logs against `r`'s. Each device's cut log is a prefix of its log, so an entry keeps
//! its number. Every part of an invocation in `0..=k` that `r` logged lies in that prefix
//! (`logs_ordered` lists a log's occurrences in increasing order, and a replay or a `Saw` is about
//! one invocation), so the waits into a kept part, the run fences into a kept occurrence, and the
//! tokens about invocations `0..=k` are the same in the cut as in `r`.
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The length of `dev`'s cut log.
pub open spec fn lead(r: Run, k: nat, dev: DeviceId) -> nat {
    kept_lead(r.logs[dev], k, r.logs[dev].len())
}

// ---------------------------------------------------------------- One entry
/// An entry with its later waits and tokens dropped holds the same parts, stream, edges, `Saw`
/// occurrences and number, and those of its waits and tokens that are about invocations `0..=k`.
pub proof fn lemma_entry_upto(s: Submission, k: nat)
    ensures
        forall|e: EventRef| #[trigger] entry_has(entry_through(s, k), e) == entry_has(s, e),
        entry_stream(entry_through(s, k)) == entry_stream(s),
        entry_waits(entry_through(s, k)) == waits_through(entry_waits(s), k),
        entry_edges(entry_through(s, k)) == entry_edges(s),
        entry_saw(entry_through(s, k)) == entry_saw(s),
        entry_num(entry_through(s, k)) == entry_num(s),
        entry_known(entry_through(s, k)) == tokens_through(entry_known(s), k),
{
    reveal(entry_through);
    assert forall|e: EventRef| #[trigger] entry_has(entry_through(s, k), e) == entry_has(s, e) by {
        reveal(entry_has);
        match s {
            Submission::Op { .. } => {},
            Submission::Replay { launches, .. } => {
                if let Submission::Replay { launches: l2, .. } = entry_through(s, k) {
                    assert(l2 == launches);
                }
            },
            Submission::Saw { .. } => {},
        }
    }
}

/// What an entry holds: an `Op` its occurrence, a replay each listed occurrence, a `Saw` nothing.
proof fn lemma_entry_holds(s: Submission, e: EventRef)
    ensures
        entry_has(s, e) <==> match s {
            Submission::Op { at, .. } => at == e,
            Submission::Replay { launches, .. } => exists|j: int|
                0 <= j < launches.len() && (#[trigger] launches[j]).0 == e,
            Submission::Saw { .. } => false,
        },
{
    reveal(entry_has);
}

/// An occurrence a kept entry holds is of an invocation in `0..=k`.
proof fn lemma_kept_entry_step(s: Submission, k: nat, e: EventRef)
    requires
        entry_kept(s, k),
        entry_has(s, e),
    ensures
        e.step <= k,
{
    reveal(entry_kept);
    reveal(entry_has);
    if let Submission::Replay { launches, .. } = s {
        let j = choose|j: int| 0 <= j < launches.len() && (#[trigger] launches[j]).0 == e;
    }
}

// ---------------------------------------------------------------- Logged parts
/// **A part is in the cut log exactly when `r` logged it within the cut prefix**; it is then of an
/// invocation in `0..=k`.
pub proof fn lemma_cut_logged(r: Run, k: nat, dev: DeviceId, n: int, e: EventRef)
    ensures
        logged(cut_logs(r, k), dev, n, e) <==> (logged(r.logs, dev, n, e) && n < lead(r, k, dev)),
        logged(cut_logs(r, k), dev, n, e) ==> e.step <= k,
{
    lemma_cut_logs(r, k, dev);
    if r.logs.contains_key(dev) && 0 <= n < lead(r, k, dev) {
        assert(cut_logs(r, k)[dev][n] == entry_through(r.logs[dev][n], k));
        lemma_entry_upto(r.logs[dev][n], k);
        if entry_has(r.logs[dev][n], e) {
            lemma_kept_entry_step(r.logs[dev][n], k, e);
        }
    }
}

/// The two rules `lemma_logged_kept` reads: logs list occurrences in order, and a replay is about
/// one invocation.
proof fn lemma_order_rules(d: Deployment, r: Run)
    requires
        submission_prefix_rules(d, r),
    ensures
        logs_ordered(r),
        submitted_launches_ok(d, r),
{
    reveal(submission_prefix_rules);
}

/// Two parts in one log, the first earlier: its occurrence is earlier.
proof fn lemma_logged_order(r: Run, dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef)
    requires
        logs_ordered(r),
        n1 < n2,
        logged(r.logs, dev, n1, e1),
        logged(r.logs, dev, n2, e2),
    ensures
        ref_lt(e1, e2),
{
    reveal(logs_ordered);
}

/// A `Saw` before a part in one log: the seen occurrence is earlier.
proof fn lemma_saw_order(r: Run, dev: DeviceId, n: int, n2: int, e: EventRef, e2: EventRef)
    requires
        logs_ordered(r),
        r.logs.contains_key(dev),
        0 <= n < n2,
        entry_saw(r.logs[dev][n]).contains(e),
        logged(r.logs, dev, n2, e2),
    ensures
        ref_lt(e, e2),
{
    reveal(logs_ordered);
}

/// A replay's occurrences are of one invocation.
proof fn lemma_replay_one_invocation(d: Deployment, r: Run, dev: DeviceId, n: int, j: int)
    requires
        submitted_launches_ok(d, r),
        r.logs.contains_key(dev),
        0 <= n < r.logs[dev].len(),
        r.logs[dev][n] is Replay,
        0 <= j < r.logs[dev][n]->Replay_launches.len(),
    ensures
        r.logs[dev][n]->Replay_launches[j].0.step == r.logs[dev][n]->Replay_launches[0].0.step,
{
    assert(r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len());
    let s = r.logs[dev][n];
}

/// **Every part of an invocation in `0..=k` that `r` logged lies in the cut prefix**: an entry
/// about a later invocation that came first would hold a later occurrence before it
/// (`logs_ordered`), and an entry holding both is ruled out (a replay is about one invocation; an
/// `Op` holds one occurrence; a `Saw` holds no part).
pub proof fn lemma_logged_kept(d: Deployment, r: Run, k: nat, dev: DeviceId, n: int, e: EventRef)
    requires
        submission_prefix_rules(d, r),
        logged(r.logs, dev, n, e),
        e.step <= k,
    ensures
        n < lead(r, k, dev),
{
    // Only the order for all three cases: what a replay holds is read where a replay holds both.
    assert(logs_ordered(r)) by {
        lemma_order_rules(d, r);
    }
    reveal(entry_kept);
    lemma_kept_lead(r.logs[dev], k, r.logs[dev].len());
    let p = lead(r, k, dev) as int;
    if p <= n {
        let s = r.logs[dev][p];
        lemma_entry_holds(s, e);
        match s {
            Submission::Op { at, .. } => {
                lemma_entry_holds(s, at);
                if p < n {
                    lemma_logged_order(r, dev, p, n, at, e);
                }
            },
            Submission::Replay { launches, .. } => {
                let j = choose|j: int|
                    0 <= j < launches.len() && !((#[trigger] launches[j]).0.step <= k);
                lemma_entry_holds(s, launches[j].0);
                if p < n {
                    lemma_logged_order(r, dev, p, n, launches[j].0, e);
                } else {
                    let j2 = choose|j2: int|
                        0 <= j2 < launches.len() && (#[trigger] launches[j2]).0 == e;
                    assert(launches[j].0.step == launches[j2].0.step) by {
                        lemma_order_rules(d, r);
                        lemma_replay_one_invocation(d, r, dev, p, j);
                        lemma_replay_one_invocation(d, r, dev, p, j2);
                    }
                }
            },
            Submission::Saw { refs, .. } => {
                let e2 = choose|e2: EventRef| #[trigger] refs.contains(e2) && !(e2.step <= k);
                lemma_saw_order(r, dev, p, n, e2, e);
            },
        }
    }
}

// ---------------------------------------------------------------- Waits
/// A stream wait into a kept part is the same in the cut and in `r`.
pub proof fn lemma_cut_stream_wait(d: Deployment, r: Run, k: nat, a: Part, b: Part)
    requires
        submission_prefix_rules(d, r),
    ensures
        stream_wait(cut_logs(r, k), a, b) ==> stream_wait(r.logs, a, b) && b.0.step <= k,
        stream_wait(r.logs, a, b) && b.0.step <= k ==> stream_wait(cut_logs(r, k), a, b),
{
    reveal(stream_wait);
    let c = cut_logs(r, k);
    lemma_cut_logs(r, k, a.1);
    if stream_wait(c, a, b) {
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(c, a.1, n1, a.0) && #[trigger] logged(c, b.1, n2, b.0)
                && entry_stream(c[a.1][n1]) == entry_stream(c[a.1][n2]);
        lemma_cut_logged(r, k, a.1, n1, a.0);
        lemma_cut_logged(r, k, b.1, n2, b.0);
        lemma_entry_upto(r.logs[a.1][n1], k);
        lemma_entry_upto(r.logs[a.1][n2], k);
        assert(logged(r.logs, a.1, n1, a.0) && logged(r.logs, b.1, n2, b.0));
    }
    if stream_wait(r.logs, a, b) && b.0.step <= k {
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(r.logs, a.1, n1, a.0) && #[trigger] logged(
                r.logs,
                b.1,
                n2,
                b.0,
            ) && entry_stream(r.logs[a.1][n1]) == entry_stream(r.logs[a.1][n2]);
        lemma_logged_kept(d, r, k, b.1, n2, b.0);
        lemma_cut_logged(r, k, a.1, n1, a.0);
        lemma_cut_logged(r, k, b.1, n2, b.0);
        lemma_entry_upto(r.logs[a.1][n1], k);
        lemma_entry_upto(r.logs[a.1][n2], k);
        assert(logged(c, a.1, n1, a.0) && logged(c, b.1, n2, b.0));
    }
}

/// A captured wait into a kept part is the same in the cut and in `r`.
pub proof fn lemma_cut_captured_wait(d: Deployment, r: Run, k: nat, a: Part, b: Part)
    requires
        submission_prefix_rules(d, r),
    ensures
        captured_wait(cut_logs(r, k), a, b) ==> captured_wait(r.logs, a, b) && b.0.step <= k,
        captured_wait(r.logs, a, b) && b.0.step <= k ==> captured_wait(cut_logs(r, k), a, b),
{
    reveal(captured_wait);
    let c = cut_logs(r, k);
    lemma_cut_logs(r, k, a.1);
    if captured_wait(c, a, b) {
        let n = choose|n: int| #[trigger]
            logged(c, a.1, n, a.0) && logged(c, a.1, n, b.0) && entry_edges(c[a.1][n]).contains(
                (a.0, b.0),
            );
        lemma_cut_logged(r, k, a.1, n, a.0);
        lemma_cut_logged(r, k, a.1, n, b.0);
        lemma_entry_upto(r.logs[a.1][n], k);
        assert(logged(r.logs, a.1, n, a.0));
    }
    if captured_wait(r.logs, a, b) && b.0.step <= k {
        let n = choose|n: int| #[trigger]
            logged(r.logs, a.1, n, a.0) && logged(r.logs, a.1, n, b.0) && entry_edges(
                r.logs[a.1][n],
            ).contains((a.0, b.0));
        lemma_logged_kept(d, r, k, a.1, n, b.0);
        lemma_cut_logged(r, k, a.1, n, a.0);
        lemma_cut_logged(r, k, a.1, n, b.0);
        lemma_entry_upto(r.logs[a.1][n], k);
        assert(logged(c, a.1, n, a.0));
    }
}

/// A device wait or a host-seen wait is a wait.
proof fn lemma_kind_waits(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part)
    requires
        device_wait(logs, a, b) || host_seen_wait(logs, a, b),
    ensures
        waits_for(logs, a, b),
{
    reveal(waits_for);
    reveal(wait_kind);
}

/// **A wait of `r` points forward**: its first part's occurrence comes before its second's
/// (`fences_forward`).
pub proof fn lemma_wait_forward(d: Deployment, r: Run, a: Part, b: Part)
    requires
        submission_prefix_rules(d, r),
        waits_for(r.logs, a, b),
    ensures
        ref_lt(a.0, b.0),
{
    reveal(run_fences);
    reveal(submitted_waits);
    lemma_prefix_waits(d, r);
    let p = (a.0, b.0);
    assert(a == (p.0, a.1) && b == (p.1, b.1));
    assert(waits_for(r.logs, (p.0, a.1), (p.1, b.1)));
    assert(submitted_waits(r.logs).contains(p));
    assert(run_fences(r).contains((a.0, b.0)));
}

/// A device wait into a kept part is the same in the cut and in `r`.
pub proof fn lemma_cut_device_wait(d: Deployment, r: Run, k: nat, a: Part, b: Part)
    requires
        submission_prefix_rules(d, r),
    ensures
        device_wait(cut_logs(r, k), a, b) ==> device_wait(r.logs, a, b) && b.0.step <= k,
        device_wait(r.logs, a, b) && b.0.step <= k ==> device_wait(cut_logs(r, k), a, b),
{
    reveal(device_wait);
    let c = cut_logs(r, k);
    lemma_cut_logs(r, k, b.1);
    if device_wait(c, a, b) {
        let n = choose|n: int| #[trigger]
            logged(c, b.1, n, b.0) && entry_waits(c[b.1][n]).contains(Wait::Device(a.0, a.1));
        lemma_cut_logged(r, k, b.1, n, b.0);
        lemma_entry_upto(r.logs[b.1][n], k);
        assert(logged(r.logs, b.1, n, b.0));
    }
    if device_wait(r.logs, a, b) && b.0.step <= k {
        let n = choose|n: int| #[trigger]
            logged(r.logs, b.1, n, b.0) && entry_waits(r.logs[b.1][n]).contains(
                Wait::Device(a.0, a.1),
            );
        lemma_kind_waits(r.logs, a, b);
        lemma_wait_forward(d, r, a, b);
        lemma_logged_kept(d, r, k, b.1, n, b.0);
        lemma_cut_logged(r, k, b.1, n, b.0);
        lemma_entry_upto(r.logs[b.1][n], k);
        assert(logged(c, b.1, n, b.0));
    }
}

/// A host-seen wait into a kept part is the same in the cut and in `r` (an earlier `Saw` lies in
/// the prefix too).
pub proof fn lemma_cut_host_seen_wait(d: Deployment, r: Run, k: nat, a: Part, b: Part)
    requires
        submission_prefix_rules(d, r),
    ensures
        host_seen_wait(cut_logs(r, k), a, b) ==> host_seen_wait(r.logs, a, b) && b.0.step <= k,
        host_seen_wait(r.logs, a, b) && b.0.step <= k ==> host_seen_wait(cut_logs(r, k), a, b),
{
    reveal(host_seen_wait);
    let c = cut_logs(r, k);
    lemma_cut_logs(r, k, b.1);
    if host_seen_wait(c, a, b) {
        let n = choose|n: int| #[trigger]
            logged(c, b.1, n, b.0) && (entry_waits(c[b.1][n]).contains(Wait::HostObserved(a.0, a.1))
                || exists|n0: int| 0 <= n0 < n && #[trigger] entry_saw(c[b.1][n0]).contains(a.0));
        lemma_cut_logged(r, k, b.1, n, b.0);
        lemma_entry_upto(r.logs[b.1][n], k);
        assert(logged(r.logs, b.1, n, b.0));
        if !entry_waits(c[b.1][n]).contains(Wait::HostObserved(a.0, a.1)) {
            let n0 = choose|n0: int| 0 <= n0 < n && #[trigger] entry_saw(c[b.1][n0]).contains(a.0);
            lemma_entry_upto(r.logs[b.1][n0], k);
            assert(entry_saw(r.logs[b.1][n0]).contains(a.0));
        }
    }
    if host_seen_wait(r.logs, a, b) && b.0.step <= k {
        let n = choose|n: int| #[trigger]
            logged(r.logs, b.1, n, b.0) && (entry_waits(r.logs[b.1][n]).contains(
                Wait::HostObserved(a.0, a.1),
            ) || exists|n0: int|
                0 <= n0 < n && #[trigger] entry_saw(r.logs[b.1][n0]).contains(a.0));
        lemma_kind_waits(r.logs, a, b);
        lemma_wait_forward(d, r, a, b);
        lemma_logged_kept(d, r, k, b.1, n, b.0);
        lemma_cut_logged(r, k, b.1, n, b.0);
        lemma_entry_upto(r.logs[b.1][n], k);
        assert(logged(c, b.1, n, b.0));
        if !entry_waits(r.logs[b.1][n]).contains(Wait::HostObserved(a.0, a.1)) {
            let n0 = choose|n0: int|
                0 <= n0 < n && #[trigger] entry_saw(r.logs[b.1][n0]).contains(a.0);
            lemma_entry_upto(r.logs[b.1][n0], k);
            assert(entry_saw(c[b.1][n0]).contains(a.0));
        }
    }
}

/// **A wait into a kept part is the same in the cut and in `r`**, and every wait of the cut is into
/// a kept part.
pub proof fn lemma_cut_waits_for(d: Deployment, r: Run, k: nat, a: Part, b: Part)
    requires
        submission_prefix_rules(d, r),
    ensures
        waits_for(cut_logs(r, k), a, b) ==> waits_for(r.logs, a, b) && b.0.step <= k,
        waits_for(r.logs, a, b) && b.0.step <= k ==> waits_for(cut_logs(r, k), a, b),
{
    reveal(waits_for);
    reveal(wait_kind);
    lemma_cut_stream_wait(d, r, k, a, b);
    lemma_cut_captured_wait(d, r, k, a, b);
    lemma_cut_device_wait(d, r, k, a, b);
    lemma_cut_host_seen_wait(d, r, k, a, b);
}

/// **The cut's fences are `r`'s fences into occurrences of invocations `0..=k`.**
pub proof fn lemma_cut_fences(d: Deployment, r: Run, k: nat, e1: EventRef, e2: EventRef)
    requires
        submission_prefix_rules(d, r),
    ensures
        run_fences(cut(r, k)).contains((e1, e2)) <==> run_fences(r).contains((e1, e2)) && e2.step
            <= k,
{
    reveal(run_fences);
    reveal(submitted_waits);
    lemma_cut_parts(r, k);
    if run_fences(cut(r, k)).contains((e1, e2)) {
        let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger]
            waits_for(cut_logs(r, k), (e1, x), (e2, y));
        lemma_cut_waits_for(d, r, k, (e1, x), (e2, y));
        assert(waits_for(r.logs, (e1, x), (e2, y)));
    }
    if run_fences(r).contains((e1, e2)) && e2.step <= k {
        let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger]
            waits_for(r.logs, (e1, x), (e2, y));
        lemma_cut_waits_for(d, r, k, (e1, x), (e2, y));
        assert(waits_for(cut_logs(r, k), (e1, x), (e2, y)));
    }
}

// ---------------------------------------------------------------- Tokens
/// **A kept entry's call held a token in the cut exactly when it held it in `r` and the token is
/// about an invocation in `0..=k`.**
pub proof fn lemma_cut_knew(r: Run, k: nat, dev: DeviceId, n: int, t: Know)
    ensures
        knew(cut(r, k), dev, n, t) <==> knew(r, dev, n, t) && n < lead(r, k, dev) && token_event(
            t,
        ).step <= k,
{
    lemma_cut_parts(r, k);
    lemma_cut_logs(r, k, dev);
    if r.logs.contains_key(dev) && 0 <= n < lead(r, k, dev) {
        lemma_entry_upto(r.logs[dev][n], k);
    }
}

/// **A kept entry's call held completion evidence for a part in the cut exactly when it did in `r`
/// and the part is of an invocation in `0..=k`.**
pub proof fn lemma_cut_knew_done(r: Run, k: nat, dev: DeviceId, n: int, e: EventRef, x: DeviceId)
    ensures
        knew_done(cut(r, k), dev, n, e, x) <==> knew_done(r, dev, n, e, x) && n < lead(r, k, dev)
            && e.step <= k,
{
    reveal(knew_done);
    lemma_cut_parts(r, k);
    if knew_done(cut(r, k), dev, n, e, x) {
        let num = choose|num: nat| #[trigger] knew(cut(r, k), dev, n, Know::Done(r.sid, num, e, x));
        lemma_cut_knew(r, k, dev, n, Know::Done(r.sid, num, e, x));
    }
    if knew_done(r, dev, n, e, x) && n < lead(r, k, dev) && e.step <= k {
        let num = choose|num: nat| #[trigger] knew(r, dev, n, Know::Done(r.sid, num, e, x));
        lemma_cut_knew(r, k, dev, n, Know::Done(r.sid, num, e, x));
    }
}

// ---------------------------------------------------------------- Part paths and completion
/// Every part of a part path of `r` that ends at an invocation in `0..=k` is of an invocation in
/// `0..=k` (waits point forward).
proof fn lemma_path_upto(d: Deployment, r: Run, k: nat, path: Seq<Part>, q: int)
    requires
        submission_prefix_rules(d, r),
        forall|j: int| 0 <= j < path.len() - 1 ==> #[trigger] part_link(r.logs, path, j),
        0 <= q < path.len(),
        path.last().0.step <= k,
    ensures
        path[q].0.step <= k,
    decreases path.len() - q,
{
    if q < path.len() - 1 {
        lemma_path_upto(d, r, k, path, q + 1);
        assert(part_link(r.logs, path, q));
        lemma_wait_forward(d, r, path[q], path[q + 1]);
    }
}

/// **A part path of `r` into a part of an invocation in `0..=k` is a part path of the cut**: every
/// part on it is of an invocation in `0..=k`, and every wait into such a part is the cut's.
pub proof fn lemma_cut_part_path(d: Deployment, r: Run, k: nat, a: Part, b: Part)
    requires
        submission_prefix_rules(d, r),
        part_path(r.logs, a, b),
        b.0.step <= k,
    ensures
        part_path(cut_logs(r, k), a, b),
{
    let path = choose|path: Seq<Part>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == a && path.last() == b && forall|j: int|
            0 <= j < path.len() - 1 ==> #[trigger] part_link(r.logs, path, j);
    assert forall|j: int| 0 <= j < path.len() - 1 implies #[trigger] part_link(
        cut_logs(r, k),
        path,
        j,
    ) by {
        assert(part_link(r.logs, path, j));
        lemma_path_upto(d, r, k, path, j + 1);
        lemma_cut_waits_for(d, r, k, path[j], path[j + 1]);
    }
    assert(path.len() >= 2 && path[0] == a && path.last() == b);
}

/// **A call path of `r` into a part of an invocation in `0..=k` is a call path of the cut**, link
/// by link.
pub proof fn lemma_cut_call_path(d: Deployment, r: Run, k: nat, a: Part, b: Part)
    requires
        submission_prefix_rules(d, r),
        call_path(r.logs, a, b),
        b.0.step <= k,
    ensures
        call_path(cut_logs(r, k), a, b),
{
    reveal(call_path);
    let path = choose|path: Seq<Part>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == a && path.last() == b && forall|j: int|
            0 <= j < path.len() - 1 ==> #[trigger] call_link(r.logs, path, j);
    assert forall|j: int| 0 <= j < path.len() - 1 implies #[trigger] part_link(r.logs, path, j) by {
        assert(call_link(r.logs, path, j));
        reveal(waits_for);
        reveal(wait_kind);
    }
    assert forall|j: int| 0 <= j < path.len() - 1 implies #[trigger] call_link(
        cut_logs(r, k),
        path,
        j,
    ) by {
        assert(call_link(r.logs, path, j));
        lemma_path_upto(d, r, k, path, j + 1);
        lemma_cut_stream_wait(d, r, k, path[j], path[j + 1]);
        lemma_cut_captured_wait(d, r, k, path[j], path[j + 1]);
    }
    assert(path.len() >= 2 && path[0] == a && path.last() == b);
}

/// **A kept entry's call held every part of an occurrence in the cut only if it did in `r`**, and
/// the converse for an occurrence of invocations `0..=k` held by a kept entry.
pub proof fn lemma_cut_complete(d: Deployment, r: Run, k: nat, dev: DeviceId, n: int, e: EventRef)
    requires
        k < r.invocations.len(),
    ensures
        complete(d, cut(r, k), cut(r, k).sid, done_at(cut(r, k), dev, n), e) ==> complete(
            d,
            r,
            r.sid,
            done_at(r, dev, n),
            e,
        ),
        0 <= n < lead(r, k, dev) && e.step <= k && complete(d, r, r.sid, done_at(r, dev, n), e)
            ==> complete(d, cut(r, k), cut(r, k).sid, done_at(cut(r, k), dev, n), e),
{
    lemma_cut_parts(r, k);
    lemma_cut_events(d, r, k, e);
    reveal(complete);
    assert forall|x: DeviceId| #[trigger] parts(d, r, e).contains(x) implies (done_at(
        cut(r, k),
        dev,
        n,
    ).contains((r.sid, e, x)) ==> done_at(r, dev, n).contains((r.sid, e, x))) && (0 <= n < lead(
        r,
        k,
        dev,
    ) && e.step <= k ==> (done_at(r, dev, n).contains((r.sid, e, x)) ==> done_at(
        cut(r, k),
        dev,
        n,
    ).contains((r.sid, e, x)))) by {
        lemma_cut_knew_done(r, k, dev, n, e, x);
    }
}

} // verus!
