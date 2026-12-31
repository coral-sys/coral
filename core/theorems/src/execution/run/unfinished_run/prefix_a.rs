//! The submitter's rules hold of the cut, first part: every entry is right, no part twice, logs in
//! order, waits named, replays as captured.
#[cfg(verus_keep_ghost)]
use super::logs::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The rules this file reads off `r`.
proof fn lemma_entry_rules_of(d: Deployment, r: Run)
    requires
        submission_prefix_rules(d, r),
    ensures
        submitted_launches_ok(d, r),
        submissions_at_most_once(r),
        logs_ordered(r),
        waits_named(d, r),
        replays_match(d, r),
{
    reveal(submission_prefix_rules);
}

/// The calls of an event of an invocation in `0..=k`, and whether it is an upload, are read from
/// the invocations, and the cut has those invocations.
proof fn lemma_cut_calls(d: Deployment, r: Run, k: nat, e: EventRef)
    requires
        k < r.invocations.len(),
        e.step <= k,
    ensures
        cut(r, k).invocations[e.step as int] == r.invocations[e.step as int],
        is_upload(d, cut(r, k), e) == is_upload(d, r, e),
        forall|l: int, s: Sent| #[trigger]
            sent_matches(d, cut(r, k), e, l, s) == sent_matches(d, r, e, l, s),
{
    lemma_cut_parts(r, k);
    lemma_cut_events(d, r, k, e);
    assert(cut(r, k).invocations[e.step as int] == r.invocations[e.step as int]);
    reveal(is_upload);
    reveal(sent_matches);
}

/// So one device's calls of a kept event are right in the cut when they are in `r`.
proof fn lemma_cut_sents(d: Deployment, r: Run, k: nat, e: EventRef, dev: DeviceId, ss: Seq<Sent>)
    requires
        k < r.invocations.len(),
        e.step <= k,
        calls_match_launches(d, r, e, dev, ss),
    ensures
        calls_match_launches(d, cut(r, k), e, dev, ss),
{
    lemma_cut_events(d, r, k, e);
    lemma_cut_calls(d, r, k, e);
    reveal(calls_match_launches);
}

/// Entry `n` of the cut log is `r`'s entry with its waits and tokens about later invocations
/// dropped, and names only invocations `0..=k`.
proof fn lemma_cut_entry(r: Run, k: nat, dev: DeviceId, n: int)
    requires
        cut(r, k).logs.contains_key(dev),
        0 <= n < cut(r, k).logs[dev].len(),
    ensures
        r.logs.contains_key(dev),
        n < lead(r, k, dev) <= r.logs[dev].len(),
        cut(r, k).logs[dev][n] == entry_through(r.logs[dev][n], k),
        entry_kept(r.logs[dev][n], k),
{
    lemma_cut_parts(r, k);
    lemma_cut_logs(r, k, dev);
}

// ---------------------------------------------------------------- The rules that read only the
// logs
/// No part twice, and the logs in order.
proof fn lemma_cut_order(d: Deployment, r: Run, k: nat)
    requires
        submission_prefix_rules(d, r),
    ensures
        submissions_at_most_once(cut(r, k)),
        logs_ordered(cut(r, k)),
{
    lemma_entry_rules_of(d, r);
    lemma_cut_parts(r, k);
    let c = cut(r, k);
    assert(submissions_at_most_once(c)) by {
        reveal(submissions_at_most_once);
        assert forall|dev: DeviceId, n: int, n2: int, e: EventRef| #[trigger]
            logged(c.logs, dev, n, e) && #[trigger] logged(c.logs, dev, n2, e) implies n == n2 by {
            lemma_cut_logged(r, k, dev, n, e);
            lemma_cut_logged(r, k, dev, n2, e);
        }
    }
    reveal(logs_ordered);
    assert forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        n1 < n2 && #[trigger] logged(c.logs, dev, n1, e1) && #[trigger] logged(
            c.logs,
            dev,
            n2,
            e2,
        ) implies ref_lt(e1, e2) by {
        lemma_cut_logged(r, k, dev, n1, e1);
        lemma_cut_logged(r, k, dev, n2, e2);
    }
    assert forall|dev: DeviceId, n: int, n2: int, e: EventRef, e2: EventRef|
        c.logs.contains_key(dev) && 0 <= n < n2 && #[trigger] entry_saw(c.logs[dev][n]).contains(e)
            && #[trigger] logged(c.logs, dev, n2, e2) implies ref_lt(e, e2) by {
        lemma_cut_logged(r, k, dev, n2, e2);
        lemma_cut_entry(r, k, dev, n);
        lemma_entry_upto(r.logs[dev][n], k);
        assert(entry_saw(r.logs[dev][n]).contains(e));
    }
    assert forall|dev: DeviceId, n: int, e: EventRef|
        c.logs.contains_key(dev) && 0 <= n < c.logs[dev].len() && #[trigger] entry_saw(
            c.logs[dev][n],
        ).contains(e) implies exists|dev2: DeviceId, n2: int| #[trigger]
        logged(c.logs, dev2, n2, e) by {
        lemma_cut_entry(r, k, dev, n);
        lemma_entry_upto(r.logs[dev][n], k);
        assert(entry_saw(r.logs[dev][n]).contains(e));
        let (dev2, n2) = choose|dev2: DeviceId, n2: int| #[trigger] logged(r.logs, dev2, n2, e);
        assert(e.step <= k) by {
            reveal(entry_kept);
        }
        lemma_logged_kept(d, r, k, dev2, n2, e);
        lemma_cut_logged(r, k, dev2, n2, e);
        assert(logged(c.logs, dev2, n2, e));
    }
}

// ---------------------------------------------------------------- Waits
/// Every wait of the cut names a part the cut has: a kept entry keeps only its waits on invocations
/// `0..=k`.
proof fn lemma_cut_waits_named(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
    ensures
        waits_named(d, cut(r, k)),
{
    lemma_entry_rules_of(d, r);
    lemma_cut_parts(r, k);
    let c = cut(r, k);
    reveal(waits_named);
    assert forall|dev: DeviceId, n: int, w: Wait|
        c.logs.contains_key(dev) && 0 <= n < c.logs[dev].len() && #[trigger] entry_waits(
            c.logs[dev][n],
        ).contains(w) implies is_event(d, c, wait_ref(w)) && parts(d, c, wait_ref(w)).contains(
        wait_dev(w),
    ) && (exists|n0: int| #[trigger] logged(c.logs, wait_dev(w), n0, wait_ref(w))) && (w is Device
        ==> !is_host(d.devices, wait_dev(w))) && (is_host(d.devices, dev)
        ==> w is HostObserved) by {
        lemma_cut_entry(r, k, dev, n);
        lemma_entry_upto(r.logs[dev][n], k);
        assert(entry_waits(r.logs[dev][n]).contains(w) && wait_ref(w).step <= k);
        lemma_cut_events(d, r, k, wait_ref(w));
        let n0 = choose|n0: int| #[trigger] logged(r.logs, wait_dev(w), n0, wait_ref(w));
        lemma_logged_kept(d, r, k, wait_dev(w), n0, wait_ref(w));
        lemma_cut_logged(r, k, wait_dev(w), n0, wait_ref(w));
        assert(logged(c.logs, wait_dev(w), n0, wait_ref(w)));
    }
}

// ---------------------------------------------------------------- What each entry says
/// Entry `s` of `dev`'s log is right: `submitted_launches_ok`'s clause for one entry.
#[verifier::opaque]
pub open spec fn entry_right(d: Deployment, r: Run, dev: DeviceId, s: Submission) -> bool {
    match s {
        Submission::Op { at, stream, sent, staged, .. } => {
            &&& is_event(d, r, at)
            &&& d.contracts.contains_key(
                plan_unit(d, r.invocations[at.step as int].plan, at.unit as int).contract,
            )
            &&& parts(d, r, at).contains(dev)
            &&& calls_match_launches(d, r, at, dev, sent)
            &&& staged is Some ==> is_upload(d, r, at)
        },
        Submission::Replay { launches: at, edges, .. } => {
            &&& !is_host(d.devices, dev)
            &&& forall|j: int|
                0 <= j < at.len() ==> is_event(d, r, (#[trigger] at[j]).0)
                    && d.contracts.contains_key(
                    plan_unit(
                        d,
                        r.invocations[at[j].0.step as int].plan,
                        at[j].0.unit as int,
                    ).contract,
                ) && at[j].1 < event_of(d, r, at[j].0).launches.len() && event_of(
                    d,
                    r,
                    at[j].0,
                ).launches[at[j].1 as int].device == dev && at[j].0.step == at[0].0.step
            &&& forall|j: int, l: int|
                0 <= j < at.len() && 0 <= l < event_of(d, r, at[j].0).launches.len()
                    && #[trigger] event_of(d, r, at[j].0).launches[l].device == dev ==> exists|
                    j2: int,
                |
                    0 <= j2 < at.len() && #[trigger] at[j2] == (at[j].0, l as nat)
            &&& forall|j: int, j2: int|
                0 <= j < j2 < at.len() ==> ref_lt((#[trigger] at[j]).0, (#[trigger] at[j2]).0) || (
                at[j].0 == at[j2].0 && at[j].1 < at[j2].1)
            &&& forall|e: EventRef, e2: EventRef| #[trigger]
                edges.contains((e, e2)) ==> ref_lt(e, e2) && entry_has(s, e) && entry_has(s, e2)
        },
        Submission::Saw { refs, .. } => forall|e: EventRef, e2: EventRef| #[trigger]
            refs.contains(e) && #[trigger] refs.contains(e2) ==> e.step == e2.step,
    }
}

/// The rule asks that of every entry.
pub proof fn lemma_entries_right(d: Deployment, r: Run)
    ensures
        submitted_launches_ok(d, r) <==> forall|dev: DeviceId, n: int|
            #![trigger r.logs[dev][n]]
            r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() ==> entry_right(
                d,
                r,
                dev,
                r.logs[dev][n],
            ),
{
    reveal(entry_right);
}

/// A right `Op` entry of `r` is right in the cut.
proof fn lemma_cut_op_right(d: Deployment, r: Run, k: nat, dev: DeviceId, s: Submission)
    requires
        k < r.invocations.len(),
        s is Op,
        entry_kept(s, k),
        entry_right(d, r, dev, s),
    ensures
        entry_right(d, cut(r, k), dev, entry_through(s, k)),
{
    reveal(entry_kept);
    reveal(entry_through);
    reveal(entry_right);
    if let Submission::Op { at, sent, .. } = s {
        lemma_cut_events(d, r, k, at);
        lemma_cut_calls(d, r, k, at);
        lemma_cut_sents(d, r, k, at, dev, sent);
    }
}

/// A right replay entry of `r` is right in the cut.
proof fn lemma_cut_replay_right(d: Deployment, r: Run, k: nat, dev: DeviceId, s: Submission)
    requires
        k < r.invocations.len(),
        s is Replay,
        entry_kept(s, k),
        entry_right(d, r, dev, s),
    ensures
        entry_right(d, cut(r, k), dev, entry_through(s, k)),
{
    reveal(entry_kept);
    reveal(entry_through);
    reveal(entry_right);
    lemma_entry_upto(s, k);
    if let Submission::Replay { launches: at, .. } = s {
        assert forall|j: int| 0 <= j < at.len() implies is_event(d, cut(r, k), (#[trigger] at[j]).0)
            == is_event(d, r, at[j].0) && event_of(d, cut(r, k), at[j].0) == event_of(d, r, at[j].0)
            && cut(r, k).invocations[at[j].0.step as int] == r.invocations[at[j].0.step as int] by {
            lemma_cut_events(d, r, k, at[j].0);
            lemma_cut_calls(d, r, k, at[j].0);
        }
    }
}

/// Every entry of the cut is right.
proof fn lemma_cut_submitted(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
    ensures
        submitted_launches_ok(d, cut(r, k)),
{
    lemma_entry_rules_of(d, r);
    let c = cut(r, k);
    lemma_entries_right(d, r);
    lemma_entries_right(d, c);
    assert forall|dev: DeviceId, n: int|
        #![trigger c.logs[dev][n]]
        c.logs.contains_key(dev) && 0 <= n < c.logs[dev].len() implies entry_right(
        d,
        c,
        dev,
        c.logs[dev][n],
    ) by {
        lemma_cut_entry(r, k, dev, n);
        let s = r.logs[dev][n];
        assert(entry_right(d, r, dev, s));
        match s {
            Submission::Op { .. } => {
                lemma_cut_op_right(d, r, k, dev, s);
            },
            Submission::Replay { .. } => {
                lemma_cut_replay_right(d, r, k, dev, s);
            },
            Submission::Saw { .. } => {
                reveal(entry_right);
                reveal(entry_through);
            },
        }
    }
}

// ---------------------------------------------------------------- Replays
/// A replay that matches its graph in `r` matches it in the cut: the same graph, and the same calls
/// expected.
proof fn lemma_cut_replay_ok(d: Deployment, r: Run, k: nat, dev: DeviceId, s: Submission)
    requires
        k < r.invocations.len(),
        entry_kept(s, k),
        replay_ok(d, r, dev, s),
    ensures
        replay_ok(d, cut(r, k), dev, entry_through(s, k)),
{
    reveal(entry_kept);
    reveal(entry_through);
    reveal(replay_ok);
    lemma_cut_parts(r, k);
    if let Submission::Replay { launches: at, graph, node_of, .. } = s {
        let nodes = r.captured[(dev, graph)].nodes;
        assert forall|j: int| 0 <= j < at.len() implies sent_matches(
            d,
            cut(r, k),
            (#[trigger] at[j]).0,
            at[j].1 as int,
            nodes[node_of[j] as int],
        ) by {
            lemma_cut_calls(d, r, k, at[j].0);
        }
    }
}

/// Every replay of the cut is its graph as captured.
proof fn lemma_cut_replays(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
    ensures
        replays_match(d, cut(r, k)),
{
    lemma_entry_rules_of(d, r);
    let c = cut(r, k);
    reveal(replays_match);
    assert forall|dev: DeviceId, n: int|
        #![trigger c.logs[dev][n]]
        c.logs.contains_key(dev) && 0 <= n < c.logs[dev].len() implies replay_ok(
        d,
        c,
        dev,
        c.logs[dev][n],
    ) by {
        lemma_cut_entry(r, k, dev, n);
        lemma_cut_replay_ok(d, r, k, dev, r.logs[dev][n]);
    }
}

// ---------------------------------------------------------------- The lemma
/// **The cut's entries are right, each part once, in order, with named waits and matching
/// replays.**
pub proof fn lemma_run_prefix_entries_and_order(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        submitted_launches_ok(d, cut(r, k)),
        submissions_at_most_once(cut(r, k)),
        logs_ordered(cut(r, k)),
        waits_named(d, cut(r, k)),
        replays_match(d, cut(r, k)),
{
    lemma_unfinished(d, r, k);
    lemma_cut_submitted(d, r, k);
    lemma_cut_order(d, r, k);
    lemma_cut_waits_named(d, r, k);
    lemma_cut_replays(d, r, k);
}

} // verus!
