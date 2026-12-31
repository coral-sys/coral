//! The submitter's rules hold of the cut, second part: communicator order, staged uploads and kept
//! sources, tokens, staging slots, host order and what host work did. Each rule holds of `r`, and
//! each reads only entries, parts and ops of invocations `0..=k` in the cut: every cut entry is
//! `r`'s entry with the same number, parts, stream, waits and staged bytes (its waits and tokens
//! about later invocations dropped), every part of invocations `0..=k` that `r` logged is in the
//! cut logs, an occurrence of invocations `0..=k` has the same invocation in the cut, and the cut's
//! ops are `r`'s kept ops in `r`'s order. A part path into a kept part stays in the cut: waits
//! point forward, so every part on it is of an invocation in `0..=k`.
#[cfg(verus_keep_ghost)]
use super::logs::*;
#[cfg(verus_keep_ghost)]
use super::trace::{kept_at, lemma_cut_op, lemma_kept_at, lemma_kept_order};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::trace::kept;
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

mod kept;

verus! {

// ---------------------------------------------------------------- What r meets
/// Five of the submitter's rules that `r` meets, and that its waits point forward.
proof fn lemma_resource_rules_of(d: Deployment, r: Run)
    requires
        submission_prefix_rules(d, r),
    ensures
        comm_ordered(d, r),
        uploads_staged(d, r),
        tokens_ok(r),
        slots_kept(d, r),
        host_order_ok(d, r),
        fences_forward(r),
{
    reveal(submission_prefix_rules);
}

// ---------------------------------------------------------------- One occurrence, one entry
/// An occurrence of invocations `0..=k` has the same invocation, event, parts, communicator, host
/// bytes, upload kind and write bytes in the cut as in `r`.
proof fn lemma_run_prefix_keeps_event(d: Deployment, r: Run, k: nat, e: EventRef)
    requires
        k < r.invocations.len(),
        e.step <= k,
    ensures
        cut(r, k).invocations[e.step as int] == r.invocations[e.step as int],
        is_event(d, cut(r, k), e) == is_event(d, r, e),
        event_of(d, cut(r, k), e) == event_of(d, r, e),
        parts(d, cut(r, k), e) == parts(d, r, e),
        comm_of(d, cut(r, k), e) == comm_of(d, r, e),
        host_bytes(d, cut(r, k), e) == host_bytes(d, r, e),
        is_upload(d, cut(r, k), e) == is_upload(d, r, e),
        event_write_bytes(d, cut(r, k), e) == event_write_bytes(d, r, e),
{
    lemma_cut_parts(r, k);
    lemma_cut_events(d, r, k, e);
    assert(cut(r, k).invocations[e.step as int] == r.invocations[e.step as int]);
    reveal(host_bytes);
    reveal(is_upload);
    reveal(event_write_bytes);
    assert(host_bytes(d, cut(r, k), e) =~= host_bytes(d, r, e));
    assert(event_write_bytes(d, cut(r, k), e) =~= event_write_bytes(d, r, e));
}

/// A kept entry is staged in the cut exactly when it is in `r`.
proof fn lemma_cut_staged(r: Run, k: nat, dev: DeviceId, n: int)
    requires
        r.logs.contains_key(dev),
        0 <= n < lead(r, k, dev),
    ensures
        staged_at(cut(r, k), dev, n) == staged_at(r, dev, n),
{
    lemma_cut_parts(r, k);
    lemma_cut_logs(r, k, dev);
    reveal(entry_through);
    assert(cut(r, k).logs[dev][n] == entry_through(r.logs[dev][n], k));
}

/// A part handed over in the cut was handed over in `r`.
proof fn lemma_part_logged_back(r: Run, k: nat, p: Part)
    requires
        part_logged(cut_logs(r, k), p),
    ensures
        part_logged(r.logs, p),
{
    reveal(part_logged);
    let n = choose|n: int| #[trigger] logged(cut_logs(r, k), p.1, n, p.0);
    lemma_cut_logged(r, k, p.1, n, p.0);
    assert(logged(r.logs, p.1, n, p.0));
}

/// **The cut keeps the order of the collective calls**: its joint events and handed-over parts are
/// `r`'s, and `r`'s call paths into them stay in the cut.
proof fn lemma_cut_comm(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
    ensures
        comm_ordered(d, cut(r, k)),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_resource_rules_of(d, r);
    reveal(comm_ordered);
    assert forall|e1: EventRef, e2: EventRef, y: DeviceId|
        #![trigger parts(d, c, e1).contains(y), parts(d, c, e2).contains(y)]
        ref_lt(e1, e2) && is_event(d, c, e1) && is_event(d, c, e2) && comm_of(d, c, e1) is Some
            && comm_of(d, c, e1) == comm_of(d, c, e2) && parts(d, c, e1).contains(y) && parts(
            d,
            c,
            e2,
        ).contains(y) && !is_host(d.devices, y) && part_logged(c.logs, (e2, y)) implies part_logged(
        c.logs,
        (e1, y),
    ) && call_path(c.logs, (e1, y), (e2, y)) by {
        lemma_cut_events(d, r, k, e1);
        lemma_cut_events(d, r, k, e2);
        lemma_run_prefix_keeps_event(d, r, k, e1);
        lemma_run_prefix_keeps_event(d, r, k, e2);
        lemma_part_logged_back(r, k, (e2, y));
        assert(parts(d, r, e1).contains(y) && parts(d, r, e2).contains(y));
        assert(part_logged(r.logs, (e1, y)) && call_path(r.logs, (e1, y), (e2, y)));
        assert(part_logged(c.logs, (e1, y))) by {
            reveal(part_logged);
            let p = (e1, y);
            let n = choose|n: int| #[trigger] logged(r.logs, p.1, n, p.0);
            lemma_logged_kept(d, r, k, y, n, e1);
            lemma_cut_logged(r, k, y, n, e1);
            assert(logged(c.logs, p.1, n, p.0));
        }
        lemma_cut_call_path(d, r, k, (e1, y), (e2, y));
    }
}

// ---------------------------------------------------------------- Staged uploads
/// **The cut keeps staged uploads**: each cut entry is `r`'s entry (same occurrences, same staged
/// bytes) about invocations `0..=k`, whose invocations are `r`'s.
proof fn lemma_cut_uploads(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
    ensures
        uploads_staged(d, cut(r, k)),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_resource_rules_of(d, r);
    reveal(uploads_staged);
    reveal(entry_kept);
    reveal(entry_through);
    assert forall|dev: DeviceId, n: int|
        #![trigger c.logs[dev][n]]
        c.logs.contains_key(dev) && 0 <= n < c.logs[dev].len() implies match c.logs[dev][n] {
        Submission::Op { at, staged, .. } => is_event(d, c, at) && (staged is Some || is_upload(
            d,
            c,
            at,
        )) ==> match staged {
            Some(b) => b.bytes.dom() == event_write_bytes(d, c, at),
            None => false,
        },
        Submission::Replay { launches: at, .. } => forall|j: int|
            0 <= j < at.len() ==> !is_upload(d, c, (#[trigger] at[j]).0),
        Submission::Saw { .. } => true,
    } by {
        lemma_cut_logs(r, k, dev);
        let s = r.logs[dev][n];
        assert(c.logs[dev][n] == entry_through(s, k));
        assert(entry_kept(s, k));
        match s {
            Submission::Op { at, .. } => {
                lemma_run_prefix_keeps_event(d, r, k, at);
            },
            Submission::Replay { launches, .. } => {
                assert forall|j: int| 0 <= j < launches.len() implies !is_upload(
                    d,
                    c,
                    (#[trigger] launches[j]).0,
                ) by {
                    lemma_run_prefix_keeps_event(d, r, k, launches[j].0);
                }
            },
            Submission::Saw { .. } => {},
        }
    }
}

// ---------------------------------------------------------------- Tokens
/// A token a kept entry's call held in the cut names a part the cut logs at the token's number.
proof fn lemma_cut_token_named(d: Deployment, r: Run, k: nat, dev: DeviceId, n: int, t: Know)
    requires
        submission_prefix_rules(d, r),
        knew(cut(r, k), dev, n, t),
    ensures
        match t {
            Know::Submitted(s, num, e, x) => s == cut(r, k).sid && num < entry_num(
                cut(r, k).logs[dev][n],
            ) && exists|n0: int| #[trigger]
                logged(cut(r, k).logs, x, n0, e) && entry_num(cut(r, k).logs[x][n0]) == num,
            Know::Done(s, num, e, x) => s == cut(r, k).sid && num < entry_num(
                cut(r, k).logs[dev][n],
            ) && exists|n0: int| #[trigger]
                logged(cut(r, k).logs, x, n0, e) && entry_num(cut(r, k).logs[x][n0]) == num,
        },
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_resource_rules_of(d, r);
    reveal(tokens_ok);
    lemma_cut_knew(r, k, dev, n, t);
    lemma_cut_logs(r, k, dev);
    lemma_entry_upto(r.logs[dev][n], k);
    assert(knew(r, dev, n, t));
    let (num, e, x) = match t {
        Know::Submitted(_, num, e, x) => (num, e, x),
        Know::Done(_, num, e, x) => (num, e, x),
    };
    let n0 = choose|n0: int| #[trigger] logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num;
    lemma_logged_kept(d, r, k, x, n0, e);
    lemma_cut_logged(r, k, x, n0, e);
    lemma_cut_logs(r, k, x);
    lemma_entry_upto(r.logs[x][n0], k);
    assert(logged(c.logs, x, n0, e) && entry_num(c.logs[x][n0]) == num);
}

/// **The cut's tokens are true**: entry numbers are `r`'s, a kept token names a part of invocations
/// `0..=k` that lies in the cut logs, and a held `Done` precedes what `r`'s log holds after it.
proof fn lemma_cut_tokens(d: Deployment, r: Run, k: nat)
    requires
        submission_prefix_rules(d, r),
    ensures
        tokens_ok(cut(r, k)),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_resource_rules_of(d, r);
    reveal(tokens_ok);
    assert forall|dev: DeviceId, n: int, n2: int|
        c.logs.contains_key(dev) && 0 <= n < n2 < c.logs[dev].len() implies entry_num(
        #[trigger] c.logs[dev][n],
    ) < entry_num(#[trigger] c.logs[dev][n2]) by {
        lemma_cut_logs(r, k, dev);
        lemma_entry_upto(r.logs[dev][n], k);
        lemma_entry_upto(r.logs[dev][n2], k);
        assert(entry_num(r.logs[dev][n]) < entry_num(r.logs[dev][n2]));
    }
    assert forall|dev: DeviceId, n: int, t: Know| #[trigger] knew(c, dev, n, t) implies match t {
        Know::Submitted(s, num, e, x) => s == c.sid && num < entry_num(c.logs[dev][n]) && exists|
            n0: int,
        | #[trigger]
            logged(c.logs, x, n0, e) && entry_num(c.logs[x][n0]) == num,
        Know::Done(s, num, e, x) => s == c.sid && num < entry_num(c.logs[dev][n]) && exists|n0: int|
         #[trigger]
            logged(c.logs, x, n0, e) && entry_num(c.logs[x][n0]) == num,
    } by {
        lemma_cut_token_named(d, r, k, dev, n, t);
    }
    assert forall|
        dev: DeviceId,
        n: int,
        n2: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        x: DeviceId,
        e2: EventRef,
    | #[trigger]
        knew(c, dev, n, Know::Done(s, num, e, x)) && n <= n2 && #[trigger] logged(
            c.logs,
            dev,
            n2,
            e2,
        ) implies ref_lt(e, e2) by {
        lemma_cut_knew(r, k, dev, n, Know::Done(s, num, e, x));
        lemma_cut_logged(r, k, dev, n2, e2);
        assert(knew(r, dev, n, Know::Done(s, num, e, x)) && logged(r.logs, dev, n2, e2));
    }
    assert forall|
        dev: DeviceId,
        n: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        x: DeviceId,
        n0: int,
        e2: EventRef,
    | #[trigger]
        knew(c, dev, n, Know::Submitted(s, num, e, x)) && #[trigger] logged(c.logs, x, n0, e2)
            && entry_num(c.logs[x][n0]) == num implies knew(
        c,
        dev,
        n,
        Know::Submitted(s, num, e2, x),
    ) by {
        lemma_cut_whole_entry(r, k, dev, n, Know::Submitted(s, num, e, x), n0, e2);
    }
    assert forall|
        dev: DeviceId,
        n: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        x: DeviceId,
        n0: int,
        e2: EventRef,
    | #[trigger]
        knew(c, dev, n, Know::Done(s, num, e, x)) && #[trigger] logged(c.logs, x, n0, e2)
            && entry_num(c.logs[x][n0]) == num implies knew(
        c,
        dev,
        n,
        Know::Done(s, num, e2, x),
    ) by {
        lemma_cut_whole_entry(r, k, dev, n, Know::Done(s, num, e, x), n0, e2);
    }
}

/// Token `t` with its occurrence replaced by `e2`.
spec fn token_for_event(t: Know, e2: EventRef) -> Know {
    match t {
        Know::Submitted(s, num, _, x) => Know::Submitted(s, num, e2, x),
        Know::Done(s, num, _, x) => Know::Done(s, num, e2, x),
    }
}

/// The device and entry number a token names.
spec fn know_entry(t: Know) -> (DeviceId, nat) {
    match t {
        Know::Submitted(_, num, _, x) => (x, num),
        Know::Done(_, num, _, x) => (x, num),
    }
}

/// A kept token for one occurrence of a kept entry: the cut keeps the same token for every other
/// occurrence of that entry (`r` has it, and it is about an invocation in `0..=k`, since the cut
/// logs only those).
proof fn lemma_cut_whole_entry(
    r: Run,
    k: nat,
    dev: DeviceId,
    n: int,
    t: Know,
    n0: int,
    e2: EventRef,
)
    requires
        tokens_ok(r),
        knew(cut(r, k), dev, n, t),
        logged(cut(r, k).logs, know_entry(t).0, n0, e2),
        entry_num(cut(r, k).logs[know_entry(t).0][n0]) == know_entry(t).1,
    ensures
        knew(cut(r, k), dev, n, token_for_event(t, e2)),
{
    let x = know_entry(t).0;
    lemma_cut_parts(r, k);
    reveal(tokens_ok);
    lemma_cut_knew(r, k, dev, n, t);
    lemma_cut_logged(r, k, x, n0, e2);
    lemma_cut_logs(r, k, x);
    lemma_entry_upto(r.logs[x][n0], k);
    assert(knew(r, dev, n, token_for_event(t, e2)));
    lemma_cut_knew(r, k, dev, n, token_for_event(t, e2));
}

// ---------------------------------------------------------------- Staging slots
/// `knew_or_later` at a kept entry: the `Done` it holds, or the later entry that stands in, is of
/// invocations `0..=k` (`tokens_ok`: a `Done` held names an earlier occurrence), so the cut keeps
/// both and the stand-in's completeness.
proof fn lemma_cut_knew_or_later(
    d: Deployment,
    r: Run,
    k: nat,
    at2: (DeviceId, int),
    e2: EventRef,
    e: EventRef,
    dev: DeviceId,
)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        logged(cut(r, k).logs, at2.0, at2.1, e2),
        e.step <= k,
        knew_or_later(d, r, at2.0, at2.1, e, dev),
    ensures
        knew_or_later(d, cut(r, k), at2.0, at2.1, e, dev),
{
    reveal(knew_or_later);
    let (x, n2) = at2;
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_resource_rules_of(d, r);
    lemma_cut_logged(r, k, x, n2, e2);
    if knew_done(r, x, n2, e, dev) {
        lemma_cut_knew_done(r, k, x, n2, e, dev);
    } else {
        let (n, n1, e1) = choose|n: int, n1: int, e1: EventRef|
            n < n1 && #[trigger] logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, dev, n1, e1)
                && entry_stream(r.logs[dev][n]) is Some && entry_stream(r.logs[dev][n1])
                == entry_stream(r.logs[dev][n]) && #[trigger] knew_done(r, x, n2, e1, dev) && (x
                == dev || complete(d, r, r.sid, done_at(r, x, n2), e1));
        // The stand-in's Done is held at a kept entry, so it names an earlier occurrence: of
        // invocations 0..=k.
        reveal(knew_done);
        reveal(tokens_ok);
        let num = choose|num: nat| #[trigger] knew(r, x, n2, Know::Done(r.sid, num, e1, dev));
        assert(ref_lt(e1, e2));
        lemma_logged_kept(d, r, k, dev, n1, e1);
        lemma_cut_logged(r, k, dev, n, e);
        lemma_cut_logged(r, k, dev, n1, e1);
        lemma_cut_logs(r, k, dev);
        lemma_entry_upto(r.logs[dev][n], k);
        lemma_entry_upto(r.logs[dev][n1], k);
        lemma_cut_knew_done(r, k, x, n2, e1, dev);
        lemma_cut_complete(d, r, k, x, n2, e1);
        assert(logged(c.logs, dev, n, e) && logged(c.logs, dev, n1, e1) && knew_done(
            c,
            x,
            n2,
            e1,
            dev,
        ));
    }
}

/// A later store into a staged upload's host bytes: the cut's case of `r`'s.
proof fn lemma_slot_store(
    d: Deployment,
    r: Run,
    k: nat,
    at: (DeviceId, int),
    at2: (DeviceId, int),
    e: EventRef,
    e2: EventRef,
)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        logged(cut(r, k).logs, at.0, at.1, e),
        logged(cut(r, k).logs, at2.0, at2.1, e2),
        staged_at(cut(r, k), at.0, at.1),
        ref_lt(e, e2),
        !event_write_bytes(d, cut(r, k), e2).disjoint(host_bytes(d, cut(r, k), e)),
    ensures
        knew_or_later(d, cut(r, k), at2.0, at2.1, e, at.0),
{
    lemma_cut_parts(r, k);
    lemma_resource_rules_of(d, r);
    reveal(slots_kept);
    lemma_cut_logged(r, k, at.0, at.1, e);
    lemma_cut_logged(r, k, at2.0, at2.1, e2);
    lemma_cut_staged(r, k, at.0, at.1);
    lemma_run_prefix_keeps_event(d, r, k, e);
    lemma_run_prefix_keeps_event(d, r, k, e2);
    lemma_cut_knew_or_later(d, r, k, at2, e2, e, at.0);
}

/// A later staged upload over an earlier upload's host bytes: the cut's case of `r`'s.
proof fn lemma_slot_upload(
    d: Deployment,
    r: Run,
    k: nat,
    at: (DeviceId, int),
    at2: (DeviceId, int),
    e: EventRef,
    e2: EventRef,
)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        logged(cut(r, k).logs, at.0, at.1, e),
        logged(cut(r, k).logs, at2.0, at2.1, e2),
        is_upload(d, cut(r, k), e),
        staged_at(cut(r, k), at2.0, at2.1),
        ref_lt(e, e2),
        !host_bytes(d, cut(r, k), e).disjoint(host_bytes(d, cut(r, k), e2)),
    ensures
        knew_or_later(d, cut(r, k), at2.0, at2.1, e, at.0),
{
    lemma_cut_parts(r, k);
    lemma_resource_rules_of(d, r);
    reveal(slots_kept);
    lemma_cut_logged(r, k, at.0, at.1, e);
    lemma_cut_logged(r, k, at2.0, at2.1, e2);
    lemma_cut_staged(r, k, at2.0, at2.1);
    lemma_run_prefix_keeps_event(d, r, k, e);
    lemma_run_prefix_keeps_event(d, r, k, e2);
    lemma_cut_knew_or_later(d, r, k, at2, e2, e, at.0);
}

/// A staged upload over an earlier occurrence's stores: the cut's case of `r`'s.
proof fn lemma_slot_earlier(
    d: Deployment,
    r: Run,
    k: nat,
    dev: DeviceId,
    n: int,
    e: EventRef,
    e2: EventRef,
)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        logged(cut(r, k).logs, dev, n, e),
        staged_at(cut(r, k), dev, n),
        is_event(d, cut(r, k), e2),
        ref_lt(e2, e),
        !event_write_bytes(d, cut(r, k), e2).disjoint(host_bytes(d, cut(r, k), e)),
    ensures
        event_of(d, cut(r, k), e2).launches.len() > 0,
        forall|y: DeviceId| #[trigger]
            parts(d, cut(r, k), e2).contains(y) ==> knew_or_later(d, cut(r, k), dev, n, e2, y),
{
    lemma_cut_parts(r, k);
    lemma_resource_rules_of(d, r);
    reveal(slots_kept);
    lemma_cut_logged(r, k, dev, n, e);
    lemma_cut_staged(r, k, dev, n);
    lemma_cut_events(d, r, k, e2);
    lemma_run_prefix_keeps_event(d, r, k, e);
    lemma_run_prefix_keeps_event(d, r, k, e2);
    assert forall|y: DeviceId| #[trigger] parts(d, cut(r, k), e2).contains(y) implies knew_or_later(
        d,
        cut(r, k),
        dev,
        n,
        e2,
        y,
    ) by {
        assert(parts(d, r, e2).contains(y));
        lemma_cut_knew_or_later(d, r, k, (dev, n), e, e2, y);
    }
}

/// **The cut keeps its staging slots**: each case is about kept entries and occurrences of
/// invocations `0..=k`.
proof fn lemma_cut_slots(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
    ensures
        slots_kept(d, cut(r, k)),
{
    let c = cut(r, k);
    reveal(slots_kept);
    assert forall|dev: DeviceId, n: int, x: DeviceId, n2: int, e: EventRef, e2: EventRef|
     #[trigger]
        logged(c.logs, dev, n, e) && #[trigger] logged(c.logs, x, n2, e2) && staged_at(c, dev, n)
            && ref_lt(e, e2) && !event_write_bytes(d, c, e2).disjoint(
            host_bytes(d, c, e),
        ) implies knew_or_later(d, c, x, n2, e, dev) by {
        lemma_slot_store(d, r, k, (dev, n), (x, n2), e, e2);
    }
    assert forall|dev: DeviceId, n: int, x: DeviceId, n2: int, e: EventRef, e2: EventRef|
     #[trigger]
        logged(c.logs, dev, n, e) && #[trigger] logged(c.logs, x, n2, e2) && is_upload(d, c, e)
            && staged_at(c, x, n2) && ref_lt(e, e2) && !host_bytes(d, c, e).disjoint(
            host_bytes(d, c, e2),
        ) implies knew_or_later(d, c, x, n2, e, dev) by {
        lemma_slot_upload(d, r, k, (dev, n), (x, n2), e, e2);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef, e2: EventRef| #[trigger]
        logged(c.logs, dev, n, e) && staged_at(c, dev, n) && is_event(d, c, e2) && ref_lt(e2, e)
            && !(#[trigger] event_write_bytes(d, c, e2)).disjoint(
            host_bytes(d, c, e),
        ) implies event_of(d, c, e2).launches.len() > 0 && forall|y: DeviceId| #[trigger]
        parts(d, c, e2).contains(y) ==> knew_or_later(d, c, dev, n, e2, y) by {
        lemma_slot_earlier(d, r, k, dev, n, e, e2);
    }
}

// ---------------------------------------------------------------- Host order
/// A host part a kept call held `Done` for: the cut's case of `r`'s (its op comes before every op
/// of that entry and the later ones, and finished there).
proof fn lemma_host_done(
    d: Deployment,
    r: Run,
    k: nat,
    held: (DeviceId, int),
    n2: int,
    part: Part,
    ops: (int, int),
)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        knew_done(cut(r, k), held.0, held.1, part.0, part.1),
        is_host(d.devices, part.1),
        part.1 == held.0 || complete(
            d,
            cut(r, k),
            cut(r, k).sid,
            done_at(cut(r, k), held.0, held.1),
            part.0,
        ),
        0 <= ops.0 < cut(r, k).trace.ops.len(),
        0 <= ops.1 < cut(r, k).trace.ops.len(),
        op_ref(cut(r, k).trace.ops[ops.0]) == part.0,
        held.1 <= n2,
        logged(cut(r, k).logs, held.0, n2, op_ref(cut(r, k).trace.ops[ops.1])),
    ensures
        ops.0 < ops.1,
        !cut(r, k).trace.ops[ops.0].unfinished.contains(part.1),
{
    let (dev, n) = held;
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_resource_rules_of(d, r);
    reveal(host_order_ok);
    lemma_cut_knew_done(r, k, dev, n, part.0, part.1);
    lemma_cut_complete(d, r, k, dev, n, part.0);
    lemma_cut_op(r, k, ops.0);
    lemma_cut_op(r, k, ops.1);
    let ii = kept(r, k)[ops.0];
    let jj = kept(r, k)[ops.1];
    assert(op_ref(r.trace.ops[ii]) == part.0);
    assert(op_ref(c.trace.ops[ops.1]) == op_ref(r.trace.ops[jj]));
    lemma_cut_logged(r, k, dev, n2, op_ref(r.trace.ops[jj]));
    assert(logged(r.logs, dev, n2, op_ref(r.trace.ops[jj])));
    lemma_kept_order(r, k, ops.0, ops.1);
}

/// A host part a kept call held `Done` for has a finished op in the cut: `r`'s op, which is of an
/// invocation in `0..=k`.
proof fn lemma_host_found(
    d: Deployment,
    r: Run,
    k: nat,
    dev: DeviceId,
    n: int,
    e: EventRef,
    x: DeviceId,
)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        knew_done(cut(r, k), dev, n, e, x),
        is_host(d.devices, x),
    ensures
        exists|i: int|
            0 <= i < cut(r, k).trace.ops.len() && op_ref(#[trigger] cut(r, k).trace.ops[i]) == e
                && !cut(r, k).trace.ops[i].unfinished.contains(x),
{
    reveal(cut);
    lemma_resource_rules_of(d, r);
    reveal(host_order_ok);
    lemma_cut_knew_done(r, k, dev, n, e, x);
    let ii = choose|ii: int|
        0 <= ii < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[ii]) == e
            && !r.trace.ops[ii].unfinished.contains(x);
    assert(r.trace.ops[ii].step == e.step);
    lemma_kept_at(r, k, ii);
    let t = kept_at(r, k, ii);
    lemma_cut_op(r, k, t);
    assert(op_ref(cut(r, k).trace.ops[t]) == e);
}

/// Two kept entries of a host log: the cut's case of `r`'s (the earlier entry's op comes first and
/// finished).
proof fn lemma_host_log(d: Deployment, r: Run, k: nat, h: DeviceId, ns: (int, int), ops: (int, int))
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        is_host(d.devices, h),
        ns.0 < ns.1,
        0 <= ops.0 < cut(r, k).trace.ops.len(),
        0 <= ops.1 < cut(r, k).trace.ops.len(),
        logged(cut(r, k).logs, h, ns.0, op_ref(cut(r, k).trace.ops[ops.0])),
        logged(cut(r, k).logs, h, ns.1, op_ref(cut(r, k).trace.ops[ops.1])),
    ensures
        ops.0 < ops.1,
        !cut(r, k).trace.ops[ops.0].unfinished.contains(h),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_resource_rules_of(d, r);
    reveal(host_order_ok);
    lemma_cut_op(r, k, ops.0);
    lemma_cut_op(r, k, ops.1);
    let ii = kept(r, k)[ops.0];
    let jj = kept(r, k)[ops.1];
    assert(op_ref(c.trace.ops[ops.0]) == op_ref(r.trace.ops[ii]));
    assert(op_ref(c.trace.ops[ops.1]) == op_ref(r.trace.ops[jj]));
    lemma_cut_logged(r, k, h, ns.0, op_ref(r.trace.ops[ii]));
    lemma_cut_logged(r, k, h, ns.1, op_ref(r.trace.ops[jj]));
    lemma_kept_order(r, k, ops.0, ops.1);
}

/// **The cut keeps host order**: each case is about kept entries and kept ops, which keep `r`'s
/// order.
proof fn lemma_cut_host_order(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
    ensures
        host_order_ok(d, cut(r, k)),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    reveal(host_order_ok);
    assert forall|dev: DeviceId, n: int, n2: int, e: EventRef, x: DeviceId, i: int, i2: int|
     #[trigger]
        knew_done(c, dev, n, e, x) && is_host(d.devices, x) && (x == dev || complete(
            d,
            c,
            c.sid,
            done_at(c, dev, n),
            e,
        )) && 0 <= i < c.trace.ops.len() && 0 <= i2 < c.trace.ops.len() && op_ref(
            #[trigger] c.trace.ops[i],
        ) == e && n <= n2 && #[trigger] logged(c.logs, dev, n2, op_ref(c.trace.ops[i2])) implies i
        < i2 && !c.trace.ops[i].unfinished.contains(x) by {
        lemma_host_done(d, r, k, (dev, n), n2, (e, x), (i, i2));
    }
    assert forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId| #[trigger]
        knew_done(c, dev, n, e, x) && is_host(d.devices, x) implies exists|i: int|
        0 <= i < c.trace.ops.len() && op_ref(#[trigger] c.trace.ops[i]) == e
            && !c.trace.ops[i].unfinished.contains(x) by {
        lemma_host_found(d, r, k, dev, n, e, x);
    }
    assert forall|h: DeviceId, n: int, n2: int, i: int, i2: int|
        is_host(d.devices, h) && n < n2 && 0 <= i < c.trace.ops.len() && 0 <= i2 < c.trace.ops.len()
            && #[trigger] logged(c.logs, h, n, op_ref(c.trace.ops[i])) && #[trigger] logged(
            c.logs,
            h,
            n2,
            op_ref(c.trace.ops[i2]),
        ) implies i < i2 && !c.trace.ops[i].unfinished.contains(h) by {
        lemma_host_log(d, r, k, h, (n, n2), (i, i2));
    }
}

/// **The cut keeps the two other facts about host work**: an op waited for in a host log is of an
/// invocation no later than its waiter's, so the cut keeps it, before the waiter; and every part of
/// a kept op stays logged.
proof fn lemma_cut_host_facts(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
    ensures
        host_waits_ran(d, cut(r, k)),
        host_parts_logged(d, cut(r, k)),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_submission_prefix_rules(d, r);
    assert(host_waits_ran(d, c)) by {
        reveal(host_waits_ran);
        assert forall|h: DeviceId, n: int, n2: int, e: EventRef, t2: int|
            is_host(d.devices, h) && n < n2 && 0 <= t2 < c.trace.ops.len() && #[trigger] logged(
                c.logs,
                h,
                n,
                e,
            ) && #[trigger] logged(c.logs, h, n2, op_ref(c.trace.ops[t2])) implies exists|t: int|
            0 <= t < t2 && #[trigger] op_ref(c.trace.ops[t]) == e
                && !c.trace.ops[t].unfinished.contains(h) by {
            lemma_cut_op(r, k, t2);
            let i2 = kept(r, k)[t2];
            lemma_cut_logged(r, k, h, n, e);
            lemma_cut_logged(r, k, h, n2, op_ref(r.trace.ops[i2]));
            assert(logged(r.logs, h, n, e) && logged(r.logs, h, n2, op_ref(r.trace.ops[i2])));
            let i = choose|i: int|
                0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                    && !r.trace.ops[i].unfinished.contains(h);
            assert(r.trace.ops[i].step == e.step);
            lemma_kept_at(r, k, i);
            let t = kept_at(r, k, i);
            lemma_cut_op(r, k, t);
            lemma_kept_order(r, k, t, t2);
            assert(op_ref(c.trace.ops[t]) == e);
        }
    }
    reveal(host_parts_logged);
    assert forall|t: int, x: DeviceId|
        0 <= t < c.trace.ops.len() && #[trigger] parts(d, c, op_ref(c.trace.ops[t])).contains(x)
            && is_host(d.devices, x) implies exists|n: int| #[trigger]
        logged(c.logs, x, n, op_ref(c.trace.ops[t])) by {
        lemma_cut_op(r, k, t);
        let i = kept(r, k)[t];
        let e = op_ref(r.trace.ops[i]);
        lemma_cut_events(d, r, k, e);
        assert(parts(d, r, op_ref(r.trace.ops[i])).contains(x));
        let n = choose|n: int| #[trigger] logged(r.logs, x, n, op_ref(r.trace.ops[i]));
        lemma_logged_kept(d, r, k, x, n, e);
        lemma_cut_logged(r, k, x, n, e);
    }
}

// ---------------------------------------------------------------- The lemma
/// **The cut keeps communicator order, staged uploads, the rule of kept sources, true tokens,
/// staging slots, host order and what host work did.**
pub proof fn lemma_run_prefix_resources_and_host_order(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        comm_ordered(d, cut(r, k)),
        uploads_staged(d, cut(r, k)),
        kept_uploads_ok(d, cut(r, k)),
        tokens_ok(cut(r, k)),
        slots_kept(d, cut(r, k)),
        host_order_ok(d, cut(r, k)),
        host_waits_ran(d, cut(r, k)),
        host_parts_logged(d, cut(r, k)),
{
    lemma_unfinished(d, r, k);
    lemma_cut_comm(d, r, k);
    lemma_cut_uploads(d, r, k);
    kept::lemma_cut_kept(d, r, k);
    lemma_cut_tokens(d, r, k);
    lemma_cut_slots(d, r, k);
    lemma_cut_host_order(d, r, k);
    lemma_cut_host_facts(d, r, k);
}

} // verus!
