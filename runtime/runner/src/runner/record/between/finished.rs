//! **What was seen to finish**: an entry of a log is `finished_at` once an entry of some log knows
//! the `Done` of all that it holds. A `Saw` that holds a ticket's completion makes the ticket's
//! entry one (`noted`); it moves nothing else that a session keeps. Once every ticket of a record
//! was noted, so is every entry of it on a device (`lemma_device_entry_finished`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::kept::{empty_saw, lemma_submissions_logged_saw};
#[cfg(verus_keep_ghost)]
use super::super::listed::{
    lemma_done_listed_saw, lemma_listed_entries, lemma_listed_logged, lemma_listed_saw,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::saw_pushed;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_num, entry_saw, entry_stream, knew, knew_done, logged, Run};

verus! {

// ---------------------------------------------------------------- Owners
/// A device or host keeps its id as the logs grow, and its log only grew.
pub proof fn lemma_owner_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>, owner: LogOwner)
    requires
        grew(s0, s1),
        owner_in(s0, owner),
    ensures
        owner_in(s1, owner) && owner_id(s1, owner) == owner_id(s0, owner),
        log_of(s0, owner).is_prefix_of(log_of(s1, owner)),
{
    reveal(grew);
    match owner {
        LogOwner::Device(d) => {
            assert(same_handle(s0.devices()[d as int].view(), s1.devices()[d as int].view()));
            reveal(same_handle);
        },
        LogOwner::Host(j) => assert(s1.hosts()[j as int].host() == s0.hosts()[j as int].host()),
    }
}

/// The run's logs have the log of each device and host.
pub proof fn lemma_owner_log<B: Backend>(s: Sides<B>, owner: LogOwner)
    requires
        s.inv(),
        owner_in(s, owner),
    ensures
        s.logs().contains_key(owner_id(s, owner)) && s.logs()[owner_id(s, owner)] == log_of(
            s,
            owner,
        ),
{
    s.lemma_logs_are_logs(s.logs());
    reveal(Sides::logs_are);
    match owner {
        LogOwner::Device(d) => assert(s.logs().contains_key(s.devices()[d as int].view().device)),
        LogOwner::Host(j) => assert(s.logs().contains_key(s.hosts()[j as int].host())),
    }
}

/// The logs of a session that ended with nothing submitted grew by nothing.
pub proof fn lemma_grew_ended<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        s0.inv() && s1.inv() && s1.devices() == s0.devices() && s1.hosts() == s0.hosts(),
        s1.arena() == s0.arena() && s1.sid() == s0.sid(),
    ensures
        grew(s0, s1) && same_logs(s0, s1),
{
    lemma_grew_same(s0);
    reveal(grew);
    reveal(same_handle);
}

/// **A slice that went out as one replay stays so** as the logs grow.
pub proof fn lemma_replays_sent_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    placed: Seq<(LogOwner, nat)>,
    at: Seq<RunAt>,
)
    requires
        grew(s0, s1),
        replays_sent(s0, placed, at),
    ensures
        replays_sent(s1, placed, at),
{
    assert forall|owner: LogOwner| #[trigger] owner_in(s0, owner) implies owner_in(s1, owner)
        && log_of(s0, owner).is_prefix_of(log_of(s1, owner)) by {
        reveal(grew);
        match owner {
            LogOwner::Device(d) => assert(s0.devices()[d as int] == s0.devices()[d as int]),
            LogOwner::Host(j) => assert(s0.hosts()[j as int] == s0.hosts()[j as int]),
        }
    }
    lemma_sent_kept((s0, s1), placed, at);
}

// ---------------------------------------------------------------- Entries seen to finish
/// Entry `n` of `owner`'s log holds an occurrence, and entry `by.1` of `by.0`'s log knows the
/// `Done` of each occurrence that it holds.
pub closed spec fn finish_known_by<B: Backend>(
    s: Sides<B>,
    owner: LogOwner,
    n: int,
    by: (LogOwner, int),
) -> bool {
    &&& owner_in(s, owner) && 0 <= n < log_of(s, owner).len() && owner_in(s, by.0) && 0 <= by.1
        < log_of(s, by.0).len()
    &&& exists|e: EventRef| #[trigger] entry_has(log_of(s, owner)[n], e)
    &&& entry_dones(s.sid(), owner_id(s, owner), log_of(s, owner)[n]).subset_of(
        entry_known(log_of(s, by.0)[by.1]),
    )
}

/// Entry `n` of `owner`'s log was seen to finish.
#[verifier::opaque]
pub closed spec fn finished_at<B: Backend>(s: Sides<B>, owner: LogOwner, n: int) -> bool {
    exists|by: (LogOwner, int)| #[trigger] finish_known_by(s, owner, n, by)
}

/// Entry `n` of `owner`'s log, or a later one of the same queue, was seen to finish.
#[verifier::opaque]
pub closed spec fn finished_from<B: Backend>(s: Sides<B>, owner: LogOwner, n: int) -> bool {
    exists|m: int|
        0 <= n <= m && entry_stream(log_of(s, owner)[m]) == entry_stream(log_of(s, owner)[n])
            && #[trigger] finished_at(s, owner, m)
}

/// `finish_known_by`, from its parts, for a prover outside this module.
pub proof fn lemma_known_by<B: Backend>(
    s: Sides<B>,
    owner: LogOwner,
    n: int,
    by: (LogOwner, int),
    e: EventRef,
)
    requires
        owner_in(s, owner) && 0 <= n < log_of(s, owner).len() && owner_in(s, by.0) && 0 <= by.1
            < log_of(s, by.0).len(),
        entry_has(log_of(s, owner)[n], e),
        entry_dones(s.sid(), owner_id(s, owner), log_of(s, owner)[n]).subset_of(
            entry_known(log_of(s, by.0)[by.1]),
        ),
    ensures
        finish_known_by(s, owner, n, by),
{
}

/// `finished_at`, from the entry that knows.
pub proof fn lemma_finished_at<B: Backend>(
    s: Sides<B>,
    owner: LogOwner,
    n: int,
    by: (LogOwner, int),
)
    requires
        finish_known_by(s, owner, n, by),
    ensures
        finished_at(s, owner, n),
{
    reveal(finished_at);
}

/// An entry that was seen to finish counts for every earlier one of its queue.
pub proof fn lemma_finished_from<B: Backend>(s: Sides<B>, owner: LogOwner, n: int, m: int)
    requires
        finished_at(s, owner, m),
        0 <= n <= m && entry_stream(log_of(s, owner)[m]) == entry_stream(log_of(s, owner)[n]),
    ensures
        finished_from(s, owner, n),
{
    reveal(finished_from);
}

/// An entry that was seen to finish stays one as the logs grow.
pub proof fn lemma_finished_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>, owner: LogOwner, n: int)
    requires
        grew(s0, s1),
    ensures
        finished_at(s0, owner, n) ==> finished_at(s1, owner, n),
        finished_from(s0, owner, n) ==> finished_from(s1, owner, n),
{
    lemma_grew_facts(s0, s1);
    assert forall|m: int| #[trigger] finished_at(s0, owner, m) implies finished_at(
        s1,
        owner,
        m,
    ) by {
        reveal(finished_at);
        let by = choose|by: (LogOwner, int)| #[trigger] finish_known_by(s0, owner, m, by);
        lemma_owner_grew(s0, s1, owner);
        lemma_owner_grew(s0, s1, by.0);
        assert(log_of(s1, owner).subrange(0, log_of(s0, owner).len() as int)[m] == log_of(
            s1,
            owner,
        )[m]);
        assert(log_of(s1, by.0).subrange(0, log_of(s0, by.0).len() as int)[by.1] == log_of(
            s1,
            by.0,
        )[by.1]);
        assert(finish_known_by(s1, owner, m, by));
    }
    reveal(finished_from);
    if finished_from(s0, owner, n) {
        let m = choose|m: int|
            0 <= n <= m && entry_stream(log_of(s0, owner)[m]) == entry_stream(log_of(s0, owner)[n])
                && #[trigger] finished_at(s0, owner, m);
        assert(owner_in(s0, owner) && m < log_of(s0, owner).len()) by {
            reveal(finished_at);
        }
        lemma_owner_grew(s0, s1, owner);
        let l = log_of(s1, owner).subrange(0, log_of(s0, owner).len() as int);
        assert(l[m] == log_of(s1, owner)[m] && l[n] == log_of(s1, owner)[n]);
        assert(finished_at(s1, owner, m));
    }
}

/// **In terms of a run** whose logs these are: an entry at or after `n`, on the same queue, holds
/// an occurrence, and some entry knows the `Done` of each that it holds.
pub proof fn lemma_finished_in_run<B: Backend>(s: Sides<B>, r: Run, owner: LogOwner, n: int) -> (m:
    int)
    requires
        s.inv(),
        r.logs == s.logs() && r.sid == s.sid(),
        finished_from(s, owner, n),
    ensures
        0 <= n <= m && entry_stream(r.logs[owner_id(s, owner)][m]) == entry_stream(
            r.logs[owner_id(s, owner)][n],
        ),
        exists|e: EventRef| #[trigger] logged(r.logs, owner_id(s, owner), m, e),
        forall|e: EventRef| #[trigger]
            logged(r.logs, owner_id(s, owner), m, e) ==> exists|x: DeviceId, i: int| #[trigger]
                knew_done(r, x, i, e, owner_id(s, owner)),
{
    reveal(finished_from);
    reveal(finished_at);
    let m = choose|m: int|
        0 <= n <= m && entry_stream(log_of(s, owner)[m]) == entry_stream(log_of(s, owner)[n])
            && #[trigger] finished_at(s, owner, m);
    let by = choose|by: (LogOwner, int)| #[trigger] finish_known_by(s, owner, m, by);
    let dev = owner_id(s, owner);
    lemma_owner_log(s, owner);
    lemma_owner_log(s, by.0);
    let e0 = choose|e: EventRef| #[trigger] entry_has(log_of(s, owner)[m], e);
    assert(logged(r.logs, dev, m, e0));
    assert forall|e: EventRef| #[trigger] logged(r.logs, dev, m, e) implies exists|
        x: DeviceId,
        i: int,
    | #[trigger]
        knew_done(r, x, i, e, dev) by {
        let kn = Know::Done(s.sid(), entry_num(log_of(s, owner)[m]), e, dev);
        assert(entry_dones(s.sid(), dev, log_of(s, owner)[m]).contains(kn)) by {
            reveal(entry_dones);
        }
        assert(knew(r, owner_id(s, by.0), by.1, kn));
        assert(knew_done(r, owner_id(s, by.0), by.1, e, dev)) by {
            reveal(knew_done);
        }
    }
    m
}

// ---------------------------------------------------------------- One Saw
/// **`owner`'s log grew by one `Saw` that names no occurrence and knows exactly the `Done` of entry
/// `n` of the same log**; every other log is as it was.
#[verifier::opaque]
pub closed spec fn noted<B: Backend>(s0: Sides<B>, s1: Sides<B>, owner: LogOwner, n: int) -> bool {
    let (l0, l1) = (log_of(s0, owner), log_of(s1, owner));
    &&& s0.inv() && s1.inv() && same_owners(s0, s1) && owner_in(s0, owner) && 0 <= n < l0.len()
    &&& l1 == l0.push(l1.last()) && l1.last() is Saw && entry_saw(l1.last()) == ISet::<
        EventRef,
    >::empty()
    &&& entry_known(l1.last()) == entry_dones(s0.sid(), owner_id(s0, owner), l0[n])
    &&& forall|r2: LogOwner| #[trigger]
        owner_in(s0, r2) && r2 != owner ==> log_of(s1, r2) == log_of(s0, r2)
}

/// What a call knows that holds one completion alone.
proof fn lemma_known_alone(ds: ISet<Know>)
    ensures
        known_of(Seq::empty(), seq![ds]) == ds,
{
    broadcast use vstd::iset::group_iset_lemmas;

    reveal(known_of);
    let one = seq![ds];
    assert(known_of(Seq::empty(), one) =~= ds) by {
        assert forall|k: Know| ds.contains(k) implies known_of(Seq::empty(), one).contains(k) by {
            assert(one[0].contains(k));
        }
    }
}

/// **`Sides::saw` with the completion `c` of ticket `t` notes the ticket's entry**, whose place it
/// gives. The premises are what the call promises.
pub proof fn lemma_noted_ticket<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    t: (usize, B::Ticket),
    at: EventRef,
    c: B::Completed,
) -> (n: int)
    requires
        s0.inv() && s1.inv() && ticket_in(s0, t, at, false) && dones_of(tokens(&t.1), dones(&c)),
        s1.arena() == s0.arena() && s1.sid() == s0.sid() && s1.hosts() == s0.hosts(),
        s1.devices().len() == s0.devices().len(),
        forall|d2: int|
            0 <= d2 < s0.devices().len() && d2 != t.0 ==> #[trigger] s1.devices()[d2]
                == s0.devices()[d2],
        same_handle(s0.devices()[t.0 as int].view(), s1.devices()[t.0 as int].view()),
        saw_pushed(
            run_log(s0.devices()[t.0 as int].view()),
            run_log(s1.devices()[t.0 as int].view()),
            seq![dones(&c)],
        ),
    ensures
        noted(s0, s1, LogOwner::Device(t.0), n),
        is_ticket_of_entry(s0, t, n),
{
    reveal(ticket_in);
    reveal(same_handle);
    let n = choose|n: int| #[trigger] is_entry(s0, t, at, false, n);
    let v = s0.devices()[t.0 as int].view();
    lemma_dones_of_entry(s0.sid(), v.device, run_log(v)[n], dones(&c));
    lemma_known_alone(dones(&c));
    reveal(saw_pushed);
    reveal(noted);
    let owner = LogOwner::Device(t.0);
    assert(log_of(s1, owner) == log_of(s0, owner).push(log_of(s1, owner).last()));
    assert forall|r2: LogOwner| #[trigger] owner_in(s0, r2) && r2 != owner implies log_of(s1, r2)
        == log_of(s0, r2) by {
        match r2 {
            LogOwner::Device(d2) => assert(s1.devices()[d2 as int] == s0.devices()[d2 as int]),
            LogOwner::Host(j) => {},
        }
    }
    n
}

/// **`Sides::host_saw` with the `Done` of entry `n` of host `j`'s log notes that entry.** The
/// premises are what the call promises.
pub proof fn lemma_noted_host<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    j: usize,
    n: int,
    held: Seq<&Done>,
)
    requires
        s0.inv() && s1.inv() && j < s0.hosts().len() && 0 <= n < s0.hosts()[j as int].log().len(),
        dones_of_session(held, s0.sid()) && held.len() == 1 && held[0].tokens() == entry_dones(
            s0.sid(),
            s0.hosts()[j as int].host(),
            s0.hosts()[j as int].log()[n],
        ),
        s1.arena() == s0.arena() && s1.sid() == s0.sid() && s1.devices() == s0.devices(),
        s1.hosts().len() == s0.hosts().len(),
        forall|j2: int|
            0 <= j2 < s0.hosts().len() && j2 != j ==> #[trigger] s1.hosts()[j2] == s0.hosts()[j2],
        s1.hosts()[j as int].host() == s0.hosts()[j as int].host(),
        s1.hosts()[j as int].log() == s0.hosts()[j as int].log().push(
            s1.hosts()[j as int].log().last(),
        ),
        s1.hosts()[j as int].log().last() == (Submission::Saw {
            refs: ISet::empty(),
            num: entry_num(s1.hosts()[j as int].log().last()),
            known: held_known(Seq::empty(), held),
        }),
    ensures
        noted(s0, s1, LogOwner::Host(j), n),
{
    let owner = LogOwner::Host(j);
    let none: Seq<&coral_runtime_submission::tokens::Submitted> = Seq::empty();
    lemma_known_alone(held[0].tokens());
    assert(done_sets(held) =~= seq![held[0].tokens()]);
    crate::runner::sides::lemma_held_of_elim(held, s0.sid(), 0);
    coral_runtime_plugin::plugin::held::lemma_held(
        none,
        held,
        s0.sid(),
        Seq::<ISet<Know>>::empty(),
        done_sets(held),
    );
    reveal(noted);
    reveal(same_handle);
    assert forall|r2: LogOwner| #[trigger] owner_in(s0, r2) && r2 != owner implies log_of(s1, r2)
        == log_of(s0, r2) by {
        match r2 {
            LogOwner::Device(d2) => {},
            LogOwner::Host(j2) => assert(s1.hosts()[j2 as int] == s0.hosts()[j2 as int]),
        }
    }
}

/// **A `Saw` keeps what a session keeps**: the next record may come, the list is what the logs
/// hold, and the entry it knows of was seen to finish, if it holds an occurrence.
pub proof fn lemma_noted<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    next: (Option<SeenEnd>, nat),
    at: (LogOwner, int),
)
    requires
        noted(s.0, s.1, at.0, at.1),
        ready_for_record(s.0, next.0, next.1) && s.1.live(),
        listed(k, s.0, l, d),
        exists|e: EventRef| #[trigger] entry_has(log_of(s.0, at.0)[at.1], e),
    ensures
        grew(s.0, s.1) && ready_for_record(s.1, next.0, next.1) && listed(k, s.1, l, d)
            && finished_at(s.1, at.0, at.1),
{
    let (s0, s1) = s;
    let (owner, n) = at;
    lemma_noted_grew(s0, s1, owner, n);
    reveal(noted);
    let (l0, l1) = (log_of(s0, owner), log_of(s1, owner));
    let e0 = record_start(next.1);
    assert(ready_for_record(s1, next.0, next.1)) by {
        reveal(ready_for_record);
        lemma_sets_grew(s0, s1, seen_sets(next.0), next.1, next.1);
        crate::runner::sides::lemma_saw_before(l1.last(), e0);
        assert forall|d2: int| 0 <= d2 < s1.devices().len() implies s1.next_on_device(d2, e0) by {
            assert(s0.next_on_device(d2, e0));
            let r2 = LogOwner::Device(d2 as usize);
            s0.lemma_counts();
            assert(owner_in(s0, r2) && log_of(s1, r2) == run_log(s1.devices()[d2].view()));
            if r2 == owner {
                lemma_before_push(l0, l1.last(), e0);
            }
        }
        assert forall|j: int| 0 <= j < s1.hosts().len() implies s1.next_on_host(j, e0) by {
            assert(s0.next_on_host(j, e0));
            let r2 = LogOwner::Host(j as usize);
            s0.lemma_counts();
            assert(owner_in(s0, r2) && log_of(s1, r2) == s1.hosts()[j].log());
            if r2 == owner {
                lemma_before_push(l0, l1.last(), e0);
            }
        }
    }
    assert(owner_id(s1, owner) == owner_id(s0, owner)) by {
        lemma_owner_grew(s0, s1, owner);
    }
    assert(l1[n] == l0[n]);
    assert(empty_saw(s1, owner, l0.len() as int)) by {
        reveal(empty_saw);
        assert(l1[l0.len() as int] == l1.last());
    }
    lemma_listed_saw(k, s, l, d, owner);
    lemma_finished_at(s1, owner, n, (owner, l0.len() as int));
}

/// Noting an entry only makes the logs grow.
pub proof fn lemma_noted_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>, owner: LogOwner, n: int)
    requires
        noted(s0, s1, owner, n),
    ensures
        grew(s0, s1),
{
    reveal(noted);
    reveal(grew);
    s0.lemma_counts();
    assert forall|r2: LogOwner| #[trigger] owner_in(s0, r2) implies log_of(s0, r2).is_prefix_of(
        log_of(s1, r2),
    ) by {
        assert(log_of(s1, r2).subrange(0, log_of(s0, r2).len() as int) =~= log_of(s0, r2));
    }
    assert forall|d: int| 0 <= d < s0.devices().len() implies run_log(
        (#[trigger] s0.devices()[d]).view(),
    ).is_prefix_of(run_log(s1.devices()[d].view())) by {
        assert(owner_in(s0, LogOwner::Device(d as usize)));
    }
    assert forall|j: int| 0 <= j < s0.hosts().len() implies (
    #[trigger] s0.hosts()[j]).log().is_prefix_of(s1.hosts()[j].log()) by {
        assert(owner_in(s0, LogOwner::Host(j as usize)));
    }
}

/// The slots' evidence is still of the list after a `Saw`.
pub proof fn lemma_evidence_noted<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    at: (LogOwner, int),
    sl: Seq<TransferSlots<B>>,
    seen: Option<SeenEnd>,
)
    requires
        noted(s.0, s.1, at.0, at.1),
        listed(k, s.0, l, d),
        evidence_listed(s.0, sl, l.0, l.1) && seen_listed(s.0, seen, l.0, l.1),
    ensures
        evidence_listed(s.1, sl, l.0, l.1) && seen_listed(s.1, seen, l.0, l.1),
{
    reveal(noted);
    reveal(evidence_listed);
    assert forall|dv: int, jj: int|
        0 <= dv < sl.len() && 0 <= jj < sl[dv].stage@.len() implies #[trigger] stage_listed(
        s.1,
        sl[dv].stage@[jj],
        l.0,
        l.1,
    ) by {
        assert(stage_listed(s.0, sl[dv].stage@[jj], l.0, l.1));
        if let Some(c) = sl[dv].stage@[jj].last@ {
            lemma_done_listed_saw(k, s, l, d, at.0, c.done().tokens());
        }
    }
    assert forall|dv: int, jj: int|
        0 <= dv < sl.len() && 0 <= jj < sl[dv].reads@.len() implies #[trigger] box_listed(
        s.1,
        sl[dv].reads@[jj],
        l.0,
        l.1,
    ) by {
        assert(box_listed(s.0, sl[dv].reads@[jj], l.0, l.1));
        if let Some(dd) = sl[dv].reads@[jj].last@ {
            lemma_done_listed_saw(k, s, l, d, at.0, dd.tokens());
        }
    }
    if let Some(dd) = seen {
        lemma_done_listed_saw(k, s, l, d, at.0, dd.tokens());
    }
}

/// The kept slots' evidence stays listed over a `Saw`, as `lemma_evidence_noted`.
pub proof fn lemma_kept_listed_noted<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    at: (LogOwner, int),
)
    requires
        listed(k, s.0, l, d),
        noted(s.0, s.1, at.0, at.1),
    ensures
        forall|z: TrackedHostCacheSlot<B>|
            one_listed(s.0, z, l.0, l.1) ==> #[trigger] one_listed(s.1, z, l.0, l.1),
        forall|sl: Seq<TransferSlots<B>>|
            all_host_cache_evidence_listed(s.0, sl, l.0, l.1)
                ==> #[trigger] all_host_cache_evidence_listed(s.1, sl, l.0, l.1),
{
    reveal(noted);
    assert forall|ts: ISet<Know>| done_listed(s.0, l.0, l.1, ts) implies #[trigger] done_listed(
        s.1,
        l.0,
        l.1,
        ts,
    ) by {
        lemma_done_listed_saw(k, s, l, d, at.0, ts);
    }
    kept_rest::lemma_listed_if(s, l.0, l.1, l.0, l.1);
}

// ---------------------------------------------------------------- The tickets of a record
/// `t` is the ticket of entry `n` of its device's log.
pub closed spec fn is_ticket_of_entry<B: Backend>(
    s: Sides<B>,
    t: (usize, B::Ticket),
    n: int,
) -> bool {
    let v = s.devices()[t.0 as int].view();
    (t.0 as int) < s.devices().len() && 0 <= n < run_log(v).len() && tokens(&t.1) == entry_tokens(
        s.sid(),
        v.device,
        run_log(v)[n],
    )
}

/// The entry of ticket `t` was seen to finish.
#[verifier::opaque]
pub closed spec fn ticket_seen<B: Backend>(s: Sides<B>, t: (usize, B::Ticket)) -> bool {
    exists|n: int| #[trigger]
        is_ticket_of_entry(s, t, n) && finished_at(s, LogOwner::Device(t.0), n)
}

/// **The `Saw` of a ticket's completion**: what a session keeps stays, and the ticket's entry was
/// seen to finish.
pub proof fn lemma_ticket_noted<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    next: (Option<SeenEnd>, nat),
    t: (usize, B::Ticket),
    at: (EventRef, int),
)
    requires
        ticket_in(s.0, t, at.0, false) && is_ticket_of_entry(s.0, t, at.1),
        noted(s.0, s.1, LogOwner::Device(t.0), at.1),
        ready_for_record(s.0, next.0, next.1) && s.1.live(),
        listed(k, s.0, l, d),
    ensures
        grew(s.0, s.1) && ready_for_record(s.1, next.0, next.1) && listed(k, s.1, l, d)
            && ticket_seen(s.1, t),
{
    let n = at.1;
    let log = run_log(s.0.devices()[t.0 as int].view());
    assert(entry_has(log[n], at.0)) by {
        lemma_ticket_has(s.0, t, at.0, n);
    }
    assert(log_of(s.0, LogOwner::Device(t.0))[n] == log[n]);
    lemma_noted(k, s, l, d, next, (LogOwner::Device(t.0), n));
    lemma_ticket_at_grew(s.0, s.1, t, n);
    reveal(ticket_seen);
}

/// The entry that a ticket names holds the ticket's occurrences.
proof fn lemma_ticket_has<B: Backend>(s: Sides<B>, t: (usize, B::Ticket), at: EventRef, n: int)
    requires
        ticket_in(s, t, at, false),
        is_ticket_of_entry(s, t, n),
    ensures
        entry_has(run_log(s.devices()[t.0 as int].view())[n], at),
{
    reveal(ticket_in);
    reveal(entry_tokens);
    let v = s.devices()[t.0 as int].view();
    let m = choose|m: int| #[trigger] is_entry(s, t, at, false, m);
    let kn = Know::Submitted(s.sid(), entry_num(run_log(v)[m]), at, v.device);
    assert(entry_tokens(s.sid(), v.device, run_log(v)[m]).contains(kn));
    assert(entry_tokens(s.sid(), v.device, run_log(v)[n]).contains(kn));
}

/// The entry of ticket `t` holds the ticket's occurrence, in terms of `log_of`.
pub proof fn lemma_ticket_has_entry<B: Backend>(
    s: Sides<B>,
    t: (usize, B::Ticket),
    at: EventRef,
    n: int,
)
    requires
        ticket_in(s, t, at, false),
        is_ticket_of_entry(s, t, n),
    ensures
        entry_has(log_of(s, LogOwner::Device(t.0))[n], at),
{
    lemma_ticket_has(s, t, at, n);
}

/// The ticket of a readback of record `k` is one of its tickets.
pub proof fn lemma_read_of_record<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    f: DeviceTickets<B>,
    j: int,
)
    requires
        flying_ok(s, k, ws, f),
        0 <= j < f.reads@.len(),
    ensures
        of_record(s, k, f.reads@[j]),
{
    lemma_record_tickets(s, k, ws, f);
    let at = occurrence(k, ws[listed_events(ws, true, ws.len() as int)[j] as int]);
    lemma_is_readback_ticket(
        s,
        f.reads@[j],
        at,
        ws[listed_events(ws, true, ws.len() as int)[j] as int].work->Read_dst,
    );
    reveal(ticket_in);
    reveal(of_record);
    let n = choose|n: int| #[trigger] is_entry(s, f.reads@[j], at, true, n);
    assert(is_entry(s, f.reads@[j], at, false, n));
    assert(ticket_in(s, f.reads@[j], at, false));
}

proof fn lemma_ticket_at_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>, t: (usize, B::Ticket), n: int)
    requires
        is_ticket_of_entry(s0, t, n),
        grew(s0, s1),
    ensures
        is_ticket_of_entry(s1, t, n),
{
    lemma_grew_facts(s0, s1);
    let owner = LogOwner::Device(t.0);
    lemma_owner_grew(s0, s1, owner);
    assert(log_of(s1, owner).subrange(0, log_of(s0, owner).len() as int)[n] == log_of(
        s1,
        owner,
    )[n]);
}

/// A ticket whose entry was seen to finish stays one as the logs grow.
pub proof fn lemma_ticket_seen_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>, t: (usize, B::Ticket))
    requires
        ticket_seen(s0, t),
        grew(s0, s1),
    ensures
        ticket_seen(s1, t),
{
    reveal(ticket_seen);
    let n = choose|n: int| #[trigger]
        is_ticket_of_entry(s0, t, n) && finished_at(s0, LogOwner::Device(t.0), n);
    lemma_ticket_at_grew(s0, s1, t, n);
    lemma_finished_grew(s0, s1, LogOwner::Device(t.0), n);
}

/// Every ticket of a record was noted, those of its copies into kept slots and out of them too.
// verus-lint: allow(no-new-open-spec): opaque: four quantifiers of one form; the loop that notes them shows it
#[verifier::opaque]
pub open spec fn all_tickets_seen<B: Backend>(s: Sides<B>, f: DeviceTickets<B>) -> bool {
    &&& forall|j: int| 0 <= j < f.uploads@.len() ==> ticket_seen(s, #[trigger] f.uploads@[j])
    &&& forall|j: int| 0 <= j < f.lasts@.len() ==> ticket_seen(s, #[trigger] f.lasts@[j])
    &&& forall|j: int| 0 <= j < f.reads@.len() ==> ticket_seen(s, #[trigger] f.reads@[j])
    &&& forall|j: int| 0 <= j < f.kept@.len() ==> ticket_seen(s, #[trigger] f.kept@[j])
}

/// The last event before `m` on the device or host of event `i`, which is `i` or a later one.
pub(super) proof fn lemma_last_on_owner(ws: Seq<EventWork>, i: int, m: int) -> (j: int)
    requires
        0 <= i < m <= ws.len(),
    ensures
        i <= j < m && ws[j].owner == ws[i].owner,
        forall|j2: int| j < j2 < m ==> (#[trigger] ws[j2]).owner != ws[i].owner,
    decreases m,
{
    if ws[m - 1].owner == ws[i].owner {
        m - 1
    } else {
        lemma_last_on_owner(ws, i, m - 1)
    }
}

/// Two entries of one log that hold occurrences in order stand in that order.
pub proof fn lemma_places_in_order<B: Backend>(
    s: Sides<B>,
    owner: LogOwner,
    m: (int, int),
    e: (EventRef, EventRef),
)
    requires
        s.inv() && owner_in(s, owner),
        0 <= m.0 < log_of(s, owner).len() && 0 <= m.1 < log_of(s, owner).len(),
        entry_has(log_of(s, owner)[m.0], e.0) && entry_has(log_of(s, owner)[m.1], e.1),
        e.0 == e.1 || ref_lt(e.0, e.1),
    ensures
        m.0 <= m.1,
{
    lemma_owner_log(s, owner);
    s.lemma_logs_are_logs(s.logs());
    s.lemma_logs_ops(s.logs());
    if m.1 < m.0 {
        let l = s.logs()[owner_id(s, owner)];
        assert(entry_has(l[m.1], e.1) && entry_has(l[m.0], e.0));
        assert(ref_lt(e.1, e.0));
    }
}

/// **A record keeps to one queue of each GPU**: its items there are all copies into kept slots or
/// out of them, or none is (`queue_of`).
#[verifier::opaque]
pub closed spec fn one_queue_each(ws: Seq<EventWork>) -> bool {
    forall|i: int, j: int|
        0 <= i < ws.len() && 0 <= j < ws.len() && (#[trigger] ws[i]).owner is Device && (
        #[trigger] ws[j]).owner == ws[i].owner ==> is_host_cache_copy(ws[i].work)
            == is_host_cache_copy(ws[j].work)
}

/// A record keeps to one queue of each GPU when all its items on GPUs are copies into kept slots or
/// out of them, or none is.
pub proof fn lemma_one_queue_each(ws: Seq<EventWork>, kept: bool)
    requires
        forall|i: int|
            0 <= i < ws.len() && (#[trigger] ws[i]).owner is Device ==> (ws[i].work is Keep
                || ws[i].work is RestoreCopy) == kept,
    ensures
        one_queue_each(ws),
{
    reveal(one_queue_each);
}

/// Two items on one GPU of a record that keeps to one queue of each GPU are on one queue.
pub proof fn lemma_one_queue_at(uses_copy_stream: bool, ws: Seq<EventWork>, i: int, j: int)
    requires
        one_queue_each(ws),
        0 <= i < ws.len() && 0 <= j < ws.len(),
        ws[i].owner is Device && ws[j].owner == ws[i].owner,
    ensures
        queue_of(uses_copy_stream, ws[i].work) == queue_of(uses_copy_stream, ws[j].work),
{
    reveal(one_queue_each);
}

/// Control: a record with a copy and a launch on one GPU is refused. Its last event there is on
/// another queue than one of the two, so that event's ticket says nothing of that one.
proof fn lemma_mixed_record_refused(ws: Seq<EventWork>, i: int, j: int)
    requires
        0 <= i < ws.len() && 0 <= j < ws.len(),
        ws[i].owner is Device && ws[j].owner == ws[i].owner,
        ws[i].work is Keep && ws[j].work is Launch,
    ensures
        !one_queue_each(ws),
{
    reveal(one_queue_each);
}

/// **Once every ticket of record `q` was noted, each of its entries on a device was seen to finish,
/// or a later one on its queue was**: each device's last event has a ticket, and it is on the queue
/// of all the record's entries there (`one_queue_each`).
pub proof fn lemma_device_entry_finished<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    q: int,
    f: DeviceTickets<B>,
    i: int,
)
    requires
        s.inv() && listed(k, s, l, d),
        0 <= q < l.0.len() && l.0[q].placed.len() == l.0[q].ws.len(),
        flying_ok(s, q as nat, l.0[q].ws, f) && all_tickets_seen(s, f),
        one_queue_each(l.0[q].ws),
        0 <= i < l.0[q].ws.len() && l.0[q].ws[i].owner is Device,
    ensures
        finished_from(s, l.0[q].placed[i].0, l.0[q].placed[i].1 as int),
{
    let (ws, placed) = (l.0[q].ws, l.0[q].placed);
    let owner = ws[i].owner;
    let j = lemma_last_on_owner(ws, i, ws.len() as int);
    let at = occurrence(q as nat, ws[j]);
    lemma_listed_logged(k, s, l, d);
    lemma_listed_entries(k, s, l, d);
    assert(l.0[q].k == q) by {
        reveal(submissions_numbered);
    }
    lemma_submission_logged(s, l.0, q, i);
    lemma_submission_logged(s, l.0, q, j);
    assert(has_ticket(s, f, owner->Device_0, at)) by {
        reveal(flying_ok);
        reveal(last_events_have_tickets);
        assert(ws[j] == ws[j]);
    }
    let t = lemma_ticket_of_device(s, f, owner->Device_0, at);
    reveal(ticket_seen);
    let n = choose|n: int| #[trigger]
        is_ticket_of_entry(s, t, n) && finished_at(s, LogOwner::Device(t.0), n);
    lemma_ticket_has(s, t, at, n);
    lemma_places_in_order(s, owner, (placed[j].1 as int, n), (at, at));
    if i != j {
        assert(ref_lt(occurrence(q as nat, ws[i]), at)) by {
            assert(events_in_order(l.0[q].k, l.0[q].ws));
        }
    }
    lemma_places_in_order(
        s,
        owner,
        (placed[i].1 as int, placed[j].1 as int),
        (occurrence(q as nat, ws[i]), at),
    );
    // The ticket's entry is that last event's, which is on the queue of event i.
    lemma_places_in_order(s, owner, (n, placed[j].1 as int), (at, at));
    assert(is_host_cache_copy(ws[i].work) == is_host_cache_copy(ws[j].work)) by {
        reveal(one_queue_each);
    }
    lemma_finished_from(s, owner, placed[i].1 as int, n);
}

/// The ticket that a device's last event has, which was noted.
proof fn lemma_ticket_of_device<B: Backend>(
    s: Sides<B>,
    f: DeviceTickets<B>,
    d: usize,
    at: EventRef,
) -> (t: (usize, B::Ticket))
    requires
        has_ticket(s, f, d, at),
        all_tickets_seen(s, f),
    ensures
        t.0 == d && ticket_in(s, t, at, false) && ticket_seen(s, t),
{
    reveal(all_tickets_seen);
    if exists|j: int|
        0 <= j < f.lasts@.len() && f.lasts@[j].0 == d && #[trigger] ticket_in(
            s,
            f.lasts@[j],
            at,
            false,
        ) {
        let j = choose|j: int|
            0 <= j < f.lasts@.len() && f.lasts@[j].0 == d && #[trigger] ticket_in(
                s,
                f.lasts@[j],
                at,
                false,
            );
        f.lasts@[j]
    } else if exists|j: int|
        0 <= j < f.uploads@.len() && f.uploads@[j].0 == d && #[trigger] ticket_in(
            s,
            f.uploads@[j],
            at,
            false,
        ) {
        let j = choose|j: int|
            0 <= j < f.uploads@.len() && f.uploads@[j].0 == d && #[trigger] ticket_in(
                s,
                f.uploads@[j],
                at,
                false,
            );
        f.uploads@[j]
    } else if exists|j: int|
        0 <= j < f.kept@.len() && f.kept@[j].0 == d && #[trigger] ticket_in(
            s,
            f.kept@[j],
            at,
            false,
        ) {
        let j = choose|j: int|
            0 <= j < f.kept@.len() && f.kept@[j].0 == d && #[trigger] ticket_in(
                s,
                f.kept@[j],
                at,
                false,
            );
        f.kept@[j]
    } else {
        let j = choose|j: int|
            0 <= j < f.reads@.len() && f.reads@[j].0 == d && #[trigger] ticket_in(
                s,
                f.reads@[j],
                at,
                false,
            );
        f.reads@[j]
    }
}

/// Every event of a listed record is a host unit or is on a device.
pub proof fn lemma_work_owners<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    q: int,
)
    requires
        listed(k, s, l, d),
        0 <= q < l.0.len(),
    ensures
        forall|i: int|
            0 <= i < l.0[q].ws.len() ==> (#[trigger] l.0[q].ws[i]).work is Host
                || l.0[q].ws[i].owner is Device,
{
    super::super::listed::lemma_listed_fit(k, s, l, d, q);
}

// ---------------------------------------------------------------- What the calls ask
/// **What `Sides::saw` asks of the completion `c` of ticket `t`**, alone in the call's hands.
pub proof fn lemma_may_note<B: Backend>(
    s: Sides<B>,
    seen: Option<SeenEnd>,
    k: nat,
    t: (usize, B::Ticket),
    at: EventRef,
    held: Seq<&B::Completed>,
)
    requires
        ready_for_record(s, seen, k),
        ticket_in(s, t, at, false),
        held.len() == 1 && dones_of(tokens(&t.1), dones(held[0])),
    ensures
        held[0].done().sid() == s.sid() && held[0].done().dev()
            == s.devices()[t.0 as int].view().device,
        known_named(s.logs(), s.sid(), known_of(Seq::empty(), done_sets(held))),
        done_sets(held) == seq![dones(held[0])],
{
    let c = held[0];
    let dev = s.devices()[t.0 as int].view().device;
    lemma_ticket_done(s, seen, k, t, at, false, *c);
    lemma_ticket_here(s, t, at, false);
    assert(done_sets(held) =~= seq![dones(c)]);
    lemma_known_alone(dones(c));
    assert(known_named(s.logs(), s.sid(), dones(c))) by {
        reveal(sets_ok);
        assert(last_sets::<B>(Some(*c)) =~= seq![c.done().tokens()]);
        assert(last_sets::<B>(Some(*c))[0] == dones(c));
    }
    assert(c.done().dev() == dev) by {
        reveal(done_has);
        reveal(Done::tokens);
    }
}

/// **What `Sides::host_saw` asks of the `Done` of entry `n` of host `j`**, when the call holds
/// nothing else.
pub proof fn lemma_may_note_host<B: Backend>(s: Sides<B>, j: usize, n: int, held: Seq<&Done>)
    requires
        s.inv() && j < s.hosts().len() && 0 <= n < s.hosts()[j as int].log().len()
            && s.hosts()[j as int].log()[n] is Op,
        held.len() == 1 && held[0].tokens() == entry_dones(
            s.sid(),
            s.hosts()[j as int].host(),
            s.hosts()[j as int].log()[n],
        ),
    ensures
        dones_of_session(held, s.sid()),
        held[0].dev() == s.hosts()[j as int].host(),
        known_named(s.logs(), s.sid(), held_known(Seq::empty(), held)),
{
    let (host, log, d) = (s.hosts()[j as int].host(), s.hosts()[j as int].log(), held[0]);
    let none: Seq<&coral_runtime_submission::tokens::Submitted> = Seq::empty();
    lemma_owner_log(s, LogOwner::Host(j));
    lemma_entry_named(s.logs(), s.sid(), host, n);
    let kn = Know::Done(s.sid(), entry_num(log[n]), log[n]->Op_at, host);
    assert(entry_has(log[n], log[n]->Op_at)) by {
        reveal(entry_has);
    }
    assert(d.tokens().contains(kn)) by {
        reveal(entry_dones);
    }
    assert(d.sid() == s.sid() && d.dev() == host) by {
        reveal(Done::tokens);
    }
    lemma_held_of(held, s.sid());
    lemma_known_alone(d.tokens());
    assert(done_sets(held) =~= seq![d.tokens()]);
    coral_runtime_plugin::plugin::held::lemma_held(
        none,
        held,
        s.sid(),
        Seq::<ISet<Know>>::empty(),
        done_sets(held),
    );
}

/// The hosts that only read are as far as they were after a `Saw`, which names no occurrence.
pub proof fn lemma_noted_readers<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    owner: LogOwner,
    n: int,
    e: EventRef,
)
    requires
        noted(s0, s1, owner, n),
        readers_before(s0, e),
    ensures
        readers_before(s1, e),
{
    lemma_noted_grew(s0, s1, owner, n);
    reveal(noted);
    s0.lemma_counts();
    assert forall|j: int| #[trigger]
        host_only_reads(s0, j) && s0.next_on_host(j, e) implies s1.next_on_host(j, e) by {
        lemma_only_reads(s0, j);
        let r2 = LogOwner::Host(j as usize);
        let (l0, l1) = (s0.hosts()[j].log(), s1.hosts()[j].log());
        assert(owner_in(s0, r2) && log_of(s1, r2) == l1 && log_of(s0, r2) == l0);
        if r2 == owner {
            crate::runner::sides::lemma_saw_before(l1.last(), e);
            lemma_before_push(l0, l1.last(), e);
        }
    }
    lemma_readers_step(s0, s1, e, e);
}

/// The listed readbacks are the readbacks before `n`, each of them.
pub proof fn lemma_reads_listed(ws: Seq<EventWork>, n: int)
    requires
        0 <= n <= ws.len(),
    ensures
        forall|j: int|
            0 <= j < listed_events(ws, true, n).len() ==> (#[trigger] listed_events(ws, true, n)[j])
                < n && ws[listed_events(ws, true, n)[j] as int].work is Read,
        forall|i: int|
            0 <= i < n && (#[trigger] ws[i]).work is Read ==> listed_events(ws, true, n).contains(
                i as nat,
            ),
    decreases n,
{
    if n > 0 {
        lemma_reads_listed(ws, n - 1);
        let (a, b) = (listed_events(ws, true, n - 1), listed_events(ws, true, n));
        assert forall|i: int| 0 <= i < n && (#[trigger] ws[i]).work is Read implies b.contains(
            i as nat,
        ) by {
            if i < n - 1 {
                let j = choose|j: int| 0 <= j < a.len() && a[j] == i as nat;
                assert(b[j] == a[j]);
            } else {
                assert(b[b.len() - 1] == i as nat);
            }
        }
    }
}

/// **An outbox whose read was logged** still fits its device for the next record, and its evidence
/// is of the list.
pub proof fn lemma_box_noted<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    at: (LogOwner, int),
    x: (Outbox<B>, int, nat),
)
    requires
        noted(s.0, s.1, at.0, at.1),
        listed(k, s.0, l, d),
        0 <= x.1 < s.0.devices().len(),
        box_ok(s.0, x.1, x.0, x.2) && box_listed(s.0, x.0, l.0, l.1),
    ensures
        box_ok(s.1, x.1, x.0, x.2) && box_listed(s.1, x.0, l.0, l.1),
{
    let (y, dev, next) = x;
    lemma_noted_grew(s.0, s.1, at.0, at.1);
    lemma_grew_facts(s.0, s.1);
    reveal(box_ok);
    lemma_slot_grew(s.0, s.1, dev, B::slot(&y.slot), false);
    lemma_sets_grew(s.0, s.1, box_sets(y.last@), next, next);
    if let Some(dd) = y.last@ {
        reveal(noted);
        lemma_done_listed_saw(k, s, l, d, at.0, dd.tokens());
    }
}

} // verus!
