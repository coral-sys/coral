//! **Every entry of every log is one that a record's submission placed**, and says what that
//! record's event holds (`entries_placed`). The core's rules about submitted entries
//! (`submitted_launches_ok` and `uploads_staged`) read every entry of every log; one record's
//! `submit_record` speaks only of the entries that it placed (`placed_ok`, `entries_match_events`).
//! The session keeps, for every record that it submitted, what the submission was given and did
//! (`InvocationSubmission`), and every host read (`LoggedHostRead`); a log only grows (`grew_by`),
//! so every entry stays one of those.
//!
//! The submitter's rules are built from this (rows 1 to 14, 16 and 20 read it), so it uses no trust
//! assumption about a device and none of `device_respects_waits`, `completion_reports_truthful`,
//! `device_ran_logged_calls`, `device_trace_wf_ok`, `device_safe`, `device_ok`: only the logs, the
//! runner's contracts (`placed_ok`, `entries_match_events`, the host read's ensures) and the
//! session's list.
use super::*;
#[cfg(verus_keep_ghost)]
use super::replayed::lemma_replay_says_grows;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::read_sent;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::entry_saw;
use coral_spec::execution::run::EventRef;
use coral_spec::execution::memory::DeviceId;
use coral_runtime_plugin::plugin::backend::DevRange;

verus! {

/// What one invocation's submission was given and did: the invocation's number, frame and work
/// list, where each event's entry went, what each event's call held and what each event left in its
/// slot.
pub ghost struct InvocationSubmission<'a> {
    /// The record's number.
    pub k: nat,
    /// The record's frame.
    pub frame: InvocationFrame,
    /// The record's work list.
    pub ws: Seq<EventWork<'a>>,
    /// Where each event's entry went.
    pub placed: Seq<(LogOwner, nat)>,
    /// What each event's call held.
    pub held: Seq<HeldSets>,
    /// What each event left on record for its slot: a host unit's slot bytes, the bytes that a copy
    /// out of a kept slot staged; empty for others.
    pub left: SlotBytesLeft,
}

/// What one host read did: the host it ran on, its entry's place there, the occurrence it is, and
/// the code of its call.
pub ghost struct LoggedHostRead {
    /// The host.
    pub j: usize,
    /// Its entry's place in that host's log.
    pub n: nat,
    /// The occurrence.
    pub at: EventRef,
    /// The code of the read's call, which its entry holds (`read_sent`): the digest of the plan's
    /// launch (`reads_planned`), not the bytes that were read.
    pub code: Seq<u8>,
    /// The readback whose bytes it reads (its occurrence and device), whose `Done` the read holds.
    pub rb: (EventRef, DeviceId),
    /// The range it reads: the readback's destination.
    pub src: DevRange,
}

/// Entry `n` of log `owner` of `s` is the entry of host read `x`: an `Op` of its occurrence with
/// its code.
pub closed spec fn read_entry<B: Backend>(
    s: Sides<B>,
    x: LoggedHostRead,
    owner: LogOwner,
    n: int,
) -> bool {
    &&& owner == LogOwner::Host(x.j) && n == x.n
    &&& log_of(s, owner)[n] is Op && log_of(s, owner)[n]->Op_at == x.at && log_of(
        s,
        owner,
    )[n]->Op_sent == read_sent(x.code)
}

/// Entry `n` of log `owner` of `s` is the entry of some host read of `reads`.
pub closed spec fn is_host_read_entry<B: Backend>(
    s: Sides<B>,
    reads: Seq<LoggedHostRead>,
    owner: LogOwner,
    n: int,
) -> bool {
    exists|q: int| 0 <= q < reads.len() && #[trigger] read_entry(s, reads[q], owner, n)
}

/// Entry `n` of log `owner` of `s` is event `i`'s of submission `x`, and says what that event
/// holds.
pub closed spec fn entry_of_submitted<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    x: InvocationSubmission<'a>,
    i: int,
    owner: LogOwner,
    n: int,
) -> bool {
    &&& 0 <= i < x.placed.len() && i < x.held.len() && i < x.ws.len() && x.placed[i].0 == owner
        && x.placed[i].1 == n
    &&& x.ws[i].owner == owner
    &&& entry_matches_event(
        k,
        (x.k, x.frame, x.ws),
        i,
        (s.sid(), owner_id(s, x.ws[i].owner), s.uses_copy_stream()),
        log_of(s, owner)[n],
        x.held[i],
        x.left,
    )
    &&& log_of(s, owner)[n] is Replay ==> replay_covers_event(
        (x.k, x.frame, x.ws),
        i,
        owner_id(s, owner),
        log_of(s, owner)[n],
        captures_of(s, owner),
        x.held,
    )
}

/// Entry `n` of log `owner` of `s` is the entry of some event of a submission of `recs`.
pub closed spec fn placed_at<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    owner: LogOwner,
    n: int,
) -> bool {
    exists|r: int, i: int|
        0 <= r < recs.len() && #[trigger] entry_of_submitted(k, s, recs[r], i, owner, n)
}

/// **Every entry of every log of `s` is one that a submission of `recs` placed**, and it says what
/// that submission's event holds.
pub closed spec fn entries_placed<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
) -> bool {
    forall|owner: LogOwner, n: int|
        owner_in(s, owner) && 0 <= n < log_of(s, owner).len() ==> #[trigger] logged_at(
            k,
            s,
            recs,
            reads,
            owner,
            n,
        )
}

/// Entry `n` of log `owner` of `s` is a `Saw` that lists no occurrence, and every token that it
/// knows is a `Done` of an earlier entry of the same log (the session's ghost entry that a device's
/// or a host's last call finished).
pub closed spec fn saw_at<B: Backend>(s: Sides<B>, owner: LogOwner, n: int) -> bool {
    &&& log_of(s, owner)[n] is Saw
    &&& forall|e: EventRef| !(#[trigger] entry_saw(log_of(s, owner)[n]).contains(e))
    &&& forall|kn: Know| #[trigger]
        entry_known(log_of(s, owner)[n]).contains(kn) ==> exists|m: int|
            0 <= m < n && #[trigger] entry_dones(
                s.sid(),
                owner_id(s, owner),
                log_of(s, owner)[m],
            ).contains(kn)
}

/// Entry `n` of log `owner` came from a submission of `recs` or a host read of `reads`, or is an
/// empty `Saw` (`saw_at`).
pub closed spec fn logged_at<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    owner: LogOwner,
    n: int,
) -> bool {
    placed_at(k, s, recs, owner, n) || is_host_read_entry(s, reads, owner, n) || saw_at(s, owner, n)
}

/// An empty `Saw` stays one across a record's submission, which only grew the logs.
proof fn lemma_saw_kept_placed<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    n: int,
    owner: LogOwner,
    p: int,
)
    requires
        saw_at(s.0, owner, p),
        placed_ok(s, x.k, x.ws, x.placed, n),
        same_owners(s.0, s.1),
        owner_in(s.0, owner),
        0 <= p < log_of(s.0, owner).len(),
    ensures
        saw_at(s.1, owner, p),
{
    let (s0, s1) = s;
    assert(grew_by(s, owner, x.placed, n)) by {
        match owner {
            LogOwner::Device(d) => assert(grew_by(
                s,
                LogOwner::Device(d as int as usize),
                x.placed,
                n,
            )),
            LogOwner::Host(j) => assert(grew_by(s, LogOwner::Host(j as int as usize), x.placed, n)),
        }
    }
    lemma_same_owner_id(s0, s1, owner);
    assert forall|m: int| 0 <= m <= p implies #[trigger] log_of(s1, owner)[m] == log_of(
        s0,
        owner,
    )[m] by {
        assert(log_of(s1, owner).subrange(0, log_of(s0, owner).len() as int)[m] == log_of(
            s1,
            owner,
        )[m]);
    }
    lemma_saw_kept(s0, s1, owner, p);
}

/// An empty `Saw` stays one when its log grew past it, the device or host keeps its id and the
/// session is the same.
proof fn lemma_saw_kept<B: Backend>(s0: Sides<B>, s1: Sides<B>, owner: LogOwner, p: int)
    requires
        saw_at(s0, owner, p),
        0 <= p < log_of(s0, owner).len(),
        p < log_of(s1, owner).len(),
        forall|m: int| 0 <= m <= p ==> #[trigger] log_of(s1, owner)[m] == log_of(s0, owner)[m],
        owner_id(s1, owner) == owner_id(s0, owner),
        s1.sid() == s0.sid() && s1.uses_copy_stream() == s0.uses_copy_stream(),
    ensures
        saw_at(s1, owner, p),
{
    assert(log_of(s1, owner)[p] == log_of(s0, owner)[p]);
    assert forall|kn: Know| #[trigger]
        entry_known(log_of(s1, owner)[p]).contains(kn) implies exists|m: int|
        0 <= m < p && #[trigger] entry_dones(
            s1.sid(),
            owner_id(s1, owner),
            log_of(s1, owner)[m],
        ).contains(kn) by {
        let m = choose|m: int|
            0 <= m < p && #[trigger] entry_dones(
                s0.sid(),
                owner_id(s0, owner),
                log_of(s0, owner)[m],
            ).contains(kn);
        assert(log_of(s1, owner)[m] == log_of(s0, owner)[m]);
    }
}

/// The session's list is indexed by record number: submission `r` is record `r`'s. With it, the
/// occurrence an entry holds names the submission whose item it is, and that record's frame.
// verus-lint: allow(no-new-open-spec): the session's list's indexing, one quantifier; Running keeps it and readers name it
#[verifier::opaque]
pub open spec fn submissions_numbered<'a>(recs: Seq<InvocationSubmission<'a>>) -> bool {
    forall|r: int| 0 <= r < recs.len() ==> (#[trigger] recs[r]).k == r
}

/// Appending the next record keeps the list numbered.
pub proof fn lemma_numbered_push<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    x: InvocationSubmission<'a>,
)
    requires
        submissions_numbered(recs),
        x.k == recs.len(),
    ensures
        submissions_numbered(recs.push(x)),
{
    reveal(submissions_numbered);
    assert forall|r: int| 0 <= r < recs.push(x).len() implies (#[trigger] recs.push(x)[r]).k
        == r by {
        if r < recs.len() {
            assert(recs.push(x)[r] == recs[r]);
        }
    }
}

/// **What `entries_placed` says of one entry**, for a reader outside this module: entry `n` of log
/// `owner` is event `i`'s of submission `recs[r]`.
pub proof fn lemma_entry_placed<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    owner: LogOwner,
    n: int,
)
    requires
        entries_placed(k, s, recs, reads),
        owner_in(s, owner),
        0 <= n < log_of(s, owner).len(),
    ensures
        logged_at(k, s, recs, reads, owner, n),
{
}

/// **What an entry is**, in open terms for a reader outside this module. Entry `n` of log `owner`
/// is one of three: event `i` of submission `recs[r]`, placed there, and it says what that event
/// holds; or the entry of host read `reads[q]`, an `Op` of its occurrence on its host with its
/// code; or a `Saw` that lists nothing and knows only `Done`s of earlier entries of its log.
pub proof fn lemma_logged_entry<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    owner: LogOwner,
    n: int,
)
    requires
        entries_placed(k, s, recs, reads),
        owner_in(s, owner),
        0 <= n < log_of(s, owner).len(),
    ensures
        (exists|r: int, i: int|
            #![trigger recs[r].placed[i]]
            0 <= r < recs.len() && 0 <= i < recs[r].placed.len() && i < recs[r].held.len() && i
                < recs[r].ws.len() && recs[r].placed[i] == (owner, n as nat) && recs[r].ws[i].owner
                == owner && entry_matches_event(
                k,
                (recs[r].k, recs[r].frame, recs[r].ws),
                i,
                (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
                log_of(s, owner)[n],
                recs[r].held[i],
                recs[r].left,
            )) || (exists|q: int|
            #![trigger reads[q]]
            0 <= q < reads.len() && owner == LogOwner::Host(reads[q].j) && n == reads[q].n
                && log_of(s, owner)[n] is Op && log_of(s, owner)[n]->Op_at == reads[q].at && log_of(
                s,
                owner,
            )[n]->Op_sent == read_sent(reads[q].code)) || (log_of(s, owner)[n] is Saw && (forall|
            e: EventRef,
        |
            !(#[trigger] entry_saw(log_of(s, owner)[n]).contains(e))) && forall|kn: Know|
         #[trigger]
            entry_known(log_of(s, owner)[n]).contains(kn) ==> exists|m: int|
                0 <= m < n && #[trigger] entry_dones(
                    s.sid(),
                    owner_id(s, owner),
                    log_of(s, owner)[m],
                ).contains(kn)),
{
    assert(logged_at(k, s, recs, reads, owner, n));
    if placed_at(k, s, recs, owner, n) {
        let (r, i) = choose|r: int, i: int|
            0 <= r < recs.len() && #[trigger] entry_of_submitted(k, s, recs[r], i, owner, n);
        assert(recs[r].placed[i] == (owner, n as nat));
    } else if is_host_read_entry(s, reads, owner, n) {
        let q = choose|q: int| 0 <= q < reads.len() && #[trigger] read_entry(s, reads[q], owner, n);
        assert(reads[q] == reads[q]);
    } else {
        assert(saw_at(s, owner, n));
    }
}

/// **What a replay entry is**, for a reader outside this module: entry `n` of log `owner`, a
/// `Replay`, was placed by event `qi.1` of submission `recs[qi.0]`, and lists a run of that
/// record's launches (`replay_covers_event`).
pub proof fn lemma_logged_replay<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    owner: LogOwner,
    n: int,
) -> (qi: (int, int))
    requires
        entries_placed(k, s, recs, reads),
        owner_in(s, owner),
        0 <= n < log_of(s, owner).len(),
        log_of(s, owner)[n] is Replay,
    ensures
        0 <= qi.0 < recs.len(),
        0 <= qi.1 < recs[qi.0].placed.len(),
        recs[qi.0].placed[qi.1] == (owner, n as nat),
        qi.1 < recs[qi.0].held.len() && qi.1 < recs[qi.0].ws.len() && recs[qi.0].ws[qi.1].owner
            == owner,
        entry_matches_event(
            k,
            (recs[qi.0].k, recs[qi.0].frame, recs[qi.0].ws),
            qi.1,
            (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
            log_of(s, owner)[n],
            recs[qi.0].held[qi.1],
            recs[qi.0].left,
        ),
        replay_covers_event(
            (recs[qi.0].k, recs[qi.0].frame, recs[qi.0].ws),
            qi.1,
            owner_id(s, owner),
            log_of(s, owner)[n],
            captures_of(s, owner),
            recs[qi.0].held,
        ),
{
    assert(logged_at(k, s, recs, reads, owner, n));
    assert(placed_at(k, s, recs, owner, n));
    let (q, i) = choose|q: int, i: int|
        0 <= q < recs.len() && #[trigger] entry_of_submitted(k, s, recs[q], i, owner, n);
    (q, i)
}

/// `entries_placed` holds of empty logs, with no submission.
pub proof fn lemma_entries_placed_empty<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
)
    requires
        forall|owner: LogOwner| owner_in(s, owner) ==> #[trigger] log_of(s, owner).len() == 0,
    ensures
        entries_placed(
            k,
            s,
            Seq::<InvocationSubmission<'a>>::empty(),
            Seq::<LoggedHostRead>::empty(),
        ),
{
}

/// Among the first `n` places, every count below the number of entries started on log `owner` is
/// reached at a place that starts an entry there.
proof fn lemma_on_log_reached(placed: Seq<(LogOwner, nat)>, owner: LogOwner, n: int, c: nat)
    requires
        0 <= n <= placed.len(),
        c < entries_started_on(placed, owner, n),
    ensures
        exists|i: int|
            0 <= i < n && placed[i].0 == owner && starts_entry(placed, i)
                && #[trigger] entries_started_on(placed, owner, i) == c,
    decreases n,
{
    if c < entries_started_on(placed, owner, n - 1) {
        lemma_on_log_reached(placed, owner, n - 1, c);
    } else {
        assert(placed[n - 1].0 == owner && starts_entry(placed, n - 1) && entries_started_on(
            placed,
            owner,
            n - 1,
        ) == c);
    }
}

/// What `placed_ok` says of one log: it grew by exactly the entries started on it, and each place
/// that starts an entry there is at the old length plus the entries started before it.
proof fn lemma_placed_on_owner<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork<'a>>,
    placed: Seq<(LogOwner, nat)>,
    owner: LogOwner,
    n: int,
)
    requires
        placed_ok(s, k, ws, placed, n),
        owner_in(s.0, owner),
    ensures
        grew_by(s, owner, placed, n),
        forall|i: int|
            0 <= i < n && placed[i].0 == owner && starts_entry(placed, i) ==> placed[i].1 == log_of(
                s.0,
                owner,
            ).len() + #[trigger] entries_started_on(placed, owner, i),
{
    match owner {
        LogOwner::Device(d) => assert(grew_by(s, LogOwner::Device(d as int as usize), placed, n)),
        LogOwner::Host(j) => assert(grew_by(s, LogOwner::Host(j as int as usize), placed, n)),
    }
}

/// **Every entry a record added to a log is the entry of one of its placed events**, started there:
/// from the two facts `lemma_placed_on_owner` gives, without `placed_ok` itself in view.
pub proof fn lemma_new_entry_placed<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork<'a>>,
    placed: Seq<(LogOwner, nat)>,
    owner: LogOwner,
    m: nat,
    n: int,
)
    requires
        placed_ok(s, k, ws, placed, n),
        owner_in(s.0, owner),
        log_of(s.0, owner).len() <= m < log_of(s.1, owner).len(),
    ensures
        exists|i: int| 0 <= i < n && #[trigger] placed[i] == (owner, m),
{
    lemma_placed_on_owner(s, k, ws, placed, owner, n);
    lemma_new_entry_from_counts(
        placed,
        owner,
        m,
        n,
        log_of(s.0, owner).len(),
        log_of(s.1, owner).len(),
    );
}

/// The counting half: a log grew from `l0` to `l1` entries by the entries started on it, each at
/// `l0` plus the starts before it. Then every new position is that of some start.
proof fn lemma_new_entry_from_counts(
    placed: Seq<(LogOwner, nat)>,
    owner: LogOwner,
    m: nat,
    n: int,
    l0: nat,
    l1: nat,
)
    requires
        0 <= n <= placed.len(),
        l1 == l0 + entries_started_on(placed, owner, n),
        l0 <= m < l1,
        // Triggered by the count alone: each start names the start before it, so a trigger on the
        // place would walk the whole list.
        forall|i: int|
            0 <= i < n && placed[i].0 == owner && starts_entry(placed, i) ==> placed[i].1 == l0
                + #[trigger] entries_started_on(placed, owner, i),
    ensures
        exists|i: int| 0 <= i < n && #[trigger] placed[i] == (owner, m),
{
    // The count stays closed here: opened, it asks for the place before, whose count asks for the
    // one before that, and so on.
    hide(entries_started_on);
    let c = (m - l0) as nat;
    lemma_on_log_reached(placed, owner, n, c);
    let i = choose|i: int|
        0 <= i < n && placed[i].0 == owner && starts_entry(placed, i)
            && #[trigger] entries_started_on(placed, owner, i) == c;
    assert(placed[i].1 == l0 + c);
    assert(placed[i] == (owner, m));
}

/// **One more record keeps `entries_placed`**: the logs grew by exactly the record's entries
/// (`placed_ok`), each says what its event holds (`entries_match_events`), and the devices and
/// hosts are the same (`same_owners`), so the old entries, kept as they were, still say what they
/// said.
pub proof fn lemma_entries_placed_step<'a, B: Backend, K: HostKernel<B>>(
    kk: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    x: InvocationSubmission<'a>,
    n: int,
)
    requires
        entries_placed(kk, s.0, recs, reads),
        placed_ok(s, x.k, x.ws, x.placed, n),
        entries_match_events(kk, (x.k, x.frame, x.ws), s.1, x.placed, (x.held, x.left)),
        same_owners(s.0, s.1),
    ensures
        entries_placed(kk, s.1, recs.push(x), reads),
{
    let s0 = s.0;
    let s1 = s.1;
    let recs2 = recs.push(x);
    assert forall|owner: LogOwner, p: int|
        owner_in(s1, owner) && 0 <= p < log_of(s1, owner).len() implies #[trigger] logged_at(
        kk,
        s1,
        recs2,
        reads,
        owner,
        p,
    ) by {
        assert(owner_in(s0, owner));
        assert(grew_by(s, owner, x.placed, n)) by {
            match owner {
                LogOwner::Device(d) => assert(grew_by(
                    s,
                    LogOwner::Device(d as int as usize),
                    x.placed,
                    n,
                )),
                LogOwner::Host(j) => assert(grew_by(
                    s,
                    LogOwner::Host(j as int as usize),
                    x.placed,
                    n,
                )),
            }
        }
        if p < log_of(s0, owner).len() {
            assert(log_of(s1, owner)[p] == log_of(s0, owner)[p]) by {
                assert(log_of(s1, owner).subrange(0, log_of(s0, owner).len() as int)[p] == log_of(
                    s1,
                    owner,
                )[p]);
            }
            assert(logged_at(kk, s0, recs, reads, owner, p));
            if placed_at(kk, s0, recs, owner, p) {
                let (r, i) = choose|r: int, i: int|
                    0 <= r < recs.len() && #[trigger] entry_of_submitted(
                        kk,
                        s0,
                        recs[r],
                        i,
                        owner,
                        p,
                    );
                lemma_same_owner_id(s0, s1, owner);
                assert(recs2[r] == recs[r]);
                assert(entry_of_submitted(kk, s1, recs2[r], i, owner, p));
            } else if is_host_read_entry(s0, reads, owner, p) {
                let q = choose|q: int|
                    0 <= q < reads.len() && #[trigger] read_entry(s0, reads[q], owner, p);
                assert(read_entry(s1, reads[q], owner, p));
            } else {
                lemma_saw_kept_placed(s, x, n, owner, p);
            }
        } else {
            lemma_new_entry_placed(s, x.k, x.ws, x.placed, owner, p as nat, n);
            let i = choose|i: int| 0 <= i < n && #[trigger] x.placed[i] == (owner, p as nat);
            assert(recs2[recs.len() as int] == x);
            assert(x.placed[i].0 == owner && x.placed[i].1 == p);
            assert(x.ws[i].owner == owner);
            assert(entry_of_submitted(kk, s1, recs2[recs.len() as int], i, owner, p));
        }
    }
    assert(entries_placed(kk, s1, recs2, reads));
}

/// **A capture keeps `entries_placed`**: no log and no id changed, and each handle's captures only
/// grew.
pub proof fn lemma_entries_placed_capture<'a, B: Backend, K: HostKernel<B>>(
    kk: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
)
    requires
        entries_placed(kk, s.0, recs, reads),
        s.1.sid() == s.0.sid() && s.1.uses_copy_stream() == s.0.uses_copy_stream() && s.1.hosts()
            == s.0.hosts() && s.1.devices().len() == s.0.devices().len(),
        forall|d: int|
            0 <= d < s.0.devices().len() ==> (#[trigger] s.1.devices()[d]).view().device
                == s.0.devices()[d].view().device && run_log(s.1.devices()[d].view()) == run_log(
                s.0.devices()[d].view(),
            ) && caps_grew(s.0.devices()[d].view().captured, s.1.devices()[d].view().captured),
    ensures
        entries_placed(kk, s.1, recs, reads),
{
    let (s0, s1) = s;
    assert forall|owner: LogOwner, p: int|
        owner_in(s1, owner) && 0 <= p < log_of(s1, owner).len() implies #[trigger] logged_at(
        kk,
        s1,
        recs,
        reads,
        owner,
        p,
    ) by {
        assert(owner_in(s0, owner) && log_of(s1, owner) == log_of(s0, owner) && owner_id(s1, owner)
            == owner_id(s0, owner) && caps_grew(captures_of(s0, owner), captures_of(s1, owner)))
            by {
            match owner {
                LogOwner::Device(d) => {
                    assert(s1.devices()[d as int].view().device
                        == s0.devices()[d as int].view().device);
                },
                LogOwner::Host(j) => {
                    reveal(caps_grew);
                },
            }
        }
        assert(logged_at(kk, s0, recs, reads, owner, p));
        if placed_at(kk, s0, recs, owner, p) {
            let (r, i) = choose|r: int, i: int|
                0 <= r < recs.len() && #[trigger] entry_of_submitted(kk, s0, recs[r], i, owner, p);
            let x = recs[r];
            if log_of(s0, owner)[p] is Replay {
                lemma_replay_says_grows(
                    (x.k, x.frame, x.ws),
                    i,
                    owner_id(s0, owner),
                    log_of(s0, owner)[p],
                    (captures_of(s0, owner), captures_of(s1, owner)),
                    x.held,
                );
            }
            assert(entry_of_submitted(kk, s1, recs[r], i, owner, p));
        } else if is_host_read_entry(s0, reads, owner, p) {
            let q = choose|q: int|
                0 <= q < reads.len() && #[trigger] read_entry(s0, reads[q], owner, p);
            assert(read_entry(s1, reads[q], owner, p));
        } else {
            lemma_saw_kept(s0, s1, owner, p);
        }
    }
}

/// **One host read keeps `entries_placed`**: host `x.j`'s log gained one entry, an `Op` of `x.at`
/// with code `x.code`; every other log, the devices, the session and that host's id are as they
/// were.
pub proof fn lemma_entries_placed_read<'a, B: Backend, K: HostKernel<B>>(
    kk: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    x: LoggedHostRead,
)
    requires
        entries_placed(kk, s.0, recs, reads),
        x.j < s.0.hosts().len(),
        x.n == s.0.hosts()[x.j as int].log().len(),
        s.1.sid() == s.0.sid() && s.1.uses_copy_stream() == s.0.uses_copy_stream(),
        s.1.devices() == s.0.devices(),
        s.1.hosts().len() == s.0.hosts().len(),
        s.1.hosts()[x.j as int].log() == s.0.hosts()[x.j as int].log().push(
            s.1.hosts()[x.j as int].log().last(),
        ),
        s.1.hosts()[x.j as int].log().last() is Op,
        s.1.hosts()[x.j as int].log().last()->Op_at == x.at,
        s.1.hosts()[x.j as int].log().last()->Op_sent == read_sent(x.code),
        s.1.hosts()[x.j as int].host() == s.0.hosts()[x.j as int].host(),
        forall|j: int|
            0 <= j < s.0.hosts().len() && j != x.j ==> #[trigger] s.1.hosts()[j] == s.0.hosts()[j],
    ensures
        entries_placed(kk, s.1, recs, reads.push(x)),
{
    let s0 = s.0;
    let s1 = s.1;
    let reads2 = reads.push(x);
    assert forall|owner: LogOwner, p: int|
        owner_in(s1, owner) && 0 <= p < log_of(s1, owner).len() implies #[trigger] logged_at(
        kk,
        s1,
        recs,
        reads2,
        owner,
        p,
    ) by {
        assert(owner_in(s0, owner));
        let new_one = owner == LogOwner::Host(x.j) && p == x.n;
        if !new_one {
            assert(log_of(s1, owner)[p] == log_of(s0, owner)[p] && p < log_of(s0, owner).len()) by {
                match owner {
                    LogOwner::Device(d) => {},
                    LogOwner::Host(j) => {
                        if j == x.j {
                            assert(s1.hosts()[j as int].log()[p] == s0.hosts()[j as int].log()[p]);
                        }
                    },
                }
            }
            assert(owner_id(s1, owner) == owner_id(s0, owner)) by {
                match owner {
                    LogOwner::Device(d) => {},
                    LogOwner::Host(j) => {},
                }
            }
            assert(logged_at(kk, s0, recs, reads, owner, p));
            if placed_at(kk, s0, recs, owner, p) {
                let (r, i) = choose|r: int, i: int|
                    0 <= r < recs.len() && #[trigger] entry_of_submitted(
                        kk,
                        s0,
                        recs[r],
                        i,
                        owner,
                        p,
                    );
                assert(entry_of_submitted(kk, s1, recs[r], i, owner, p));
            } else if is_host_read_entry(s0, reads, owner, p) {
                let q = choose|q: int|
                    0 <= q < reads.len() && #[trigger] read_entry(s0, reads[q], owner, p);
                assert(reads2[q] == reads[q]);
                assert(read_entry(s1, reads2[q], owner, p));
            } else {
                assert forall|m: int| 0 <= m <= p implies #[trigger] log_of(s1, owner)[m] == log_of(
                    s0,
                    owner,
                )[m] by {
                    match owner {
                        LogOwner::Device(d) => {},
                        LogOwner::Host(j) => {
                            if j == x.j {
                                assert(s1.hosts()[j as int].log()[m]
                                    == s0.hosts()[j as int].log()[m]);
                            }
                        },
                    }
                }
                lemma_saw_kept(s0, s1, owner, p);
            }
        } else {
            assert(reads2[reads.len() as int] == x);
            assert(log_of(s1, owner) == s1.hosts()[x.j as int].log());
            assert(p == s1.hosts()[x.j as int].log().len() - 1);
            assert(log_of(s1, owner)[p] == s1.hosts()[x.j as int].log().last());
            assert(read_entry(s1, reads2[reads.len() as int], owner, p));
        }
    }
    assert(entries_placed(kk, s1, recs, reads2));
}

/// Event `i` of submission `x` is at its place in the log of its device or host of `s`, and that
/// entry holds its occurrence, on the queue of its kind.
pub closed spec fn event_logged<'a, B: Backend>(
    s: Sides<B>,
    x: InvocationSubmission<'a>,
    i: int,
) -> bool {
    &&& 0 <= i < x.placed.len() && i < x.ws.len() && x.placed[i].0 == x.ws[i].owner && owner_in(
        s,
        x.placed[i].0,
    )
    &&& x.placed[i].1 < log_of(s, x.placed[i].0).len()
    &&& entry_has(log_of(s, x.placed[i].0)[x.placed[i].1 as int], occurrence(x.k, x.ws[i]))
        && entry_stream(log_of(s, x.placed[i].0)[x.placed[i].1 as int]) == Some(
        queue_of(s.uses_copy_stream(), x.ws[i].work),
    )
}

/// **Every event a submission of `recs` placed is still at its place** in the logs of `s`, holding
/// its occurrence (the converse of `entries_placed`: a log only grows).
pub closed spec fn submissions_logged<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
) -> bool {
    forall|r: int, i: int|
        0 <= r < recs.len() && 0 <= i < recs[r].placed.len() ==> #[trigger] event_logged(
            s,
            recs[r],
            i,
        )
}

/// **What `submissions_logged` says of one event**, in open terms for a reader outside this module.
pub proof fn lemma_submission_logged<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    r: int,
    i: int,
)
    requires
        submissions_logged(s, recs),
        0 <= r < recs.len(),
        0 <= i < recs[r].placed.len(),
    ensures
        i < recs[r].ws.len() && recs[r].placed[i].0 == recs[r].ws[i].owner && owner_in(
            s,
            recs[r].ws[i].owner,
        ),
        recs[r].placed[i].1 < log_of(s, recs[r].ws[i].owner).len(),
        entry_has(
            log_of(s, recs[r].ws[i].owner)[recs[r].placed[i].1 as int],
            occurrence(recs[r].k, recs[r].ws[i]),
        ),
        entry_stream(log_of(s, recs[r].ws[i].owner)[recs[r].placed[i].1 as int]) == Some(
            queue_of(s.uses_copy_stream(), recs[r].ws[i].work),
        ),
{
    assert(event_logged(s, recs[r], i));
}

/// `submissions_logged` holds when there is no submission.
pub proof fn lemma_submissions_logged_empty<'a, B: Backend>(s: Sides<B>)
    ensures
        submissions_logged(s, Seq::<InvocationSubmission<'a>>::empty()),
{
}

/// An event stays at its place in a log that only grew.
proof fn lemma_event_logged_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    i: int,
)
    requires
        event_logged(s.0, x, i),
        s.1.uses_copy_stream() == s.0.uses_copy_stream(),
        owner_in(s.1, x.placed[i].0),
        log_of(s.0, x.placed[i].0).len() <= log_of(s.1, x.placed[i].0).len(),
        log_of(s.1, x.placed[i].0).subrange(0, log_of(s.0, x.placed[i].0).len() as int) == log_of(
            s.0,
            x.placed[i].0,
        ),
    ensures
        event_logged(s.1, x, i),
{
    let owner = x.placed[i].0;
    let p = x.placed[i].1 as int;
    assert(log_of(s.1, owner).subrange(0, log_of(s.0, owner).len() as int)[p] == log_of(
        s.1,
        owner,
    )[p]);
}

/// **One more record keeps `submissions_logged`**: the old events stay where they were (every log
/// grew by the record's entries), and the record's own placed events are where `placed_ok` says.
pub proof fn lemma_submissions_logged_step<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    x: InvocationSubmission<'a>,
    n: int,
)
    requires
        submissions_logged(s.0, recs),
        s.1.uses_copy_stream() == s.0.uses_copy_stream(),
        placed_ok(s, x.k, x.ws, x.placed, n),
        x.ws.len() >= n,
        forall|i: int|
            0 <= i < x.placed.len() ==> entry_stream(
                log_of(s.1, (#[trigger] x.placed[i]).0)[x.placed[i].1 as int],
            ) == Some(queue_of(s.1.uses_copy_stream(), x.ws[i].work)),
    ensures
        submissions_logged(s.1, recs.push(x)),
{
    let recs2 = recs.push(x);
    assert forall|r: int, i: int|
        0 <= r < recs2.len() && 0 <= i < recs2[r].placed.len() implies #[trigger] event_logged(
        s.1,
        recs2[r],
        i,
    ) by {
        if r < recs.len() {
            assert(recs2[r] == recs[r]);
            assert(event_logged(s.0, recs[r], i));
            let owner = recs[r].placed[i].0;
            assert(owner_in(s.0, owner));
            assert(grew_by(s, owner, x.placed, n)) by {
                match owner {
                    LogOwner::Device(d) => assert(grew_by(
                        s,
                        LogOwner::Device(d as int as usize),
                        x.placed,
                        n,
                    )),
                    LogOwner::Host(j) => assert(grew_by(
                        s,
                        LogOwner::Host(j as int as usize),
                        x.placed,
                        n,
                    )),
                }
            }
            assert(owner_in(s.1, owner));
            lemma_event_logged_grows(s, recs[r], i);
        } else {
            assert(recs2[r] == x);
            assert(x.placed[i].0 == x.ws[i].owner);
            assert(owner_in(s.1, x.placed[i].0)) by {
                assert(owner_in(s.0, x.placed[i].0));
            }
        }
    }
}

/// **One host read keeps `submissions_logged`**: host `j`'s log gained one entry; every other log
/// is as it was.
pub proof fn lemma_submissions_logged_read<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    j: usize,
)
    requires
        submissions_logged(s.0, recs),
        s.1.uses_copy_stream() == s.0.uses_copy_stream(),
        j < s.0.hosts().len(),
        s.1.devices() == s.0.devices(),
        s.1.hosts().len() == s.0.hosts().len(),
        s.1.hosts()[j as int].log() == s.0.hosts()[j as int].log().push(
            s.1.hosts()[j as int].log().last(),
        ),
        forall|j2: int|
            0 <= j2 < s.0.hosts().len() && j2 != j ==> #[trigger] s.1.hosts()[j2]
                == s.0.hosts()[j2],
    ensures
        submissions_logged(s.1, recs),
{
    assert forall|r: int, i: int|
        0 <= r < recs.len() && 0 <= i < recs[r].placed.len() implies #[trigger] event_logged(
        s.1,
        recs[r],
        i,
    ) by {
        assert(event_logged(s.0, recs[r], i));
        let owner = recs[r].placed[i].0;
        match owner {
            LogOwner::Device(d) => {},
            LogOwner::Host(j2) => {
                if j2 != j {
                    assert(s.1.hosts()[j2 as int] == s.0.hosts()[j2 as int]);
                } else {
                    assert(log_of(s.1, owner).subrange(0, log_of(s.0, owner).len() as int)
                        =~= log_of(s.0, owner));
                }
            },
        }
        if log_of(s.1, owner) != log_of(s.0, owner) {
            lemma_event_logged_grows(s, recs[r], i);
        }
    }
}

/// Every device and host of `s0` is one of `s1` with the same id, and its log of `s0` is a prefix
/// of its log of `s1`, in one session.
pub closed spec fn owners_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>) -> bool {
    &&& s1.sid() == s0.sid() && s1.uses_copy_stream() == s0.uses_copy_stream()
    &&& forall|owner: LogOwner| #[trigger]
        owner_in(s0, owner) ==> owner_in(s1, owner) && owner_id(s1, owner) == owner_id(s0, owner)
            && log_of(s0, owner).len() <= log_of(s1, owner).len() && log_of(s1, owner).subrange(
            0,
            log_of(s0, owner).len() as int,
        ) == log_of(s0, owner)
}

/// **Every submission's device events held the latest host unit's `Done`** (`host_done_held`), at
/// the logs of `s`: the host entry it names is at a position of its log that stays as the log
/// grows.
pub closed spec fn submissions_held<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
) -> bool {
    forall|q: int|
        0 <= q < recs.len() ==> (#[trigger] recs[q]).held.len() == recs[q].placed.len()
            && recs[q].placed.len() <= recs[q].ws.len() && (forall|j: int|
            0 <= j < recs[q].placed.len() ==> owner_in(s, #[trigger] recs[q].ws[j].owner))
            && host_done_held(s, recs[q].ws, recs[q].placed, recs[q].held)
}

/// `submissions_held` holds when there is no submission.
pub proof fn lemma_submissions_held_empty<'a, B: Backend>(s: Sides<B>)
    ensures
        submissions_held(s, Seq::<InvocationSubmission<'a>>::empty()),
{
}

/// One submission's held `Done`s stay held when the logs grow (`owners_grew`).
proof fn lemma_done_held_grows<'a, B: Backend>(s: (Sides<B>, Sides<B>), x: InvocationSubmission<'a>)
    requires
        owners_grew(s.0, s.1),
        x.held.len() == x.placed.len() && x.placed.len() <= x.ws.len(),
        forall|j: int| 0 <= j < x.placed.len() ==> owner_in(s.0, #[trigger] x.ws[j].owner),
        host_done_held(s.0, x.ws, x.placed, x.held),
    ensures
        forall|j: int| 0 <= j < x.placed.len() ==> owner_in(s.1, #[trigger] x.ws[j].owner),
        host_done_held(s.1, x.ws, x.placed, x.held),
{
    assert forall|j: int| 0 <= j < x.placed.len() implies owner_in(
        s.1,
        #[trigger] x.ws[j].owner,
    ) by {
        assert(owner_in(s.0, x.ws[j].owner));
    }
    // Over the terms the goal has (`ws[i]`, `ws[j]`): `host_done_held`'s own trigger names
    // `held[i]`, which its antecedent does not mention.
    assert forall|i: int, j: int|
        #![trigger x.ws[i], x.ws[j]]
        0 <= j < i < x.held.len() && x.ws[i].owner is Device && x.ws[j].work is Host && (forall|
            j2: int,
        |
            j < j2 < i ==> !(#[trigger] x.ws[j2].work is Host)) implies exists|t: int, n: int|
        #![trigger x.held[i].1[t], log_of(s.1, x.ws[j].owner)[n]]
        0 <= t < x.held[i].1.len() && x.placed[j].1 <= n < log_of(s.1, x.ws[j].owner).len()
            && x.held[i].1[t] == entry_dones(
            s.1.sid(),
            owner_id(s.1, x.ws[j].owner),
            log_of(s.1, x.ws[j].owner)[n],
        ) by {
        let owner = x.ws[j].owner;
        assert(owner_in(s.0, owner));
        assert(x.held[i] == x.held[i]);
        let (t, n) = choose|t: int, n: int|
            #![trigger x.held[i].1[t], log_of(s.0, x.ws[j].owner)[n]]
            0 <= t < x.held[i].1.len() && x.placed[j].1 <= n < log_of(s.0, x.ws[j].owner).len()
                && x.held[i].1[t] == entry_dones(
                s.0.sid(),
                owner_id(s.0, x.ws[j].owner),
                log_of(s.0, x.ws[j].owner)[n],
            );
        assert(log_of(s.1, owner).subrange(0, log_of(s.0, owner).len() as int)[n] == log_of(
            s.1,
            owner,
        )[n]);
        assert(x.held[i].1[t] == entry_dones(
            s.1.sid(),
            owner_id(s.1, owner),
            log_of(s.1, owner)[n],
        ));
    }
}

/// `submissions_held` stays when the logs grow (`owners_grew`).
proof fn lemma_submissions_held_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
)
    requires
        submissions_held(s.0, recs),
        owners_grew(s.0, s.1),
    ensures
        submissions_held(s.1, recs),
{
    assert forall|q: int| 0 <= q < recs.len() implies (#[trigger] recs[q]).held.len()
        == recs[q].placed.len() && recs[q].placed.len() <= recs[q].ws.len() && (forall|j: int|
        0 <= j < recs[q].placed.len() ==> owner_in(s.1, #[trigger] recs[q].ws[j].owner))
        && host_done_held(s.1, recs[q].ws, recs[q].placed, recs[q].held) by {
        lemma_done_held_grows(s, recs[q]);
    }
}

/// **One more record keeps `submissions_held`**: the old records' held `Done`s stay (every log grew
/// by the record's entries, and the devices and hosts are the same), and the record's own are what
/// `submit_record` gives.
pub proof fn lemma_submissions_held_step<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    x: InvocationSubmission<'a>,
    n: int,
)
    requires
        submissions_held(s.0, recs),
        placed_ok(s, x.k, x.ws, x.placed, n),
        same_owners(s.0, s.1),
        x.held.len() == x.placed.len(),
        host_done_held(s.1, x.ws, x.placed, x.held),
    ensures
        submissions_held(s.1, recs.push(x)),
{
    assert(owners_grew(s.0, s.1)) by {
        assert forall|owner: LogOwner| #[trigger] owner_in(s.0, owner) implies owner_in(s.1, owner)
            && owner_id(s.1, owner) == owner_id(s.0, owner) && log_of(s.0, owner).len() <= log_of(
            s.1,
            owner,
        ).len() && log_of(s.1, owner).subrange(0, log_of(s.0, owner).len() as int) == log_of(
            s.0,
            owner,
        ) by {
            lemma_same_owner_id(s.0, s.1, owner);
            match owner {
                LogOwner::Device(d) => assert(grew_by(
                    s,
                    LogOwner::Device(d as int as usize),
                    x.placed,
                    n,
                )),
                LogOwner::Host(j) => assert(grew_by(
                    s,
                    LogOwner::Host(j as int as usize),
                    x.placed,
                    n,
                )),
            }
        }
    }
    lemma_submissions_held_grows(s, recs);
    let recs2 = recs.push(x);
    assert forall|q: int| 0 <= q < recs2.len() implies (#[trigger] recs2[q]).held.len()
        == recs2[q].placed.len() && recs2[q].placed.len() <= recs2[q].ws.len() && (forall|j: int|
        0 <= j < recs2[q].placed.len() ==> owner_in(s.1, #[trigger] recs2[q].ws[j].owner))
        && host_done_held(s.1, recs2[q].ws, recs2[q].placed, recs2[q].held) by {
        if q < recs.len() {
            assert(recs2[q] == recs[q]);
        } else {
            assert(recs2[q] == x);
            assert forall|j: int| 0 <= j < x.placed.len() implies owner_in(
                s.1,
                #[trigger] x.ws[j].owner,
            ) by {
                assert(x.placed[j].0 == x.ws[j].owner && owner_in(s.0, x.placed[j].0));
            }
        }
    }
}

/// **One host read keeps `submissions_held`**: host `j`'s log gained one entry; every other log,
/// the devices and the session are as they were.
pub proof fn lemma_submissions_held_read<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    j: usize,
)
    requires
        submissions_held(s.0, recs),
        j < s.0.hosts().len(),
        s.1.sid() == s.0.sid() && s.1.uses_copy_stream() == s.0.uses_copy_stream(),
        s.1.devices() == s.0.devices(),
        s.1.hosts().len() == s.0.hosts().len(),
        s.1.hosts()[j as int].log() == s.0.hosts()[j as int].log().push(
            s.1.hosts()[j as int].log().last(),
        ),
        s.1.hosts()[j as int].host() == s.0.hosts()[j as int].host(),
        forall|j2: int|
            0 <= j2 < s.0.hosts().len() && j2 != j ==> #[trigger] s.1.hosts()[j2]
                == s.0.hosts()[j2],
    ensures
        submissions_held(s.1, recs),
{
    assert(owners_grew(s.0, s.1)) by {
        assert forall|owner: LogOwner| #[trigger] owner_in(s.0, owner) implies owner_in(s.1, owner)
            && owner_id(s.1, owner) == owner_id(s.0, owner) && log_of(s.0, owner).len() <= log_of(
            s.1,
            owner,
        ).len() && log_of(s.1, owner).subrange(0, log_of(s.0, owner).len() as int) == log_of(
            s.0,
            owner,
        ) by {
            match owner {
                LogOwner::Device(d) => {},
                LogOwner::Host(j2) => {
                    if j2 != j {
                        assert(s.1.hosts()[j2 as int] == s.0.hosts()[j2 as int]);
                    }
                    assert(log_of(s.1, owner).subrange(0, log_of(s.0, owner).len() as int)
                        =~= log_of(s.0, owner));
                },
            }
        }
    }
    lemma_submissions_held_grows(s, recs);
}

/// **What `submissions_held` says of one submission**, for a reader outside this module.
pub proof fn lemma_submission_held<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    q: int,
)
    requires
        submissions_held(s, recs),
        0 <= q < recs.len(),
    ensures
        recs[q].held.len() == recs[q].placed.len() && recs[q].placed.len() <= recs[q].ws.len(),
        host_done_held(s, recs[q].ws, recs[q].placed, recs[q].held),
{
}

/// With the same devices and hosts and no log moved, `owners_grew` holds.
pub proof fn lemma_owners_grew_same<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        same_owners(s0, s1),
        logs_kept(s0, s1),
    ensures
        owners_grew(s0, s1),
{
    assert forall|owner: LogOwner| #[trigger] owner_in(s0, owner) implies owner_in(s1, owner)
        && owner_id(s1, owner) == owner_id(s0, owner) && log_of(s0, owner).len() <= log_of(
        s1,
        owner,
    ).len() && log_of(s1, owner).subrange(0, log_of(s0, owner).len() as int) == log_of(
        s0,
        owner,
    ) by {
        lemma_same_owner_id(s0, s1, owner);
        assert(log_of(s1, owner) == log_of(s0, owner)) by {
            match owner {
                LogOwner::Device(d) => assert(run_log(s1.devices()[d as int].view()) == run_log(
                    s0.devices()[d as int].view(),
                )),
                LogOwner::Host(j) => assert(s1.hosts()[j as int].log()
                    == s0.hosts()[j as int].log()),
            }
        }
        assert(log_of(s1, owner).subrange(0, log_of(s0, owner).len() as int) =~= log_of(s0, owner));
    }
}

/// No log moved: the list still says what every entry is.
pub proof fn lemma_entries_placed_same<'a, B: Backend, K: HostKernel<B>>(
    kk: (K, Seq<K::Unit>),
    s0: Sides<B>,
    s1: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
)
    requires
        entries_placed(kk, s0, recs, reads),
        same_owners(s0, s1),
        logs_kept(s0, s1),
    ensures
        entries_placed(kk, s1, recs, reads),
{
    assert forall|owner: LogOwner, p: int|
        owner_in(s1, owner) && 0 <= p < log_of(s1, owner).len() implies #[trigger] logged_at(
        kk,
        s1,
        recs,
        reads,
        owner,
        p,
    ) by {
        assert(owner_in(s0, owner));
        assert(log_of(s1, owner) == log_of(s0, owner)) by {
            match owner {
                LogOwner::Device(d) => assert(run_log(s1.devices()[d as int].view()) == run_log(
                    s0.devices()[d as int].view(),
                )),
                LogOwner::Host(j) => assert(s1.hosts()[j as int].log()
                    == s0.hosts()[j as int].log()),
            }
        }
        assert(logged_at(kk, s0, recs, reads, owner, p));
        lemma_same_owner_id(s0, s1, owner);
        if placed_at(kk, s0, recs, owner, p) {
            let (r, i) = choose|r: int, i: int|
                0 <= r < recs.len() && #[trigger] entry_of_submitted(kk, s0, recs[r], i, owner, p);
            assert(entry_of_submitted(kk, s1, recs[r], i, owner, p));
        } else if is_host_read_entry(s0, reads, owner, p) {
            let q = choose|q: int|
                0 <= q < reads.len() && #[trigger] read_entry(s0, reads[q], owner, p);
            assert(read_entry(s1, reads[q], owner, p));
        } else {
            lemma_saw_kept(s0, s1, owner, p);
        }
    }
}

/// Every placed event stays at its place when the logs grow (`owners_grew`).
proof fn lemma_submissions_logged_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
)
    requires
        submissions_logged(s.0, recs),
        owners_grew(s.0, s.1),
    ensures
        submissions_logged(s.1, recs),
{
    assert forall|r: int, i: int|
        0 <= r < recs.len() && 0 <= i < recs[r].placed.len() implies #[trigger] event_logged(
        s.1,
        recs[r],
        i,
    ) by {
        assert(event_logged(s.0, recs[r], i));
        assert(owner_in(s.0, recs[r].placed[i].0));
        lemma_event_logged_grows(s, recs[r], i);
    }
}

/// No log moved: every placed event is still at its place.
pub proof fn lemma_submissions_logged_same<'a, B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
)
    requires
        submissions_logged(s0, recs),
        same_owners(s0, s1),
        logs_kept(s0, s1),
    ensures
        submissions_logged(s1, recs),
{
    lemma_owners_grew_same(s0, s1);
    lemma_submissions_logged_grows((s0, s1), recs);
}

/// No log moved: every submission's held `Done`s are still held.
pub proof fn lemma_submissions_held_same<'a, B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
)
    requires
        submissions_held(s0, recs),
        same_owners(s0, s1),
        logs_kept(s0, s1),
    ensures
        submissions_held(s1, recs),
{
    lemma_owners_grew_same(s0, s1);
    lemma_submissions_held_grows((s0, s1), recs);
}

/// With the same devices and hosts, each keeps its device id and its captures.
pub(super) proof fn lemma_same_owner_id<B: Backend>(s0: Sides<B>, s1: Sides<B>, owner: LogOwner)
    requires
        same_owners(s0, s1),
        owner_in(s0, owner),
    ensures
        owner_id(s1, owner) == owner_id(s0, owner),
        captures_of(s1, owner) == captures_of(s0, owner),
{
    match owner {
        LogOwner::Device(d) => {
            assert(same_handle(s0.devices()[d as int].view(), s1.devices()[d as int].view()));
            reveal(same_handle);
        },
        LogOwner::Host(j) => {
            assert(s1.hosts()[j as int].host() == s0.hosts()[j as int].host());
        },
    }
}

/// Entry `n` of log `owner` of `s` is a `Saw` that lists no occurrence and knows only `Done`s of
/// earlier entries of that log, in open terms for a caller outside this module.
// verus-lint: allow(no-new-open-spec): opaque: the open form of saw_at, read by the Saw step's caller
#[verifier::opaque]
pub open spec fn empty_saw<B: Backend>(s: Sides<B>, owner: LogOwner, n: int) -> bool {
    &&& log_of(s, owner)[n] is Saw
    &&& forall|e: EventRef| !(#[trigger] entry_saw(log_of(s, owner)[n]).contains(e))
    &&& forall|kn: Know| #[trigger]
        entry_known(log_of(s, owner)[n]).contains(kn) ==> exists|m: int|
            0 <= m < n && #[trigger] entry_dones(
                s.sid(),
                owner_id(s, owner),
                log_of(s, owner)[m],
            ).contains(kn)
}

/// With one more entry on log `owner`, every other log as it was and the same devices and hosts,
/// `owners_grew` holds.
proof fn lemma_owners_grew_one<B: Backend>(s0: Sides<B>, s1: Sides<B>, owner: LogOwner)
    requires
        same_owners(s0, s1),
        owner_in(s0, owner),
        log_of(s1, owner) == log_of(s0, owner).push(log_of(s1, owner).last()),
        forall|r2: LogOwner| #[trigger]
            owner_in(s0, r2) && r2 != owner ==> log_of(s1, r2) == log_of(s0, r2),
    ensures
        owners_grew(s0, s1),
{
    assert forall|r2: LogOwner| #[trigger] owner_in(s0, r2) implies owner_in(s1, r2) && owner_id(
        s1,
        r2,
    ) == owner_id(s0, r2) && log_of(s0, r2).len() <= log_of(s1, r2).len() && log_of(
        s1,
        r2,
    ).subrange(0, log_of(s0, r2).len() as int) == log_of(s0, r2) by {
        lemma_same_owner_id(s0, s1, r2);
        assert(owner_in(s1, r2)) by {
            match r2 {
                LogOwner::Device(d) => {},
                LogOwner::Host(j) => {},
            }
        }
        assert(log_of(s1, r2).subrange(0, log_of(s0, r2).len() as int) =~= log_of(s0, r2));
    }
}

/// **One empty `Saw` keeps `entries_placed`**: log `owner` gained one entry, a `Saw` that lists
/// nothing and knows only `Done`s of earlier entries of that log; every other log is as it was, and
/// the devices and hosts are the same.
pub proof fn lemma_entries_placed_saw<'a, B: Backend, K: HostKernel<B>>(
    kk: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    owner: LogOwner,
)
    requires
        entries_placed(kk, s.0, recs, reads),
        same_owners(s.0, s.1),
        owner_in(s.0, owner),
        log_of(s.1, owner) == log_of(s.0, owner).push(log_of(s.1, owner).last()),
        forall|r2: LogOwner| #[trigger]
            owner_in(s.0, r2) && r2 != owner ==> log_of(s.1, r2) == log_of(s.0, r2),
        empty_saw(s.1, owner, log_of(s.0, owner).len() as int),
    ensures
        entries_placed(kk, s.1, recs, reads),
{
    let (s0, s1) = s;
    assert forall|r2: LogOwner, p: int|
        owner_in(s1, r2) && 0 <= p < log_of(s1, r2).len() implies #[trigger] logged_at(
        kk,
        s1,
        recs,
        reads,
        r2,
        p,
    ) by {
        assert(owner_in(s0, r2)) by {
            match r2 {
                LogOwner::Device(d) => {},
                LogOwner::Host(j) => {},
            }
        }
        lemma_same_owner_id(s0, s1, r2);
        if r2 == owner && p == log_of(s0, owner).len() {
            reveal(empty_saw);
            assert(saw_at(s1, owner, p));
        } else {
            assert(p < log_of(s0, r2).len() && log_of(s1, r2)[p] == log_of(s0, r2)[p]) by {
                if r2 == owner {
                    assert(log_of(s1, owner)[p] == log_of(s0, owner)[p]);
                }
            }
            assert(logged_at(kk, s0, recs, reads, r2, p));
            if placed_at(kk, s0, recs, r2, p) {
                let (r, i) = choose|r: int, i: int|
                    0 <= r < recs.len() && #[trigger] entry_of_submitted(kk, s0, recs[r], i, r2, p);
                assert(entry_of_submitted(kk, s1, recs[r], i, r2, p));
            } else if is_host_read_entry(s0, reads, r2, p) {
                let q = choose|q: int|
                    0 <= q < reads.len() && #[trigger] read_entry(s0, reads[q], r2, p);
                assert(read_entry(s1, reads[q], r2, p));
            } else {
                assert forall|m: int| 0 <= m <= p implies #[trigger] log_of(s1, r2)[m] == log_of(
                    s0,
                    r2,
                )[m] by {
                    if r2 == owner {
                        assert(log_of(s1, owner)[m] == log_of(s0, owner)[m]);
                    }
                }
                lemma_saw_kept(s0, s1, r2, p);
            }
        }
    }
}

/// One more empty `Saw` in a log keeps every placed event at its place.
pub proof fn lemma_submissions_logged_saw<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    owner: LogOwner,
)
    requires
        submissions_logged(s.0, recs),
        same_owners(s.0, s.1),
        owner_in(s.0, owner),
        log_of(s.1, owner) == log_of(s.0, owner).push(log_of(s.1, owner).last()),
        forall|r2: LogOwner| #[trigger]
            owner_in(s.0, r2) && r2 != owner ==> log_of(s.1, r2) == log_of(s.0, r2),
    ensures
        submissions_logged(s.1, recs),
{
    lemma_owners_grew_one(s.0, s.1, owner);
    lemma_submissions_logged_grows(s, recs);
}

/// One more empty `Saw` in a log keeps every submission's held `Done`s.
pub proof fn lemma_submissions_held_saw<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    owner: LogOwner,
)
    requires
        submissions_held(s.0, recs),
        same_owners(s.0, s.1),
        owner_in(s.0, owner),
        log_of(s.1, owner) == log_of(s.0, owner).push(log_of(s.1, owner).last()),
        forall|r2: LogOwner| #[trigger]
            owner_in(s.0, r2) && r2 != owner ==> log_of(s.1, r2) == log_of(s.0, r2),
    ensures
        submissions_held(s.1, recs),
{
    lemma_owners_grew_one(s.0, s.1, owner);
    lemma_submissions_held_grows(s, recs);
}

} // verus!
