//! **The ends that the path has seen, one for each queue of the GPU** (`QueueEnds`). A record is
//! given the end of the queue that it is not on (`Ends::given`), so it waits for everything that
//! had ended there when it was submitted.
//!
//! A copy is given the newest end of the steps, and every other record the newest end of the
//! copies. On its own queue, the queue itself makes a record wait for the earlier ones. When a
//! submission is taken in, the end of the last entry of each of its records is kept, whatever that
//! entry is (`ends_newest`). So the ends cover everything that counts as seen, also a step without
//! a readback.
//!
//! An end belongs to one GPU. A session on more than one has no plan that copies
//! (`path::copies_on_one`), so nothing there is on a second queue, and no end is needed.
//!
//! Two faults are shown to be refused: a path that keeps the older end after a step without a
//! readback (`lemma_older_end_refused`), and one that records more than it has seen
//! (`lemma_unobserved_completion_refused`).
//!
//! The ends imply `records_wait_for_finished`: each record waits for everything that had been seen
//! to end when it was submitted. That is `concurrent_copies::waits_for_seen_records` in terms of
//! the list (`lemma_waits_for_seen_records`). Nothing here reads the queues' numbers, so it also
//! holds if both queues are the same one.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "statements and proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use {
    crate::session::concurrent_copies::{waits_for_seen_records, waits_for_records_before},
    crate::session::path::view::PathLists,
    coral_runtime_runner::runner::order::logs::{
        lemma_entry_wait_path, lemma_part_path_join, lemma_queue_path,
    },
    coral_runtime_runner::runner::held::logs_extended,
    coral_runtime_runner::runner::record::between::{
        grew, lemma_grew_facts, lemma_places_in_order, lemma_record_waits_for_end,
        lemma_rests_again, lemma_rests_later, lemma_owner_grew, lemma_owner_log, ready_for_record,
        seen_listed,
    },
    coral_runtime_runner::runner::record::for_path::{
        copies_host_cache_slot, lemma_item_end_listed, lemma_logged_item, lemma_one_gpu_owner,
        lemma_one_kind_one_queue,
    },
    coral_runtime_runner::runner::record::kept::{
        lemma_submission_logged, submissions_logged, submissions_numbered,
    },
    coral_runtime_runner::runner::record::listed::listed,
    coral_runtime_runner::runner::record::{
        entries_match_events, events_in_order, held_tokens_have_origin, host_done_held,
        lemma_item_parts, lemma_placed_len, log_of, occurrence, placed_ok, owner_id, owner_in,
        works_fit, LogOwner, TransferSlots,
    },
    coral_runtime_plugin::plugin::backend::HostKernel,
    coral_runtime_plugin::plugin::held::same_end,
    coral_runtime_submission::tokens::entry_dones,
    coral_spec::execution::plan_verifier::{is_host, Deployment},
    coral_spec::execution::memory::DeviceId,
    coral_spec::execution::run::{
        captured_wait, device_wait, entry_edges, entry_has, entry_num, entry_saw, entry_stream,
        entry_waits, host_seen_wait, logged, part_link, part_path, ref_lt, stream_wait, wait_kind,
        waits_for, EventRef, Know, Part, Run, SubmitLog, Submission, Wait,
    },
};
use coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission};
use coral_runtime_runner::runner::sides::Sides;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::held::SeenEnd;
use vstd::prelude::*;

verus! {

/// **The newest end that the host has seen on each queue.** `None`: none yet.
pub tracked struct QueueEnds {
    /// On the steps' queue.
    pub tracked steps: Option<SeenEnd>,
    /// On the copies' queue.
    pub tracked copies: Option<SeenEnd>,
}

impl QueueEnds {
    /// The end that a record is given: that of the other queue. `copies`: whether the record
    /// copies.
    // verus-lint: allow(no-new-open-spec): a choice of two fields
    pub open spec fn other_queue_end(self, copies: bool) -> Option<SeenEnd> {
        if copies {
            self.steps
        } else {
            self.copies
        }
    }

    /// The end of the queue that a record is on.
    // verus-lint: allow(no-new-open-spec): a choice of two fields
    pub open spec fn own(self, copies: bool) -> Option<SeenEnd> {
        self.other_queue_end(!copies)
    }

    /// No end was seen yet.
    pub proof fn none() -> (tracked e: QueueEnds)
        ensures
            e.steps is None && e.copies is None,
    {
        QueueEnds { steps: None, copies: None }
    }

    /// The end for a record, as a second token: the path keeps its own.
    pub proof fn lend(tracked &self, copies: bool) -> (tracked e: Option<SeenEnd>)
        ensures
            same_end(self.other_queue_end(copies), e),
    {
        let tracked of = if copies {
            &self.steps
        } else {
            &self.copies
        };
        match of {
            Some(x) => Some(x.again()),
            None => None,
        }
    }

    /// A record of the queue was taken in, and its last end becomes the newest there.
    pub proof fn with_newest_end(tracked self, copies: bool, tracked end: SeenEnd) -> (tracked e:
        QueueEnds)
        ensures
            e == (if copies {
                QueueEnds { copies: Some(end), ..self }
            } else {
                QueueEnds { steps: Some(end), ..self }
            }),
    {
        let tracked QueueEnds { steps, copies: was } = self;
        if copies {
            QueueEnds { steps, copies: Some(end) }
        } else {
            QueueEnds { steps: Some(end), copies: was }
        }
    }
}

/// `end` is the end of a listed item: item `at.1` of record `at.0`, on a GPU, on the copies' queue
/// (`copies`) or the steps'.
#[verifier::opaque]
pub open spec fn end_of<B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
    copies: bool,
    end: SeenEnd,
    at: (int, int),
) -> bool {
    let x = recs[at.0];
    &&& 0 <= at.0 < recs.len() && 0 <= at.1 < x.placed.len() && at.1 < x.ws.len()
        && x.ws[at.1].owner is Device && copies_host_cache_slot(x.ws[at.1].work) == copies
    &&& end.tokens() == entry_dones(
        s.sid(),
        owner_id(s, x.ws[at.1].owner),
        log_of(s, x.ws[at.1].owner)[x.placed[at.1].1 as int],
    )
}

/// **An end that is kept is the end of a listed item of its queue**, and the session has one GPU.
/// With more GPUs an end would cover only one part of an event, so none is kept.
#[verifier::opaque]
pub open spec fn ends_are_of_items<B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
    e: QueueEnds,
) -> bool {
    forall|copies: bool|
        (#[trigger] e.own(copies)) matches Some(end) ==> s.devices().len() == 1 && exists|
            at: (int, int),
        | #[trigger]
            end_of(s, recs, copies, end, at)
}

/// `end` is the end of an entry of `owner`'s log at or after entry `n`, on the same queue, which
/// holds an occurrence. So everything in entry `n` had ended with it.
#[verifier::opaque]
pub open spec fn covers<B: Backend>(s: Sides<B>, owner: LogOwner, n: int, end: SeenEnd) -> bool {
    exists|m: int, o: EventRef|
        n <= m < log_of(s, owner).len() && entry_stream(log_of(s, owner)[m]) == entry_stream(
            log_of(s, owner)[n],
        ) && #[trigger] entry_has(log_of(s, owner)[m], o) && end.tokens() == entry_dones(
            s.sid(),
            owner_id(s, owner),
            log_of(s, owner)[m],
        )
}

/// If item `i` of record `x` is on a GPU, the end that is kept for its queue covers it.
#[verifier::opaque]
pub open spec fn item_covered<B: Backend>(
    s: Sides<B>,
    x: InvocationSubmission,
    e: QueueEnds,
    i: int,
) -> bool {
    x.ws[i].owner is Device ==> (e.own(copies_host_cache_slot(x.ws[i].work)) matches Some(end)
        && covers(s, x.ws[i].owner, x.placed[i].1 as int, end))
}

/// **The ends cover everything that counts as seen**, if the session has one GPU: every entry of a
/// record below `seen` is at or before the entry whose end is kept for its queue.
#[verifier::opaque]
pub open spec fn ends_newest<B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
    e: QueueEnds,
    seen: nat,
) -> bool {
    s.devices().len() == 1 ==> forall|q: int, i: int|
        0 <= q < seen && q < recs.len() && 0 <= i < recs[q].placed.len()
            ==> #[trigger] item_covered(s, recs[q], e, i)
}

/// **What a live path keeps about its ends**: either may be given to the next record, each is a
/// listed item's, and they cover the records below `at.1`.
#[verifier::opaque]
pub open spec fn ends_right<B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
    e: QueueEnds,
    at: (nat, nat),
) -> bool {
    s.live() ==> ready_for_record(s, e.steps, at.0) && ready_for_record(s, e.copies, at.0)
        && ends_are_of_items(s, recs, e) && ends_newest(s, recs, e, at.1)
}

/// **Record `k`, whose entries are in the logs, waits for the records below `upto` on the other
/// queue**, item by item: a chain of waits joins the two parts.
#[verifier::opaque]
pub open spec fn items_wait_for_records_before<B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
    k: int,
    upto: nat,
) -> bool {
    s.devices().len() == 1 ==> forall|q: int, j: int, i: int|
        0 <= q < upto && q < recs.len() && 0 <= j < recs[q].placed.len() && 0 <= i
            < recs[k].placed.len() ==> #[trigger] second_item_waits(
            s,
            (recs[q], q, j),
            (recs[k], k, i),
        )
}

/// If two items are on the two queues of a GPU, the second one's part waits for the first one's.
#[verifier::opaque]
pub open spec fn second_item_waits<B: Backend>(
    s: Sides<B>,
    a: (InvocationSubmission, int, int),
    b: (InvocationSubmission, int, int),
) -> bool {
    let (w1, w2) = (a.0.ws[a.2], b.0.ws[b.2]);
    w1.owner is Device && w2.owner is Device && copies_host_cache_slot(w1.work)
        != copies_host_cache_slot(w2.work) ==> part_path(
        s.logs(),
        (occurrence(a.1 as nat, w1), owner_id(s, w1.owner)),
        (occurrence(b.1 as nat, w2), owner_id(s, w2.owner)),
    )
}

/// **Each record waits for everything that had been seen to end when it was submitted**: `handed`
/// has that number for each record. It holds for a path that has ended too, since its logs stay.
#[verifier::opaque]
pub open spec fn records_wait_for_finished<B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
    handed: Seq<nat>,
) -> bool {
    handed.len() == recs.len() && forall|k: int|
        0 <= k < recs.len() ==> (#[trigger] handed[k]) <= k && items_wait_for_records_before(
            s,
            recs,
            k,
            handed[k],
        )
}

/// **How the list grows over a call**: the old numbers stay, and each new one is at least `seen`,
/// the number seen before the call.
#[verifier::opaque]
pub open spec fn handed_later(h0: Seq<nat>, h1: Seq<nat>, seen: nat) -> bool {
    h0.is_prefix_of(h1) && forall|k: int| h0.len() <= k < h1.len() ==> #[trigger] h1[k] >= seen
}

/// `handed_later` holds if nothing was submitted, and if one record was, with the number `seen`.
pub proof fn lemma_handed_one(h: Seq<nat>, seen: nat)
    ensures
        handed_later(h, h, seen) && handed_later(h, h.push(seen), seen),
{
    reveal(handed_later);
    assert(h.subrange(0, h.len() as int) =~= h);
    assert(h.push(seen).subrange(0, h.len() as int) =~= h);
}

/// `handed_later` is transitive, since what is seen only grows.
pub proof fn lemma_handed_trans(h0: Seq<nat>, h1: Seq<nat>, h2: Seq<nat>, seen: (nat, nat))
    requires
        handed_later(h0, h1, seen.0) && handed_later(h1, h2, seen.1) && seen.0 <= seen.1,
    ensures
        handed_later(h0, h2, seen.0),
{
    reveal(handed_later);
    assert(h1.subrange(0, h0.len() as int) == h0 && h2.subrange(0, h1.len() as int) == h1);
    assert forall|k: int| 0 <= k < h1.len() implies h2[k] == h1[k] by {
        assert(h2.subrange(0, h1.len() as int)[k] == h2[k]);
    }
    assert(h2.subrange(0, h0.len() as int) =~= h0) by {
        assert forall|k: int| 0 <= k < h0.len() implies h2[k] == h0[k] by {
            assert(h1.subrange(0, h0.len() as int)[k] == h1[k]);
        }
    }
    assert forall|k: int| h0.len() <= k < h2.len() implies #[trigger] h2[k] >= seen.0 by {
        if k < h1.len() {
            assert(h1[k] >= seen.0);
        }
    }
}

// ---------------------------------------------------------------- What it lets in
/// The one item of record `k` in the next lemma, on `stream`. It waits until the host has seen the
/// end of record `after`'s item.
spec fn concurrent_entry(k: nat, stream: nat, after: Option<nat>, dev: DeviceId) -> Submission {
    Submission::Op {
        at: EventRef { step: k, unit: 0, local: 0 },
        num: k,
        stream,
        sent: Seq::empty(),
        staged: None,
        waits: match after {
            Some(j) => ISet::empty().insert(
                Wait::HostObserved(EventRef { step: j, unit: 0, local: 0 }, dev),
            ),
            None => ISet::empty(),
        },
        known: ISet::empty(),
    }
}

/// **Copies and steps may run concurrently**: copy 0 and step 1 wait for nothing. The host sees
/// both end. Step 2 holds the copy's end and copy 3 the step's, and these two run concurrently too.
/// No wait joins 0 and 1, or 2 and 3, and none is required: `handed` says that nothing had been
/// seen when 1 was submitted, and two records when 2 and 3 were.
proof fn lemma_concurrent_pairs_allowed(d: Deployment, r: Run, dev: DeviceId)
    requires
        r.logs == IMap::empty().insert(
            dev,
            seq![
                concurrent_entry(0, 1, None, dev),
                concurrent_entry(1, 0, None, dev),
                concurrent_entry(2, 0, Some(0), dev),
                concurrent_entry(3, 1, Some(1), dev),
            ],
        ),
        r.invocations.len() == 4,
    ensures
        waits_for_seen_records(d, r, seq![0nat, 0nat, 2nat, 2nat]),
{
    let s = seq![0nat, 0nat, 2nat, 2nat];
    reveal(waits_for_seen_records);
    assert forall|k2: int| 0 <= k2 < s.len() implies #[trigger] waits_for_records_before(
        d,
        r,
        k2,
        s[k2],
    ) by {
        reveal(waits_for_records_before);
        reveal(entry_has);
        assert forall|x: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
            !is_host(d.devices, x) && #[trigger] logged(r.logs, x, n1, e1) && #[trigger] logged(
                r.logs,
                x,
                n2,
                e2,
            ) && entry_stream(r.logs[x][n1]) != entry_stream(r.logs[x][n2]) && e2.step == k2
                && e1.step < s[k2] implies part_path(r.logs, (e1, x), (e2, x)) by {
            assert(x == dev && n2 == k2 && n1 == k2 - 2);
            assert(entry_waits(r.logs[x][n2]).contains(Wait::HostObserved(e1, x)));
            lemma_entry_wait_path(r.logs, x, n2, (e1, x), e2);
        }
    }
}

// ---------------------------------------------------------------- What it refuses
/// **A path that keeps the older end after a step without a readback is refused**: a record counts
/// as seen, but the end that is kept for its queue does not cover its item `at`.
proof fn lemma_older_end_refused<B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
    e: QueueEnds,
    seen: nat,
    at: (int, int),
)
    requires
        s.devices().len() == 1,
        0 <= at.0 < seen && at.0 < recs.len() && 0 <= at.1 < recs[at.0].placed.len()
            && recs[at.0].ws[at.1].owner is Device,
        e.own(copies_host_cache_slot(recs[at.0].ws[at.1].work)) matches Some(end) ==> !covers(
            s,
            recs[at.0].ws[at.1].owner,
            recs[at.0].placed[at.1].1 as int,
            end,
        ),
    ensures
        !ends_newest(s, recs, e, seen),
{
    reveal(ends_newest);
    reveal(item_covered);
    if ends_newest(s, recs, e, seen) {
        assert(item_covered(s, recs[at.0], e, at.1));
    }
}

/// **A path that records more than it had seen is refused**: no chain of waits joins an item of an
/// earlier record and an item of a later one on the other queue, and `handed` says that the earlier
/// record had been seen to end when the later one was submitted.
proof fn lemma_unobserved_completion_refused<B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
    handed: Seq<nat>,
    at: ((int, int), (int, int)),
)
    requires
        s.devices().len() == 1,
        0 <= at.0.0 < recs.len() && 0 <= at.0.1 < recs[at.0.0].placed.len() && 0 <= at.1.0
            < recs.len() && 0 <= at.1.1 < recs[at.1.0].placed.len(),
        !second_item_waits(s, (recs[at.0.0], at.0.0, at.0.1), (recs[at.1.0], at.1.0, at.1.1)),
        handed.len() == recs.len() ==> at.0.0 < handed[at.1.0],
    ensures
        !records_wait_for_finished(s, recs, handed),
{
    reveal(records_wait_for_finished);
    if records_wait_for_finished(s, recs, handed) {
        reveal(items_wait_for_records_before);
        assert(items_wait_for_records_before(s, recs, at.1.0, handed[at.1.0]));
    }
}

// ---------------------------------------------------------------- Longer logs keep it
/// A wait is still one after the logs have grown.
proof fn lemma_wait_grew(
    l0: IMap<DeviceId, SubmitLog>,
    l1: IMap<DeviceId, SubmitLog>,
    a: Part,
    b: Part,
)
    requires
        logs_extended(l0, l1) && waits_for(l0, a, b),
    ensures
        waits_for(l1, a, b),
{
    reveal(logs_extended);
    reveal(waits_for);
    reveal(wait_kind);
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger] logged(l0, x, n, e) implies logged(
        l1,
        x,
        n,
        e,
    ) && l1[x][n] == l0[x][n] by {
        assert(l1[x].subrange(0, l0[x].len() as int)[n] == l1[x][n]);
    }
    if stream_wait(l0, a, b) {
        reveal(stream_wait);
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(l0, a.1, n1, a.0) && #[trigger] logged(l0, b.1, n2, b.0)
                && entry_stream(l0[a.1][n1]) == entry_stream(l0[a.1][n2]);
        assert(logged(l1, a.1, n1, a.0) && logged(l1, b.1, n2, b.0));
        assert(stream_wait(l1, a, b));
    } else if captured_wait(l0, a, b) {
        reveal(captured_wait);
        let n = choose|n: int| #[trigger]
            logged(l0, a.1, n, a.0) && logged(l0, a.1, n, b.0) && entry_edges(l0[a.1][n]).contains(
                (a.0, b.0),
            );
        assert(logged(l1, a.1, n, a.0) && logged(l1, a.1, n, b.0));
        assert(captured_wait(l1, a, b));
    } else if device_wait(l0, a, b) {
        reveal(device_wait);
        let n = choose|n: int| #[trigger]
            logged(l0, b.1, n, b.0) && entry_waits(l0[b.1][n]).contains(Wait::Device(a.0, a.1));
        assert(logged(l1, b.1, n, b.0));
        assert(device_wait(l1, a, b));
    } else {
        reveal(host_seen_wait);
        let n = choose|n: int| #[trigger]
            logged(l0, b.1, n, b.0) && (entry_waits(l0[b.1][n]).contains(
                Wait::HostObserved(a.0, a.1),
            ) || exists|n0: int| 0 <= n0 < n && #[trigger] entry_saw(l0[b.1][n0]).contains(a.0));
        assert(logged(l1, b.1, n, b.0));
        if !entry_waits(l0[b.1][n]).contains(Wait::HostObserved(a.0, a.1)) {
            let n0 = choose|n0: int| 0 <= n0 < n && #[trigger] entry_saw(l0[b.1][n0]).contains(a.0);
            assert(l1[b.1].subrange(0, l0[b.1].len() as int)[n0] == l1[b.1][n0]);
            assert(entry_saw(l1[b.1][n0]).contains(a.0));
        }
        assert(host_seen_wait(l1, a, b));
    }
}

/// So is a chain of waits.
proof fn lemma_path_grew(
    l0: IMap<DeviceId, SubmitLog>,
    l1: IMap<DeviceId, SubmitLog>,
    a: Part,
    b: Part,
)
    requires
        logs_extended(l0, l1) && part_path(l0, a, b),
    ensures
        part_path(l1, a, b),
{
    let p = choose|p: Seq<Part>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == a && p.last() == b && forall|k: int|
            0 <= k < p.len() - 1 ==> #[trigger] part_link(l0, p, k);
    assert forall|k: int| 0 <= k < p.len() - 1 implies #[trigger] part_link(l1, p, k) by {
        assert(part_link(l0, p, k));
        lemma_wait_grew(l0, l1, p[k], p[k + 1]);
    }
    assert(p.len() >= 2 && p[0] == a && p.last() == b);
}

/// What stays the same for one placed item: its row, its place and its entry.
proof fn lemma_item_stays<B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission>, Seq<InvocationSubmission>),
    q: int,
    i: int,
)
    requires
        grew(s.0, s.1) && submissions_logged(s.0, l.0) && l.0.is_prefix_of(l.1),
        0 <= q < l.0.len() && 0 <= i < l.0[q].placed.len(),
    ensures
        l.1[q] == l.0[q],
        ({
            let (owner, n) = (l.0[q].ws[i].owner, l.0[q].placed[i].1 as int);
            &&& owner_id(s.1, owner) == owner_id(s.0, owner) && 0 <= n < log_of(s.0, owner).len()
                && log_of(s.0, owner).is_prefix_of(log_of(s.1, owner))
            &&& log_of(s.1, owner)[n] == log_of(s.0, owner)[n]
        }),
{
    assert(l.1.subrange(0, l.0.len() as int)[q] == l.1[q]);
    lemma_submission_logged(s.0, l.0, q, i);
    let owner = l.0[q].ws[i].owner;
    lemma_owner_grew(s.0, s.1, owner);
    assert(log_of(s.1, owner).subrange(
        0,
        log_of(s.0, owner).len() as int,
    )[l.0[q].placed[i].1 as int] == log_of(s.1, owner)[l.0[q].placed[i].1 as int]);
}

/// **A call that only made the logs longer keeps the ends right**, whether it put more records on
/// the list or not.
pub(super) proof fn lemma_ends_later<B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission>, Seq<InvocationSubmission>),
    e: QueueEnds,
    next: (nat, nat),
    upto: nat,
)
    requires
        ends_right(s.0, l.0, e, (next.0, upto)) && s.0.live(),
        grew(s.0, s.1) && submissions_logged(s.0, l.0) && l.0.is_prefix_of(l.1),
        s.1.live() ==> ready_for_record(s.1, None, next.1),
        next.0 <= next.1 && upto <= l.0.len(),
    ensures
        ends_right(s.1, l.1, e, (next.1, upto)),
{
    reveal(ends_right);
    if s.1.live() {
        lemma_grew_facts(s.0, s.1);
        lemma_rests_later(s.0, s.1, e.steps, None, next.0, next.1);
        lemma_rests_later(s.0, s.1, e.copies, None, next.0, next.1);
        assert(ends_are_of_items(s.1, l.1, e)) by {
            reveal(ends_are_of_items);
            assert forall|copies: bool|
                (#[trigger] e.own(copies)) is Some implies s.1.devices().len() == 1 && exists|
                at: (int, int),
            | #[trigger]
                end_of(s.1, l.1, copies, e.own(copies)->0, at) by {
                let end = e.own(copies)->0;
                let at = choose|at: (int, int)| #[trigger] end_of(s.0, l.0, copies, end, at);
                reveal(end_of);
                lemma_item_stays(s, l, at.0, at.1);
                assert(end_of(s.1, l.1, copies, end, at));
            }
        }
        assert(ends_newest(s.1, l.1, e, upto)) by {
            reveal(ends_newest);
            if s.1.devices().len() == 1 {
                assert forall|q: int, i: int|
                    0 <= q < upto && q < l.1.len() && 0 <= i
                        < l.1[q].placed.len() implies #[trigger] item_covered(
                    s.1,
                    l.1[q],
                    e,
                    i,
                ) by {
                    assert(l.1.subrange(0, l.0.len() as int)[q] == l.1[q]);
                    assert(item_covered(s.0, l.0[q], e, i));
                    lemma_covered_grew(s, l, e, q, i);
                }
            }
        }
    }
}

/// A covered item stays covered.
proof fn lemma_covered_grew<B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission>, Seq<InvocationSubmission>),
    e: QueueEnds,
    q: int,
    i: int,
)
    requires
        grew(s.0, s.1) && submissions_logged(s.0, l.0) && l.0.is_prefix_of(l.1),
        0 <= q < l.0.len() && 0 <= i < l.0[q].placed.len() && item_covered(s.0, l.0[q], e, i),
    ensures
        item_covered(s.1, l.1[q], e, i),
{
    lemma_item_stays(s, l, q, i);
    lemma_grew_facts(s.0, s.1);
    reveal(item_covered);
    let w = l.0[q].ws[i];
    if w.owner is Device {
        let end = e.own(copies_host_cache_slot(w.work))->0;
        let (owner, n) = (w.owner, l.0[q].placed[i].1 as int);
        assert(covers(s.0, owner, n, end));
        reveal(covers);
        let (m, o) = choose|m: int, o: EventRef|
            n <= m < log_of(s.0, owner).len() && entry_stream(log_of(s.0, owner)[m])
                == entry_stream(log_of(s.0, owner)[n]) && #[trigger] entry_has(
                log_of(s.0, owner)[m],
                o,
            ) && end.tokens() == entry_dones(
                s.0.sid(),
                owner_id(s.0, owner),
                log_of(s.0, owner)[m],
            );
        assert(log_of(s.1, owner).subrange(0, log_of(s.0, owner).len() as int)[m] == log_of(
            s.1,
            owner,
        )[m]);
        assert(entry_has(log_of(s.1, owner)[m], o));
        assert(covers(s.1, owner, n, end));
    }
}

/// **It also keeps which record waits for which.**
pub(super) proof fn lemma_item_waits_stay<B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission>, Seq<InvocationSubmission>),
    k: int,
    upto: nat,
)
    requires
        items_wait_for_records_before(s.0, l.0, k, upto) && grew(s.0, s.1) && submissions_logged(
            s.0,
            l.0,
        ) && l.0.is_prefix_of(l.1),
        0 <= k < l.0.len() && upto <= l.0.len(),
    ensures
        items_wait_for_records_before(s.1, l.1, k, upto),
{
    reveal(items_wait_for_records_before);
    lemma_grew_facts(s.0, s.1);
    if s.1.devices().len() == 1 {
        assert(l.1.subrange(0, l.0.len() as int)[k] == l.1[k]);
        assert forall|q: int, j: int, i: int|
            0 <= q < upto && q < l.1.len() && 0 <= j < l.1[q].placed.len() && 0 <= i
                < l.1[k].placed.len() implies #[trigger] second_item_waits(
            s.1,
            (l.1[q], q, j),
            (l.1[k], k, i),
        ) by {
            lemma_item_stays(s, l, q, j);
            lemma_item_stays(s, l, k, i);
            assert(second_item_waits(s.0, (l.0[q], q, j), (l.0[k], k, i)));
            reveal(second_item_waits);
            let (w1, w2) = (l.0[q].ws[j], l.0[k].ws[i]);
            if w1.owner is Device && w2.owner is Device && copies_host_cache_slot(w1.work)
                != copies_host_cache_slot(w2.work) {
                lemma_path_grew(
                    s.0.logs(),
                    s.1.logs(),
                    (occurrence(q as nat, w1), owner_id(s.0, w1.owner)),
                    (occurrence(k as nat, w2), owner_id(s.0, w2.owner)),
                );
            }
        }
    }
}

/// `records_wait_for_finished` still holds after the logs have grown.
pub(super) proof fn lemma_handed_later<B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission>,
    handed: Seq<nat>,
)
    requires
        records_wait_for_finished(s.0, recs, handed) && grew(s.0, s.1) && submissions_logged(
            s.0,
            recs,
        ),
    ensures
        records_wait_for_finished(s.1, recs, handed),
{
    reveal(records_wait_for_finished);
    assert(recs.subrange(0, recs.len() as int) =~= recs);
    assert forall|k: int| 0 <= k < recs.len() implies (#[trigger] handed[k]) <= k
        && items_wait_for_records_before(s.1, recs, k, handed[k]) by {
        lemma_item_waits_stay(s, (recs, recs), k, handed[k]);
    }
}

// ---------------------------------------------------------------- A record goes out
/// **The end that the next record is given may be used, and is an end of the list.**
pub(super) proof fn lemma_given_serves<B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
    reads: Seq<LoggedHostRead>,
    e: QueueEnds,
    at: (nat, nat),
    copies: bool,
    end: Option<SeenEnd>,
)
    requires
        ends_right(s, recs, e, at) && s.live() && same_end(e.other_queue_end(copies), end),
    ensures
        ready_for_record(s, end, at.0) && seen_listed(s, end, recs, reads),
{
    reveal(ends_right);
    lemma_rests_again(s, e.other_queue_end(copies), end, at.0);
    if let Some(x) = e.other_queue_end(copies) {
        reveal(ends_are_of_items);
        let other = !copies;
        assert(e.own(other) == e.other_queue_end(copies));
        let p = choose|p: (int, int)| #[trigger] end_of(s, recs, other, x, p);
        reveal(end_of);
        lemma_item_end_listed(s, recs, reads, p.0, p.1, x.tokens());
    }
}

/// **A record that was submitted waits for everything that was seen**: `x` has the record, whose
/// items on GPUs are all copies or all not (`x.2`), and `given.1` is the end that it was given.
pub(super) proof fn lemma_sent_record_waits<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission>,
    e: QueueEnds,
    at: (nat, nat),
    x: (InvocationSubmission<'static>, int, bool),
    given: (Seq<TransferSlots<B>>, Option<SeenEnd>),
)
    requires
        ends_right(s.0, recs, e, at) && s.0.live() && grew(s.0, s.1) && submissions_logged(
            s.0,
            recs,
        ) && submissions_numbered(recs),
        same_end(e.other_queue_end(x.2), given.1) && at.1 <= recs.len() && x.0.k == recs.len(),
        forall|i: int|
            0 <= i < x.0.ws.len() && (#[trigger] x.0.ws[i]).owner is Device
                ==> copies_host_cache_slot(x.0.ws[i].work) == x.2,
        placed_ok(s, x.0.k, x.0.ws, x.0.placed, x.1) && works_fit(x.0.ws, k.1.len(), s.0)
            && events_in_order(x.0.k, x.0.ws),
        entries_match_events(k, (x.0.k, x.0.frame, x.0.ws), s.1, x.0.placed, (x.0.held, x.0.left)),
        held_tokens_have_origin(given.0, given.1, x.0.ws, x.0.placed, x.0.held, s.1)
            && host_done_held(s.1, x.0.ws, x.0.placed, x.0.held),
    ensures
        items_wait_for_records_before(s.1, recs.push(x.0), recs.len() as int, at.1),
{
    let (l1, kk) = (recs.push(x.0), recs.len() as int);
    reveal(ends_right);
    reveal(items_wait_for_records_before);
    lemma_grew_facts(s.0, s.1);
    lemma_placed_len(s, x.0.k, x.0.ws, x.0.placed, x.1);
    if s.1.devices().len() == 1 {
        assert forall|q: int, j: int, i: int|
            0 <= q < at.1 && q < l1.len() && 0 <= j < l1[q].placed.len() && 0 <= i
                < l1[kk].placed.len() implies #[trigger] second_item_waits(
            s.1,
            (l1[q], q, j),
            (l1[kk], kk, i),
        ) by {
            assert(l1[q] == recs[q] && l1[kk] == x.0);
            reveal(second_item_waits);
            let (w1, w2) = (recs[q].ws[j], x.0.ws[i]);
            if w1.owner is Device && w2.owner is Device && copies_host_cache_slot(w1.work)
                != copies_host_cache_slot(w2.work) {
                assert(item_covered(s.0, recs[q], e, j)) by {
                    reveal(ends_newest);
                }
                reveal(item_covered);
                assert(e.own(!x.2) == e.other_queue_end(x.2));
                lemma_covers_same(
                    s.0,
                    w1.owner,
                    recs[q].placed[j].1 as int,
                    e.other_queue_end(x.2)->0,
                    given.1->0,
                );
                lemma_item_pair_waits(k, s, recs, (q, j), (x.0, x.1, i), given);
            }
        }
    }
}

/// A second token of an end covers as much, since what it says depends on its `Done` alone.
proof fn lemma_covers_same<B: Backend>(s: Sides<B>, owner: LogOwner, n: int, a: SeenEnd, b: SeenEnd)
    requires
        covers(s, owner, n, a) && a.done() == b.done(),
    ensures
        covers(s, owner, n, b),
{
    reveal(covers);
    let (m, o) = choose|m: int, o: EventRef|
        n <= m < log_of(s, owner).len() && entry_stream(log_of(s, owner)[m]) == entry_stream(
            log_of(s, owner)[n],
        ) && #[trigger] entry_has(log_of(s, owner)[m], o) && a.tokens() == entry_dones(
            s.sid(),
            owner_id(s, owner),
            log_of(s, owner)[m],
        );
    assert(entry_has(log_of(s, owner)[m], o) && b.tokens() == a.tokens());
}

/// `second_item_waits` for one item of an earlier record and one of the submitted record.
proof fn lemma_item_pair_waits<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission>,
    a: (int, int),
    b: (InvocationSubmission<'static>, int, int),
    given: (Seq<TransferSlots<B>>, Option<SeenEnd>),
)
    requires
        grew(s.0, s.1) && submissions_logged(s.0, recs) && submissions_numbered(recs),
        0 <= a.0 < recs.len() && 0 <= a.1 < recs[a.0].placed.len()
            && recs[a.0].ws[a.1].owner is Device,
        given.1 matches Some(end) && covers(
            s.0,
            recs[a.0].ws[a.1].owner,
            recs[a.0].placed[a.1].1 as int,
            end,
        ),
        placed_ok(s, b.0.k, b.0.ws, b.0.placed, b.1) && works_fit(b.0.ws, k.1.len(), s.0)
            && events_in_order(b.0.k, b.0.ws),
        entries_match_events(k, (b.0.k, b.0.frame, b.0.ws), s.1, b.0.placed, (b.0.held, b.0.left)),
        held_tokens_have_origin(given.0, given.1, b.0.ws, b.0.placed, b.0.held, s.1)
            && host_done_held(s.1, b.0.ws, b.0.placed, b.0.held),
        0 <= b.2 < b.0.placed.len() && b.0.ws[b.2].owner is Device,
    ensures
        part_path(
            s.1.logs(),
            (occurrence(a.0 as nat, recs[a.0].ws[a.1]), owner_id(s.1, recs[a.0].ws[a.1].owner)),
            (occurrence(b.0.k, b.0.ws[b.2]), owner_id(s.1, b.0.ws[b.2].owner)),
        ),
{
    let (x, n, i) = b;
    let (owner, p, end) = (recs[a.0].ws[a.1].owner, recs[a.0].placed[a.1].1 as int, given.1->0);
    let e1 = occurrence(a.0 as nat, recs[a.0].ws[a.1]);
    lemma_grew_facts(s.0, s.1);
    assert(recs[a.0].k == a.0) by {
        reveal(submissions_numbered);
    }
    lemma_submission_logged(s.0, recs, a.0, a.1);
    lemma_owner_grew(s.0, s.1, owner);
    let (l0, l1, dev) = (log_of(s.0, owner), log_of(s.1, owner), owner_id(s.1, owner));
    reveal(covers);
    let (m, o) = choose|m: int, o: EventRef|
        p <= m < l0.len() && entry_stream(l0[m]) == entry_stream(l0[p]) && #[trigger] entry_has(
            l0[m],
            o,
        ) && end.tokens() == entry_dones(s.0.sid(), owner_id(s.0, owner), l0[m]);
    assert(l1.subrange(0, l0.len() as int)[m] == l1[m] && l1.subrange(0, l0.len() as int)[p]
        == l1[p]);
    let c = if entry_has(l0[m], e1) {
        e1
    } else {
        o
    };
    reveal(entry_dones);
    assert(end.tokens().contains(Know::Done(s.1.sid(), entry_num(l0[m]), c, dev)));
    lemma_record_waits_for_end(k, s, x, n, given, (c, dev), i);
    if c != e1 {
        lemma_owner_log(s.1, owner);
        let logs = s.1.logs();
        assert(p < m);
        assert(logged(logs, dev, p, e1) && logged(logs, dev, m, o));
        lemma_queue_path(logs, dev, (p, m), e1, o);
        lemma_part_path_join(
            logs,
            (e1, dev),
            (o, dev),
            (occurrence(x.k, x.ws[i]), owner_id(s.1, x.ws[i].owner)),
        );
    }
}

/// `records_wait_for_finished` for the list with one record more.
pub(super) proof fn lemma_handed_more<B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission>,
    x: InvocationSubmission,
    handed: Seq<nat>,
    seen: nat,
)
    requires
        records_wait_for_finished(s.0, recs, handed) && grew(s.0, s.1) && submissions_logged(
            s.0,
            recs,
        ) && seen <= recs.len(),
        items_wait_for_records_before(s.1, recs.push(x), recs.len() as int, seen),
    ensures
        records_wait_for_finished(s.1, recs.push(x), handed.push(seen)),
{
    reveal(records_wait_for_finished);
    let (l1, h1) = (recs.push(x), handed.push(seen));
    assert(l1.subrange(0, recs.len() as int) =~= recs);
    assert forall|k: int| 0 <= k < l1.len() implies (#[trigger] h1[k]) <= k
        && items_wait_for_records_before(s.1, l1, k, h1[k]) by {
        if k < recs.len() {
            assert(h1[k] == handed[k]);
            lemma_item_waits_stay(s, (recs, l1), k, handed[k]);
        }
    }
}

/// A record that waits for the records below `upto` waits for those below a smaller number.
pub(super) proof fn lemma_items_wait_for_fewer<B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
    k: int,
    upto: nat,
    less: nat,
)
    requires
        items_wait_for_records_before(s, recs, k, upto) && less <= upto,
    ensures
        items_wait_for_records_before(s, recs, k, less),
{
    reveal(items_wait_for_records_before);
}

// ---------------------------------------------------------------- A record is taken in
/// **One record more counts as seen, and the end of its last entry is the newest of its queue.**
/// `at`: the record and its last item on the GPU.
pub(super) proof fn lemma_newest_more<B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
    e: (QueueEnds, QueueEnds),
    next: nat,
    at: (int, int),
    copies: bool,
    end: SeenEnd,
)
    requires
        ends_right(s, recs, e.0, (next, at.0 as nat)) && s.live() && s.inv() && s.devices().len()
            == 1 && ready_for_record(s, Some(end), next),
        submissions_logged(s, recs) && submissions_numbered(recs) && end_of(
            s,
            recs,
            copies,
            end,
            at,
        ),
        e.1 == (if copies {
            QueueEnds { copies: Some(end), ..e.0 }
        } else {
            QueueEnds { steps: Some(end), ..e.0 }
        }),
        forall|j: int|
            0 <= j < recs[at.0].placed.len() && (#[trigger] recs[at.0].ws[j]).owner is Device
                ==> copies_host_cache_slot(recs[at.0].ws[j].work) == copies && (j == at.1 || ref_lt(
                occurrence(at.0 as nat, recs[at.0].ws[j]),
                occurrence(at.0 as nat, recs[at.0].ws[at.1]),
            )),
    ensures
        ends_right(s, recs, e.1, (next, (at.0 + 1) as nat)),
{
    reveal(ends_right);
    assert(ends_are_of_items(s, recs, e.1)) by {
        reveal(ends_are_of_items);
        assert forall|c: bool| (#[trigger] e.1.own(c)) is Some implies s.devices().len() == 1
            && exists|p: (int, int)| #[trigger] end_of(s, recs, c, e.1.own(c)->0, p) by {
            let x = e.1.own(c)->0;
            if c == copies {
                assert(x == end);
                assert(end_of(s, recs, c, x, at));
            } else {
                assert(e.0.own(c) == e.1.own(c));
                let p = choose|p: (int, int)| #[trigger] end_of(s, recs, c, x, p);
                assert(end_of(s, recs, c, x, p));
            }
        }
    }
    reveal(end_of);
    let z = recs[at.0];
    let (w, m) = (z.ws[at.1], z.placed[at.1].1 as int);
    lemma_submission_logged(s, recs, at.0, at.1);
    assert forall|q: int, i: int|
        0 <= q < at.0 + 1 && q < recs.len() && 0 <= i
            < recs[q].placed.len() implies #[trigger] item_covered(s, recs[q], e.1, i) by {
        let v = recs[q].ws[i];
        assert(q < at.0 ==> item_covered(s, recs[q], e.0, i)) by {
            reveal(ends_newest);
        }
        reveal(item_covered);
        if v.owner is Device && copies_host_cache_slot(v.work) == copies {
            lemma_submission_logged(s, recs, q, i);
            lemma_one_gpu_owner(s, v.owner, w.owner);
            let (a, b) = (occurrence(q as nat, v), occurrence(at.0 as nat, w));
            lemma_item_parts(s, q as nat, v);
            lemma_item_parts(s, at.0 as nat, w);
            assert(recs[q].k == q && z.k == at.0) by {
                reveal(submissions_numbered);
            }
            assert(a == b || ref_lt(a, b));
            lemma_places_in_order(s, w.owner, (recs[q].placed[i].1 as int, m), (a, b));
            lemma_one_kind_one_queue(v.work, w.work);
            assert(entry_has(log_of(s, w.owner)[m], b));
            assert(covers(s, v.owner, recs[q].placed[i].1 as int, end)) by {
                reveal(covers);
            }
        } else if v.owner is Device {
            assert(q < at.0);
            assert(e.1.own(!copies) == e.0.own(!copies));
        }
    }
    reveal(ends_newest);
}

/// A record without an item on the one GPU leaves the ends as they are. So does any record in a
/// session with more than one.
pub(super) proof fn lemma_newest_same<B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
    e: QueueEnds,
    next: nat,
    k: int,
)
    requires
        ends_right(s, recs, e, (next, k as nat)) && 0 <= k,
        s.devices().len() == 1 && k < recs.len() ==> forall|j: int|
            0 <= j < recs[k].placed.len() ==> !((#[trigger] recs[k].ws[j]).owner is Device),
    ensures
        ends_right(s, recs, e, (next, (k + 1) as nat)),
{
    reveal(ends_right);
    reveal(ends_newest);
    assert forall|q: int, i: int|
        s.live() && s.devices().len() == 1 && 0 <= q < k + 1 && q < recs.len() && 0 <= i
            < recs[q].placed.len() implies #[trigger] item_covered(s, recs[q], e, i) by {
        if q == k {
            reveal(item_covered);
            assert(!(recs[k].ws[i].owner is Device));
        }
    }
}

/// A new path has no end and no record.
pub(super) proof fn lemma_ends_open<B: Backend>(s: Sides<B>, e: QueueEnds)
    requires
        e.steps is None && e.copies is None && ready_for_record(s, None, 0),
    ensures
        ends_right(s, Seq::empty(), e, (0, 0)) && records_wait_for_finished(
            s,
            Seq::empty(),
            Seq::empty(),
        ),
{
    reveal(ends_right);
    reveal(ends_are_of_items);
    reveal(ends_newest);
    reveal(records_wait_for_finished);
}

// ---------------------------------------------------------------- In the words of the run
/// `dev` is one of the session's GPUs.
#[verifier::opaque]
pub open spec fn on_a_gpu<B: Backend>(s: Sides<B>, dev: DeviceId) -> bool {
    exists|x: usize| #[trigger]
        owner_in(s, LogOwner::Device(x)) && owner_id(s, LogOwner::Device(x)) == dev
}

/// **Nothing runs concurrently on a GPU**: all entries of a GPU's log are on one queue. That is so
/// if the copies stay on the steps' queue, on any number of GPUs.
#[verifier::opaque]
pub open spec fn one_queue_per_gpu(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        !is_host(d.devices, dev) && #[trigger] logged(r.logs, dev, n1, e1) && #[trigger] logged(
            r.logs,
            dev,
            n2,
            e2,
        ) ==> entry_stream(r.logs[dev][n1]) == entry_stream(r.logs[dev][n2])
}

/// **The path's part of the statement** `concurrent_copies::waits_for_seen_records`, for every run
/// with the path's logs, if the session has one GPU or uses one queue on each.
pub(super) proof fn lemma_waits_for_seen_records<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: PathLists,
    d: Deployment,
    r: Run,
    handed: Seq<nat>,
)
    requires
        s.inv() && listed(k, s, l, d) && records_wait_for_finished(s, l.0, handed),
        r.logs == s.logs() && r.invocations.len() == l.0.len(),
        s.devices().len() == 1 || one_queue_per_gpu(d, r),
        // Each device of the logs that is not a host is one of the session's GPUs.
        forall|dev: DeviceId| #[trigger]
            r.logs.contains_key(dev) && !is_host(d.devices, dev) ==> on_a_gpu(s, dev),
    ensures
        waits_for_seen_records(d, r, handed),
{
    reveal(waits_for_seen_records);
    reveal(records_wait_for_finished);
    assert(submissions_logged(s, l.0) && submissions_numbered(l.0)) by {
        reveal(listed);
    }
    assert forall|k2: int| 0 <= k2 < handed.len() implies #[trigger] waits_for_records_before(
        d,
        r,
        k2,
        handed[k2],
    ) by {
        reveal(waits_for_records_before);
        assert(items_wait_for_records_before(s, l.0, k2, handed[k2]));
        assert forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
            !is_host(d.devices, dev) && #[trigger] logged(r.logs, dev, n1, e1) && #[trigger] logged(
                r.logs,
                dev,
                n2,
                e2,
            ) && entry_stream(r.logs[dev][n1]) != entry_stream(r.logs[dev][n2]) && e2.step == k2
                && e1.step < handed[k2] implies part_path(r.logs, (e1, dev), (e2, dev)) by {
            assert(s.devices().len() == 1) by {
                reveal(one_queue_per_gpu);
            }
            reveal(on_a_gpu);
            let x = choose|x: usize| #[trigger]
                owner_in(s, LogOwner::Device(x)) && owner_id(s, LogOwner::Device(x)) == dev;
            let owner = LogOwner::Device(x);
            lemma_owner_log(s, owner);
            let (a, b) = (
                lemma_logged_item(k, s, l, d, owner, n1, e1),
                lemma_logged_item(k, s, l, d, owner, n2, e2),
            );
            let (v, w) = (l.0[a.0].ws[a.1], l.0[b.0].ws[b.1]);
            lemma_submission_logged(s, l.0, a.0, a.1);
            lemma_submission_logged(s, l.0, b.0, b.1);
            lemma_item_parts(s, a.0 as nat, v);
            lemma_item_parts(s, b.0 as nat, w);
            if copies_host_cache_slot(v.work) == copies_host_cache_slot(w.work) {
                lemma_one_kind_one_queue(v.work, w.work);
            } else {
                reveal(items_wait_for_records_before);
                assert(second_item_waits(s, (l.0[a.0], a.0, a.1), (l.0[b.0], b.0, b.1)));
                reveal(second_item_waits);
            }
        }
    }
}

} // verus!
