//! **What the path reads of a record to say which part comes after which**: the queue that an item
//! is on, and the item that an occurrence on a GPU's log belongs to.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::between::lemma_places_in_order;
#[cfg(verus_keep_ghost)]
use super::kept::{
    entries_placed, lemma_logged_entry, lemma_submission_logged, submissions_logged,
    submissions_numbered, LoggedHostRead, InvocationSubmission,
};
#[cfg(verus_keep_ghost)]
use super::listed::{done_listed, lemma_done_listed_event, listed, one_owner::lemma_replay_item};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{is_host, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;

verus! {

/// The item copies between a GPU and a host cache slot: such items go to the copies' queue, all
/// others to the steps'.
// verus-lint: allow(no-new-open-spec): two cases of an enum, for a reader outside the runner
pub open spec fn copies_host_cache_slot(w: Doing) -> bool {
    w is Keep || w is RestoreCopy
}

/// Two items are on one queue when both are such copies or neither is (`copies_host_cache_slot`).
pub proof fn lemma_one_kind_one_queue(a: Doing, b: Doing)
    requires
        copies_host_cache_slot(a) == copies_host_cache_slot(b),
    ensures
        forall|uses_copy_stream: bool| #[trigger]
            queue_of(uses_copy_stream, a) == queue_of(uses_copy_stream, b),
{
}

/// In a session with one GPU, two devices of the sides are the same one.
pub proof fn lemma_one_gpu_owner<B: Backend>(s: Sides<B>, a: LogOwner, b: LogOwner)
    requires
        s.devices().len() == 1 && a is Device && b is Device && owner_in(s, a) && owner_in(s, b),
    ensures
        a == b,
{
}

/// Of two items of a record on one device or host, the earlier one's occurrence is the earlier.
pub proof fn lemma_owner_before(k: nat, ws: Seq<EventWork>, i: int, j: int)
    requires
        events_in_order(k, ws) && 0 <= i < j < ws.len() && ws[i].owner == ws[j].owner,
    ensures
        ref_lt(occurrence(k, ws[i]), occurrence(k, ws[j])),
{
}

/// **The end of a placed item on a GPU is of the list**, where the session has one GPU. This holds
/// of a launch too.
pub proof fn lemma_item_end_listed<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    p: int,
    i: int,
    ts: ISet<Know>,
)
    requires
        s.devices().len() == 1,
        0 <= p < recs.len() && 0 <= i < recs[p].placed.len(),
        ts == entry_dones(
            s.sid(),
            owner_id(s, recs[p].ws[i].owner),
            log_of(s, recs[p].ws[i].owner)[recs[p].placed[i].1 as int],
        ),
    ensures
        done_listed(s, recs, reads, ts),
{
    lemma_done_listed_event(s, recs, reads, p, i, ts);
}

/// **The item that an occurrence on a GPU's log belongs to**: where entry `n` of that log holds
/// `e`, `e` is item `qi.1` of record `qi.0` and was placed there. This holds of one launch of a
/// replay's slice too.
pub proof fn lemma_logged_item<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    owner: LogOwner,
    n: int,
    e: EventRef,
) -> (qi: (int, int))
    requires
        s.inv() && listed(k, s, l, d) && owner is Device && owner_in(s, owner),
        0 <= n < log_of(s, owner).len() && entry_has(log_of(s, owner)[n], e),
    ensures
        0 <= qi.0 < l.0.len() && 0 <= qi.1 < l.0[qi.0].placed.len() && qi.1 < l.0[qi.0].ws.len(),
        l.0[qi.0].placed[qi.1] == (owner, n as nat) && l.0[qi.0].ws[qi.1].owner == owner,
        e == occurrence(qi.0 as nat, l.0[qi.0].ws[qi.1]),
{
    let (recs, reads) = (l.0, l.1);
    let ent = log_of(s, owner)[n];
    assert(entries_placed(k, s, recs, reads) && submissions_logged(s, recs) && submissions_numbered(
        recs,
    )) by {
        reveal(listed);
    }
    if ent is Replay {
        let (q, m) = lemma_replay_item(k, s, l, d, owner, n, e);
        lemma_submission_logged(s, recs, q, m);
        assert(recs[q].k == q) by {
            reveal(submissions_numbered);
        }
        let at = recs[q].placed[m];
        lemma_places_in_order(s, owner, (at.1 as int, n), (e, e));
        lemma_places_in_order(s, owner, (n, at.1 as int), (e, e));
        assert(at == (owner, n as nat));
        (q, m)
    } else {
        lemma_logged_entry(k, s, recs, reads, owner, n);
        reveal(coral_spec::execution::run::entry_has);
        let (q, i) = choose|q: int, i: int|
            #![trigger recs[q].placed[i]]
            0 <= q < recs.len() && 0 <= i < recs[q].placed.len() && i < recs[q].ws.len()
                && recs[q].placed[i] == (owner, n as nat) && recs[q].ws[i].owner == owner;
        lemma_submission_logged(s, recs, q, i);
        assert(recs[q].k == q) by {
            reveal(submissions_numbered);
        }
        (q, i)
    }
}

/// A log that is no host's is that of one of the sides' GPUs.
pub proof fn lemma_gpu_owner<B: Backend>(s: Sides<B>, d: Deployment, dev: DeviceId) -> (x: usize)
    requires
        s.inv() && s.logs().contains_key(dev) && !is_host(d.devices, dev),
        forall|j: int|
            0 <= j < s.hosts().len() ==> is_host(d.devices, (#[trigger] s.hosts()[j]).host()),
    ensures
        owner_in(s, LogOwner::Device(x)) && owner_id(s, LogOwner::Device(x)) == dev,
{
    s.lemma_logs_are_logs(s.logs());
    let owner = super::comm_calls::lemma_gpu_owner(d, s, s.logs(), dev);
    owner->Device_0
}

} // verus!
