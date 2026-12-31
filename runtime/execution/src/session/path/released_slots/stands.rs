//! **What a path keeps about its sides while a call runs** (`stands`): the clauses of
//! `groups::slots_right` that read the logs, for the sides as they are at that moment. `stands`
//! still holds in longer logs, given what else changed (`lemma_stands_later`), and after a `Saw`
//! (`lemma_stands_noted`).
#[cfg(verus_keep_ghost)]
use crate::session::path::host_cache_slots::{host_cache_slots_valid, lemma_kept_stands_later};
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::*;
#[cfg(verus_keep_ghost)]
use crate::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use crate::session::path::InFlightSubmission;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::{
    evidence_listed, finished_at, grew, lemma_evidence_noted, lemma_evidence_quiet,
    lemma_record_tickets_grew, lemma_grew_facts, lemma_grew_quiet, lemma_grew_stay,
    lemma_grew_trans, lemma_finished_readback_grew, lemma_listed_quiet, lemma_no_log_moved,
    lemma_noted, lemma_noted_readers, lemma_readers_quiet, lemma_slots_len, lemma_rests_quiet,
    lemma_same_handle, lemma_same_logs, lemma_slots_grew, noted, readers_before, ready_for_record,
    same_logs, seen_listed, slots_ready_for_record, DeviceTickets,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::InvocationSubmission;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::fills_seen::lemma_up_grew;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::steps::lemma_last_kept;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::{slot_uses_knew_earlier, slots_last};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::listed;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::lemma_kept_listed_noted;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::kept_rest::lemma_kept_listed_quiet;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::{all_host_cache_evidence_listed, one_listed};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    log_of, occurrence, record_start, TrackedHostCacheSlot, LogOwner, TransferSlots,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::{run_log, Sides};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{kept, same_handle, Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::Done;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_has, EventRef};
use vstd::prelude::*;

verus! {

/// **The session may continue with the sides `s`** and the free slots `free`, and everything else
/// as in `p`: what `slots_right` and `lists_right` say about the logs.
#[verifier::opaque]
pub(in crate::session::path) open spec fn stands<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    free: Seq<TransferSlots<B>>,
) -> bool {
    let (recs, reads) = (p.lists.0, p.lists.1);
    &&& s.live() && listed(p.host, s, p.lists, d) && slot_uses_knew_earlier(s, (recs, reads))
    &&& ready_for_record(s, None, p.next)
    &&& slots_ready_for_record(s, free, p.next) && evidence_listed(s, free, recs, reads)
        && slots_last(s, (recs, reads), free)
    &&& submission_tickets_current(s, recs, p.in_flight) && forall|i: int|
        0 <= i < p.landed.len() ==> #[trigger] outbox_of(s, recs, p.landed[i])
    &&& readers_before(s, readers_until(p)) && host_cache_slots_valid(
        s,
        (recs, reads),
        free,
        p.in_flight,
        p.next,
    )
}

/// What a call left that added nothing to a log, whether it failed or not.
#[verifier::opaque]
pub(in crate::session::path) open spec fn quiet<B: Backend>(s0: Sides<B>, s1: Sides<B>) -> bool {
    grew(s0, s1) && same_logs(s0, s1) && s1.hosts() == s0.hosts()
}

/// `quiet` is reflexive.
pub(in crate::session::path) proof fn lemma_quiet_same<B: Backend>(s: Sides<B>)
    requires
        s.inv(),
    ensures
        quiet(s, s),
{
    reveal(quiet);
    coral_runtime_runner::runner::record::between::lemma_grew_same(s);
    lemma_same_logs(s, s, s);
}

/// `quiet` is transitive.
pub(in crate::session::path) proof fn lemma_quiet_trans<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    s2: Sides<B>,
)
    requires
        quiet(s0, s1) && quiet(s1, s2),
    ensures
        quiet(s0, s2),
{
    reveal(quiet);
    lemma_grew_trans(s0, s1, s2);
    lemma_same_logs(s0, s1, s2);
}

/// **After one call on device `x` that submitted nothing** (`Sides::observe`, `Sides::release`),
/// `quiet` holds, and `stands` too if the session is live. The premises are what those calls
/// guarantee.
pub(in crate::session::path) proof fn lemma_quiet_call<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s0: Sides<B>,
    s1: Sides<B>,
    free: Seq<TransferSlots<B>>,
    x: usize,
    ok: bool,
)
    requires
        stands(p, d, s0, free),
        s0.inv() && s1.inv() && x < s0.devices().len() == s1.devices().len(),
        s1.arena() == s0.arena() && s1.sid() == s0.sid() && s1.hosts() == s0.hosts(),
        forall|y: int|
            0 <= y < s0.devices().len() && y != x ==> #[trigger] s1.devices()[y] == s0.devices()[y],
        kept(s0.devices()[x as int].view(), s1.devices()[x as int].view(), ok),
        s1.live() ==> ok,
    ensures
        quiet(s0, s1),
        s1.live() ==> stands(p, d, s1, free),
{
    let (v0, v1) = (s0.devices()[x as int].view(), s1.devices()[x as int].view());
    assert(kept(v0, v1, true) || kept(v0, v1, false));
    lemma_same_handle(v0, v1);
    lemma_quiet_logs(p, d, s0, s1, free, x);
}

/// The same for any call on device `x` that did not change its handle and its log
/// (`Sides::free_slot`).
pub(in crate::session::path) proof fn lemma_quiet_logs<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s0: Sides<B>,
    s1: Sides<B>,
    free: Seq<TransferSlots<B>>,
    x: usize,
)
    requires
        stands(p, d, s0, free),
        s0.inv() && s1.inv() && x < s0.devices().len() == s1.devices().len(),
        s1.arena() == s0.arena() && s1.sid() == s0.sid() && s1.hosts() == s0.hosts(),
        forall|y: int|
            0 <= y < s0.devices().len() && y != x ==> #[trigger] s1.devices()[y] == s0.devices()[y],
        same_handle(s0.devices()[x as int].view(), s1.devices()[x as int].view()),
        run_log(s1.devices()[x as int].view()) == run_log(s0.devices()[x as int].view()),
    ensures
        quiet(s0, s1),
        s1.live() ==> stands(p, d, s1, free),
{
    lemma_grew_quiet(s0, s1, x as int);
    lemma_no_log_moved(s0, s1, x as int);
    reveal(quiet);
    if s1.live() {
        reveal(stands);
        lemma_rests_quiet(s0, s1, None, p.next, x as int);
        lemma_listed_quiet(p.host, s0, s1, p.lists, d);
        lemma_evidence_quiet(p.host, s0, s1, p.lists, d, free, None);
        lemma_readers_quiet(s0, s1, readers_until(p));
        lemma_host_cache_evidence_listed(p, d, s0, s1, free);
        lemma_stands_later(p, d, s0, s1, free);
    }
}

/// The evidence of the host cache slots is still on the list if no log changed.
proof fn lemma_host_cache_evidence_listed<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s0: Sides<B>,
    s1: Sides<B>,
    free: Seq<TransferSlots<B>>,
)
    requires
        stands(p, d, s0, free) && grew(s0, s1) && same_logs(s0, s1),
    ensures
        all_host_cache_evidence_listed(s1, free, p.lists.0, p.lists.1),
        forall|x: TrackedHostCacheSlot<B>| #[trigger]
            one_listed(s0, x, p.lists.0, p.lists.1) ==> one_listed(s1, x, p.lists.0, p.lists.1),
{
    assert(listed(p.host, s0, p.lists, d) && all_host_cache_evidence_listed(
        s0,
        free,
        p.lists.0,
        p.lists.1,
    )) by {
        reveal(stands);
        reveal(host_cache_slots_valid);
    }
    let (s, l) = ((s0, s1), p.lists);
    lemma_kept_listed_quiet(p.host, s, l, d);
    assert(s.0 == s0 && s.1 == s1);
    assert(all_host_cache_evidence_listed(s.0, free, l.0, l.1) ==> all_host_cache_evidence_listed(
        s.1,
        free,
        l.0,
        l.1,
    ));
    assert forall|x: TrackedHostCacheSlot<B>| #[trigger]
        one_listed(s0, x, p.lists.0, p.lists.1) implies one_listed(s1, x, p.lists.0, p.lists.1) by {
        assert(one_listed(s.0, x, l.0, l.1) ==> one_listed(s.1, x, l.0, l.1));
    }
}

/// The hosts that only read have run no read at or after this occurrence.
pub(in crate::session::path) open spec fn readers_until<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
) -> EventRef {
    record_start(first_unread_record(p.lists.0, p.landed.len(), first_waiting(p.in_flight, p.next)))
}

/// `stands` in longer logs, given the clauses that do not follow from the growth alone.
pub(in crate::session::path) proof fn lemma_stands_later<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s0: Sides<B>,
    s1: Sides<B>,
    free: Seq<TransferSlots<B>>,
)
    requires
        stands(p, d, s0, free),
        grew(s0, s1) && s1.live(),
        listed(p.host, s1, p.lists, d) && ready_for_record(s1, None, p.next),
        evidence_listed(s1, free, p.lists.0, p.lists.1),
        readers_before(s1, readers_until(p)),
        all_host_cache_evidence_listed(s1, free, p.lists.0, p.lists.1) && forall|
            x: TrackedHostCacheSlot<B>,
        | #[trigger]
            one_listed(s0, x, p.lists.0, p.lists.1) ==> one_listed(s1, x, p.lists.0, p.lists.1),
    ensures
        stands(p, d, s1, free),
{
    let (recs, reads) = (p.lists.0, p.lists.1);
    reveal(stands);
    lemma_slots_grew(s0, s1, free, p.next, p.next);
    lemma_grew_stay(s0, s1);
    lemma_slots_len(s0, free, p.next);
    s0.lemma_counts();
    lemma_last_kept((s0, s1), (recs, reads), free);
    lemma_out_grew(s0, s1, (recs, reads), p.in_flight);
    lemma_kept_stands_later((s0, s1), (recs, reads), free, p.in_flight, (p.next, p.next));
    assert forall|i: int| 0 <= i < p.landed.len() implies #[trigger] outbox_of(
        s1,
        recs,
        p.landed[i],
    ) by {
        assert(outbox_of(s0, recs, p.landed[i]));
        reveal(outbox_of);
        let ((k, i2), l) = p.landed[i];
        lemma_finished_readback_grew(
            s0,
            s1,
            l,
            occurrence(k, recs[k as int].ws[i2]),
            B::slot(&l.slot),
        );
    }
}

/// The tickets in flight still belong to their records when the logs grow.
pub(in crate::session::path) proof fn lemma_out_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    l: (Seq<InvocationSubmission>, Seq<coral_runtime_runner::runner::record::kept::LoggedHostRead>),
    out: Seq<InFlightSubmission<B>>,
)
    requires
        submission_tickets_current(s0, l.0, out),
        grew(s0, s1) && slot_uses_knew_earlier(s0, l),
    ensures
        submission_tickets_current(s1, l.0, out),
{
    reveal(submission_tickets_current);
    assert forall|i: int, j: int|
        0 <= i < out.len() && 0 <= j
            < out[i].tickets_by_record@.len() implies record_tickets_current(
        s1,
        l.0,
        first_of(out[i]) + j,
        #[trigger] out[i].tickets_by_record@[j],
    ) by {
        lemma_record_tickets_current_later(
            s0,
            s1,
            l,
            first_of(out[i]) + j,
            out[i].tickets_by_record@[j],
        );
    }
}

/// The tickets of one record still belong to it when the logs grow.
pub(in crate::session::path) proof fn lemma_record_tickets_current_later<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    l: (Seq<InvocationSubmission>, Seq<coral_runtime_runner::runner::record::kept::LoggedHostRead>),
    k: int,
    f: DeviceTickets<B>,
)
    requires
        record_tickets_current(s0, l.0, k, f),
        grew(s0, s1) && slot_uses_knew_earlier(s0, l),
    ensures
        record_tickets_current(s1, l.0, k, f),
{
    reveal(record_tickets_current);
    lemma_record_tickets_grew(s0, s1, k as nat, l.0[k].ws, f);
    lemma_grew_stay(s0, s1);
    assert forall|j: int| 0 <= j < f.uploads@.len() implies has_last_use_in(
        s1,
        l.0,
        #[trigger] f.uploads@[j],
        k,
    ) by {
        reveal(has_last_use_in);
        let i = choose|i: int| #[trigger] staging_ticket_is_current(s0, l.0, f.uploads@[j], (k, i));
        lemma_up_grew((s0, s1), l, f.uploads@[j], (k, i));
        assert(staging_ticket_is_current(s1, l.0, f.uploads@[j], (k, i)));
    }
}

/// **`stands` after a `Saw` on log `at.0`** that knows the `Done` of its entry `at.1`.
pub(in crate::session::path) proof fn lemma_stands_noted<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s0: Sides<B>,
    s1: Sides<B>,
    free: Seq<TransferSlots<B>>,
    at: (LogOwner, int),
)
    requires
        stands(p, d, s0, free),
        noted(s0, s1, at.0, at.1) && s1.live(),
        exists|e: EventRef| #[trigger] entry_has(log_of(s0, at.0)[at.1], e),
    ensures
        grew(s0, s1),
        stands(p, d, s1, free),
        finished_at(s1, at.0, at.1),
{
    reveal(stands);
    lemma_noted(p.host, (s0, s1), p.lists, d, (None, p.next), at);
    lemma_evidence_noted(p.host, (s0, s1), p.lists, d, at, free, None);
    lemma_noted_readers(s0, s1, at.0, at.1, readers_until(p));
    lemma_kept_listed_noted(p.host, (s0, s1), p.lists, d, at);
    reveal(host_cache_slots_valid);
    lemma_stands_later(p, d, s0, s1, free);
}

} // verus!
