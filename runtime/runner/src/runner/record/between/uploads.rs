//! **An upload's ticket names its entry**: a call of the record that staged bytes. The ticket's
//! `Done` is therefore one that the session's list may hold (`lemma_done_listed_ticket`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;

verus! {

/// `t` is the ticket of an upload of record `k`.
#[verifier::opaque]
pub closed spec fn of_upload<B: Backend>(s: Sides<B>, k: nat, t: (usize, B::Ticket)) -> bool {
    exists|n: int| #[trigger] upload_entry(s, k, t, n)
}

/// `t` is the ticket of entry `n` of its device's log: a call of record `k` that staged bytes.
pub closed spec fn upload_entry<B: Backend>(
    s: Sides<B>,
    k: nat,
    t: (usize, B::Ticket),
    n: int,
) -> bool {
    let v = s.devices()[t.0 as int].view();
    let log = run_log(v);
    &&& (t.0 as int) < s.devices().len() && 0 <= n < log.len()
    &&& log[n] is Op && log[n]->Op_at.step == k && log[n]->Op_staged is Some
    &&& tokens(&t.1) == entry_tokens(s.sid(), v.device, log[n])
}

/// The entry of an upload's ticket.
pub(super) proof fn lemma_of_upload<B: Backend>(s: Sides<B>, k: nat, t: (usize, B::Ticket)) -> (n:
    int)
    requires
        of_upload(s, k, t),
    ensures
        (t.0 as int) < s.devices().len() && 0 <= n < run_log(s.devices()[t.0 as int].view()).len(),
        run_log(s.devices()[t.0 as int].view())[n] is Op && run_log(
            s.devices()[t.0 as int].view(),
        )[n]->Op_staged is Some,
        tokens(&t.1) == entry_tokens(
            s.sid(),
            s.devices()[t.0 as int].view().device,
            run_log(s.devices()[t.0 as int].view())[n],
        ),
{
    reveal(of_upload);
    choose|n: int| #[trigger] upload_entry(s, k, t, n)
}

/// The ticket of an upload stays one as the logs grow (`of_upload`).
pub proof fn lemma_of_upload_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    k: nat,
    t: (usize, B::Ticket),
)
    requires
        of_upload(s0, k, t),
        grew(s0, s1),
    ensures
        of_upload(s1, k, t),
{
    reveal(of_upload);
    reveal(grew);
    reveal(same_handle);
    let d = t.0 as int;
    let n = choose|n: int| #[trigger] upload_entry(s0, k, t, n);
    assert(same_handle(s0.devices()[d].view(), s1.devices()[d].view()));
    let (l0, l1) = (run_log(s0.devices()[d].view()), run_log(s1.devices()[d].view()));
    assert(l0 == l1.subrange(0, l0.len() as int));
    assert(l1[n] == l0[n]);
    assert(upload_entry(s1, k, t, n));
}

/// Every upload of record `k` is a call that staged bytes.
pub closed spec fn uploads_stage<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
) -> bool {
    forall|i: int|
        0 <= i < ws.len() && (#[trigger] ws[i]).work is Upload ==> {
            let x = log_of(s, placed[i].0)[placed[i].1 as int];
            x is Op && x->Op_at.step == k && x->Op_staged is Some
        }
}

/// Every upload of a submitted record is a call that staged bytes (`uploads_stage`): a replay holds
/// launches only.
pub(super) proof fn lemma_uploads_stage<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    s: Sides<B>,
    placed: Seq<(LogOwner, nat)>,
    held: (Seq<HeldSets>, SlotBytesLeft),
)
    requires
        entries_match_events(k, rec, s, placed, held),
        placed.len() == rec.2.len(),
    ensures
        uploads_stage(s, rec.0, rec.2, placed),
{
    let ws = rec.2;
    assert forall|i: int| 0 <= i < ws.len() && (#[trigger] ws[i]).work is Upload implies ({
        let x = log_of(s, placed[i].0)[placed[i].1 as int];
        x is Op && x->Op_at.step == rec.0 && x->Op_staged is Some
    }) by {
        assert(placed[i] == placed[i]);
        reveal(entry_matches_event);
        reveal(entry_has);
        let x = log_of(s, placed[i].0)[placed[i].1 as int];
        if x is Replay {
            let (first, run) = super::super::replayed::lemma_replay_lists(
                rec,
                i,
                owner_id(s, ws[i].owner),
                x,
                captures_of(s, placed[i].0),
                held.0,
            );
            reveal(run_of_record);
            let q = i - first;
            assert(0 <= q < run.len() && run[q].ix.len() >= 0);
            assert(rec.2[first + q].work is Launch);
            assert(first + q == i);
        }
    }
}

/// The ticket of upload event `i`, which the submission placed.
pub(super) proof fn lemma_upload_ticket<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    i: int,
    t: (usize, B::Ticket),
)
    requires
        uploads_stage(s, k, ws, placed),
        0 <= i < ws.len() && ws[i].work is Upload && ws[i].owner == LogOwner::Device(t.0) && (
        t.0 as int) < s.devices().len(),
        placed[i].0 == ws[i].owner && placed[i].1 < log_of(s, ws[i].owner).len(),
        tokens(&t.1) == entry_tokens(
            s.sid(),
            s.devices()[t.0 as int].view().device,
            log_of(s, ws[i].owner)[placed[i].1 as int],
        ),
    ensures
        of_upload(s, k, t),
{
    reveal(of_upload);
    assert(upload_entry(s, k, t, placed[i].1 as int));
}

} // verus!
