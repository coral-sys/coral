//! **When an event is the last of its owner**, and that only the tickets of a launch depend on it.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo strips what reads them")
)]
use super::*;

verus! {

/// **An event is the last of its owner when no later entry and no later slice is on the owner.**
/// `p`: the event, the first slice and the entry.
pub(super) proof fn lemma_owner_ends<B: Backend>(
    s: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    w: work_list::WorkList,
    runs: ReplaySlices<B>,
    p: (int, int, int),
)
    requires
        holds_unsliced_events(w, runs.at@) && at_place(w, runs.at@, p) && rec.2 == w@ && runs_fit(
            s,
            rec,
            runs,
        ),
        p.0 < w@.len() && p.2 < w.spec_unsliced_entries().len() && w.spec_unsliced_entries()[p.2].0
            == p.0,
        forall|a: int|
            p.2 < a < w.spec_unsliced_entries().len() ==> (
            #[trigger] w.spec_unsliced_entries()[a]).1.owner != w@[p.0].owner,
        forall|a: int|
            p.1 <= a < runs.at@.len() ==> w@[p.0].owner != LogOwner::Device(
                (#[trigger] runs.at@[a]).dev,
            ),
    ensures
        last_on_owner(w@, p.0),
{
    let (own, at) = (w.spec_unsliced_entries(), runs.at@);
    assert forall|e: int| p.0 < e < w@.len() implies (#[trigger] w@[e]).owner != w@[p.0].owner by {
        if in_slice(at, e) {
            reveal(in_slice);
            let a = choose|a: int| 0 <= a < at.len() && (#[trigger] at[a]).lo <= e < at[a].hi;
            runs_at::lemma_slice_owner(s, rec, runs, a, e);
            assert(a >= p.1) by {
                reveal(at_place);
            }
        } else {
            if forall|a: int| 0 <= a < own.len() ==> (#[trigger] own[a]).0 != e {
                lemma_rest_slice(w, at, e);
            }
            let a = choose|a: int| 0 <= a < own.len() && (#[trigger] own[a]).0 == e;
            lemma_rest_entry(w, at, a);
            assert(a > p.2);
        }
    }
}

/// Only a launch's tickets ask whether it ends its owner, so an upload or a readback need not look:
/// the flag `id.2` must be right for a launch alone.
pub(super) proof fn lemma_only_a_launch_ends_an_owner<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, Seq<EventWork>),
    id: (int, usize, bool),
    sl0: Seq<TransferSlots<B>>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
)
    requires
        device_tickets::<B>(s, rec, id, sl0, c, r),
        // The owner's last launch gives a ticket, and no other launch does.
        rec.1[id.0].work is Launch ==> id.2 == last_on_owner(rec.1, id.0),
    ensures
        device_tickets::<B>(s, rec, (id.0, id.1, last_on_owner(rec.1, id.0)), sl0, c, r),
{
    reveal(device_tickets);
}

} // verus!
