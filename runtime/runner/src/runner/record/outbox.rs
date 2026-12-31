//! Where a record's readbacks land (`readback_tickets_at`), one event at a time: the ticket of the
//! `j`-th readback holds the slot of the outbox range its event names (the plan's range under the
//! record's frame, host included). A slot anywhere else, a staging slot of the filling owner say,
//! is refused by name (`InvocationRefused::WrongSlot`) before the readback is submitted.
use super::*;

verus! {

/// No event yet: no ticket and no outbox.
pub proof fn lemma_reads_empty<B: Backend>(ws: Seq<EventWork>)
    ensures
        readback_tickets_at::<B>(Seq::empty(), outboxes(ws, 0)),
{
}

/// One more event: the tickets still hold the outboxes named so far.
pub proof fn lemma_reads_step<B: Backend>(
    r0: Seq<B::Ticket>,
    r1: Seq<B::Ticket>,
    ws: Seq<EventWork>,
    i: int,
)
    requires
        0 <= i < ws.len(),
        readback_tickets_at::<B>(r0, outboxes(ws, i)),
        reads_step::<B>(r0, r1, ws[i]),
    ensures
        readback_tickets_at::<B>(r1, outboxes(ws, i + 1)),
{
    let b1 = outboxes(ws, i + 1);
    assert forall|j: int| 0 <= j < r1.len() implies (#[trigger] B::ticket_slot(&r1[j]) matches Some(
        v,
    ) && v.range == b1[j]) by {
        if j < r0.len() {
            assert(r1[j] == r0[j]);
            assert(B::ticket_slot(&r0[j]) is Some);
        } else {
            assert(r1[j] == r1.last());
        }
    }
}

} // verus!
