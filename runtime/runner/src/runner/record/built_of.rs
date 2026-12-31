//! **The closed clauses of one record's work list, written out.** The form is that of
//! `kept::built_of`: one equality for each clause.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;

verus! {

/// `owner_in`, written out.
pub proof fn lemma_owner_in_lines<B: Backend>(s: Sides<B>, owner: LogOwner)
    ensures
        owner_in(s, owner) == match owner {
            LogOwner::Device(d) => d < s.devices().len(),
            LogOwner::Host(j) => j < s.hosts().len(),
        },
{
}

/// `events_in_order`, written out.
pub proof fn lemma_events_in_order_lines(k: nat, ws: Seq<EventWork>)
    ensures
        events_in_order(k, ws) == ({
            forall|i: int, j: int|
                0 <= i < j < ws.len() ==> ref_lt(
                    #[trigger] occurrence(k, ws[i]),
                    #[trigger] occurrence(k, ws[j]),
                ) || (ws[i].owner is Device && ws[j].owner is Device && ws[i].owner != ws[j].owner)
        }),
{
}

} // verus!
