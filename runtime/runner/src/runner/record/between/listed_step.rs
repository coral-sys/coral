//! **How the list of a record's readbacks grows**, in open terms for the path: `listed_events` is
//! closed.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;

verus! {

/// **How the list of a record's readbacks grows by one event**, for readers outside this module.
pub proof fn lemma_listed_step(ws: Seq<EventWork>, n: int)
    ensures
        listed_events(ws, true, 0).len() == 0,
        0 <= n < ws.len() && ws[n].work is Read ==> listed_events(ws, true, n + 1) == listed_events(
            ws,
            true,
            n,
        ).push(n as nat),
        0 <= n < ws.len() && !(ws[n].work is Read) ==> listed_events(ws, true, n + 1)
            == listed_events(ws, true, n),
{
}

} // verus!
