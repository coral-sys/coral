//! **Where the evidence a record leaves and holds came from**, said of the slots and the logs, for
//! the session's list: what `held_tokens_have_origin`, `latest_end_origin` and
//! `staging_slots_preserved` give one set, one `Done` and one slot at a time.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;

verus! {

/// Set `it.1` that event `it.0`'s call held: the `Done` that the record was given, the evidence of
/// one of the given staging slots or outboxes, the `Done` of an earlier host unit's entry, or, for
/// a copy of a kept slot, the evidence of a given kept slot. The call held no ticket.
pub proof fn lemma_held_came_from<B: Backend>(
    given: (Seq<TransferSlots<B>>, Option<SeenEnd>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    held: Seq<HeldSets>,
    s: Sides<B>,
    it: (int, int),
)
    requires
        held_tokens_have_origin(given.0, given.1, ws, placed, held, s),
        0 <= it.0 < held.len(),
    ensures
        held[it.0].0.len() == 0,
        0 <= it.1 < held[it.0].1.len() ==> (given.1 matches Some(dd) && held[it.0].1[it.1]
            == dd.tokens()) || (exists|d: int, jj: int|
            #![trigger given.0[d].stage@[jj]]
            0 <= d < given.0.len() && 0 <= jj < given.0[d].stage@.len() && (
            given.0[d].stage@[jj].last@ matches Some(c) && held[it.0].1[it.1] == c.done().tokens()))
            || (exists|d: int, jj: int|
            #![trigger given.0[d].reads@[jj]]
            0 <= d < given.0.len() && 0 <= jj < given.0[d].reads@.len() && (
            given.0[d].reads@[jj].last@ matches Some(dd) && held[it.0].1[it.1] == dd.tokens())) || (
        exists|j: int|
            #![trigger ws[j]]
            0 <= j < it.0 && j < placed.len() && ws[j].work is Host && held[it.0].1[it.1]
                == entry_dones(
                s.sid(),
                owner_id(s, ws[j].owner),
                log_of(s, ws[j].owner)[placed[j].1 as int],
            )) || (is_host_cache_copy(ws[it.0].work) && exists|d: int, jj: int|
            #![trigger given.0[d].kept@[jj]]
            0 <= d < given.0.len() && 0 <= jj < given.0[d].kept@.len() && kept_sets(
                given.0[d].kept@[jj],
            ).contains(held[it.0].1[it.1])),
{
    assert(held_from_at(given.0, given.1, ws, placed, held, s, it.0));
    if 0 <= it.1 < held[it.0].1.len() {
        let ts = held[it.0].1[it.1];
        assert(set_from(given.0, given.1, ws, placed, s, it.0, ts));
        if exists|j: int|
            #![trigger host_done_of(s, ws, placed, j)]
            0 <= j < it.0 && j < placed.len() && ws[j].work is Host && ts == host_done_of(
                s,
                ws,
                placed,
                j,
            ) {
            let j = choose|j: int|
                #![trigger host_done_of(s, ws, placed, j)]
                0 <= j < it.0 && j < placed.len() && ws[j].work is Host && ts == host_done_of(
                    s,
                    ws,
                    placed,
                    j,
                );
            assert(ws[j].work is Host);
        }
    }
}

/// **The first calls of a record held what the record was given**: if no host unit comes before
/// event `i`, its call held the end `e` that the record was given. Event `i` may itself be a host
/// unit.
pub proof fn lemma_held_given<B: Backend>(
    given: (Seq<TransferSlots<B>>, Option<SeenEnd>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    held: Seq<HeldSets>,
    s: Sides<B>,
    i: int,
)
    requires
        held_tokens_have_origin(given.0, given.1, ws, placed, held, s),
        0 <= i < held.len() && given.1 is Some,
        forall|j: int| 0 <= j < i ==> !((#[trigger] ws[j]).work is Host),
    ensures
        held[i].1.len() > 0 && held[i].1[0] == given.1->0.tokens(),
{
    assert(held_from_at(given.0, given.1, ws, placed, held, s, i));
    reveal(given_first);
}

/// The latest fill's `Done` after the record is the one that the record was given, or that of the
/// entry of one of its host units.
pub proof fn lemma_seen_came_from<B: Backend>(
    seen_in: Option<SeenEnd>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    s: Sides<B>,
    n: int,
    seen: Option<SeenEnd>,
)
    requires
        latest_end_origin(seen_in, ws, placed, s, n, seen),
    ensures
        seen == seen_in || (seen matches Some(dn) && exists|j: int|
            #![trigger ws[j]]
            0 <= j < n && j < placed.len() && ws[j].work is Host && dn.tokens() == entry_dones(
                s.sid(),
                owner_id(s, ws[j].owner),
                log_of(s, ws[j].owner)[placed[j].1 as int],
            )),
{
    if seen != seen_in {
        let dn = seen->0;
        let j = choose|j: int|
            #![trigger host_done_of(s, ws, placed, j)]
            0 <= j < n && j < placed.len() && ws[j].work is Host && dn.tokens() == host_done_of(
                s,
                ws,
                placed,
                j,
            );
        assert(ws[j].work is Host);
    }
}

/// Staging slot `j` that the record left has the evidence it was given with.
pub proof fn lemma_stage_came_from<B: Backend>(s0: TransferSlots<B>, s1: TransferSlots<B>, j: int)
    requires
        staging_slots_preserved(s0, s1),
        0 <= j < s1.stage@.len(),
    ensures
        j < s0.stage@.len(),
        s1.stage@[j].last == s0.stage@[j].last,
{
}

/// Device `d`'s slots after a whole record: one staging slot fewer for each upload there and one
/// outbox fewer for each readback, and each staging slot left lies where it lay.
pub(in crate::runner::record) proof fn lemma_used_terms<B: Backend>(
    s0: TransferSlots<B>,
    s1: TransferSlots<B>,
    ws: Seq<EventWork>,
    d: usize,
)
    requires
        staging_slots_preserved(s0, s1),
        slots_used(s0, s1, ws, d),
    ensures
        s1.stage@.len() + transfers_on_device_before(ws, d, ws.len() as int, true)
            == s0.stage@.len(),
        s1.reads@.len() + transfers_on_device_before(ws, d, ws.len() as int, false)
            == s0.reads@.len(),
        forall|j: int|
            0 <= j < s1.stage@.len() ==> B::slot(&(#[trigger] s1.stage@[j]).slot).range == B::slot(
                &s0.stage@[j].slot,
            ).range,
{
}

} // verus!
