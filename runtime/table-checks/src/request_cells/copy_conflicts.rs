//! **A record that may go names no unit in a way that conflicts with a copy in flight**
//! (`RequestSlotPages::words_conflict_free`). Its batched requests are of request slots that have
//! no copy in flight. The words of two request slots are apart, and a unit out of the stock has no
//! state, while each unit that a copy holds has one. It is shown for the three kinds of batched
//! requests: those that leave one state each, those that leave one after each step, and those that
//! leave one on the way beside the last.
//!
//! `requests_conflict_free` says it of what a record tells each store.
#[cfg(verus_keep_ghost)]
use super::super::{
    frame_names::BatchedRequest, staged_facts::record_states::SpecUnitWords,
    store_driver::RequestStores,
};
#[cfg(verus_keep_ghost)]
use super::{
    states::{
        lemma_pieces_leave_one, pieces_leave_one, state_write_asked, single_state_writes_asked,
        request_words_said, state_at, multi_state_writes_asked, step_count_of_first,
        request_steps_asked, steps_said, written_unit_at, SingleStateWrites, MultiStateWrites,
        RecurrentStatePool,
    },
    states_stamped::words_empty_or_equal,
    way_rows::{way_state_write_asked, way_unit, ways_ask, ways_said, WayStateWrites},
    RequestSlotPages,
};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::proposed_steps::lemma_steps_in;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_index_digits;
use vstd::prelude::*;

verus! {

/// **What the record's batched requests tell each store conflicts with nothing that the copies in
/// flight hold.**
#[verifier::opaque]
pub open spec fn requests_conflict_free<S: RequestStores>(
    x: RequestSlotPages,
    actions: S::Actions,
) -> bool {
    forall|g: int|
        0 <= g < S::words_of(actions).len() ==> x.words_conflict_free(
            #[trigger] S::words_of(actions)[g],
        )
}

/// It follows from the request slots' words, which are what the batched requests tell
/// (`words_empty_or_equal`).
pub proof fn lemma_requests_conflict_free<S: RequestStores>(
    x: RequestSlotPages,
    actions: S::Actions,
    said: SpecUnitWords,
)
    requires
        words_empty_or_equal::<S>(actions, said) && x.words_conflict_free(said),
    ensures
        requests_conflict_free::<S>(x, actions),
{
    reveal(words_empty_or_equal);
    reveal(requests_conflict_free);
    assert forall|g: int| 0 <= g < S::words_of(actions).len() implies x.words_conflict_free(
        #[trigger] S::words_of(actions)[g],
    ) by {
        if S::words_of(actions)[g] != said {
            x.lemma_words_conflict_free_no_unit(S::words_of(actions)[g]);
        }
    }
}

/// It holds where the model keeps no states.
pub proof fn lemma_requests_conflict_free_no_states<S: RequestStores>(
    x: RequestSlotPages,
    actions: S::Actions,
)
    requires
        x.stores().units() is None,
    ensures
        requests_conflict_free::<S>(x, actions),
{
    reveal(requests_conflict_free);
    assert forall|g: int| 0 <= g < S::words_of(actions).len() implies x.words_conflict_free(
        #[trigger] S::words_of(actions)[g],
    ) by {
        x.lemma_words_conflict_free_no_unit(S::words_of(actions)[g]);
    }
}

/// The unit that request slot `p` of a copy has is written by no batched request of another request
/// slot, and is not in the stock. If it is `p`'s own, no other request slot reads it.
proof fn lemma_held_unit(x: RequestSlotPages, u: RecurrentStatePool, p: int, unit: int, alone: bool)
    requires
        x.inv() && x.stores().units() == Some(u) && x.has_unit(p, unit, alone),
    ensures
        unit > 0,
        forall|q: int|
            q != p && #[trigger] u.is_allocated(q) ==> u.next_unit_words(q).write_unit != unit && (
            alone ==> u.next_unit_words(q).read_unit != unit),
        forall|k: int| 0 <= k < u.free_unit_count() ==> #[trigger] u.stock(k) != unit,
{
    x.lemma_parts();
    x.stores().lemma_records();
    u.lemma_words(p);
    u.lemma_reads(p);
    assert forall|q: int| q != p && #[trigger] u.is_allocated(q) implies u.next_unit_words(
        q,
    ).write_unit != unit && (alone ==> u.next_unit_words(q).read_unit != unit) by {
        u.lemma_apart(p, q);
    }
    assert forall|k: int| 0 <= k < u.free_unit_count() implies #[trigger] u.stock(k) != unit by {
        u.lemma_stock(k);
    }
}

/// **Batched requests that leave one state each conflict with no copy.**
pub proof fn lemma_single_state_writes_conflict_free(
    x: RequestSlotPages,
    u: RecurrentStatePool,
    g: SingleStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    from: nat,
)
    requires
        x.inv() && x.stores().units() == Some(u) && single_state_writes_asked(u, g, batch, from)
            && request_words_said(said, g),
        forall|i: int| 0 <= i < g.requests.len() ==> !x.moved((#[trigger] g.requests[i]).0 as int),
    ensures
        x.words_conflict_free(said),
{
    reveal(single_state_writes_asked);
    reveal(request_words_said);
    assert forall|p: int, unit: int, alone: bool|
        0 <= p < x.stores().request_slot_holders().len() && x.moved(p) && #[trigger] x.has_unit(
            p,
            unit,
            alone,
        ) implies {
        &&& forall|i: int| 0 <= i < said.writes.len() ==> #[trigger] said.writes[i] != unit
        &&& alone ==> forall|b: int|
            0 <= b < said.reads.len() ==> (#[trigger] said.reads[b]).from != unit
    } by {
        lemma_held_unit(x, u, p, unit, alone);
        assert forall|i: int| 0 <= i < said.writes.len() implies #[trigger] said.writes[i]
            != unit by {
            lemma_index_digits(i as nat, g.words.len(), g.keeps as nat);
            let (b, j) = (i / g.keeps, i % g.keeps);
            assert(written_unit_at(said, g.keeps, b, j) == said.writes[i]);
            assert(state_write_asked(u, g, batch[b], b, from) && !x.moved(g.requests[b].0 as int));
            assert(u.is_allocated(g.requests[b].0 as int));
        }
        assert forall|b: int| alone && 0 <= b < said.reads.len() implies (
        #[trigger] said.reads[b]).from != unit by {
            assert(state_write_asked(u, g, batch[b], b, from) && !x.moved(g.requests[b].0 as int));
            assert(u.is_allocated(g.requests[b].0 as int));
        }
    }
    x.lemma_words_conflict_free(said);
}

/// **Batched requests that leave a state after each step, or, as a piece, after the last one,
/// conflict with no copy**: these units come out of the stock.
pub proof fn lemma_state_steps_conflict_free(
    x: RequestSlotPages,
    u: RecurrentStatePool,
    g: MultiStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    bounds: (nat, nat),
)
    requires
        x.inv() && x.stores().units() == Some(u) && multi_state_writes_asked(
            u,
            g,
            batch,
            bounds.0,
            bounds.1,
        ) && steps_said(said, u, g),
        forall|i: int|
            0 <= i < g.request_slots.len() ==> !x.moved(#[trigger] g.request_slots[i] as int),
    ensures
        x.words_conflict_free(said),
{
    lemma_pieces_leave_one(u, g, batch, bounds);
    reveal(pieces_leave_one);
    reveal(multi_state_writes_asked);
    reveal(steps_said);
    assert forall|p: int, unit: int, alone: bool|
        0 <= p < x.stores().request_slot_holders().len() && x.moved(p) && #[trigger] x.has_unit(
            p,
            unit,
            alone,
        ) implies {
        &&& forall|i: int| 0 <= i < said.writes.len() ==> #[trigger] said.writes[i] != unit
        &&& alone ==> forall|b: int|
            0 <= b < said.reads.len() ==> (#[trigger] said.reads[b]).from != unit
    } by {
        lemma_held_unit(x, u, p, unit, alone);
        assert forall|i: int| 0 <= i < said.writes.len() implies #[trigger] said.writes[i]
            != unit by {
            lemma_index_digits(i as nat, g.request_slots.len(), g.keeps as nat);
            let (b, j) = (i / g.keeps, i % g.keeps);
            assert(written_unit_at(said, g.keeps, b, j) == said.writes[i]);
            if let Some(x) = state_at(g, b, j) {
                assert(0 <= x < g.ends@[b].len());
                let k = step_count_of_first(g.ends, b) + x;
                lemma_steps_in(g.ends, 0, b);
                lemma_steps_in(g.ends, b + 1, g.request_slots.len() as int);
                assert(0 <= k < u.free_unit_count() && u.stock(k) != unit);
            }
        }
        assert forall|b: int| alone && 0 <= b < said.reads.len() implies (
        #[trigger] said.reads[b]).from != unit by {
            assert(request_steps_asked(u, g, batch[b], b) && !x.moved(g.request_slots[b] as int));
            assert(u.is_allocated(g.request_slots[b] as int));
        }
    }
    x.lemma_words_conflict_free(said);
}

/// **Batched requests with a state on the way conflict with no copy.** That state goes into a unit
/// out of the stock, beside the unit of the last state.
pub proof fn lemma_way_state_writes_conflict_free(
    x: RequestSlotPages,
    u: RecurrentStatePool,
    g: WayStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    from: nat,
)
    requires
        x.inv() && x.stores().units() == Some(u) && ways_ask(u, g, batch, from) && ways_said(
            said,
            u,
            g,
        ),
        forall|i: int| 0 <= i < g.requests.len() ==> !x.moved((#[trigger] g.requests[i]).0 as int),
    ensures
        x.words_conflict_free(said),
{
    reveal(ways_ask);
    reveal(ways_said);
    assert forall|p: int, unit: int, alone: bool|
        0 <= p < x.stores().request_slot_holders().len() && x.moved(p) && #[trigger] x.has_unit(
            p,
            unit,
            alone,
        ) implies {
        &&& forall|i: int| 0 <= i < said.writes.len() ==> #[trigger] said.writes[i] != unit
        &&& alone ==> forall|b: int|
            0 <= b < said.reads.len() ==> (#[trigger] said.reads[b]).from != unit
    } by {
        lemma_held_unit(x, u, p, unit, alone);
        assert forall|i: int| 0 <= i < said.writes.len() implies #[trigger] said.writes[i]
            != unit by {
            lemma_index_digits(i as nat, g.words.len(), 2);
            let (b, j) = (i / 2, i % 2);
            assert(written_unit_at(said, 2, b, 0) == said.writes[b * 2 + 0] && written_unit_at(
                said,
                2,
                b,
                1,
            ) == said.writes[b * 2 + 1]);
            assert(way_state_write_asked(u, g, batch[b], b, from) && !x.moved(
                g.requests[b].0 as int,
            ));
            assert(u.is_allocated(g.requests[b].0 as int));
            if j == 0 && g.way[b] > 0 {
                assert(way_unit(u, g, b) == u.stock(g.at[b]));
            }
        }
        assert forall|b: int| alone && 0 <= b < said.reads.len() implies (
        #[trigger] said.reads[b]).from != unit by {
            assert(way_state_write_asked(u, g, batch[b], b, from) && !x.moved(
                g.requests[b].0 as int,
            ));
            assert(u.is_allocated(g.requests[b].0 as int));
        }
    }
    x.lemma_words_conflict_free(said);
}

} // verus!
