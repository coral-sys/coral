//! **What the request slots' units say of a record whose batched requests leave a state on the way
//! is what the step's writer is promised of them** (`owned_rows::ways_owned`). This is a proof, so
//! no batched request's words need to be checked at run time. It is the counterpart of
//! `units_given`. That a batched request's last state goes to a unit of its own, and the one on the
//! way to a free one, is the units' own invariant.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    batch::{intermediate_offset_nat, Batch},
    frame_names::{told::same_rows, BatchedRequest},
    staged_facts::{
        owned_rows::{no_ways, store_owned, way_own, ways_owned},
        record_states::{cut_said, SpecUnitWords},
        written::ways::{kept_of, last_state_unit, steps_before_intermediate_state, way_cut},
    },
};
#[cfg(verus_keep_ghost)]
use super::{
    states::{
        state_write_asked, request_runs_to, single_state_writes_asked, request_words_said,
        written_unit_at, SingleStateWrites, RecurrentStatePool,
    },
    units_given::{lemma_units_owned, requests_in_distinct_request_slots},
    way_rows::{
        idle_cut_is_total, cuts_said, way_state_write_asked, way_request_is, ways_ask, ways_said,
        WayStateWrites,
    },
};
use vstd::prelude::*;

verus! {

/// The table of cuts is complete: 0, and then a word for each place of the class.
#[verifier::opaque]
pub open spec fn cuts_whole(said: SpecUnitWords, batch: Batch) -> bool {
    &&& batch.requests@.len() < said.cuts.len() && said.cuts[0] == 0 && cuts_said(said, batch.den())
    &&& forall|b: int|
        batch.requests@.len() <= b < said.cuts.len() - 1 ==> #[trigger] idle_cut_is_total(
            said.cuts,
            batch.den(),
            b,
        )
}

/// The words of batched request `b`, one by one.
proof fn lemma_request_words(
    said: SpecUnitWords,
    batch: Batch,
    u: RecurrentStatePool,
    g: WayStateWrites,
    from: nat,
    b: int,
)
    requires
        ways_ask(u, g, batch.den(), from) && ways_said(said, u, g) && 0 <= b
            < batch.requests@.len(),
    ensures
        batch.requests@.len() == g.requests.len() == g.way.len() && said.reads.len()
            == g.requests.len() && said.writes.len() == g.requests.len() * 2,
        u.inv() && u.is_allocated(g.requests[b].0 as int) && said.reads[b].from
            == u.next_unit_words(g.requests[b].0 as int).read_unit && last_state_unit(said, b)
            == u.next_unit_words(g.requests[b].0 as int).write_unit,
        1 <= said.reads[b].from < u.units() && said.reads[b].cell == 0 && 1 <= last_state_unit(
            said,
            b,
        ) < u.units(),
        kept_of(said, b) == if g.way[b] > 0 {
            u.stock(g.at[b]) as int
        } else {
            0
        },
        g.way[b] > 0 ==> 0 <= g.at[b] < u.free_unit_count() && g.who[g.at[b]] == b && 1 <= kept_of(
            said,
            b,
        ) < u.units(),
        batch.requests@[b].way is Some && steps_before_intermediate_state(batch, b) == g.way[b]
            && g.way[b] < batch.requests@[b].count,
{
    reveal(ways_ask);
    reveal(ways_said);
    reveal(way_request_is);
    batch.lemma_batch();
    let q = g.requests[b].0 as int;
    assert(way_state_write_asked(u, g, batch.den()[b], b, from));
    u.lemma_words(q);
    assert(written_unit_at(said, 2, b, 0) == said.writes[b * 2 + 0] && written_unit_at(
        said,
        2,
        b,
        1,
    ) == said.writes[b * 2 + 1]);
    assert(kept_of(said, b) == said.writes[b * 2] && last_state_unit(said, b) == said.writes[b * 2
        + 1]);
    if g.way[b] > 0 {
        u.lemma_stock(g.at[b]);
    }
}

/// The units of two batched requests are apart, and so are the two units of one.
proof fn lemma_requests_apart(
    said: SpecUnitWords,
    batch: Batch,
    u: RecurrentStatePool,
    g: WayStateWrites,
    from: nat,
    b: int,
    x: int,
)
    requires
        ways_ask(u, g, batch.den(), from) && ways_said(said, u, g)
            && requests_in_distinct_request_slots(g.requests) && 0 <= b < batch.requests@.len() && 0
            <= x < batch.requests@.len(),
    ensures
        b != x && kept_of(said, b) >= 1 ==> kept_of(said, b) != kept_of(said, x),
        b != x ==> last_state_unit(said, b) != last_state_unit(said, x) && last_state_unit(said, b)
            != said.reads[x].from,
        kept_of(said, b) != last_state_unit(said, x) && (kept_of(said, b) >= 1 ==> kept_of(said, b)
            != said.reads[x].from),
{
    lemma_request_words(said, batch, u, g, from, b);
    lemma_request_words(said, batch, u, g, from, x);
    let (q, t) = (g.requests[b].0 as int, g.requests[x].0 as int);
    if b != x {
        assert(q != t) by {
            reveal(requests_in_distinct_request_slots);
            if b < x {
                assert(g.requests[b].0 != g.requests[x].0);
            } else {
                assert(g.requests[x].0 != g.requests[b].0);
            }
        }
        u.lemma_apart(q, t);
        if g.way[b] > 0 && g.way[x] > 0 {
            u.lemma_stock_apart(g.at[b], g.at[x]);
        }
    }
    if g.way[b] > 0 {
        u.lemma_stock_no_word(g.at[b], t);
    }
}

/// Each word of the table of cuts.
proof fn lemma_cuts(said: SpecUnitWords, batch: Batch, b: int)
    requires
        cuts_whole(said, batch) && 0 <= b < said.cuts.len() - 1 && (b < batch.requests@.len()
            ==> batch.requests@[b].way is Some),
    ensures
        way_cut(said, batch, b),
{
    reveal(cuts_whole);
    batch.lemma_batch();
    if b < batch.requests@.len() {
        reveal(cuts_said);
        assert(cut_said(said.cuts, batch.den(), 2, b));
        assert(batch.den()[b].way == intermediate_offset_nat(batch.requests@[b].way));
    } else {
        assert(idle_cut_is_total(said.cuts, batch.den(), b));
    }
}

/// **The promise for a store of units in which each batched request writes two.**
pub proof fn lemma_ways_owned(
    said: SpecUnitWords,
    batch: Batch,
    u: RecurrentStatePool,
    g: WayStateWrites,
    from: nat,
)
    requires
        ways_ask(u, g, batch.den(), from) && ways_said(said, u, g)
            && requests_in_distinct_request_slots(g.requests) && cuts_whole(said, batch),
    ensures
        store_owned(said, batch, u.units() as int),
{
    let n = batch.requests@.len() as int;
    assert(said.reads.len() == n && said.writes.len() == n * 2) by {
        reveal(ways_ask);
        reveal(ways_said);
        batch.lemma_batch();
    }
    assert forall|b: int| 0 <= b < n implies 1 <= (#[trigger] said.reads[b]).from < u.units()
        && said.reads[b].cell == 0 by {
        lemma_request_words(said, batch, u, g, from, b);
    }
    assert forall|b: int| 0 <= b < n implies #[trigger] way_own(
        said,
        batch,
        u.units() as int,
        b,
    ) by {
        lemma_request_words(said, batch, u, g, from, b);
    }
    assert forall|b: int| 0 <= b < said.cuts.len() - 1 implies #[trigger] way_cut(
        said,
        batch,
        b,
    ) by {
        if b < n {
            lemma_request_words(said, batch, u, g, from, b);
        }
        lemma_cuts(said, batch, b);
    }
    assert forall|b: int, x: int|
        0 <= b < n && 0 <= x < n && b != x && kept_of(said, b) >= 1 implies #[trigger] kept_of(
        said,
        b,
    ) != #[trigger] kept_of(said, x) by {
        lemma_requests_apart(said, batch, u, g, from, b, x);
    }
    assert forall|b: int, x: int|
        0 <= b < n && 0 <= x < n && b != x implies #[trigger] last_state_unit(said, b)
        != #[trigger] last_state_unit(said, x) by {
        lemma_requests_apart(said, batch, u, g, from, b, x);
    }
    assert forall|b: int, x: int| 0 <= b < n && 0 <= x < n implies #[trigger] kept_of(said, b)
        != #[trigger] last_state_unit(said, x) by {
        lemma_requests_apart(said, batch, u, g, from, b, x);
    }
    assert forall|b: int, x: int|
        0 <= b < n && 0 <= x < n && kept_of(said, b) >= 1 implies #[trigger] kept_of(said, b) != (
    #[trigger] said.reads[x]).from by {
        lemma_requests_apart(said, batch, u, g, from, b, x);
    }
    assert forall|b: int, x: int|
        0 <= b < n && 0 <= x < n && last_state_unit(said, x)
            != said.reads[x].from implies #[trigger] last_state_unit(said, b) != (
    #[trigger] said.reads[x]).from by {
        lemma_requests_apart(said, batch, u, g, from, b, x);
    }
    reveal(cuts_whole);
    reveal(ways_owned);
}

/// **The same for a store in which each batched request writes one unit**, whose plan has no table
/// of cuts: `units_given::lemma_units_owned`, and no batched request leaves a state on the way.
pub proof fn lemma_ones_owned(
    said: SpecUnitWords,
    batch: Batch,
    asked: Seq<BatchedRequest>,
    u: RecurrentStatePool,
    g: SingleStateWrites,
    from: nat,
)
    requires
        same_rows(asked, batch.den()) && single_state_writes_asked(u, g, asked, from)
            && request_words_said(said, g) && g.keeps == 1 && requests_in_distinct_request_slots(
            g.requests,
        ) && said.cuts.len() == 0,
    ensures
        store_owned(said, batch, u.units() as int),
{
    reveal(same_rows);
    lemma_units_owned(said, batch, asked, u, g, from);
    reveal(no_ways);
    reveal(single_state_writes_asked);
    reveal(request_runs_to);
    batch.lemma_batch();
    assert forall|b: int| 0 <= b < batch.requests@.len() implies (
    #[trigger] batch.requests@[b]).way is None by {
        assert(state_write_asked(u, g, asked[b], b, from));
        assert(batch.den()[b].way == intermediate_offset_nat(batch.requests@[b].way));
    }
}

} // verus!
