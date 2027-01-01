//! **What the request slots' units say of a record whose batched requests leave a state on the
//! way**, beside the one after their last step (`BatchedRequest::way`). This is the counterpart of
//! `states` for a plan with such states. The last state goes where the request slot says: over the
//! one that the batched request starts from, or into the request slot's empty unit. The one on the
//! way goes into a unit out of the stock, which nobody reads and which holds nothing.
//!
//! Before the launch the caller shows that the words may go (`lemma_ways_go`). After it, the caller
//! shows that the units hold what was left and that nothing else is new (`lemma_ways_went`). That
//! covers two calls: the launch, and then the call that keeps the states on the way
//! (`RequestSlotPages::launch`, `RequestSlotPages::record_intermediate_states`).
//!
//! `RequestSlotPages::intermediate_state_words` reads the words off the units before the launch.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    batch::intermediate_offset_nat,
    frame_names::{first_token_index, step_numbered, BatchedRequest},
};
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_states::{cut_said, SpecUnitWords};
use coral_runtime_table_checks::staged_facts::record_states::RequestStateRead;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::state_records::{
    leaves_step, left_step, own_step, request_leaves, request_reads, says_batch, starts_in_own,
    word_said, written_word,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{
    cell_written, entry_words_allowed, entry_of, words_match_transition, lemma_entry, lemma_went,
    unit_of,
};
#[cfg(verus_keep_ghost)]
use super::left::{state_rests, states_after_leaving};
#[cfg(verus_keep_ghost)]
use super::states::{
    at_units, state_cells, states_below, states_came, units_went, written_unit_at,
    RecurrentStatePool,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::CellStep;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{no_steps_added, StoreCell};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use super::{RequestSlotPages, UnitWords};
use coral_runtime_table_checks::store_driver::RequestStateWords;
use vstd::prelude::*;

verus! {

/// The batched requests of a record that leave a state on the way.
pub ghost struct WayStateWrites {
    /// The request slot of each batched request, and the number of its last step.
    pub requests: Seq<(usize, u64)>,
    /// What the units say of each request slot.
    pub words: Seq<UnitWords>,
    /// How many steps of each stand before its state on the way; 0 if it leaves none.
    pub way: Seq<nat>,
    /// The states on the way, in the order in which they take units: the request slot, and the
    /// number of the step after which each is.
    pub ways: Seq<(usize, u64)>,
    /// Which of them belongs to each batched request. It says nothing of one that leaves none.
    pub at: Seq<int>,
    /// Which batched request each of them belongs to.
    pub who: Seq<int>,
}

/// The unit of the state on the way of batched request `b`.
// verus-lint: allow(no-new-open-spec): one place of the stock
pub open spec fn way_unit(u: RecurrentStatePool, g: WayStateWrites, b: int) -> usize {
    u.stock(g.at[b])
}

/// **The words of such a record**: what each batched request reads; as its first word the unit of
/// its state on the way, or 0 if it leaves none; and as its second the unit that its request slot
/// says.
#[verifier::opaque]
pub open spec fn ways_said(said: SpecUnitWords, u: RecurrentStatePool, g: WayStateWrites) -> bool {
    &&& said.reads == Seq::new(
        g.words.len(),
        |b: int|
            RequestStateRead {
                from: g.words[b].read_unit,
                cell: 0,
                has: g.words[b].has_prior_state,
            },
    ) && said.writes.len() == g.words.len() * 2
    &&& forall|b: int|
        0 <= b < g.words.len() ==> #[trigger] written_unit_at(said, 2, b, 0) == if g.way[b] > 0 {
            way_unit(u, g, b)
        } else {
            0
        }
    &&& forall|b: int|
        0 <= b < g.words.len() ==> #[trigger] written_unit_at(said, 2, b, 1)
            == g.words[b].write_unit
}

/// The table of the states on the way says where the batch has them.
#[verifier::opaque]
pub open spec fn cuts_said(said: SpecUnitWords, batch: Seq<BatchedRequest>) -> bool {
    forall|b: int| 0 <= b < batch.len() ==> #[trigger] cut_said(said.cuts, batch, 2, b)
}

/// Batched request `r` runs some steps, the last of which has number `last`. `way` of them stand
/// before its state on the way, and the last of these has number `step`. `parent` is the number of
/// the step before all of them, if there is one.
#[verifier::opaque]
pub open spec fn way_request_is(
    r: BatchedRequest,
    parent: Option<nat>,
    last: nat,
    way: nat,
    step: nat,
) -> bool {
    &&& r.way == Some(way) && way < r.count <= r.chain.len() && r.chain.last() == StepId(last)
    &&& way > 0 ==> r.chain[r.chain.len() - r.count + way - 1] == StepId(step)
    &&& r.before() == step_numbered(parent)
}

/// What is asked of batched request `b`: its request slot has a holder, its words are the request
/// slot's, and its steps that leave a state have numbers of at least `from`.
// verus-lint: allow(no-new-open-spec): what a caller shows of one row
pub open spec fn way_state_write_asked(
    u: RecurrentStatePool,
    g: WayStateWrites,
    r: BatchedRequest,
    b: int,
    from: nat,
) -> bool {
    let (q, i) = (g.requests[b].0 as int, g.at[b]);
    &&& q < u.request_slots() && u.is_allocated(q) && g.words[b] == u.next_unit_words(q) && from
        <= g.requests[b].1
    &&& g.way[b] > 0 ==> 0 <= i < g.ways.len() && g.who[i] == b && g.ways[i].0 == q && from
        <= g.ways[i].1
    &&& way_request_is(
        r,
        u.prior_step(q),
        g.requests[b].1 as nat,
        g.way[b],
        if g.way[b] > 0 {
            g.ways[i].1 as nat
        } else {
            0
        },
    )
}

/// State `i` on the way belongs to a batched request.
// verus-lint: allow(no-new-open-spec): two lists that point at each other
pub open spec fn way_owned(g: WayStateWrites, i: int) -> bool {
    let b = g.who[i];
    0 <= b < g.requests.len() && g.way[b] > 0 && g.at[b] == i
}

/// **What such a record asks before its launch**, which includes that the stock has a unit for each
/// state on the way.
#[verifier::opaque]
pub open spec fn ways_ask(
    u: RecurrentStatePool,
    g: WayStateWrites,
    batch: Seq<BatchedRequest>,
    from: nat,
) -> bool {
    &&& u.inv() && states_below(u, from) && batch.len() == g.requests.len() && g.words.len()
        == g.requests.len() && g.way.len() == g.requests.len() && g.at.len() == g.requests.len()
    &&& g.ways.len() <= u.free_unit_count() && g.who.len() == g.ways.len()
    &&& forall|b: int|
        0 <= b < g.requests.len() ==> way_state_write_asked(u, g, #[trigger] batch[b], b, from)
    &&& forall|i: int| 0 <= i < g.ways.len() ==> #[trigger] way_owned(g, i)
}

/// Batched request `b`, by the units: what it reads is the state of the step before. Its last state
/// goes where that one is, or where nothing is, and the one on the way goes where nothing is.
proof fn lemma_way_asked(
    u: RecurrentStatePool,
    g: WayStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    from: nat,
    b: int,
)
    requires
        ways_ask(u, g, batch, from) && ways_said(said, u, g) && 0 <= b < g.requests.len(),
    ensures
        ({
            let (w, r, v) = (g.words[b], batch[b], way_unit(u, g, b));
            &&& way_state_write_asked(u, g, r, b, from) && batch.len() == g.requests.len()
                && said.reads.len() == batch.len() && said.writes.len() == batch.len() * 2
            &&& 0 < w.read_unit < u.units() && 0 < w.write_unit < u.units() && said.reads[b] == (
            RequestStateRead { from: w.read_unit, cell: 0, has: w.has_prior_state })
            &&& said.writes[b * 2 + 1] == w.write_unit && said.writes[b * 2 + 0] == if g.way[b]
                > 0 {
                v
            } else {
                0
            }
            &&& r.way == Some(g.way[b]) && g.way[b] < r.count <= r.chain.len() && w.has_prior_state
                == (r.before() is Some)
            &&& left_step(batch, 2, b, 1) == StepId(g.requests[b].1 as nat) && leaves_step(
                batch,
                2,
                b,
                1,
            ) && leaves_step(batch, 2, b, 0) == (g.way[b] > 0)
            &&& w.has_prior_state ==> u.state_in(w.read_unit as int) is Some && u.state_in(
                w.read_unit as int,
            )->0 < from && r.before() == Some(StepId(u.state_in(w.read_unit as int)->0))
            &&& u.state_in(w.write_unit as int) is Some ==> w.has_prior_state && w.read_unit
                == w.write_unit
            &&& g.way[b] > 0 ==> 0 < v < u.units() && u.state_in(v as int) is None && left_step(
                batch,
                2,
                b,
                0,
            ) == StepId(g.ways[g.at[b]].1 as nat)
        }),
{
    reveal(ways_ask);
    reveal(ways_said);
    reveal(way_request_is);
    reveal(states_below);
    assert(written_unit_at(said, 2, b, 0) == said.writes[b * 2 + 0] && written_unit_at(
        said,
        2,
        b,
        1,
    ) == said.writes[b * 2 + 1]);
    assert(way_state_write_asked(u, g, batch[b], b, from));
    let (q, r) = (g.requests[b].0 as int, batch[b]);
    u.lemma_words(q);
    u.lemma_reads(q);
    if g.way[b] > 0 {
        u.lemma_stock(g.at[b]);
    }
    assert(own_step(batch, b, r.count - 1) == r.chain.last());
}

/// A number under 2 is the place of one of the batched request's two words.
proof fn lemma_way_word(
    u: RecurrentStatePool,
    g: WayStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    from: nat,
    x: (int, int),
    p: CellStep,
)
    requires
        ways_ask(u, g, batch, from) && ways_said(said, u, g) && request_leaves(
            said,
            batch,
            2,
            x,
            p,
        ),
    ensures
        0 <= x.0 < g.requests.len() && 0 <= x.1 < 2 && batch.len() == g.requests.len(),
        x.1 == 1 ==> p == (
            unit_of(g.words[x.0].write_unit as int),
            StepId(g.requests[x.0].1 as nat),
        ),
        x.1 == 0 ==> g.way[x.0] > 0 && p == (
            unit_of(way_unit(u, g, x.0) as int),
            StepId(g.ways[g.at[x.0]].1 as nat),
        ),
{
    assert(batch.len() == g.requests.len()) by {
        reveal(ways_ask);
    }
    lemma_way_asked(u, g, said, batch, from, x.0);
    assert(x.1 == 0 || x.1 == 1);
}

/// **They may go** (`words_match_transition`).
pub proof fn lemma_ways_go(
    u: RecurrentStatePool,
    g: WayStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    from: nat,
)
    requires
        ways_ask(u, g, batch, from) && ways_said(said, u, g) && cuts_said(said, batch),
    ensures
        words_match_transition(said, at_units(u, said, batch, 2), 2),
{
    let held = state_cells(u);
    assert(batch.len() == g.requests.len() && g.words.len() == g.requests.len()) by {
        reveal(ways_ask);
    }
    assert(said.reads.len() == batch.len() && said.writes.len() == batch.len() * 2) by {
        reveal(ways_said);
    }
    assert(says_batch(entry_of(said, batch, 2), said, batch, 2)) by {
        assert forall|b: int| 0 <= b < batch.len() implies 0 < (#[trigger] batch[b]).count
            <= batch[b].chain.len() && batch[b].way is Some && said.reads[b].has == (
        batch[b].before() is Some) by {
            lemma_way_asked(u, g, said, batch, from, b);
        }
        assert forall|b: int, j: int|
            0 <= b < batch.len() && 0 <= j < 2 implies #[trigger] word_said(
            said,
            batch,
            2,
            b,
            j,
        ) by {
            lemma_way_asked(u, g, said, batch, from, b);
            assert(j == 0 || j == 1);
        }
        assert forall|b: int| 0 <= b < batch.len() implies #[trigger] starts_in_own(
            said,
            batch,
            2,
            b,
        ) by {
            reveal(starts_in_own);
            lemma_way_asked(u, g, said, batch, from, b);
            assert(u.inv()) by {
                reveal(ways_ask);
            }
            u.lemma_words(g.requests[b].0 as int);
            assert(written_word(said, 2, b, 1) == said.writes[b * 2 + 1]);
        }
        lemma_entry(said, batch, 2);
        reveal(cuts_said);
        reveal(says_batch);
    }
    reveal(entry_words_allowed);
    assert forall|b: int, p: CellStep| #[trigger] request_reads(said, batch, b, p) implies held(
        p.0,
    ) is Some && p.1 == StepId(held(p.0)->0 as nat) by {
        lemma_way_asked(u, g, said, batch, from, b);
    }
    assert forall|x: (int, int), p: CellStep| #[trigger]
        request_leaves(said, batch, 2, x, p) && held(p.0) is Some implies exists|b: int| #[trigger]
        request_reads(said, batch, b, (p.0, StepId(held(p.0)->0 as nat))) by {
        lemma_way_word(u, g, said, batch, from, x, p);
        lemma_way_asked(u, g, said, batch, from, x.0);
        assert(request_reads(said, batch, x.0, (p.0, StepId(held(p.0)->0 as nat))));
    }
    assert forall|b: int, x: (int, int), p: CellStep| #[trigger]
        request_reads(said, batch, b, p) implies !#[trigger] request_leaves(
        said,
        batch,
        2,
        x,
        p,
    ) by {
        if request_leaves(said, batch, 2, x, p) {
            lemma_way_asked(u, g, said, batch, from, b);
            lemma_way_word(u, g, said, batch, from, x, p);
            lemma_way_asked(u, g, said, batch, from, x.0);
            reveal(ways_ask);
        }
    }
}

/// The two states of batched request `b` after the launch, each in its unit.
proof fn lemma_way_came(
    units: (RecurrentStatePool, RecurrentStatePool, RecurrentStatePool),
    g: WayStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    from: nat,
    record: u64,
    b: int,
)
    requires
        ways_ask(units.0, g, batch, from) && ways_said(said, units.0, g) && 0 <= b
            < g.requests.len(),
        units_went(units.0, units.1, g.requests, g.requests.len() as int, g.words, record)
            && states_came(units.0, units.1, g.requests, g.words),
        states_after_leaving(units.1, units.2, g.ways, g.ways.len() as int, record),
    ensures
        units.2.state_in(g.words[b].write_unit as int) == Some(g.requests[b].1 as nat),
        g.way[b] > 0 ==> units.2.state_in(way_unit(units.0, g, b) as int) == Some(
            g.ways[g.at[b]].1 as nat,
        ),
{
    let (was, mid, now) = units;
    lemma_way_asked(was, g, said, batch, from, b);
    reveal(units_went);
    reveal(states_came);
    reveal(states_after_leaving);
    reveal(RecurrentStatePool::unchanged_except);
    let q = g.requests[b].0 as int;
    assert(mid.is_allocated(q) == was.is_allocated(q));
    assert(now.slot_unchanged(mid, q));
    now.lemma_reads(q);
    assert(mid.next_unit_words(q).read_unit == g.words[b].write_unit);
    if g.way[b] > 0 {
        let i = g.at[b];
        mid.lemma_same_stock(was);
        assert(mid.stock(i) == was.stock(i));
        assert(state_rests(mid, now, g.ways, i));
        now.lemma_rests(mid.stock(i) as int, g.ways[i].1 as nat);
    }
}

/// Batched request `b` writes unit `x`, for its last state or for its state on the way.
// verus-lint: allow(no-new-open-spec): one of two units
pub open spec fn way_wrote(u: RecurrentStatePool, g: WayStateWrites, b: int, x: int) -> bool {
    x == g.words[b].write_unit || (g.way[b] > 0 && x == way_unit(u, g, b))
}

/// A unit that no batched request wrote holds what it held.
proof fn lemma_way_beside(
    units: (RecurrentStatePool, RecurrentStatePool, RecurrentStatePool),
    g: WayStateWrites,
    batch: Seq<BatchedRequest>,
    from: nat,
    record: u64,
    x: int,
)
    requires
        ways_ask(units.0, g, batch, from) && 0 <= x < units.0.units() && units.2.state_in(
            x,
        ) is Some,
        units_went(units.0, units.1, g.requests, g.requests.len() as int, g.words, record)
            && states_came(units.0, units.1, g.requests, g.words),
        states_after_leaving(units.1, units.2, g.ways, g.ways.len() as int, record),
        forall|b: int| 0 <= b < g.requests.len() ==> !#[trigger] way_wrote(units.0, g, b, x),
    ensures
        units.2.state_in(x) == units.0.state_in(x),
{
    let (was, mid, now) = units;
    reveal(ways_ask);
    reveal(units_went);
    reveal(states_came);
    reveal(states_after_leaving);
    mid.lemma_same_stock(was);
    assert forall|b: int| 0 <= b < g.words.len() implies x != (
    #[trigger] g.words[b]).write_unit by {
        assert(!way_wrote(was, g, b, x));
    }
    assert forall|i: int| 0 <= i < g.ways.len() implies x != #[trigger] mid.stock(i) by {
        assert(way_owned(g, i));
        assert(!way_wrote(was, g, g.who[i], x));
        assert(mid.stock(i) == was.stock(i));
    }
    assert(now.state_in(x) == mid.state_in(x));
    assert(mid.state_in(x) == was.state_in(x));
}

/// **After the launch the units hold what the batched requests left, and nothing else is new.**
/// `units`: before the launch, after it, and after the states on the way. Every step of the record
/// has a number under `to`.
pub proof fn lemma_ways_went(
    units: (RecurrentStatePool, RecurrentStatePool, RecurrentStatePool),
    g: WayStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    bounds: (nat, nat),
    record: u64,
)
    requires
        ways_ask(units.0, g, batch, bounds.0) && ways_said(said, units.0, g) && bounds.0
            <= bounds.1,
        units_went(units.0, units.1, g.requests, g.requests.len() as int, g.words, record)
            && states_came(units.0, units.1, g.requests, g.words),
        states_after_leaving(units.1, units.2, g.ways, g.ways.len() as int, record),
        forall|b: int| 0 <= b < g.requests.len() ==> (#[trigger] g.requests[b]).1 < bounds.1,
        forall|i: int| 0 <= i < g.ways.len() ==> (#[trigger] g.ways[i]).1 < bounds.1,
    ensures
        no_steps_added(at_units(units.0, said, batch, 2).after, state_cells(units.2))
            && states_below(units.2, bounds.1),
{
    let (was, mid, now) = units;
    let (held, after) = (state_cells(was), state_cells(now));
    assert(now.units() == was.units() && g.words.len() == g.requests.len() && batch.len()
        == g.requests.len()) by {
        reveal(units_went);
        reveal(states_after_leaving);
        reveal(ways_ask);
    }
    assert forall|x: (int, int), p: CellStep| #[trigger]
        request_leaves(said, batch, 2, x, p) implies after(p.0) is Some && p.1 == StepId(
        after(p.0)->0 as nat,
    ) by {
        lemma_way_word(was, g, said, batch, bounds.0, x, p);
        lemma_way_asked(was, g, said, batch, bounds.0, x.0);
        lemma_way_came(units, g, said, batch, bounds.0, record, x.0);
    }
    // Either a batched request wrote the unit, or it holds what it held.
    assert forall|u: int|
        0 <= u < now.units() && (#[trigger] now.state_in(u)) is Some implies now.state_in(u)->0
        < bounds.1 && (now.state_in(u) == was.state_in(u) || cell_written(
        said,
        batch,
        2,
        unit_of(u),
    )) by {
        if exists|b: int| 0 <= b < g.requests.len() && #[trigger] way_wrote(was, g, b, u) {
            let b = choose|b: int| 0 <= b < g.requests.len() && #[trigger] way_wrote(was, g, b, u);
            lemma_way_asked(was, g, said, batch, bounds.0, b);
            lemma_way_came(units, g, said, batch, bounds.0, record, b);
            assert(g.requests[b].1 < bounds.1);
            reveal(cell_written);
            if u == g.words[b].write_unit {
                assert(request_leaves(
                    said,
                    batch,
                    2,
                    (b, 1),
                    (unit_of(u), left_step(batch, 2, b, 1)),
                ));
            } else {
                assert(g.ways[g.at[b]].1 < bounds.1);
                assert(request_leaves(
                    said,
                    batch,
                    2,
                    (b, 0),
                    (unit_of(u), left_step(batch, 2, b, 0)),
                ));
            }
        } else {
            lemma_way_beside(units, g, batch, bounds.0, record, u);
            reveal(ways_ask);
            reveal(states_below);
        }
    }
    assert forall|at: StoreCell|
        #![trigger after(at)]
        after(at) is Some && !cell_written(said, batch, 2, at) implies after(at) == held(at) by {
        assert(now.state_in(at.unit) is Some);
    }
    lemma_went(held, after, said, batch, 2);
    reveal(states_below);
}

/// The first `n` batched requests have their words: what each reads, the unit of its state on the
/// way or 0, and the unit that its request slot writes.
#[verifier::opaque]
spec fn words_made(
    u: RecurrentStatePool,
    g: WayStateWrites,
    reads: Seq<RequestStateRead>,
    writes: Seq<usize>,
    n: int,
) -> bool {
    &&& reads.len() == n && writes.len() == n * 2
    &&& forall|x: int|
        0 <= x < n ==> #[trigger] reads[x] == (RequestStateRead {
            from: g.words[x].read_unit,
            cell: 0,
            has: g.words[x].has_prior_state,
        })
    &&& forall|x: int|
        0 <= x < n ==> #[trigger] writes[x * 2 + 0] == if g.way[x] > 0 {
            way_unit(u, g, x)
        } else {
            0
        }
    &&& forall|x: int| 0 <= x < n ==> #[trigger] writes[x * 2 + 1] == g.words[x].write_unit
}

/// It holds for no batched request.
proof fn lemma_no_words(u: RecurrentStatePool, g: WayStateWrites)
    ensures
        words_made(u, g, Seq::empty(), Seq::empty(), 0),
{
    reveal(words_made);
}

/// It holds for one more batched request.
proof fn lemma_words_step(
    u: RecurrentStatePool,
    g: WayStateWrites,
    reads: Seq<RequestStateRead>,
    writes: Seq<usize>,
    n: int,
    first: usize,
)
    requires
        words_made(u, g, reads, writes, n) && 0 <= n,
        first == if g.way[n] > 0 {
            way_unit(u, g, n)
        } else {
            0
        },
    ensures
        words_made(
            u,
            g,
            reads.push(
                RequestStateRead {
                    from: g.words[n].read_unit,
                    cell: 0,
                    has: g.words[n].has_prior_state,
                },
            ),
            writes.push(first).push(g.words[n].write_unit),
            n + 1,
        ),
{
    reveal(words_made);
    let now = writes.push(first).push(g.words[n].write_unit);
    assert forall|x: int| 0 <= x < n + 1 implies #[trigger] now[x * 2 + 0] == if g.way[x] > 0 {
        way_unit(u, g, x)
    } else {
        0
    } by {
        if x < n {
            assert(now[x * 2 + 0] == writes[x * 2 + 0]);
        }
    }
    assert forall|x: int| 0 <= x < n + 1 implies #[trigger] now[x * 2 + 1]
        == g.words[x].write_unit by {
        if x < n {
            assert(now[x * 2 + 1] == writes[x * 2 + 1]);
        }
    }
}

/// The words of all batched requests are the record's.
proof fn lemma_words_said(said: SpecUnitWords, u: RecurrentStatePool, g: WayStateWrites)
    requires
        words_made(u, g, said.reads, said.writes, g.words.len() as int),
    ensures
        ways_said(said, u, g),
{
    reveal(words_made);
    reveal(ways_said);
    assert(said.reads =~= Seq::new(
        g.words.len(),
        |x: int|
            RequestStateRead {
                from: g.words[x].read_unit,
                cell: 0,
                has: g.words[x].has_prior_state,
            },
    ));
    assert forall|x: int| 0 <= x < g.words.len() implies #[trigger] written_unit_at(said, 2, x, 0)
        == if g.way[x] > 0 {
        way_unit(u, g, x)
    } else {
        0
    } by {
        assert(written_unit_at(said, 2, x, 0) == said.writes[x * 2 + 0]);
    }
    assert forall|x: int| 0 <= x < g.words.len() implies #[trigger] written_unit_at(said, 2, x, 1)
        == g.words[x].write_unit by {
        assert(written_unit_at(said, 2, x, 1) == said.writes[x * 2 + 1]);
    }
}

impl RequestSlotPages {
    /// **The words of such a record, before it goes.** `on`: the request slot of each batched
    /// request and the number of its last step. `ways`: how many steps of each stand before its
    /// state on the way, 0 if it leaves none. Those that leave one take the next units of the
    /// stock, in the order of the batched requests. `cuts`: the table of these states. `None`:
    /// `ways` has another length than `on`, or the stock has too few units. The words are true as
    /// long as nothing else takes a unit before the launch.
    pub fn intermediate_state_words(
        &self,
        on: &[(usize, u64)],
        ways: &[usize],
        cuts: Vec<usize>,
        Ghost(g): Ghost<WayStateWrites>,
    ) -> (w: Option<RequestStateWords>)
        requires
            self.inv() && self.units() is Some && g.requests == on@ && g.way.len() == on@.len()
                && g.at.len() == on@.len(),
            forall|b: int|
                0 <= b < on@.len() ==> (#[trigger] on@[b]).0
                    < self.stores().request_slot_holders().len()
                    && self.stores().request_slot_holders()[on@[b].0 as int] is Some,
            g.words == Seq::new(
                on@.len(),
                |b: int| self.units()->0.next_unit_words(on@[b].0 as int),
            ),
            forall|b: int|
                0 <= b < on@.len() && b < ways@.len() ==> #[trigger] g.way[b] == ways@[b],
            // Those that leave a state take the entries of the list in their order.
            forall|b: int|
                0 <= b < on@.len() && #[trigger] g.way[b] > 0 ==> g.at[b] == ways_before(g.way, b),
        ensures
            w matches Some(w) ==> ways_said(w.said(), self.units()->0, g) && w.said().cuts == cuts@,
    {
        // Hidden: it is many facts over all request slots, and only the calls below need it, by
        // name.
        hide(RequestSlotPages::inv);
        if ways.len() != on.len() {
            return None;
        }
        let room = self.places_for_ways();
        let mut reads: Vec<RequestStateRead> = Vec::with_capacity(on.len());
        let mut writes: Vec<usize> = Vec::new();
        let ghost u = self.units()->0;
        let mut taken: usize = 0;
        let mut b: usize = 0;
        proof {
            lemma_no_words(u, g);
            assert(reads@ =~= Seq::empty() && writes@ =~= Seq::empty());
        }
        while b < on.len()
            invariant
                self.inv() && self.units() == Some(u) && ways@.len() == on@.len() && b <= on@.len()
                    && g.requests == on@ && g.way.len() == on@.len() && g.words.len() == on@.len(),
                forall|x: int|
                    0 <= x < on@.len() ==> (#[trigger] on@[x]).0
                        < self.stores().request_slot_holders().len()
                        && self.stores().request_slot_holders()[on@[x].0 as int] is Some,
                forall|x: int|
                    0 <= x < on@.len() ==> #[trigger] g.words[x] == u.next_unit_words(
                        on@[x].0 as int,
                    ),
                forall|x: int| 0 <= x < on@.len() ==> #[trigger] g.way[x] == ways@[x],
                forall|x: int|
                    0 <= x < on@.len() && #[trigger] g.way[x] > 0 ==> g.at[x] == ways_before(
                        g.way,
                        x,
                    ),
                room <= u.free_unit_count() && taken <= room && taken == ways_before(
                    g.way,
                    b as int,
                ),
                words_made(u, g, reads@, writes@, b as int),
            decreases on@.len() - b,
        {
            let w = self.read_next_unit_words(on[b].0);
            assert(g.words[b as int] == w && g.way[b as int] == ways@[b as int]);
            let first = if ways[b] > 0 {
                if taken >= room {
                    return None;
                }
                let v = self.next_way_unit(taken);
                taken += 1;
                v
            } else {
                0
            };
            let ghost (had, was) = (reads@, writes@);
            reads.push(RequestStateRead { from: w.read_unit, cell: 0, has: w.has_prior_state });
            writes.push(first);
            writes.push(w.write_unit);
            proof {
                lemma_words_step(u, g, had, was, b as int, first);
            }
            b += 1;
        }
        let w = RequestStateWords { reads, writes, cuts };
        proof {
            lemma_words_said(w.said(), u, g);
        }
        Some(w)
    }

    /// The unit at place `k` of the stock, where 0 is the next one that it gives.
    fn next_way_unit(&self, k: usize) -> (v: usize)
        requires
            self.inv() && (self.units() matches Some(u) && k < u.free_unit_count()),
        ensures
            v == self.units()->0.stock(k as int),
    {
        self.units.next_unit(k)
    }
}

/// How many of the first `n` batched requests leave a state on the way.
// verus-lint: allow(no-new-open-spec): a count along a list
pub open spec fn ways_before(way: Seq<nat>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        ways_before(way, n - 1) + if way[n - 1] > 0 {
            1int
        } else {
            0
        }
    }
}

/// Word `b + 1` of the table, for a place `b` after the batched requests, is the number of all
/// batch tokens.
// verus-lint: allow(no-new-open-spec): the term that the rows after are matched on
pub open spec fn idle_cut_is_total(cuts: Seq<usize>, batch: Seq<BatchedRequest>, b: int) -> bool {
    cuts[b + 1] == first_token_index(batch, batch.len() as int)
}

/// **The table of the states on the way of a batch**, for a class of `rows` batched requests: first
/// 0, then for each batched request the index of the batch token after the step that leaves the
/// state (its first batch token if it leaves none), and for each empty place the number of all
/// batch tokens. `None`: there are more batched requests than the class has, or one has no valid
/// state on the way, as in a batch of another plan.
pub fn cuts_of(batch: &Batch, requests: usize) -> (c: Option<Vec<usize>>)
    requires
        batch.wf(),
    ensures
        c matches Some(c) ==> batch.den().len() <= requests && c@.len() == requests + 1 && c@[0]
            == 0 && forall|b: int|
            0 <= b < batch.den().len() ==> #[trigger] cut_said(c@, batch.den(), 2, b),
        c matches Some(c) ==> forall|b: int|
            batch.den().len() <= b < requests ==> #[trigger] idle_cut_is_total(c@, batch.den(), b),
{
    let n = batch.requests.len();
    if n > requests || requests == usize::MAX {
        return None;
    }
    let ghost den = batch.den();
    proof {
        batch.lemma_batch();
        reveal(Batch::wf);
    }
    let mut c: Vec<usize> = Vec::with_capacity(requests + 1);
    c.push(0);
    let mut start: usize = 0;
    let mut b: usize = 0;
    while b < n
        invariant
            b <= n <= requests < usize::MAX && n == batch.requests@.len() == den.len() && den
                == batch.den() && c@.len() == b + 1 && c@[0] == 0 && start == first_token_index(
                den,
                b as int,
            ) && first_token_index(den, n as int) <= usize::MAX,
            forall|x: int|
                0 <= x < den.len() ==> (#[trigger] den[x]).count == batch.requests@[x].count
                    && den[x].way == intermediate_offset_nat(batch.requests@[x].way),
            forall|x: int| 0 <= x < b ==> #[trigger] cut_said(c@, den, 2, x),
        decreases n - b,
    {
        let r = &batch.requests[b];
        let w = match r.way {
            Some(w) if w < r.count => w,
            _ => return None,
        };
        proof {
            lemma_starts_grow(den, b + 1, n as int);
            assert(first_token_index(den, b + 1) == first_token_index(den, b as int)
                + den[b as int].count);
        }
        let ghost was = c@;
        c.push(start + w);
        proof {
            assert forall|x: int| 0 <= x < b + 1 implies #[trigger] cut_said(c@, den, 2, x) by {
                if x < b {
                    assert(cut_said(was, den, 2, x));
                    assert(c@[x + 1] == was[x + 1]);
                }
            }
        }
        start += r.count;
        b += 1;
    }
    while c.len() < requests + 1
        invariant
            n + 1 <= c@.len() <= requests + 1 && requests < usize::MAX && n == den.len() && c@[0]
                == 0 && start == first_token_index(den, n as int),
            forall|x: int| 0 <= x < den.len() ==> #[trigger] cut_said(c@, den, 2, x),
            forall|x: int| n <= x < c@.len() - 1 ==> #[trigger] idle_cut_is_total(c@, den, x),
        decreases requests + 1 - c@.len(),
    {
        let ghost was = c@;
        c.push(start);
        proof {
            assert forall|x: int| 0 <= x < den.len() implies #[trigger] cut_said(c@, den, 2, x) by {
                assert(cut_said(was, den, 2, x));
                assert(c@[x + 1] == was[x + 1]);
            }
            assert forall|x: int| n <= x < c@.len() - 1 implies #[trigger] idle_cut_is_total(
                c@,
                den,
                x,
            ) by {
                if x < was.len() - 1 {
                    assert(idle_cut_is_total(was, den, x));
                    assert(c@[x + 1] == was[x + 1]);
                }
            }
        }
    }
    Some(c)
}

/// The token index at which a batched request starts never goes down from one to the next.
proof fn lemma_starts_grow(b: Seq<BatchedRequest>, i: int, n: int)
    requires
        0 <= i <= n <= b.len(),
    ensures
        first_token_index(b, i) <= first_token_index(b, n),
    decreases n - i,
{
    if i < n {
        lemma_starts_grow(b, i, n - 1);
    }
}

} // verus!
