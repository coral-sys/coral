//! **Which record used a unit last, by what the records said** (`recorded_words_stamped`). A unit
//! that a record of the session was told to read or to write keeps the number of that record or of
//! a later one. So if the unit alone shows that its last record is over, the same is known of every
//! record that left a state there or read one (`lemma_named_stamped`). The session reads what a
//! record did from the histories of its own stores, and the units keep no list of their own.
//!
//! It is said of the words and not of what the stores' histories list. A copy that brings a state
//! back is listed there too, but no kernel is told of it, so nothing is said of a copy here.
//!
//! It refuses units that keep an older record than one that was told to write there
//! (`control_older_stamp`), or to read there (`control_older_reader`).
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    frame_names::BatchedRequest,
    staged_facts::record_states::SpecUnitWords,
    store_driver::{
        words_match_request_slots, restores_one_state, keeps_in, units_named, part_of, batch_named,
        skipped, units_per_request, RestoredStateAt, RequestStores, RequestStateWords,
    },
};
#[cfg(verus_keep_ghost)]
use super::{
    left::{state_used, states_after_leaving},
    states::{
        in_stocks_order, pieces_leave_one, batched_request_waits, request_words_said, state_at,
        step_waits, step_count_of_first, steps_said, steps_went, units_went, written_unit_at,
        SingleStateWrites, MultiStateWrites, RecurrentStatePool,
    },
    states_seen::{lemma_stamps_itself, lemma_stamps_twice, stamps_rise},
    way_rows::{way_state_write_asked, way_unit, ways_ask, ways_said, WayStateWrites},
    StateReadUnit,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::CellStep;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_index_digits;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What it says
/// Each unit that the words name to write, or to read a state from, was used last by record `k` or
/// a later one. Word 0 names no unit.
#[verifier::opaque]
pub open spec fn words_stamped(w: SpecUnitWords, u: RecurrentStatePool, k: nat) -> bool {
    &&& forall|i: int|
        0 <= i < w.writes.len() && 0 < (#[trigger] w.writes[i]) < u.units() ==> k <= u.at(
            w.writes[i] as int,
        ).used
    &&& forall|b: int|
        0 <= b < w.reads.len() && 0 < (#[trigger] w.reads[b]).from < u.units() ==> k <= u.at(
            w.reads[b].from as int,
        ).used
}

/// The same for all that a record said, in every store. `None`: the record touched no store.
#[verifier::opaque]
pub open spec fn record_stamped<S: RequestStores>(
    r: Option<S::Actions>,
    u: RecurrentStatePool,
    k: nat,
) -> bool {
    r matches Some(x) ==> forall|g: int|
        0 <= g < S::words_of(x).len() ==> words_stamped(#[trigger] S::words_of(x)[g], u, k)
}

/// **Each unit that a record of the session was told to write, or to read a state from, was used
/// last by that record or a later one.** `said`: what the records said, by place. The units count
/// records from 1 on.
#[verifier::opaque]
pub open spec fn recorded_words_stamped<S: RequestStores>(
    said: Seq<Option<S::Actions>>,
    u: RecurrentStatePool,
) -> bool {
    forall|j: int|
        0 <= j < said.len() ==> record_stamped::<S>(#[trigger] said[j], u, (j + 1) as nat)
}

/// The record told no kernel of a unit: it touched no store, or it brought a state back.
#[verifier::opaque]
pub open spec fn names_no_unit<S: RequestStores>(r: Option<S::Actions>) -> bool {
    r matches Some(x) ==> forall|g: int|
        0 <= g < S::words_of(x).len() ==> (#[trigger] S::words_of(x)[g]).writes.len() == 0
            && S::words_of(x)[g].reads.len() == 0
}

/// **The units of the batched requests are those of `said`** in each store that the plan has, and
/// there are none in any other store.
#[verifier::opaque]
pub open spec fn words_empty_or_equal<S: RequestStores>(
    actions: S::Actions,
    said: SpecUnitWords,
) -> bool {
    forall|g: int|
        0 <= g < S::words_of(actions).len() ==> (#[trigger] S::words_of(actions)[g]).writes.len()
            == 0 && S::words_of(actions)[g].reads.len() == 0 || S::words_of(actions)[g] == said
}

// ---------------------------------------------------------------- Over the calls
/// **It stays true after records that tell nobody of a unit, and when the units' numbers rise.**
pub proof fn lemma_stamped_on<S: RequestStores>(
    a: Seq<Option<S::Actions>>,
    b: Seq<Option<S::Actions>>,
    u: RecurrentStatePool,
    v: RecurrentStatePool,
)
    requires
        recorded_words_stamped::<S>(a, u) && a.is_prefix_of(b) && stamps_rise(u, v) && v.units()
            == u.units(),
        forall|j: int| a.len() <= j < b.len() ==> names_no_unit::<S>(#[trigger] b[j]),
    ensures
        recorded_words_stamped::<S>(b, v),
{
    reveal(recorded_words_stamped);
    assert forall|j: int| 0 <= j < b.len() implies record_stamped::<S>(
        #[trigger] b[j],
        v,
        (j + 1) as nat,
    ) by {
        reveal(record_stamped);
        if j < a.len() {
            assert(b[j] == a[j]);
            assert(record_stamped::<S>(a[j], u, (j + 1) as nat));
            if let Some(x) = b[j] {
                assert forall|g: int| 0 <= g < S::words_of(x).len() implies words_stamped(
                    #[trigger] S::words_of(x)[g],
                    v,
                    (j + 1) as nat,
                ) by {
                    lemma_words_rise(S::words_of(x)[g], u, v, (j + 1) as nat);
                }
            }
        } else {
            assert(names_no_unit::<S>(b[j]));
            reveal(names_no_unit);
            reveal(words_stamped);
        }
    }
}

/// The same for the words of one record.
proof fn lemma_words_rise(w: SpecUnitWords, u: RecurrentStatePool, v: RecurrentStatePool, k: nat)
    requires
        words_stamped(w, u, k) && stamps_rise(u, v) && v.units() == u.units(),
    ensures
        words_stamped(w, v, k),
{
    reveal(words_stamped);
    reveal(stamps_rise);
    assert forall|i: int|
        0 <= i < w.writes.len() && 0 < (#[trigger] w.writes[i]) < v.units() implies k <= v.at(
        w.writes[i] as int,
    ).used by {
        assert(u.at(w.writes[i] as int).used <= v.at(w.writes[i] as int).used);
    }
    assert forall|b: int|
        0 <= b < w.reads.len() && 0 < (#[trigger] w.reads[b]).from < v.units() implies k <= v.at(
        w.reads[b].from as int,
    ).used by {
        assert(u.at(w.reads[b].from as int).used <= v.at(w.reads[b].from as int).used);
    }
}

/// A record that touched no store names no unit.
pub proof fn lemma_untouched_names_no_unit<S: RequestStores>()
    ensures
        names_no_unit::<S>(None),
{
    reveal(names_no_unit);
}

/// A record that brought a state back names no unit either.
pub proof fn lemma_restore_names_no_unit<S: RequestStores>(
    x: S::Actions,
    units: Seq<nat>,
    b: RestoredStateAt,
)
    requires
        restores_one_state::<S>(x, units, b),
    ensures
        names_no_unit::<S>(Some(x)),
{
    reveal(restores_one_state);
    reveal(names_no_unit);
}

/// It stays true after one more record that touched no store.
pub proof fn lemma_stamped_silent<S: RequestStores>(
    a: Seq<Option<S::Actions>>,
    b: Seq<Option<S::Actions>>,
    u: RecurrentStatePool,
)
    requires
        recorded_words_stamped::<S>(a, u) && b.len() == a.len() + 1 && b.last() is None && forall|
            j: int,
        |
            0 <= j < a.len() ==> #[trigger] b[j] == a[j],
    ensures
        recorded_words_stamped::<S>(b, u),
{
    lemma_stamps_itself(u);
    assert(a =~= b.subrange(0, a.len() as int));
    assert(b[a.len() as int] == b.last());
    lemma_untouched_names_no_unit::<S>();
    lemma_stamped_on::<S>(a, b, u, u);
}

/// **A record at the request slots with the words `said`, whose units carry its own number**
/// (`lemma_single_state_writes_stamped`, `lemma_steps_stamped`, `lemma_ways_stamped`).
pub proof fn lemma_record_stamped<S: RequestStores>(
    actions: S::Actions,
    said: SpecUnitWords,
    u: RecurrentStatePool,
    k: nat,
)
    requires
        words_empty_or_equal::<S>(actions, said) && words_stamped(said, u, k),
    ensures
        record_stamped::<S>(Some(actions), u, k),
{
    reveal(record_stamped);
    reveal(words_empty_or_equal);
    reveal(words_stamped);
}

/// **It stays true over a submission**: `n` records that touch no store and then one at the request
/// slots, at place `k - 1`. `seen`, `u`: the units before it, as the store saw them last and as
/// they were. `v`: after it.
pub proof fn lemma_stamped_sent<S: RequestStores>(
    a: Seq<Option<S::Actions>>,
    n: nat,
    actions: S::Actions,
    units: (RecurrentStatePool, RecurrentStatePool, RecurrentStatePool),
    k: nat,
)
    requires
        recorded_words_stamped::<S>(a, units.0) && stamps_rise(units.0, units.1) && units.1.units()
            == units.0.units(),
        stamps_rise(units.1, units.2) && units.2.units() == units.1.units() && record_stamped::<S>(
            Some(actions),
            units.2,
            k,
        ) && k == a.len() + n + 1,
    ensures
        recorded_words_stamped::<S>((a + skipped::<S>(n)).push(Some(actions)), units.2),
{
    let (seen, u, v) = units;
    let m = a + skipped::<S>(n);
    let b = m.push(Some(actions));
    lemma_stamps_twice(seen, u, v);
    lemma_untouched_names_no_unit::<S>();
    assert(a =~= m.subrange(0, a.len() as int));
    lemma_stamped_on::<S>(a, m, seen, v);
    reveal(recorded_words_stamped);
    assert forall|j: int| 0 <= j < b.len() implies record_stamped::<S>(
        #[trigger] b[j],
        v,
        (j + 1) as nat,
    ) by {
        if j < m.len() {
            assert(b[j] == m[j]);
        }
    }
}

// ---------------------------------------------------------------- Whose words they are
/// **The batched requests that a store was given at the request slots have the request slots'
/// words**: a store that the plan has gets these words, and any other store gets those of an empty
/// batch.
pub proof fn lemma_words_empty_or_equal<S: RequestStores>(
    actions: S::Actions,
    batch: Seq<BatchedRequest>,
    keeps: Seq<Option<u32>>,
    units: Seq<nat>,
    w: RequestStateWords,
)
    requires
        batch_named::<S>(actions, batch, keeps, units) && words_match_request_slots(
            S::words_of(actions),
            keeps,
            0,
            Some(w),
        ),
    ensures
        words_empty_or_equal::<S>(actions, w.said()),
{
    reveal(batch_named);
    reveal(words_match_request_slots);
    reveal(words_empty_or_equal);
    assert forall|g: int| 0 <= g < S::words_of(actions).len() implies (#[trigger] S::words_of(
        actions,
    )[g]).writes.len() == 0 && S::words_of(actions)[g].reads.len() == 0 || S::words_of(actions)[g]
        == w.said() by {
        if keeps_in(keeps, g as nat) is Some {
            assert(keeps[g] is Some);
            assert(S::words_of(actions)[g - 0] == w.said());
        } else {
            S::lemma_units_named(actions, batch, keeps, 0, g);
            let (requests_there, a_request) = (
                part_of(batch, keeps, g as nat).len(),
                units_per_request(keeps, g as nat),
            );
            vstd::arithmetic::mul::lemma_mul_basics(a_request as int);
            assert(requests_there == 0 && requests_there * a_request == 0);
        }
    }
}

// ---------------------------------------------------------------- After a launch
/// **Batched requests that leave one state each** wrote into their request slots' units, which then
/// have the record's number.
pub proof fn lemma_single_state_writes_stamped(
    units: (RecurrentStatePool, RecurrentStatePool),
    g: SingleStateWrites,
    said: SpecUnitWords,
    record: u64,
)
    requires
        request_words_said(said, g) && g.keeps > 0 && units_went(
            units.0,
            units.1,
            g.requests,
            g.requests.len() as int,
            g.words,
            record,
        ),
    ensures
        words_stamped(said, units.1, record as nat) && stamps_rise(units.0, units.1)
            && units.1.units() == units.0.units(),
{
    let now = units.1;
    reveal(request_words_said);
    reveal(units_went);
    reveal(words_stamped);
    assert(stamps_rise(units.0, now)) by {
        reveal(stamps_rise);
        assert forall|u: int| 0 <= u < units.0.units() implies #[trigger] units.0.at(u).used
            <= now.at(u).used by {
            assert(units.0.at(u).used <= now.at(u).used);
        }
    }
    assert forall|i: int|
        0 <= i < said.writes.len() && 0 < (#[trigger] said.writes[i]) < now.units() implies record
        <= now.at(said.writes[i] as int).used by {
        lemma_index_digits(i as nat, g.words.len(), g.keeps as nat);
        let (b, j) = (i / g.keeps, i % g.keeps);
        assert(written_unit_at(said, g.keeps, b, j) == said.writes[i]);
        assert(j == 0 && said.writes[i] == g.words[b].write_unit);
        let q = g.requests[b].0 as int;
        assert(now.at(g.words[b].write_unit as int).used >= record);
    }
    assert forall|b: int|
        0 <= b < said.reads.len() && 0 < (#[trigger] said.reads[b]).from
            < now.units() implies record <= now.at(said.reads[b].from as int).used by {
        let q = g.requests[b].0 as int;
        assert(said.reads[b].from == g.words[b].read_unit && now.at(
            g.words[b].read_unit as int,
        ).used >= record);
    }
}

/// **Batched requests that leave a state after each step, or, as a piece, after the last one,**
/// wrote into the units that came next out of the stock, which then have the record's number.
pub proof fn lemma_steps_stamped(
    units: (RecurrentStatePool, RecurrentStatePool),
    g: MultiStateWrites,
    said: SpecUnitWords,
    reads: Seq<StateReadUnit>,
    record: u64,
)
    requires
        steps_said(said, units.0, g) && pieces_leave_one(g) && g.keeps > 0 && reads == g.reads
            && reads.len() == g.request_slots.len() && steps_went(
            units.0,
            units.1,
            g.request_slots,
            g.ends,
            reads,
            record,
        ),
    ensures
        words_stamped(said, units.1, record as nat) && stamps_rise(units.0, units.1)
            && units.1.units() == units.0.units(),
{
    let (was, now) = units;
    reveal(pieces_leave_one);
    reveal(steps_said);
    reveal(steps_went);
    reveal(words_stamped);
    assert(stamps_rise(was, now)) by {
        reveal(stamps_rise);
        assert forall|u: int| 0 <= u < was.units() implies #[trigger] was.at(u).used <= now.at(
            u,
        ).used by {
            assert(was.at(u).used <= now.at(u).used);
        }
    }
    assert forall|i: int|
        0 <= i < said.writes.len() && 0 < (#[trigger] said.writes[i]) < now.units() implies record
        <= now.at(said.writes[i] as int).used by {
        lemma_index_digits(i as nat, g.request_slots.len(), g.keeps as nat);
        let (b, j) = (i / g.keeps, i % g.keeps);
        assert(written_unit_at(said, g.keeps, b, j) == said.writes[i]);
        let (q, from) = (g.request_slots[b] as int, step_count_of_first(g.ends, b));
        // The one state of a piece has the last place, and it is the piece's first state.
        assert(state_at(g, b, j) is Some);
        let x = state_at(g, b, j)->0;
        assert(0 <= x < g.ends@[b].len() && said.writes[i] == was.stock(from + x));
        assert(in_stocks_order(
            was,
            now,
            g.request_slots[b] as int,
            step_count_of_first(g.ends, b),
            g.ends@[b].len(),
        ));
        assert(batched_request_waits(
            was,
            now,
            g.request_slots[b] as int,
            g.ends@[b],
            reads[b],
            record,
        ));
        reveal(in_stocks_order);
        reveal(batched_request_waits);
        assert(now.unjudged_unit(q, x) == was.stock(from + x));
        assert(step_waits(was, now, now.unjudged_unit(q, x) as int, g.ends@[b][x], record));
    }
    assert forall|b: int|
        0 <= b < said.reads.len() && 0 < (#[trigger] said.reads[b]).from
            < now.units() implies record <= now.at(said.reads[b].from as int).used by {
        assert(batched_request_waits(
            was,
            now,
            g.request_slots[b] as int,
            g.ends@[b],
            reads[b],
            record,
        ));
        reveal(batched_request_waits);
        assert(said.reads[b].from == reads[b].unit);
    }
}

/// **Batched requests with a state on the way** wrote it into a unit out of the stock, and their
/// last state where the request slot says. Both units then have the record's number. `units`:
/// before the launch, between the launch and the states on the way, and after them.
pub proof fn lemma_ways_stamped(
    units: (RecurrentStatePool, RecurrentStatePool, RecurrentStatePool),
    g: WayStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    from: nat,
    record: u64,
)
    requires
        ways_said(said, units.0, g) && ways_ask(units.0, g, batch, from),
        units_went(units.0, units.1, g.requests, g.requests.len() as int, g.words, record)
            && states_after_leaving(units.1, units.2, g.ways, g.ways.len() as int, record),
    ensures
        words_stamped(said, units.2, record as nat) && stamps_rise(units.0, units.2)
            && units.2.units() == units.0.units(),
{
    let (was, mid, now) = units;
    reveal(ways_said);
    reveal(units_went);
    reveal(states_after_leaving);
    reveal(words_stamped);
    assert(mid.units() == was.units() && now.units() == was.units());
    assert forall|u: int| 0 <= u < was.units() implies #[trigger] mid.at(u).used <= now.at(
        u,
    ).used by {
        reveal(RecurrentStatePool::unchanged_except);
    }
    assert(stamps_rise(was, now)) by {
        reveal(stamps_rise);
        assert forall|u: int| 0 <= u < was.units() implies #[trigger] was.at(u).used <= now.at(
            u,
        ).used by {
            assert(was.at(u).used <= mid.at(u).used && mid.at(u).used <= now.at(u).used);
        }
    }
    mid.lemma_same_stock(was);
    assert forall|i: int|
        0 <= i < said.writes.len() && 0 < (#[trigger] said.writes[i]) < now.units() implies record
        <= now.at(said.writes[i] as int).used by {
        lemma_index_digits(i as nat, g.words.len(), 2);
        let (b, j) = (i / 2, i % 2);
        assert(written_unit_at(said, 2, b, 0) == said.writes[b * 2 + 0] && written_unit_at(
            said,
            2,
            b,
            1,
        ) == said.writes[b * 2 + 1]);
        if j == 0 {
            reveal(ways_ask);
            let k = g.at[b];
            assert(way_state_write_asked(was, g, batch[b], b, from) && g.way[b] > 0);
            assert(way_unit(was, g, b) == was.stock(k) && mid.stock(k) == was.stock(k));
            assert(state_used(mid, now, k, record));
        } else {
            let q = g.requests[b].0 as int;
            assert(said.writes[i] == g.words[b].write_unit && mid.at(
                g.words[b].write_unit as int,
            ).used >= record);
            assert(mid.at(g.words[b].write_unit as int).used <= now.at(
                g.words[b].write_unit as int,
            ).used);
        }
    }
    assert forall|b: int|
        0 <= b < said.reads.len() && 0 < (#[trigger] said.reads[b]).from
            < now.units() implies record <= now.at(said.reads[b].from as int).used by {
        let q = g.requests[b].0 as int;
        assert(said.reads[b].from == g.words[b].read_unit && mid.at(
            g.words[b].read_unit as int,
        ).used >= record);
        assert(mid.at(g.words[b].read_unit as int).used <= now.at(
            g.words[b].read_unit as int,
        ).used);
    }
}

// ---------------------------------------------------------------- What it gives
/// **A unit in which record `j` left a state, or whose state it read, was used last by that record
/// or a later one**, by the unit's own number. `keeps`, `units`: those of the record's plan and of
/// the stores, as the batched requests were named.
pub proof fn lemma_named_stamped<S: RequestStores>(
    said: Seq<Option<S::Actions>>,
    u: RecurrentStatePool,
    j: int,
    of: (Seq<BatchedRequest>, Seq<Option<u32>>, Seq<nat>),
    g: int,
    p: CellStep,
)
    requires
        recorded_words_stamped::<S>(said, u) && 0 <= j < said.len() && said[j] is Some
            && batch_named::<S>(said[j]->0, of.0, of.1, of.2),
        0 <= g < of.2.len() && (S::lists(said[j]->0)[g].leaves(p) || S::lists(said[j]->0)[g].reads(
            p,
        )) && 0 < p.0.unit < u.units(),
    ensures
        j < u.at(p.0.unit).used,
{
    let x = said[j]->0;
    reveal(batch_named);
    S::lemma_units_named(x, of.0, of.1, 0, g);
    reveal(units_named);
    let w = S::words_of(x)[g];
    reveal(recorded_words_stamped);
    reveal(record_stamped);
    assert(record_stamped::<S>(said[j], u, (j + 1) as nat));
    assert(words_stamped(S::words_of(x)[g], u, (j + 1) as nat));
    reveal(words_stamped);
    if S::lists(x)[g].leaves(p) {
        let i = choose|i: int| 0 <= i < w.writes.len() && #[trigger] w.writes[i] == p.0.unit;
        assert(w.writes[i] == p.0.unit);
    } else {
        let b = choose|b: int|
            0 <= b < w.reads.len() && (#[trigger] w.reads[b]).has && w.reads[b].from == p.0.unit;
        assert(w.reads[b].from == p.0.unit);
    }
}

/// **The same holds of a unit that a batched request of record `j` named as the one that it reads,
/// even if no state was there** and the history says nothing of it: its kernels were told the unit,
/// so they may load it.
pub proof fn lemma_told_stamped<S: RequestStores>(
    said: Seq<Option<S::Actions>>,
    u: RecurrentStatePool,
    j: int,
    g: int,
    b: int,
)
    requires
        recorded_words_stamped::<S>(said, u) && 0 <= j < said.len() && said[j] is Some,
        0 <= g < S::words_of(said[j]->0).len() && 0 <= b < S::words_of(said[j]->0)[g].reads.len()
            && 0 < S::words_of(said[j]->0)[g].reads[b].from < u.units(),
    ensures
        j < u.at(S::words_of(said[j]->0)[g].reads[b].from as int).used,
{
    reveal(recorded_words_stamped);
    reveal(record_stamped);
    reveal(words_stamped);
    assert(record_stamped::<S>(said[j], u, (j + 1) as nat));
    assert(words_stamped(S::words_of(said[j]->0)[g], u, (j + 1) as nat));
}

/// **Control: units that keep an older record than one that was told to read there are refused.**
proof fn control_older_reader<S: RequestStores>(
    said: Seq<Option<S::Actions>>,
    u: RecurrentStatePool,
    j: int,
    g: int,
    b: int,
)
    requires
        0 <= j < said.len() && said[j] is Some && 0 <= g < S::words_of(said[j]->0).len() && 0 <= b
            < S::words_of(said[j]->0)[g].reads.len(),
        0 < S::words_of(said[j]->0)[g].reads[b].from < u.units() && u.at(
            S::words_of(said[j]->0)[g].reads[b].from as int,
        ).used <= j,
    ensures
        !recorded_words_stamped::<S>(said, u),
{
    reveal(recorded_words_stamped);
    reveal(record_stamped);
    reveal(words_stamped);
    if recorded_words_stamped::<S>(said, u) {
        assert(record_stamped::<S>(said[j], u, (j + 1) as nat));
        assert(words_stamped(S::words_of(said[j]->0)[g], u, (j + 1) as nat));
        assert(0 < S::words_of(said[j]->0)[g].reads[b].from);
    }
}

/// **Control: units that keep an older record than one that was told to write there are refused.**
proof fn control_older_stamp<S: RequestStores>(
    said: Seq<Option<S::Actions>>,
    u: RecurrentStatePool,
    j: int,
    g: int,
    i: int,
)
    requires
        0 <= j < said.len() && said[j] is Some && 0 <= g < S::words_of(said[j]->0).len() && 0 <= i
            < S::words_of(said[j]->0)[g].writes.len(),
        0 < S::words_of(said[j]->0)[g].writes[i] < u.units() && u.at(
            S::words_of(said[j]->0)[g].writes[i] as int,
        ).used <= j,
    ensures
        !recorded_words_stamped::<S>(said, u),
{
    reveal(recorded_words_stamped);
    reveal(record_stamped);
    reveal(words_stamped);
    if recorded_words_stamped::<S>(said, u) {
        assert(record_stamped::<S>(said[j], u, (j + 1) as nat));
        assert(words_stamped(S::words_of(said[j]->0)[g], u, (j + 1) as nat));
        assert(0 < S::words_of(said[j]->0)[g].writes[i]);
    }
}

} // verus!
