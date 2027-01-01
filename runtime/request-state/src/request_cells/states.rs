//! **What the request slots' units say to the session's store of states**: the words of a record,
//! that they may go, and what the units hold after it.
//!
//! The store keeps a history, and each value that a batched request reads is the one that its last
//! writer left (`store_driver::by_request_slot`). For that the caller shows two things of each
//! record, both from the units (`RecurrentStatePool`) alone. Before the launch: each state that a
//! batched request reads is there, and no state that somebody needs is overwritten
//! (`lemma_single_state_writes_go`, `lemma_steps_go`). After the launch: the units hold what the
//! batched requests left, and nothing else is new (`lemma_single_state_writes_went`,
//! `lemma_steps_came`). No other call of the units brings a state (`lemma_states_stay`).
//!
//! This is kept apart from the log of the pages' cells, since a batched request may write its state
//! over the one that it reads.
//!
//! All of it is in the proof alone.
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{step_numbered, BatchedRequest};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_states::{
    cut_said, RequestStateRead, SpecUnitWords,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::state_records::{
    is_piece, leaves_step, left_step, own_step, request_is_piece, request_leaves, request_reads,
    says_batch, starts_in_own, word_said, written_word,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{
    cell_written, entry_words_allowed, entry_of, words_match_transition, lemma_entry, lemma_went,
    unit_of, cells_after_record, RequestStateTransition,
};
#[cfg(verus_keep_ghost)]
pub use coral_memory_pools::request_slots::{
    added_states::{states_came, step_states_came},
    proposed_steps::{
        in_stocks_order, lemma_steps_in, batched_request_waits, step_waits, step_count_of_first,
        steps_went,
    },
    units_stand, units_went,
};
pub use coral_memory_pools::units::{StateReadUnit, RecurrentStatePool, UnitWords};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::CellStep;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{no_steps_added, StoreCell, CellContents};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// The step whose state each unit holds, in the form of the store's cells: unit `u` has a single
/// cell.
// verus-lint: allow(no-new-open-spec): one unit as the store's cell
pub open spec fn state_cells(u: RecurrentStatePool) -> CellContents {
    |at: StoreCell|
        if at == unit_of(at.unit) && 0 <= at.unit < u.units() && u.state_in(at.unit) is Some
            && u.state_in(at.unit)->0 <= u64::MAX {
            Some(u.state_in(at.unit)->0 as u64)
        } else {
            None
        }
}

/// Every state is that of a step with a number under `n`.
#[verifier::opaque]
pub open spec fn states_below(u: RecurrentStatePool, n: nat) -> bool {
    forall|x: int| 0 <= x < u.units() && (#[trigger] u.state_in(x)) is Some ==> u.state_in(x)->0 < n
}

/// The states before and after a record at the request slots: it goes on from what the units hold.
// verus-lint: allow(no-new-open-spec): three fields
pub open spec fn at_units(
    u: RecurrentStatePool,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
) -> RequestStateTransition {
    RequestStateTransition {
        batch,
        held: state_cells(u),
        after: cells_after_record(state_cells(u), said, batch, keeps),
    }
}

/// If the units hold no state, the session's store has none either.
pub proof fn lemma_states_new(u: RecurrentStatePool)
    requires
        forall|x: int| 0 <= x < u.units() ==> (#[trigger] u.state_in(x)) is None,
    ensures
        no_steps_added(|c: StoreCell| None, state_cells(u)) && states_below(u, 0),
{
    reveal(no_steps_added);
    reveal(states_below);
    assert forall|at: StoreCell| (#[trigger] state_cells(u)(at)) is None by {
        if 0 <= at.unit < u.units() {
            assert(u.state_in(at.unit) is None);
        }
    }
}

/// **What is true of every call but a launch**: no state came.
pub proof fn lemma_states_stay(was: RecurrentStatePool, now: RecurrentStatePool, n: nat)
    requires
        states_below(was, n) && now.no_state_new(was, -1) && now.units() == was.units(),
    ensures
        no_steps_added(state_cells(was), state_cells(now)) && states_below(now, n),
{
    reveal(states_below);
    reveal(RecurrentStatePool::no_state_new);
    reveal(no_steps_added);
    assert forall|at: StoreCell|
        #![trigger state_cells(now)(at)]
        state_cells(now)(at) is Some implies state_cells(now)(at) == state_cells(was)(at) by {
        assert(now.state_in(at.unit) == was.state_in(at.unit));
    }
    assert forall|x: int|
        0 <= x < now.units() && (#[trigger] now.state_in(x)) is Some implies now.state_in(x)->0
        < n by {
        assert(now.state_in(x) == was.state_in(x));
    }
}

// ---------------------------------------------------------------- Rows that leave one state each
/// Batched request `r` runs some steps, the last of which has number `last`. `parent` is the number
/// of the step before them, if there is one.
#[verifier::opaque]
pub open spec fn request_runs_to(r: BatchedRequest, parent: Option<nat>, last: nat) -> bool {
    &&& r.way is None && 0 < r.count <= r.chain.len() && r.chain.last() == StepId(last)
    &&& r.before() == step_numbered(parent)
}

/// The batched requests of a record that leave one state each, under a plan with one place for a
/// state each: the request slot of each and its last step, and what the units said of it. For a
/// plan with several places see [`MultiStateWrites`]: there a batched request without a state
/// before it leaves its one state in the last place.
pub ghost struct SingleStateWrites {
    /// The batched requests.
    pub requests: Seq<(usize, u64)>,
    /// Their words.
    pub words: Seq<UnitWords>,
    /// How many units each has in the block.
    pub keeps: int,
}

/// Word `j` of batched request `b`.
// verus-lint: allow(no-new-open-spec): one place of a list
pub open spec fn written_unit_at(said: SpecUnitWords, keeps: int, b: int, j: int) -> usize {
    said.writes[b * keeps + j]
}

/// **The words of such a record**: what each batched request reads, and as its first word the unit
/// that it writes. Its other words are 0.
#[verifier::opaque]
pub open spec fn request_words_said(said: SpecUnitWords, g: SingleStateWrites) -> bool {
    &&& said.reads == Seq::new(
        g.words.len(),
        |b: int|
            RequestStateRead {
                from: g.words[b].read_unit,
                cell: 0,
                has: g.words[b].has_prior_state,
            },
    ) && said.writes.len() == g.words.len() * g.keeps
    &&& forall|b: int, j: int|
        0 <= b < g.words.len() && 0 <= j < g.keeps ==> #[trigger] written_unit_at(
            said,
            g.keeps,
            b,
            j,
        ) == if j == 0 {
            g.words[b].write_unit
        } else {
            0
        }
}

/// What is asked of batched request `b`: its request slot has a holder, its words are the request
/// slot's, and its last step has a number of at least `from`.
// verus-lint: allow(no-new-open-spec): what a caller shows of one row
pub open spec fn state_write_asked(
    u: RecurrentStatePool,
    g: SingleStateWrites,
    r: BatchedRequest,
    b: int,
    from: nat,
) -> bool {
    let q = g.requests[b].0 as int;
    q < u.request_slots() && u.is_allocated(q) && g.words[b] == u.next_unit_words(q) && from
        <= g.requests[b].1 && request_runs_to(r, u.prior_step(q), g.requests[b].1 as nat)
}

/// **What such a record asks before its launch**: one place each, and no state in the units of a
/// step from `from` on.
#[verifier::opaque]
pub open spec fn single_state_writes_asked(
    u: RecurrentStatePool,
    g: SingleStateWrites,
    batch: Seq<BatchedRequest>,
    from: nat,
) -> bool {
    &&& u.inv() && states_below(u, from) && batch.len() == g.requests.len() && g.words.len()
        == g.requests.len() && g.keeps == 1
    &&& forall|b: int|
        0 <= b < g.requests.len() ==> state_write_asked(u, g, #[trigger] batch[b], b, from)
}

/// Batched request `b`, by the units: what it reads is the state of the step before, and the unit
/// that it writes holds that state or nothing.
proof fn lemma_single_state_write_asked(
    u: RecurrentStatePool,
    g: SingleStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    from: nat,
    b: int,
)
    requires
        single_state_writes_asked(u, g, batch, from) && request_words_said(said, g) && 0 <= b
            < g.requests.len(),
    ensures
        ({
            let (w, r) = (g.words[b], batch[b]);
            &&& state_write_asked(u, g, r, b, from) && batch.len() == g.requests.len()
                && said.reads.len() == batch.len() && said.writes.len() == batch.len() * g.keeps
            &&& 0 < w.read_unit < u.units() && 0 < w.write_unit < u.units() && said.reads[b] == (
            RequestStateRead { from: w.read_unit, cell: 0, has: w.has_prior_state }) && (forall|
                j: int,
            |
                0 <= j < g.keeps ==> #[trigger] said.writes[b * g.keeps + j] == if j == 0 {
                    w.write_unit
                } else {
                    0
                })
            &&& r.way is None && 0 < r.count <= r.chain.len() && w.has_prior_state == (
            r.before() is Some) && left_step(batch, g.keeps, b, 0) == StepId(g.requests[b].1 as nat)
                && g.keeps == 1
            &&& w.has_prior_state ==> u.state_in(w.read_unit as int) is Some && u.state_in(
                w.read_unit as int,
            )->0 < from && r.before() == Some(StepId(u.state_in(w.read_unit as int)->0))
            &&& u.state_in(w.write_unit as int) is Some ==> w.has_prior_state && w.read_unit
                == w.write_unit
        }),
{
    reveal(single_state_writes_asked);
    reveal(request_words_said);
    reveal(request_runs_to);
    reveal(states_below);
    assert forall|j: int| 0 <= j < g.keeps implies #[trigger] said.writes[b * g.keeps + j] == if j
        == 0 {
        g.words[b].write_unit
    } else {
        0
    } by {
        assert(written_unit_at(said, g.keeps, b, j) == said.writes[b * g.keeps + j]);
    }
    assert(state_write_asked(u, g, batch[b], b, from));
    let q = g.requests[b].0 as int;
    u.lemma_words(q);
    u.lemma_reads(q);
}

/// **They may go** (`words_match_transition`).
pub proof fn lemma_single_state_writes_go(
    u: RecurrentStatePool,
    g: SingleStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    from: nat,
)
    requires
        single_state_writes_asked(u, g, batch, from) && request_words_said(said, g),
    ensures
        words_match_transition(said, at_units(u, said, batch, g.keeps), g.keeps),
{
    let (held, keeps) = (state_cells(u), g.keeps);
    assert(batch.len() == g.requests.len() && g.words.len() == g.requests.len() && keeps == 1) by {
        reveal(single_state_writes_asked);
    }
    assert(said.reads.len() == batch.len() && said.writes.len() == batch.len() * keeps) by {
        reveal(request_words_said);
    }
    assert(says_batch(entry_of(said, batch, keeps), said, batch, keeps)) by {
        assert forall|b: int| 0 <= b < batch.len() implies 0 < (#[trigger] batch[b]).count
            <= batch[b].chain.len() && said.reads[b].has == (batch[b].before() is Some) by {
            lemma_single_state_write_asked(u, g, said, batch, from, b);
        }
        assert forall|b: int, j: int|
            0 <= b < batch.len() && 0 <= j < keeps implies #[trigger] word_said(
            said,
            batch,
            keeps,
            b,
            j,
        ) by {
            lemma_single_state_write_asked(u, g, said, batch, from, b);
        }
        assert forall|b: int| 0 <= b < batch.len() implies #[trigger] cut_said(
            said.cuts,
            batch,
            keeps,
            b,
        ) by {
            lemma_single_state_write_asked(u, g, said, batch, from, b);
        }
        assert forall|b: int| 0 <= b < batch.len() implies #[trigger] starts_in_own(
            said,
            batch,
            keeps,
            b,
        ) by {
            reveal(starts_in_own);
            lemma_single_state_write_asked(u, g, said, batch, from, b);
            assert(u.inv()) by {
                reveal(single_state_writes_asked);
            }
            u.lemma_words(g.requests[b].0 as int);
            assert(written_word(said, keeps, b, 0) == said.writes[b * keeps + 0]);
        }
        lemma_entry(said, batch, keeps);
        reveal(says_batch);
    }
    reveal(entry_words_allowed);
    assert forall|b: int, p: CellStep| #[trigger] request_reads(said, batch, b, p) implies held(
        p.0,
    ) is Some && p.1 == StepId(held(p.0)->0 as nat) by {
        lemma_single_state_write_asked(u, g, said, batch, from, b);
    }
    assert forall|x: (int, int), p: CellStep| #[trigger]
        request_leaves(said, batch, keeps, x, p) && held(p.0) is Some implies exists|b: int|
     #[trigger]
        request_reads(said, batch, b, (p.0, StepId(held(p.0)->0 as nat))) by {
        lemma_single_state_write_asked(u, g, said, batch, from, x.0);
        assert(request_reads(said, batch, x.0, (p.0, StepId(held(p.0)->0 as nat))));
    }
    assert forall|b: int, x: (int, int), p: CellStep| #[trigger]
        request_reads(said, batch, b, p) implies !#[trigger] request_leaves(
        said,
        batch,
        keeps,
        x,
        p,
    ) by {
        if request_leaves(said, batch, keeps, x, p) {
            lemma_single_state_write_asked(u, g, said, batch, from, b);
            lemma_single_state_write_asked(u, g, said, batch, from, x.0);
        }
    }
}

/// **After the launch the units hold what the batched requests left, and nothing else is new**
/// ([`Stores::launch`](coral_memory_pools::request_slots::Stores::launch)). Every step of the
/// record has a number under `to`.
pub proof fn lemma_single_state_writes_went(
    units: (RecurrentStatePool, RecurrentStatePool),
    g: SingleStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    bounds: (nat, nat),
    record: u64,
)
    requires
        single_state_writes_asked(units.0, g, batch, bounds.0) && request_words_said(said, g)
            && bounds.0 <= bounds.1,
        units_went(units.0, units.1, g.requests, g.requests.len() as int, g.words, record)
            && states_came(units.0, units.1, g.requests, g.words),
        forall|b: int| 0 <= b < g.requests.len() ==> (#[trigger] g.requests[b]).1 < bounds.1,
    ensures
        no_steps_added(at_units(units.0, said, batch, g.keeps).after, state_cells(units.1))
            && states_below(units.1, bounds.1),
{
    let (was, now) = units;
    let (held, after, keeps) = (state_cells(was), state_cells(now), g.keeps);
    assert(now.units() == was.units() && g.words.len() == g.requests.len() && batch.len()
        == g.requests.len() && keeps == 1) by {
        reveal(units_went);
        reveal(single_state_writes_asked);
    }
    assert forall|b: int| 0 <= b < g.requests.len() implies now.state_in(
        (#[trigger] g.words[b]).write_unit as int,
    ) == Some(g.requests[b].1 as nat) by {
        lemma_single_state_write_asked(was, g, said, batch, bounds.0, b);
        reveal(units_went);
        reveal(states_came);
        let q = g.requests[b].0 as int;
        assert(now.is_allocated(q) == was.is_allocated(q));
        now.lemma_reads(q);
        assert(now.next_unit_words(q).read_unit == g.words[b].write_unit);
    }
    assert forall|x: (int, int), p: CellStep| #[trigger]
        request_leaves(said, batch, keeps, x, p) implies after(p.0) is Some && p.1 == StepId(
        after(p.0)->0 as nat,
    ) by {
        lemma_single_state_write_asked(was, g, said, batch, bounds.0, x.0);
        assert(now.state_in(g.words[x.0].write_unit as int) is Some);
    }
    assert forall|at: StoreCell|
        #![trigger after(at)]
        after(at) is Some && !cell_written(said, batch, keeps, at) implies after(at) == held(
        at,
    ) by {
        let u = at.unit;
        if exists|b: int| 0 <= b < g.words.len() && u == (#[trigger] g.words[b]).write_unit {
            let b = choose|b: int|
                0 <= b < g.words.len() && u == (#[trigger] g.words[b]).write_unit;
            lemma_single_state_write_asked(was, g, said, batch, bounds.0, b);
            assert(request_leaves(
                said,
                batch,
                keeps,
                (b, 0),
                (at, StepId(g.requests[b].1 as nat)),
            ));
            reveal(cell_written);
        } else {
            reveal(states_came);
            assert(now.state_in(u) == was.state_in(u));
        }
    }
    lemma_went(held, after, said, batch, keeps);
    assert(states_below(was, bounds.0)) by {
        reveal(single_state_writes_asked);
    }
    reveal(states_below);
    assert forall|u: int|
        0 <= u < now.units() && (#[trigger] now.state_in(u)) is Some implies now.state_in(u)->0
        < bounds.1 by {
        if exists|b: int| 0 <= b < g.words.len() && u == (#[trigger] g.words[b]).write_unit {
            let b = choose|b: int|
                0 <= b < g.words.len() && u == (#[trigger] g.words[b]).write_unit;
            assert(g.requests[b].1 < bounds.1);
        } else {
            reveal(states_came);
            assert(now.state_in(u) == was.state_in(u));
        }
    }
}

// ---------------------------------------------------------------- Rows of which not every step may
// count
/// The batched requests of a record whose plan has `keeps` places for states each: the request slot
/// of each, the steps that leave a state, and what it reads. A batched request leaves a state after
/// each step, or, as a piece of a prompt (`request_is_piece`), after its last one alone.
pub ghost struct MultiStateWrites {
    /// The request slots.
    pub request_slots: Seq<usize>,
    /// The steps of each that leave a state.
    pub ends: Ragged<u64>,
    /// Whether each is a piece: then its one state has the last place.
    pub pieces: Seq<bool>,
    /// What each reads.
    pub reads: Seq<StateReadUnit>,
    /// How many units each has in the block.
    pub keeps: int,
}

/// The place of state `x` of batched request `b` among its words.
// verus-lint: allow(no-new-open-spec): one of two places
pub open spec fn place_of(g: MultiStateWrites, b: int, x: int) -> int {
    if g.pieces[b] {
        g.keeps - 1
    } else {
        x
    }
}

/// Which state of batched request `b` has place `j`, if any.
// verus-lint: allow(no-new-open-spec): one of two places
pub open spec fn state_at(g: MultiStateWrites, b: int, j: int) -> Option<int> {
    let has = if g.pieces[b] {
        j == g.keeps - 1
    } else {
        j < g.ends@[b].len()
    };
    if has {
        Some(
            if g.pieces[b] {
                0int
            } else {
                j
            },
        )
    } else {
        None
    }
}

/// **The words of such a record, before its launch**: each batched request names what it reads, and
/// for each of its states the next unit out of the stock, in the order of the batched requests. A
/// place without a state has 0.
#[verifier::opaque]
pub open spec fn steps_said(
    said: SpecUnitWords,
    u: RecurrentStatePool,
    g: MultiStateWrites,
) -> bool {
    &&& said.reads == Seq::new(
        g.reads.len(),
        |b: int|
            RequestStateRead { from: g.reads[b].unit, cell: 0, has: g.reads[b].has_prior_state },
    ) && said.writes.len() == g.request_slots.len() * g.keeps
    &&& forall|b: int, j: int|
        0 <= b < g.request_slots.len() && 0 <= j < g.keeps ==> #[trigger] written_unit_at(
            said,
            g.keeps,
            b,
            j,
        ) == match state_at(g, b, j) {
            Some(x) => u.stock(step_count_of_first(g.ends, b) + x),
            None => 0,
        }
}

/// Batched request `r` runs some steps after the one with number `parent`, if there is one, and
/// `ends` are those that leave a state under a plan with `keeps` places: all of them, or for a
/// piece the last one alone (`is_piece`).
#[verifier::opaque]
pub open spec fn steps_are(
    r: BatchedRequest,
    parent: Option<nat>,
    ends: Seq<u64>,
    keeps: int,
) -> bool {
    let piece = request_is_piece(r, keeps);
    &&& r.way is None && 0 < r.count <= r.chain.len() && ends.len() == if piece {
        1
    } else {
        r.count as int
    }
    &&& r.before() == step_numbered(parent)
    &&& forall|j: int|
        0 <= j < ends.len() ==> r.chain[r.chain.len() - r.count + if piece {
            r.count - 1
        } else {
            j
        }] == StepId(#[trigger] ends[j] as nat)
}

/// Every step that leaves a state has a number of at least `from` and under `to`.
#[verifier::opaque]
pub open spec fn ends_between(g: MultiStateWrites, from: nat, to: nat) -> bool {
    forall|b: int, j: int|
        0 <= b < g.request_slots.len() && 0 <= j < g.ends@[b].len() ==> from
            <= #[trigger] g.ends@[b][j] < to
}

/// What is asked of batched request `b`: its request slot has a holder, and it reads what the
/// request slot reads next.
// verus-lint: allow(no-new-open-spec): what a caller shows of one row
pub open spec fn request_steps_asked(
    u: RecurrentStatePool,
    g: MultiStateWrites,
    r: BatchedRequest,
    b: int,
) -> bool {
    let q = g.request_slots[b] as int;
    &&& q < u.request_slots() && u.is_allocated(q) && g.reads[b] == (StateReadUnit {
        unit: u.next_unit_words(q).read_unit,
        has_prior_state: u.next_unit_words(q).has_prior_state,
    }) && g.ends@[b].len() <= g.keeps
    &&& steps_are(r, u.prior_step(q), g.ends@[b], g.keeps) && g.pieces[b] == request_is_piece(
        r,
        g.keeps,
    )
}

/// **What such a record asks before its launch**: among other things, no state in the units is of a
/// step from `from` on, and the stock has a unit for each state that is left.
#[verifier::opaque]
pub open spec fn multi_state_writes_asked(
    u: RecurrentStatePool,
    g: MultiStateWrites,
    batch: Seq<BatchedRequest>,
    from: nat,
    to: nat,
) -> bool {
    &&& u.inv() && states_below(u, from) && from <= to <= u64::MAX && ends_between(g, from, to)
    &&& g.keeps > 1 && batch.len() == g.request_slots.len() && g.reads.len()
        == g.request_slots.len() && g.ends@.len() == g.request_slots.len() && g.pieces.len()
        == g.request_slots.len() && step_count_of_first(g.ends, g.request_slots.len() as int)
        <= u.free_unit_count()
    &&& forall|b: int|
        0 <= b < g.request_slots.len() ==> request_steps_asked(u, g, #[trigger] batch[b], b)
}

/// A piece leaves one state.
#[verifier::opaque]
pub open spec fn pieces_leave_one(g: MultiStateWrites) -> bool {
    forall|b: int|
        0 <= b < g.request_slots.len() && #[trigger] g.pieces[b] ==> g.ends@[b].len() == 1
}

/// Every piece leaves one state, by what the record asks.
pub proof fn lemma_pieces_leave_one(
    u: RecurrentStatePool,
    g: MultiStateWrites,
    batch: Seq<BatchedRequest>,
    bounds: (nat, nat),
)
    requires
        multi_state_writes_asked(u, g, batch, bounds.0, bounds.1),
    ensures
        pieces_leave_one(g),
{
    reveal(pieces_leave_one);
    reveal(multi_state_writes_asked);
    reveal(steps_are);
    assert forall|b: int|
        0 <= b < g.request_slots.len() && #[trigger] g.pieces[b] implies g.ends@[b].len() == 1 by {
        assert(request_steps_asked(u, g, batch[b], b));
    }
}

/// Batched request `b`, by the units: what it reads is the state of the step before.
proof fn lemma_steps_asked(
    u: RecurrentStatePool,
    g: MultiStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    bounds: (nat, nat),
    b: int,
)
    requires
        multi_state_writes_asked(u, g, batch, bounds.0, bounds.1) && steps_said(said, u, g) && 0
            <= b < g.request_slots.len(),
    ensures
        ({
            let (w, r) = (g.reads[b], batch[b]);
            &&& request_steps_asked(u, g, r, b) && said.reads[b] == (RequestStateRead {
                from: w.unit,
                cell: 0,
                has: w.has_prior_state,
            }) && 0 < w.unit < u.units()
            &&& r.way is None && 0 < r.count <= r.chain.len() && g.pieces[b] == is_piece(
                batch,
                g.keeps,
                b,
            ) && g.ends@[b].len() == (if g.pieces[b] {
                1
            } else {
                r.count as int
            }) && w.has_prior_state == (r.before() is Some)
            &&& w.has_prior_state ==> u.state_in(w.unit as int) is Some && u.state_in(
                w.unit as int,
            )->0 <= u64::MAX && r.before() == Some(StepId(u.state_in(w.unit as int)->0))
        }),
{
    reveal(multi_state_writes_asked);
    reveal(steps_said);
    reveal(steps_are);
    reveal(states_below);
    assert(request_steps_asked(u, g, batch[b], b));
    let q = g.request_slots[b] as int;
    u.lemma_words(q);
    u.lemma_reads(q);
}

/// State `at.1` of batched request `at.0`: the word at its place names a unit of the stock, which
/// holds nothing.
proof fn lemma_step_asked(
    u: RecurrentStatePool,
    g: MultiStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    bounds: (nat, nat),
    at: (int, int),
)
    requires
        multi_state_writes_asked(u, g, batch, bounds.0, bounds.1) && steps_said(said, u, g) && 0
            <= at.0 < g.request_slots.len() && 0 <= at.1 < g.ends@[at.0].len(),
    ensures
        ({
            let j = place_of(g, at.0, at.1);
            let v = said.writes[at.0 * g.keeps + j];
            &&& 0 <= j < g.keeps && state_at(g, at.0, j) == Some(at.1) && leaves_step(
                batch,
                g.keeps,
                at.0,
                j,
            )
            &&& v == u.stock(step_count_of_first(g.ends, at.0) + at.1) && 0 < v < u.units()
                && u.state_in(v as int) is None && left_step(batch, g.keeps, at.0, j) == StepId(
                g.ends@[at.0][at.1] as nat,
            )
        }),
{
    lemma_steps_asked(u, g, said, batch, bounds, at.0);
    reveal(multi_state_writes_asked);
    reveal(steps_said);
    let j = place_of(g, at.0, at.1);
    assert(written_unit_at(said, g.keeps, at.0, j) == said.writes[at.0 * g.keeps + j]);
    lemma_steps_in(g.ends, at.0 + 1, g.request_slots.len() as int);
    u.lemma_stock(step_count_of_first(g.ends, at.0) + at.1);
    reveal(steps_are);
    assert(g.ends@[at.0][at.1] as nat == g.ends@[at.0][at.1]);
}

/// **They may go** (`words_match_transition`).
pub proof fn lemma_steps_go(
    u: RecurrentStatePool,
    g: MultiStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    bounds: (nat, nat),
)
    requires
        multi_state_writes_asked(u, g, batch, bounds.0, bounds.1) && steps_said(said, u, g),
    ensures
        words_match_transition(said, at_units(u, said, batch, g.keeps), g.keeps),
{
    let (held, keeps) = (state_cells(u), g.keeps);
    assert(batch.len() == g.request_slots.len() && g.reads.len() == g.request_slots.len() && keeps
        > 1) by {
        reveal(multi_state_writes_asked);
    }
    assert(said.reads.len() == batch.len() && said.writes.len() == batch.len() * keeps) by {
        reveal(steps_said);
    }
    assert(says_batch(entry_of(said, batch, keeps), said, batch, keeps)) by {
        assert forall|b: int| 0 <= b < batch.len() implies 0 < (#[trigger] batch[b]).count
            <= batch[b].chain.len() && said.reads[b].has == (batch[b].before() is Some) by {
            lemma_steps_asked(u, g, said, batch, bounds, b);
        }
        assert forall|b: int, j: int|
            0 <= b < batch.len() && 0 <= j < keeps implies #[trigger] word_said(
            said,
            batch,
            keeps,
            b,
            j,
        ) by {
            lemma_steps_asked(u, g, said, batch, bounds, b);
            match state_at(g, b, j) {
                Some(x) => lemma_step_asked(u, g, said, batch, bounds, (b, x)),
                None => {
                    reveal(steps_said);
                    assert(written_unit_at(said, keeps, b, j) == said.writes[b * keeps + j]);
                },
            }
        }
        assert forall|b: int| 0 <= b < batch.len() implies #[trigger] cut_said(
            said.cuts,
            batch,
            keeps,
            b,
        ) by {
            lemma_steps_asked(u, g, said, batch, bounds, b);
        }
        assert forall|b: int| 0 <= b < batch.len() implies #[trigger] starts_in_own(
            said,
            batch,
            keeps,
            b,
        ) by {
            reveal(starts_in_own);
            lemma_steps_asked(u, g, said, batch, bounds, b);
        }
        lemma_entry(said, batch, keeps);
        reveal(says_batch);
    }
    reveal(entry_words_allowed);
    assert forall|b: int, p: CellStep| #[trigger] request_reads(said, batch, b, p) implies held(
        p.0,
    ) is Some && p.1 == StepId(held(p.0)->0 as nat) by {
        lemma_steps_asked(u, g, said, batch, bounds, b);
    }
    assert forall|x: (int, int), p: CellStep| #[trigger]
        request_leaves(said, batch, keeps, x, p) implies held(p.0) is None by {
        lemma_steps_asked(u, g, said, batch, bounds, x.0);
        lemma_step_asked(u, g, said, batch, bounds, (x.0, state_at(g, x.0, x.1)->0));
    }
}

/// **After the launch the units hold what the batched requests left, and nothing else is new**
/// ([`Stores::note_proposed_launch`](coral_memory_pools::request_slots::Stores::launch_n)).
pub proof fn lemma_steps_came(
    units: (RecurrentStatePool, RecurrentStatePool),
    g: MultiStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    bounds: (nat, nat),
    record: u64,
)
    requires
        multi_state_writes_asked(units.0, g, batch, bounds.0, bounds.1) && steps_said(
            said,
            units.0,
            g,
        ),
        steps_went(units.0, units.1, g.request_slots, g.ends, g.reads, record) && step_states_came(
            units.0,
            units.1,
            g.request_slots,
            g.request_slots.len() as int,
        ),
    ensures
        no_steps_added(at_units(units.0, said, batch, g.keeps).after, state_cells(units.1))
            && states_below(units.1, bounds.1),
{
    let (was, now) = units;
    let (held, after, keeps) = (state_cells(was), state_cells(now), g.keeps);
    assert(now.units() == was.units() && g.reads.len() == g.request_slots.len() && batch.len()
        == g.request_slots.len() && keeps > 1) by {
        reveal(steps_went);
        reveal(multi_state_writes_asked);
    }
    assert forall|x: (int, int), p: CellStep| #[trigger]
        request_leaves(said, batch, keeps, x, p) implies after(p.0) is Some && p.1 == StepId(
        after(p.0)->0 as nat,
    ) by {
        lemma_steps_asked(was, g, said, batch, bounds, x.0);
        lemma_step_came(units, g, said, batch, bounds, (x.0, state_at(g, x.0, x.1)->0), record);
    }
    // A unit is that of a step, or it holds what it held.
    assert forall|u: int|
        0 <= u < now.units() && (#[trigger] now.state_in(u)) is Some implies now.state_in(u)->0
        < bounds.1 && (now.state_in(u) == was.state_in(u) || exists|s: StepId|
        written_by(said, batch, keeps, unit_of(u), s)) by {
        if exists|b: int, j: int|
            0 <= b < g.request_slots.len() && 0 <= j < now.unjudged_step_count(
                g.request_slots[b] as int,
            ) && u == #[trigger] now.unjudged_unit(g.request_slots[b] as int, j) {
            let (b, j) = choose|b: int, j: int|
                0 <= b < g.request_slots.len() && 0 <= j < now.unjudged_step_count(
                    g.request_slots[b] as int,
                ) && u == #[trigger] now.unjudged_unit(g.request_slots[b] as int, j);
            lemma_steps_asked(was, g, said, batch, bounds, b);
            assert(now.unjudged_step_count(g.request_slots[b] as int) == g.ends@[b].len()) by {
                reveal(steps_went);
                reveal(batched_request_waits);
                assert(batched_request_waits(
                    was,
                    now,
                    g.request_slots[b] as int,
                    g.ends@[b],
                    g.reads[b],
                    record,
                ));
            }
            lemma_step_came(units, g, said, batch, bounds, (b, j), record);
            let at = place_of(g, b, j);
            assert(request_leaves(
                said,
                batch,
                keeps,
                (b, at),
                (unit_of(u), left_step(batch, keeps, b, at)),
            ));
            assert(written_by(said, batch, keeps, unit_of(u), left_step(batch, keeps, b, at)));
            reveal(multi_state_writes_asked);
            reveal(ends_between);
            assert(g.ends@[b][j] < bounds.1);
        } else {
            reveal(step_states_came);
            reveal(multi_state_writes_asked);
            reveal(states_below);
            assert(now.state_in(u) == was.state_in(u));
        }
    }
    assert forall|at: StoreCell|
        #![trigger after(at)]
        after(at) is Some && !cell_written(said, batch, keeps, at) implies after(at) == held(
        at,
    ) by {
        assert(now.state_in(at.unit) is Some);
        reveal(cell_written);
        if now.state_in(at.unit) != was.state_in(at.unit) {
            let s = choose|s: StepId| written_by(said, batch, keeps, unit_of(at.unit), s);
            let x = choose|x: (int, int)| #[trigger]
                request_leaves(said, batch, keeps, x, (unit_of(at.unit), s));
            assert(request_leaves(said, batch, keeps, x, (at, s)));
        }
    }
    lemma_went(held, after, said, batch, keeps);
    reveal(states_below);
}

/// Some batched request leaves step `s` in cell `at`.
spec fn written_by(
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
    at: StoreCell,
    s: StepId,
) -> bool {
    exists|x: (int, int)| #[trigger] request_leaves(said, batch, keeps, x, (at, s))
}

/// After the launch the unit of state `at.1` of batched request `at.0` holds the state of its step,
/// and the word at its place names that unit.
proof fn lemma_step_came(
    units: (RecurrentStatePool, RecurrentStatePool),
    g: MultiStateWrites,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    bounds: (nat, nat),
    at: (int, int),
    record: u64,
)
    requires
        multi_state_writes_asked(units.0, g, batch, bounds.0, bounds.1) && steps_said(
            said,
            units.0,
            g,
        ) && steps_went(units.0, units.1, g.request_slots, g.ends, g.reads, record),
        0 <= at.0 < g.request_slots.len() && 0 <= at.1 < g.ends@[at.0].len(),
    ensures
        ({
            let v = units.1.unjudged_unit(g.request_slots[at.0] as int, at.1);
            let j = place_of(g, at.0, at.1);
            &&& 0 <= j < g.keeps && leaves_step(batch, g.keeps, at.0, j)
            &&& v == said.writes[at.0 * g.keeps + j] && 0 < v < units.0.units() && units.1.state_in(
                v as int,
            ) == Some(g.ends@[at.0][at.1] as nat)
            &&& left_step(batch, g.keeps, at.0, j) == StepId(g.ends@[at.0][at.1] as nat)
        }),
{
    let (was, now) = units;
    let (b, j) = at;
    lemma_steps_asked(was, g, said, batch, bounds, b);
    lemma_step_asked(was, g, said, batch, bounds, at);
    assert(g.reads.len() == g.request_slots.len()) by {
        reveal(multi_state_writes_asked);
    }
    reveal(steps_went);
    reveal(batched_request_waits);
    reveal(in_stocks_order);
    let q = g.request_slots[b] as int;
    assert(now.is_allocated(q) == was.is_allocated(q));
    assert(batched_request_waits(was, now, q, g.ends@[b], g.reads[b], record) && in_stocks_order(
        was,
        now,
        q,
        step_count_of_first(g.ends, b),
        g.ends@[b].len(),
    ));
    assert(step_waits(was, now, now.unjudged_unit(q, j) as int, g.ends@[b][j], record));
    now.lemma_spares_apart(q, j, q);
}

} // verus!
