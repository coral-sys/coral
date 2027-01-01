//! **A recurrent state has its source in the run** (`lemma_state_sourced`): from what the engine
//! shows of a store with one state a unit, for every record up to the one that reads.
//!
//! The plans say it with words: an entry fact reads the unit that a batched request's `from` names,
//! where `has` is not 0, and an exit fact and the kernels go by `to`. The store says it with steps:
//! a batched request reads the state after the step before its own, and leaves the state after its
//! last step or, where the plan keeps several, after each step that it runs. The record's names
//! count batch tokens and join the two: `(-3, t)` is the step before batch token `t`, and `(-2, t)`
//! is its step. So an entry fact names a batched request by its first batch token, and an exit fact
//! by its last, or by that of the state's step. Where each batched request runs one step, the token
//! index is the batch index. Otherwise a table of the record says where each batched request starts
//! (`StateWords::starts`).
//!
//! The entry facts read the host's inbox, which no event writes. The kernels and the exit facts
//! read the copy of the GPU that has the state (`state_copies`). It has this record's words from
//! its upload on, and by the plans no event stores into the store before it
//! (`kept_unit_kind::plan_by_unit`).
#[cfg(verus_keep_ghost)]
use crate::frame_names::first_token_index;
use crate::frame_names::BatchedRequest;
#[cfg(verus_keep_ghost)]
use crate::cell_join::*;
#[cfg(verus_keep_ghost)]
use crate::staged_facts::page_words::{lemma_buffer_word, table_word};
use crate::staged_facts::record_states::{StoreCopy, SpecUnitWords};
#[cfg(verus_keep_ghost)]
use crate::staged_facts::record_states::{
    cut_said, lemma_cut_word, lemma_start_word, lemma_state_words, lemma_unit_words, from_event,
    room, starts_copy, request_stated, batch_stated, store_words_at, units_from_upload,
    units_in_run, units_say, intermediate_states_match_table, StoreTableSet, StoreTables,
};
#[cfg(verus_keep_ghost)]
use crate::store_driver::{lemma_one_left, one_left, own_cell, unit_of};
#[cfg(verus_keep_ghost)]
use crate::store_served::{
    left_by_number, plan_restores_value, unit_term, word_unit, store_words_in_tables,
};
#[cfg(verus_keep_ghost)]
use crate::unit_restore::{
    lemma_other_unit_refused, lemma_unit_left, number_at, record_header, restores_whole_unit,
    unit_cell_at, unit_key, unit_named, unit_pair as cell_came, unit_store,
};
#[cfg(verus_keep_ghost)]
use crate::unit_restore::{InvocationHeader, UnitStore};
use coral_runtime_session_tables::cells::CellHistory;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{cells::exit::pair_valid_at_end, cells::*, origins::StoreCell};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{AssertData, DeploymentData, TargetData, ViewData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_units::{key_forms::is_param, paged_read::TableAt};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    kept_cells::*,
    kept_cells_page::number,
    kept_state::*,
    kept_state_room::{recurrent_state_places_for, unit_bytes, units_fit},
    kept_unit::*,
    kept_unit_kind::*,
    kept_cache_writes::cached_position_bytes,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    restore_params::{restore_params_are, lemma_restore_unit_params},
    restored_unit::{by_number, device_unit_cells, number_in},
    page_copies::{by_param, param, sum_of, CopyAt},
    recurrent_state_copies::{device_state_form, state_by_params, says_unit, unit_restored},
    kept_states::{about_state, plan_copies, plan_words, states_kept},
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayout;
use coral_plan_dataflow::kept_state::StateWords;
use coral_plan_dataflow::kept_unit_kind::UnitFacts;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use coral_spec::model::graph::StepId;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

mod word_terms;
mod terms;
mod listed;
mod restored;
mod events;
#[cfg(verus_keep_ghost)]
use word_terms::{
    lemma_before_words, lemma_guards_say, lemma_key_terms, lemma_left_guards, lemma_left_name,
    lemma_to_word, lemma_token_terms,
};
#[cfg(verus_keep_ghost)]
pub use word_terms::lemma_single_starts;
#[cfg(verus_keep_ghost)]
use listed::{lemma_batch_read, lemma_state_leaves, lemma_state_number, lemma_state_reads};
#[cfg(verus_keep_ghost)]
pub use restored::{lemma_neighbour_refused, lemma_none_restored, lemma_one_restored};
#[cfg(verus_keep_ghost)]
use events::{lemma_plan_parts, lemma_state_others, lemma_unit_inside};
#[cfg(verus_keep_ghost)]
pub use events::{lemma_state_back_left, lemma_state_inside};

verus! {

// ---------------------------------------------------------------- What the store says of a record
/// The tables of a plan's state words, in the form that the engine uses for every store.
// verus-lint: allow(no-new-open-spec): the same tables under other names
pub open spec fn store_tables(t: StateWords) -> StoreTables {
    StoreTables {
        inbox: StoreTableSet {
            from: t.from,
            to: t.to,
            cell: None,
            has: t.has,
            kind: t.kind,
            has_kind: t.has_kind,
            requests: t.rows,
            keeps: t.keeps,
            cut: t.cut,
        },
        live: t.live,
        starts: t.starts,
        pieces: t.pieces,
    }
}

/// The GPU's copy of the tables that `t` names.
// verus-lint: allow(no-new-open-spec): the same tables under other names
pub open spec fn store_copy(t: StateWords) -> StoreCopy {
    StoreCopy {
        at: StoreTableSet {
            from: t.copy.0,
            to: t.copy.1,
            cell: None,
            has: t.copy.2,
            kind: t.kind,
            has_kind: t.has_kind,
            requests: t.rows,
            keeps: t.keeps,
            cut: sent_cut(t),
        },
        upload: t.upload,
    }
}

/// The GPU copies of the tables `t`: in the buffer of each of `cs`, each table stands where it
/// stands in the inbox.
// verus-lint: allow(no-new-open-spec): a list of the same length
pub open spec fn state_copies(t: StateWords, cs: Seq<StateCopy>) -> Seq<StoreCopy> {
    Seq::new(cs.len(), |c: int| store_copy(by_copy(t, cs[c])))
}

/// The step before the first one that batched request `b` runs.
// verus-lint: allow(no-new-open-spec): one place of a chain
pub open spec fn step_before(batch: Seq<BatchedRequest>, b: int) -> StepId {
    batch[b].before()->0
}

/// Batched request `b` reads pair `p`: the unit that its word names, with the step before its own.
// verus-lint: allow(no-new-open-spec): one pair of a row
pub open spec fn request_reads(
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    b: int,
    p: CellStep,
) -> bool {
    0 <= b < batch.len() && words.reads[b].has && p == (
        unit_of(words.reads[b].from as int),
        step_before(batch, b),
    )
}

/// Step `j` of those that batched request `b` runs.
// verus-lint: allow(no-new-open-spec): one place of a chain
pub open spec fn own_step(batch: Seq<BatchedRequest>, b: int, j: int) -> StepId {
    batch[b].chain[batch[b].chain.len() - batch[b].count + j]
}

/// **The batched request is a piece of a prompt, not a short one**: it runs more steps than it has
/// places for, or it has several places and no state comes before it. With several places, a short
/// batched request leaves a state after each step. A piece leaves only one, after its last step and
/// in the last place.
// verus-lint: allow(no-new-open-spec): two comparisons
pub open spec fn request_is_piece(r: BatchedRequest, keeps: int) -> bool {
    r.count > keeps || keeps > 1 && r.before() is None
}

/// Batched request `b` is a piece of a prompt.
// verus-lint: allow(no-new-open-spec): one row of a list
pub open spec fn is_piece(batch: Seq<BatchedRequest>, keeps: int, b: int) -> bool {
    request_is_piece(batch[b], keeps)
}

/// Batched request `b` leaves a state `j`, of the `keeps` that it has places for. A short batched
/// request leaves one after each step that it runs, and a piece of a prompt leaves only the one in
/// the last place. Under a plan with mid-prompt states, a batched request leaves state 0 if some of
/// its steps come before that state, and always leaves state 1, its last.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn leaves_step(batch: Seq<BatchedRequest>, keeps: int, b: int, j: int) -> bool {
    match batch[b].way {
        Some(w) => j != 0 || 0 < w,
        None => if is_piece(batch, keeps, b) {
            j == keeps - 1
        } else {
            j < batch[b].count
        },
    }
}

/// The step after which batched request `b` leaves its state `j`, counted among its own steps: step
/// `j`, or its last one, or the last one before the mid-prompt state.
// verus-lint: allow(no-new-open-spec): one of three numbers
pub open spec fn left_nth(batch: Seq<BatchedRequest>, keeps: int, b: int, j: int) -> int {
    match batch[b].way {
        Some(w) => if j == 0 {
            w - 1
        } else {
            batch[b].count - 1
        },
        None => if is_piece(batch, keeps, b) {
            batch[b].count - 1
        } else {
            j
        },
    }
}

/// The step after which batched request `b` leaves its state `j`.
// verus-lint: allow(no-new-open-spec): one place of a chain
pub open spec fn left_step(batch: Seq<BatchedRequest>, keeps: int, b: int, j: int) -> StepId {
    own_step(batch, b, left_nth(batch, keeps, b, j))
}

/// With one place, a batched request leaves the state after its last step, whether it runs one step
/// or more.
pub proof fn lemma_one_place(batch: Seq<BatchedRequest>, b: int)
    requires
        0 < batch[b].count <= batch[b].chain.len() && batch[b].way is None,
    ensures
        leaves_step(batch, 1, b, 0) && left_step(batch, 1, b, 0) == batch[b].chain.last(),
{
}

/// Batched request `x.0` leaves pair `p` as its state `x.1`: the step, in the unit that word `x.1`
/// of its `keeps` words names.
// verus-lint: allow(no-new-open-spec): one pair of a row
pub open spec fn request_leaves(
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
    x: (int, int),
    p: CellStep,
) -> bool {
    0 <= x.0 < batch.len() && 0 <= x.1 < keeps && leaves_step(batch, keeps, x.0, x.1) && p == (
        unit_of(words.writes[x.0 * keeps + x.1] as int),
        left_step(batch, keeps, x.0, x.1),
    )
}

/// Word `j` of batched request `b` names a unit exactly if the batched request leaves a state `j`.
/// Otherwise the word is 0, and unit 0 belongs to nobody.
// verus-lint: allow(no-new-open-spec): one word
pub open spec fn word_said(
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
    b: int,
    j: int,
) -> bool {
    (words.writes[b * keeps + j] > 0) == leaves_step(batch, keeps, b, j)
}

/// Word `j` of the units that batched request `b` writes. The proofs use it as a trigger.
// verus-lint: allow(no-new-open-spec): one word
pub open spec fn written_word(words: SpecUnitWords, keeps: int, b: int, j: int) -> int {
    words.writes[b * keeps + j] as int
}

/// **A batched request without a state before it names, as the unit that it reads, one that it
/// writes.** Its kernels are told of no state there, but they may load the unit all the same. A
/// batched request that leaves a state after each of its steps writes into other units, and its
/// kernels ask for a state before it: of that case this says nothing.
#[verifier::opaque]
pub open spec fn starts_in_own(
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
    b: int,
) -> bool {
    words.reads[b].has || keeps != 1 && batch[b].way is None || exists|j: int|
        0 <= j < keeps && #[trigger] written_word(words, keeps, b, j) == words.reads[b].from
}

/// **What the store lists of a record is what its words say**: each batched request runs some steps
/// and reads the state before them if there is one. Of the `keeps` states that it has places for,
/// it leaves those that `leaves_step` says: with one place the state after its last step; with
/// more, a short batched request leaves one after each step, and a piece of a prompt the last alone
/// (`is_piece`); under a plan with mid-prompt states, the last and the mid-prompt state, if some of
/// its steps come before that. Which batched requests a plan speaks of its tables say
/// (`request_stated`).
#[verifier::opaque]
pub open spec fn says_batch(
    rec: InvocationCellAccess,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
) -> bool {
    &&& words.reads.len() == batch.len() && words.writes.len() == batch.len() * keeps
    &&& forall|b: int|
        0 <= b < batch.len() ==> 0 < (#[trigger] batch[b]).count <= batch[b].chain.len()
            && words.reads[b].has == (batch[b].before() is Some)
    &&& forall|b: int| 0 <= b < batch.len() ==> #[trigger] cut_said(words.cuts, batch, keeps, b)
    &&& forall|b: int, j: int|
        0 <= b < batch.len() && 0 <= j < keeps ==> #[trigger] word_said(words, batch, keeps, b, j)
    &&& forall|b: int| 0 <= b < batch.len() ==> #[trigger] starts_in_own(words, batch, keeps, b)
    &&& forall|p: CellStep| #[trigger]
        rec.reads(p) <==> exists|b: int| #[trigger] request_reads(words, batch, b, p)
    &&& forall|p: CellStep| #[trigger]
        rec.leaves(p) <==> exists|x: (int, int)| #[trigger]
            request_leaves(words, batch, keeps, x, p)
}

/// The record's names have step `j` of batched request `b`, under the index of its batch token.
// verus-lint: allow(no-new-open-spec): one key
pub open spec fn step_named(names: Names, batch: Seq<BatchedRequest>, b: int, j: int) -> bool {
    let key = ItemKey { group: -2, index: first_token_index(batch, b) + j };
    names.contains_key(key) && names[key] == own_step(batch, b, j)
}

/// The record's names of the steps that each batched request runs, and of the one before them.
#[verifier::opaque]
pub open spec fn names_request_steps(names: Names, batch: Seq<BatchedRequest>) -> bool {
    &&& forall|b: int, j: int|
        0 <= b < batch.len() && 0 <= j < batch[b].count ==> #[trigger] step_named(
            names,
            batch,
            b,
            j,
        )
    &&& forall|b: int|
        0 <= b < batch.len() && (#[trigger] batch[b]).before() is Some ==> {
            let first = ItemKey { group: -3, index: first_token_index(batch, b) };
            names.contains_key(first) && names[first] == step_before(batch, b)
        }
}

/// What a store of states did in a run.
pub ghost struct StateRun {
    /// Its history.
    pub history: CellHistory,
    /// What the store said of the batched requests of a record, by the record's number.
    pub words: spec_fn(int) -> SpecUnitWords,
    /// The batch of a record, by the record's number.
    pub batches: spec_fn(int) -> Seq<BatchedRequest>,
    /// How many units the store has.
    pub units: nat,
}

/// The record leaves nothing in the store.
#[verifier::opaque]
pub open spec fn leaves_no_state(rec: InvocationCellAccess) -> bool {
    forall|p: CellStep| !#[trigger] rec.leaves(p)
}

/// Entry fact `x.1` of plan `x.0` reads a state.
// verus-lint: allow(no-new-open-spec): the bounds of two indices and an opaque fact
pub open spec fn entry_state(d: DeploymentData, x: (int, int)) -> bool {
    0 <= x.0 < d.plans@.len() && 0 <= x.1 < d.plans@[x.0].entry@.len() && about_state(
        d.plans@[x.0].entry@[x.1],
        false,
    )
}

/// The store of states as the session has it: each unit is one cell.
// verus-lint: allow(no-new-open-spec): three fields
pub open spec fn state_units(units: nat) -> UnitStore {
    UnitStore { store: 0, units: units as int, cells: 1 }
}

/// **What a record leaves whose plan has no tables of the states.** If the plan says by its
/// record's numbers in which unit of the state's own buffer a state stands at its end, the record
/// brought that state back. The buffer matters: a copy to the host's memory also says by a number
/// what it leaves there. And a record that left something says so of every state that a plan reads:
/// a model has one for each layer, and a request goes on from all of them. So a record of any other
/// plan left nothing.
#[verifier::opaque]
pub open spec fn state_restored_by(
    d: DeploymentData,
    st: InvocationHeader,
    units: nat,
    rec: InvocationCellAccess,
) -> bool {
    &&& forall|x: (int, int), c: PagedCacheLayout, b: CopyAt| #[trigger]
        entry_state(d, x) && lies_in(d.plans@[x.0].entry@[x.1], c.layout.pool.0)
            && #[trigger] says_unit(d, st.plan, d.plans@[x.0].entry@[x.1], c, b)
            ==> restores_whole_unit(st, state_units(units), b, rec)
    &&& !leaves_no_state(rec) ==> forall|x: (int, int), b: nat| #[trigger]
        entry_state(d, x) && #[trigger] lies_in(d.plans@[x.0].entry@[x.1], b) ==> by_number(
            d,
            st.plan,
            b,
        )
}

/// **The record says of itself that it brings one state**: by its numbers `k` unit `b.0`, one of
/// the store's, and under the name that they say step `b.1`.
#[verifier::opaque]
pub open spec fn says_state(st: InvocationHeader, units: nat, k: CopyAt, b: (int, nat)) -> bool {
    unit_named(st, state_units(units), k) && number_at(st, k.device_unit) == b.0
        && st.names[unit_key(st, k, 0)] == StepId(b.1)
}

/// The state that `a` reads lies in buffer `b`.
// verus-lint: allow(no-new-open-spec): one field of the fact
pub open spec fn lies_in(a: AssertData, b: nat) -> bool {
    a->Stores_view.cells@[0].buffer.0 == b
}

/// Record `j` ran a plan, and the store says of it what its kernels were told; or, where the plan
/// has no tables, what its numbers say.
#[verifier::opaque]
pub open spec fn state_record_facts(
    d: DeploymentData,
    r: Run,
    j: int,
    s: StateRun,
    ts: PlanTables,
    cs: PlanCopies,
) -> bool {
    let (st, rec) = (r.invocations[j], s.history.records[j]);
    &&& invocation_physical(d.den(), st) && st.plan < d.plans@.len()
    &&& match ts(st.plan as int) {
        Some(t) => says_batch(rec, (s.words)(j), (s.batches)(j), t.keeps as int)
            && names_request_steps(st.names, (s.batches)(j)) && store_words_in_tables(
            st,
            store_tables(t),
            state_copies(t, cs(st.plan as int)),
            s.units,
            (s.words)(j),
            (s.batches)(j),
        ),
        None => state_restored_by(d, record_header(st), s.units, rec),
    }
}

/// The store of states as the plans see it.
// verus-lint: allow(no-new-open-spec): three fields
pub open spec fn state_store(f: UnitFacts, units: nat) -> PlanStore {
    PlanStore { store: 0, units: units as int, kind: unit_kind(f) }
}

// ---------------------------------------------------------------- One batched request of a fact
/// What the words in a memory say of the batched requests, for one fact: whether batched request
/// `b` counts, its unit, its key and its step.
pub ghost struct BatchWords {
    /// How many batched requests there are.
    pub requests: int,
    /// Whether the batched request counts.
    pub has: spec_fn(int) -> bool,
    /// Its unit.
    pub unit: spec_fn(int) -> int,
    /// The group of its key.
    pub group: int,
    /// The index of its key.
    pub index: spec_fn(int) -> int,
    /// The step that the key names.
    pub step: spec_fn(int) -> StepId,
}

/// The key of batched request `b`.
// verus-lint: allow(no-new-open-spec): one key
pub open spec fn request_key(y: BatchWords, b: int) -> ItemKey {
    ItemKey { group: y.group, index: (y.index)(b) }
}

/// What the fact reads for batched request `b` is what `y` says of it.
#[verifier::opaque]
pub open spec fn reads_request(f: UnitFact, m: Mem, args: Args, y: BatchWords, b: int) -> bool {
    let (view, t) = (f.a->Stores_view, f.a->Stores_target);
    &&& guards_defined(m, args, row_at(b), view.guards) && row_counts(f, m, args, b) == (y.has)(b)
    &&& word_value(m, args, row_at(b), f.unit) == Some(
        (y.unit)(b),
    )
    // Of a batched request that does not count, the index only has to be some number.
    &&& eval_affine(m, args, row_at(b), t.group) == Some(y.group) && eval_affine(
        m,
        args,
        row_at(b),
        t.index,
    ) is Some
    &&& (y.has)(b) ==> eval_affine(m, args, row_at(b), t.index) == Some((y.index)(b))
}

/// `reads_request` holds of every batched request, the units are the store's, and the names say the
/// steps.
#[verifier::opaque]
pub open spec fn reads_batch(
    f: UnitFact,
    m: Mem,
    args: Args,
    names: Names,
    units: nat,
    y: BatchWords,
) -> bool {
    &&& args.ints.contains_key(f.reqs) && args.ints[f.reqs] == y.requests && args.base.contains_key(
        f.c.layout.pool,
    )
    &&& forall|b: int|
        0 <= b < y.requests ==> #[trigger] reads_request(f, m, args, y, b) && 0 <= (y.unit)(b)
            < units && ((y.has)(b) ==> names.contains_key(request_key(y, b)) && names[request_key(
            y,
            b,
        )] == (y.step)(b))
}

/// Batched request `b` counts, and `p` is its unit with its step.
// verus-lint: allow(no-new-open-spec): one pair of a row
pub open spec fn say_pair(y: BatchWords, b: int, p: CellStep) -> bool {
    0 <= b < y.requests && (y.has)(b) && p == (unit_of((y.unit)(b)), (y.step)(b))
}

/// The store's words at the GPU's copy of the tables `t` in memory `m` say what `words` asks of
/// `batch` (`units_say`).
// verus-lint: allow(no-new-open-spec): `units_say` at the copy's words
pub open spec fn copy_says(
    t: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
) -> bool {
    units_say(
        store_words_at(m, args, store_copy(t).at, sent_starts(t)),
        words,
        batch,
        room(store_copy(t).at),
    )
}

/// The same at the tables in the inbox.
// verus-lint: allow(no-new-open-spec): `units_say` at the inbox's words
pub open spec fn inbox_says(
    t: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
) -> bool {
    units_say(
        store_words_at(m, args, store_tables(t).inbox, t.starts),
        words,
        batch,
        room(store_tables(t).inbox),
    )
}

/// What a memory with the GPU's copy says of batched request `b`: the store's words, its start and,
/// if the plan has mid-prompt states, where its own one stands. The plan's tables also speak of
/// such a batched request.
spec fn ends_known(
    t: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    b: int,
) -> bool {
    &&& copy_says(t, m, args, words, batch)
    &&& 0 <= b < batch.len() && words.reads.len() == batch.len() && cut_said(
        words.cuts,
        batch,
        t.keeps as int,
        b,
    )
    &&& forall|j: int| 0 <= j < t.keeps ==> #[trigger] word_said(words, batch, t.keeps as int, b, j)
    &&& batch[b].way is Some == t.cut is Some && (t.cut is Some ==> t.starts is Some)
    &&& 0 < batch[b].count <= batch[b].chain.len() && words.reads[b].has == (
    batch[b].before() is Some) && request_stated(store_tables(t), batch, b)
}

/// The GPU's copy says whether a state comes before batched request `b`.
// verus-lint: allow(no-new-open-spec): one word
pub open spec fn has_there(
    t: StateWords,
    m: Mem,
    args: Args,
    batch: Seq<BatchedRequest>,
    b: int,
) -> bool {
    word_value(m, args, row_at(b), copied_has_word(t)) == Some(
        if batch[b].before() is Some {
            1int
        } else {
            0int
        },
    )
}

/// What an entry fact says of the batched requests.
// verus-lint: allow(no-new-open-spec): the rows' words and steps
pub open spec fn batch_before(words: SpecUnitWords, batch: Seq<BatchedRequest>) -> BatchWords {
    BatchWords {
        requests: batch.len() as int,
        has: |b: int| words.reads[b].has,
        unit: |b: int| words.reads[b].from as int,
        group: -3,
        index: |b: int| first_token_index(batch, b),
        step: |b: int| step_before(batch, b),
    }
}

/// What exit fact `j` says of the batched requests, if each has places for `keeps` states.
// verus-lint: allow(no-new-open-spec): the rows' words and steps
pub open spec fn batch_after(
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
    j: int,
) -> BatchWords {
    BatchWords {
        requests: batch.len() as int,
        has: |b: int| leaves_step(batch, keeps, b, j),
        unit: |b: int| words.writes[b * keeps + j] as int,
        group: -2,
        index: |b: int| first_token_index(batch, b) + left_nth(batch, keeps, b, j),
        step: |b: int| left_step(batch, keeps, b, j),
    }
}

/// An entry fact reads the store's words of batched request `b`.
proof fn lemma_before_request(
    f: UnitFact,
    x: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    b: int,
)
    requires
        reads_by_tables(f, x) && inbox_says(x, m, args, words, batch),
        0 <= b < words.reads.len() && words.reads.len() == batch.len() && words.reads[b].from
            <= x.last,
    ensures
        reads_request(f, m, args, batch_before(words, batch), b),
{
    lemma_before_words(x, m, args, words, batch, b);
    lemma_token_terms(m, args, (store_tables(x).inbox, x.starts), words, batch, b);
    lemma_key_terms(m, args, b, -3);
    reveal(reads_by_tables);
    lemma_guards_say(
        x,
        m,
        args,
        b,
        f.a->Stores_view.guards,
        if words.reads[b].has {
            1int
        } else {
            0int
        },
        words.reads[b].from as int,
    );
    reveal(reads_request);
}

/// Exit fact `j` reads the store's words of a batched request.
proof fn lemma_after_request(
    f: UnitFact,
    x: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    at: (int, int),
)
    requires
        leaves_by_tables(f, x, at.1) && ends_known(x, m, args, words, batch, at.0) && 0 <= at.1
            < x.keeps,
    ensures
        reads_request(f, m, args, batch_after(words, batch, x.keeps as int, at.1), at.0),
{
    let (b, j) = at;
    lemma_left_name(x, m, args, words, batch, b, j);
    lemma_left_guards(x, m, args, words, batch, b, j);
    lemma_to_word(x, m, args, words, batch, b, j);
    lemma_key_terms(m, args, b, -2);
    reveal(leaves_by_tables);
    reveal(reads_request);
}

// ---------------------------------------------------------------- One record
/// What a proof about one invocation needs of it.
pub ghost struct InvocationStateParts {
    /// The facts about the state.
    pub f: UnitFacts,
    /// The record's tables, with the GPU copy that the kernels of this state read.
    pub t: StateWords,
    /// Every GPU copy that the plan has of the tables.
    pub copies: Seq<StoreCopy>,
    /// What the store said of the record.
    pub words: SpecUnitWords,
    /// The record's batch.
    pub batch: Seq<BatchedRequest>,
    /// How many units the store has.
    pub units: nat,
}

/// What the store says of the record is what its kernels are told.
// verus-lint: allow(no-new-open-spec): predicates that stay opaque
pub open spec fn one_state_record(
    st: PlanInvocation,
    rec: InvocationCellAccess,
    e: InvocationStateParts,
) -> bool {
    says_batch(rec, e.words, e.batch, e.t.keeps as int) && names_request_steps(st.names, e.batch)
        && store_words_in_tables(st, store_tables(e.t), e.copies, e.units, e.words, e.batch)
        && e.copies.contains(store_copy(e.t)) && st.args.base.contains_key(e.f.entry.c.layout.pool)
}

/// The copy that the state goes by has the store's words and the batch's starts from its upload on.
proof fn lemma_copy_words_in_tables(
    st: PlanInvocation,
    rec: InvocationCellAccess,
    e: InvocationStateParts,
)
    requires
        one_state_record(st, rec, e),
    ensures
        units_from_upload(
            st,
            writes_by_tables(e.t).by,
            (store_copy(e.t).at, sent_starts(e.t)),
            e.words,
            e.batch,
        ),
{
    reveal(store_words_in_tables);
    let c = choose|c: int| 0 <= c < e.copies.len() && e.copies[c] == store_copy(e.t);
    assert(e.copies[c].by() == writes_by_tables(e.t).by);
    assert(starts_copy(store_tables(e.t), e.copies[c]) == sent_starts(e.t));
}

/// What the store's words say of the states that batched request `b` leaves (`ends_known`), in a
/// memory with these words and the batch's starts.
proof fn lemma_ends_known(
    st: PlanInvocation,
    rec: InvocationCellAccess,
    e: InvocationStateParts,
    m: Mem,
    b: int,
)
    requires
        one_state_record(st, rec, e) && 0 <= b < e.batch.len() && (e.t.cut is Some
            ==> e.t.starts is Some),
        copy_says(e.t, m, st.args, e.words, e.batch),
    ensures
        ends_known(e.t, m, st.args, e.words, e.batch, b),
{
    let k = e.t.keeps as int;
    assert(cut_said(e.words.cuts, e.batch, k, b) && e.words.reads.len() == e.batch.len() && forall|
        j: int,
    |
        0 <= j < k ==> #[trigger] word_said(e.words, e.batch, k, b, j)) by {
        reveal(says_batch);
    }
    assert(0 < e.batch[b].count <= e.batch[b].chain.len() && e.words.reads[b].has == (
    e.batch[b].before() is Some)) by {
        reveal(says_batch);
    }
    reveal(store_words_in_tables);
    reveal(intermediate_states_match_table);
    assert(request_stated(store_tables(e.t), e.batch, b)) by {
        reveal(batch_stated);
    }
}

/// The record's names have the step after which a batched request leaves its state `j`.
proof fn lemma_left_named(names: Names, batch: Seq<BatchedRequest>, keeps: int, b: int, j: int)
    requires
        names_request_steps(names, batch) && 0 <= b < batch.len() && 0 <= j && leaves_step(
            batch,
            keeps,
            b,
            j,
        ),
        0 < batch[b].count <= batch[b].chain.len() && (batch[b].way matches Some(w) ==> w
            < batch[b].count),
    ensures
        ({
            let key = ItemKey {
                group: -2,
                index: first_token_index(batch, b) + left_nth(batch, keeps, b, j),
            };
            names.contains_key(key) && names[key] == left_step(batch, keeps, b, j)
        }),
{
    reveal(names_request_steps);
    assert(step_named(names, batch, b, left_nth(batch, keeps, b, j)));
}

/// The plan's exit facts about the state are those of the record's tables.
#[verifier::opaque]
pub open spec fn exits_right(st: PlanInvocation, e: InvocationStateParts) -> bool {
    let es = (e.f.exits)(st.plan as int);
    exits_by_tables(es, Some(e.t)) && forall|j: int|
        0 <= j < es.len() ==> (#[trigger] es[j]).c == e.f.entry.c
}

/// Exit fact `j` reads the words of state `j` of each batched request, at the record's end.
proof fn lemma_fact_reads(
    st: PlanInvocation,
    rec: InvocationCellAccess,
    e: InvocationStateParts,
    j: int,
)
    requires
        one_state_record(st, rec, e) && exits_right(st, e) && e.f.entry.c.rows_per_page == 1,
        0 <= j < (e.f.exits)(st.plan as int).len(),
    ensures
        reads_batch(
            (e.f.exits)(st.plan as int)[j],
            invocation_exit(st),
            st.args,
            st.names,
            e.units,
            batch_after(e.words, e.batch, e.t.keeps as int, j),
        ),
{
    let (f, m, y) = (
        (e.f.exits)(st.plan as int)[j],
        invocation_exit(st),
        batch_after(e.words, e.batch, e.t.keeps as int, j),
    );
    lemma_copy_words_in_tables(st, rec, e);
    reveal(store_words_in_tables);
    reveal(units_from_upload);
    assert(0 <= j < e.t.keeps && leaves_by_tables(f, e.t, j) && f.c == e.f.entry.c && (
    e.t.cut is Some ==> e.t.starts is Some)) by {
        reveal(exits_right);
        reveal(exits_by_tables);
    }
    assert(f.reqs == ParamId(e.t.live as nat)) by {
        reveal(leaves_by_tables);
    }
    assert forall|b: int| 0 <= b < y.requests implies #[trigger] reads_request(
        f,
        m,
        st.args,
        y,
        b,
    ) by {
        lemma_ends_known(st, rec, e, m, b);
        lemma_after_request(f, e.t, m, st.args, e.words, e.batch, (b, j));
    }
    assert forall|b: int|
        0 <= b < y.requests && #[trigger] reads_request(f, m, st.args, y, b) implies 0 <= (y.unit)(
        b,
    ) < e.units by {
        lemma_unit_words(
            m,
            st.args,
            (store_copy(e.t).at, sent_starts(e.t)),
            e.words,
            e.batch,
            (b, j),
        );
        assert(e.words.writes[b * e.t.keeps + j] < e.units);
    }
    assert forall|b: int|
        0 <= b < y.requests && #[trigger] reads_request(f, m, st.args, y, b) && (y.has)(
            b,
        ) implies st.names.contains_key(request_key(y, b)) && st.names[request_key(y, b)] == (
    y.step)(b) by {
        assert(0 < e.batch[b].count <= e.batch[b].chain.len() && cut_said(
            e.words.cuts,
            e.batch,
            e.t.keeps as int,
            b,
        )) by {
            reveal(says_batch);
        }
        lemma_left_named(st.names, e.batch, e.t.keeps as int, b, j);
    }
    lemma_batch_read(f, m, st.args, st.names, e.units, y);
}

/// The record's parts are those of its plan: the tables by which its kernels are told, or none.
// verus-lint: allow(no-new-open-spec): one case split
pub open spec fn parts_right(
    st: PlanInvocation,
    rec: InvocationCellAccess,
    f: UnitFacts,
    e: Option<InvocationStateParts>,
) -> bool {
    match e {
        Some(x) => one_state_record(st, rec, x) && x.f == f && f.writes[st.plan as int] == Some(
            writes_by_tables(x.t),
        ) && (x.t.cut is Some ==> x.t.starts is Some),
        None => f.writes[st.plan as int] is None,
    }
}

/// The parts of record `j`, whose plan has the words `t` and their copies `cs`. Its kernels read
/// this state's words from copy `c`.
// verus-lint: allow(no-new-open-spec): six fields
pub open spec fn state_parts(
    s: StateRun,
    f: UnitFacts,
    by: (StateWords, Seq<StateCopy>, int),
    j: int,
) -> InvocationStateParts {
    let (t, cs, c) = by;
    InvocationStateParts {
        f,
        t: by_copy(t, cs[c]),
        copies: state_copies(t, cs),
        words: (s.words)(j),
        batch: (s.batches)(j),
        units: s.units,
    }
}

/// These parts are what the store says of the record.
proof fn lemma_parts_make_state_record(
    d: DeploymentData,
    r: Run,
    j: int,
    s: StateRun,
    f: UnitFacts,
    by: (PlanTables, PlanCopies),
    c: int,
)
    requires
        state_record_facts(d, r, j, s, by.0, by.1) && (by.0)(r.invocations[j].plan as int) is Some,
        0 <= c < (by.1)(r.invocations[j].plan as int).len(),
        r.invocations[j].args.base.contains_key(f.entry.c.layout.pool),
    ensures
        ({
            let p = r.invocations[j].plan as int;
            one_state_record(
                r.invocations[j],
                s.history.records[j],
                state_parts(s, f, ((by.0)(p)->Some_0, (by.1)(p), c), j),
            )
        }),
{
    reveal(state_record_facts);
    let p = r.invocations[j].plan as int;
    let e = state_parts(s, f, ((by.0)(p)->Some_0, (by.1)(p), c), j);
    assert(e.copies[c] == store_copy(e.t));
}

/// **An entry fact about a state has its source.** `at`: the record that reads, and the fact in its
/// plan.
pub proof fn lemma_state_sourced(
    d: DeploymentData,
    r: Run,
    s: StateRun,
    f: UnitFacts,
    by: (PlanTables, PlanCopies),
    at: (int, int),
)
    requires
        0 <= at.0 < r.invocations.len() && at.0 < s.history.records.len(),
        all_found(s.history) && s.history.gone == ISet::<int>::empty() && s.history.overwrite_rule
            == own_cell(),
        forall|j: int| 0 <= j <= at.0 ==> #[trigger] state_record_facts(d, r, j, s, by.0, by.1),
        forall|j: int|
            0 <= j <= at.0 ==> #[trigger] store_placed(
                state_store(f, s.units),
                r.invocations[j],
                r.invocations[at.0].args,
            ),
        units_fit(d, f.entry.c, s.units),
        (by.0)(r.invocations[at.0].plan as int) matches Some(t) ==> s.units <= t.last + 1,
        0 <= at.1 < d.plans@[r.invocations[at.0].plan as int].entry@.len(),
        state_kept(
            d,
            r.invocations[at.0].plan as int,
            d.plans@[r.invocations[at.0].plan as int].entry@[at.1],
            f,
            by.0,
            by.1,
        ),
        about_state(d.plans@[r.invocations[at.0].plan as int].entry@[at.1], false),
    ensures
        entry_sourced(d.den(), r, at.0, at.1),
{
    let (k, h, w) = (at.0, s.history, state_store(f, s.units));
    let (q, args) = (r.invocations[k].plan as int, r.invocations[k].args);
    let (ts, cs) = by;
    let a = d.plans@[q].entry@[at.1];
    assert forall|j: int| 0 <= j <= k implies (#[trigger] r.invocations[j]).plan
        < d.plans@.len() by {
        assert(state_record_facts(d, r, j, s, ts, cs));
        reveal(state_record_facts);
    }
    assert(kept_in_cells(d, q, a, w.kind)) by {
        reveal(state_kept);
        lemma_unit_kept(d, q, a, f);
    }
    assert(reads_found(h, k)) by {
        reveal(all_found);
    }
    let x = lemma_plan_parts(d, q, a, f, by, q);
    assert(reads_match_entry_fact(w, r.invocations[k], h.records[k])) by {
        assert(state_record_facts(d, r, k, s, ts, cs) && store_placed(w, r.invocations[k], args));
        assert(ts(q) is Some && reads_by_tables(f.entry, ts(q)->Some_0)) by {
            reveal(state_kept);
        }
        // The entry fact reads the inbox, which is the same whichever copy the state uses.
        assert(reads_by_tables(f.entry, x.0)) by {
            reveal(reads_by_tables);
        }
        reveal(store_placed);
        lemma_parts_make_state_record(d, r, k, s, f, by, x.1);
        lemma_state_reads(
            r.invocations[k],
            h.records[k],
            state_parts(s, f, (ts(q)->Some_0, cs(q), x.1), k),
        );
    }
    assert forall|j: int| 0 <= j < k implies record_spares_other_cells(
        r,
        j,
        #[trigger] h.records[j],
        h.overwrite_rule,
        places_of(w, args),
    ) && (leaves_some(w, h.records[j]) ==> leaves_are(
        w,
        r.invocations[j],
        h.records[j],
        h.overwrite_rule,
    )) by {
        lemma_state_before(d, r, s, f, by, (q, at.1), (k, j));
    }
    assert(store_given(r, h, w, k)) by {
        assert forall|m: int| 0 <= m <= k implies store_placed(
            w,
            #[trigger] r.invocations[m],
            args,
        ) by {
            assert(store_placed(
                state_store(f, s.units),
                r.invocations[m],
                r.invocations[at.0].args,
            ));
        }
        assert forall|m: int|
            0 <= m < k && !h.gone.contains(m) && leaves_some(w, h.records[m]) implies leaves_are(
            w,
            #[trigger] r.invocations[m],
            h.records[m],
            h.overwrite_rule,
        ) by {
            assert(record_spares_other_cells(
                r,
                m,
                h.records[m],
                h.overwrite_rule,
                places_of(w, args),
            ));
        }
        reveal(store_given);
    }
    lemma_kept_sourced(d, r, h, w, at);
}

/// **A record whose plan has no tables of the store, against one state that a plan reads.** The
/// record brought the state back, if its plan says so by its numbers, or it left nothing. `on`: the
/// record's number, and the arguments that place the state. `at`: the plan and its entry fact that
/// reads the state.
proof fn lemma_no_tables(
    d: DeploymentData,
    r: Run,
    on: (int, Args),
    s: StateRun,
    f: UnitFacts,
    by: (PlanTables, PlanCopies),
    at: (int, int),
)
    requires
        0 <= on.0 < r.invocations.len() && s.history.overwrite_rule == own_cell(),
        state_record_facts(d, r, on.0, s, by.0, by.1) && (by.0)(
            r.invocations[on.0].plan as int,
        ) is None,
        entry_state(d, at) && state_kept(d, at.0, d.plans@[at.0].entry@[at.1], f, by.0, by.1),
        units_fit(d, f.entry.c, s.units) && store_placed(
            state_store(f, s.units),
            r.invocations[on.0],
            on.1,
        ),
    ensures
        record_spares_other_cells(
            r,
            on.0,
            s.history.records[on.0],
            own_cell(),
            places_of(state_store(f, s.units), on.1),
        ),
        leaves_some(state_store(f, s.units), s.history.records[on.0]) ==> leaves_are(
            state_store(f, s.units),
            r.invocations[on.0],
            s.history.records[on.0],
            own_cell(),
        ),
{
    let (j, args) = on;
    let (st, rec, w, c) = (
        r.invocations[j],
        s.history.records[j],
        state_store(f, s.units),
        f.entry.c,
    );
    let (p, a) = (st.plan as int, d.plans@[at.0].entry@[at.1]);
    assert(invocation_physical(d.den(), st) && p < d.plans@.len() && state_restored_by(
        d,
        record_header(st),
        s.units,
        rec,
    )) by {
        reveal(state_record_facts);
    }
    let x = lemma_plan_parts(d, at.0, a, f, by, p);
    assert(p as nat == st.plan);
    assert(lies_in(a, c.layout.pool.0)) by {
        reveal(AssertData::den);
        reveal(ViewData::den);
        reveal(about_state);
        assert(a.den()->Stores_view.cells[0] == a->Stores_view.cells@[0].den());
    }
    match (f.restores)(p) {
        Some(b) => {
            assert(unit_store(w) == state_units(s.units));
            assert(restores_whole_unit(record_header(st), state_units(s.units), b, rec)) by {
                reveal(state_restored_by);
                assert(entry_state(d, at) && lies_in(a, c.layout.pool.0) && says_unit(
                    d,
                    record_header(st).plan,
                    d.plans@[at.0].entry@[at.1],
                    c,
                    b,
                ));
            }
            assert(store_inside(d.den(), w, st)) by {
                assert forall|v: int| is_number(w, v) implies #[trigger] cached_position_bytes(
                    st.args,
                    c,
                    v,
                ).subset_of(buffer_bytes(st.args, d.den().plans[p].frame, c.layout.pool)) by {
                    lemma_unit_inside(d, st, c, s.units, v);
                }
                reveal(store_inside);
            }
            lemma_unit_left(d, r, (j, rec), (w, b), own_cell(), args);
        },
        None => {
            assert(leaves_no_state(rec)) by {
                reveal(state_restored_by);
                assert(lies_in(a, c.layout.pool.0));
            }
            lemma_state_others(d, r, j, s.history, f, (s.units, args), None);
            assert(!leaves_some(w, rec)) by {
                reveal(leaves_no_state);
                reveal(leaves_some);
            }
        },
    }
}

/// An earlier record leaves the other units alone, and the exit facts of its plan speak of what it
/// leaves. `of`: the plan and its entry fact that reads the state. `kj`: record `k`, whose
/// arguments place the state, and the earlier record `j`.
proof fn lemma_state_before(
    d: DeploymentData,
    r: Run,
    s: StateRun,
    f: UnitFacts,
    by: (PlanTables, PlanCopies),
    of: (int, int),
    kj: (int, int),
)
    requires
        0 <= kj.1 < kj.0 < r.invocations.len() && 0 <= of.0 < d.plans@.len(),
        s.history.overwrite_rule == own_cell(),
        state_record_facts(d, r, kj.1, s, by.0, by.1) && store_placed(
            state_store(f, s.units),
            r.invocations[kj.1],
            r.invocations[kj.0].args,
        ),
        units_fit(d, f.entry.c, s.units),
        entry_state(d, of) && state_kept(d, of.0, d.plans@[of.0].entry@[of.1], f, by.0, by.1),
    ensures
        record_spares_other_cells(
            r,
            kj.1,
            s.history.records[kj.1],
            s.history.overwrite_rule,
            places_of(state_store(f, s.units), r.invocations[kj.0].args),
        ),
        leaves_some(state_store(f, s.units), s.history.records[kj.1]) ==> leaves_are(
            state_store(f, s.units),
            r.invocations[kj.1],
            s.history.records[kj.1],
            s.history.overwrite_rule,
        ),
{
    let (k, j) = kj;
    let (st, rec, q) = (r.invocations[j], s.history.records[j], of.0);
    let (p, (ts, cs)) = (st.plan as int, by);
    assert(invocation_physical(d.den(), st) && p < d.plans@.len()) by {
        reveal(state_record_facts);
    }
    let x = lemma_plan_parts(d, q, d.plans@[q].entry@[of.1], f, by, p);
    assert(st.args.base.contains_key(f.entry.c.layout.pool)) by {
        reveal(store_placed);
    }
    match ts(p) {
        Some(t) => {
            let e = state_parts(s, f, (t, cs(p), x.1), j);
            lemma_parts_make_state_record(d, r, j, s, f, by, x.1);
            assert(exits_right(st, e)) by {
                reveal(exits_right);
            }
            assert(e.t.cut is Some ==> e.t.starts is Some) by {
                reveal(exits_right);
                reveal(exits_by_tables);
            }
            lemma_state_others(d, r, j, s.history, f, (s.units, r.invocations[k].args), Some(e));
            lemma_state_leaves(st, rec, e);
            assert(leaves_are(state_store(f, s.units), st, rec, own_cell()));
        },
        None => {
            lemma_no_tables(d, r, (j, r.invocations[k].args), s, f, by, of);
        },
    }
}

/// **What the records before record `k` left of a state** (`cell_join::earlier_left`), which entry
/// fact `of.1` of plan `of.0` reads. Record `k` need not run that plan.
pub proof fn lemma_state_earlier(
    d: DeploymentData,
    r: Run,
    s: StateRun,
    f: UnitFacts,
    by: (PlanTables, PlanCopies),
    of: (int, int),
    k: int,
)
    requires
        0 <= k < r.invocations.len() && k <= s.history.records.len(),
        s.history.gone == ISet::<int>::empty() && s.history.overwrite_rule == own_cell(),
        forall|j: int| 0 <= j < k ==> #[trigger] state_record_facts(d, r, j, s, by.0, by.1),
        forall|j: int|
            0 <= j < k ==> #[trigger] store_placed(
                state_store(f, s.units),
                r.invocations[j],
                r.invocations[k].args,
            ),
        units_fit(d, f.entry.c, s.units),
        0 <= of.0 < d.plans@.len() && 0 <= of.1 < d.plans@[of.0].entry@.len(),
        entry_state(d, of) && state_kept(d, of.0, d.plans@[of.0].entry@[of.1], f, by.0, by.1),
    ensures
        earlier_left(r, history_below(s.history, k), state_store(f, s.units), k),
{
    let (h, w, args) = (
        history_below(s.history, k),
        state_store(f, s.units),
        r.invocations[k].args,
    );
    assert forall|m: int| 0 <= m < k implies record_spares_other_cells(
        r,
        m,
        #[trigger] h.records[m],
        h.overwrite_rule,
        places_of(w, args),
    ) by {
        assert(state_record_facts(d, r, m, s, by.0, by.1));
        lemma_state_before(d, r, s, f, by, of, (k, m));
    }
    assert forall|m: int|
        0 <= m < k && !h.gone.contains(m) && leaves_some(w, h.records[m]) implies leaves_are(
        w,
        #[trigger] r.invocations[m],
        h.records[m],
        h.overwrite_rule,
    ) by {
        assert(state_record_facts(d, r, m, s, by.0, by.1));
        lemma_state_before(d, r, s, f, by, of, (k, m));
    }
    reveal(earlier_left);
}

} // verus!
