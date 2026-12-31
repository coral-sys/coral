//! **From what a store did to the run** (`StoreServed`): the last thing that the author of a kind
//! of kept state proves, so that a session can serve it.
//!
//! The author has three pieces. The plans' half says which entry facts are about the state and what
//! every plan owes them (coral-plan-dataflow, `stores::StoreSpec`). The driver is what the store
//! does in a session (`store_driver`). And `stores::StoreSourced` says that a fact has its source,
//! from what a session shows (`given`). This trait joins them: `lemma_given` proves `given` from
//! what the engine shows **for every store alike** (`store_facts_shown`).
//!
//! What the engine shows of record `j`:
//!
//! - the store's history has it under its number, with what its actions list, and every record
//!   found what it read;
//! - the actions are those of the batch that ran, and the record's names say so;
//! - the words that its kernels read of the store, in tables of the record's own upload, are those
//!   of the actions.
//!
//! A way to `given` is `cell_join::store_given`: the three give `reads_match_entry_fact`,
//! `leaves_are` and `writes_only_spoiled_cells` of each record, by the words that the plans' facts
//! read. `cell_join::lemma_kept_sourced` goes on from there.
#[cfg(verus_keep_ghost)]
use crate::frame_names::{frame_names, kept_names, value_names};
use crate::frame_names::BatchedRequest;
use crate::staged_facts::record_states::{StoreCopy, StoreTables};
#[cfg(verus_keep_ghost)]
use crate::staged_facts::record_states::{
    batch_stated, starts_copy, starts_from_upload, starts_in_run, intermediate_states_match_table,
    words_from_upload, words_in_run, SpecUnitWords,
};
#[cfg(verus_keep_ghost)]
use crate::served_shown::cells_stay;
#[cfg(verus_keep_ghost)]
use crate::{
    cell_join::{earlier_left, history_below, store_placed},
    state_records::state_store,
};
#[cfg(verus_keep_ghost)]
use crate::state_records::says_state;
#[cfg(verus_keep_ghost)]
use crate::store_driver::{one_left, untouched, StoreDriver};
use crate::store_driver::RequestStore;
#[cfg(verus_keep_ghost)]
use crate::unit_restore::{number_at, record_header};
#[cfg(verus_keep_ghost)]
use crate::unit_restore::InvocationHeader;
use crate::stores::StoreSourced;
use coral_runtime_session_tables::cells::CellHistory;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cells::{all_found, InvocationCellAccess, CellStep},
    lineage::is_chain_to,
    origins::StoreCell,
};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    restore_params::restore_params_are,
    restored_unit::by_number,
    page_copies::{by_param, placed_by_param},
    kept_state_room::unit_bytes,
};
use coral_plan_units::key_forms::KeyParts;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    recurrent_state_copies::{state_by_params, copies_state_of},
    kept_whole::off_host,
};
use coral_plan_dataflow::{page_copies::CopyAt, kept_unit_kind::UnitFacts};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
use coral_spec::model::graph::{EdgeId, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepGraph;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use core::marker::Sized;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The batch for which a record asked the store, with one entry for each batched request. An entry
/// that runs nothing is a place whose request takes no part in the record.
pub ghost struct AskedBatch {
    /// The list from which the record's names are made.
    pub requests: Seq<BatchedRequest>,
    /// How many units the record's plan writes for each batched request, or 0 if it does not have
    /// the store.
    pub keeps: nat,
}

/// What a store did in a run, record by record. `R`: the type of its actions.
pub ghost struct StoreRun<R> {
    /// Its history.
    pub history: CellHistory,
    /// What each record did in the store. `None`: nothing.
    pub recorded_actions: Seq<Option<R>>,
    /// The batch of each record.
    pub batches: Seq<AskedBatch>,
    /// The step that put the weights in memory.
    pub load: StepId,
    /// The edge of the step graph along which the steps of a request follow one another.
    pub edge: EdgeId,
    /// How many units the store was opened with.
    pub units: nat,
}

/// **The batch is the record's**: its batched requests are chains of the run, and the record's
/// names are made of it, whole. A record that keeps outputs on the GPU has names for those too, and
/// for the values that units hold.
#[verifier::opaque]
pub open spec fn batch_ran(
    step_graph: StepGraph,
    st: PlanInvocation,
    edge: EdgeId,
    load: StepId,
    batch: Seq<BatchedRequest>,
) -> bool {
    &&& forall|b: int|
        0 <= b < batch.len() ==> (#[trigger] batch[b]).wf() && (batch[b].chain.len() > 0
            ==> is_chain_to(step_graph, batch[b].chain.last(), edge, batch[b].chain))
    &&& st.names == frame_names(batch, load) || exists|
        prev: Seq<StepId>,
        held: Map<(nat, nat), StepId>,
    |
        st.names == #[trigger] value_names(kept_names(frame_names(batch, load), prev), held)
}

/// **The kernels run the batched requests and are told the store's words of them**: from the
/// record's start to its end in the inbox, and in the copy of each GPU from its own upload on. Each
/// word names a unit of the store. Between the uploads of two GPUs their copies may differ.
#[verifier::opaque]
pub open spec fn store_words_in_tables(
    st: PlanInvocation,
    t: StoreTables,
    copies: Seq<StoreCopy>,
    units: nat,
    requests: nat,
    words: SpecUnitWords,
) -> bool {
    &&& words.reads.len() == requests && st.args.ints.contains_key(ParamId(t.live as nat))
        && st.args.ints[ParamId(t.live as nat)] == requests
    &&& forall|b: int| 0 <= b < words.reads.len() ==> (#[trigger] words.reads[b]).from < units
    &&& forall|i: int| 0 <= i < words.writes.len() ==> #[trigger] words.writes[i] < units
    &&& words_in_run(st, t.inbox, words) && forall|c: int|
        0 <= c < copies.len() ==> words_from_upload(
            st,
            (#[trigger] copies[c]).by(),
            copies[c].at,
            words,
        )
}

/// **The batched requests are such as the store's tables speak of, and start where they say**, in
/// the inbox for the whole record and in each copy from its own upload on.
#[verifier::opaque]
pub open spec fn request_starts_in_tables(
    st: PlanInvocation,
    t: StoreTables,
    copies: Seq<StoreCopy>,
    batch: Seq<BatchedRequest>,
) -> bool {
    &&& batch_stated(t, batch) && starts_in_run(st, t.starts, t.inbox.requests, batch)
        && intermediate_states_match_table(t.inbox.cut is Some, batch)
    &&& forall|c: int|
        0 <= c < copies.len() ==> starts_from_upload(
            st,
            (#[trigger] copies[c]).by(),
            starts_copy(t, copies[c]),
            t.inbox.requests,
            batch,
        )
}

/// Plan `p` brings back the value that entry fact `x.1` of plan `x.0` reads. That fact reads a
/// value of a kept store through its record's words. Exit fact `y` of plan `p` names, by its
/// record's number, a unit of the same buffer with the same value.
// verus-lint: allow(no-new-open-spec): two facts side by side, which verified startup compares
pub open spec fn plan_restores_value(d: DeploymentData, p: int, x: (int, int), y: int) -> bool {
    let (a, e) = (d.plans@[x.0].entry@[x.1], d.plans@[p].exit@[y]);
    &&& 0 <= x.0 < d.plans@.len() && 0 <= x.1 < d.plans@[x.0].entry@.len() && 0 <= p
        < d.plans@.len() && 0 <= y < d.plans@[p].exit@.len()
    &&& !by_param(a) && by_param(e) && placed_by_param(e) && a is Stores && e is Stores
    &&& a->Stores_view.cells@.len() > 0 && e->Stores_view.cells@[0].buffer.0
        == a->Stores_view.cells@[0].buffer.0 && e->Stores_target.node.den()
        == a->Stores_target.node.den()
}

/// The last term of the place of the fact's first cell: the length of a unit in bytes, and the
/// parameter that says which unit.
// verus-lint: allow(no-new-open-spec): one term
pub open spec fn unit_term(a: AssertData) -> (i64, VarData) {
    a->Stores_view.cells@[0].offset.linear.terms@.last()
}

/// The length of a unit in bytes, for a fact in which a word of the record says which unit: the
/// factor of that word.
// verus-lint: allow(no-new-open-spec): one number
pub open spec fn word_unit(a: AssertData) -> int {
    a->Stores_view.cells@[0].offset.words@[0].0 as int
}

/// The record left something in the unit that its number says in exit fact `e`, and that number is
/// one of its own.
#[verifier::opaque]
pub open spec fn left_by_number(
    st: InvocationHeader,
    e: AssertData,
    units: nat,
    rec: InvocationCellAccess,
) -> bool {
    unit_term(e).1 matches VarData::Param(k) && st.ints.contains_key(ParamId(k.0 as nat)) && 0
        <= number_at(st, k.0) < units && exists|p: CellStep| #[trigger]
        rec.leaves(p) && p.0.unit == number_at(st, k.0)
}

/// Buffer `b` holds what some entry fact of a plan speaks of, off the host. So it has one home,
/// made at verified startup.
#[verifier::opaque]
pub open spec fn cell_read(d: DeploymentData, b: u64) -> bool {
    exists|q: int, x: int, c: int| #[trigger] fact_cell(d, q, x, c, b)
}

/// Buffer `b` is that of cell `c` of entry fact `x` of plan `q`, which is not about the host's
/// memory.
// verus-lint: allow(no-new-open-spec): the bounds of three indices
pub open spec fn fact_cell(d: DeploymentData, q: int, x: int, c: int, b: u64) -> bool {
    &&& 0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && off_host(
        d,
        q,
        d.plans@[q].entry@[x],
    )
    &&& d.plans@[q].entry@[x] matches AssertData::Stores { view, .. } && 0 <= c < view.cells@.len()
        && view.cells@[c].buffer.0 == b
}

/// **A kind of kept state with a store of its own**: what the store does in a session, and where
/// the plans have it.
pub trait StorePlaced: StoreSourced {
    /// The type of the store that a session holds.
    type Driver: RequestStore;

    /// The buffers of the store's cells, the same in every plan. A unit of the store has its part
    /// in each of them, under the same number.
    spec fn cells(d: DeploymentData, n: KeyParts) -> Seq<u64>;

    /// **Each of these buffers is read by an entry fact that is not about the host's memory**, so
    /// it lies at one address in all records.
    proof fn lemma_cells_read(d: DeploymentData, n: KeyParts)
        requires
            Self::kept_by_plans(d, n),
        ensures
            forall|i: int|
                0 <= i < Self::cells(d, n).len() ==> cell_read(d, #[trigger] Self::cells(d, n)[i]),
    ;

    /// The tables that tell the plan's kernels what the batched requests read and write. `None`:
    /// the plan does not have the store.
    spec fn tables(d: DeploymentData, n: KeyParts, plan: int) -> Option<StoreTables>;

    /// The copies of these tables, one for each GPU that has some of `cells`. There are none if the
    /// plan does not have the store.
    spec fn copies(d: DeploymentData, n: KeyParts, plan: int) -> Seq<StoreCopy>;

    /// **What a record that brings something back leaves in the store.** Its plan has no tables of
    /// the store, and says by its record's numbers what it leaves. `rec`: what the store's history
    /// has of the record.
    spec fn came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: nat,
        rec: InvocationCellAccess,
    ) -> bool;

    /// **`came` holds of a record that left nothing, if its plan says of none of the store's
    /// buffers by a number what it leaves there.** A copy to the host's memory says so only of the
    /// host's buffer.
    proof fn lemma_none_came(d: DeploymentData, n: KeyParts, st: InvocationHeader, units: nat)
        requires
            forall|i: int|
                0 <= i < Self::cells(d, n).len() ==> !by_number(
                    d,
                    st.plan,
                    #[trigger] Self::cells(d, n)[i] as nat,
                ),
        ensures
            Self::came(d, n, st, units, untouched()),
    ;

    /// **`came` holds of a record that brought one state back**, if its plan says of each of the
    /// store's buffers by the numbers `k` what it leaves there, and the record's own numbers and
    /// names say unit `b.0` and step `b.1`.
    proof fn lemma_one_came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: nat,
        k: CopyAt,
        b: (int, nat),
    )
        requires
            restore_params_are(d, st.plan, k) && says_state(st, units, k, b),
            forall|i: int|
                0 <= i < Self::cells(d, n).len() ==> by_number(
                    d,
                    st.plan,
                    #[trigger] Self::cells(d, n)[i] as nat,
                ),
        ensures
            Self::came(d, n, st, units, one_left(b.0, b.1)),
    ;

    /// **What a record brings back is in the unit that its number says.** If the record's plan says
    /// so of a value that some entry fact reads there, the store's history has it.
    proof fn lemma_back_left(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: nat,
        rec: InvocationCellAccess,
        x: (int, int),
        y: int,
    )
        requires
            Self::kept_by_plans(d, n) && Self::came(d, n, st, units, rec),
            plan_restores_value(d, st.plan, x, y) && Self::is_about(d.plans@[x.0].entry@[x.1]),
        ensures
            left_by_number(st, d.plans@[st.plan].exit@[y], units, rec),
            unit_term(d.plans@[st.plan].exit@[y]).0 == word_unit(d.plans@[x.0].entry@[x.1]),
    ;

    /// **All bytes of a unit lie in its buffer**, in every plan, for each value that an entry fact
    /// reads through its record's words.
    proof fn lemma_unit_inside(
        d: DeploymentData,
        n: KeyParts,
        units: nat,
        x: (int, int),
        at: (int, Args),
        v: int,
    )
        requires
            Self::kept_by_plans(d, n) && Self::fits(d, n, units),
            0 <= x.0 < d.plans@.len() && 0 <= x.1 < d.plans@[x.0].entry@.len() && Self::is_about(
                d.plans@[x.0].entry@[x.1],
            ) && !by_param(d.plans@[x.0].entry@[x.1]),
            0 <= at.0 < d.plans@.len() && args_ok(d.den(), at.0 as nat, at.1) && 0 <= v < units,
        ensures
            ({
                let a = d.plans@[x.0].entry@[x.1];
                let b = BufferId(a->Stores_view.cells@[0].buffer.0 as nat);
                a is Stores && unit_bytes(at.1, b, word_unit(a), v).subset_of(
                    buffer_bytes(at.1, d.den().plans[at.0].frame, b),
                )
            }),
    ;

    /// `units` units lie whole in the buffers of the cells, in every plan that has the store.
    spec fn fits(d: DeploymentData, n: KeyParts, units: nat) -> bool;

    /// If no plan has the store, it needs no unit.
    proof fn lemma_fits_nowhere(d: DeploymentData, n: KeyParts)
        requires
            Self::kept_by_plans(d, n),
            forall|q: int| 0 <= q < d.plans@.len() ==> (#[trigger] Self::tables(d, n, q)) is None,
        ensures
            Self::fits(d, n, 0),
    ;

    /// `tables`, computed.
    fn compute_store_tables(d: &DeploymentData, n: &KeyParts, plan: usize) -> (r: Option<
        StoreTables,
    >)
        requires
            plan < d.plans@.len(),
        ensures
            r == Self::tables(*d, *n, plan as int),
    ;

    /// `copies`, computed.
    fn compute_store_copies(d: &DeploymentData, n: &KeyParts, plan: usize) -> (r: Vec<StoreCopy>)
        requires
            plan < d.plans@.len(),
        ensures
            r@ == Self::copies(*d, *n, plan as int),
    ;

    /// `cells`, computed.
    fn compute_cell_buffers(d: &DeploymentData, n: &KeyParts) -> (r: Vec<u64>)
        ensures
            r@ == Self::cells(*d, *n),
    ;

    /// **Opens the store**, with as many units as its buffers have in the plans, and nothing in
    /// them. It is called only if some plan has the store (`served_list::kept_open`). This is the
    /// only place that says the number of units. The number of requests is a different one, since
    /// the kernels keep unit 0 for the places after the live batched requests. `None`: the plans
    /// disagree about the number, or have no room for any request.
    ///
    /// A store with no unit is useless, because every batch would be refused. Whether it has one
    /// for a request is for `RequestStore::places` to say, which the session asks before it reads
    /// the weights.
    fn open(d: &DeploymentData, n: &KeyParts) -> (r: Option<Self::Driver>)
        ensures
            r matches Some(x) ==> {
                &&& x.units() > 0 && Self::fits(*d, *n, x.units())
                &&& x.ready() && x.frontier() == 0 && forall|c: StoreCell|
                    (#[trigger] (x.holds())(c)) is None
            },
    ;
}

/// **A kind of kept state that a session can serve**: the author shows that its facts have their
/// source. This is a trait apart from [`StorePlaced`], because Verus does not accept a trait
/// function whose contract uses a predicate over the trait itself.
pub trait StoreServed: StorePlaced {
    /// **What the engine shows of the store gives `given`**, for the run `r` up to record `k`.
    ///
    /// A library lists the kinds of all its models, so this is also asked if no plan has the kind.
    /// Then no record has its tables and the store may have no unit. `given` has to hold in that
    /// case too, and may not ask for a unit or a plan.
    proof fn lemma_given(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreRun<<Self::Driver as StoreDriver>::Actions>,
    )
        requires
            Self::kept_by_plans(d, n),
            store_facts_shown::<Self>(d, n, r, k, s),
        ensures
            Self::given(d, n, r, k),
    ;

    /// **What the records before a copying record left of the state that it reads**
    /// (`cell_join::earlier_left`), by the store's history up to that record. The copy finds the
    /// state's unit by its own numbers, so nothing is asked of its words here. `x` says which state
    /// the fact of its plan is about. `f`: the numbers of the state's facts for which the store has
    /// room.
    proof fn lemma_left_before(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreRun<<Self::Driver as StoreDriver>::Actions>,
        x: StateCopySource,
    ) -> (f: UnitFacts)
        requires
            Self::kept_by_plans(d, n),
            store_facts_shown::<Self>(d, n, r, k, s),
            0 <= x.record <= k,
            Self::is_about(d.plans@[x.at.0].entry@[x.at.1]) && state_by_params(
                d.plans@[x.at.0].entry@[x.at.1],
            ),
            copies_state_of(d, x.at, x.of, x.f, x.k),
        ensures
            copies_state_of(d, x.at, x.of, f, x.k),
            earlier_left(r, history_below(s.history, x.record), state_store(f, s.units), x.record),
            store_placed(
                state_store(f, s.units),
                r.invocations[x.record],
                r.invocations[x.record].args,
            ),
    ;
}

/// A record that copies a state, and which state it copies.
pub ghost struct StateCopySource {
    /// The record.
    pub record: int,
    /// The plan that the record runs, and its entry fact about the state.
    pub at: (int, int),
    /// The state itself: a plan that serves, and its entry fact that reads the state.
    pub of: (int, int),
    /// The numbers of the state's facts.
    pub f: UnitFacts,
    /// The numbers of the record.
    pub k: CopyAt,
}

/// **Plan `p` says of no buffer by its record's numbers what it leaves there**: it copies nothing
/// back.
#[verifier::opaque]
pub open spec fn names_no_number(d: DeploymentData, p: int) -> bool {
    forall|b: nat| !#[trigger] by_number(d, p, b)
}

/// What the engine shows of record `j` for any store.
#[verifier::opaque]
pub open spec fn record_facts_shown<A: StorePlaced + ?Sized>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    j: int,
    s: StoreRun<<A::Driver as StoreDriver>::Actions>,
) -> bool {
    let (st, cells, batch, keeps) = (
        r.invocations[j],
        A::cells(d, n),
        s.batches[j].requests,
        s.batches[j].keeps,
    );
    // The record ran a plan and met the physical half of its contracts. The store's buffers have
    // the same addresses as in the first record.
    &&& invocation_physical(d.den(), st) && st.plan < d.plans@.len()
    &&& cells_stay(
        st,
        r.invocations[0],
        cells,
    )
    // The history has what the record's actions list, or an empty entry if the record did nothing
    // in the store.
    &&& s.history.records[j] == match s.recorded_actions[j] {
        Some(x) => <A::Driver as StoreDriver>::lists(x),
        None => untouched(),
    }
    &&& match (s.recorded_actions[j], A::tables(d, n, st.plan as int)) {
        // The actions are those of the batch, the batch is the run's, and the kernels are told so.
        (Some(x), Some(t)) => {
            &&& <A::Driver as RequestStore>::names(x, batch, keeps) && keeps == t.inbox.keeps
                && batch_ran(r.step_graph, st, s.edge, s.load, batch)
            &&& store_words_in_tables(
                st,
                t,
                A::copies(d, n, st.plan as int),
                s.units,
                batch.len(),
                <A::Driver as RequestStore>::words_of(x),
            )
            &&& request_starts_in_tables(st, t, A::copies(d, n, st.plan as int), batch)
        },
        // If the plan does not have the store, the record has the actions of an empty batch
        // (`RequestStore::no_actions`), or those that bring something back.
        (Some(x), None) => names_no_number(d, st.plan as int) && <A::Driver as RequestStore>::names(
            x,
            batch,
            keeps,
        ) && keeps == 0 && batch.len() == 0 || A::came(
            d,
            n,
            record_header(st),
            s.units,
            s.history.records[j],
        ),
        (None, t) => t is None && (names_no_number(d, st.plan as int) || A::came(
            d,
            n,
            record_header(st),
            s.units,
            s.history.records[j],
        )),
    }
}

/// **What the engine shows for any store, of the run `r` up to record `k`.** Later it may say more;
/// it will not say less.
#[verifier::opaque]
pub open spec fn store_facts_shown<A: StorePlaced + ?Sized>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    k: nat,
    s: StoreRun<<A::Driver as StoreDriver>::Actions>,
) -> bool {
    &&& k < r.invocations.len() && k < s.recorded_actions.len() && s.batches.len()
        == s.recorded_actions.len() && s.history.records.len() == s.recorded_actions.len()
    &&& A::fits(d, n, s.units)
    &&& all_found(s.history) && s.history.gone == ISet::<int>::empty() && s.history.overwrite_rule
        == <A::Driver as StoreDriver>::destroys()
    &&& forall|j: int| 0 <= j <= k ==> #[trigger] record_facts_shown::<A>(d, n, r, j, s)
}

} // verus!
