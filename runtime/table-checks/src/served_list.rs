//! **From a library's list of kinds to the stores that a session holds** ([`ServedList`]).
//!
//! The author of one kind of kept state says where its store's words stand in a plan, how the store
//! is opened, and that what the engine shows of it gives the kind's facts their source
//! (`store_served::StoreServed`). This module does the same for a list of kinds, in the list's
//! order, so that neither verified startup nor the session's proof names a kind.
//!
//! - [`tables_of`]: the tables of every store in one plan, which also say which stores the plan
//!   has. [`named_of`] adds the copies of them, for `open_stores`, which checks their places.
//! - [`opened_stores`]: the opened stores, with what each plan has of them.
//! - `each_store_shown`: what the engine shows of every store. With it, `lemma_all_given` gives
//!   every kind its part. `served_shown` says it without naming a kind, and
//!   `lemma_each_store_shown` ties the two.
//! - [`OwnKinds`]: which kinds of a library a session keeps itself, and which others the library
//!   lists.
use crate::frame_names::BatchedRequest;
use crate::staged_facts::record_open_stores::StoresNamed;
use crate::staged_facts::record_states::{CellBuffers, StoreCopies, StoreTables};
#[cfg(verus_keep_ghost)]
use crate::staged_facts::record_states::StoreCopy;
#[cfg(verus_keep_ghost)]
use crate::state_records::says_state;
#[cfg(verus_keep_ghost)]
use crate::store_driver::{
    lemma_opened, no_records, one_left, part_of, stands, units_per_request, untouched, StoreDriver,
    StoreDrivers,
};
use crate::store_driver::{StoreCons, StoresWithHistories, Kept, RequestStores};
use crate::store_served::{StorePlaced, StoreServed};
#[cfg(verus_keep_ghost)]
use crate::store_served::{left_by_number, plan_restores_value, unit_term, word_unit, StateCopySource};
#[cfg(verus_keep_ghost)]
use crate::{
    cell_join::{earlier_left, history_below, store_placed},
    state_records::state_store,
};
#[cfg(verus_keep_ghost)]
use crate::store_served::AskedBatch;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use crate::{
    served_shown::{lemma_first_store_shown, lemma_rest_shown, shown},
    store_served::{cell_read, store_facts_shown, StoreRun},
};
use crate::stores::SourcedList;
#[cfg(verus_keep_ghost)]
use crate::unit_restore::InvocationHeader;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::InvocationCellAccess;
use coral_runtime_session_tables::cells::CellHistory;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::StoreCell;
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::plugin::list::Cons;
use coral_plan_units::key_forms::KeyParts;
use coral_plan_ir::data::AssertData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::recurrent_state_copies::{state_by_params, copies_state_of};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_unit_kind::UnitFacts;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    restore_params::restore_params_are, restored_unit::by_number, std_stores::StdStores,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    page_copies::{by_param, CopyAt},
    kept_state_room::unit_bytes,
};
use coral_plan_dataflow::kept_values::KeptValues;
use coral_plan_dataflow::std_stores::{KeptPages, KeptPicks, KeptBufferParts};
use coral_plan_dataflow::stores::StoreList;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::stores::StoreSpec;
use coral_plan_dataflow::table_writer::TableWriter;
use coral_plan_dataflow::block_table::BlockTable;
use coral_plan_dataflow::with_writers::{WithTables, WithWriters};
use coral_spec::model::graph::{EdgeId, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, buffer_bytes};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, BufferId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

/// What the session asked its stores for one record.
pub ghost struct StoreRequest {
    /// Its batch, whole.
    pub requests: Seq<BatchedRequest>,
    /// For each store of the session, how many units each batched request writes there. `None`: the
    /// plan does not have the store.
    pub keeps: Seq<Option<u32>>,
}

/// **What the stores of a list did in a run**, record by record. `R`: what all of them were told of
/// one record.
pub ghost struct StoreListRun<R> {
    /// The history of each store.
    pub histories: Seq<CellHistory>,
    /// What each record did in them. `None`: nothing.
    pub recorded_actions: Seq<Option<R>>,
    /// What each record was asked with.
    pub asked: Seq<StoreRequest>,
    /// The first store of this list is store `at` of the session.
    pub at: nat,
    /// The step that put the weights in memory.
    pub load: StepId,
    /// The edge that links a request's steps.
    pub edge: EdgeId,
    /// How many units each store has.
    pub units: Seq<nat>,
}

/// The run as the first store sees it: its own history, what it was told, and its part of each
/// batch.
// verus-lint: allow(no-new-open-spec): the fields of one store, which the session's proof writes down
pub open spec fn first_store_run<A, T>(s: StoreListRun<StoreCons<A, T>>) -> StoreRun<A> {
    StoreRun {
        history: s.histories[0],
        recorded_actions: s.recorded_actions.map_values(
            |x: Option<StoreCons<A, T>>|
                if x is Some {
                    Some(x->0.first)
                } else {
                    None
                },
        ),
        batches: Seq::new(
            s.asked.len(),
            |j: int|
                AskedBatch {
                    requests: part_of(s.asked[j].requests, s.asked[j].keeps, s.at),
                    keeps: units_per_request(s.asked[j].keeps, s.at),
                },
        ),
        load: s.load,
        edge: s.edge,
        units: s.units[0],
    }
}

/// The run as the other stores see it.
// verus-lint: allow(no-new-open-spec): the fields without the first store's
pub open spec fn other_stores_run<A, T>(s: StoreListRun<StoreCons<A, T>>) -> StoreListRun<T> {
    let recorded_actions = s.recorded_actions.map_values(
        |x: Option<StoreCons<A, T>>|
            if x is Some {
                Some(x->0.rest)
            } else {
                None
            },
    );
    StoreListRun {
        histories: s.histories.drop_first(),
        recorded_actions,
        at: s.at + 1,
        units: s.units.drop_first(),
        asked: s.asked,
        load: s.load,
        edge: s.edge,
    }
}

/// **A list of kinds, each with a store of its own**: the stores, and where the plans have them.
pub trait PlacedList: SourcedList {
    /// The stores, in the list's order.
    type Own: RequestStores;

    /// Where the kernels of plan `plan` are told of each store's batched requests. `None`: the plan
    /// does not have the store.
    spec fn tables(d: DeploymentData, n: KeyParts, plan: int) -> Seq<Option<StoreTables>>;

    /// The copies of each store's tables, one for each GPU that has its cells. A store that the
    /// plan does not have has none.
    spec fn copies(d: DeploymentData, n: KeyParts, plan: int) -> Seq<Seq<StoreCopy>>;

    /// `rec` is what a record that brought something back into store `g` leaves there
    /// (`StorePlaced::came`). `units`: the units of each store.
    spec fn came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: Seq<nat>,
        g: int,
        rec: InvocationCellAccess,
    ) -> bool;

    /// It may be a record that left nothing, if the plan does not say by a number what is left in
    /// any of store `g`'s buffers (`StorePlaced::lemma_none_came`).
    proof fn lemma_none_came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: Seq<nat>,
        g: int,
    )
        requires
            0 <= g < Self::cells(d, n).len() && forall|i: int|
                0 <= i < Self::cells(d, n)[g].len() ==> !by_number(
                    d,
                    st.plan,
                    #[trigger] Self::cells(d, n)[g][i] as nat,
                ),
        ensures
            Self::came(d, n, st, units, g, untouched()),
    ;

    /// **It may be a record that brought one state back into store `g`**
    /// (`StorePlaced::lemma_one_came`).
    proof fn lemma_one_came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: Seq<nat>,
        g: int,
        k: CopyAt,
        b: (int, nat),
    )
        requires
            0 <= g < Self::cells(d, n).len() && restore_params_are(d, st.plan, k) && says_state(
                st,
                units[g],
                k,
                b,
            ),
            forall|i: int|
                0 <= i < Self::cells(d, n)[g].len() ==> by_number(
                    d,
                    st.plan,
                    #[trigger] Self::cells(d, n)[g][i] as nat,
                ),
            units.len() == Self::cells(d, n).len(),
        ensures
            Self::came(d, n, st, units, g, one_left(b.0, b.1)),
    ;

    /// The buffers of each store's cells.
    spec fn cells(d: DeploymentData, n: KeyParts) -> Seq<Seq<u64>>;

    /// Which store of the list keeps what fact `a` is about: the first whose kind knows the fact.
    /// If none does, the length of the list.
    spec fn store_about(a: AssertData) -> int;

    /// It is the number of a store of the list if some kind of the list knows the fact.
    proof fn lemma_store_of(d: DeploymentData, n: KeyParts, a: AssertData)
        ensures
            0 <= Self::store_about(a),
            Self::knows(a) ==> Self::store_about(a) < Self::cells(d, n).len(),
    ;

    /// `store_about`, computed.
    fn find_store_about(a: &AssertData, steps: &mut u64) -> (g: Option<usize>)
        ensures
            g matches Some(g) ==> g == Self::store_about(*a),
    ;

    /// Each of these buffers is one that some entry fact reads outside host memory
    /// (`StorePlaced::lemma_cells_read`).
    proof fn lemma_cells_read(d: DeploymentData, n: KeyParts)
        requires
            Self::all_kept(d, n),
        ensures
            forall|g: int, i: int|
                0 <= g < Self::cells(d, n).len() && 0 <= i < Self::cells(d, n)[g].len()
                    ==> cell_read(d, #[trigger] Self::cells(d, n)[g][i]),
    ;

    /// What a record brings back into store `g` is in the unit that its number says
    /// (`StorePlaced::lemma_back_left`).
    proof fn lemma_back_left(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: Seq<nat>,
        g: int,
        rec: InvocationCellAccess,
        xy: ((int, int), int),
    )
        requires
            Self::all_kept(d, n) && 0 <= g < Self::cells(d, n).len() && units.len() == Self::cells(
                d,
                n,
            ).len() && Self::came(d, n, st, units, g, rec),
            plan_restores_value(d, st.plan, xy.0, xy.1) && Self::store_about(
                d.plans@[xy.0.0].entry@[xy.0.1],
            ) == g,
        ensures
            left_by_number(st, d.plans@[st.plan].exit@[xy.1], units[g], rec),
            unit_term(d.plans@[st.plan].exit@[xy.1]).0 == word_unit(
                d.plans@[xy.0.0].entry@[xy.0.1],
            ),
    ;

    /// All bytes of a unit of store `g` lie in its buffer (`StorePlaced::lemma_unit_inside`).
    proof fn lemma_unit_inside(
        d: DeploymentData,
        n: KeyParts,
        units: Seq<nat>,
        g: int,
        x: (int, int),
        at: (int, Args),
        v: int,
    )
        requires
            Self::all_kept(d, n) && Self::fits(d, n, units) && 0 <= g < Self::cells(d, n).len()
                && units.len() == Self::cells(d, n).len(),
            0 <= x.0 < d.plans@.len() && 0 <= x.1 < d.plans@[x.0].entry@.len() && Self::store_about(
                d.plans@[x.0].entry@[x.1],
            ) == g && !by_param(d.plans@[x.0].entry@[x.1]),
            0 <= at.0 < d.plans@.len() && args_ok(d.den(), at.0 as nat, at.1) && 0 <= v < units[g],
        ensures
            ({
                let a = d.plans@[x.0].entry@[x.1];
                let b = BufferId(a->Stores_view.cells@[0].buffer.0 as nat);
                a is Stores && unit_bytes(at.1, b, word_unit(a), v).subset_of(
                    buffer_bytes(at.1, d.den().plans[at.0].frame, b),
                )
            }),
    ;

    /// The id of kind `g` of the list, for an operator to read. Empty past the end.
    fn kind_id(g: usize) -> &'static str;

    /// Every store lies in full in the plans' buffers, with `units` units each.
    spec fn fits(d: DeploymentData, n: KeyParts, units: Seq<nat>) -> bool;

    /// The histories before the first record.
    spec fn fresh() -> Seq<CellHistory>;

    /// No history has a record, and each destroys on a write what its store says is destroyed.
    proof fn lemma_fresh()
        ensures
            Self::fresh().len() == <Self::Own as StoreDrivers>::overwrite_rules().len(),
            forall|g: int|
                0 <= g < Self::fresh().len() ==> (#[trigger] Self::fresh()[g]).records.len() == 0
                    && Self::fresh()[g].overwrite_rule
                    == <Self::Own as StoreDrivers>::overwrite_rules()[g],
    ;

    /// Each list has one entry for each store.
    proof fn lemma_lens(d: DeploymentData, n: KeyParts, plan: int, units: Seq<nat>)
        ensures
            Self::tables(d, n, plan).len() == Self::fresh().len() == Self::cells(d, n).len()
                == Self::copies(d, n, plan).len(),
            Self::fits(d, n, units) ==> units.len() == Self::fresh().len(),
    ;

    /// `tables`, appended to `v`.
    fn append_store_tables(
        d: &DeploymentData,
        n: &KeyParts,
        plan: usize,
        v: &mut Vec<Option<StoreTables>>,
    )
        requires
            plan < d.plans@.len(),
        ensures
            final(v)@ == old(v)@ + Self::tables(*d, *n, plan as int),
    ;

    /// `copies`, appended to `v`.
    fn append_store_copies(d: &DeploymentData, n: &KeyParts, plan: usize, v: &mut StoreCopies)
        requires
            plan < d.plans@.len(),
        ensures
            final(v)@ == old(v)@ + Self::copies(*d, *n, plan as int),
    ;

    /// `cells`, appended to `v`.
    fn append_cell_buffers(d: &DeploymentData, n: &KeyParts, v: &mut CellBuffers)
        ensures
            final(v)@ == old(v)@ + Self::cells(*d, *n),
    ;

    /// **Opens the stores**, each with as many units as the plans' buffers have
    /// (`StorePlaced::open`), and none for a kind that no plan has. `None`: one of them could not
    /// be opened.
    fn open(d: &DeploymentData, n: &KeyParts) -> (r: Option<Self::Own>)
        requires
            Self::all_kept(*d, *n),
        ensures
            r matches Some(x) ==> {
                &&& Self::fits(*d, *n, x.units())
                &&& x.stand(Self::fresh()) && forall|m: u64| #[trigger] x.frontiers_at_most(m)
            },
    ;
}

/// **A list of kinds that a session can serve.**
pub trait ServedList: PlacedList {
    /// What the engine shows of each store, of the run `r` up to record `k`.
    spec fn each_store_shown(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreListRun<<Self::Own as StoreDrivers>::Actions>,
    ) -> bool;

    /// **What the engine shows without naming a kind** (`served_shown::shown`) **is what it shows
    /// of each.**
    proof fn lemma_each_store_shown(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreListRun<<Self::Own as StoreDrivers>::Actions>,
    )
        requires
            shown::<Self>(d, n, r, k, s),
        ensures
            Self::each_store_shown(d, n, r, k, s),
    ;

    /// **With what the engine shows, each kind has its part.** `stores::SourcedList` then gives
    /// every fact its source.
    proof fn lemma_all_given(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreListRun<<Self::Own as StoreDrivers>::Actions>,
    )
        requires
            Self::all_kept(d, n),
            Self::each_store_shown(d, n, r, k, s),
        ensures
            Self::all_given(d, n, r, k),
    ;

    /// **What the records before one that copies left of the state that it reads**
    /// (`StoreServed::lemma_left_before`), in the store that keeps it.
    proof fn lemma_state_source_left(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreListRun<<Self::Own as StoreDrivers>::Actions>,
        x: StateCopySource,
    ) -> (f: UnitFacts)
        requires
            Self::all_kept(d, n),
            Self::each_store_shown(d, n, r, k, s),
            s.histories.len() == Self::fresh().len() == s.units.len(),
            0 <= x.record <= k,
            Self::knows(d.plans@[x.at.0].entry@[x.at.1]) && state_by_params(
                d.plans@[x.at.0].entry@[x.at.1],
            ),
            copies_state_of(d, x.at, x.of, x.f, x.k),
        ensures
            copies_state_of(d, x.at, x.of, f, x.k),
            ({
                let g = Self::store_about(d.plans@[x.at.0].entry@[x.at.1]);
                &&& 0 <= g < s.histories.len() && earlier_left(
                    r,
                    history_below(s.histories[g], x.record),
                    state_store(f, s.units[g]),
                    x.record,
                )
                &&& store_placed(
                    state_store(f, s.units[g]),
                    r.invocations[x.record],
                    r.invocations[x.record].args,
                )
            }),
    ;
}

impl PlacedList for () {
    type Own = ();

    open spec fn tables(d: DeploymentData, n: KeyParts, plan: int) -> Seq<Option<StoreTables>> {
        Seq::empty()
    }

    open spec fn copies(d: DeploymentData, n: KeyParts, plan: int) -> Seq<Seq<StoreCopy>> {
        Seq::empty()
    }

    open spec fn cells(d: DeploymentData, n: KeyParts) -> Seq<Seq<u64>> {
        Seq::empty()
    }

    open spec fn came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: Seq<nat>,
        g: int,
        rec: InvocationCellAccess,
    ) -> bool {
        true
    }

    proof fn lemma_none_came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: Seq<nat>,
        g: int,
    ) {
    }

    proof fn lemma_one_came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: Seq<nat>,
        g: int,
        k: CopyAt,
        b: (int, nat),
    ) {
    }

    proof fn lemma_store_of(d: DeploymentData, n: KeyParts, a: AssertData) {
    }

    proof fn lemma_back_left(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: Seq<nat>,
        g: int,
        rec: InvocationCellAccess,
        xy: ((int, int), int),
    ) {
    }

    proof fn lemma_unit_inside(
        d: DeploymentData,
        n: KeyParts,
        units: Seq<nat>,
        g: int,
        x: (int, int),
        at: (int, Args),
        v: int,
    ) {
    }

    open spec fn store_about(a: AssertData) -> int {
        0
    }

    fn find_store_about(a: &AssertData, steps: &mut u64) -> (g: Option<usize>) {
        Some(0)
    }

    proof fn lemma_cells_read(d: DeploymentData, n: KeyParts) {
    }

    fn kind_id(g: usize) -> &'static str {
        ""
    }

    open spec fn fits(d: DeploymentData, n: KeyParts, units: Seq<nat>) -> bool {
        units.len() == 0
    }

    open spec fn fresh() -> Seq<CellHistory> {
        Seq::empty()
    }

    proof fn lemma_fresh() {
    }

    proof fn lemma_lens(d: DeploymentData, n: KeyParts, plan: int, units: Seq<nat>) {
    }

    fn append_store_tables(
        d: &DeploymentData,
        n: &KeyParts,
        plan: usize,
        v: &mut Vec<Option<StoreTables>>,
    ) {
        assert(v@ =~= v@ + Seq::<Option<StoreTables>>::empty());
    }

    fn append_store_copies(d: &DeploymentData, n: &KeyParts, plan: usize, v: &mut StoreCopies) {
        assert(v@ =~= v@ + Seq::<Seq<StoreCopy>>::empty());
    }

    fn append_cell_buffers(d: &DeploymentData, n: &KeyParts, v: &mut CellBuffers) {
        assert(v@ =~= v@ + Seq::<Seq<u64>>::empty());
    }

    fn open(d: &DeploymentData, n: &KeyParts) -> (r: Option<()>) {
        Some(())
    }
}

impl ServedList for () {
    open spec fn each_store_shown(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreListRun<()>,
    ) -> bool {
        true
    }

    proof fn lemma_each_store_shown(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreListRun<()>,
    ) {
    }

    proof fn lemma_all_given(d: DeploymentData, n: KeyParts, r: Run, k: nat, s: StoreListRun<()>) {
    }

    proof fn lemma_state_source_left(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreListRun<()>,
        x: StateCopySource,
    ) -> (f: UnitFacts) {
        x.f
    }
}

/// **The store of one kind, if some plan has it.** Otherwise the kind is not asked for a store. So
/// a kind that cannot open one may still be on the list of a library whose model does without it.
fn kept_open<A: StorePlaced>(d: &DeploymentData, n: &KeyParts) -> (r: Option<Kept<A::Driver>>)
    requires
        A::kept_by_plans(*d, *n),
    ensures
        r matches Some(x) ==> {
            &&& A::fits(*d, *n, x.units())
            &&& x.ready() && x.frontier() == 0 && forall|c: StoreCell|
                (#[trigger] (x.holds())(c)) is None
        },
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|i: int| 0 <= i < q ==> (#[trigger] A::tables(*d, *n, i)) is None,
        decreases d.plans@.len() - q,
    {
        if A::compute_store_tables(d, n, q).is_some() {
            return Some(Kept::Here(A::open(d, n)?));
        }
        q += 1;
    }
    proof {
        A::lemma_fits_nowhere(*d, *n);
    }
    Some(Kept::Nowhere { ended: 0 })
}

impl<A: StorePlaced, T: PlacedList> PlacedList for Cons<A, T> {
    type Own = StoreCons<Kept<A::Driver>, T::Own>;

    open spec fn tables(d: DeploymentData, n: KeyParts, plan: int) -> Seq<Option<StoreTables>> {
        seq![A::tables(d, n, plan)] + T::tables(d, n, plan)
    }

    open spec fn copies(d: DeploymentData, n: KeyParts, plan: int) -> Seq<Seq<StoreCopy>> {
        seq![A::copies(d, n, plan)] + T::copies(d, n, plan)
    }

    open spec fn cells(d: DeploymentData, n: KeyParts) -> Seq<Seq<u64>> {
        seq![A::cells(d, n)] + T::cells(d, n)
    }

    open spec fn came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: Seq<nat>,
        g: int,
        rec: InvocationCellAccess,
    ) -> bool {
        if g == 0 {
            A::came(d, n, st, units[0], rec)
        } else {
            T::came(d, n, st, units.drop_first(), g - 1, rec)
        }
    }

    proof fn lemma_none_came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: Seq<nat>,
        g: int,
    ) {
        let all = Self::cells(d, n);
        if g == 0 {
            assert(all[g] == A::cells(d, n));
            assert forall|i: int| 0 <= i < A::cells(d, n).len() implies !by_number(
                d,
                st.plan,
                #[trigger] A::cells(d, n)[i] as nat,
            ) by {
                assert(all[g][i] == A::cells(d, n)[i]);
            }
            A::lemma_none_came(d, n, st, units[0]);
        } else {
            assert(all[g] == T::cells(d, n)[g - 1]);
            assert forall|i: int| 0 <= i < T::cells(d, n)[g - 1].len() implies !by_number(
                d,
                st.plan,
                #[trigger] T::cells(d, n)[g - 1][i] as nat,
            ) by {
                assert(all[g][i] == T::cells(d, n)[g - 1][i]);
            }
            T::lemma_none_came(d, n, st, units.drop_first(), g - 1);
        }
    }

    proof fn lemma_one_came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: Seq<nat>,
        g: int,
        k: CopyAt,
        b: (int, nat),
    ) {
        let all = Self::cells(d, n);
        if g == 0 {
            assert forall|i: int| 0 <= i < A::cells(d, n).len() implies by_number(
                d,
                st.plan,
                #[trigger] A::cells(d, n)[i] as nat,
            ) by {
                assert(all[g][i] == A::cells(d, n)[i]);
            }
            A::lemma_one_came(d, n, st, units[0], k, b);
        } else {
            assert(all[g] == T::cells(d, n)[g - 1]);
            assert forall|i: int| 0 <= i < T::cells(d, n)[g - 1].len() implies by_number(
                d,
                st.plan,
                #[trigger] T::cells(d, n)[g - 1][i] as nat,
            ) by {
                assert(all[g][i] == T::cells(d, n)[g - 1][i]);
            }
            assert(units.drop_first()[g - 1] == units[g]);
            T::lemma_one_came(d, n, st, units.drop_first(), g - 1, k, b);
        }
    }

    proof fn lemma_back_left(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: Seq<nat>,
        g: int,
        rec: InvocationCellAccess,
        xy: ((int, int), int),
    ) {
        if A::is_about(d.plans@[xy.0.0].entry@[xy.0.1]) {
            A::lemma_back_left(d, n, st, units[0], rec, xy.0, xy.1);
        } else {
            T::lemma_store_of(d, n, d.plans@[xy.0.0].entry@[xy.0.1]);
            assert(units.drop_first()[g - 1] == units[g]);
            T::lemma_back_left(d, n, st, units.drop_first(), g - 1, rec, xy);
        }
    }

    proof fn lemma_unit_inside(
        d: DeploymentData,
        n: KeyParts,
        units: Seq<nat>,
        g: int,
        x: (int, int),
        at: (int, Args),
        v: int,
    ) {
        if A::is_about(d.plans@[x.0].entry@[x.1]) {
            A::lemma_unit_inside(d, n, units[0], x, at, v);
        } else {
            T::lemma_store_of(d, n, d.plans@[x.0].entry@[x.1]);
            assert(units.drop_first()[g - 1] == units[g]);
            T::lemma_unit_inside(d, n, units.drop_first(), g - 1, x, at, v);
        }
    }

    proof fn lemma_store_of(d: DeploymentData, n: KeyParts, a: AssertData) {
        T::lemma_store_of(d, n, a);
    }

    open spec fn store_about(a: AssertData) -> int {
        if A::is_about(a) {
            0
        } else {
            1 + T::store_about(a)
        }
    }

    fn find_store_about(a: &AssertData, steps: &mut u64) -> (g: Option<usize>) {
        if A::check_is_about(a, steps) {
            Some(0)
        } else {
            T::find_store_about(a, steps)?.checked_add(1)
        }
    }

    proof fn lemma_cells_read(d: DeploymentData, n: KeyParts) {
        A::lemma_cells_read(d, n);
        T::lemma_cells_read(d, n);
        let all = Self::cells(d, n);
        assert forall|g: int, i: int| 0 <= g < all.len() && 0 <= i < all[g].len() implies cell_read(
            d,
            #[trigger] all[g][i],
        ) by {
            if g == 0 {
                assert(all[g] == A::cells(d, n));
                assert(cell_read(d, A::cells(d, n)[i]));
            } else {
                assert(all[g] == T::cells(d, n)[g - 1]);
                assert(cell_read(d, T::cells(d, n)[g - 1][i]));
            }
        }
    }

    fn kind_id(g: usize) -> &'static str {
        if g == 0 {
            A::id_exec()
        } else {
            T::kind_id(g - 1)
        }
    }

    open spec fn fits(d: DeploymentData, n: KeyParts, units: Seq<nat>) -> bool {
        units.len() > 0 && A::fits(d, n, units[0]) && T::fits(d, n, units.drop_first())
    }

    open spec fn fresh() -> Seq<CellHistory> {
        seq![no_records(<A::Driver as StoreDriver>::destroys())] + T::fresh()
    }

    proof fn lemma_fresh() {
        T::lemma_fresh();
        let all = Self::fresh();
        assert forall|g: int| 0 <= g < all.len() implies (#[trigger] all[g]).records.len() == 0
            && all[g].overwrite_rule == <Self::Own as StoreDrivers>::overwrite_rules()[g] by {
            if g > 0 {
                assert(all[g] == T::fresh()[g - 1]);
                assert(<Self::Own as StoreDrivers>::overwrite_rules()[g]
                    == <T::Own as StoreDrivers>::overwrite_rules()[g - 1]);
            }
        }
    }

    proof fn lemma_lens(d: DeploymentData, n: KeyParts, plan: int, units: Seq<nat>) {
        T::lemma_lens(d, n, plan, units.drop_first());
    }

    fn append_store_tables(
        d: &DeploymentData,
        n: &KeyParts,
        plan: usize,
        v: &mut Vec<Option<StoreTables>>,
    ) {
        v.push(A::compute_store_tables(d, n, plan));
        T::append_store_tables(d, n, plan, v);
        assert(v@ =~= old(v)@ + Self::tables(*d, *n, plan as int));
    }

    fn append_store_copies(d: &DeploymentData, n: &KeyParts, plan: usize, v: &mut StoreCopies) {
        v.append_row(A::compute_store_copies(d, n, plan));
        T::append_store_copies(d, n, plan, v);
        assert(v@ =~= old(v)@ + Self::copies(*d, *n, plan as int));
    }

    fn append_cell_buffers(d: &DeploymentData, n: &KeyParts, v: &mut CellBuffers) {
        v.append_row(A::compute_cell_buffers(d, n));
        T::append_cell_buffers(d, n, v);
        assert(v@ =~= old(v)@ + Self::cells(*d, *n));
    }

    fn open(d: &DeploymentData, n: &KeyParts) -> (r: Option<Self::Own>) {
        let first = kept_open::<A>(d, n)?;
        let rest = T::open(d, n)?;
        let own = StoreCons { first, rest };
        proof {
            assert(own.units().drop_first() =~= rest.units());
            lemma_opened(own.first);
            assert(Self::fresh().drop_first() =~= T::fresh());
            assert(stands(own.first, Self::fresh()[0]));
        }
        Some(own)
    }
}

impl<A: StoreServed, T: ServedList> ServedList for Cons<A, T> {
    open spec fn each_store_shown(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreListRun<<Self::Own as StoreDrivers>::Actions>,
    ) -> bool {
        store_facts_shown::<A>(d, n, r, k, first_store_run(s)) && T::each_store_shown(
            d,
            n,
            r,
            k,
            other_stores_run(s),
        )
    }

    proof fn lemma_each_store_shown(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreListRun<<Self::Own as StoreDrivers>::Actions>,
    ) {
        lemma_first_store_shown::<A, T>(d, n, r, k, s);
        lemma_rest_shown::<A, T>(d, n, r, k, s);
        T::lemma_each_store_shown(d, n, r, k, other_stores_run(s));
    }

    proof fn lemma_all_given(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreListRun<<Self::Own as StoreDrivers>::Actions>,
    ) {
        A::lemma_given(d, n, r, k, first_store_run(s));
        T::lemma_all_given(d, n, r, k, other_stores_run(s));
    }

    proof fn lemma_state_source_left(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreListRun<<Self::Own as StoreDrivers>::Actions>,
        x: StateCopySource,
    ) -> (f: UnitFacts) {
        let a = d.plans@[x.at.0].entry@[x.at.1];
        if A::is_about(a) {
            A::lemma_left_before(d, n, r, k, first_store_run(s), x)
        } else {
            let t = other_stores_run(s);
            let f = T::lemma_state_source_left(d, n, r, k, t, x);
            let g = T::store_about(a);
            assert(t.histories[g] == s.histories[g + 1] && t.units[g] == s.units[g + 1]);
            f
        }
    }
}

/// **The kinds of a library that the session does not keep itself.** It keeps pages, buffer parts
/// and kept outputs in tables of its own; whatever a library lists after these three has a store
/// here.
///
/// It keeps the auxiliary inputs of requests (`KeptValues`) too, where a library lists them fourth:
/// which step's value each unit holds is read off its records, as for the kept outputs, and a unit
/// goes to another value by a record that every other store of the library knows as an empty one.
/// So that kind has no store here, and listed at another place it is refused as a kind without one.
///
/// A kind that the plan verifier knows, but that has no store, is no kind of a library that a
/// session serves. The first of these two compiles, the second does not:
///
/// ```
/// use coral_runtime_table_checks::{served_list::OwnKinds, store_served::StoreServed};
/// use coral_graph_ir::list;
/// use coral_plan_dataflow::std_stores::{KeptPages, KeptPicks, KeptBufferParts};
/// fn session<S: OwnKinds>() {}
/// fn library<K: StoreServed>() {
///     session::<list![KeptPages, KeptBufferParts, KeptPicks, K]>();
///     session::<list![KeptPages, KeptBufferParts, KeptPicks, coral_plan_dataflow::kept_values::KeptValues, K]>()
/// }
/// ```
///
/// ```compile_fail,E0277
/// use coral_runtime_table_checks::served_list::OwnKinds;
/// use coral_graph_ir::list;
/// use coral_plan_dataflow::{std_stores::{KeptPages, KeptPicks, KeptBufferParts}, stores::StoreSpec};
/// fn session<S: OwnKinds>() {}
/// fn library<K: StoreSpec>() {
///     session::<list![KeptPages, KeptBufferParts, KeptPicks, K]>()
/// }
/// ```
///
/// Nor does this, where the values stand after a kind with a store:
///
/// ```compile_fail,E0277
/// use coral_runtime_table_checks::{served_list::OwnKinds, store_served::StoreServed};
/// use coral_graph_ir::list;
/// use coral_plan_dataflow::{kept_values::KeptValues, std_stores::{KeptPages, KeptPicks, KeptBufferParts}};
/// fn session<S: OwnKinds>() {}
/// fn library<K: StoreServed>() {
///     session::<list![KeptPages, KeptBufferParts, KeptPicks, K, KeptValues]>()
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "a session does not know which of the kinds in `{Self}` it keeps itself",
    note = "list KeptPages, KeptBufferParts and KeptPicks first, in this order (`StdStores`), then KeptValues if requests bring values, and every kind of your own behind them; each of those needs an `impl StorePlaced` and an `impl StoreServed`"
)]
pub trait OwnKinds: StoreList {
    /// The kinds after those that the session keeps itself.
    type Kinds: ServedList;

    /// What the whole list says is what the session's own kinds and the others say.
    proof fn lemma_split(d: DeploymentData, n: KeyParts, a: AssertData)
        ensures
            Self::knows(a) ==> StdStores::knows(a) || KeptValues::is_about(a) || Self::Kinds::knows(
                a,
            ),
            Self::all_kept(d, n) ==> Self::Kinds::all_kept(d, n),
            Self::all_kept(d, n) && Self::knows(a) && !StdStores::knows(a) && !Self::Kinds::knows(a)
                ==> KeptValues::kept_by_plans(d, n),
    ;
}

impl OwnKinds for () {
    type Kinds = ();

    proof fn lemma_split(d: DeploymentData, n: KeyParts, a: AssertData) {
    }
}

impl<T: ServedList> OwnKinds for Cons<KeptPages, Cons<KeptBufferParts, Cons<KeptPicks, T>>> {
    type Kinds = T;

    proof fn lemma_split(d: DeploymentData, n: KeyParts, a: AssertData) {
    }
}

/// The same with the auxiliary inputs of requests.
impl<T: ServedList> OwnKinds for Cons<
    KeptPages,
    Cons<KeptBufferParts, Cons<KeptPicks, Cons<KeptValues, T>>>,
> {
    type Kinds = T;

    proof fn lemma_split(d: DeploymentData, n: KeyParts, a: AssertData) {
    }
}

/// Writers beside the list add no kind.
impl<S: OwnKinds, W: TableWriter> OwnKinds for WithWriters<S, W> {
    type Kinds = S::Kinds;

    proof fn lemma_split(d: DeploymentData, n: KeyParts, a: AssertData) {
        S::lemma_split(d, n, a);
    }
}

/// A plugin's table beside the list adds no kind.
impl<S: OwnKinds, T: BlockTable> OwnKinds for WithTables<S, T> {
    type Kinds = S::Kinds;

    proof fn lemma_split(d: DeploymentData, n: KeyParts, a: AssertData) {
        S::lemma_split(d, n, a);
    }
}

// ---------------------------------------------------------------- Verified startup
/// The number of units that each batched request writes in a store, by the plan's tables for it.
/// `None`: the plan does not have the store.
// verus-lint: allow(no-new-open-spec): one field of a table
pub open spec fn units_per_request_in_tables(t: Option<StoreTables>) -> Option<u32> {
    match t {
        Some(t) => Some(t.inbox.keeps),
        None => None,
    }
}

/// The same for every store.
// verus-lint: allow(no-new-open-spec): one word for each entry
pub open spec fn units_per_request_by_store(tables: Seq<Option<StoreTables>>) -> Seq<Option<u32>> {
    tables.map_values(|t: Option<StoreTables>| units_per_request_in_tables(t))
}

/// **The tables of every store in plan `plan`**, one entry a store.
pub fn tables_of<S: ServedList>(d: &DeploymentData, n: &KeyParts, plan: usize) -> (r: Vec<
    Option<StoreTables>,
>)
    requires
        plan < d.plans@.len(),
    ensures
        r@ == S::tables(*d, *n, plan as int),
{
    let mut v = Vec::new();
    S::append_store_tables(d, n, plan, &mut v);
    assert(v@ =~= S::tables(*d, *n, plan as int));
    v
}

/// The buffers of every store's cells, one list for each store. They are the same for every plan.
pub fn cells_of_stores<S: ServedList>(d: &DeploymentData, n: &KeyParts) -> (r: CellBuffers)
    ensures
        r@ == S::cells(*d, *n),
{
    let mut v = Ragged::new();
    S::append_cell_buffers(d, n, &mut v);
    assert(v@ =~= S::cells(*d, *n));
    v
}

/// **What the kinds say of plan `plan`**, for `open_stores` to check. `cells`: `cells_of_stores`.
pub fn named_of<'a, S: ServedList>(
    d: &DeploymentData,
    n: &KeyParts,
    plan: usize,
    cells: &'a CellBuffers,
) -> (r: StoresNamed<'a>)
    requires
        plan < d.plans@.len(),
        cells@ == S::cells(*d, *n),
    ensures
        r.tables@ == S::tables(*d, *n, plan as int) && r.copies@ == S::copies(*d, *n, plan as int)
            && r.cells@ == cells@,
{
    let mut copies = Ragged::new();
    S::append_store_copies(d, n, plan, &mut copies);
    assert(copies@ =~= S::copies(*d, *n, plan as int));
    StoresNamed { tables: tables_of::<S>(d, n, plan), copies, cells }
}

/// `units_per_request_by_store`, computed.
fn read_units_per_request(tables: &[Option<StoreTables>]) -> (r: Vec<Option<u32>>)
    ensures
        r@ == units_per_request_by_store(tables@),
{
    let mut keeps: Vec<Option<u32>> = Vec::with_capacity(tables.len());
    let mut g: usize = 0;
    while g < tables.len()
        invariant
            g <= tables@.len() && keeps@.len() == g,
            forall|i: int|
                0 <= i < g ==> #[trigger] keeps@[i] == units_per_request_in_tables(tables@[i]),
        decreases tables@.len() - g,
    {
        if let Some(t) = &tables[g] {
            keeps.push(Some(t.inbox.keeps));
        } else {
            keeps.push(None);
        }
        g += 1;
    }
    assert(keeps@ =~= units_per_request_by_store(tables@));
    keeps
}

/// **The stores of a session at its startup**, each empty, before the first record. They know which
/// of them each plan has. `None`: see [`PlacedList::open`].
pub fn opened_stores<S: ServedList>(d: &DeploymentData, n: &KeyParts) -> (r: Option<
    StoresWithHistories<S::Own>,
>)
    requires
        S::all_kept(*d, *n),
    ensures
        r matches Some(s) ==> {
            &&& s.right() && s.recorded_actions().len() == 0 && s.records() == S::fresh() && forall|
                m: u64,
            | #[trigger]
                s.drivers().frontiers_at_most(m)
            &&& S::fits(*d, *n, s.drivers().units())
            &&& s.plans()@.len() == d.plans@.len() && forall|q: int|
                0 <= q < d.plans@.len() ==> #[trigger] s.keeps(q) == units_per_request_by_store(
                    S::tables(*d, *n, q),
                )
        },
{
    let drivers = S::open(d, n)?;
    let mut keeps: Ragged<Option<u32>> = Ragged::new();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && keeps@.len() == q,
            forall|i: int|
                0 <= i < q ==> #[trigger] keeps@[i] == units_per_request_by_store(
                    S::tables(*d, *n, i),
                ),
        decreases d.plans@.len() - q,
    {
        keeps.append_row(read_units_per_request(tables_of::<S>(d, n, q).as_slice()));
        q += 1;
    }
    proof {
        S::lemma_fresh();
    }
    let ghost none = S::fresh();
    Some(StoresWithHistories::new(drivers, keeps, Ghost(none)))
}

} // verus!
