//! **A session can serve recurrent states** (`KeptStates`, the kind of coral-plan-dataflow): its
//! store is [`StateStore`], its places are the words of the plans, and from what the engine shows
//! of the store each entry fact about a state has its source (`StoreServed::lemma_given`, by
//! `state_records::lemma_state_sourced`).
#[cfg(verus_keep_ghost)]
use crate::frame_names::{
    frame_names, kept_names, lemma_back_name, lemma_kept_names, lemma_position_names_step,
    lemma_value_names, first_token_index, value_names, BatchedRequest,
};
#[cfg(verus_keep_ghost)]
use crate::staged_facts::record_states::SpecUnitWords;
use crate::staged_facts::record_open::param_hi;
use crate::staged_facts::record_states::{StoreTableSet, StoreCopy, StoreTables};
#[cfg(verus_keep_ghost)]
use crate::state_records::{
    lemma_state_back_left, lemma_state_earlier, lemma_state_inside, lemma_state_sourced,
    names_request_steps, leaves_no_state, says_batch, state_store, state_record_facts, step_before,
    step_named, state_copies, store_copy, store_tables, StateRun,
};
#[cfg(verus_keep_ghost)]
use crate::store_driver::{
    lemma_states_say, own_cell, untouched, RequestStore, StateStoreActions, StoreDriver,
};
use crate::store_driver::StateStore;
#[cfg(verus_keep_ghost)]
use crate::unit_restore::record_header;
#[cfg(verus_keep_ghost)]
use crate::unit_restore::InvocationHeader;
use crate::store_served::{StorePlaced, StoreServed};
#[cfg(verus_keep_ghost)]
use crate::store_served::StateCopySource;
#[cfg(verus_keep_ghost)]
use crate::served_shown::cells_stay;
#[cfg(verus_keep_ghost)]
use crate::store_served::{
    batch_ran, cell_read, fact_cell, names_no_number, record_facts_shown, store_facts_shown,
    StoreRun,
};
#[cfg(verus_keep_ghost)]
use crate::stores::{entry_fact, entry_there};
use crate::stores::StoreSourced;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::stores::StoreSpec;
#[cfg(verus_keep_ghost)]
use crate::cell_join::{earlier_left, history_below, store_placed};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells::PlanStore;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::{lemma_one_run, InvocationCellAccess};
use coral_plan_ir::data::*;
use coral_plan_units::key_forms::KeyParts;
use coral_plan_units::paged_read::TableAt;
use coral_plan_dataflow::kept_state::StateWords;
#[cfg(verus_keep_ghost)]
use crate::state_records::{
    entry_state, lemma_none_restored, lemma_one_restored, lies_in, says_state, state_restored_by,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::page_copies::CopyAt;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::restore_params::restore_params_are;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::restored_unit::by_number;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    kept_state::{by_copy, reads_by_tables, state_kept},
    recurrent_state_copies::{lemma_device_state_numbers, state_by_params, copies_state_of},
    kept_state_room::{lemma_no_room_needed, recurrent_state_places_for, units_fit},
    kept_states::{
        about_state, copies_of_plan, plan_copies, plan_words, states_kept, words_of_plan,
    },
    kept_unit::unit_cell,
    kept_whole::off_host,
    kept_unit_kind::{unit_kept, UnitFacts},
};
use coral_plan_dataflow::{
    kept_state_room::states_units,
    kept_states::{
        about_state_x, compute_words_by_copy, copies_of_plan_x, words_of_plan_x, KeptStates,
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Where the states lie
/// The buffers of the states that the first `n` facts of `es` read.
// verus-lint: allow(no-new-open-spec): a list built fact by fact, which its lemmas unfold
pub open spec fn cells_of(es: Seq<AssertData>, n: nat) -> Seq<u64>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else if about_state(es[n - 1], false) {
        cells_of(es, (n - 1) as nat).push(es[n - 1]->Stores_view.cells@[0].buffer.0)
    } else {
        cells_of(es, (n - 1) as nat)
    }
}

/// The buffers of the states that the first `n` plans read.
// verus-lint: allow(no-new-open-spec): the same, plan by plan
pub open spec fn cells_read(d: DeploymentData, n: nat) -> Seq<u64>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        let es = d.plans@[n - 1].entry@;
        cells_read(d, (n - 1) as nat) + cells_of(es, es.len())
    }
}

/// The buffer of the state that fact `x` reads is on the list of its plan.
proof fn lemma_cell_of(es: Seq<AssertData>, n: nat, x: int)
    requires
        0 <= x < n <= es.len() && about_state(es[x], false),
    ensures
        cells_of(es, n).contains(es[x]->Stores_view.cells@[0].buffer.0),
    decreases n,
{
    let (b, was) = (es[x]->Stores_view.cells@[0].buffer.0, cells_of(es, (n - 1) as nat));
    if x < n - 1 {
        lemma_cell_of(es, (n - 1) as nat, x);
        let i = choose|i: int| 0 <= i < was.len() && was[i] == b;
        assert(cells_of(es, n)[i] == b);
    } else {
        assert(cells_of(es, n)[was.len() as int] == b);
    }
}

/// The buffer of the state that fact `x` of plan `q` reads is on the list of all plans.
proof fn lemma_cell_read(d: DeploymentData, n: nat, q: int, x: int)
    requires
        0 <= q < n <= d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && about_state(
            d.plans@[q].entry@[x],
            false,
        ),
    ensures
        cells_read(d, n).contains(d.plans@[q].entry@[x]->Stores_view.cells@[0].buffer.0),
    decreases n,
{
    let (b, was, es) = (
        d.plans@[q].entry@[x]->Stores_view.cells@[0].buffer.0,
        cells_read(d, (n - 1) as nat),
        d.plans@[n - 1].entry@,
    );
    let own = cells_of(es, es.len());
    if q < n - 1 {
        lemma_cell_read(d, (n - 1) as nat, q, x);
        let i = choose|i: int| 0 <= i < was.len() && was[i] == b;
        assert(cells_read(d, n)[i] == b);
    } else {
        lemma_cell_of(es, es.len(), x);
        let i = choose|i: int| 0 <= i < own.len() && own[i] == b;
        assert(cells_read(d, n)[was.len() + i] == b);
    }
}

/// Each buffer on the list is that of a state that some entry fact reads.
proof fn lemma_of_state(es: Seq<AssertData>, n: nat, i: int) -> (x: int)
    requires
        n <= es.len() && 0 <= i < cells_of(es, n).len(),
    ensures
        0 <= x < n && about_state(es[x], false) && es[x]->Stores_view.cells@[0].buffer.0
            == cells_of(es, n)[i],
    decreases n,
{
    let was = cells_of(es, (n - 1) as nat);
    if i < was.len() {
        assert(cells_of(es, n)[i] == was[i]);
        lemma_of_state(es, (n - 1) as nat, i)
    } else {
        n - 1
    }
}

proof fn lemma_read_by(d: DeploymentData, n: nat, i: int) -> (at: (int, int))
    requires
        n <= d.plans@.len() && 0 <= i < cells_read(d, n).len(),
    ensures
        0 <= at.0 < n && 0 <= at.1 < d.plans@[at.0].entry@.len() && about_state(
            d.plans@[at.0].entry@[at.1],
            false,
        ),
        d.plans@[at.0].entry@[at.1]->Stores_view.cells@[0].buffer.0 == cells_read(d, n)[i],
    decreases n,
{
    let (was, es) = (cells_read(d, (n - 1) as nat), d.plans@[n - 1].entry@);
    if i < was.len() {
        assert(cells_read(d, n)[i] == was[i]);
        lemma_read_by(d, (n - 1) as nat, i)
    } else {
        assert(cells_read(d, n)[i] == cells_of(es, es.len())[i - was.len()]);
        (n - 1, lemma_of_state(es, es.len(), i - was.len()))
    }
}

/// **Each buffer of the states is read by an entry fact of some plan, and is not in the host's
/// memory**: it is the buffer of cell 0 of fact `at.1` of plan `at.0`. So it has the same address
/// in all records.
pub proof fn lemma_state_cell(d: DeploymentData, i: int) -> (at: (int, int))
    requires
        states_kept(d) && 0 <= i < cells_read(d, d.plans@.len()).len(),
    ensures
        0 <= at.0 < d.plans@.len() && 0 <= at.1 < d.plans@[at.0].entry@.len() && off_host(
            d,
            at.0,
            d.plans@[at.0].entry@[at.1],
        ),
        d.plans@[at.0].entry@[at.1] matches AssertData::Stores { view, .. } && view.cells@.len() > 0
            && view.cells@[0].buffer.0 == cells_read(d, d.plans@.len())[i],
{
    let at = lemma_read_by(d, d.plans@.len(), i);
    reveal(states_kept);
    reveal(about_state);
    at
}

// ---------------------------------------------------------------- The kind
impl StoreSourced for KeptStates {
    /// Each entry fact by which a step reads a state, up to record `k`, has its source.
    closed spec fn given(d: DeploymentData, n: KeyParts, r: Run, k: nat) -> bool {
        forall|at: (int, int)|
            entry_there(d, r, k, at) && about_state(#[trigger] entry_fact(d, r, at), false)
                ==> entry_sourced(d.den(), r, at.0, at.1)
    }

    proof fn lemma_sourced(d: DeploymentData, n: KeyParts, r: Run, k: nat, at: (int, int)) {
        reveal(state_by_params);
        assert(about_state(entry_fact(d, r, at), false));
    }
}

/// `store_tables`, computed.
fn build_store_tables(t: &StateWords) -> (r: StoreTables)
    ensures
        r == store_tables(*t),
{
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

/// How many units are set aside for a record of one plan: none, where the plan leaves one state a
/// request, which is written over the old one. Else one for each of its `requests`, or for each of
/// its token rows, `tokens`, if these are fewer.
fn units_beside(requests: u32, keeps: u32, tokens: Option<u32>) -> u32 {
    if keeps <= 1 {
        return 0;
    }
    match tokens {
        Some(all) if all < requests => all,
        _ => requests,
    }
}

/// **How many units are set aside for the steps of the next record that may not count**: one for
/// each request of the largest plan that leaves a state after each step (`units_beside`). So a
/// record without draft tokens always finds its units. For draft tokens the scheduler asks for more
/// of them first, and kept states give theirs (`StateEviction::ForProposed`): a record that finds
/// too few is refused, nothing has changed, and it goes again without its draft tokens. A plan with
/// states on the way takes none that it has to have: a row that finds no unit for one leaves none.
/// If units were set aside for them, that many fewer states could stay. `rows`: the parameter that
/// counts a plan's token rows.
fn spare_units(d: &DeploymentData, requests: u64) -> usize {
    let mut most: u32 = 0;
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len(),
        decreases d.plans@.len() - p,
    {
        if let Some(t) = words_of_plan_x(d, p) {
            let taken = units_beside(
                t.rows,
                if t.cut.is_some() {
                    1
                } else {
                    t.keeps
                },
                param_hi(d, p, requests),
            );
            if taken > most {
                most = taken;
            }
        }
        p += 1;
    }
    most as usize
}

/// `store_copy`, computed.
fn build_store_copy(t: &StateWords) -> (r: StoreCopy)
    ensures
        r == store_copy(*t),
{
    #[allow(clippy::manual_map, reason = "Verus reads a plain match")]
    let cut = match t.cut {
        Some(s) => Some((TableAt { buf: t.copy.1.buf, at: s.0.at }, s.1)),
        None => None,
    };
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
            cut,
        },
        upload: t.upload,
    }
}

/// `cells_of`, computed. The buffers go after those that `v` has.
fn append_cells_of(es: &[AssertData], v: &mut Vec<u64>)
    ensures
        final(v)@ == old(v)@ + cells_of(es@, es@.len()),
{
    let mut i: usize = 0;
    assert(v@ =~= old(v)@ + cells_of(es@, 0));
    while i < es.len()
        invariant
            i <= es@.len() && v@ == old(v)@ + cells_of(es@, i as nat),
        decreases es@.len() - i,
    {
        let mine = about_state_x(&es[i], false);
        proof {
            reveal(about_state);
        }
        if mine {
            if let AssertData::Stores { view, .. } = &es[i] {
                v.push(view.cells[0].buffer.0);
            }
        }
        assert(v@ =~= old(v)@ + cells_of(es@, (i + 1) as nat));
        i += 1;
    }
}

impl StorePlaced for KeptStates {
    type Driver = StateStore;

    open spec fn cells(d: DeploymentData, n: KeyParts) -> Seq<u64> {
        cells_read(d, d.plans@.len())
    }

    open spec fn tables(d: DeploymentData, n: KeyParts, plan: int) -> Option<StoreTables> {
        match words_of_plan(d, plan) {
            Some(t) => Some(store_tables(t)),
            None => None,
        }
    }

    /// One copy on each GPU that has states: the buffers that the plan's exit facts name, each with
    /// its own upload. The plan verifier compares each state with one of them (`plan_by_tables`).
    open spec fn copies(d: DeploymentData, n: KeyParts, plan: int) -> Seq<StoreCopy> {
        match words_of_plan(d, plan) {
            Some(t) => state_copies(t, copies_of_plan(d, plan)),
            None => Seq::empty(),
        }
    }

    open spec fn fits(d: DeploymentData, n: KeyParts, units: nat) -> bool {
        recurrent_state_places_for(d, units)
    }

    open spec fn came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: nat,
        rec: InvocationCellAccess,
    ) -> bool {
        state_restored_by(d, st, units, rec)
    }

    proof fn lemma_none_came(d: DeploymentData, n: KeyParts, st: InvocationHeader, units: nat) {
        let cells = Self::cells(d, n);
        lemma_one_run(ISet::empty(), ISet::empty());
        assert(leaves_no_state(untouched())) by {
            reveal(leaves_no_state);
        }
        assert forall|x: (int, int), b: nat| #[trigger]
            entry_state(d, x) && #[trigger] lies_in(
                d.plans@[x.0].entry@[x.1],
                b,
            ) implies !by_number(d, st.plan, b) by {
            lemma_cell_read(d, d.plans@.len(), x.0, x.1);
            let i = choose|i: int|
                0 <= i < cells.len() && cells[i]
                    == d.plans@[x.0].entry@[x.1]->Stores_view.cells@[0].buffer.0;
            assert(!by_number(d, st.plan, cells[i] as nat));
        }
        lemma_none_restored(d, st, units, untouched());
    }

    proof fn lemma_one_came(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: nat,
        k: CopyAt,
        b: (int, nat),
    ) {
        let cells = Self::cells(d, n);
        assert forall|x: (int, int), c: nat| #[trigger]
            entry_state(d, x) && #[trigger] lies_in(d.plans@[x.0].entry@[x.1], c) implies by_number(
            d,
            st.plan,
            c,
        ) by {
            lemma_cell_read(d, d.plans@.len(), x.0, x.1);
            let i = choose|i: int|
                0 <= i < cells.len() && cells[i]
                    == d.plans@[x.0].entry@[x.1]->Stores_view.cells@[0].buffer.0;
            assert(by_number(d, st.plan, cells[i] as nat));
        }
        lemma_one_restored(d, st, units, k, b);
    }

    proof fn lemma_back_left(
        d: DeploymentData,
        n: KeyParts,
        st: InvocationHeader,
        units: nat,
        rec: InvocationCellAccess,
        x: (int, int),
        y: int,
    ) {
        lemma_state_back_left(d, st, units, rec, x, y);
    }

    proof fn lemma_unit_inside(
        d: DeploymentData,
        n: KeyParts,
        units: nat,
        x: (int, int),
        at: (int, Args),
        v: int,
    ) {
        lemma_state_inside(d, units, x, at, v);
    }

    proof fn lemma_fits_nowhere(d: DeploymentData, n: KeyParts) {
        assert forall|p: int| 0 <= p < d.plans@.len() implies (#[trigger] words_of_plan(
            d,
            p,
        )) is None by {
            assert(Self::tables(d, n, p) is None);
        }
        lemma_no_room_needed(d);
    }

    fn compute_store_tables(d: &DeploymentData, n: &KeyParts, plan: usize) -> (r: Option<
        StoreTables,
    >) {
        #[allow(clippy::manual_map, reason = "a proof reads a match; a closure would need its own specification")]
        match words_of_plan_x(d, plan) {
            Some(t) => Some(build_store_tables(&t)),
            None => None,
        }
    }

    fn compute_store_copies(d: &DeploymentData, n: &KeyParts, plan: usize) -> (r: Vec<StoreCopy>) {
        let mut v: Vec<StoreCopy> = Vec::new();
        let t = match words_of_plan_x(d, plan) {
            Some(t) => t,
            None => return v,
        };
        let l = copies_of_plan_x(d, plan);
        while v.len() < l.len()
            invariant
                v@.len() <= l@.len(),
                forall|c: int|
                    0 <= c < v@.len() ==> #[trigger] v@[c] == store_copy(by_copy(t, l@[c])),
            decreases l@.len() - v@.len(),
        {
            let c = build_store_copy(&compute_words_by_copy(&t, &l[v.len()]));
            v.push(c);
        }
        assert(v@ =~= Self::copies(*d, *n, plan as int));
        v
    }

    fn compute_cell_buffers(d: &DeploymentData, n: &KeyParts) -> (r: Vec<u64>) {
        let mut v = Vec::new();
        let mut q: usize = 0;
        while q < d.plans.len()
            invariant
                q <= d.plans@.len() && v@ == cells_read(*d, q as nat),
            decreases d.plans@.len() - q,
        {
            append_cells_of(d.plans[q].entry.as_slice(), &mut v);
            q += 1;
        }
        v
    }

    fn open(d: &DeploymentData, n: &KeyParts) -> (r: Option<StateStore>) {
        #[allow(clippy::manual_map, reason = "a proof reads a match; a closure would need its own specification")]
        match states_units(d) {
            Some(units) => Some(StateStore::new(units, spare_units(d, n.token_count_param))),
            None => None,
        }
    }

    proof fn lemma_cells_read(d: DeploymentData, n: KeyParts) {
        let cells = Self::cells(d, n);
        assert forall|i: int| 0 <= i < cells.len() implies cell_read(d, #[trigger] cells[i]) by {
            let at = lemma_state_cell(d, i);
            assert(fact_cell(d, at.0, at.1, 0, cells[i]));
            reveal(cell_read);
        }
    }
}

// ---------------------------------------------------------------- Any store of states
/// **What a store of recurrent states has to show of itself, whatever its actions are**: a write
/// destroys its own cell alone, and what it lists of a record is what its words say of each batched
/// request (`says_batch`). This is a fact about one record, and the only one that the proofs below
/// ask of the store.
#[verifier::opaque]
pub open spec fn says_states<D: RequestStore>() -> bool {
    &&& D::destroys() == own_cell()
    &&& forall|x: D::Actions, batch: Seq<BatchedRequest>, keeps: nat| #[trigger]
        D::names(x, batch, keeps) && (forall|b: int|
            0 <= b < batch.len() ==> (#[trigger] batch[b]).wf()) ==> says_batch(
            D::lists(x),
            D::words_of(x),
            batch,
            keeps as int,
        )
}

/// **The kind has its states where `KeptStates` has them**: the same buffers, tables and copies in
/// each plan, no more room, and what comes back from the host is what comes back there.
#[verifier::opaque]
pub open spec fn places_of_states<A: StorePlaced>(d: DeploymentData, n: KeyParts) -> bool {
    &&& A::cells(d, n) == <KeptStates as StorePlaced>::cells(d, n)
    &&& forall|p: int| #[trigger] A::tables(d, n, p) == <KeptStates as StorePlaced>::tables(d, n, p)
    &&& forall|p: int| #[trigger] A::copies(d, n, p) == <KeptStates as StorePlaced>::copies(d, n, p)
    &&& forall|units: nat| #[trigger]
        A::fits(d, n, units) ==> <KeptStates as StorePlaced>::fits(d, n, units)
    &&& forall|st: InvocationHeader, units: nat, rec: InvocationCellAccess| #[trigger]
        A::came(d, n, st, units, rec) ==> <KeptStates as StorePlaced>::came(d, n, st, units, rec)
}

/// Coral's own store of states says it.
proof fn lemma_corals_states()
    ensures
        says_states::<StateStore>(),
{
    reveal(says_states);
    assert forall|x: StateStoreActions, batch: Seq<BatchedRequest>, keeps: nat| #[trigger]
        StateStore::names(x, batch, keeps) && (forall|b: int|
            0 <= b < batch.len() ==> (#[trigger] batch[b]).wf()) implies says_batch(
        StateStore::lists(x),
        StateStore::words_of(x),
        batch,
        keeps as int,
    ) by {
        lemma_states_say(x, batch, keeps);
    }
}

// ---------------------------------------------------------------- The names
/// **The record's names of each batched request's steps and of the one before them**, from the
/// batch that it ran.
proof fn lemma_batch_names<X>(
    r: Run,
    st: PlanInvocation,
    s: StoreRun<X>,
    batch: Seq<BatchedRequest>,
)
    requires
        batch_ran(r.step_graph, st, s.edge, s.load, batch),
        forall|b: int| 0 <= b < batch.len() ==> (#[trigger] batch[b]).count > 0,
    ensures
        names_request_steps(st.names, batch),
        forall|b: int| 0 <= b < batch.len() ==> (#[trigger] batch[b]).wf(),
{
    reveal(batch_ran);
    let own = frame_names(batch, s.load);
    if st.names != own {
        let (prev, held) = choose|prev: Seq<StepId>, held: Map<(nat, nat), StepId>|
            st.names == #[trigger] value_names(kept_names(own, prev), held);
        lemma_kept_names(own, prev);
        lemma_value_names(kept_names(own, prev), held);
    }
    assert forall|b: int, j: int|
        0 <= b < batch.len() && 0 <= j < batch[b].count implies #[trigger] step_named(
        st.names,
        batch,
        b,
        j,
    ) by {
        assert(batch[b].wf());
        reveal(BatchedRequest::wf);
        lemma_position_names_step(batch, s.load, b, batch[b].chain.len() - batch[b].count + j);
    }
    assert forall|b: int|
        0 <= b < batch.len() && (#[trigger] batch[b]).chain.len() > batch[b].count implies {
        let first = ItemKey { group: -3, index: first_token_index(batch, b) };
        st.names.contains_key(first) && st.names[first] == step_before(batch, b)
    } by {
        reveal(BatchedRequest::wf);
        lemma_back_name(batch, s.load, b, 0);
    }
    reveal(names_request_steps);
}

// ---------------------------------------------------------------- What the engine shows
/// What the store did, in the form that the proofs about states read.
// verus-lint: allow(no-new-open-spec): four fields
pub open spec fn state_run<D: RequestStore>(s: StoreRun<D::Actions>) -> StateRun {
    StateRun {
        history: s.history,
        words: |j: int|
            if s.recorded_actions[j] is Some {
                D::words_of(s.recorded_actions[j]->Some_0)
            } else {
                SpecUnitWords::nothing()
            },
        batches: |j: int| s.batches[j].requests,
        units: s.units,
    }
}

/// **What the engine shows of a record for any store is what the proofs about states ask of it.**
proof fn lemma_state_record_facts<A: StorePlaced>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    j: int,
    s: StoreRun<<A::Driver as StoreDriver>::Actions>,
)
    requires
        places_of_states::<A>(d, n) && says_states::<A::Driver>(),
        record_facts_shown::<A>(d, n, r, j, s),
        0 <= j < s.recorded_actions.len(),
    ensures
        state_record_facts(d, r, j, state_run::<A::Driver>(s), plan_words(d), plan_copies(d)),
{
    reveal(record_facts_shown);
    reveal(places_of_states);
    reveal(says_states);
    let (st, batch, p) = (r.invocations[j], s.batches[j].requests, r.invocations[j].plan as int);
    let run = state_run::<A::Driver>(s);
    reveal(leaves_no_state);
    assert(A::tables(d, n, p) == <KeptStates as StorePlaced>::tables(d, n, p) && A::copies(d, n, p)
        == <KeptStates as StorePlaced>::copies(d, n, p));
    match (s.recorded_actions[j], words_of_plan(d, p)) {
        (Some(x), Some(t)) => {
            assert((run.words)(j) == <A::Driver as RequestStore>::words_of(x));
            assert(<A::Driver as RequestStore>::names(x, batch, s.batches[j].keeps));
            assert forall|b: int| 0 <= b < batch.len() implies (#[trigger] batch[b]).wf() by {
                reveal(batch_ran);
            }
            assert forall|b: int| 0 <= b < batch.len() implies (#[trigger] batch[b]).count > 0 by {
                reveal(says_batch);
            }
            lemma_batch_names(r, st, s, batch);
        },
        (Some(x), None) => {
            assert(batch.len() == 0 ==> batch =~= Seq::<BatchedRequest>::empty());
            if !state_restored_by(d, record_header(st), s.units, s.history.records[j]) {
                assert(!A::came(d, n, record_header(st), s.units, s.history.records[j]));
                assert(<A::Driver as RequestStore>::names(x, batch, s.batches[j].keeps));
                assert(leaves_no_state(s.history.records[j])) by {
                    reveal(says_batch);
                }
                assert(names_no_number(d, st.plan as int));
                reveal(names_no_number);
                lemma_none_restored(d, record_header(st), s.units, s.history.records[j]);
            }
        },
        (None, _) => {
            lemma_one_run(ISet::empty(), ISet::empty());
            assert(s.history.records[j] == untouched());
            if !state_restored_by(d, record_header(st), s.units, s.history.records[j]) {
                assert(!A::came(d, n, record_header(st), s.units, s.history.records[j]));
                assert(names_no_number(d, st.plan as int));
                reveal(names_no_number);
                lemma_none_restored(d, record_header(st), s.units, s.history.records[j]);
            }
        },
    }
    reveal(state_record_facts);
}

/// Cell buffer `i` of a store has the same address in record `j` as in the first record.
proof fn lemma_cell_base<A: StorePlaced>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    j: int,
    s: StoreRun<<A::Driver as StoreDriver>::Actions>,
    i: int,
)
    requires
        record_facts_shown::<A>(d, n, r, j, s),
        0 <= i < A::cells(d, n).len(),
    ensures
        ({
            let z = BufferId(A::cells(d, n)[i] as nat);
            r.invocations[j].args.base.contains_key(z) && r.invocations[j].args.base[z]
                == r.invocations[0].args.base[z]
        }),
{
    assert(cells_stay(r.invocations[j], r.invocations[0], A::cells(d, n))) by {
        reveal(record_facts_shown);
    }
    reveal(cells_stay);
}

/// **Record `two.0` has the store at the address at which record `two.1` has it**, for any store of
/// cells `w` whose buffer is one of the kind's.
proof fn lemma_cells_placed<A: StorePlaced>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    s: StoreRun<<A::Driver as StoreDriver>::Actions>,
    w: PlanStore,
    b: u64,
    two: (int, int),
)
    requires
        record_facts_shown::<A>(d, n, r, two.0, s) && record_facts_shown::<A>(d, n, r, two.1, s),
        A::cells(d, n).contains(b) && w.kind.cells.layout.pool == BufferId(b as nat),
    ensures
        store_placed(w, r.invocations[two.0], r.invocations[two.1].args),
{
    let cells = A::cells(d, n);
    let i = choose|i: int| 0 <= i < cells.len() && cells[i] == b;
    lemma_cell_base::<A>(d, n, r, two.0, s, i);
    lemma_cell_base::<A>(d, n, r, two.1, s, i);
    assert(w.kind.cells.layout.pool == BufferId(cells[i] as nat));
    reveal(store_placed);
}

/// The units in which the plans keep a state lie in the buffer that the state's fact names.
proof fn lemma_state_pool(d: DeploymentData, q: int, a: AssertData, f: UnitFacts)
    requires
        state_kept(d, q, a, f, plan_words(d), plan_copies(d)),
    ensures
        a is Stores && f.entry.c.layout.pool == BufferId(a->Stores_view.cells@[0].buffer.0 as nat),
{
    reveal(state_kept);
    reveal(unit_kept);
    reveal(unit_cell);
    reveal(AssertData::den);
    reveal(ViewData::den);
    let cs = a->Stores_view.cells@;
    assert(a.den()->Stores_view.cells[0] == cs[0].den());
}

/// A fact that the plans keep by the store's tables is about a state.
proof fn lemma_kept_about(d: DeploymentData, q: int, a: AssertData, f: UnitFacts)
    requires
        state_kept(d, q, a, f, plan_words(d), plan_copies(d)),
    ensures
        about_state(a, false),
{
    reveal(state_kept);
    reveal(unit_kept);
    reveal(unit_cell);
    reveal(reads_by_tables);
    reveal(about_state);
    reveal(AssertData::den);
    reveal(ViewData::den);
    let v = a->Stores_view;
    assert(f.entry.a == a.den() && f.entry.a is Stores);
    assert(a.den()->Stores_view.cells.len() == v.cells@.len() && a.den()->Stores_view.cells[0]
        == v.cells@[0].den());
    let o = v.cells@[0].offset;
    assert(v.cells@[0].den().offset == o.den() && o.den().words.len() == o.words@.len());
    let w = o.words@[0];
    assert(a.den()->Stores_view.cells[0].offset.words[0] == (w.0 as int, w.1.den()));
    assert(w.1.den().index.terms.len() == w.1.index.terms@.len());
}

/// **What a session shows of a store of states gives each entry fact about a state its source**,
/// for every kind that has its states where `KeptStates` has them, and every store that says of a
/// record what its words say.
pub proof fn lemma_states_given<A: StorePlaced>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    k: nat,
    s: StoreRun<<A::Driver as StoreDriver>::Actions>,
)
    requires
        <KeptStates as StoreSpec>::kept_by_plans(d, n),
        places_of_states::<A>(d, n) && says_states::<A::Driver>(),
        store_facts_shown::<A>(d, n, r, k, s),
    ensures
        <KeptStates as StoreSourced>::given(d, n, r, k),
{
    reveal(places_of_states);
    reveal(says_states);
    let (ts, cs, x) = (plan_words(d), plan_copies(d), state_run::<A::Driver>(s));
    reveal(store_facts_shown);
    assert forall|at: (int, int)|
        entry_there(d, r, k, at) && about_state(
            #[trigger] entry_fact(d, r, at),
            false,
        ) implies entry_sourced(d.den(), r, at.0, at.1) by {
        let q = r.invocations[at.0].plan as int;
        let a = d.plans@[q].entry@[at.1];
        assert(record_facts_shown::<A>(d, n, r, at.0, s));
        assert(q < d.plans@.len()) by {
            reveal(record_facts_shown);
        }
        reveal(recurrent_state_places_for);
        let f = choose|f: UnitFacts| #[trigger]
            state_kept(d, q, a, f, ts, cs) && units_fit(d, f.entry.c, s.units);
        assert forall|j: int| 0 <= j <= at.0 implies #[trigger] state_record_facts(
            d,
            r,
            j,
            x,
            ts,
            cs,
        ) by {
            assert(record_facts_shown::<A>(d, n, r, j, s));
            lemma_state_record_facts::<A>(d, n, r, j, s);
        }
        lemma_state_pool(d, q, a, f);
        lemma_cell_read(d, d.plans@.len(), q, at.1);
        assert forall|j: int| 0 <= j <= at.0 implies #[trigger] store_placed(
            state_store(f, x.units),
            r.invocations[j],
            r.invocations[at.0].args,
        ) by {
            assert(record_facts_shown::<A>(d, n, r, j, s));
            lemma_cells_placed::<A>(
                d,
                n,
                r,
                s,
                state_store(f, s.units),
                a->Stores_view.cells@[0].buffer.0,
                (j, at.0),
            );
        }
        assert(ts(q) == words_of_plan(d, q));
        lemma_state_sourced(d, r, x, f, (ts, cs), at);
    }
}

/// **What the records before a copying record left of the state that it reads**, for the same kinds
/// and stores (`StoreServed::lemma_left_before`).
pub proof fn lemma_states_left_before<A: StorePlaced>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    k: nat,
    s: StoreRun<<A::Driver as StoreDriver>::Actions>,
    x: StateCopySource,
) -> (f: UnitFacts)
    requires
        <KeptStates as StoreSpec>::kept_by_plans(d, n),
        places_of_states::<A>(d, n) && says_states::<A::Driver>(),
        store_facts_shown::<A>(d, n, r, k, s),
        0 <= x.record <= k,
        state_by_params(d.plans@[x.at.0].entry@[x.at.1]),
        copies_state_of(d, x.at, x.of, x.f, x.k),
    ensures
        copies_state_of(d, x.at, x.of, f, x.k),
        earlier_left(r, history_below(s.history, x.record), state_store(f, s.units), x.record),
        store_placed(
            state_store(f, s.units),
            r.invocations[x.record],
            r.invocations[x.record].args,
        ),
{
    reveal(places_of_states);
    reveal(says_states);
    let (ts, cs, w) = (plan_words(d), plan_copies(d), state_run::<A::Driver>(s));
    let (m, of) = (x.record, x.of);
    let a = d.plans@[of.0].entry@[of.1];
    reveal(store_facts_shown);
    assert(0 <= of.0 < d.plans@.len() && 0 <= of.1 < d.plans@[of.0].entry@.len() && state_kept(
        d,
        of.0,
        a,
        x.f,
        ts,
        cs,
    )) by {
        reveal(copies_state_of);
    }
    lemma_kept_about(d, of.0, a, x.f);
    reveal(recurrent_state_places_for);
    let f = choose|f: UnitFacts| #[trigger]
        state_kept(d, of.0, a, f, ts, cs) && units_fit(d, f.entry.c, s.units);
    assert forall|j: int| 0 <= j < m implies #[trigger] state_record_facts(d, r, j, w, ts, cs) by {
        assert(record_facts_shown::<A>(d, n, r, j, s));
        lemma_state_record_facts::<A>(d, n, r, j, s);
    }
    lemma_state_pool(d, of.0, a, f);
    lemma_cell_read(d, d.plans@.len(), of.0, of.1);
    assert forall|j: int| 0 <= j < m implies #[trigger] store_placed(
        state_store(f, w.units),
        r.invocations[j],
        r.invocations[m].args,
    ) by {
        assert(record_facts_shown::<A>(d, n, r, j, s) && record_facts_shown::<A>(d, n, r, m, s));
        lemma_cells_placed::<A>(
            d,
            n,
            r,
            s,
            state_store(f, s.units),
            a->Stores_view.cells@[0].buffer.0,
            (j, m),
        );
    }
    assert(record_facts_shown::<A>(d, n, r, m, s));
    lemma_cells_placed::<A>(
        d,
        n,
        r,
        s,
        state_store(f, s.units),
        a->Stores_view.cells@[0].buffer.0,
        (m, m),
    );
    lemma_device_state_numbers(d, x.at, of, x.f, f, x.k);
    lemma_state_earlier(d, r, w, f, (ts, cs), of, m);
    f
}

impl StoreServed for KeptStates {
    proof fn lemma_given(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreRun<StateStoreActions>,
    ) {
        lemma_corals_states();
        assert(places_of_states::<KeptStates>(d, n)) by {
            reveal(places_of_states);
        }
        lemma_states_given::<KeptStates>(d, n, r, k, s);
    }

    proof fn lemma_left_before(
        d: DeploymentData,
        n: KeyParts,
        r: Run,
        k: nat,
        s: StoreRun<StateStoreActions>,
        x: StateCopySource,
    ) -> (f: UnitFacts) {
        lemma_corals_states();
        assert(places_of_states::<KeptStates>(d, n)) by {
            reveal(places_of_states);
        }
        lemma_states_left_before::<KeptStates>(d, n, r, k, s, x)
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::units_beside;
    use crate::store_driver::{RequestStore, StateStore};

    /// The requests that a store of 65 units has room for, where a record has at most `requests` of
    /// them with `keeps` states each, over `tokens` rows in all.
    fn room(requests: u32, keeps: u32, tokens: u32) -> Option<u64> {
        StateStore::new(65, units_beside(requests, keeps, Some(tokens)) as usize).places()
    }

    /// **One unit is set aside for each request of a record**, however many steps each may have,
    /// and no more than the record has rows.
    #[test]
    fn one_unit_is_set_aside_for_each_request() {
        assert_eq!(
            (room(8, 4, 32), room(16, 4, 64), room(32, 4, 128)),
            (Some(56), Some(48), Some(32))
        );
        assert_eq!(
            room(32, 1, 32),
            Some(64),
            "one state a request, written over the old one"
        );
        assert_eq!(
            (
                units_beside(16, 4, None),
                units_beside(4, 4, Some(2)),
                units_beside(u32::MAX, 2, None)
            ),
            (16, 2, u32::MAX)
        );
    }
}
