//! **A state comes back into the library's own stores.** For the units alone: what the store of
//! states has to forget and to learn, so that it follows them after the record
//! (`lemma_state_restored`). For the record: what it left in each store (`restored_state_left`) is
//! what its plan says there (`lemma_own_came`).
//!
//! Refused: a state in a second store; a store that keeps what the request slot's unit held before;
//! a plan of a page that names a buffer of the states; and a plan of a state that leaves out one of
//! the state's buffers.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "ghost types, which only proofs read"
    )
)]
#[cfg(verus_keep_ghost)]
use super::{
    clauses::*, restored_by_record::left_there, copies_written::CopiesKept,
    proved::copies_kept::with_restore_applied, proved::copies_read::lemma_stores_len,
};
use super::copies_written::CopySaid;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::{
    copies::leaves_only_state_store, copies_say::lemma_names_store_at,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    served_list::PlacedList,
    state_records::says_state,
    store_driver::{
        restores_one_state, held_back, left_in_store, lists_restored_state, tells,
        cells_of_actions, unit_of, StoresWithHistories, RequestStores, StoreDrivers,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{
    states::{lemma_states_stay, state_cells, states_below},
    states_seen::{units_since, StatesStoreHalf},
    RequestSlotPages,
};
use coral_runtime_table_checks::store_driver::RestoredStateAt;
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::states::RecurrentStatePool;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{no_steps_added, StoreCell, CellContents};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{restore_params::restore_params_are, restored_unit::by_number};
use coral_plan_dataflow::page_copies::CopyAt;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The units
/// What the units `u` hold, except unit `unit`: that one is the request's, and what it held is
/// gone.
pub(super) open spec fn held_but(u: RecurrentStatePool, unit: int) -> CellContents {
    |c: StoreCell|
        if c == unit_of(unit) {
            None
        } else {
            state_cells(u)(c)
        }
}

/// **The store follows the units as they are**, not only as it saw them last: since then they got
/// no state that it did not see.
pub(super) proof fn lemma_units_now<S: RequestStores>(
    s: StoresWithHistories<S>,
    there: StatesStoreHalf,
    name: vstd::resource::Loc,
    now: Option<RecurrentStatePool>,
    n: nat,
)
    requires
        own_followed(s, there, name, n) && units_since(there.seen(), now),
    ensures
        now matches Some(u) ==> s.follows(state_cells(u)) && states_below(u, n),
{
    reveal(units_since);
    if let (Some(a), Some(u)) = (there.seen(), now) {
        lemma_states_stay(a, u, n);
        s.lemma_follows(state_cells(a), state_cells(u));
    }
}

/// **One state came into the unit of request slot `q`**: once that unit is emptied and the state is
/// put there, the store has all that the units hold.
pub(super) proof fn lemma_state_restored(
    was: RequestSlotPages,
    now: RequestSlotPages,
    q: int,
    last: u64,
    n: nat,
)
    requires
        now.one_state_came(was, q, last as nat) && states_below(was.units()->0, n) && last < n,
    ensures
        ({
            let (a, b) = (was.units()->0, now.units()->0);
            let unit = a.next_unit_words(q).write_unit as int;
            &&& was.units() is Some && now.units() is Some && 0 < unit < a.units() <= u32::MAX
                && held_but(a, unit)(unit_of(unit)) is None
            &&& no_steps_added(state_cells(a), held_but(a, unit)) && no_steps_added(
                held_back(held_but(a, unit), unit, last),
                state_cells(b),
            ) && states_below(b, n)
        }),
{
    let (a, b) = (was.units()->0, now.units()->0);
    let unit = a.next_unit_words(q).write_unit as int;
    reveal(RequestSlotPages::one_state_came);
    reveal(RecurrentStatePool::no_state_new);
    reveal(no_steps_added);
    reveal(states_below);
    assert forall|at: StoreCell|
        #![trigger state_cells(b)(at)]
        state_cells(b)(at) is Some implies state_cells(b)(at) == held_back(
        held_but(a, unit),
        unit,
        last,
    )(at) by {
        if at.unit != unit {
            assert(b.state_in(at.unit) == a.state_in(at.unit));
        }
    }
    assert forall|x: int|
        0 <= x < b.units() && (#[trigger] b.state_in(x)) is Some implies b.state_in(x)->0 < n by {
        if x != unit {
            assert(b.state_in(x) == a.state_in(x));
        }
    }
}

// ---------------------------------------------------------------- What the record left
/// **Record `k` left in the library's own stores what `b` says**: one state in one of them, or
/// nothing.
#[verifier::opaque]
pub(crate) open spec fn restored_state_left(
    z: CopiesKept,
    k: int,
    b: Option<RestoredStateAt>,
) -> bool {
    &&& b matches Some(b) ==> 0 <= b.store < z.histories.len()
    &&& forall|g: int|
        0 <= g < z.histories.len() ==> #[trigger] left_there(z, k, g) == left_in_store(b, g)
}

/// The number of the store that takes the state, as an `int`.
pub(crate) open spec fn store_no(to: Option<usize>) -> Option<int> {
    match to {
        Some(g) => Some(g as int),
        None => None,
    }
}

/// **The stores' histories have what the record said**: nothing, or rows that bring one state back.
pub(super) proof fn lemma_left_back<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    n: int,
    b: Option<RestoredStateAt>,
)
    requires
        new.own.right() && 0 <= n < new.own.recorded_actions().len(),
        match b {
            Some(b) => new.own.recorded_actions()[n] matches Some(x) && restores_one_state::<
                DriverListOf<L>,
            >(x, new.own.drivers().units(), b),
            None => new.own.recorded_actions()[n] is None,
        },
    ensures
        restored_state_left(with_restore_applied(old, new), n, b),
{
    let (z, h) = (with_restore_applied(old, new), new.own.records());
    new.own.lemma_found();
    new.own.lemma_records_len();
    reveal(tells);
    reveal(restores_one_state);
    reveal(lists_restored_state);
    assert forall|g: int| 0 <= g < h.len() implies #[trigger] left_there(z, n, g) == left_in_store(
        b,
        g,
    ) by {
        assert(h[g].records[n] == cells_of_actions::<DriverListOf<L>>(
            new.own.recorded_actions()[n],
            g,
        ));
    }
    if b is Some {
        assert(<DriverListOf<L> as StoreDrivers>::lists(new.own.recorded_actions()[n]->0).len()
            == h.len());
    }
    reveal(restored_state_left);
}

/// The store that `b` names.
pub(crate) open spec fn store_of(b: Option<RestoredStateAt>) -> Option<int> {
    match b {
        Some(b) => Some(b.store),
        None => None,
    }
}

/// **What a copy back left in each store is what its plan says there** (`StorePlaced::came`). `k`:
/// the plan's numbers; `n`: the record's own.
pub(super) proof fn lemma_own_came<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    n: int,
    said: CopySaid,
    k: CopyAt,
    b: Option<RestoredStateAt>,
)
    requires
        old.state_holds() && new.own.right(),
        restored_state_left(with_restore_applied(old, new), n, b) && leaves_only_state_store(
            old.copying.over(),
            said.plan,
            store_of(b),
        ),
        b matches Some(b) ==> restore_params_are(old.copying.over().raw, said.plan, k)
            && says_state(said, old.own.drivers().units()[b.store], k, (b.unit, b.step)),
    ensures
        forall|g: int|
            0 <= g < with_restore_applied(old, new).histories.len() ==> #[trigger] (
            with_restore_applied(old, new).came)(
                said,
                g,
                left_there(with_restore_applied(old, new), n, g),
            ),
{
    let (z, x, p, units) = (
        with_restore_applied(old, new),
        old.copying.over(),
        old.path.view(),
        old.own.drivers().units(),
    );
    let parts = p.opened.1.keys.parts;
    assert(old.copying_right()) by {
        old.lemma_copying_right();
    }
    assert(z.raw == x.raw && x.state_store_count == <L::Kinds as PlacedList>::cells(
        z.raw,
        parts,
    ).len() && forall|g: int| #[trigger]
        (x.state_store_buffers)(g) == <L::Kinds as PlacedList>::cells(z.raw, parts)[g]);
    lemma_stores_len(old);
    new.own.lemma_found();
    <L::Kinds as PlacedList>::lemma_fresh();
    <L::Kinds as PlacedList>::lemma_lens(z.raw, parts, 0, units);
    reveal(restored_state_left);
    assert forall|g: int| 0 <= g < z.histories.len() implies #[trigger] (z.came)(
        said,
        g,
        left_there(z, n, g),
    ) by {
        assert(left_there(z, n, g) == left_in_store(b, g));
        lemma_names_store_at(x, said.plan, store_of(b), g);
        if store_of(b) == Some(g) {
            assert forall|i: int| 0 <= i < (x.state_store_buffers)(g).len() implies by_number(
                z.raw,
                said.plan,
                #[trigger] <L::Kinds as PlacedList>::cells(z.raw, parts)[g][i] as nat,
            ) by {
                assert(by_number(x.raw, said.plan, (x.state_store_buffers)(g)[i] as nat));
            }
            <L::Kinds as PlacedList>::lemma_one_came(
                z.raw,
                parts,
                said,
                units,
                g,
                k,
                ((b->0).unit, (b->0).step),
            );
        } else {
            assert forall|i: int| 0 <= i < (x.state_store_buffers)(g).len() implies !by_number(
                z.raw,
                said.plan,
                #[trigger] <L::Kinds as PlacedList>::cells(z.raw, parts)[g][i] as nat,
            ) by {
                assert(!by_number(x.raw, said.plan, (x.state_store_buffers)(g)[i] as nat));
            }
            <L::Kinds as PlacedList>::lemma_none_came(z.raw, parts, said, units, g);
        }
    }
}

} // verus!
