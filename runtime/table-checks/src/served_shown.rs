//! **What the engine shows of the library's own stores without naming a kind** (`shown`), and that
//! it is what each kind asks for (`store_served::store_facts_shown`).
//!
//! The session has one list of histories, one list of what each record said, and one of the
//! batches. A record's names and words are facts of the run, for each store by its number. The two
//! lemmas here take the first kind off the list; `ServedList::lemma_each_store_shown` goes through
//! all.
#[cfg(verus_keep_ghost)]
use crate::{
    served_list::{
        first_store_run, units_per_request_in_tables, other_stores_run, StoreListRun, PlacedList,
    },
    store_driver::{
        part_of, cells_of_actions, untouched, RequestStore, RequestStores, StoreDriver,
        StoreDrivers,
    },
    store_served::{
        batch_ran, names_no_number, record_facts_shown, request_starts_in_tables,
        store_facts_shown, store_words_in_tables, StorePlaced,
    },
};
#[cfg(verus_keep_ghost)]
use crate::unit_restore::record_header;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::all_found;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::Cons;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::KeyParts;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::PlanInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::BufferId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use core::marker::Sized;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`

verus! {

/// The buffers `cells` lie in record `st` where they lay in the first one.
#[verifier::opaque]
pub open spec fn cells_stay(st: PlanInvocation, first: PlanInvocation, cells: Seq<u64>) -> bool {
    forall|i: int|
        0 <= i < cells.len() ==> st.args.base.contains_key(BufferId(#[trigger] cells[i] as nat))
            && st.args.base[BufferId(cells[i] as nat)] == first.args.base[BufferId(cells[i] as nat)]
}

/// **Record `j` and store `g` of the list.** The store's buffers lie where they lay in the first
/// record, and its history has what the record said to it. If the plan has the store, the batch is
/// the run's and the kernels are told the words that the store gave. If it has not, but says by its
/// record's numbers what it leaves, the record brought that back.
#[verifier::opaque]
pub open spec fn store_shown<S: PlacedList + ?Sized>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    at: (int, int),
    s: StoreListRun<<S::Own as StoreDrivers>::Actions>,
) -> bool {
    let (j, g) = at;
    let (st, batch, t, copies) = (
        r.invocations[j],
        s.asked[j].requests,
        S::tables(d, n, r.invocations[j].plan as int)[g],
        S::copies(d, n, r.invocations[j].plan as int)[g],
    );
    &&& cells_stay(st, r.invocations[0], S::cells(d, n)[g])
    &&& s.at + g < s.asked[j].keeps.len() && s.asked[j].keeps[s.at + g]
        == units_per_request_in_tables(t)
    &&& s.histories[g].records[j] == cells_of_actions::<S::Own>(s.recorded_actions[j], g)
    &&& t is None ==> names_no_number(d, st.plan as int) || S::came(
        d,
        n,
        record_header(st),
        s.units,
        g,
        s.histories[g].records[j],
    )
    &&& t is Some ==> s.recorded_actions[j] is Some && batch_ran(
        r.step_graph,
        st,
        s.edge,
        s.load,
        batch,
    ) && request_starts_in_tables(st, t->0, copies, batch) && store_words_in_tables(
        st,
        t->0,
        copies,
        s.units[g],
        batch.len(),
        <S::Own as RequestStores>::words_of(s.recorded_actions[j]->0)[g],
    )
}

/// **Record `j` has no batch**: its plan has none of the stores, and what it left in each is what
/// it brought back there.
#[verifier::opaque]
pub open spec fn only_restored<S: PlacedList + ?Sized>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    j: int,
    s: StoreListRun<<S::Own as StoreDrivers>::Actions>,
) -> bool {
    let p = r.invocations[j].plan as int;
    &&& forall|g: int|
        0 <= g < S::tables(d, n, p).len() ==> (#[trigger] S::tables(d, n, p)[g]) is None
    &&& forall|g: int|
        0 <= g < s.histories.len() ==> #[trigger] S::came(
            d,
            n,
            record_header(r.invocations[j]),
            s.units,
            g,
            s.histories[g].records[j],
        )
}

/// **Record `j`**: it ran a plan and met the physical half of its contracts. What it said has one
/// entry for each store and is that of its batch, in every store that its plan has, unless the
/// record only brings values back. And each store is shown.
#[verifier::opaque]
pub open spec fn record_shown<S: PlacedList + ?Sized>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    j: int,
    s: StoreListRun<<S::Own as StoreDrivers>::Actions>,
) -> bool {
    &&& invocation_physical(d.den(), r.invocations[j]) && r.invocations[j].plan < d.plans@.len()
    &&& s.recorded_actions[j] is Some ==> {
        let x = s.recorded_actions[j]->0;
        (<S::Own as RequestStores>::names(x, s.asked[j].requests, s.asked[j].keeps, s.at)
            || only_restored::<S>(d, n, r, j, s)) && <S::Own as StoreDrivers>::lists(x).len()
            == s.units.len() && <S::Own as RequestStores>::words_of(x).len() == s.units.len()
    }
    &&& forall|g: int| 0 <= g < s.units.len() ==> #[trigger] store_shown::<S>(d, n, r, (j, g), s)
}

/// **The run up to record `k`.**
#[verifier::opaque]
pub open spec fn shown<S: PlacedList + ?Sized>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    k: nat,
    s: StoreListRun<<S::Own as StoreDrivers>::Actions>,
) -> bool {
    &&& k < r.invocations.len() && k < s.recorded_actions.len() && s.asked.len()
        == s.recorded_actions.len()
    &&& S::fits(d, n, s.units) && s.histories.len() == s.units.len()
    &&& forall|g: int|
        0 <= g < s.histories.len() ==> {
            let h = #[trigger] s.histories[g];
            h.records.len() == s.recorded_actions.len() && all_found(h) && h.gone == ISet::<
                int,
            >::empty() && h.overwrite_rule == S::fresh()[g].overwrite_rule
        }
    &&& forall|j: int| 0 <= j <= k ==> #[trigger] record_shown::<S>(d, n, r, j, s)
}

/// What is shown of record `j` holds for the first kind.
proof fn lemma_first_record<A: StorePlaced, T: PlacedList>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    j: int,
    s: StoreListRun<<<Cons<A, T> as PlacedList>::Own as StoreDrivers>::Actions>,
)
    requires
        0 <= j < s.recorded_actions.len() && s.asked.len() == s.recorded_actions.len()
            && s.units.len() > 0 && s.histories.len() > 0,
        record_shown::<Cons<A, T>>(d, n, r, j, s),
    ensures
        record_facts_shown::<A>(d, n, r, j, first_store_run(s)),
{
    let st = r.invocations[j];
    let one = first_store_run(s);
    reveal(record_shown);
    assert(store_shown::<Cons<A, T>>(d, n, r, (j, 0), s));
    reveal(store_shown);
    assert(<Cons<A, T> as PlacedList>::cells(d, n)[0] == A::cells(d, n));
    assert(<Cons<A, T> as PlacedList>::tables(d, n, st.plan as int)[0] == A::tables(
        d,
        n,
        st.plan as int,
    ));
    assert(<Cons<A, T> as PlacedList>::copies(d, n, st.plan as int)[0] == A::copies(
        d,
        n,
        st.plan as int,
    ));
    assert(one.batches[j].requests == part_of(s.asked[j].requests, s.asked[j].keeps, s.at));
    let t = A::tables(d, n, st.plan as int);
    assert(s.at + 0 == s.at && s.asked[j].keeps[s.at as int] == units_per_request_in_tables(t));
    assert(t is Some ==> one.batches[j].requests == s.asked[j].requests);
    assert(t is None ==> one.batches[j].requests.len() == 0);
    assert(one.batches[j].keeps == match t {
        Some(y) => y.inbox.keeps as nat,
        None => 0,
    });
    if let Some(x) = s.recorded_actions[j] {
        assert(one.recorded_actions[j] == Some(x.first));
        assert(<<Cons<A, T> as PlacedList>::Own as StoreDrivers>::lists(x)[0]
            == <A::Driver as StoreDriver>::lists(x.first));
        assert(<<Cons<A, T> as PlacedList>::Own as RequestStores>::words_of(x)[0]
            == <A::Driver as RequestStore>::words_of(x.first));
        assert(only_restored::<Cons<A, T>>(d, n, r, j, s) || <A::Driver as RequestStore>::names(
            x.first,
            one.batches[j].requests,
            one.batches[j].keeps,
        ));
        assert(only_restored::<Cons<A, T>>(d, n, r, j, s) ==> t is None && A::came(
            d,
            n,
            record_header(st),
            one.units,
            one.history.records[j],
        )) by {
            reveal(only_restored);
            assert(only_restored::<Cons<A, T>>(d, n, r, j, s) ==> <Cons<A, T> as PlacedList>::came(
                d,
                n,
                record_header(st),
                s.units,
                0,
                s.histories[0].records[j],
            ));
        }
        assert(one.history.records[j] == <A::Driver as StoreDriver>::lists(x.first));
        if let Some(y) = t {
            assert(store_words_in_tables(
                st,
                y,
                A::copies(d, n, st.plan as int),
                one.units,
                one.batches[j].requests.len(),
                <A::Driver as RequestStore>::words_of(x.first),
            ));
        }
    } else {
        assert(one.recorded_actions[j] is None && t is None);
        assert(one.history.records[j] == untouched());
    }
    assert(cells_stay(st, r.invocations[0], A::cells(d, n)));
    assert(t is None ==> names_no_number(d, st.plan as int) || A::came(
        d,
        n,
        record_header(st),
        one.units,
        one.history.records[j],
    ));
    assert(record_facts_shown::<A>(d, n, r, j, one)) by {
        reveal(record_facts_shown);
    }
}

/// **What is shown of the whole list holds for its first kind.**
pub proof fn lemma_first_store_shown<A: StorePlaced, T: PlacedList>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    k: nat,
    s: StoreListRun<<<Cons<A, T> as PlacedList>::Own as StoreDrivers>::Actions>,
)
    requires
        shown::<Cons<A, T>>(d, n, r, k, s),
    ensures
        store_facts_shown::<A>(d, n, r, k, first_store_run(s)),
{
    reveal(shown);
    let one = first_store_run(s);
    assert(s.histories[0] == one.history);
    assert(<Cons<A, T> as PlacedList>::fresh()[0].overwrite_rule
        == <A::Driver as StoreDriver>::destroys());
    assert forall|j: int| 0 <= j <= k implies #[trigger] record_facts_shown::<A>(
        d,
        n,
        r,
        j,
        one,
    ) by {
        lemma_first_record::<A, T>(d, n, r, j, s);
    }
    reveal(store_facts_shown);
}

/// What is shown of record `j` holds for the other kinds.
proof fn lemma_rest_record<A: StorePlaced, T: PlacedList>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    j: int,
    s: StoreListRun<<<Cons<A, T> as PlacedList>::Own as StoreDrivers>::Actions>,
)
    requires
        0 <= j < s.recorded_actions.len() && s.asked.len() == s.recorded_actions.len()
            && s.histories.len() == s.units.len(),
        <Cons<A, T> as PlacedList>::fits(d, n, s.units),
        record_shown::<Cons<A, T>>(d, n, r, j, s),
    ensures
        record_shown::<T>(d, n, r, j, other_stores_run(s)),
{
    let (st, rest) = (r.invocations[j], other_stores_run(s));
    let plan = st.plan as int;
    reveal(record_shown);
    T::lemma_lens(d, n, plan, rest.units);
    assert(only_restored::<Cons<A, T>>(d, n, r, j, s) ==> only_restored::<T>(d, n, r, j, rest)) by {
        reveal(only_restored);
        if only_restored::<Cons<A, T>>(d, n, r, j, s) {
            assert forall|g: int| 0 <= g < T::tables(d, n, plan).len() implies (
            #[trigger] T::tables(d, n, plan)[g]) is None by {
                assert(<Cons<A, T> as PlacedList>::tables(d, n, plan)[g + 1] == T::tables(
                    d,
                    n,
                    plan,
                )[g]);
            }
            assert forall|g: int| 0 <= g < rest.histories.len() implies #[trigger] T::came(
                d,
                n,
                record_header(st),
                rest.units,
                g,
                rest.histories[g].records[j],
            ) by {
                assert(<Cons<A, T> as PlacedList>::came(
                    d,
                    n,
                    record_header(st),
                    s.units,
                    g + 1,
                    s.histories[g + 1].records[j],
                ));
                assert(rest.histories[g] == s.histories[g + 1]);
            }
        }
    }
    assert forall|g: int| 0 <= g < rest.units.len() implies #[trigger] store_shown::<T>(
        d,
        n,
        r,
        (j, g),
        rest,
    ) by {
        assert(store_shown::<Cons<A, T>>(d, n, r, (j, g + 1), s));
        reveal(store_shown);
        assert(<Cons<A, T> as PlacedList>::cells(d, n)[g + 1] == T::cells(d, n)[g]);
        assert(<Cons<A, T> as PlacedList>::tables(d, n, plan)[g + 1] == T::tables(d, n, plan)[g]);
        assert(<Cons<A, T> as PlacedList>::copies(d, n, plan)[g + 1] == T::copies(d, n, plan)[g]);
        assert(rest.histories[g] == s.histories[g + 1] && rest.units[g] == s.units[g + 1] && rest.at
            + g == s.at + (g + 1));
        assert(s.at + (g + 1) == rest.at + g);
        if let Some(x) = s.recorded_actions[j] {
            assert(rest.recorded_actions[j] == Some(x.rest));
            assert(<<Cons<A, T> as PlacedList>::Own as StoreDrivers>::lists(x).len() == 1
                + <T::Own as StoreDrivers>::lists(x.rest).len());
            assert(<<Cons<A, T> as PlacedList>::Own as RequestStores>::words_of(x).len() == 1
                + <T::Own as RequestStores>::words_of(x.rest).len());
            assert(<<Cons<A, T> as PlacedList>::Own as StoreDrivers>::lists(x)[g + 1]
                == <T::Own as StoreDrivers>::lists(x.rest)[g]);
            assert(<<Cons<A, T> as PlacedList>::Own as RequestStores>::words_of(x)[g + 1]
                == <T::Own as RequestStores>::words_of(x.rest)[g]);
        } else {
            assert(rest.recorded_actions[j] is None);
        }
    }
    if let Some(x) = s.recorded_actions[j] {
        assert(rest.recorded_actions[j] == Some(x.rest));
        assert(<<Cons<A, T> as PlacedList>::Own as StoreDrivers>::lists(x).len() == 1
            + <T::Own as StoreDrivers>::lists(x.rest).len());
        assert(<<Cons<A, T> as PlacedList>::Own as RequestStores>::words_of(x).len() == 1
            + <T::Own as RequestStores>::words_of(x.rest).len());
    }
}

/// **What is shown of the whole list holds for the other kinds.**
pub proof fn lemma_rest_shown<A: StorePlaced, T: PlacedList>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    k: nat,
    s: StoreListRun<<<Cons<A, T> as PlacedList>::Own as StoreDrivers>::Actions>,
)
    requires
        shown::<Cons<A, T>>(d, n, r, k, s),
    ensures
        shown::<T>(d, n, r, k, other_stores_run(s)),
{
    reveal(shown);
    let rest = other_stores_run(s);
    T::lemma_lens(d, n, 0, rest.units);
    assert forall|g: int| 0 <= g < rest.histories.len() implies {
        let h = #[trigger] rest.histories[g];
        h.records.len() == rest.recorded_actions.len() && all_found(h) && h.gone == ISet::<
            int,
        >::empty() && h.overwrite_rule == T::fresh()[g].overwrite_rule
    } by {
        assert(rest.histories[g] == s.histories[g + 1]);
        assert(<Cons<A, T> as PlacedList>::fresh()[g + 1] == T::fresh()[g]);
    }
    assert forall|j: int| 0 <= j <= k implies #[trigger] record_shown::<T>(d, n, r, j, rest) by {
        lemma_rest_record::<A, T>(d, n, r, j, s);
    }
}

} // verus!
