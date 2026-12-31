//! **Every cached position that a pass may read was made by a pass**
//! ([`pass_positions_by_passes`]): if a position of a page names a record, that record is on the
//! session's list and only proposes. A step, a copy and a call that submits nothing name no further
//! record. A pass names only itself.
#[cfg(verus_keep_ghost)]
use super::super::clauses::{is_listed_pass, pass_positions_by_passes};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{EngineHandle, OpList, StepRule};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    request_cells::states_seen::units_of, staged_facts::record_check::plain_pages::PassPositions,
};
use vstd::prelude::*;

verus! {

/// Each position of a page that names a record in `b` names the one that it named in `a`, or
/// `record`.
#[verifier::opaque]
pub(crate) open spec fn names_beside<O: OpList, R: StepRule<O>>(
    a: EngineHandle<O, R>,
    b: EngineHandle<O, R>,
    record: Option<nat>,
) -> bool {
    &&& b.chain_stores() == a.chain_stores()
    &&& forall|e: int, p: int, i: int|
        #![trigger b.pages().stores().pass_that_made_position(b.chain_stores()[e].store.0 as int, p, i)]
        0 <= e < a.chain_stores().len() && 0 <= p < a.chain_stores()[e].units ==> {
            let (was, now) = (
                a.pages().stores().pass_that_made_position(
                    a.chain_stores()[e].store.0 as int,
                    p,
                    i,
                ),
                b.pages().stores().pass_that_made_position(
                    b.chain_stores()[e].store.0 as int,
                    p,
                    i,
                ),
            );
            now is None || now == was || (record is Some && now == record)
        }
}

/// A call that names no pass changes no name but to take it away.
pub(crate) proof fn lemma_names_stay<O: OpList, R: StepRule<O>>(
    a: EngineHandle<O, R>,
    b: EngineHandle<O, R>,
)
    requires
        a.inv() && b.names_stay(a) && b.chain_stores() == a.chain_stores(),
    ensures
        names_beside(a, b, None),
{
    a.lemma_pages();
    b.lemma_names_stay_in_stores(a);
    reveal(names_beside);
    let (x, y) = (a.pages().stores(), b.pages().stores());
    assert forall|e: int, p: int, i: int|
        #![trigger y.pass_that_made_position(b.chain_stores()[e].store.0 as int, p, i)]
        0 <= e < a.chain_stores().len() && 0 <= p < a.chain_stores()[e].units implies (
    y.pass_that_made_position(b.chain_stores()[e].store.0 as int, p, i) is None
        || y.pass_that_made_position(b.chain_stores()[e].store.0 as int, p, i)
        == x.pass_that_made_position(a.chain_stores()[e].store.0 as int, p, i)) by {
        let g = a.chain_stores()[e].store.0 as int;
        assert(g < x.count() && p < x.store(g).pool().pages());
        assert(y.pass_that_made_position(g, p, i) is None || y.pass_that_made_position(g, p, i)
            == x.pass_that_made_position(g, p, i));
    }
}

/// A call that leaves the pages as they are changes no name.
pub(crate) proof fn lemma_names_same<O: OpList, R: StepRule<O>>(
    a: EngineHandle<O, R>,
    b: EngineHandle<O, R>,
)
    requires
        b.pages() == a.pages() && b.chain_stores() == a.chain_stores(),
    ensures
        names_beside(a, b, None),
{
    reveal(names_beside);
}

/// Two calls after each other that name no pass, taken as one.
pub(crate) proof fn lemma_names_twice<O: OpList, R: StepRule<O>>(
    a: EngineHandle<O, R>,
    b: EngineHandle<O, R>,
    c: EngineHandle<O, R>,
)
    requires
        names_beside(a, b, None) && names_beside(b, c, None),
    ensures
        names_beside(a, c, None),
{
    reveal(names_beside);
    let (x, y, z) = (a.pages().stores(), b.pages().stores(), c.pages().stores());
    assert forall|e: int, p: int, i: int|
        #![trigger z.pass_that_made_position(c.chain_stores()[e].store.0 as int, p, i)]
        0 <= e < a.chain_stores().len() && 0 <= p < a.chain_stores()[e].units implies (
    z.pass_that_made_position(c.chain_stores()[e].store.0 as int, p, i) is None
        || z.pass_that_made_position(c.chain_stores()[e].store.0 as int, p, i)
        == x.pass_that_made_position(a.chain_stores()[e].store.0 as int, p, i)) by {
        let g = b.chain_stores()[e].store.0 as int;
        assert(y.pass_that_made_position(g, p, i) is None || y.pass_that_made_position(g, p, i)
            == x.pass_that_made_position(g, p, i));
        assert(z.pass_that_made_position(g, p, i) is None || z.pass_that_made_position(g, p, i)
            == y.pass_that_made_position(g, p, i));
    }
}

/// **What a pass names**: itself, for the cached positions that it made
/// (`EngineHandle::record_pass_positions`).
pub(crate) proof fn lemma_names_own<O: OpList, R: StepRule<O>>(
    a: EngineHandle<O, R>,
    b: EngineHandle<O, R>,
    store: int,
    stages: Seq<&[PassPositions]>,
    n: int,
    record: nat,
)
    requires
        a.inv() && b.inv() && b.all_but_pass_positions(a) && b.names_own(
            &a,
            store,
            stages,
            n,
            record,
        ),
    ensures
        names_beside(a, b, Some(record)),
{
    a.lemma_pages();
    b.lemma_pages();
    reveal(names_beside);
    let (x, y) = (a.pages().stores(), b.pages().stores());
    assert forall|e: int, p: int, i: int|
        #![trigger y.pass_that_made_position(b.chain_stores()[e].store.0 as int, p, i)]
        0 <= e < a.chain_stores().len() && 0 <= p < a.chain_stores()[e].units implies ({
        let (was, now) = (
            x.pass_that_made_position(a.chain_stores()[e].store.0 as int, p, i),
            y.pass_that_made_position(b.chain_stores()[e].store.0 as int, p, i),
        );
        now is None || now == was || now == Some(record)
    }) by {
        let g = a.chain_stores()[e].store.0 as int;
        assert(g < x.count() && p < x.store(g).pool().pages());
        b.lemma_named(&a, store, stages, n, record);
    }
}

/// **The pages after a record that runs no step and brings nothing back**: no record ended by it,
/// none took a page, every page that a copy holds is still held, and the states are where they
/// were. Only what is known of the pages' cached positions may differ (`names_beside`).
// verus-lint: allow(no-new-open-spec): equations of the engine's parts, which each lemma of the turn reads
pub(crate) open spec fn pages_beside<O: OpList, R: StepRule<O>>(
    a: EngineHandle<O, R>,
    b: EngineHandle<O, R>,
) -> bool {
    b.finished_record_count() == a.finished_record_count() && b.taken() == a.taken()
        && a.pages().copy_holds().subset_of(b.pages().copy_holds()) && units_of(b.pages())
        == units_of(a.pages())
}

/// A pass leaves the pages so (`EngineHandle::record_pass_positions`).
pub(crate) proof fn lemma_pages_beside<O: OpList, R: StepRule<O>>(
    a: EngineHandle<O, R>,
    b: EngineHandle<O, R>,
)
    requires
        b.all_but_pass_positions(a),
    ensures
        pages_beside(a, b),
{
    b.lemma_units_unchanged_by_pass(a);
}

/// **The clause goes on** over more records and a call, if the call names at most a pass that is on
/// the longer list.
pub(crate) proof fn lemma_rows_go_on<O: OpList, R: StepRule<O>>(
    h: (EngineHandle<O, R>, EngineHandle<O, R>),
    k: (Seq<SubmittedAs>, Seq<SubmittedAs>),
    record: Option<nat>,
)
    requires
        pass_positions_by_passes(h.0, k.0) && k.0.is_prefix_of(k.1) && names_beside(
            h.0,
            h.1,
            record,
        ) && is_listed_pass(k.1, record),
    ensures
        pass_positions_by_passes(h.1, k.1),
{
    reveal(pass_positions_by_passes);
    reveal(names_beside);
    let (x, y) = (h.0.pages().stores(), h.1.pages().stores());
    assert forall|e: int, p: int, i: int|
        0 <= e < h.1.chain_stores().len() && 0 <= p
            < h.1.chain_stores()[e].units implies is_listed_pass(
        k.1,
        #[trigger] y.pass_that_made_position(h.1.chain_stores()[e].store.0 as int, p, i),
    ) by {
        let g = h.0.chain_stores()[e].store.0 as int;
        assert(is_listed_pass(k.0, x.pass_that_made_position(g, p, i)));
        if y.pass_that_made_position(g, p, i) == x.pass_that_made_position(g, p, i)
            && x.pass_that_made_position(g, p, i) is Some {
            let r = x.pass_that_made_position(g, p, i)->0;
            assert(k.1[r - 1] == k.0[r - 1]);
        }
    }
}

/// The clause holds where no cached position names a record, as before the first pass.
pub(crate) proof fn lemma_rows_none<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    k: Seq<SubmittedAs>,
)
    requires
        h.inv() && h.pages().stores().names_none(),
    ensures
        pass_positions_by_passes(h, k),
{
    h.lemma_pages();
    h.lemma_no_position_names_a_pass();
    reveal(pass_positions_by_passes);
    assert forall|e: int, p: int, i: int|
        0 <= e < h.chain_stores().len() && 0 <= p
            < h.chain_stores()[e].units implies is_listed_pass(
        k,
        #[trigger] h.pages().stores().pass_that_made_position(
            h.chain_stores()[e].store.0 as int,
            p,
            i,
        ),
    ) by {
        let g = h.chain_stores()[e].store.0 as int;
        assert(g < h.pages().stores().count() && p < h.pages().stores().store(g).pool().pages());
    }
}

} // verus!
