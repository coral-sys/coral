//! **No record leaves a state in unit 0 of a store of the library's own** (`lemma_left_above`):
//! that unit belongs to nobody. A step names 0 where a batched request leaves nothing, and another
//! unit where it leaves a state (`units_named`). A copy back brings its state into the unit of a
//! request slot (`restores_one_state`). The other records say nothing there.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::{
    clauses::{own_stores_match_records, said_as, telling},
    restored_by_record::left_there,
    offload_has_no_writers::lemma_left_said,
};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{
    restores_one_state, left_in_store, lemma_one_left, lists_restored_state, batch_named,
    units_named, RestoredStateAt, RequestStores, StoreDrivers,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::{lemma_one_run, CellStep};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::told::told_batch;
use vstd::prelude::*;

verus! {

/// **What record `k` left in the library's own store `g` is in a unit above 0.**
pub(super) proof fn lemma_left_above<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, k: int, g: int, p: CellStep)
    requires
        s.holds() && 0 <= k < s.copied().kinds.len() && 0 <= g < s.copied().histories.len()
            && left_there(s.copied(), k, g).leaves(p),
    ensures
        0 < p.0.unit,
{
    let z = s.copied();
    lemma_left_said(s, k, g, p);
    assert(own_stores_match_records(
        s.own,
        s.kinds@,
        s.path.view().lists.2,
        telling(s.handle.steps()),
    )) by {
        reveal(ExecutionState::state_holds);
    }
    let (x, units) = (s.own.recorded_actions()[k]->0, s.own.drivers().units());
    assert(said_as(s.own, k, z.kinds[k], z.records[k].plan as int, telling(s.handle.steps()))) by {
        reveal(own_stores_match_records);
    }
    if z.kinds[k] is Copies {
        let b = choose|b: RestoredStateAt| #[trigger]
            restores_one_state::<DriverListOf<L>>(x, units, b);
        reveal(restores_one_state);
        reveal(lists_restored_state);
        assert(<DriverListOf<L> as StoreDrivers>::lists(x)[g] == left_in_store(Some(b), g));
        lemma_one_left(b.unit, b.step);
        lemma_one_run(ISet::empty(), ISet::empty());
        assert(g == b.store);
    } else {
        let (batch, keeps) = (
            told_batch(telling(s.handle.steps()), clauses::store_batch(z.kinds[k])),
            s.own.keeps(z.records[k].plan as int),
        );
        assert(batch_named::<DriverListOf<L>>(x, batch, keeps, units));
        reveal(batch_named);
        <DriverListOf<L> as RequestStores>::lemma_units_named(x, batch, keeps, 0, g);
        reveal(units_named);
    }
}

} // verus!
