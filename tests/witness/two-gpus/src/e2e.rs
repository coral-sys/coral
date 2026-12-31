//! The run meets three of the premise sets of `theorem_e2e` (`coral-runtime-execution`,
//! `session/premises.rs`) at once: physical safety (`e2e_physical`) and serving (`e2e_serving`) at
//! its last record, and the reference link (`e2e_reference`). `e2e_premises` has the others.
use crate::deploy::*;
use crate::full::*;
use crate::instance::*;
use crate::reference::*;
use crate::serve_run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::premises::{e2e_physical, e2e_reference, e2e_serving};
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use crate::serve_trace::lemma_witness_first_entry;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::{cut, unfinished_serving};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{lemma_cut_whole, lemma_reachable_unfinished};
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// `e2e_physical` and `e2e_serving`'s run half at the last record follow from the seal and
/// `reachable`, for any deployment and finished run: a reachable run meets the live run's premise
/// there, and is its own cut.
proof fn lemma_physical_set(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        seal_data(d, pe),
        reachable(sem, d, r),
        r.invocations.len() > 0,
    ensures
        e2e_physical(d, r, (r.invocations.len() - 1) as nat),
        unfinished_serving(sem, d, r, (r.invocations.len() - 1) as nat),
        cut(r, (r.invocations.len() - 1) as nat) == r,
{
    reveal(e2e_physical);
    lemma_reachable_unfinished(sem, d, r);
    lemma_cut_whole(sem, d, r);
    reveal(unfinished_serving);
}

/// **One run meets the three sets together.** On the written-out two-GPU deployment and run, with
/// no premise, `theorem_e2e`'s sets for physical safety and serving at its last record, and for the
/// reference link, hold; the run cut there is the run; and the reference names every value, by the
/// two shape facts its second reference conclusion asks for.
pub proof fn lemma_run_e2e_sets()
    ensures
        ({
            let (d, r, sem, pe) = (
                wit_d(run_reference_graph(), run_split()),
                wit_run(),
                wit_sem(),
                run_env(),
            );
            let k = (r.invocations.len() - 1) as nat;
            &&& cut(r, k) == r
            &&& e2e_physical(d, r, k)
            &&& e2e_serving(pe, sem, d, r, k)
            &&& e2e_reference(pe, d) && exact_lens_all(pe.policy, d.reference_graph)
                && pad_slices_all(pe.policy, d.reference_graph, d.cert)
        }),
{
    reveal(e2e_serving);
    let (g1, p) = (run_reference_graph(), run_split());
    let (d, r, sem, pe) = (wit_d(g1, p), wit_run(), wit_sem(), run_env());
    lemma_witness_first_entry();
    lemma_run_serves();
    lemma_physical_set(pe, sem, d, r);
    lemma_run_exact_lens();
    lemma_run_pad_slices();
}

} // verus!
