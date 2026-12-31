//! **Retained inputs of a running session (`CheckedExecution::retained_inputs`)**: every
//! non-ingress `Stores` entry fact of the collected run `read_run(t, w).r` is sourced point by
//! point (`points_sourced`), for every run `w` that the session's trace `t` allows, under
//! `execution_assumptions` and `kernel_assumption` on the full run `w.r`.
//!
//! It is a proof-only companion on [`CheckedExecution`], so a user has to supply no private session
//! invariant, and `release_claim` and `claimed_by_any` do not contain it.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo strips what reads them")
)]
use super::super::checked_execution::CheckedExecution;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::points::lemma_reachable_points_sourced;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{execution_assumptions, kernel_assumption, run_of};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::read_run;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::shown;
use coral_spec::execution::session::PinnedFiles;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::points::points_sourced;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{arrives, entry_of, is_ingress_assert};
use vstd::prelude::*;

verus! {

/// For any run `w` compatible with the session's trace at `pins`, under `execution_assumptions` and
/// `kernel_assumption` on the full run `w.r`, every non-ingress `Stores` entry fact of the
/// collected run `read_run(t, w).r` is sourced point by point (`points_sourced`).
proof fn lemma_retained_inputs_sourced<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds(),
        startup_facts(s, checkpoint_of(s)),
        run_of(s.trace(pins), w),
        execution_assumptions(s.trace(pins), w.r),
        kernel_assumption(s.trace(pins), w.r),
    ensures
        ({
            let t = s.trace(pins);
            let d = t.opened.d;
            let r = read_run(t, w).r;
            forall|k: int, x: int|
                0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && entry_of(
                    d,
                    r,
                    k,
                )[x] is Stores && !(is_ingress_assert(d, entry_of(d, r, k)[x]) && arrives(
                    d,
                    r,
                    k,
                    entry_of(d, r, k)[x],
                )) ==> #[trigger] points_sourced(d, r, k, x)
        }),
{
    let t = s.trace(pins);
    let d = t.opened.d;
    let r = read_run(t, w).r;
    super::shown::lemma_shown(s, pins, w);
    reveal(shown);
    assert forall|k: int, x: int|
        0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && entry_of(
            d,
            r,
            k,
        )[x] is Stores && !(is_ingress_assert(d, entry_of(d, r, k)[x]) && arrives(
            d,
            r,
            k,
            entry_of(d, r, k)[x],
        )) implies #[trigger] points_sourced(d, r, k, x) by {
        lemma_reachable_points_sourced(t.opened.sem, d, r, k, x);
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **Retained inputs of the session's collected run**: for any `pins` and compatible run `w`
    /// (`run_of`) whose full run satisfies `execution_assumptions` and `kernel_assumption`, every
    /// non-ingress `Stores` entry fact of `read_run(t, w).r` is sourced point by point
    /// (`points_sourced`).
    ///
    /// No private session invariant is required. No runtime effect.
    pub fn retained_inputs(&self)
        ensures
            forall|pins: PinnedFiles, w: Served| #[trigger]
                run_of(self.execution_state().trace(pins), w) && execution_assumptions(
                    self.execution_state().trace(pins),
                    w.r,
                ) && kernel_assumption(self.execution_state().trace(pins), w.r) ==> ({
                    let t = self.execution_state().trace(pins);
                    let d = t.opened.d;
                    let r = read_run(t, w).r;
                    forall|k: int, x: int|
                        0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len()
                            && entry_of(d, r, k)[x] is Stores && !(is_ingress_assert(
                            d,
                            entry_of(d, r, k)[x],
                        ) && arrives(d, r, k, entry_of(d, r, k)[x])) ==> #[trigger] points_sourced(
                            d,
                            r,
                            k,
                            x,
                        )
                }),
    {
        let state = self.state_ref();
        startup_known(state);
        proof {
            assert forall|pins: PinnedFiles, w: Served| #[trigger]
                run_of(state.trace(pins), w) && execution_assumptions(state.trace(pins), w.r)
                    && kernel_assumption(state.trace(pins), w.r) implies ({
                let t = state.trace(pins);
                let d = t.opened.d;
                let r = read_run(t, w).r;
                forall|k: int, x: int|
                    0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && entry_of(
                        d,
                        r,
                        k,
                    )[x] is Stores && !(is_ingress_assert(d, entry_of(d, r, k)[x]) && arrives(
                        d,
                        r,
                        k,
                        entry_of(d, r, k)[x],
                    )) ==> #[trigger] points_sourced(d, r, k, x)
            }) by {
                lemma_retained_inputs_sourced(*state, pins, w);
            }
        }
    }
}

} // verus!
