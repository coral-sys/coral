//! What the path keeps, and its own lines (`lemma_path_of_run`, `lemma_path_lines`). Both
//! are of the path alone: `session/path/run_half.rs` and `session/path/groups.rs` of
//! `coral-runtime-execution` prove what they rest on, and here the session is opened.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::steps::lines::read_at;
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::staging_order_facts::staging_order_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_record_facts::record_physical_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::log_order_facts::log_order_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::run_half::lemma_path_holds;
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::open_rules;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

/// **What a path keeps gives what it says of each of its runs.** So a call has to show only
/// `path_state`.
pub(crate) proof fn lemma_path_of_run<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_state(p, d),
        is_run_of_path(p, d, r),
    ensures
        path_holds(p, d, r),
{
    lemma_path_holds(p, d, r);
}

/// The path's own lines: the homes, their memory and the logged names.
pub(in crate::execution_state) proof fn lemma_path_lines<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
        staging_order_facts(s.session(), w.d, w.r),
        record_physical_facts(s.session(), w.d, w.r),
        log_order_facts(s.session(), w.r),
    ensures
        open_rules(s.session(), w.d, w.r),
{
    let p = s.path.view();
    assert(path_holds(p, w.d, w.r)) by {
        assert(s.run_holds(w));
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p, w.d, w.r);
    lemma_state(p, w.d);
    reveal(open_rules);
}

} // verus!
