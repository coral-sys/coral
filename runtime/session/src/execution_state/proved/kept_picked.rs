//! **What a record's exit facts name at its end** (`writer_says`): each that names the record's own
//! token rows, at a place that no word names, reads its row off the pick table in the record's
//! inbox, which holds its words to the record's end, or, in a plan without such a table, output `i`
//! is row `i` itself. `readouts_backed` shows it of the outputs that the host reads; this is the
//! same of every such fact.
#[cfg(verus_keep_ghost)]
use super::{readouts_backed::lemma_own_rows, serving_names::serving_at};
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
use coral_runtime_execution::session::kept_outputs_run::KeptOutputsRun;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::kept_outputs_run::writer_says;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::kept_before::keeps_at;
use vstd::prelude::*;

verus! {

/// The session's records, as far as the kept outputs go.
pub(super) open spec fn kept_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>) -> KeptOutputsRun {
    let p = s.path.view();
    KeptOutputsRun {
        kinds: s.kinds@,
        keeps: keeps_at(p.lists.2, p.opened.0.spec_plans()),
        key_params: p.opened.1.keys.parts,
    }
}

/// **Each finished record of the session says it.**
pub(super) proof fn lemma_writer_says<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, m: int)
    requires
        serving_at(s, w, k, ck),
        0 <= m <= k,
    ensures
        writer_says(w.d, w.r, kept_run(s), m),
{
    reveal(writer_says);
    match s.kinds@[m] {
        SubmittedAs::Tokens(b) => {
            lemma_own_rows(s, w, k, ck, m, b);
        },
        _ => {},
    }
}

} // verus!
