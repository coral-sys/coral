//! **What startup gives**: five premises of `theorem_e2e`, from what `VerifiedStartup::open` checks
//! and keeps: `env_matches`, `files_pinned`, `operator_graph_matches`, `weights_ok` and
//! `weights_from_checkpoint`. Each is a lemma here with no open premise of its own.
//! `VerifiedStartup::premises` (`session/startup_rows.rs`) calls them for the verified startup that
//! a session keeps, with the other premises that are fixed at startup. The run has the opened
//! weights and semantics.
//!
//! `env_matches` holds by the session's choice of semantics: the claim is stated at `sem_of(pe)`,
//! the deployment's own policy and codecs (`Sem` holds nothing else, and `theorem_e2e` is stated
//! for every `sem`). This moves no trust: that the kernels compute these meanings rests on
//! `device_ok` for the kernels that the target root declares, and on nothing in `env_matches`.
//!
//! The four weight premises are `weights_loaded` (`session/checkpoint.rs`), which
//! `lemma_opened_weights` derives from the `model_matches` of `verify_plan` and the checks of
//! `check_startup`. `check_weights` reads every weight byte once, and the proof adds no work at
//! startup. That the pins are those of the published checkpoint is left to the review of the target
//! (row `files_pinned`).
#[cfg(verus_keep_ghost)]
use super::checkpoint::weights_loaded;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use super::opened::{lemma_opened_weights, CheckedLoadPlan};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::loader::weights_from_checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::files_pinned;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::model::{operator_graph_matches, model_matches, weights_ok, ModelData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{env_matches, SemanticsEnv};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

/// The semantics at which the session states its claim: the deployment's own policy and codecs.
// verus-lint: allow(no-new-open-spec): the session's choice of semantics, which the claim reads as stated
pub open spec fn sem_of(pe: SemanticsEnv) -> Sem {
    Sem { policy: pe.policy, codecs: pe.codecs }
}

/// **`env_matches`, by the session's choice of semantics.**
pub proof fn lemma_startup_env(pe: SemanticsEnv)
    ensures
        env_matches(pe, sem_of(pe)),
{
}

/// **Three checkpoint premises, from startup, without a run**: the files are the pinned ones, the
/// deployment's graph is the model's, and each weight leaf has one row of its element count.
/// `model_matches` comes from `verify_plan` (`VerifiedDeployment::model_data`), and `o.checked`
/// from `check_startup` on the same model and plan data.
pub proof fn lemma_startup_checkpoint<F: CheckpointFormat, C: CodecList>(
    o: CheckedLoadPlan,
    m: ModelData,
    dd: DeploymentData,
    load: int,
    k: Checkpoint<F>,
)
    requires
        model_matches(m, dd),
        k.model == m,
        o.checked::<F, C>(m, dd, load, k.files, k.pins),
    ensures
        files_pinned(k.files, k.pins),
        operator_graph_matches(dd.den().reference_graph, m.graph.den()),
        weights_ok(m),
{
    // Any run that starts with the checked weights will do: these three conclusions do not read the
    // run.
    let r = Run { weights: o.weights(), ..arbitrary::<Run>() };
    lemma_opened_weights::<F, C>(o, m, dd, load, r, k);
    reveal(weights_loaded);
}

/// **The run's weights are the checkpoint's tensors**, for a run that starts with the weights
/// `check_startup` gave.
pub proof fn lemma_startup_weights<F: CheckpointFormat, C: CodecList>(
    o: CheckedLoadPlan,
    m: ModelData,
    dd: DeploymentData,
    load: int,
    k: Checkpoint<F>,
    r: Run,
)
    requires
        model_matches(m, dd),
        k.model == m,
        o.checked::<F, C>(m, dd, load, k.files, k.pins),
        r.weights == o.weights(),
    ensures
        weights_from_checkpoint::<F, C>(m, k.files, r.weights),
{
    lemma_opened_weights::<F, C>(o, m, dd, load, r, k);
    reveal(weights_loaded);
}

} // verus!
