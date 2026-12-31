//! A rewritten graph against its reference graph, for who has no plan: [`check_rewrites`].
//!
//! `check_admissible` asks that the certificate is well formed: each rewrite names a use in the
//! graph's own tables, and every length and every reader fits. It believes the uses. Whether a use
//! is true is a question to the laws, and `check_graph_specs` puts it. Only both together give the
//! core's `certificate_admissible`.
use crate::certificate::check_admissible;
use coral_graph_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
use coral_graph_ir::plugin::law::LawList;
use coral_graph_ir::plugin::specs::{check_graph_specs, GraphSpecs};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::specs::op_specs_ok;
use coral_graph_ir::plugin::op::OpList;
use coral_graph_ir::refusal::GraphRefusal;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::certificate_admissible;
use vstd::prelude::*;

verus! {

/// **The rewrites `rewrites` of the graph `reference` are well formed, and every law that they use
/// is true**, with the operators `O` and the laws `L`. `specs` says which operator and which law
/// each use in the graph's tables is. The first refusal is returned; `steps` counts the work.
///
/// Proved of an accepted one: the core's `certificate_admissible`, from which
/// `lemma_rewrites_keep_reference` (coral-theorems) gives that the rewritten graph computes the
/// values of `reference`; and that each operator of the graph is one of `O` that takes its words.
/// It is said under the meaning that `O` gives the operators.
///
/// The caller still has to know: that `reference` is the graph of the model and `specs` names the
/// operators that the model means; that an operator in `O` means what its name says; and that the
/// lengths in `reference` are right, which `lemma_reference_names_full` asks for. Nothing is said
/// of a plan, a kernel or a run.
pub fn check_rewrites<O: OpList, L: LawList<O>>(
    reference: &GraphData,
    rewrites: &[RewriteData],
    specs: &GraphSpecs,
    steps: &mut u64,
) -> (r: Result<(), GraphRefusal>)
    ensures
        r is Ok ==> certificate_admissible(
            reference.den(),
            cert_den(rewrites@),
            operator_semantics_of::<O>(specs.ops@),
        ) && op_specs_ok::<O>(specs.ops@, *reference),
{
    check_admissible(reference, rewrites, steps)?;
    match check_graph_specs::<O, L>(specs, reference) {
        Ok(()) => Ok(()),
        Err(e) => Err(GraphRefusal::Library(e)),
    }
}

} // verus!
