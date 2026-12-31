//! What a deployment is verified and served with ([`ServedLibrary`]): the bound of the plan
//! verifier, and through the session's own the bound of all above it.
use crate::stores::KeepsStores;
use coral_plan_ir::plugin::kernels::NamesKernels;
use coral_plan_ir::plugin::Library;
use vstd::prelude::*;

verus! {

/// **A library that a deployment is served with.** The checks of the kept values name their library
/// by it. Beside [`Library`] it says which kinds of state its deployments keep between records
/// ([`KeepsStores`]), and names the kernels of its target ([`NamesKernels`]). It is a type without
/// data, and threads may each ask it.
pub trait ServedLibrary: Library + KeepsStores + NamesKernels + Send + Sync + 'static {

}

impl<L: Library + KeepsStores + NamesKernels + Send + Sync + 'static> ServedLibrary for L {

}

} // verus!
