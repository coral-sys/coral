//! A static fact of a plan: only the invocation's upload writes a staged table
//! (`only_upload_writes`). The plan verifier checks it, and `staged_tables::lemma_staged_at`
//! (coral-theorems) reads it.
#![allow(unused_imports)]
use crate::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use crate::execution::memory::*;
use crate::execution::run::*;
use vstd::prelude::*;
verus! {

/// **Only the upload writes the table** (static, per plan): at every argument the frame admits and
/// every memory where its `int_pre` holds, every event of plan `q` but `(u0, j0)` writes no byte of
/// buffer `b`.
#[verifier::opaque]
pub open spec fn only_upload_writes(d: Deployment, q: nat, u0: int, j0: int, b: BufferId) -> bool {
    forall|u3: int, j3: int, args: Args, m: Mem|
        plan_event(d, q, u3, j3) && !(u3 == u0 && j3 == j0) && args_ok(d, q, args) && ints_hold(
            contract_of(d, q, u3).events[j3].int_pre,
            m,
            args,
        ) ==> (#[trigger] views_write_bytes(
            m,
            args,
            contract_of(d, q, u3).events[j3].writes,
        )).disjoint(buffer_bytes(args, d.plans[q as int].frame, b))
}

} // verus!
