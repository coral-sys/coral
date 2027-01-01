//! **One name, one kernel** (`names_apart`): a text calls a kernel by its name, so in one module a
//! name is that of one role and one body.
use super::fits::same_call;
use crate::calls::PinnedCall;
use coral_graph_ir::plugin::text::same_text;
use vstd::prelude::*;

verus! {

/// Kernels of one name are one kernel.
#[verifier::opaque]
pub open spec fn one_name_one_kernel(calls: Seq<PinnedCall>) -> bool {
    forall|k: int, j: int|
        0 <= k < calls.len() && 0 <= j < calls.len() && (#[trigger] calls[k]).name@ == (
        #[trigger] calls[j]).name@ ==> calls[k].kernel() == calls[j].kernel()
}

/// Whether kernels of one name are one kernel.
pub(crate) fn names_apart(calls: &[PinnedCall]) -> (r: bool)
    ensures
        r ==> one_name_one_kernel(calls@),
{
    let mut k: usize = 0;
    while k < calls.len()
        invariant
            k <= calls@.len(),
            forall|i: int, j: int|
                0 <= i < k && 0 <= j < calls@.len() && (#[trigger] calls@[i]).name@ == (
                #[trigger] calls@[j]).name@ ==> calls@[i].kernel() == calls@[j].kernel(),
        decreases calls@.len() - k,
    {
        let mut j: usize = 0;
        while j < calls.len()
            invariant
                j <= calls@.len(),
                k < calls@.len(),
                forall|i: int|
                    0 <= i < j && calls@[k as int].name@ == (#[trigger] calls@[i]).name@
                        ==> calls@[k as int].kernel() == calls@[i].kernel(),
            decreases calls@.len() - j,
        {
            if same_text(calls[k].name.as_str(), calls[j].name.as_str()) && !same_call(
                &calls[k],
                &calls[j],
            ) {
                return false;
            }
            j += 1;
        }
        k += 1;
    }
    proof {
        reveal(one_name_one_kernel);
    }
    true
}

} // verus!
