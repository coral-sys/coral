//! An element of a port is still one point (`ports_single`) when a contract gets one more port.
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// With one more port, whose view has rank 3, every element is still one point.
pub proof fn lemma_ports_single_push(k: KernelContract, k2: KernelContract, args: Args, m: Mem)
    requires
        ports_single(k, args, m),
        k2.inputs.len() == k.inputs.len() + 1,
        forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] k2.inputs[p] == k.inputs[p],
        k2.inputs[k.inputs.len() as int].view.rank == 3,
    ensures
        ports_single(k2, args, m),
{
    assert forall|p: int| 0 <= p < k2.inputs.len() implies view_single(
        (#[trigger] k2.inputs[p]).view,
        args,
        m,
    ) by {
        if p < k.inputs.len() {
            reveal(ports_single);
            reveal(view_single);
            assert(k2.inputs[p] == k.inputs[p]);
        } else {
            lemma_view_single_plain(k2.inputs[p].view, args, m);
        }
    }
    lemma_ports_single_each(k2, args, m);
}

} // verus!
