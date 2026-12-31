//! The order of a record's batched requests: each has a batch index, and the list is in the order
//! of the block table.
use super::rows::InvocationPart;
use vstd::prelude::*;

verus! {

/// The batched requests are in the order of the block table, so no two share a batch index.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn table_order(requests: Seq<InvocationPart>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < requests.len() ==> (#[trigger] requests[i]).batch_index < (
        #[trigger] requests[j]).batch_index
}

/// Decides `table_order`.
pub fn in_table_order(requests: &[InvocationPart]) -> (ok: bool)
    ensures
        ok == table_order(requests@),
{
    let mut i: usize = 1;
    while i < requests.len()
        invariant
            1 <= i,
            forall|a: int, b: int|
                0 <= a < b < i && b < requests@.len() ==> (#[trigger] requests@[a]).batch_index < (
                #[trigger] requests@[b]).batch_index,
        decreases requests@.len() - i,
    {
        if requests[i - 1].batch_index >= requests[i].batch_index {
            assert(!table_order(requests@)) by {
                assert(requests@[i - 1].batch_index >= requests@[i as int].batch_index);
            }
            return false;
        }
        i += 1;
    }
    true
}

} // verus!
