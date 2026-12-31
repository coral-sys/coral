//! A proof about a graph using only the SDK and Verus.
#![forbid(unsafe_code)]

#[cfg(verus_keep_ghost)]
use coral::proof::eval::lemma_ext_pos;
#[cfg(verus_keep_ghost)]
use coral::spec::graph::GraphNode;
#[cfg(verus_keep_ghost)]
use coral::spec::preservation::ext_pos;
use vstd::prelude::*;

verus! {

/// Looking up an input by value can change its position if two ports read the same input.
/// The returned port is in bounds and still reads the requested input.
pub proof fn lookup_preserves_input(node: GraphNode, port: int)
    requires
        0 <= port < node.inputs.len(),
    ensures
        ext_pos(node, node.inputs[port]) matches Some(found) && 0 <= found < node.inputs.len()
            && node.inputs[found] == node.inputs[port],
{
    let input = node.inputs[port];
    assert(exists|i: int| 0 <= i < node.inputs.len() && node.inputs[i] == input) by {
        assert(node.inputs[port] == input);
    }
    lemma_ext_pos(node, input);
}

} // verus!
