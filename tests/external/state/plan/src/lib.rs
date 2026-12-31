//! Moves the reads of an earlier step in a graph further back ([`read_back`]).
#![forbid(unsafe_code)]
use coral_graph_ir::data::GraphData;

/// Every input that `g` reads one step back, on an edge other than `load`, is read from `lo` steps
/// back to the one before `hi` from now on. How many there are.
pub fn read_back(g: &mut GraphData, load: u64, (lo, hi): (u64, u64)) -> usize {
    let mut moved = 0;
    for input in g.nodes.iter_mut().flat_map(|n| n.inputs.iter_mut()) {
        if input.edge != load && input.lo == 1 && input.hi == Some(2) {
            (input.lo, input.hi) = (lo, Some(hi));
            moved += 1;
        }
    }
    moved
}
