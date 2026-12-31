//! **Which inputs of a model's graph read whole groups** (`Pick::Group`), for a startup whose step
//! rule does not say what a group is.
//!
//! Which places of a request belong together is the request's word. Where a session does not take
//! it from there, a server could say of half a picture that it is a whole group, and no statement
//! about the run would notice. So a session of a rule that does not say it opens on no graph with
//! such an input, and names the input.
use coral_graph_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// An input of the model's graph that reads its step's whole group.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GroupInput {
    /// The node.
    pub node: usize,
    /// Which of its inputs.
    pub input: usize,
}

/// No input of `g` reads its step's whole group, on any edge.
#[verifier::opaque]
pub open spec fn no_group_read(g: OperatorGraph) -> bool {
    forall|e: EdgeId| !#[trigger] reads_group(g, e)
}

/// Input `i` of node `b` reads each step of its range, or those that end blocks.
spec fn apart(g: GraphData, b: int, i: int) -> bool {
    !(g.nodes@[b].inputs@[i].pick is Group)
}

/// Where no input in the data picks a group, none of the graph does.
proof fn lemma_no_group_read(g: GraphData)
    requires
        forall|b: int, i: int|
            0 <= b < g.nodes@.len() && 0 <= i < g.nodes@[b].inputs@.len() ==> #[trigger] apart(
                g,
                b,
                i,
            ),
    ensures
        no_group_read(g.den()),
{
    reveal(no_group_read);
    reveal(reads_group);
    reveal(GraphData::den);
    let d = g.den();
    assert forall|e: EdgeId| !#[trigger] reads_group(d, e) by {
        if reads_group(d, e) {
            let (n, i) = choose|n: GraphNodeId, i: int|
                #![trigger d.nodes[n].inputs[i]]
                d.nodes.contains_key(n) && 0 <= i < d.nodes[n].inputs.len()
                    && d.nodes[n].inputs[i].window.pick is Group && d.nodes[n].inputs[i].window.edge
                    == e;
            assert(d.nodes[n].inputs[i] == g.nodes@[n.base as int].inputs@[i].den());
            assert(apart(g, n.base as int, i));
        }
    }
}

/// **`no_group_read` of the model's graph**, or the first input against it. Linear in the graph's
/// inputs, once at the start.
pub fn check_no_group_read(g: &GraphData) -> (r: Result<(), GroupInput>)
    ensures
        r is Ok ==> no_group_read(g.den()),
{
    let mut b: usize = 0;
    while b < g.nodes.len()
        invariant
            b <= g.nodes@.len(),
            forall|x: int, i: int|
                0 <= x < b && 0 <= i < g.nodes@[x].inputs@.len() ==> #[trigger] apart(*g, x, i),
        decreases g.nodes@.len() - b,
    {
        let inputs = &g.nodes[b].inputs;
        let mut i: usize = 0;
        while i < inputs.len()
            invariant
                b < g.nodes@.len(),
                inputs@ == g.nodes@[b as int].inputs@,
                i <= inputs@.len(),
                forall|y: int| 0 <= y < i ==> #[trigger] apart(*g, b as int, y),
            decreases inputs@.len() - i,
        {
            if matches!(inputs[i].pick, PickData::Group) {
                return Err(GroupInput { node: b, input: i });
            }
            assert(apart(*g, b as int, i as int));
            i += 1;
        }
        b += 1;
    }
    proof {
        lemma_no_group_read(*g);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_graph_ir::ids::NodeIx;

    /// Two nodes that read the one before them, the second over the picks `picks`.
    fn graph(picks: &[PickData]) -> GraphData {
        let read = |pick: &PickData| InputData {
            source: NodeIdData {
                base: NodeIx(0),
                sub: 0,
            },
            edge: 0,
            lo: 0,
            hi: None,
            pick: *pick,
        };
        let node = |picks: &[PickData]| NodeData {
            op: 0,
            inputs: picks.iter().map(read).collect(),
        };
        GraphData {
            nodes: vec![node(&[PickData::Each]), node(picks)],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        }
    }

    /// The first input that reads a whole group is named; each step, and the ends of blocks, are no
    /// group.
    #[test]
    fn an_input_that_reads_a_group_is_named() {
        assert_eq!(
            check_no_group_read(&graph(&[PickData::Each, PickData::Ends(4)])),
            Ok(())
        );
        let found =
            check_no_group_read(&graph(&[PickData::Each, PickData::Group, PickData::Group]));
        assert_eq!(found, Err(GroupInput { node: 1, input: 1 }));
    }
}
