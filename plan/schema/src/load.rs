//! The load step, for every model. A weight read at the current step would get a new name in
//! every record, so after the first record it would have no source. Instead every weight leaf sits
//! in a load stage: step 0 of a session is the load step, owned by no request, and every other step
//! has it as its parent on the load edge and reads weights through the window `1..2` on that edge.
//! One helper writes this for every model, so no model author does it by hand. Plain Rust and
//! untrusted, like the rest of a model's data: the model check compares the graph.
use crate::data::{GraphWire, OpKindWire, PickWire, StageWire};

/// The edge every step's load-step parent hangs on. Edge 0 stays the model's own chain.
pub const LOAD_EDGE: u64 = 1;

/// Why a graph could not take a load step.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LoadStepError {
    /// A node names an op spec the graph has no kind for.
    NoKind(u64),
    /// The graph already uses the load edge.
    EdgeTaken(u64),
    /// A node reads this weight at the ends of blocks. A weight has one value and no steps to
    /// choose from.
    Picked(u64),
}

/// `g` with a load stage: a new last stage that holds every weight leaf and emits nothing, every
/// weight leaf taken out of the other stages, and every read of a weight moved to the window `1..2`
/// on [`LOAD_EDGE`]. Returns the graph and the load stage's number.
pub fn with_load_step(g: GraphWire) -> Result<(GraphWire, u64), LoadStepError> {
    with_load_step_of(g, &[])
}

/// [`with_load_step`] of a graph whose nodes `made` the load step computes, each from weights
/// alone: they stand in the load stage beside the weights, read those at their own step, and every
/// other node reads them as it reads a weight.
pub fn with_load_step_of(
    mut g: GraphWire,
    made: &[u64],
) -> Result<(GraphWire, u64), LoadStepError> {
    let mut weights = vec![];
    for (i, n) in g.nodes.iter().enumerate() {
        match g.kinds.get(n.op as usize) {
            Some(_) if made.contains(&(i as u64)) => weights.push(i as u64),
            Some(OpKindWire::Weight) => weights.push(i as u64),
            Some(_) => {}
            None => return Err(LoadStepError::NoKind(i as u64)),
        }
        if let Some(inp) = n.inputs.iter().find(|inp| inp.edge == LOAD_EDGE) {
            return Err(LoadStepError::EdgeTaken(inp.source.base.0));
        }
    }
    for (_, n) in (0..).zip(&mut g.nodes).filter(|(i, _)| !made.contains(i)) {
        for inp in &mut n.inputs {
            if weights.contains(&inp.source.base.0) {
                if inp.pick != PickWire::Each {
                    return Err(LoadStepError::Picked(inp.source.base.0));
                }
                inp.edge = LOAD_EDGE;
                inp.lo = 1;
                inp.hi = Some(2);
            }
        }
    }
    for s in &mut g.stages {
        s.nodes.retain(|n| !weights.contains(n));
    }
    g.stages.push(StageWire {
        nodes: weights,
        outputs: vec![],
    });
    let stage = g.stages.len() as u64 - 1;
    Ok((g, stage))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{HistoryWire, InputWire, NodeIdWire, NodeWire, PickWire};
    use crate::ids::NodeIxWire;

    fn input(n: u64) -> InputWire {
        InputWire {
            source: NodeIdWire {
                base: NodeIxWire(n),
                sub: 0,
            },
            edge: 0,
            lo: 0,
            hi: Some(1),
            pick: PickWire::Each,
        }
    }

    /// Node 0 a client input, node 1 a weight, node 2 computed from both.
    fn graph() -> GraphWire {
        GraphWire {
            nodes: vec![
                NodeWire {
                    op: 0,
                    inputs: vec![],
                },
                NodeWire {
                    op: 1,
                    inputs: vec![],
                },
                NodeWire {
                    op: 2,
                    inputs: vec![input(0), input(1)],
                },
            ],
            kinds: vec![
                OpKindWire::ClientInput,
                OpKindWire::Weight,
                OpKindWire::Continuous,
            ],
            laws: vec![],
            parts: vec![],
            stages: vec![StageWire {
                nodes: vec![0, 1, 2],
                outputs: vec![2],
            }],
            lens: vec![1, 4, 4],
            hist: HistoryWire {
                pad: None,
                padded: vec![],
            },
        }
    }

    #[test]
    fn weights_move_to_the_load_stage_and_are_read_on_the_load_edge() {
        let (g, stage) = with_load_step(graph()).expect("load step");
        assert_eq!(stage, 1);
        assert_eq!(
            (g.stages[0].nodes.clone(), g.stages[0].outputs.clone()),
            (vec![0, 2], vec![2])
        );
        assert_eq!(
            (g.stages[1].nodes.clone(), g.stages[1].outputs.len()),
            (vec![1], 0)
        );
        let (x, w) = (&g.nodes[2].inputs[0], &g.nodes[2].inputs[1]);
        assert_eq!((x.edge, x.lo, x.hi), (0, 0, Some(1)));
        assert_eq!((w.edge, w.lo, w.hi), (LOAD_EDGE, 1, Some(2)));
    }

    /// A value that the load step makes of a weight stands beside it, reads it at its own step, and
    /// is read over the load edge.
    #[test]
    fn what_is_made_of_a_weight_at_the_load_stands_in_its_stage() {
        let mut g = graph();
        g.nodes.push(NodeWire {
            op: 2,
            inputs: vec![input(1)],
        });
        g.nodes.push(NodeWire {
            op: 2,
            inputs: vec![input(3)],
        });
        g.lens.extend([4, 4]);
        g.stages[0].nodes.extend([3, 4]);
        let (g, stage) = with_load_step_of(g, &[3]).expect("load step");
        assert_eq!(
            (
                g.stages[0].nodes.clone(),
                g.stages[stage as usize].nodes.clone()
            ),
            (vec![0, 2, 4], vec![1, 3])
        );
        let read = |n: usize| {
            (
                g.nodes[n].inputs[0].edge,
                g.nodes[n].inputs[0].lo,
                g.nodes[n].inputs[0].hi,
            )
        };
        assert_eq!(
            (read(3), read(4)),
            ((0, 0, Some(1)), (LOAD_EDGE, 1, Some(2)))
        );
    }

    #[test]
    fn a_graph_that_uses_the_load_edge_or_lacks_a_kind_is_refused() {
        let mut taken = graph();
        taken.nodes[2].inputs[0].edge = LOAD_EDGE;
        assert_eq!(
            with_load_step(taken).err(),
            Some(LoadStepError::EdgeTaken(0))
        );
        let mut kindless = graph();
        kindless.nodes[2].op = 9;
        assert_eq!(
            with_load_step(kindless).err(),
            Some(LoadStepError::NoKind(2))
        );
    }

    #[test]
    fn a_weight_read_at_the_ends_of_blocks_is_refused_and_a_value_is_not() {
        let mut weight = graph();
        weight.nodes[2].inputs[1].pick = PickWire::Ends(4);
        assert_eq!(with_load_step(weight).err(), Some(LoadStepError::Picked(1)));
        let mut value = graph();
        value.nodes[2].inputs[0].pick = PickWire::Ends(4);
        assert_eq!(
            with_load_step(value).map(|(g, _)| g.nodes[2].inputs[0].pick),
            Ok(PickWire::Ends(4))
        );
    }
}
