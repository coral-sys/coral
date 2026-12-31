//! Building a model's reference graph and its operators together. A node names its operator by
//! index; each distinct (op id, words) pair is one entry of `PolicyWire.ops`, so the graph and the
//! policy cannot disagree on what a node computes.
use crate::data::{InputWire, NodeIdWire, NodeWire, OpKindWire, PickWire, RegisteredSpecWire};
use crate::ids::NodeIxWire;

/// Which steps an input reads: an edge and a window of steps back along it (the core's
/// `DepWindow`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reach {
    /// The current step only (`0..1`).
    Now,
    /// The step before only (`1..2`), and nothing at a request's first step. The source may be the
    /// node itself: a state that each step makes from the last one.
    Before,
    /// Every step from the root along this edge. A model's steps may follow one another on more
    /// than one: a prompt's words on one, and what is made behind them on another. On edge 0 with
    /// the current step it is [`Reach::Prefix`].
    Along {
        /// The edge.
        edge: u64,
        /// The current step is one of them (`0..None`), as in a causal prefix. Else they end before
        /// it (`1..None`), and there may be none: a prompt that a step reads and adds nothing to.
        own: bool,
    },
    /// The last so many steps, the current one among them (`0..Some(n)`), or all where there are
    /// fewer: a sliding window. At least 1.
    Last(u64),
    /// Every step of the reader's group, those behind it too, and before them the last so many
    /// steps, the current one among them; `None`: every step from the root. At least 1.
    Grouped(Option<u64>),
    /// Of every step from the root through the current one, those that end a block of so many,
    /// counted from the root (`0..None`, the core's `Ends`): what is kept once a block. There may
    /// be none. At least 2: a block of one step is [`Reach::Prefix`].
    Ends(u64),
    /// The step before, on [`FEED_EDGE`] (`1..2`): what it put out, read on the device.
    Fed,
    /// The step that holds an auxiliary input of the request, on this edge, an edge of that kind of
    /// value (`1..2`), and nothing at a step that uses none. That step is at a stage of its own,
    /// and its result is kept on the device until every step that uses it has read it.
    AuxiliaryInput(u64),
}

impl Reach {
    /// Every step from the root through the current one (`0..None`): a causal prefix.
    #[allow(
        non_upper_case_globals,
        reason = "a model's graph names it beside the variants, and a match takes it as one"
    )]
    pub const Prefix: Reach = Reach::Along { edge: 0, own: true };

    /// The read finds what many steps left, so each step's value is kept: a causal prefix, with or
    /// without the current step, a window of it, or the ends of its blocks.
    pub fn reads_many_steps(self) -> bool {
        matches!(
            self,
            Reach::Along { .. } | Reach::Last(_) | Reach::Grouped(_) | Reach::Ends(_)
        )
    }
}

/// The edge from a step to the one whose output it reads on the device. Edge 0 is the step chain
/// and edge 1 the load step's.
pub const FEED_EDGE: u64 = 2;

/// The core's op kinds, in a form that compares and copies (`OpKindWire` derives neither).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// A leaf whose value the client gives each step.
    ClientInput,
    /// A leaf whose value is a checkpoint tensor.
    Weight,
    /// A computed value that may be split or copied.
    Continuous,
    /// A computed value that may never be copied (a sampler).
    Discrete,
}

impl Kind {
    /// The plan data for this kind.
    pub fn data(self) -> OpKindWire {
        match self {
            Kind::ClientInput => OpKindWire::ClientInput,
            Kind::Weight => OpKindWire::Weight,
            Kind::Continuous => OpKindWire::Continuous,
            Kind::Discrete => OpKindWire::Discrete,
        }
    }
}

/// One operator: its id, its attributes and the kind the op's spec gives for them.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RegisteredOp {
    /// The op family's id, for example `coral/matmul`.
    pub id: String,
    /// Its attributes: numbers whose meaning the operator says.
    pub attributes: Vec<u64>,
    /// Its kind.
    pub kind: Kind,
}

/// One node as the builder sees it: the operator, the sources with their reach, the element count.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Node {
    /// The operator's index.
    pub op: usize,
    /// The sources, in input order.
    pub inputs: Vec<(NodeIxWire, Reach)>,
    /// The element count of the node's value.
    pub len: u64,
}

/// A model graph under construction. Nodes are added in an order where every source comes first,
/// and that order is the order a plan computes them in.
#[derive(Default, Clone, Debug)]
pub struct ModelGraph {
    /// The operators.
    pub ops: Vec<RegisteredOp>,
    /// The nodes.
    pub nodes: Vec<Node>,
    /// The nodes only an emitting step computes (a stage that emits nothing leaves them out).
    pub emitting: Vec<NodeIxWire>,
    /// The nodes that the load step computes, each an operator over one weight
    /// ([`ModelGraph::add_loaded_node`]): what a card holds of a weight that no operator of this
    /// graph reads cut.
    pub loaded: Vec<NodeIxWire>,
}

impl ModelGraph {
    /// The index of the operator (`id`, `words`), added if new. Two kinds for one pair is a builder
    /// bug, refused.
    pub fn op_index(&mut self, id: &str, words: &[u64], kind: Kind) -> Result<usize, String> {
        if let Some(i) = self
            .ops
            .iter()
            .position(|r| r.id == id && r.attributes == words)
        {
            if self.ops[i].kind == kind {
                return Ok(i);
            }
            return Err(format!("op row {id} {words:?} given two kinds"));
        }
        self.ops.push(RegisteredOp {
            id: id.to_string(),
            attributes: words.to_vec(),
            kind,
        });
        Ok(self.ops.len() - 1)
    }

    /// A new node computing `op` over `inputs`, with `len` elements. A source that is not yet a
    /// node is refused, but for [`Reach::Before`] the source may be the new node. A window of no
    /// step is refused.
    pub fn node(
        &mut self,
        op: usize,
        inputs: &[(NodeIxWire, Reach)],
        len: u64,
    ) -> Result<NodeIxWire, String> {
        let at = self.nodes.len() as u64;
        if op >= self.ops.len() {
            return Err(format!("node {at}: op row {op} does not exist"));
        }
        if let Some((s, _)) = inputs
            .iter()
            .find(|(s, r)| s.0 >= at + u64::from(*r == Reach::Before))
        {
            return Err(format!("node {at}: source {} is not an earlier node", s.0));
        }
        if let Some((s, _)) = inputs
            .iter()
            .find(|(_, r)| matches!(r, Reach::Last(0) | Reach::Grouped(Some(0))))
        {
            return Err(format!(
                "node {at}: it reads the last 0 steps of node {}, which is none",
                s.0
            ));
        }
        if let Some((s, r)) = inputs.iter().find(|(_, r)| matches!(r, Reach::Ends(0 | 1))) {
            return Err(format!(
                "node {at}: it reads node {} by {r:?}, which is no block of steps",
                s.0
            ));
        }
        self.nodes.push(Node {
            op,
            inputs: inputs.to_vec(),
            len,
        });
        Ok(NodeIxWire(at))
    }

    /// A new node that the load step computes: `op` over the weight `of`, with `len` elements. It
    /// is there for all steps, as a weight is, and none computes it. Refused: a source that is no
    /// weight.
    pub fn add_loaded_node(
        &mut self,
        op: usize,
        of: NodeIxWire,
        len: u64,
    ) -> Result<NodeIxWire, String> {
        if self.nodes.get(of.0 as usize).is_none() || self.kind(of) != Kind::Weight {
            return Err(format!(
                "node {} is no weight, and the load step has nothing else",
                of.0
            ));
        }
        let n = self.node(op, &[(of, Reach::Now)], len)?;
        self.loaded.push(n);
        Ok(n)
    }

    /// The node is a weight, or made of one by the load step: it lies on the cards from the load
    /// on.
    pub fn lasts(&self, n: NodeIxWire) -> bool {
        self.kind(n) == Kind::Weight || self.loaded.contains(&n)
    }

    /// Node `n` also reads the output `source` of the step before. The source may come later in the
    /// graph: it is another step's.
    pub fn read_fed(&mut self, n: NodeIxWire, source: NodeIxWire) -> Result<(), String> {
        let nodes = self.nodes.len();
        match self.nodes.get_mut(n.0 as usize) {
            Some(node) if source.0 < nodes as u64 => node.inputs.push((source, Reach::Fed)),
            _ => {
                return Err(format!(
                    "no edge from node {} to node {}: the graph has {nodes} nodes",
                    n.0, source.0
                ))
            }
        }
        Ok(())
    }

    /// Node `n` also reads `source` of the step that holds an auxiliary input of the request, on
    /// `edge`. The source may come later in the graph: it is another step's.
    pub fn read_aux_input(
        &mut self,
        n: NodeIxWire,
        source: NodeIxWire,
        edge: u64,
    ) -> Result<(), String> {
        let nodes = self.nodes.len();
        match self.nodes.get_mut(n.0 as usize) {
            Some(node) if source.0 < nodes as u64 => {
                node.inputs.push((source, Reach::AuxiliaryInput(edge)))
            }
            _ => {
                return Err(format!(
                    "no edge from node {} to node {}: the graph has {nodes} nodes",
                    n.0, source.0
                ))
            }
        }
        Ok(())
    }

    /// The nodes whose value some node reads of a step that holds the auxiliary inputs of a
    /// request.
    pub fn aux_inputs(&self) -> Vec<NodeIxWire> {
        self.read_over(|r| matches!(r, Reach::AuxiliaryInput(_)))
    }

    /// The nodes whose value some node reads from the step before, on the device.
    pub fn fed(&self) -> Vec<NodeIxWire> {
        self.read_over(|r| r == Reach::Fed)
    }

    /// Whether there is such a node.
    pub fn feeds(&self) -> bool {
        let mut inputs = self.nodes.iter().flat_map(|n| &n.inputs);
        inputs.any(|(_, r)| *r == Reach::Fed)
    }

    /// The node's kind.
    pub fn kind(&self, n: NodeIxWire) -> Kind {
        self.ops[self.nodes[n.0 as usize].op].kind
    }

    /// The nodes that a step computes (neither a client input nor what lasts from the load on), in
    /// graph order.
    pub fn computed(&self) -> Vec<NodeIxWire> {
        (0..self.nodes.len() as u64)
            .map(NodeIxWire)
            .filter(|n| self.kind(*n) != Kind::ClientInput && !self.lasts(*n))
            .collect()
    }

    /// The nodes some input reads over many steps ([`Reach::reads_many_steps`]): every step's value
    /// must outlive it.
    pub fn nodes_read_over_steps(&self) -> Vec<NodeIxWire> {
        self.read_over(Reach::reads_many_steps)
    }

    /// How the kept node `n` is read by later steps: `Some(k)` where every reader takes the ends of
    /// blocks of `k` steps, so that only those need a place; `None` where they read each step.
    ///
    /// # Errors
    /// Readers of both kinds, or of blocks of two sizes: one value is kept in one way.
    pub fn block_ends_read(&self, n: NodeIxWire) -> Result<Option<u64>, String> {
        let inputs = self.nodes.iter().flat_map(|node| &node.inputs);
        let mut of =
            inputs
                .filter(|(s, r)| *s == n && r.reads_many_steps())
                .map(|(_, r)| match r {
                    Reach::Ends(k) => Some(*k),
                    _ => None,
                });
        let first = of.next().flatten();
        match of.find(|other| *other != first) {
            Some(other) => Err(format!(
                "node {}: read by blocks of {first:?} and of {other:?}",
                n.0
            )),
            None => Ok(first),
        }
    }

    /// The nodes some input reads one step back: the last step's value must outlive it.
    pub fn carried(&self) -> Vec<NodeIxWire> {
        self.read_over(|r| r == Reach::Before)
    }

    /// The nodes some input reads with such a reach, each once, in graph order.
    fn read_over(&self, such: impl Fn(Reach) -> bool) -> Vec<NodeIxWire> {
        let inputs = self.nodes.iter().flat_map(|n| &n.inputs);
        let mut read: Vec<NodeIxWire> = inputs.filter(|(_, r)| such(*r)).map(|(s, _)| *s).collect();
        read.sort_by_key(|n| n.0);
        read.dedup();
        read
    }

    /// The operators as `PolicyWire.ops`.
    pub fn registered_specs(&self) -> Vec<RegisteredSpecWire> {
        self.ops
            .iter()
            .map(|r| RegisteredSpecWire {
                id: r.id.clone(),
                attributes: r.attributes.clone(),
            })
            .collect()
    }

    /// The kinds, one per operator, as `GraphWire.kinds`.
    pub fn kinds(&self) -> Vec<OpKindWire> {
        self.ops.iter().map(|r| r.kind.data()).collect()
    }

    /// The nodes as `GraphWire.nodes`: every input on edge 0, but for [`Reach::Fed`],
    /// [`Reach::Along`] and [`Reach::AuxiliaryInput`].
    pub fn node_data(&self) -> Vec<NodeWire> {
        self.nodes
            .iter()
            .map(|n| NodeWire {
                op: n.op as u64,
                inputs: n
                    .inputs
                    .iter()
                    .map(|(s, r)| {
                        let pick = match r {
                            Reach::Ends(k) => PickWire::Ends(*k),
                            Reach::Grouped(_) => PickWire::Group,
                            _ => PickWire::Each,
                        };
                        let (edge, lo, hi) = match r {
                            Reach::Now => (0, 0, Some(1)),
                            Reach::Before => (0, 1, Some(2)),
                            Reach::Ends(_) => (0, 0, None),
                            Reach::Along { edge, own } => (*edge, u64::from(!own), None),
                            Reach::Last(n) => (0, 0, Some(*n)),
                            Reach::Grouped(back) => (0, 0, *back),
                            Reach::Fed => (FEED_EDGE, 1, Some(2)),
                            Reach::AuxiliaryInput(edge) => (*edge, 1, Some(2)),
                        };
                        InputWire {
                            source: NodeIdWire { base: *s, sub: 0 },
                            edge,
                            lo,
                            hi,
                            pick,
                        }
                    })
                    .collect(),
            })
            .collect()
    }

    /// The element counts, one per node, as `GraphWire.lens`.
    pub fn lens(&self) -> Vec<u64> {
        self.nodes.iter().map(|n| n.len).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_shared_and_kinds_must_agree() {
        let mut g = ModelGraph::default();
        let a = g.op_index("t/add", &[2], Kind::Continuous).expect("new");
        assert_eq!(g.op_index("t/add", &[2], Kind::Continuous), Ok(a));
        assert_ne!(g.op_index("t/add", &[3], Kind::Continuous), Ok(a));
        assert!(g.op_index("t/add", &[2], Kind::Discrete).is_err());
    }

    #[test]
    fn a_source_must_come_first_and_kept_values_are_found() {
        let mut g = ModelGraph::default();
        let x = g.op_index("t/in", &[], Kind::ClientInput).expect("row");
        let f = g.op_index("t/f", &[], Kind::Continuous).expect("row");
        let a = g.node(x, &[], 4).expect("leaf");
        assert!(g.node(f, &[(NodeIxWire(5), Reach::Now)], 4).is_err());
        let b = g.node(f, &[(a, Reach::Now)], 4).expect("node");
        let c = g
            .node(f, &[(b, Reach::Prefix), (a, Reach::Now)], 4)
            .expect("node");
        assert_eq!(g.computed(), vec![b, c]);
        assert_eq!((g.nodes_read_over_steps(), g.carried()), (vec![b], vec![]));
        assert_eq!(g.node_data()[2].inputs[0].hi, None);
        assert_eq!(g.node_data()[2].inputs[1].hi, Some(1));
    }

    /// **Every step along the edge that is named, with the reader's own or without it**: `0..None`
    /// or `1..None`. Two edges give two reads, and the causal prefix is the one along edge 0. A
    /// value read so is kept, and is not one that is read one step back.
    #[test]
    fn the_steps_along_an_edge_are_read_with_the_own_one_or_without() {
        let mut g = ModelGraph::default();
        let x = g.op_index("t/in", &[], Kind::ClientInput).expect("row");
        let f = g.op_index("t/f", &[], Kind::Continuous).expect("row");
        let a = g.node(x, &[], 4).expect("leaf");
        let along = |edge, own| Reach::Along { edge, own };
        let reads = [
            along(2, false),
            along(5, false),
            along(2, true),
            Reach::Prefix,
        ];
        g.node(f, &reads.map(|r| (a, r)), 4).expect("node");
        let windows: Vec<_> = g.node_data()[1]
            .inputs
            .iter()
            .map(|i| (i.edge, i.lo, i.hi, i.pick))
            .collect();
        assert_eq!(Reach::Prefix, along(0, true));
        assert_eq!(
            windows,
            [
                (2, 1, None, PickWire::Each),
                (5, 1, None, PickWire::Each),
                (2, 0, None, PickWire::Each),
                (0, 0, None, PickWire::Each)
            ]
        );
        assert_eq!((g.nodes_read_over_steps(), g.carried()), (vec![a], vec![]));
    }

    /// The ends of blocks are read from the root on, and the pick says which; a value read so is
    /// kept. A block of no step or of one is refused.
    #[test]
    fn the_ends_of_blocks_are_a_pick_of_every_step() {
        let mut g = ModelGraph::default();
        let x = g.op_index("t/in", &[], Kind::ClientInput).expect("row");
        let f = g.op_index("t/f", &[], Kind::Continuous).expect("row");
        let a = g.node(x, &[], 4).expect("leaf");
        for k in [0, 1] {
            assert!(g
                .node(f, &[(a, Reach::Ends(k))], 4)
                .is_err_and(|e| e.contains("no block of steps")));
        }
        g.node(f, &[(a, Reach::Ends(8)), (a, Reach::Now)], 4)
            .expect("node");
        assert_eq!(
            (g.nodes_read_over_steps(), g.block_ends_read(a)),
            (vec![a], Ok(Some(8)))
        );
        let read = &g.node_data()[1].inputs;
        assert_eq!(
            (read[0].edge, read[0].lo, read[0].hi, read[0].pick),
            (0, 0, None, PickWire::Ends(8))
        );
        assert_eq!(read[1].pick, PickWire::Each);
        // The same reader again changes nothing; one of blocks of another size, or of every step,
        // does.
        g.node(f, &[(a, Reach::Ends(8))], 4).expect("node");
        assert_eq!(g.block_ends_read(a), Ok(Some(8)));
        for other in [Reach::Ends(4), Reach::Prefix, Reach::Last(3)] {
            let mut two = g.clone();
            two.node(f, &[(a, other)], 4).expect("node");
            assert!(
                two.block_ends_read(a).is_err_and(|e| e.contains("node 0")),
                "{other:?}"
            );
        }
    }

    /// The number is the first distance that is left out. A value read by a window is kept as one
    /// that every step reads; a window of no step is refused, and so is one over a later node.
    #[test]
    fn a_window_reads_the_last_steps_and_keeps_them() {
        let mut g = ModelGraph::default();
        let x = g.op_index("t/in", &[], Kind::ClientInput).expect("row");
        let f = g.op_index("t/f", &[], Kind::Continuous).expect("row");
        let a = g.node(x, &[], 4).expect("leaf");
        let b = g.node(f, &[(a, Reach::Now)], 4).expect("node");
        assert!(g
            .node(f, &[(b, Reach::Last(0))], 4)
            .is_err_and(|e| e.contains("the last 0 steps of node 1")));
        assert!(
            g.node(f, &[(NodeIxWire(2), Reach::Last(3))], 4).is_err(),
            "itself"
        );
        g.node(f, &[(b, Reach::Last(3)), (a, Reach::Prefix)], 4)
            .expect("node");
        assert_eq!(
            (g.nodes_read_over_steps(), g.carried(), g.fed()),
            (vec![a, b], vec![], vec![])
        );
        let read = &g.node_data()[2].inputs[0];
        assert_eq!(
            (read.source.base, read.edge, read.lo, read.hi),
            (b, 0, 0, Some(3))
        );
    }

    #[test]
    fn a_node_may_read_a_later_node_of_the_step_before() {
        let mut g = ModelGraph::default();
        let x = g.op_index("t/in", &[], Kind::ClientInput).expect("row");
        let f = g.op_index("t/f", &[], Kind::Continuous).expect("row");
        let a = g.node(x, &[], 1).expect("leaf");
        let join = g.node(f, &[(a, Reach::Now)], 1).expect("node");
        let out = g.node(f, &[(join, Reach::Now)], 1).expect("node");
        assert!(g.fed().is_empty());
        g.read_fed(join, out).expect("both are nodes");
        // It is another step's value: no state of the request keeps it.
        assert_eq!((g.fed(), g.nodes_read_over_steps()), (vec![out], vec![]));
        let read = &g.node_data()[1].inputs[1];
        assert_eq!(
            (read.source.base, read.edge, read.lo, read.hi),
            (out, FEED_EDGE, 1, Some(2))
        );
        assert!(
            g.read_fed(join, NodeIxWire(3)).is_err() && g.read_fed(NodeIxWire(3), out).is_err()
        );
    }

    /// A state reads itself one step back. No node reads itself in the same step or over all steps,
    /// and none reads a later one.
    #[test]
    fn a_node_may_read_its_own_value_of_the_step_before() {
        let mut g = ModelGraph::default();
        let x = g.op_index("t/in", &[], Kind::ClientInput).expect("row");
        let f = g.op_index("t/step", &[], Kind::Continuous).expect("row");
        let a = g.node(x, &[], 4).expect("leaf");
        let itself = NodeIxWire(1);
        for r in [Reach::Now, Reach::Prefix] {
            assert!(g.node(f, &[(itself, r)], 4).is_err(), "{r:?}");
        }
        assert!(
            g.node(f, &[(NodeIxWire(2), Reach::Before)], 4).is_err(),
            "a later node"
        );
        let state = g
            .node(f, &[(itself, Reach::Before), (a, Reach::Now)], 4)
            .expect("a state");
        assert_eq!(
            (state, g.carried(), g.nodes_read_over_steps()),
            (itself, vec![itself], vec![])
        );
        let read = &g.node_data()[1].inputs;
        assert_eq!(
            (read[0].source.base, read[0].lo, read[0].hi),
            (itself, 1, Some(2))
        );
        assert_eq!((read[1].lo, read[1].hi), (0, Some(1)));
    }
}
