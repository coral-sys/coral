//! What a certificate can say today and what it cannot, on true rewrites alone. A law replaces a
//! node by a graph over that node's own inputs. A rewrite that has to look through the node that it
//! reads is refused by the structure, before any law is asked, so no law from outside can bring it.
#![allow(
    clippy::result_large_err,
    reason = "a refusal carries what a user reads"
)]
use coral_graph_verifier::check_admissible;
use coral_graph_verifier::model_graph::refuse_node;
use coral_graph_ir::data::*;
use external_optimizer::RowTables;
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_graph_ir::refusal::GraphRefusal;
use external_graph::check;

const FOREIGN: &str =
    "law's input is neither the replaced node's nor a lower node of the law in the same step";
const UNREAD: &str = "law's value does not depend on an input of the replaced node";

/// A graph, and at most one node of it that a law replaces.
struct Case {
    graph: GraphData,
    policy: RowTables,
    rewrites: Vec<RewriteData>,
}

fn read(base: u64, sub: u64) -> InputData {
    InputData {
        source: NodeIdData {
            base: NodeIx(base),
            sub,
        },
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    }
}

/// A node that a law adds: its operator, the operator's words, what it reads and its length.
type Added<'a> = (&'a str, &'a [u64], &'a [(u64, u64)], u64);

impl Case {
    /// Leaves of these lengths, as nodes 0, 1 and on.
    fn over(leaves: &[u64]) -> Case {
        let graph = GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![StageData {
                nodes: vec![],
                outputs: vec![],
            }],
            lens: vec![],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        };
        let policy = RowTables {
            ops: vec![],
            laws: vec![],
            parts: vec![],
        };
        let mut c = Case {
            graph,
            policy,
            rewrites: vec![],
        };
        for (k, &len) in leaves.iter().enumerate() {
            let op = c.op("coral/weight", &[k as u64, len], OpKindData::Weight);
            c.push(op, vec![], len);
        }
        c
    }

    fn op(&mut self, id: &str, words: &[u64], kind: OpKindData) -> u64 {
        self.policy.ops.push(RegisteredSpec {
            id: id.to_string(),
            attributes: words.to_vec(),
        });
        self.graph.kinds.push(kind);
        self.policy.ops.len() as u64 - 1
    }

    fn push(&mut self, op: u64, inputs: Vec<InputData>, len: u64) -> u64 {
        let b = self.graph.nodes.len() as u64;
        self.graph.nodes.push(NodeData { op, inputs });
        self.graph.lens.push(len);
        self.graph.stages[0].nodes.push(b);
        self.graph.stages[0].outputs = vec![b];
        self.rewrites.push(RewriteData::Identity);
        b
    }

    /// A node that computes `id` of the nodes `reads`.
    fn node(&mut self, id: &str, words: &[u64], reads: &[u64], len: u64) -> u64 {
        let op = self.op(id, words, OpKindData::Continuous);
        self.push(op, reads.iter().map(|&b| read(b, 0)).collect(), len)
    }

    /// A law replaces node `b` by `nodes`: the first gives the value of `b`, and the others are
    /// numbered from 1. Each has its operator, its words, what it reads and its length.
    fn replace(&mut self, b: u64, nodes: &[Added<'_>]) {
        let (mut listed, mut lens) = (vec![], vec![]);
        for (sub, &(id, words, reads, len)) in nodes.iter().enumerate() {
            let op = self.op(id, words, OpKindData::Continuous);
            let at = NodeIdData {
                base: NodeIx(b),
                sub: sub as u64,
            };
            if sub > 0 {
                let of = NodeIdData {
                    base: NodeIx(b),
                    sub: 0,
                };
                lens.push((
                    at.clone(),
                    LenRuleData {
                        konst: len,
                        coeff: 0,
                        of,
                    },
                ));
            }
            listed.push((
                at,
                NodeData {
                    op,
                    inputs: reads.iter().map(|&(base, sub)| read(base, sub)).collect(),
                },
            ));
        }
        self.graph.laws.push(LawUseData {
            law: 0,
            node: b,
            nodes: listed,
            lens,
        });
        self.policy.laws.push(RegisteredSpec {
            id: "coral/partition".to_string(),
            attributes: vec![],
        });
        self.rewrites[b as usize] = RewriteData::ProvedLaw {
            law: 0,
            added: nodes.len() as u64 - 1,
        };
    }

    fn structure(&self) -> Result<(), GraphRefusal> {
        check_admissible(&self.graph, &self.rewrites, &mut 0)
    }

    fn checked(&self) -> Result<(), GraphRefusal> {
        check(&self.graph, &self.rewrites, &self.policy.lent())
    }

    /// The structure takes the law's row, and the one law that this library links says that it only
    /// splits. So all that is missing is a law, which a crate from outside may bring.
    fn waits_for_a_law_alone(&self) {
        assert_eq!(self.structure(), Ok(()));
        let cause = "partition: this law only splits";
        let refused =
            LibraryRefusal::LawRefused(SpecKind::Law, 0, "coral/partition".to_string(), cause);
        assert_eq!(self.checked(), Err(GraphRefusal::Library(refused)));
    }
}

/// `(a + b) + c`, by nodes 3 and 4.
fn two_sums() -> Case {
    let mut c = Case::over(&[4, 4, 4]);
    c.node("coral/add", &[4, 2, 0], &[0, 1], 4);
    c.node("coral/add", &[4, 2, 0], &[3, 2], 4);
    c
}

/// Two operators in one: `(a + b) + c` as one sum of three. Node 4 would have to read `a` and `b`,
/// which node 3 reads and not node 4. Clean twin: node 4 with its own two inputs exchanged.
#[test]
fn two_operators_cannot_become_one() {
    let mut c = two_sums();
    c.replace(
        4,
        &[("coral/add", &[4, 3, 0], &[(0, 0), (1, 0), (2, 0)], 4)],
    );
    assert_eq!(c.checked(), Err(refuse_node(FOREIGN, Some(NodeIx(4)), 0)));

    let mut c = two_sums();
    c.replace(4, &[("coral/add", &[4, 2, 0], &[(2, 0), (3, 0)], 4)]);
    c.waits_for_a_law_alone();
}

/// A stage holds what its nodes read in the same step. So a law that looks through a node could not
/// meet it in a stage without that node: the graph alone is refused, with no rewrite at all.
#[test]
fn a_stage_without_a_node_that_it_reads_is_refused() {
    let mut c = two_sums();
    assert_eq!(c.checked(), Ok(()));
    c.graph.stages[0].nodes.retain(|&b| b != 3);
    let cause = "stage reads a node outside it in the same step";
    assert_eq!(c.checked(), Err(refuse_node(cause, Some(NodeIx(4)), 0)));
}

/// An operator and the slice behind it change places: `slice(x W)` as `x slice(W)`, so that numbers
/// that nobody takes are not computed.
#[test]
fn a_slice_cannot_go_before_the_product_that_it_reads() {
    let mut c = Case::over(&[6, 24]);
    c.node("coral/matmul", &[1, 4, 6, 0], &[0, 1], 4);
    c.node("coral/slice", &[1, 4, 0, 3], &[2], 3);
    assert_eq!(c.checked(), Ok(()));
    let product = ("coral/matmul", &[1, 3, 6, 0][..], &[(0, 0), (3, 1)][..], 3);
    let rows = ("coral/slice", &[1, 24, 0, 18][..], &[(1, 0)][..], 18);
    c.replace(3, &[product, rows]);
    assert_eq!(c.checked(), Err(refuse_node(FOREIGN, Some(NodeIx(3)), 0)));
}

/// `y1 = a + b`, `y2 = a + b`, `z = y1 + y2`, by nodes 2, 3 and 4.
fn equal_nodes() -> Case {
    let mut c = Case::over(&[4, 4]);
    for reads in [[0, 1], [0, 1], [2, 3]] {
        c.node("coral/add", &[4, 2, 0], &reads, 4);
    }
    c
}

/// Two equal nodes are not shared: the reader may not read the one twice, since then nothing says
/// that the other has a value, and the second may not become a copy of the first.
#[test]
fn equal_nodes_cannot_be_shared() {
    let mut c = equal_nodes();
    assert_eq!(c.checked(), Ok(()));
    c.replace(4, &[("coral/add", &[4, 2, 0], &[(2, 0), (2, 0)], 4)]);
    assert_eq!(c.checked(), Err(refuse_node(UNREAD, Some(NodeIx(4)), 1)));

    let mut c = equal_nodes();
    c.replace(3, &[("coral/add", &[4, 1, 0], &[(2, 0)], 4)]);
    assert_eq!(c.checked(), Err(refuse_node(FOREIGN, Some(NodeIx(3)), 0)));
}

/// A node that nobody reads needs no rewrite: it stays in the graph, and a plan is asked for what
/// it reads and gives, not for every node.
#[test]
fn a_node_that_nobody_reads_stays_and_does_no_harm() {
    let mut c = two_sums();
    c.graph.stages[0].outputs = vec![3];
    assert_eq!(c.checked(), Ok(()));
}

/// Splitting twice, by the rows of the weight and by the numbers summed over: one law over the
/// product's own two inputs says it, and the structure takes it.
#[test]
fn a_product_split_both_ways_is_one_law() {
    let mut c = Case::over(&[4, 16]);
    c.node("coral/matmul", &[1, 4, 4, 0], &[0, 1], 4);
    c.replace(
        2,
        &[
            ("coral/concat", &[1, 2, 2], &[(2, 13), (2, 14)], 4),
            ("coral/slice", &[1, 4, 0, 2], &[(0, 0)], 2),
            ("coral/slice", &[1, 4, 2, 2], &[(0, 0)], 2),
            ("coral/slice", &[1, 16, 0, 8], &[(1, 0)], 8),
            ("coral/slice", &[1, 16, 8, 8], &[(1, 0)], 8),
            ("coral/slice", &[2, 4, 0, 2], &[(2, 3)], 4),
            ("coral/slice", &[2, 4, 2, 2], &[(2, 3)], 4),
            ("coral/slice", &[2, 4, 0, 2], &[(2, 4)], 4),
            ("coral/slice", &[2, 4, 2, 2], &[(2, 4)], 4),
            ("coral/matmul", &[1, 2, 2, 0], &[(2, 1), (2, 5)], 2),
            ("coral/matmul", &[1, 2, 2, 0], &[(2, 2), (2, 6)], 2),
            ("coral/matmul", &[1, 2, 2, 0], &[(2, 1), (2, 7)], 2),
            ("coral/matmul", &[1, 2, 2, 0], &[(2, 2), (2, 8)], 2),
            ("coral/add", &[2, 2, 0], &[(2, 9), (2, 10)], 2),
            ("coral/add", &[2, 2, 0], &[(2, 11), (2, 12)], 2),
        ],
    );
    c.waits_for_a_law_alone();
}
