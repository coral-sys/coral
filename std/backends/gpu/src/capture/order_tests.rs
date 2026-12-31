//! The check on graphs as the vendors make them, one fault at a time: each refusal names its own
//! rule.
use super::super::heights;
use super::*;

const SHAPE: LaunchShape = LaunchShape {
    func: 7,
    grid: [4, 1, 1],
    block: [64, 1, 1],
    shared: 0,
};

fn ours(params: &[u8]) -> GraphCall {
    GraphCall::Kernel {
        launch: SHAPE,
        params: params.to_vec(),
    }
}
fn node(call: usize, params: Option<&[u8]>) -> AddedNode {
    let work = NodeWork::Kernel {
        launch: SHAPE,
        params: params.map(<[u8]>::to_vec),
    };
    AddedNode {
        call: Some(call),
        work,
    }
}
fn edge(from: usize, to: usize, typed: bool) -> GraphEdge {
    GraphEdge { from, to, typed }
}
/// Calls on one lane.
fn chain(n: usize) -> LaneOrder {
    let mut o = LaneOrder::new(1);
    for _ in 0..n {
        let c = LaneCall {
            lane: 0,
            after: vec![],
        };
        let clock = o.clock_for(&c);
        o.add(c, clock);
    }
    o
}

/// The workspace of the sample's product.
const WORKSPACE: LibWorkspace = LibWorkspace {
    at: 0x1000,
    bytes: 64,
};
fn memset(at: u64, bytes: u64) -> NodeWork {
    NodeWork::Memset { at, bytes, rows: 1 }
}

/// A launch of ours, a cuBLASLt product as an H100 reads it back (a memset of the workspace's first
/// 4 bytes, two kernels with NULL parameters, a typed edge between them), and a launch of ours.
struct Sample {
    calls: Vec<GraphCall>,
    read: GraphRead,
}
impl Sample {
    fn new() -> Sample {
        let clear = AddedNode {
            call: Some(1),
            work: memset(WORKSPACE.at, 4),
        };
        let nodes = vec![
            node(0, Some(&[1, 2, 0, 0])),
            clear,
            node(1, None),
            node(1, None),
            node(2, Some(&[3])),
        ];
        let edges = vec![
            edge(0, 1, false),
            edge(1, 2, false),
            edge(2, 3, true),
            edge(3, 4, false),
        ];
        Sample {
            calls: vec![
                ours(&[1, 2, 0, 0]),
                GraphCall::Lib {
                    workspace: Some(WORKSPACE),
                },
                ours(&[3]),
            ],
            read: GraphRead { nodes, edges },
        }
    }
    fn judged(&self) -> Result<(), GraphRefused> {
        let height = heights(self.read.nodes.len(), &self.read.edges);
        check(&self.calls, &chain(self.calls.len()), &self.read, &height)
    }
    /// What the check says after `fault`.
    fn after(fault: impl FnOnce(&mut Sample)) -> Result<(), GraphRefused> {
        let mut s = Sample::new();
        fault(&mut s);
        s.judged()
    }
}

#[test]
fn a_product_of_several_nodes_is_accepted() {
    assert_eq!(Sample::new().judged(), Ok(()));
}

/// The bytes are compared whole. Refused: a byte that differs, in the padding too, one byte too
/// few, and a NULL list.
#[test]
fn every_parameter_byte_of_our_launch_counts() {
    for params in [&[1, 9, 0, 0][..], &[1, 2, 0, 9], &[1, 2, 0]] {
        assert_eq!(
            Sample::after(|s| s.read.nodes[0] = node(0, Some(params))),
            Err(GraphRefused::Node(0)),
            "{params:?}"
        );
    }
    assert_eq!(
        Sample::after(|s| s.read.nodes[0] = node(0, None)),
        Err(GraphRefused::Node(0))
    );
}

#[test]
fn every_part_of_our_launch_counts() {
    let parts: [fn(&mut LaunchShape); 8] = [
        |l| l.func = 8,
        |l| l.grid[0] = 5,
        |l| l.grid[1] = 5,
        |l| l.grid[2] = 5,
        |l| l.block[0] = 5,
        |l| l.block[1] = 5,
        |l| l.block[2] = 5,
        |l| l.shared = 5,
    ];
    for (i, part) in parts.into_iter().enumerate() {
        let mut launch = SHAPE;
        part(&mut launch);
        let work = NodeWork::Kernel {
            launch,
            params: Some(vec![3]),
        };
        let got = Sample::after(|s| {
            s.read.nodes[4] = AddedNode {
                call: Some(2),
                work,
            }
        });
        assert_eq!(got, Err(GraphRefused::Node(4)), "part {i}");
    }
}

/// In a library call no node is empty or of another kind. In a launch of ours there is no memset
/// either, and no node that the vendor was not asked about, which a library call may have.
#[test]
fn other_kinds_of_nodes_are_refused() {
    for work in [NodeWork::Empty, NodeWork::Other] {
        let got = Sample::after(|s| s.read.nodes[1].work = work.clone());
        assert_eq!(got, Err(GraphRefused::Node(1)), "{work:?}");
    }
    assert_eq!(
        Sample::after(|s| s.read.nodes[4].work = memset(WORKSPACE.at, 4)),
        Err(GraphRefused::Node(4))
    );
    assert_eq!(
        Sample::after(|s| s.read.nodes[4].work = NodeWork::Unread),
        Err(GraphRefused::Node(4))
    );
    assert_eq!(
        Sample::after(|s| s.read.nodes[1].work = NodeWork::Unread),
        Ok(())
    );
    assert_eq!(
        Sample::after(|s| s.read.nodes[1].call = None),
        Err(GraphRefused::Node(1))
    );
    assert_eq!(
        Sample::after(|s| s.read.nodes[1].call = Some(3)),
        Err(GraphRefused::Node(1))
    );
}

/// **A library's memset stays inside the workspace of its own product**, whatever its size.
#[test]
fn a_memset_stays_in_its_products_workspace() {
    let LibWorkspace { at, bytes } = WORKSPACE;
    let with = |work: NodeWork| Sample::after(|s| s.read.nodes[1].work = work);
    for work in [
        memset(at, bytes),
        memset(at + 8, 16),
        memset(at + bytes - 1, 1),
        memset(at + bytes, 0),
    ] {
        assert_eq!(with(work.clone()), Ok(()), "{work:?}");
    }
    let outside = [
        memset(at - 1, 4),
        memset(at + bytes - 3, 4),
        memset(at, bytes + 1),
        memset(at + bytes, 1),
        memset(0, 4),
        memset(at + 1, u64::MAX),
        NodeWork::Memset {
            at,
            bytes: 4,
            rows: 2,
        },
        NodeWork::Memset {
            at,
            bytes: 0,
            rows: 0,
        },
    ];
    for work in outside {
        assert_eq!(with(work.clone()), Err(GraphRefused::Node(1)), "{work:?}");
    }
    // A call that was given no workspace, as a collective.
    assert_eq!(
        Sample::after(|s| s.calls[1] = GraphCall::Lib { workspace: None }),
        Err(GraphRefused::Node(1))
    );
    // The workspace of the product after it.
    let other = LibWorkspace {
        at: at + bytes,
        bytes,
    };
    let two = |clear: NodeWork| {
        let mut s = Sample::new();
        s.calls[2] = GraphCall::Lib {
            workspace: Some(other),
        };
        s.read.nodes[4] = AddedNode {
            call: Some(2),
            work: clear,
        };
        s.judged()
    };
    assert_eq!(
        (two(memset(other.at, 4)), two(memset(at, 4))),
        (Ok(()), Err(GraphRefused::Node(4)))
    );
}

/// Two launches that changed places, each whole: the graph would run the second one first.
#[test]
fn two_launches_exchanged_are_refused() {
    let exchanged = Sample::after(|s| {
        let first = s.read.nodes[0].work.clone();
        s.read.nodes[0].work = std::mem::replace(&mut s.read.nodes[4].work, first);
    });
    assert_eq!(exchanged, Err(GraphRefused::Node(0)));
}

/// A typed edge may stand only inside a library call. The same edge as a plain one is right.
#[test]
fn a_typed_edge_between_two_calls_is_refused_by_its_own_rule() {
    assert_eq!(
        Sample::after(|s| s.read.edges[3].typed = true),
        Err(GraphRefused::TypedEdge(3))
    );
    assert_eq!(
        Sample::after(|s| s.read.edges[0].typed = true),
        Err(GraphRefused::TypedEdge(0))
    );
}

#[test]
fn each_call_has_its_nodes() {
    assert_eq!(
        Sample::after(|s| s.read.nodes.push(node(2, Some(&[3])))),
        Err(GraphRefused::SecondNode(5))
    );
    assert_eq!(
        Sample::after(|s| s.read.nodes.truncate(4)),
        Err(GraphRefused::NoNode(2))
    );
}

/// The order asks for the edges into and out of the product, and for no other between calls. An
/// extra one that it implies passes.
#[test]
fn the_edges_between_calls_are_those_of_the_order() {
    let without = |k: usize| {
        Sample::after(|s| {
            s.read.edges.remove(k);
        })
    };
    assert_eq!(without(0), Err(GraphRefused::NotJoined { from: 0, to: 1 }));
    assert_eq!(without(3), Err(GraphRefused::NotJoined { from: 3, to: 4 }));
    // Without edge 2 the product has two last nodes, and one of them has no edge to the next call.
    assert_eq!(without(2), Err(GraphRefused::NotJoined { from: 0, to: 3 }));
    let with = |from, to| Sample::after(|s| s.read.edges.push(edge(from, to, false)));
    assert_eq!(with(0, 4), Ok(()));
    assert_eq!(with(4, 0), Err(GraphRefused::NotImplied(4)));
    assert_eq!(with(0, 1), Err(GraphRefused::EdgeTwice(4)));
    assert_eq!(with(0, 5), Err(GraphRefused::NoEnds(4)));
    // A cycle inside the product: no heights go up all along it.
    assert_eq!(with(3, 1), Err(GraphRefused::NotUp(0)));
}

/// Wrong heights refuse a right graph, and so does an order of another length.
#[test]
fn wrong_help_only_refuses() {
    let s = Sample::new();
    assert_eq!(
        check(&s.calls, &chain(3), &s.read, &[0; 5]),
        Err(GraphRefused::NotUp(0))
    );
    assert_eq!(
        check(&s.calls, &chain(3), &s.read, &[0; 4]),
        Err(GraphRefused::Heights)
    );
    assert_eq!(
        check(&s.calls, &chain(2), &s.read, &[1, 2, 3, 4, 5]),
        Err(GraphRefused::Calls)
    );
}

/// A graph that was changed after it was made is refused, though its read-back is still right.
#[test]
fn a_changed_graph_is_refused() {
    let (s, o, height) = (Sample::new(), chain(3), [1, 2, 3, 4, 5]);
    assert!(CapturedGraph::made(s.read.clone())
        .accept(&s.calls, &o, &height)
        .is_ok());
    let mut g = CapturedGraph::made(s.read);
    g.change(Ghost::assume_new(), Ghost::assume_new());
    assert_eq!(
        g.accept(&s.calls, &o, &height).err(),
        Some(GraphRefused::Changed)
    );
}
