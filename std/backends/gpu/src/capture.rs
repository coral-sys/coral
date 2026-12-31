//! **The read-back check of a capture**: a captured graph's nodes and edges, as the vendor lists
//! them, against the calls that the backend captured, in the order in which it captured them.
//!
//! Call `i` is the `i`-th recording call of the capture: a kernel launch, or a library call (a
//! BLASLt product or a collective). [`check`] runs the verified check of [`order`] with the calls'
//! lanes and waits ([`kept::calls_order`]) and gives the edges between calls, which `kept::keeps`
//! holds against the order of the ops once more. Both checks are proved, so device initialization
//! does not try them on a wrong graph: only the tests plant wrong read-backs.
pub mod apart;
pub mod kept;
pub mod lay;
pub mod needless;
pub mod order;
pub mod read_back;

#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::device_order::before;
#[cfg(verus_keep_ghost)]
use order::NodeWork;
use coral_runtime_plugin::device_order::LaneOrder;
use needless::heights;
use order::{CapturedGraph, GraphCall, GraphRead, GraphRefused};
use std::collections::BTreeSet;
use vstd::prelude::*;

verus! {

/// **What a caller knows once [`order::check`] returned `Ok`**, from its contract and the lemmas
/// alone, since the definitions of [`order`] are closed here: when the order puts one of our
/// launches before another, the graph has a node for each, with our launch and our bytes, and a
/// path of edges leads from the first node to the second.
proof fn lemma_launches_run_in_order(
    calls: &[GraphCall],
    o: &LaneOrder,
    rb: &GraphRead,
    height: &[usize],
    a: usize,
    b: usize,
) -> (r: (int, int))
    requires
        call_ensures(order::check, (calls, o, rb, height), Ok(())),
        a < calls@.len() && b < calls@.len() && calls@[a as int] is Kernel
            && calls@[b as int] is Kernel,
        before(o.view(), a as int, b as int),
    ensures
        0 <= r.0 < rb.nodes@.len() && 0 <= r.1 < rb.nodes@.len() && order::runs_before(
            rb.edges@,
            r.0,
            r.1,
        ),
        rb.nodes@[r.0].work matches NodeWork::Kernel { launch, params: Some(p) } && launch
            == calls@[a as int]->launch && p@ == calls@[a as int]->params@,
        rb.nodes@[r.1].work matches NodeWork::Kernel { launch, params: Some(p) } && launch
            == calls@[b as int]->launch && p@ == calls@[b as int]->params@,
{
    let x = order::lemma_own_launch(calls@, o.view(), *rb, height@, a);
    let y = order::lemma_own_launch(calls@, o.view(), *rb, height@, b);
    order::lemma_read_back_orders(calls@, o.view(), *rb, height@, x, y);
    (x, y)
}

} // verus!
/// The verified check of `read`, with heights found for it.
fn judge(calls: &[GraphCall], o: &LaneOrder, read: GraphRead) -> Result<(), GraphRefused> {
    let height = heights(read.nodes.len(), &read.edges);
    CapturedGraph::made(read)
        .accept(calls, o, &height)
        .map(|_| ())
}

/// **The edges between calls of a read-back**: each node edge whose ends belong to two different
/// calls, as `(call, call)`, sorted and once; `None` when a node belongs to no call.
pub fn call_edges(read: &GraphRead) -> Option<Vec<(u64, u64)>> {
    let call_of = |x: usize| u64::try_from(read.nodes.get(x)?.call?).ok();
    let mut out: BTreeSet<(u64, u64)> = BTreeSet::new();
    for e in &read.edges {
        let (x, y) = (call_of(e.from)?, call_of(e.to)?);
        if x != y {
            out.insert((x, y));
        }
    }
    Some(out.into_iter().collect())
}

/// The refusal in words for the log, with the node, call or edge that it names.
fn refusal_detail(why: GraphRefused, calls: &[GraphCall], read: &GraphRead) -> String {
    let more = match why {
        GraphRefused::Node(x) | GraphRefused::SecondNode(x) => format!(": {:?}", read.nodes.get(x)),
        GraphRefused::NoNode(c) => format!(": {:?}", calls.get(c)),
        GraphRefused::EdgeTwice(k)
        | GraphRefused::NoEnds(k)
        | GraphRefused::TypedEdge(k)
        | GraphRefused::NotImplied(k)
        | GraphRefused::NotUp(k) => format!(": {:?}", read.edges.get(k)),
        GraphRefused::NotJoined { .. }
        | GraphRefused::Calls
        | GraphRefused::Heights
        | GraphRefused::Changed => String::new(),
    };
    format!("the read-back is not its calls: {why:?}{more}")
}

/// **The read-back check of one capture of `calls` in the order `o`**, by the verified check of
/// [`order`]. Gives the edges between calls, or the first rule that the read-back breaks.
pub fn check(
    calls: &[GraphCall],
    o: &LaneOrder,
    read: &GraphRead,
) -> Result<Vec<(u64, u64)>, Vec<String>> {
    judge(calls, o, read.clone()).map_err(|why| vec![refusal_detail(why, calls, read)])?;
    call_edges(read).ok_or_else(|| vec!["a node of no call".to_string()])
}

#[cfg(test)]
mod tests {
    use super::order::{AddedNode, GraphEdge, LaunchShape, NodeWork};
    use super::*;
    use coral_runtime_plugin::device_order::LaneCall;

    /// The check with every call on one lane.
    fn check(calls: &[GraphCall], read: &GraphRead) -> Result<Vec<(u64, u64)>, Vec<String>> {
        super::check(calls, &LaneOrder::one_lane(calls.len()), read)
    }

    fn launch(func: u64) -> LaunchShape {
        LaunchShape {
            func,
            grid: [1, 1, 1],
            block: [256, 1, 1],
            shared: 0,
        }
    }
    /// A launch of ours of function `func`, whose parameters are that number.
    fn kernel(func: u64) -> GraphCall {
        GraphCall::Kernel {
            launch: launch(func),
            params: func.to_le_bytes().to_vec(),
        }
    }
    fn k(call: usize, func: u64) -> AddedNode {
        let params = Some(func.to_le_bytes().to_vec());
        AddedNode {
            call: Some(call),
            work: NodeWork::Kernel {
                launch: launch(func),
                params,
            },
        }
    }
    const LIB: GraphCall = GraphCall::Lib { workspace: None };
    fn lib(call: usize) -> AddedNode {
        AddedNode {
            call: Some(call),
            work: NodeWork::Kernel {
                launch: launch(0),
                params: None,
            },
        }
    }
    fn read(nodes: &[AddedNode], edges: &[(usize, usize)]) -> GraphRead {
        let edges = edges.iter().map(|&(from, to)| GraphEdge {
            from,
            to,
            typed: false,
        });
        GraphRead {
            nodes: nodes.to_vec(),
            edges: edges.collect(),
        }
    }
    type Sample = (Vec<GraphCall>, Vec<AddedNode>, Vec<(usize, usize)>);

    /// Kernel 0, a library call 1 of two nodes, kernels 2 and 3: nodes 0 to 4 with the capture's
    /// chain.
    fn sample() -> Sample {
        let calls = vec![kernel(10), LIB, kernel(30), kernel(40)];
        let nodes = vec![k(0, 10), lib(1), lib(1), k(2, 30), k(3, 40)];
        (calls, nodes, vec![(0, 1), (1, 2), (2, 3), (3, 4)])
    }
    fn refused(s: &Sample, why: GraphRefused) {
        let got = check(&s.0, &read(&s.1, &s.2)).expect_err("a wrong read-back passed");
        assert_eq!(got.len(), 1, "{got:?}");
        assert!(got[0].contains(&format!("{why:?}")), "{got:?}, not {why:?}");
    }

    /// **The check gives the edges between calls** of a faithful read-back, as the vendor lists
    /// them.
    #[test]
    fn a_faithful_read_back_gives_the_edges_between_calls() {
        let (calls, nodes, edges) = sample();
        assert_eq!(
            check(&calls, &read(&nodes, &edges)),
            Ok(vec![(0, 1), (1, 2), (2, 3)])
        );
    }

    /// The vendor's numbering says nothing: a library call's nodes may stand around another call's.
    #[test]
    fn nodes_in_another_order_are_accepted() {
        let (calls, _, _) = sample();
        let nodes = vec![k(3, 40), lib(1), k(2, 30), lib(1), k(0, 10)];
        let edges = vec![(4, 1), (1, 3), (3, 2), (2, 0)];
        assert_eq!(
            check(&calls, &read(&nodes, &edges)),
            Ok(vec![(0, 1), (1, 2), (2, 3)])
        );
    }

    #[test]
    fn a_dropped_edge_is_refused() {
        let mut s = sample();
        s.2.retain(|&e| e != (2, 3));
        refused(&s, GraphRefused::NotJoined { from: 2, to: 3 });
    }

    #[test]
    fn a_wrong_grid_a_node_of_no_call_and_a_missing_or_second_node_are_refused() {
        let mut s = sample();
        let wide = LaunchShape {
            grid: [2, 1, 1],
            ..launch(40)
        };
        s.1[3].work = NodeWork::Kernel {
            launch: wide,
            params: Some(40u64.to_le_bytes().to_vec()),
        };
        refused(&s, GraphRefused::Node(3));
        let mut s = sample();
        s.1.push(AddedNode {
            call: None,
            work: NodeWork::Memset {
                at: 0,
                bytes: 4,
                rows: 1,
            },
        });
        refused(&s, GraphRefused::Node(5));
        let mut s = sample();
        s.1[4].work = NodeWork::Kernel {
            launch: launch(40),
            params: Some(41u64.to_le_bytes().to_vec()),
        };
        refused(&s, GraphRefused::Node(4));
        let mut s = sample();
        s.1[0] = lib(0);
        refused(&s, GraphRefused::Node(0));
        let mut s = sample();
        s.1.push(k(3, 40));
        refused(&s, GraphRefused::SecondNode(5));
        let mut s = sample();
        s.1.truncate(4);
        refused(&s, GraphRefused::NoNode(3));
        let calls = vec![kernel(10), LIB];
        refused(&(calls, vec![k(0, 10)], vec![]), GraphRefused::NoNode(1));
    }

    /// An extra edge that the chain implies (as RCCL adds between consecutive collectives) is
    /// accepted. Refused: one against the order, one that is listed twice, and one to a node that
    /// is not there.
    #[test]
    fn an_implied_edge_is_accepted_and_a_backward_one_refused() {
        let mut s = sample();
        s.2.push((0, 4));
        assert_eq!(
            check(&s.0, &read(&s.1, &s.2)),
            Ok(vec![(0, 1), (0, 3), (1, 2), (2, 3)])
        );
        s.2.push((3, 1));
        refused(&s, GraphRefused::NotImplied(5));
        s.2[5] = (0, 1);
        refused(&s, GraphRefused::EdgeTwice(5));
        s.2[5] = (3, 5);
        refused(&s, GraphRefused::NoEnds(5));
    }

    /// Between consecutive collectives RCCL leaves an edge past the kernel between them.
    #[test]
    fn an_edge_past_the_kernel_between_two_collectives_is_accepted() {
        let calls = vec![LIB, kernel(10), LIB];
        let nodes = vec![lib(0), k(1, 10), lib(2)];
        assert_eq!(
            check(&calls, &read(&nodes, &[(0, 1), (1, 2), (0, 2)])),
            Ok(vec![(0, 1), (0, 2), (1, 2)])
        );
    }

    /// **A library call whose inner edges form a cycle is refused**: it has no last node, so no
    /// edge out of it would be asked for.
    #[test]
    fn a_cycle_inside_a_library_call_is_refused() {
        let mut s = sample();
        s.2 = vec![(1, 2), (2, 1), (3, 4)];
        refused(&s, GraphRefused::NotUp(0));
    }

    /// **A kernel missing from a graph that is whole without it is refused as that call's.** Its
    /// neighbours are joined and the later nodes numbered anew, so no other rule is broken.
    #[test]
    fn a_kernel_left_out_of_a_whole_graph_is_refused() {
        let (calls, mut nodes, _) = sample();
        nodes.remove(3);
        refused(
            &(calls, nodes, vec![(0, 1), (1, 2), (2, 3)]),
            GraphRefused::NoNode(2),
        );
        // Control: the same graph is right for the calls without that kernel.
        let (mut calls, mut nodes, _) = sample();
        calls.remove(2);
        nodes.remove(3);
        nodes[3].call = Some(2);
        assert_eq!(
            check(&calls, &read(&nodes, &[(0, 1), (1, 2), (2, 3)])),
            Ok(vec![(0, 1), (1, 2)])
        );
    }

    /// Six kernels on two lanes: 0, 2, 4 and 5 on the first, 1 and 3 on the second. Call 1 waits
    /// for 0, and call 5 for 3 and for 1.
    fn two_lanes() -> (Vec<GraphCall>, LaneOrder, Vec<AddedNode>) {
        let mut o = LaneOrder::new(2);
        for (lane, after) in [
            (0, vec![]),
            (1, vec![0]),
            (0, vec![]),
            (1, vec![]),
            (0, vec![]),
            (0, vec![3, 1]),
        ] {
            let e = LaneCall { lane, after };
            let c = o.clock_for(&e);
            o.add(e, c);
        }
        let funcs = [10, 20, 30, 40, 50, 60];
        let nodes = funcs.iter().enumerate().map(|(i, f)| k(i, *f)).collect();
        (funcs.map(kernel).to_vec(), o, nodes)
    }
    const TWO: [(usize, usize); 6] = [(0, 1), (0, 2), (1, 3), (2, 4), (4, 5), (3, 5)];

    fn on_two(edges: &[(usize, usize)]) -> Result<Vec<(u64, u64)>, Vec<String>> {
        let (calls, o, nodes) = two_lanes();
        super::check(&calls, &o, &read(&nodes, edges))
    }
    fn two_refused(edges: &[(usize, usize)], why: GraphRefused) {
        let got = on_two(edges).expect_err("a wrong read-back passed");
        assert!(
            got.len() == 1 && got[0].contains(&format!("{why:?}")),
            "{got:?}, not {why:?}"
        );
    }

    /// **Two lanes that fork and join are accepted, also where the driver left out an edge that a
    /// path gives**: call 5 waits for call 1 too, and is behind it by call 3.
    #[test]
    fn a_fork_and_join_is_accepted_without_the_edge_that_a_path_gives() {
        assert_eq!(
            on_two(&TWO),
            Ok(vec![(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5)])
        );
        let with = [&TWO[..], &[(1, 5)]].concat();
        assert_eq!(
            on_two(&with).map(|e| e.len()),
            Ok(7),
            "the edge itself may stand too"
        );
    }

    /// **Planted: an edge that the driver left out and no path gives is refused**, each of the six
    /// by the two calls that it joined.
    #[test]
    fn an_edge_left_out_that_no_path_gives_is_refused() {
        for gone in TWO {
            let left: Vec<_> = TWO.into_iter().filter(|e| *e != gone).collect();
            two_refused(
                &left,
                GraphRefused::NotJoined {
                    from: gone.0,
                    to: gone.1,
                },
            );
        }
    }

    /// **Planted: a launch that was recorded on the other lane is refused.** Call 3 went on the
    /// first lane: the graph has it behind 2 and before 4, and not behind 1.
    #[test]
    fn a_launch_recorded_on_the_wrong_lane_is_refused() {
        two_refused(
            &[(0, 1), (0, 2), (2, 3), (3, 4), (4, 5), (1, 5)],
            GraphRefused::NotImplied(2),
        );
        // All on one lane, a graph with more order than was asked for: refused too, for its time is
        // not the plan's.
        two_refused(
            &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
            GraphRefused::NotImplied(1),
        );
    }
}
