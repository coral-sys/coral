//! What [`needless`] names on graphs as RCCL's captures make them, and on every small graph.
use super::*;
use std::collections::BTreeSet;

type Edges = Vec<(usize, usize)>;

/// The edges that may be removed. Node `i` belongs to call `calls[i]`, or to none where that is
/// `None`.
fn gone(calls: &[Option<u64>], edges: &[(usize, usize)]) -> Edges {
    let plain: Vec<_> = edges.iter().map(|&(from, to)| (from, to, false)).collect();
    needless_edges(calls, &plain)
        .iter()
        .map(|&k| edges[k])
        .collect()
}

fn each_its_own(n: u64) -> Vec<Option<u64>> {
    (0..n).map(Some).collect()
}

/// The pairs that the edges order: each node with every node that a path leads to.
fn ordered(edges: &[(usize, usize)]) -> BTreeSet<(usize, usize)> {
    let mut pairs: BTreeSet<(usize, usize)> = edges.iter().copied().collect();
    loop {
        let more: Vec<_> = pairs
            .iter()
            .flat_map(|&(a, b)| {
                edges
                    .iter()
                    .filter(move |e| e.0 == b)
                    .map(move |e| (a, e.1))
            })
            .filter(|p| !pairs.contains(p))
            .collect();
        if more.is_empty() {
            return pairs;
        }
        pairs.extend(more);
    }
}

/// A chain of seven nodes in which nodes 0, 3 and 6 are collectives, and the two edges that RCCL
/// adds between them. When a link of the chain is missing, the edge beside it is needed and stays.
/// So does an edge inside a call, and one at a node of no call.
#[test]
fn rccls_second_order_goes_and_the_chain_stays() {
    let calls = each_its_own(7);
    let chain: Edges = (0..6).map(|i| (i, i + 1)).collect();
    assert_eq!(gone(&calls, &chain), [], "a graph of one GPU: nothing");
    let two = [chain.clone(), vec![(0, 3), (3, 6)]].concat();
    assert_eq!(gone(&calls, &two), [(0, 3), (3, 6)]);
    let broken: Edges = two.iter().copied().filter(|&e| e != (1, 2)).collect();
    assert_eq!(
        gone(&calls, &broken),
        [(3, 6)],
        "without (1, 2) nothing else orders 0 before 3"
    );
    let mut one_call = calls.clone();
    (one_call[0], one_call[3]) = (Some(9), Some(9));
    assert_eq!(gone(&one_call, &two), [(3, 6)], "both ends of one call");
    let mut of_none = calls;
    of_none[6] = None;
    assert_eq!(gone(&of_none, &two), [(0, 3)], "a node of no call");
}

/// When the input does not fit, no edge is removed: an edge to a node that is not there, a cycle, a
/// list of calls for other nodes.
#[test]
fn a_graph_that_does_not_fit_keeps_its_edges() {
    let calls = each_its_own(3);
    assert_eq!(gone(&calls, &[(0, 1), (1, 2), (0, 2)]), [(0, 2)]);
    assert_eq!(gone(&calls, &[(0, 1), (1, 2), (0, 2), (2, 3)]), []);
    assert_eq!(gone(&calls, &[(0, 1), (1, 0), (1, 2), (0, 2)]), []);
    let es = [(0, 1), (1, 2), (0, 2)].map(|(from, to)| GraphEdge {
        from,
        to,
        typed: false,
    });
    assert_eq!(needless(&calls[..2], &es, &[1, 2, 3]), []);
}

/// An edge listed twice is no way round its own copy: both stay where it is needed, and both are
/// named where a chain leads round it.
#[test]
fn an_edge_listed_twice_does_not_excuse_itself() {
    let calls = each_its_own(3);
    assert_eq!(gone(&calls, &[(0, 1), (0, 1), (1, 2)]), []);
    assert_eq!(
        gone(&calls, &[(0, 1), (0, 2), (0, 2), (1, 2)]),
        [(0, 2), (0, 2)]
    );
}

/// A typed edge lets the second kernel start early, so a path over it is no order: the plain edge
/// beside it stays, wherever the typed one is.
#[test]
fn a_graph_with_a_typed_edge_keeps_its_edges() {
    let calls = each_its_own(4);
    let edges = [(0, 1, false), (1, 2, false), (0, 2, false), (2, 3, false)];
    assert_eq!(needless_edges(&calls, &edges), [2]);
    for k in 0..edges.len() {
        let mut typed = edges;
        typed[k].2 = true;
        assert_eq!(needless_edges(&calls, &typed), [], "edge {k} is typed");
    }
}

/// **Every graph of five nodes with edges upward, all 1,024**: without the edges named, the same
/// pairs are ordered. Where the chain is whole, every other edge is removed.
#[test]
fn the_edges_that_stay_order_the_same_pairs() {
    let calls = each_its_own(5);
    let pairs: Edges = (0..5)
        .flat_map(|a| (a + 1..5).map(move |b| (a, b)))
        .collect();
    let mut whole = 0;
    for set in 0..1u32 << pairs.len() {
        let edges: Edges = pairs
            .iter()
            .enumerate()
            .filter(|(i, _)| set >> i & 1 == 1)
            .map(|(_, &e)| e)
            .collect();
        let out = gone(&calls, &edges);
        let stay: Edges = edges.iter().copied().filter(|e| !out.contains(e)).collect();
        assert_eq!(ordered(&stay), ordered(&edges), "{edges:?} without {out:?}");
        if (1..5).all(|b| edges.contains(&(b - 1, b))) {
            assert_eq!(stay.len(), 4, "{edges:?}: only the chain stays");
            whole += 1;
        }
    }
    assert_eq!(whole, 64);
}
