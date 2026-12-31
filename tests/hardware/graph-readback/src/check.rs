//! The read-back check: a captured graph's nodes and edges, as the vendor lists them, against the
//! launch list.
//!
//! The expected list comes from the launches the probe made, in order: call `i` is the `i`-th
//! recording call of the capture (a kernel launch, or a library call: a hipBLASLt product, an RCCL
//! collective). A kernel call adds exactly one kernel node with its function, grid, block and
//! dynamic shared memory; a library call adds one or more library nodes, whose number and inner
//! edges are the library's own (taken from the read-back, and only accepted inside that call).
//! Between two consecutive calls a stream capture orders every last node of call `i` before every
//! first node of call `i + 1`; no other edge is expected. [`diff`] reports every difference both
//! ways, so a node or edge removed from the expected list (the controls) shows up as an unexpected
//! one.

use std::collections::{BTreeMap, BTreeSet};

/// A node's kind, as the read-back reports it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    /// A kernel launch.
    Kernel,
    /// A node a recorded library call added.
    Lib,
    /// Any other kind (named for the report).
    Other(String),
}

/// One node: its kind, the call that added it, and for a kernel node its launch shape.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Node {
    /// What the node is.
    pub kind: Kind,
    /// The recording call that added it (`None`: no recording call did).
    pub call: Option<u64>,
    /// The kernel's function handle (0 for a library node).
    pub func: u64,
    /// Grid, block and dynamic shared bytes (zero for a library node).
    pub shape: ([u32; 3], [u32; 3], u32),
}

/// What call `i` of the launch list is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Call {
    /// A kernel launch: the one node it must add.
    Kernel(Node),
    /// A recorded library call: one or more library nodes.
    Lib,
}

/// The expected nodes and edges of a capture of `calls`, given the read-back (whose library-call
/// nodes and their inner edges are the library's own). Edges are pairs of read-back node indices.
pub struct Expected {
    /// Expected nodes, as a multiset.
    pub nodes: Vec<Node>,
    /// Expected edges.
    pub edges: BTreeSet<(u64, u64)>,
}

/// The read-back's node indices of each call, in call order (`None` keys: nodes no call added).
fn by_call(nodes: &[Node]) -> BTreeMap<Option<u64>, Vec<u64>> {
    let mut m: BTreeMap<Option<u64>, Vec<u64>> = BTreeMap::new();
    for (i, n) in nodes.iter().enumerate() {
        m.entry(n.call).or_default().push(i as u64);
    }
    m
}

/// The expectation for `calls` against read-back `nodes` and `edges`.
pub fn expected(calls: &[Call], nodes: &[Node], edges: &[(u64, u64)]) -> Expected {
    let groups = by_call(nodes);
    let mut exp_nodes = Vec::new();
    for (i, c) in calls.iter().enumerate() {
        let i = i as u64;
        match c {
            Call::Kernel(n) => exp_nodes.push(n.clone()),
            Call::Lib => {
                let lib: Vec<&Node> = groups
                    .get(&Some(i))
                    .map(|v| {
                        v.iter()
                            .map(|&j| &nodes[j as usize])
                            .filter(|n| n.kind == Kind::Lib)
                            .collect()
                    })
                    .unwrap_or_default();
                if lib.is_empty() {
                    // A library call that added no node: expect one, so its absence is reported.
                    exp_nodes.push(Node {
                        kind: Kind::Lib,
                        call: Some(i),
                        func: 0,
                        shape: ([0; 3], [0; 3], 0),
                    });
                }
                exp_nodes.extend(lib.into_iter().cloned());
            }
        }
    }
    let in_call = |j: u64| nodes.get(j as usize).and_then(|n| n.call);
    let mut exp_edges: BTreeSet<(u64, u64)> = BTreeSet::new();
    // Inner edges of a library call are the library's own.
    for &(a, b) in edges {
        if let (Some(x), Some(y)) = (in_call(a), in_call(b)) {
            if x == y && matches!(calls.get(x as usize), Some(Call::Lib)) {
                exp_edges.insert((a, b));
            }
        }
    }
    // Every last node of call i before every first node of call i + 1.
    let inner: BTreeSet<(u64, u64)> = exp_edges.clone();
    let sinks = |v: &[u64]| -> Vec<u64> {
        v.iter()
            .copied()
            .filter(|&a| !inner.iter().any(|&(x, _)| x == a))
            .collect()
    };
    let sources = |v: &[u64]| -> Vec<u64> {
        v.iter()
            .copied()
            .filter(|&b| !inner.iter().any(|&(_, y)| y == b))
            .collect()
    };
    for i in 1..calls.len() as u64 {
        let (Some(prev), Some(next)) = (groups.get(&Some(i - 1)), groups.get(&Some(i))) else {
            continue;
        };
        for a in sinks(prev) {
            for b in sources(next) {
                exp_edges.insert((a, b));
            }
        }
    }
    Expected {
        nodes: exp_nodes,
        edges: exp_edges,
    }
}

/// Every difference between the expectation and the read-back, one line each; empty when they
/// agree.
pub fn diff(exp: &Expected, nodes: &[Node], edges: &[(u64, u64)]) -> Vec<String> {
    let mut out = Vec::new();
    let mut want: BTreeMap<&Node, usize> = BTreeMap::new();
    for n in &exp.nodes {
        *want.entry(n).or_default() += 1;
    }
    let mut got: BTreeMap<&Node, Vec<usize>> = BTreeMap::new();
    for (i, n) in nodes.iter().enumerate() {
        got.entry(n).or_default().push(i);
    }
    for (n, idx) in &got {
        let w = want.get(n).copied().unwrap_or(0);
        for &i in idx.iter().skip(w) {
            out.push(format!(
                "unexpected node {i}: {n:?} (not in the expected list)"
            ));
        }
    }
    for (n, &w) in &want {
        let g = got.get(n).map_or(0, Vec::len);
        for _ in g..w {
            out.push(format!(
                "missing node: {n:?} (expected, not in the read-back)"
            ));
        }
    }
    let rb: BTreeSet<(u64, u64)> = edges.iter().copied().collect();
    if rb.len() != edges.len() {
        out.push(format!(
            "the read-back lists an edge twice ({} edges, {} distinct)",
            edges.len(),
            rb.len()
        ));
    }
    // An edge the expected edges already imply (a path from its start to its end) orders nothing
    // new: the closures agree, so it is counted by `redundant`, not reported. RCCL adds one between
    // consecutive collectives.
    for e in rb.difference(&exp.edges) {
        if !reaches(&exp.edges, e.0, e.1) {
            out.push(format!(
                "unexpected edge {} -> {} (not in the expected list)",
                e.0, e.1
            ));
        }
    }
    for e in exp.edges.difference(&rb) {
        out.push(format!(
            "missing edge {} -> {} (expected, not in the read-back)",
            e.0, e.1
        ));
    }
    out
}

/// Whether `edges` give a path of one or more edges from `a` to `b`.
pub fn reaches(edges: &BTreeSet<(u64, u64)>, a: u64, b: u64) -> bool {
    let mut seen = BTreeSet::new();
    let mut todo = vec![a];
    while let Some(x) = todo.pop() {
        for &(_, y) in edges.range((x, 0)..=(x, u64::MAX)) {
            if y == b {
                return true;
            }
            if seen.insert(y) {
                todo.push(y);
            }
        }
    }
    false
}

/// The read-back edges outside the expected list that the expected edges imply (accepted by
/// [`diff`]).
pub fn redundant(exp: &Expected, edges: &[(u64, u64)]) -> usize {
    let rb: BTreeSet<(u64, u64)> = edges.iter().copied().collect();
    rb.difference(&exp.edges)
        .filter(|e| reaches(&exp.edges, e.0, e.1))
        .count()
}

/// Four controls on one read-back, which show that [`diff`] can fail. With call `drop_call`'s
/// kernel node, or one edge between two calls, removed from the expectation, it must report the
/// removed item as unexpected. With an edge that the order already implies added to the read-back
/// it must stay silent, and with that edge reversed it must report it. Returns one line per control
/// run, and whether all four ran and passed.
pub fn controls(
    calls: &[Call],
    nodes: &[Node],
    edges: &[(u64, u64)],
    drop_call: usize,
) -> (Vec<String>, bool) {
    let mut lines = Vec::new();
    let mut ok = true;
    let base = expected(calls, nodes, edges);
    // Control 1: one kernel node removed from the expected list.
    let mut e1 = Expected {
        nodes: base.nodes.clone(),
        edges: base.edges.clone(),
    };
    let victim = match calls.get(drop_call) {
        Some(Call::Kernel(n)) => e1.nodes.iter().position(|m| m == n),
        _ => None,
    };
    match victim {
        Some(p) => {
            let removed = e1.nodes.remove(p);
            let d = diff(&e1, nodes, edges);
            let caught = d
                .iter()
                .any(|l| l.starts_with("unexpected node") && l.contains(&format!("{removed:?}")));
            ok &= caught;
            lines.push(format!(
                "control drop-node (call {drop_call}) {}",
                if caught { "CAUGHT" } else { "MISSED" }
            ));
        }
        None => {
            ok = false;
            lines.push(format!(
                "control drop-node (call {drop_call}) MISSED: no kernel node of that call to drop"
            ));
        }
    }
    // Control 2: one edge between two calls removed (the first such edge into the dropped call).
    let mut e2 = Expected {
        nodes: base.nodes,
        edges: base.edges.clone(),
    };
    let call_of = |j: u64| nodes.get(j as usize).and_then(|n| n.call);
    let cross = base
        .edges
        .iter()
        .copied()
        .find(|&(a, b)| call_of(b) == Some(drop_call as u64) && call_of(a) != call_of(b));
    match cross {
        Some(e) => {
            e2.edges.remove(&e);
            let d = diff(&e2, nodes, edges);
            let caught = d.iter().any(|l| {
                l == &format!(
                    "unexpected edge {} -> {} (not in the expected list)",
                    e.0, e.1
                )
            });
            ok &= caught;
            lines.push(format!(
                "control drop-edge ({} -> {}) {}",
                e.0,
                e.1,
                if caught { "CAUGHT" } else { "MISSED" }
            ));
        }
        None => {
            ok = false;
            lines.push(format!(
                "control drop-edge MISSED: no edge into call {drop_call} to drop"
            ));
        }
    }
    // Controls 3 and 4, on the edges: an edge the order already implies (from the last node of call
    // drop_call - 1 to the first node of call drop_call + 1) must be accepted; the same pair
    // reversed, against the order, refused.
    let base = expected(calls, nodes, edges);
    let first_of = |c: u64| {
        nodes
            .iter()
            .position(|n| n.call == Some(c))
            .map(|i| i as u64)
    };
    let last_of = |c: u64| {
        nodes
            .iter()
            .rposition(|n| n.call == Some(c))
            .map(|i| i as u64)
    };
    let pair = drop_call
        .checked_sub(1)
        .and_then(|p| Some((last_of(p as u64)?, first_of(drop_call as u64 + 1)?)));
    match pair {
        Some((a, b)) if !base.edges.contains(&(a, b)) => {
            let mut with = edges.to_vec();
            with.push((a, b));
            let accepted = diff(&base, nodes, &with).is_empty()
                == diff(&base, nodes, edges).is_empty()
                && !diff(&base, nodes, &with)
                    .iter()
                    .any(|l| l.contains(&format!("edge {a} -> {b}")));
            ok &= accepted;
            lines.push(format!(
                "control redundant-edge ({a} -> {b}) {}",
                if accepted { "ACCEPTED" } else { "REFUSED" }
            ));
            let mut back = edges.to_vec();
            back.push((b, a));
            let caught = diff(&base, nodes, &back)
                .iter()
                .any(|l| l.starts_with(&format!("unexpected edge {b} -> {a}")));
            ok &= caught;
            lines.push(format!(
                "control backward-edge ({b} -> {a}) {}",
                if caught { "CAUGHT" } else { "MISSED" }
            ));
        }
        _ => {
            ok = false;
            lines.push(format!(
                "control redundant-edge MISSED: no pair around call {drop_call}"
            ));
        }
    }
    (lines, ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel_node(call: u64, func: u64) -> Node {
        Node {
            kind: Kind::Kernel,
            call: Some(call),
            func,
            shape: ([1, 1, 1], [256, 1, 1], 0),
        }
    }
    fn lib(call: u64) -> Node {
        Node {
            kind: Kind::Lib,
            call: Some(call),
            func: 0,
            shape: ([0; 3], [0; 3], 0),
        }
    }

    /// Kernel 0, a library call 1 of two nodes (a -> b), kernel 2: nodes 0, 1, 2, 3 with the
    /// capture's chain.
    fn sample() -> (Vec<Call>, Vec<Node>, Vec<(u64, u64)>) {
        let calls = vec![
            Call::Kernel(kernel_node(0, 10)),
            Call::Lib,
            Call::Kernel(kernel_node(2, 30)),
        ];
        let nodes = vec![kernel_node(0, 10), lib(1), lib(1), kernel_node(2, 30)];
        let edges = vec![(0, 1), (1, 2), (2, 3)];
        (calls, nodes, edges)
    }

    #[test]
    fn a_faithful_read_back_has_no_difference() {
        let (calls, nodes, edges) = sample();
        let e = expected(&calls, &nodes, &edges);
        assert!(
            diff(&e, &nodes, &edges).is_empty(),
            "{:?}",
            diff(&e, &nodes, &edges)
        );
    }

    /// All four controls pass on a faithful read-back, and the result is a failure when the calls
    /// around the dropped one do not allow a control to run.
    #[test]
    fn both_controls_are_caught_on_a_faithful_read_back() {
        let (calls, nodes, edges) = sample();
        let (lines, ok) = controls(&calls, &nodes, &edges, 2);
        assert!(
            !ok,
            "no call after the dropped one: the edge controls cannot run, {lines:?}"
        );
        // Four calls: kernel, library (two nodes), kernel, kernel: all four controls run and pass.
        let calls = vec![
            Call::Kernel(kernel_node(0, 10)),
            Call::Lib,
            Call::Kernel(kernel_node(2, 30)),
            Call::Kernel(kernel_node(3, 40)),
        ];
        let nodes = vec![
            kernel_node(0, 10),
            lib(1),
            lib(1),
            kernel_node(2, 30),
            kernel_node(3, 40),
        ];
        let edges = vec![(0, 1), (1, 2), (2, 3), (3, 4)];
        let (lines, ok) = controls(&calls, &nodes, &edges, 2);
        assert!(ok, "{lines:?}");
        assert_eq!(lines.len(), 4, "{lines:?}");
    }

    #[test]
    fn a_dropped_edge_in_the_read_back_is_reported_missing() {
        let (calls, nodes, mut edges) = sample();
        edges.retain(|&e| e != (2, 3));
        let e = expected(&calls, &nodes, &edges);
        let d = diff(&e, &nodes, &edges);
        assert!(
            d.iter().any(|l| l.starts_with("missing edge 2 -> 3")),
            "{d:?}"
        );
    }

    #[test]
    fn a_wrong_grid_or_an_extra_edge_is_reported() {
        let (calls, mut nodes, mut edges) = sample();
        nodes[3].shape.0 = [2, 1, 1];
        edges.push((3, 0));
        let e = expected(&calls, &nodes, &edges);
        let d = diff(&e, &nodes, &edges);
        assert!(
            d.iter().any(|l| l.starts_with("unexpected node 3")),
            "{d:?}"
        );
        assert!(d.iter().any(|l| l.starts_with("missing node")), "{d:?}");
        assert!(
            d.iter().any(|l| l.starts_with("unexpected edge 3 -> 0")),
            "{d:?}"
        );
    }

    /// An extra edge the chain already implies (as RCCL adds between consecutive collectives) is
    /// accepted and counted; one against the order is refused.
    #[test]
    fn an_implied_edge_is_accepted_and_counted_and_a_backward_one_refused() {
        let (calls, nodes, mut edges) = sample();
        edges.push((0, 3));
        let e = expected(&calls, &nodes, &edges);
        assert!(
            diff(&e, &nodes, &edges).is_empty(),
            "{:?}",
            diff(&e, &nodes, &edges)
        );
        assert_eq!(redundant(&e, &edges), 1);
        edges.push((3, 1));
        let d = diff(&e, &nodes, &edges);
        assert!(
            d.iter().any(|l| l.starts_with("unexpected edge 3 -> 1")),
            "{d:?}"
        );
    }

    #[test]
    fn a_library_call_with_no_node_is_reported_missing() {
        let calls = vec![Call::Kernel(kernel_node(0, 10)), Call::Lib];
        let nodes = vec![kernel_node(0, 10)];
        let e = expected(&calls, &nodes, &[]);
        let d = diff(&e, &nodes, &[]);
        assert!(
            d.iter()
                .any(|l| l.starts_with("missing node") && l.contains("Lib")),
            "{d:?}"
        );
    }

    #[test]
    fn a_node_no_call_added_is_unexpected() {
        let (calls, mut nodes, edges) = sample();
        nodes.push(Node {
            kind: Kind::Other("memset".into()),
            call: None,
            func: 0,
            shape: ([0; 3], [0; 3], 0),
        });
        let e = expected(&calls, &nodes, &edges);
        let d = diff(&e, &nodes, &edges);
        assert!(
            d.iter().any(|l| l.starts_with("unexpected node 4")),
            "{d:?}"
        );
    }
}
