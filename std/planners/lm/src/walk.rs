//! The order in which a plan visits a graph. Every computed node is visited once, in graph order. A
//! value that many later steps read
//! ([`Reach::reads_many_steps`](coral_plan_schema::graph::Reach::reads_many_steps)) is also visited
//! as a store into the kept state, just before the first node that reads it that way and in that
//! node's input order, so that a kernel which stores several values at once finds them side by
//! side.
//!
//! The nodes right before that reader that only it reads stay next to it, after the stores, so that
//! its kernel may compute them itself. This holds only for nodes that are not kept and that read
//! nothing kept themselves.
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::ids::NodeIxWire;
use std::collections::BTreeMap;

/// One place in the walk.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Item {
    /// Compute the node's value.
    Compute(NodeIxWire),
    /// Keep the node's value in the state that later steps read.
    Store(NodeIxWire),
    /// Copy the node's value at each emitting row into a compact buffer.
    Gather(NodeIxWire),
}

impl Item {
    /// The node.
    pub fn node(self) -> NodeIxWire {
        match self {
            Item::Compute(n) | Item::Store(n) | Item::Gather(n) => n,
        }
    }
}

/// The walk of `g`. Just before the first node that only emitting steps compute, every computed
/// value that such nodes read from other nodes is gathered, once, in the order in which they read
/// it.
pub fn order(g: &ModelGraph) -> Vec<Item> {
    let kept = g.nodes_read_over_steps();
    let computed = g.computed();
    // Before each node, the values that are stored there.
    let mut stores: BTreeMap<NodeIxWire, Vec<NodeIxWire>> = BTreeMap::new();
    let mut stored: Vec<NodeIxWire> = vec![];
    for (at, n) in computed.iter().enumerate() {
        let mut first: Vec<NodeIxWire> = vec![];
        for (s, r) in &g.nodes[n.0 as usize].inputs {
            if r.reads_many_steps() && kept.contains(s) && !stored.contains(s) {
                stored.push(*s);
                first.push(*s);
            }
        }
        if first.is_empty() {
            continue;
        }
        let reads = |of: NodeIxWire| {
            g.nodes
                .iter()
                .filter(move |m| m.inputs.iter().any(|(s, _)| *s == of))
                .count()
        };
        let read_here = |s: &NodeIxWire| g.nodes[n.0 as usize].inputs.iter().any(|(i, _)| i == s);
        // A node that itself reads a kept value has its own stores before it, so it ends the run.
        let reads_kept = |s: &NodeIxWire| {
            g.nodes[s.0 as usize]
                .inputs
                .iter()
                .any(|(_, r)| r.reads_many_steps())
        };
        let its_own = |s: &&NodeIxWire| {
            !kept.contains(s) && !reads_kept(s) && read_here(s) && reads(**s) == 1
        };
        let own = computed[..at].iter().rev().take_while(its_own).count();
        stores.entry(computed[at - own]).or_default().extend(first);
    }
    let mut gathered = false;
    let mut out = vec![];
    for n in computed.iter().copied() {
        if !gathered && g.emitting.contains(&n) {
            gathered = true;
            let mut seen: Vec<NodeIxWire> = vec![];
            for e in &g.emitting {
                for (s, _) in &g.nodes[e.0 as usize].inputs {
                    if computed.contains(s) && !g.emitting.contains(s) && !seen.contains(s) {
                        seen.push(*s);
                        out.push(Item::Gather(*s));
                    }
                }
            }
        }
        out.extend(stores.remove(&n).into_iter().flatten().map(Item::Store));
        out.push(Item::Compute(n));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::graph::{Kind, Reach};

    /// A step with a value, a key made from it that later steps read, two parts of the value, and
    /// an attention over the parts and the keys. With `other`, a node after the attention reads the
    /// last part too.
    fn parts_before_the_reader(other: bool) -> Result<Vec<Item>, String> {
        let mut g = ModelGraph::default();
        let input = g.op_index("t/in", &[], Kind::ClientInput)?;
        let op = g.op_index("t/op", &[], Kind::Continuous)?;
        let x = g.node(input, &[], 1)?;
        let value = g.node(op, &[(x, Reach::Now)], 1)?;
        let key = g.node(op, &[(value, Reach::Now)], 1)?;
        let parts = [
            g.node(op, &[(value, Reach::Now)], 1)?,
            g.node(op, &[(value, Reach::Now)], 1)?,
        ];
        let reads = [
            (parts[0], Reach::Now),
            (parts[1], Reach::Now),
            (key, Reach::Prefix),
        ];
        let attention = g.node(op, &reads, 1)?;
        g.node(
            op,
            &[(if other { parts[1] } else { attention }, Reach::Now)],
            1,
        )?;
        Ok(order(&g))
    }

    /// The numbers are the nodes of [`parts_before_the_reader`], starting from 1 for the value.
    #[test]
    fn a_store_stands_before_the_nodes_that_its_reader_alone_reads() {
        let node = |n| Item::Compute(NodeIxWire(n));
        let store = Item::Store(NodeIxWire(2));
        let alone = [node(1), node(2), store, node(3), node(4), node(5), node(6)];
        assert_eq!(parts_before_the_reader(false), Ok(alone.to_vec()));
        // A part that another node reads too ends the run, so the store stands right before its
        // reader.
        let shared = [node(1), node(2), node(3), node(4), store, node(5), node(6)];
        assert_eq!(parts_before_the_reader(true), Ok(shared.to_vec()));
    }

    /// Two readers in a row, where only the second reads the first: each has its own store right
    /// before it, and none is lost.
    #[test]
    fn readers_in_a_row_keep_their_stores_apart() -> Result<(), String> {
        let mut g = ModelGraph::default();
        let input = g.op_index("t/in", &[], Kind::ClientInput)?;
        let op = g.op_index("t/op", &[], Kind::Continuous)?;
        let x = g.node(input, &[], 1)?;
        let keys = [
            g.node(op, &[(x, Reach::Now)], 1)?,
            g.node(op, &[(x, Reach::Now)], 1)?,
        ];
        let first = g.node(op, &[(keys[0], Reach::Prefix)], 1)?;
        let second = g.node(op, &[(first, Reach::Now), (keys[1], Reach::Prefix)], 1)?;
        let made = keys.map(Item::Compute);
        let rest = [
            Item::Store(keys[0]),
            Item::Compute(first),
            Item::Store(keys[1]),
            Item::Compute(second),
        ];
        assert_eq!(order(&g), [&made[..], &rest].concat());
        Ok(())
    }
}
