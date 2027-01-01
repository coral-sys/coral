//! **What each of several ranks computes of an attention layer** ([`whole_attention`],
//! [`attention_on`]): Qwen3.6 has two key heads, which no eight ranks can share. So each rank
//! computes the layers whole and keeps all of their keys and values; or, in the graph that has an
//! attention for each rank ([`crate::key_heads::by_query_heads`]), each rank computes its own and
//! keeps the one key head that it reads. The number of the shared expert's gate is made by each
//! rank there too, and the first one counts for all.
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::ops;
use std::collections::BTreeSet;

/// The nodes of the attention layers of `g`, from the products of the queries, keys and values to
/// the output's: all that is made for an attention alone, and all that is made of one up to the
/// product that ends the layer. The angles' table is no part of them, since no line cuts it. For
/// the usual graph and for the one by key heads.
pub fn whole_attention(g: &ModelGraph) -> Vec<NodeIxWire> {
    let id = |n: NodeIxWire| g.ops[g.nodes[n.0 as usize].op].id.as_str();
    let ends = |n: NodeIxWire| id(n) == ops::MATMUL;
    let computed = g.computed();
    let mut found: BTreeSet<NodeIxWire> = computed
        .iter()
        .copied()
        .filter(|n| id(*n) == ops::ATTENTION)
        .collect();
    // On from the attention, in the order of the graph, to the product that reads its gated heads.
    for r in &computed {
        let of_layer = |(s, reach): &(NodeIxWire, Reach)| {
            *reach == Reach::Now && found.contains(s) && !ends(*s)
        };
        if g.nodes[r.0 as usize].inputs.iter().any(of_layer) {
            found.insert(*r);
        }
    }
    // And back from each to the products of the queries with their gate, of the keys and of the
    // values.
    for r in computed.iter().rev().filter(|r| !ends(**r)) {
        if !found.contains(r) {
            continue;
        }
        for (s, _) in &g.nodes[r.0 as usize].inputs {
            let angles = matches!(id(*s), ops::REPEAT_SLICE | ops::LOOKUP);
            if !angles && g.kind(*s) == Kind::Continuous {
                found.insert(*s);
            }
        }
    }
    found.into_iter().collect()
}

/// Who computes the nodes of the attention layers and of the shared expert's gate
/// ([`attention_on`]).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AttentionOn {
    /// The nodes that a rank computes whole, each rank for which something reads them.
    pub whole: Vec<NodeIxWire>,
    /// The attentions and the gate's numbers that one rank computes for all, each with that rank.
    pub placed: Vec<(NodeIxWire, u64)>,
}

/// The nodes of [`whole_attention`] over `ranks` ranks: where a row puts as many attentions side by
/// side as there are ranks, the attention in place `r` is rank `r`'s alone; and so is the product
/// in place `r` where a row puts as many products of one number side by side. In a graph without
/// such rows all of them are computed whole.
pub fn attention_on(g: &ModelGraph, ranks: u64) -> AttentionOn {
    let is = |n: NodeIxWire, id| g.ops[g.nodes[n.0 as usize].op].id == id;
    let one_number = |n: NodeIxWire| is(n, ops::MATMUL) && g.nodes[n.0 as usize].len == 1;
    let of_ranks = |n: &&NodeIxWire| {
        let inputs = &g.nodes[n.0 as usize].inputs;
        let all = |of: &dyn Fn(NodeIxWire) -> bool| inputs.iter().all(|(s, _)| of(*s));
        inputs.len() as u64 == ranks && (all(&|s| is(s, ops::ATTENTION)) || all(&one_number))
    };
    let mut all = whole_attention(g);
    // The gate's numbers with their row, and the one that is taken of it.
    let rows: Vec<NodeIxWire> = g
        .computed()
        .into_iter()
        .filter(|n| of_ranks(&n) && !all.contains(n))
        .collect();
    for (n, node) in (0..).map(NodeIxWire).zip(&g.nodes) {
        if rows.contains(&n) || node.inputs.iter().any(|(s, _)| rows.contains(s)) {
            all.push(n);
        }
    }
    let placed: Vec<(NodeIxWire, u64)> = all
        .iter()
        .filter(of_ranks)
        .flat_map(|n| {
            g.nodes[n.0 as usize]
                .inputs
                .iter()
                .map(|(s, _)| *s)
                .zip(0..)
        })
        .collect();
    AttentionOn {
        whole: all
            .into_iter()
            .filter(|n| !placed.iter().any(|(m, _)| m == n))
            .collect(),
        placed,
    }
}
