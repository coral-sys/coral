//! **A small draft model of a block and a chain**, as DeepSeek-V4's does, made of the tensors of
//! [`super::drafter`]'s, which goes on token by token:
//! - the past: each row of the model's record, normalized, gives a key and a value that are kept,
//!   and no word is read;
//! - a block of [`ROWS`] rows for each request, the last token and then [`FILL`], through the
//!   layer, which reads what is kept, to a row of logits each;
//! - a chain of one row a request, which adds to the block's next row what the model's head makes
//!   of the token before, and picks.
use super::drafter::Drafted;
use coral_plan_schema::experts::SLICE;
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::{ops, slot, ProposerSampling, Proposer, ProposerPart, TokenRule};
use std::collections::BTreeMap;

/// The rows a request of the block, and the tokens that a batch proposes.
pub const ROWS: u64 = 3;
/// The passes of a round: the past, the block, and one for each draft token.
pub const PASSES: u64 = 2 + ROWS;
/// The word of a block's rows after the first.
pub const FILL: u32 = 1;

/// A part of a graph.
struct Cut {
    graph: ModelGraph,
    /// The new number of each node that it has.
    to: BTreeMap<u64, NodeIxWire>,
}

impl Cut {
    /// What `out` needs of `d`'s graph, where whoever reads the first node of `instead` reads the
    /// second.
    fn of(
        d: &Drafted,
        out: &[NodeIxWire],
        instead: (NodeIxWire, NodeIxWire),
    ) -> Result<Cut, String> {
        let real = |n: NodeIxWire| if n == instead.0 { instead.1 } else { n };
        let mut open: Vec<NodeIxWire> = out.iter().map(|n| real(*n)).collect();
        let mut needed = BTreeMap::new();
        while let Some(n) = open.pop() {
            if needed.insert(n.0, ()).is_none() {
                open.extend(
                    d.graph.nodes[n.0 as usize]
                        .inputs
                        .iter()
                        .map(|(s, _)| real(*s)),
                );
            }
        }
        let mut cut = Cut {
            graph: ModelGraph::default(),
            to: BTreeMap::new(),
        };
        for n in needed.into_keys() {
            let node = &d.graph.nodes[n as usize];
            let row = &d.graph.ops[node.op];
            let op = cut.graph.op_index(&row.id, &row.attributes, row.kind)?;
            let inputs = node
                .inputs
                .iter()
                .map(|(s, r)| Ok((cut.node_in_part(real(*s))?, *r)))
                .collect::<Result<Vec<_>, String>>()?;
            let new = cut.graph.node(op, &inputs, node.len)?;
            cut.to.insert(n, new);
        }
        Ok(cut)
    }

    fn node_in_part(&self, n: NodeIxWire) -> Result<NodeIxWire, String> {
        self.to
            .get(&n.0)
            .copied()
            .ok_or_else(|| format!("node {} is not in this part", n.0))
    }

    /// The part `rows` of this graph, which makes `made`. Its cache is `region`.
    fn part(
        self,
        d: &Drafted,
        rows: TokenRule,
        region: u64,
        made: NodeIxWire,
    ) -> Result<ProposerPart, String> {
        let there = |n: NodeIxWire| self.to.get(&n.0).copied();
        let mut region_of = vec![None; self.graph.nodes.len()];
        for (old, region) in (0..).map(NodeIxWire).zip(d.region_of(region)) {
            if let Some(new) = there(old) {
                region_of[new.0 as usize] = region;
            }
        }
        Ok(ProposerPart {
            tokens: rows,
            token: there(d.step.token),
            position: there(d.step.position),
            pick: None,
            input_node: there(d.row),
            output_node: made,
            stored_nodes: vec![],
            unsplit_nodes: vec![],
            weights: d
                .weights
                .iter()
                .filter_map(|(own, held)| Some((there(*own)?, *held)))
                .collect(),
            region_by_node: region_of,
            graph: self.graph,
        })
    }
}

/// The network. Its cache is the region after the model's layers, as [`Drafted::proposer`] has it.
///
/// # Errors
/// What a graph refuses.
pub fn blocked(d: &Drafted) -> Result<Proposer, String> {
    let region = d.model.config.layers;
    // The network sums the token's row and the model's row, and its layer goes on from that sum.
    // Here the past takes the model's row in the sum's place, and the block takes the token's row.
    let first_add = (0..)
        .map(NodeIxWire)
        .zip(&d.graph.nodes)
        .find(|(_, n)| d.graph.ops[n.op].id == ops::ADD);
    let (sum, both) = first_add
        .map(|(at, n)| (at, &n.inputs))
        .ok_or("no sum of a word and a row")?;
    let [(of_token, _), (of_row, _)] = both[..] else {
        return Err("a sum of two".into());
    };
    let attends = d
        .graph
        .nodes
        .iter()
        .find(|n| n.inputs.iter().any(|(_, r)| r.reads_many_steps()))
        .ok_or("no attention")?;
    let kept: Vec<NodeIxWire> = attends
        .inputs
        .iter()
        .filter(|(_, r)| r.reads_many_steps())
        .map(|(n, _)| *n)
        .collect();

    let past = Cut::of(d, &kept, (sum, of_row))?;
    let (keeps, made) = (
        kept.iter()
            .map(|n| past.node_in_part(*n))
            .collect::<Result<Vec<_>, _>>()?,
        past.node_in_part(of_row)?,
    );
    let past = ProposerPart {
        stored_nodes: keeps,
        ..past.part(d, TokenRule::Every, region, made)?
    };

    let block = Cut::of(d, &[d.step.logits], (sum, of_token))?;
    let made = block.node_in_part(d.step.logits)?;
    let block = block.part(
        d,
        TokenRule::Block {
            tokens: ROWS,
            token: FILL,
        },
        region,
        made,
    )?;

    // What the head makes of the token's row in place of the network's last one.
    let embed = d.graph.nodes[of_token.0 as usize].inputs[0].0;
    let mut chain = Cut::of(
        d,
        &[d.step.logits, d.step.settings, d.step.position],
        (d.made, embed),
    )?;
    let bias = chain.node_in_part(d.step.logits)?;
    let (vocab, format, now) = (d.step.vocab, d.model.config.format, |n: NodeIxWire| {
        (n, Reach::Now)
    });
    let g = &mut chain.graph;
    let input = g.op_index(ops::INPUT, &[slot::SETTINGS + 1], Kind::ClientInput)?;
    let row = g.node(input, &[], vocab)?;
    let whole = g.op_index(SLICE, &[1, vocab, 0, vocab], Kind::Continuous)?;
    let own = g.node(whole, &[now(row)], vocab)?;
    let add = g.op_index(ops::ADD, &[vocab, 2, format], Kind::Continuous)?;
    let logits = g.node(add, &[now(own), now(bias)], vocab)?;
    let sample = &d.graph.nodes[d.step.sample.0 as usize];
    let picks = &d.graph.ops[sample.op];
    let op = chain
        .graph
        .op_index(&picks.id, &picks.attributes, picks.kind)?;
    let from = |n: NodeIxWire| {
        if n == d.step.logits {
            Ok(logits)
        } else {
            chain.node_in_part(n)
        }
    };
    let inputs = sample
        .inputs
        .iter()
        .map(|(n, r)| Ok((from(*n)?, *r)))
        .collect::<Result<Vec<_>, String>>()?;
    let settings = chain.node_in_part(d.step.settings)?;
    let draft_token = chain.graph.node(op, &inputs, sample.len)?;
    let pick = Some(ProposerSampling {
        settings,
        proposed_token: draft_token,
        vocab,
    });
    let chain = ProposerPart {
        input_node: Some(row),
        pick,
        ..chain.part(d, TokenRule::One, region, row)?
    };
    Ok(Proposer {
        parts: vec![past, block, chain],
        start_node: d.model.norm_out,
    })
}
