//! **The graph with each attention taken a key head at a time** ([`by_key_head`]), made from the
//! usual one. An attention of several key heads becomes as many attentions of one key head each,
//! over the runs of its queries, keys and values that are that head's, and their results stand side
//! by side. The runs of the keys and of the values are what a step keeps, and each head has a
//! region of its own for them ([`ByKeyHead::regions`]): so a head's key lies beside its value.
//!
//! **For several ranks the number of the shared expert's gate is made by each of them, and the
//! first one counts for all** ([`for_ranks`]). No rank knows that another one has the same row, bit
//! for bit; so what every rank uses has to come from one of them, and the graph says which. The
//! numbers stand side by side in a row, and the first is taken. A proved law says
//! that this is the number (`coral/first-of-equals`), and `tests/plans/tests/qwen_query_heads.rs`
//! holds the graph to it.
//!
//! It is the same model: `tests/plans/tests/qwen_key_heads.rs` holds it against the usual graph by
//! the verified check of a rewritten graph, which proves that the values are the same.
use crate::graph::own_ops;
use coral_plan_schema::graph::{Kind, ModelGraph, Node, Reach, RegisteredOp};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::{ops, RegionWire};

/// A graph made from another one, and which nodes are which.
#[derive(Clone, Debug)]
pub struct ByKeyHead {
    /// The graph.
    pub graph: ModelGraph,
    /// For each node of the old graph the one that has its value.
    pub now: Vec<NodeIxWire>,
    /// For each node of the new graph the old one that it was made of.
    pub was: Vec<NodeIxWire>,
    /// For each node of the new graph the key head whose key, value or attention it is; `None`:
    /// every other node, the queries' runs among them.
    pub head: Vec<Option<u64>>,
}

/// `g` with every attention of several key heads as one attention a key head. All other nodes stay
/// as they are, in their order.
///
/// # Errors
/// An attention that does not take a row of queries of this step and the keys and values of one
/// reach, or whose heads and rows have no equal share for each key head; a node that reads one that
/// comes after it.
pub fn by_key_head(g: &ModelGraph) -> Result<ByKeyHead, String> {
    by_query_heads(g, 1)
}

/// [`by_key_head`], and the query heads that read one key head are `runs` attentions, each of a run
/// of them, on the same keys and values. The results of all of them stand side by side in one row.
/// With as many runs as chips hold one key head, each chip has an attention of its own.
///
/// # Errors
/// As [`by_key_head`], and query heads of a key head that have no equal share for each run.
pub fn by_query_heads(g: &ModelGraph, runs: u64) -> Result<ByKeyHead, String> {
    taken_apart(g, runs, false)
}

/// [`by_query_heads`] for as many ranks as that makes attentions of a layer, each with one of them:
/// and the number of the shared expert's gate is the first of equal ones, of which each rank makes
/// one.
///
/// # Errors
/// As [`by_query_heads`].
pub fn for_ranks(g: &ModelGraph, runs: u64) -> Result<ByKeyHead, String> {
    taken_apart(g, runs, runs > 1)
}

/// Both, the gate of the first rank if `first_gate`.
fn taken_apart(g: &ModelGraph, runs: u64, first_gate: bool) -> Result<ByKeyHead, String> {
    let mut made = ByKeyHead {
        graph: ModelGraph::default(),
        now: vec![],
        was: vec![],
        head: vec![],
    };
    let key_heads = |op: &RegisteredOp| {
        (op.id == ops::ATTENTION).then(|| op.attributes.get(2).copied().unwrap_or(0))
    };
    // One attention a rank: so many ranks there are.
    let ranks = g.ops.iter().find_map(key_heads).unwrap_or(1) * runs;
    let gates = |n: usize| {
        let reads = |c: &Node| {
            let first = c.inputs.first().map(|(s, _)| s.0 as usize);
            g.ops[c.op].id == own_ops::GATED_SIGMOID && first == Some(n)
        };
        g.ops[g.nodes[n].op].id == ops::MATMUL && g.nodes[n].len == 1 && g.nodes.iter().any(reads)
    };
    for (n, node) in g.nodes.iter().enumerate() {
        let op = &g.ops[node.op];
        let at = match key_heads(op) {
            Some(heads) if heads != 1 => made
                .apart(node, &op.attributes, heads, runs)
                .map_err(|why| format!("node {n} ({}): {why}", op.id))?,
            _ => {
                let own = made.graph.nodes.len();
                let now = |(s, reach): &(NodeIxWire, Reach)| match made.now.get(s.0 as usize) {
                    Some(s) => Ok((*s, *reach)),
                    // A state is made of itself a step before.
                    None if s.0 as usize == n => Ok((NodeIxWire(own as u64), *reach)),
                    None => Err(format!(
                        "node {n} ({}): it reads node {} behind it",
                        op.id, s.0
                    )),
                };
                let inputs: Vec<_> = node.inputs.iter().map(now).collect::<Result<_, _>>()?;
                let op = made.graph.op_index(&op.id, &op.attributes, op.kind)?;
                if first_gate && gates(n) {
                    made.first_of_equals(op, &inputs, ranks)?
                } else {
                    made.graph.node(op, &inputs, node.len)?
                }
            }
        };
        made.now.push(at);
        made.was
            .resize(made.graph.nodes.len(), NodeIxWire(n as u64));
        made.head.resize(made.graph.nodes.len(), None);
    }
    let now = |all: &[NodeIxWire]| all.iter().map(|n| made.now[n.0 as usize]).collect();
    (made.graph.emitting, made.graph.loaded) = (now(&g.emitting), now(&g.loaded));
    Ok(made)
}

/// One key head's share of `n`.
fn share(n: u64, heads: u64) -> Result<u64, String> {
    match n.checked_div(heads) {
        Some(own) if own > 0 && n.is_multiple_of(heads) => Ok(own),
        _ => Err(format!(
            "{n} has no equal share for each of {heads} heads or runs"
        )),
    }
}

impl ByKeyHead {
    /// The regions `old`, of which `of` says which a node of the old graph names, for the new
    /// graph: the region of an attention that was taken apart is one region a key head, each with
    /// an equal share of its bytes. There only the nodes of that head name it; the nodes around the
    /// attention name none.
    #[must_use]
    pub fn regions(
        &self,
        old: &[RegionWire],
        of: &[Option<u64>],
    ) -> (Vec<RegionWire>, Vec<Option<u64>>) {
        let of = |n: usize| of[self.was[n].0 as usize];
        let nodes = 0..self.graph.nodes.len();
        let heads = |r: u64| {
            let own = nodes.clone().filter(|n| of(*n) == Some(r));
            own.filter_map(|n| self.head[n]).max().map(|last| last + 1)
        };
        let (mut regions, mut first) = (vec![], vec![]);
        for (r, region) in (0..).zip(old) {
            let heads = heads(r);
            first.push((regions.len() as u64, heads.is_some()));
            let shares = heads.unwrap_or(1);
            let one = RegionWire {
                cell_bytes: region.cell_bytes / shares,
                ..*region
            };
            regions.extend((0..shares).map(|_| one));
        }
        let now = |n: usize| {
            let (at, apart) = first[of(n)? as usize];
            if apart {
                Some(at + self.head[n]?)
            } else {
                Some(at)
            }
        };
        (regions, nodes.clone().map(now).collect())
    }

    /// The attention `node` with these words as `heads` attentions, each as `runs`, and the node of
    /// their results side by side.
    fn apart(
        &mut self,
        node: &Node,
        words: &[u64],
        heads: u64,
        runs: u64,
    ) -> Result<NodeIxWire, String> {
        let [(q, Reach::Now), (k, kept), (v, also)] = node.inputs[..] else {
            return Err("it takes no queries of this step, keys and values".into());
        };
        if kept != also {
            return Err("its keys and values are not of the same steps".into());
        }
        let [q, k, v] = [q, k, v].map(|n| self.now[n.0 as usize]);
        let mut own = words.to_vec();
        for w in own.iter_mut().skip(1).take(2) {
            *w = share(*w, heads)?;
        }
        own[1] = share(own[1], runs)?;
        let len = share(share(node.len, heads)?, runs)?;
        let one_run = self.op(ops::ATTENTION, &own)?;
        // The plan builder makes a unit of nodes that stand one behind the other. So what the step
        // keeps stands together, for one store, and the attentions stand together behind it, each
        // behind its queries.
        let mut kept_by = vec![];
        for head in 0..heads {
            let both = [self.run(k, head, heads)?, self.run(v, head, heads)?];
            both.iter().for_each(|n| self.is_of(*n, head));
            kept_by.push(both);
        }
        let mut queries = vec![];
        let mut all = vec![];
        for (head, [k, v]) in (0..).zip(kept_by) {
            let q = self.run(q, head, heads)?;
            if runs == 1 {
                all.push(self.attention(one_run, head, [q, k, v], kept, len)?);
            } else {
                queries.push((head, [q, k, v]));
            }
        }
        // Several runs are of several chips, and one unit makes the attentions of all: so all runs
        // of the queries stand first.
        let mut cut = vec![];
        for (head, [q, k, v]) in queries {
            for run in 0..runs {
                cut.push((head, [self.run(q, run, runs)?, k, v]));
            }
        }
        for (head, reads) in cut {
            all.push(self.attention(one_run, head, reads, kept, len)?);
        }
        let widths = all.iter().map(|_| len);
        let words: Vec<u64> = std::iter::once(1).chain(widths).collect();
        let side_by_side = self.op(own_ops::CONCAT, &words)?;
        self.graph.node(side_by_side, &all, node.len)
    }

    /// The one number that `op` makes of `inputs`, made `ranks` times over, and of these equal
    /// numbers the first.
    fn first_of_equals(
        &mut self,
        op: usize,
        inputs: &[(NodeIxWire, Reach)],
        ranks: u64,
    ) -> Result<NodeIxWire, String> {
        let mut all = vec![];
        for _ in 0..ranks {
            all.push((self.graph.node(op, inputs, 1)?, Reach::Now));
        }
        let words: Vec<u64> = (0..=ranks).map(|_| 1).collect();
        let side_by_side = self.op(own_ops::CONCAT, &words)?;
        let row = self.graph.node(side_by_side, &all, ranks)?;
        self.run(row, 0, ranks)
    }

    /// The attention `op` over key head `head`: its queries of this step, and the keys and values
    /// of the steps `kept`.
    fn attention(
        &mut self,
        op: usize,
        head: u64,
        [q, k, v]: [NodeIxWire; 3],
        kept: Reach,
        len: u64,
    ) -> Result<(NodeIxWire, Reach), String> {
        let inputs = [(q, Reach::Now), (k, kept), (v, kept)];
        let n = self.graph.node(op, &inputs, len)?;
        self.is_of(n, head);
        Ok((n, Reach::Now))
    }

    /// The numbers of the row `of` that are share `head` of `heads`.
    fn run(&mut self, of: NodeIxWire, head: u64, heads: u64) -> Result<NodeIxWire, String> {
        let width = self.graph.nodes[of.0 as usize].len;
        let own = share(width, heads)?;
        let op = self.op(own_ops::SLICE, &[1, width, head * own, own])?;
        self.graph.node(op, &[(of, Reach::Now)], own)
    }

    /// Node `n` keeps something of key head `head`, or reads what is kept.
    fn is_of(&mut self, n: NodeIxWire, head: u64) {
        self.head.resize(n.0 as usize, None);
        self.head.push(Some(head));
    }

    fn op(&mut self, id: &str, words: &[u64]) -> Result<usize, String> {
        self.graph.op_index(id, words, Kind::Continuous)
    }
}
