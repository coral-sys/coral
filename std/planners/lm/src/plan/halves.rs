//! **The plans of any model that takes one token a step, on any number of GPUs**
//! ([`plans_on_gpus`]): as many as the placement names, also a single one. The split is data, and
//! the law that the model's line for the operator names judges it. A partition row over N GPUs has
//! extent N and parts `[0, 1)`, `[1, 2)` and so on, since the law counts the axis in units of any
//! whole size. A second cut of the same operator and axis has extent 2N and a third one 4N, since a
//! row is found by its extent. Which nodes are split, and along which axis, follows from the graph
//! and from the model's line for each operator ([`DeviceOpSplit`]). Nothing here names a model.
//!
//! The names here say "half" and "halves". With two GPUs a part is one half; with N it is one of N
//! equal parts.
use super::load::part_len;
use super::{BuildError, PlanLayout, Src, Target, WalkStep};
use crate::walk::{order, Item};
use coral_plan_schema::data::{
    AxisWire, IntervalsWire, OpKindWire, OpListWire, PartUseWire, PolicyWire, RegisteredSpecWire,
    RewriteWire,
};
use coral_plan_schema::experts::EXPERT_PRODUCT;
use coral_plan_schema::graph::{Kind, ModelGraph, Node, RegisteredOp, Reach};
use coral_plan_schema::halves::{LaidOperator, DeviceOpSplit, PARTITION, PARTITION_SECTIONS};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{KernelCatalogWire, PartNeedWire, BatchBucketWire};
use coral_plan_schema::model::ModelWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{Proposer, ProposerPart, TokenModel, ops};
use std::collections::{BTreeMap, BTreeSet};

mod cuts;
mod served;
mod by_rows;
pub use by_rows::ByRows;
pub use coral_plan_schema::experts::SLICE;
pub use served::{
    plans_on_gpus, plans_on_gpus_with_aux_inputs, plans_on_gpus_with_drafter,
    plans_on_gpus_with_extra_plans, plans_on_gpus_with_steps_kept, plans_on_one_gpu_with_drafter,
    survey_with_drafter,
};

/// The op that joins the parts of a value.
pub const CONCAT: &str = "coral/concat";
/// The op that cuts a row of several values inside each of them.
pub const SECTION_SLICE: &str = "coral/section-slice";
/// The op that joins the parts that [`SECTION_SLICE`] cuts.
pub const SECTION_CONCAT: &str = "coral/section-concat";

/// The `shares` equal parts of an axis of `extent` units, in their order. `extent` is a multiple of
/// `shares`.
fn parts(extent: u64, shares: u64) -> Vec<IntervalsWire> {
    let h = extent / shares;
    (0..shares)
        .map(|k| IntervalsWire {
            ranges: vec![(k * h, (k + 1) * h)],
        })
        .collect()
}

/// The split of a graph: the partition rows, one for each distinct op and axis; the rewrite of each
/// split node; and the op rows that the split adds. These are appended, so the model's own rows
/// keep their numbers.
pub struct Split {
    /// How many parts each split node has.
    pub shares: u64,
    /// How many GPUs compute the parts: as many as there are parts, each GPU its own, or a single
    /// one, which computes them one after the other.
    pub cards: u64,
    /// `GraphWire.parts`.
    pub parts: Vec<PartUseWire>,
    /// `PolicyWire.parts`: the law of each partition row.
    pub laws: Vec<RegisteredSpecWire>,
    /// The split nodes, each with its rewrite and its axis.
    pub nodes: Vec<(NodeIxWire, AxisWire)>,
    /// The number of units of a split node's axis, for each node where it is not the number of
    /// parts. The core finds a partition row by its operator, its axis and the number of units. So
    /// if two nodes of one operator are cut in different places, the axis of the second one counts
    /// smaller units, and each has a row of its own.
    pub units: BTreeMap<NodeIxWire, u64>,
    /// The nodes that the first GPU alone computes, whole: the choices, the nodes for which the
    /// model's lines say so, the products that only these read, and those that [`ByRows::first`]
    /// names.
    pub first: Vec<NodeIxWire>,
    /// The choices that several GPUs share, each with the GPU that alone computes it, whole
    /// ([`DeviceOpSplit::owning_device_word`]).
    pub shared: Vec<(NodeIxWire, u64)>,
    /// The values kept for later steps, in a page or as a recurrent state, that each GPU keeps
    /// whole ([`DeviceOpSplit::replicates_state`]). Of the others it keeps its share.
    pub whole: Vec<NodeIxWire>,
    /// Those of `first` that are given to every GPU as soon as they are made, as [`ByRows`] says. A
    /// choice needs no entry here: it is given to every GPU because of its kind.
    pub handed: Vec<NodeIxWire>,
    /// The operators by which the model's lines have weights laid out ([`laid_operators`]).
    pub laid: Vec<LaidOperator>,
}

impl Split {
    /// The rewrite of each node of `g`: a partition for the split nodes, the identity for the rest.
    pub fn cert(&self, nodes: usize) -> Vec<RewriteWire> {
        (0..nodes as u64)
            .map(|n| match self.nodes.iter().find(|(m, _)| m.0 == n) {
                Some((m, axis)) => {
                    let extent = self.extent(*m);
                    RewriteWire::Partition {
                        axis: *axis,
                        extent,
                        parts: parts(extent, self.shares),
                    }
                }
                None => RewriteWire::Identity,
            })
            .collect()
    }
}

impl Split {
    /// Nothing is split: the split for a single GPU.
    pub fn none() -> Split {
        Split {
            shares: 1,
            cards: 1,
            parts: vec![],
            laws: vec![],
            nodes: vec![],
            units: BTreeMap::new(),
            first: vec![],
            shared: vec![],
            whole: vec![],
            handed: vec![],
            laid: vec![],
        }
    }

    /// The units of the axis of split node `n`.
    fn extent(&self, n: NodeIxWire) -> u64 {
        self.units.get(&n).copied().unwrap_or(self.shares)
    }

    /// Whether node `n` is cut along its output, so that each GPU has its share of it.
    pub(super) fn by_output(&self, n: NodeIxWire) -> bool {
        self.nodes.contains(&(n, AxisWire::Output))
    }

    /// The partition row of split node `n` of `g`.
    fn row(&self, g: &ModelGraph, n: NodeIxWire) -> Option<&PartUseWire> {
        let (_, axis) = self.nodes.iter().find(|(m, _)| *m == n)?;
        let op = g.nodes[n.0 as usize].op as u64;
        self.parts
            .iter()
            .find(|p| p.op == op && p.axis == *axis && p.extent == self.extent(n))
    }

    /// Whether input `i` of split node `c` reads split node `s` part for part: `c` slices the input
    /// as the output of `s` is sliced.
    fn chained(&self, g: &ModelGraph, c: NodeIxWire, i: usize, s: NodeIxWire) -> bool {
        match (self.row(g, c), self.row(g, s)) {
            (Some(pc), Some(ps)) => {
                matches!((pc.in_slices.get(i), &ps.out_slices), (Some(Some(a)), Some(b)) if a.ops == b.ops)
            }
            _ => false,
        }
    }

    /// The steps of the walk of the graph `g` over the GPUs. Between two joins the steps of rank 0
    /// come first, then those of rank 1 and so on, so that one kernel of a rank may cover several
    /// of them. A join (all-reduce, or all-gather and permute) is one joint step.
    ///
    /// - A split node: part k on rank k (sub k + 1, the part op), then its combine as a joint step
    ///   if a reader takes the whole value.
    /// - Any other computed node, except those of the first GPU: a copy on each rank, which reads
    ///   the copies that its rank keeps and the combines of split sources.
    /// - A node of the first GPU ([`Split::first`]: the sampler, a choice of experts and their
    ///   weights): rank 0 alone, whole, as on one device. The host reads the sampler's token there.
    ///   One joint step gathers a choice to every rank if the next step reads it on the device, or
    ///   if a node of this step that all ranks compute reads it, so that all ranks use the same
    ///   choice. That gather comes before the first step after the first GPU's own steps, so it
    ///   separates neither the steps of the kernel that chooses nor those of a kernel that all
    ///   ranks run. Nothing here brings the weights of a choice to the other ranks: a kernel over
    ///   all ranks must do that. Otherwise the plan verifier refuses the plan, since nothing gave
    ///   those ranks what they read.
    /// - A choice that one GPU makes of several that share the work ([`Split::shared`]): that rank
    ///   alone, whole, from its own copies. A node that reads such choices, as the final choice
    ///   among their results does, is one joint step, which leaves its value on every rank.
    ///
    /// A part reads the same part of a chained source. It reads a sliced source through its slice
    /// node (sub `1 + slice op`) if the source is a leaf, or a value that the first GPU gave to
    /// all: such a value the GPU cuts itself, in a step before the part. It reads any other source
    /// whole.
    ///
    /// On a single GPU every step is a whole step of that GPU. Between two joins the first parts
    /// come together with the nodes that are not split, the other parts come after them, and a join
    /// is a step like any other.
    pub fn steps(&self, g: &ModelGraph) -> Result<Vec<WalkStep>, String> {
        self.steps_of(g, order(g), &[])
    }

    /// Whether `node` reads a choice that one GPU of several made.
    fn reads_shared(&self, node: &Node) -> bool {
        node.inputs
            .iter()
            .any(|(s, _)| self.shared.iter().any(|(m, _)| m == s))
    }

    /// [`Split::steps`] of the walk `items` of `g`. `whole_later`: the nodes that a later part of
    /// the plan reads whole, even if no node of `g` does.
    pub(super) fn steps_of(
        &self,
        g: &ModelGraph,
        items: Vec<Item>,
        whole_later: &[NodeIxWire],
    ) -> Result<Vec<WalkStep>, String> {
        let leaf = |n: NodeIxWire| g.lasts(n) || g.kind(n) == Kind::ClientInput;
        let handed = |s: NodeIxWire| self.handed.contains(&s);
        let whole = |s: NodeIxWire| {
            if leaf(s) || handed(s) || self.row(g, s).is_some() {
                Src::Node(s, 0)
            } else {
                Src::Copy(s, 0)
            }
        };
        let alone = self.cards == 1;
        // The split nodes that some reader takes whole: their combine is computed.
        let mut combined: Vec<NodeIxWire> = whole_later
            .iter()
            .filter(|n| self.row(g, **n).is_some())
            .copied()
            .collect();
        for (c, node) in g.nodes.iter().enumerate() {
            let c = NodeIxWire(c as u64);
            for (i, (s, _)) in node.inputs.iter().enumerate() {
                let sliced = self
                    .row(g, c)
                    .is_some_and(|p| matches!(p.in_slices.get(i), Some(Some(_))));
                if self.row(g, *s).is_some()
                    && !self.chained(g, c, i, *s)
                    && !sliced
                    && !combined.contains(s)
                {
                    combined.push(*s);
                }
            }
        }
        let first = |n: NodeIxWire| self.first.contains(&n);
        // Whether a node of this step that all ranks compute reads the choice `n`.
        let both_read = |n: NodeIxWire| {
            let reads = |c: usize| {
                g.nodes[c]
                    .inputs
                    .iter()
                    .any(|(s, reach)| *s == n && *reach == Reach::Now)
            };
            g.kind(n) == Kind::Discrete
                && (0..g.nodes.len()).any(|c| reads(c) && !first(NodeIxWire(c as u64)))
        };
        let gather = |n: NodeIxWire| WalkStep {
            by_rows: false,
            item: Item::Gather(n),
            rank: 0,
            joint: true,
            part: PartNeedWire::Whole,
            op: g.nodes[n.0 as usize].op as u64,
            node: Src::Node(n, 0),
            len: g.nodes[n.0 as usize].len,
            inputs: vec![Src::Node(n, 0)],
        };
        // Values of the first GPU that are made and not yet copied to all ranks.
        let mut chosen: Vec<NodeIxWire> = vec![];
        let mut out: Vec<WalkStep> = vec![];
        let mut pending: Vec<Vec<WalkStep>> = (0..self.shares).map(|_| vec![]).collect();
        let flush = |out: &mut Vec<WalkStep>, pending: &mut Vec<Vec<WalkStep>>| {
            for p in pending.iter_mut() {
                out.append(p);
            }
        };
        for item in items {
            let n = item.node();
            let node = &g.nodes[n.0 as usize];
            let joint = |op: u64, inputs: Vec<Src>| WalkStep {
                by_rows: false,
                item,
                rank: 0,
                joint: true,
                part: PartNeedWire::Whole,
                op,
                node: Src::Node(n, 0),
                len: node.len,
                inputs,
            };
            if let Some((_, card)) = self.shared.iter().find(|(m, _)| *m == n) {
                pending[*card as usize].push(WalkStep {
                    rank: *card,
                    joint: false,
                    ..joint(
                        node.op as u64,
                        node.inputs.iter().map(|(s, _)| whole(*s)).collect(),
                    )
                });
                continue;
            }
            if self.reads_shared(node) {
                flush(&mut out, &mut pending);
                out.push(joint(
                    node.op as u64,
                    node.inputs.iter().map(|(s, _)| Src::Node(*s, 0)).collect(),
                ));
                continue;
            }
            if first(n) {
                pending[0].push(WalkStep {
                    joint: false,
                    ..joint(
                        node.op as u64,
                        node.inputs.iter().map(|(s, _)| whole(*s)).collect(),
                    )
                });
                if g.fed().contains(&n) {
                    flush(&mut out, &mut pending);
                    out.push(gather(n));
                } else if handed(n) || both_read(n) {
                    chosen.push(n);
                }
                continue;
            }
            if !chosen.is_empty() {
                flush(&mut out, &mut pending);
                out.extend(chosen.drain(..).map(gather));
            }
            let Some(p) = self.row(g, n) else {
                for (k, steps) in pending.iter_mut().take(self.cards as usize).enumerate() {
                    let k = k as u64;
                    steps.push(WalkStep {
                        by_rows: false,
                        item,
                        rank: k,
                        joint: false,
                        part: if alone {
                            PartNeedWire::Whole
                        } else {
                            PartNeedWire::Copy {
                                rank: k,
                                count: self.cards,
                            }
                        },
                        op: node.op as u64,
                        // What is kept is the GPU's own copy, made before.
                        node: match item {
                            Item::Store(_) if !alone => Src::Copy(n, 0),
                            _ => Src::Node(n, 0),
                        },
                        len: node.len,
                        inputs: node.inputs.iter().map(|(s, _)| whole(*s)).collect(),
                    });
                }
                continue;
            };
            let axis = p.axis;
            for (k, steps) in pending.iter_mut().enumerate() {
                let mut inputs = vec![];
                for (i, (s, _)) in node.inputs.iter().enumerate() {
                    inputs.push(match p.in_slices.get(i) {
                        Some(Some(_)) if self.chained(g, n, i, *s) => Src::Node(*s, k as u64 + 1),
                        Some(Some(ops)) if leaf(*s) => Src::Node(*s, 1 + ops.ops[k]),
                        Some(Some(ops)) if handed(*s) => {
                            let cut = Src::Node(*s, 1 + ops.ops[k]);
                            if !steps.iter().chain(&out).any(|x| x.node == cut) {
                                steps.push(WalkStep {
                                    by_rows: false,
                                    item: Item::Compute(*s),
                                    rank: k as u64,
                                    joint: false,
                                    part: PartNeedWire::Split { axis, index: k as u64, count: self.cards },
                                    op: ops.ops[k],
                                    node: cut,
                                    len: g.nodes[s.0 as usize].len / self.shares,
                                    inputs: vec![Src::Node(*s, 0)],
                                });
                            }
                            cut
                        }
                        Some(Some(_)) => {
                            return Err(format!(
                                "node {} reads node {} sliced: that is no leaf, and no value that was handed over",
                                n.0, s.0
                            ))
                        }
                        _ => whole(*s),
                    });
                }
                let k = k as u64;
                steps.push(WalkStep {
                    by_rows: false,
                    item,
                    rank: if alone { 0 } else { k },
                    joint: false,
                    part: if alone {
                        PartNeedWire::Whole
                    } else {
                        PartNeedWire::Split {
                            axis,
                            index: k,
                            count: self.cards,
                        }
                    },
                    op: p.ops[k as usize],
                    node: Src::Node(n, k + 1),
                    // A part along the output has its share of the elements. One along the
                    // reduction or by experts has a whole partial sum.
                    len: if axis == AxisWire::Output {
                        node.len / self.shares
                    } else {
                        node.len
                    },
                    inputs,
                });
            }
            if matches!(item, Item::Compute(_)) && combined.contains(&n) {
                flush(&mut out, &mut pending);
                let parts = (1..=self.shares).map(|sub| Src::Node(n, sub)).collect();
                out.push(WalkStep {
                    joint: !alone,
                    ..joint(p.combine, parts)
                });
            }
        }
        flush(&mut out, &mut pending);
        Ok(out)
    }
}

/// Builds the partition rows. `g` is the model's graph, which gains the rows of the part ops, the
/// slices and the combines.
struct Rows<'a> {
    g: &'a mut ModelGraph,
    /// How many parts a split node has.
    shares: u64,
    parts: Vec<PartUseWire>,
    /// For each of `parts`, how many rows the slices of its output cut.
    rows: Vec<u64>,
    /// The law of each of `parts`.
    laws: Vec<&'static str>,
}

/// The widths of the values that a row holds side by side.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Held(Vec<u64>);

impl Held {
    /// The width of the row.
    fn width(&self) -> Result<u64, String> {
        let sum = self.0.iter().try_fold(0u64, |sum, w| sum.checked_add(*w));
        sum.filter(|w| *w > 0)
            .ok_or_else(|| "a row of several values has no width".to_string())
    }

    /// The same row with `each` numbers in place of one.
    fn times(&self, each: u64) -> Result<Held, String> {
        let widths = self
            .0
            .iter()
            .map(|w| w.checked_mul(each))
            .collect::<Option<_>>();
        Ok(Held(widths.ok_or("a weight has too many numbers")?))
    }
}

/// The nodes of `g` whose rows hold several values, according to the lines of their readers. A node
/// that makes such a row reads each input of which a GPU has a part cut in the same places, so the
/// rows of those inputs hold the same values. Refused: a row that two readers divide differently.
fn held(g: &ModelGraph, how: &[DeviceOpSplit]) -> Result<BTreeMap<NodeIxWire, Held>, String> {
    let mut of: BTreeMap<NodeIxWire, Held> = BTreeMap::new();
    for (n, node) in g.nodes.iter().enumerate().rev() {
        let (n, op) = (NodeIxWire(n as u64), &g.ops[node.op]);
        let Some(line) = how.iter().find(|h| h.op == op.id && op.id != ops::MATMUL) else {
            continue;
        };
        let word = |i: usize| {
            op.attributes
                .get(i)
                .copied()
                .ok_or(format!("node {} ({}): it has no word {i}", n.0, op.id))
        };
        let own = of.get(&n).cloned();
        for i in line.sliced_inputs {
            let Some((s, _)) = node.inputs.get(*i) else {
                continue;
            };
            let there = match line.row.filter(|r| r.input == *i) {
                Some(r) => {
                    let wide = |[a, b]: &[usize; 2]| {
                        let w = word(*a)?.checked_mul(word(*b)?);
                        w.ok_or(format!(
                            "node {} ({}): a value of its row is too wide",
                            n.0, op.id
                        ))
                    };
                    Some(Held(
                        r.width_words.iter().map(wide).collect::<Result<_, _>>()?,
                    ))
                }
                None => own.clone(),
            };
            let Some(there) = there.filter(|_| g.kind(*s) != Kind::Weight) else {
                continue;
            };
            match of.get(s) {
                Some(known) if *known != there => {
                    return Err(format!(
                        "node {}: its readers divide its row into different values",
                        s.0
                    ));
                }
                _ => of.insert(*s, there),
            };
        }
    }
    Ok(of)
}

/// How the output of a split node is cut: its slices, one for each part, how many rows they cut,
/// and whether each cuts inside several values.
#[derive(Clone)]
struct Cut {
    slices: OpListWire,
    rows: u64,
    sections: bool,
}

impl Rows<'_> {
    fn op_index(&mut self, id: &str, words: &[u64]) -> Result<u64, String> {
        self.g
            .op_index(id, words, Kind::Continuous)
            .map(|r| r as u64)
    }

    /// One GPU's share of `n`. `what` names what `n` counts.
    fn share(&self, n: u64, what: &str) -> Result<u64, String> {
        if n == 0 || !n.is_multiple_of(self.shares) {
            return Err(format!("{what}: {n} has no {} equal parts", self.shares));
        }
        Ok(n / self.shares)
    }

    /// Each GPU's columns of `rows x cols` values.
    fn slices(&mut self, rows: u64, cols: u64) -> Result<OpListWire, String> {
        let h = self.share(cols, "columns")?;
        let ops = (0..self.shares)
            .map(|k| self.op_index(SLICE, &[rows, cols, k * h, h]))
            .collect::<Result<_, _>>()?;
        Ok(OpListWire { ops })
    }

    /// The op that joins the GPUs' parts of `rows` rows, which are `width` wide together.
    fn concat(&mut self, rows: u64, width: u64) -> Result<u64, String> {
        let h = self.share(width, "columns")?;
        let words: Vec<u64> = std::iter::once(rows)
            .chain((0..self.shares).map(|_| h))
            .collect();
        self.op_index(CONCAT, &words)
    }
}

/// In what form an input arrives at an operator that may be split.
enum OperandForm {
    /// Cut into the GPUs' parts, as its maker cut it.
    Halved(Cut),
    /// The operator's own value from the step before.
    Own,
    /// A weight from the checkpoint, with this many numbers.
    Weight(u64),
    /// Whole on each GPU.
    Whole,
}

/// The nodes of a graph of which no GPU computes a part, though their operators can be split.
struct WholeNodes {
    /// Those that only nodes of the first GPU read, directly or through others, if one of these
    /// readers is a choice that the step uses for more than a choice, or a value made with one.
    /// They belong to the first GPU too. So does the name of such a choice: the row of a table that
    /// the choice says, if no node reads it.
    first: Vec<NodeIxWire>,
    /// The products whose readers are all computed whole, in this step and in later ones, with some
    /// of the readers on every GPU. Each GPU computes such a product whole if the product's own
    /// input arrives whole, since a cut result would have to be joined again. If the input arrives
    /// cut, the product is a sum over the GPUs all the same.
    each: Vec<NodeIxWire>,
}

/// The whole nodes of `g`. `first` says whether the first GPU alone computes the nodes with this op
/// row, and `whole` whether every GPU computes them whole, wherever they stand. An operator that
/// takes some of its inputs cut is not `whole`: a line that forgets an input must be refused. A
/// product that is read only by a choice that no node of the step reads, as the sampler's product
/// is, is in neither list: splitting it is worth the join. Nor is one whose choice is read only by
/// another such choice, or to be named, as in a network that looks its choice up in a table of
/// tokens.
fn whole_nodes(
    g: &ModelGraph,
    first: impl Fn(&RegisteredOp) -> bool,
    whole: impl Fn(&RegisteredOp) -> bool,
) -> WholeNodes {
    // For each node, its readers, and whether each reads it in the same step.
    let mut readers: Vec<Vec<(usize, bool)>> = vec![vec![]; g.nodes.len()];
    for (n, node) in g.nodes.iter().enumerate() {
        for (s, reach) in &node.inputs {
            readers[s.0 as usize].push((n, *reach == Reach::Now));
        }
    }
    let now = |n: usize| readers[n].iter().filter(|(_, now)| *now).map(|(r, _)| *r);
    let row = |n: usize| &g.ops[g.nodes[n].op];
    let computed: Vec<usize> = g.computed().iter().map(|n| n.0 as usize).collect();
    // Whether node `n` only names a choice, for the step to give out.
    let names = |n: usize| {
        let by_choice = |(s, reach): &(NodeIxWire, Reach)| {
            *reach == Reach::Now && g.kind(*s) == Kind::Discrete && first(row(s.0 as usize))
        };
        row(n).id == ops::LOOKUP
            && !first(row(n))
            && readers[n].is_empty()
            && g.nodes[n].inputs.first().is_some_and(by_choice)
    };
    // The readers of a node in its own step come after it, here and below. Whether a node with such
    // a row is read in its step for more than a choice: the last of several choices, each of which
    // reads the one before, is what the step gives out, as the sampler's is.
    let mut inside = vec![false; g.nodes.len()];
    for n in computed.iter().copied().rev().filter(|n| first(row(*n))) {
        inside[n] = now(n).any(|r| inside[r] || !first(row(r)) && !names(r));
    }
    let mut firsts = vec![false; g.nodes.len()];
    for n in computed.iter().copied().rev().filter(|n| !first(row(*n))) {
        let read_on = |r: usize| firsts[r] || inside[r];
        // Every GPU needs what a later step reads. For a product this is checked at its node, where
        // its value is asked for.
        let later = row(n).id != ops::MATMUL && readers[n].iter().any(|(_, now)| !*now);
        firsts[n] =
            names(n) || !later && now(n).all(|r| firsts[r] || first(row(r))) && now(n).any(read_on);
    }
    let product = |n: &usize| row(*n).id == ops::MATMUL && !firsts[*n] && !readers[*n].is_empty();
    let reads_whole = |r: usize| first(row(r)) || whole(row(r));
    // The sampler's product: in its own step only choices read it.
    let sampled = |n: usize| now(n).next().is_some() && now(n).all(|r| first(row(r)));
    let each = computed
        .iter()
        .copied()
        .filter(product)
        .filter(|n| !sampled(*n));
    let each = each
        .filter(|n| readers[*n].iter().all(|(r, _)| reads_whole(*r)))
        .map(|n| NodeIxWire(n as u64));
    WholeNodes {
        each: each.collect(),
        first: (0..)
            .map(NodeIxWire)
            .zip(&firsts)
            .filter(|(_, f)| **f)
            .map(|(n, _)| n)
            .collect(),
    }
}

/// Of the nodes `first`, which only choices read, those that a choice made by one GPU of several
/// reads, directly or through others of them. Each GPU computes these for its own choice.
fn read_by_shared(
    g: &ModelGraph,
    first: &[NodeIxWire],
    shared: impl Fn(&RegisteredOp) -> bool,
) -> Vec<NodeIxWire> {
    let mut found: Vec<NodeIxWire> = vec![];
    // The readers of a node in its own step come after it.
    for n in first.iter().rev() {
        let reads = |r: &usize| {
            g.nodes[*r]
                .inputs
                .iter()
                .any(|(s, reach)| s == n && *reach == Reach::Now)
        };
        let counts =
            |r: usize| shared(&g.ops[g.nodes[r].op]) || found.contains(&NodeIxWire(r as u64));
        if (0..g.nodes.len()).filter(reads).any(counts) {
            found.push(*n);
        }
    }
    found
}

/// The op for the token that a step takes on the device, which any model may have
/// (`TokenModel::fed`). Each GPU computes it whole. No model has a line for it.
const FED_TOKEN: DeviceOpSplit = DeviceOpSplit::unsplit(ops::FEED_TOKEN);

/// **The split of the graph `g` over `cards` GPUs**, by the model's lines `how`. `g` gains the
/// added op specs. The nodes are taken in graph order:
/// - A product is split unless a line says otherwise. So are a product with the matrices of many
///   experts and the op that cuts such a matrix out of a weight.
/// - Any other operator is split as its line says.
/// - A choice, such as the sampler, is never split. The first GPU makes it or, if the model's line
///   says that several GPUs share it, the GPU that it names.
/// - The first GPU also computes, whole, a product that only it reads for a choice inside the
///   graph, such as a router's, and what is made only for such a product. The sampler's product is
///   split.
/// - A product with a whole input whose readers are all computed whole is computed whole by every
///   GPU, and so is the op that cuts its matrix out of a weight.
/// - A row that holds several values is cut inside each of them, wherever it is made (`held`).
///
/// On one GPU nothing is split except the operators over whole experts, into a single part, and no
/// other line is used.
///
/// Refused: 0 GPUs. On several GPUs also, naming the node: an operator without a line; a number
/// without an equal part for each GPU; an operator whose inputs arrive cut in another way than its
/// line says, since joining them would cost communication between the GPUs that nobody asked for;
/// and a value kept for a later step, in a page or as a recurrent state, that is not split along
/// its output, unless each GPU computes it whole and its line says that each GPU keeps it whole.
pub fn split(g: &mut ModelGraph, how: &[DeviceOpSplit], cards: u64) -> Result<Split, String> {
    split_with(g, how, cards, (&BTreeSet::new(), None), &[])
}

/// [`split`] over several GPUs, except for the nodes of `apart`, for which no line of `how` is
/// used. Each GPU computes these whole, except those that `rows` names, and a node that reads one
/// of them reads it whole. On one GPU `rows` cuts nothing.
pub fn split_but(
    g: &mut ModelGraph,
    how: &[DeviceOpSplit],
    apart: &BTreeSet<NodeIxWire>,
    rows: Option<&ByRows<'_>>,
    cards: u64,
) -> Result<Split, String> {
    split_with(g, how, cards, (apart, rows), &[])
}

/// [`split`] of the graph `g` of `part`, a part of a network beside the model. Each GPU computes
/// whole the nodes for which the part says so. A value that the part keeps for a later part is
/// checked like one that the part itself reads back.
pub(super) fn split_part(
    g: &mut ModelGraph,
    part: &ProposerPart,
    how: &[DeviceOpSplit],
    cards: u64,
) -> Result<Split, String> {
    split_with(
        g,
        how,
        cards,
        (&part.unsplit_nodes.iter().copied().collect(), None),
        &part.stored_nodes,
    )
}

/// The regions of the values that the network `p` keeps whole on each of `cards` GPUs.
fn kept_whole(p: &Proposer, how: &[DeviceOpSplit], cards: u64) -> Result<Vec<u64>, String> {
    let mut regions = vec![];
    for part in &p.parts {
        let cut = split_part(&mut part.graph.clone(), part, how, cards)?;
        regions.extend(
            cut.whole
                .iter()
                .filter_map(|n| part.region_by_node.get(n.0 as usize).copied().flatten()),
        );
    }
    Ok(regions)
}

/// [`split`], where each GPU computes the nodes `whole` whole, except those that `rows` cuts, and
/// where the values `keeps` are kept though no node of `g` reads them back.
fn split_with(
    g: &mut ModelGraph,
    how: &[DeviceOpSplit],
    cards: u64,
    (whole, rows): (&BTreeSet<NodeIxWire>, Option<&ByRows<'_>>),
    keeps: &[NodeIxWire],
) -> Result<Split, String> {
    match cards {
        0 => Err("no card is none to split over".into()),
        1 => {
            let experts =
                |op: &RegisteredOp| how.iter().any(|h| h.op == op.id && h.experts.is_some());
            let all = g
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| experts(&g.ops[n.op]));
            let which: Vec<_> = all
                .map(|(n, _)| NodeIxWire(n as u64))
                .filter(|n| !whole.contains(n))
                .collect();
            if which.is_empty() {
                Ok(Split {
                    laid: laid_operators(how),
                    ..Split::none()
                })
            } else {
                split_nodes(g, how, 1, Which::Only(&which), &[])
            }
        }
        _ => split_nodes(g, how, cards, Which::But(whole, rows), keeps),
    }
}

/// The nodes `which` of `g` in two halves, both on one GPU. Every other node stays whole, and
/// choices, pages and states are not checked. Refused, beside what [`split`] refuses: an empty
/// `which`, and a node of `which` that cannot be halved.
pub fn split_on_one(
    g: &mut ModelGraph,
    how: &[DeviceOpSplit],
    which: &[NodeIxWire],
) -> Result<Split, String> {
    if which.is_empty() {
        return Err("no node is named to be computed in halves".into());
    }
    let made = split_nodes(g, how, 2, Which::Only(which), &[])?;
    match which
        .iter()
        .find(|n| !made.nodes.iter().any(|(m, _)| m == *n))
    {
        Some(n) => Err(format!(
            "node {}: it was asked for in halves and has none",
            n.0
        )),
        None => Ok(made),
    }
}

/// The nodes that are to be split.
#[derive(Clone, Copy)]
enum Which<'a> {
    /// All nodes that the lines split, except these, which are cut by their rows if the second
    /// field says so.
    But(&'a BTreeSet<NodeIxWire>, Option<&'a ByRows<'a>>),
    /// Only these.
    Only(&'a [NodeIxWire]),
}

/// The nodes of `g` in `shares` parts: all of `which` that the lines split, with one GPU for each
/// part, or only those that `which` names, with all parts on one GPU. `keeps`: the values that are
/// kept though no node of `g` reads them back.
fn split_nodes(
    g: &mut ModelGraph,
    how: &[DeviceOpSplit],
    shares: u64,
    which: Which<'_>,
    keeps: &[NodeIxWire],
) -> Result<Split, String> {
    let alone = matches!(which, Which::Only(_));
    let asked = |n: &NodeIxWire| match which {
        Which::But(apart, _) => !apart.contains(n),
        Which::Only(these) => these.contains(n),
    };
    let mut nodes: Vec<(NodeIxWire, AxisWire)> = vec![];
    let mut row_of: BTreeMap<NodeIxWire, usize> = BTreeMap::new();
    // With one part, the part is the whole row, whatever values it holds.
    let held = if shares == 1 {
        BTreeMap::new()
    } else {
        held(g, how)?
    };
    let (mut first, mut shared) = (vec![], vec![]);
    let computed = g.computed();
    let line = |id: &str| how.iter().chain([&FED_TOKEN]).find(|h| h.op == id);
    let apart = if alone {
        WholeNodes {
            first: vec![],
            each: vec![],
        }
    } else {
        whole_nodes(
            g,
            |row| {
                row.kind == Kind::Discrete || line(&row.id).is_some_and(|h| h.on_first_device_only)
            },
            |row| row.id != ops::MATMUL && line(&row.id).is_some_and(DeviceOpSplit::is_unsplit),
        )
    };
    let each = match shares {
        1 => vec![],
        _ => read_by_shared(g, &apart.first, |row| {
            line(&row.id).is_some_and(|h| h.owning_device_word.is_some())
        }),
    };
    // Whether node `n` is read, and only by such products.
    let for_whole = |g: &ModelGraph, n: NodeIxWire| {
        let mut readers = (0..)
            .map(NodeIxWire)
            .zip(&g.nodes)
            .filter(|(_, r)| r.inputs.iter().any(|(s, _)| *s == n));
        readers.next().is_some_and(|(r, _)| apart.each.contains(&r))
            && readers.all(|(r, _)| apart.each.contains(&r))
    };
    let mut r = Rows {
        g,
        shares,
        parts: vec![],
        rows: vec![],
        laws: vec![],
    };
    for n in computed.into_iter().filter(asked) {
        let node = r.g.nodes[n.0 as usize].clone();
        let op = r.g.ops[node.op].clone();
        let line = line(&op.id);
        if each.contains(&n) {
            continue;
        }
        if let Some(word) = line
            .and_then(|h| h.owning_device_word)
            .filter(|_| shares > 1)
        {
            let card = op
                .attributes
                .get(word)
                .copied()
                .filter(|card| *card < shares);
            let card = card.ok_or(format!(
                "node {} ({}): word {word} names none of the {shares} cards",
                n.0, op.id
            ))?;
            shared.push((n, card));
            continue;
        }
        // What reads such choices is computed by all GPUs together, and it may read nothing else:
        // of any other value each GPU has a copy, and the step could not say whose it reads.
        let of_one = |(s, _): &&(NodeIxWire, Reach)| shared.iter().any(|(m, _)| m == s);
        match node.inputs.iter().filter(of_one).count() {
            0 => {}
            all if all == node.inputs.len() => continue,
            _ => {
                return Err(format!(
                    "node {} ({}): it reads choices of single cards and another value",
                    n.0, op.id
                ))
            }
        }
        if op.kind == Kind::Discrete
            || line.is_some_and(|h| h.on_first_device_only)
            || apart.first.contains(&n)
        {
            first.push(n);
            continue;
        }
        let by_output =
            |s: &NodeIxWire| nodes.iter().any(|(m, a)| m == s && *a == AxisWire::Output);
        let arrives: Vec<bool> = node.inputs.iter().map(|(s, _)| by_output(s)).collect();
        if apart.each.contains(&n) && !arrives.contains(&true) {
            continue;
        }
        let weight = |i: usize| {
            node.inputs
                .get(i)
                .is_some_and(|(s, _)| r.g.kind(*s) == Kind::Weight)
        };
        let own = held.get(&n);
        // An operator has one line, which names the law for each of its splits. A product has none
        // unless a model gives it one.
        let law = line.map_or(
            if own.is_some() {
                PARTITION_SECTIONS
            } else {
                PARTITION
            },
            |h| h.law,
        );
        let of = (node.op as u64, law);
        let cuts_weight =
            op.id == SLICE && weight(0) && line.is_none_or(|h| !h.sliced_inputs.is_empty());
        if cuts_weight && for_whole(r.g, n) {
            continue;
        }
        // A look-up is split in this way if a product has its table as its matrix. One that no node
        // reads is left as it is: a model with images has one that no step computes.
        let read = || {
            r.g.nodes
                .iter()
                .any(|c| c.inputs.iter().any(|(s, _)| *s == n))
        };
        let head = line
            .filter(|h| {
                shares > 1 && op.id == ops::LOOKUP && h.sliced_inputs == [1] && weight(1) && read()
            })
            .and_then(|_| {
                let table = node.inputs[1].0;
                let product = |c: &&Node| {
                    r.g.ops[c.op].id == ops::MATMUL && c.inputs.get(1).is_some_and(|x| x.0 == table)
                };
                r.g.nodes
                    .iter()
                    .find(product)
                    .map(|c| r.g.ops[c.op].attributes.clone())
            });
        let split = if let Some(head) = head {
            r.look_up(of, &op.attributes, &head)
        } else if op.id == ops::MATMUL {
            r.product(of, &op.attributes, &arrives, own)
        } else if let Some(line) = line.filter(|_| !cuts_weight) {
            let comes = |(s, _): &(NodeIxWire, Reach)| match r.g.kind(*s) {
                Kind::Weight => OperandForm::Weight(r.g.nodes[s.0 as usize].len),
                _ if *s == n => OperandForm::Own,
                _ => row_of
                    .get(s)
                    .and_then(|at| r.cut(*at))
                    .map_or(OperandForm::Whole, OperandForm::Halved),
            };
            let ins: Vec<_> = node.inputs.iter().map(comes).collect();
            match line.experts {
                Some(at) => r.whole_experts(of.0, (line, at), &ins, node.len),
                None => r.other(of.0, line, &ins, node.len, own),
            }
        } else if op.id == EXPERT_PRODUCT {
            r.experts(of, &op.attributes, &arrives)
        } else if cuts_weight {
            r.cut_weight(of, &op.attributes)
        } else {
            Err("the model does not say how several cards compute it".into())
        };
        match split {
            Ok(Some(at)) => {
                nodes.push((n, r.parts[at].axis));
                row_of.insert(n, at);
            }
            Ok(None) => {}
            Err(why) => return Err(format!("node {} ({}): {why}", n.0, op.id)),
        }
    }
    let mut handed = vec![];
    if let Which::But(apart, Some(rows)) = which {
        if let Some(n) = rows
            .first
            .iter()
            .chain(rows.cut)
            .find(|n| !apart.contains(n))
        {
            return Err(format!(
                "node {}: a card has its rows, and it is no node of a value's own steps",
                n.0
            ));
        }
        if let Some(n) = rows.first.iter().find(|n| rows.cut.contains(n)) {
            return Err(format!(
                "node {}: the first card alone makes it, and each makes its rows",
                n.0
            ));
        }
        let mut cut = rows.cut.to_vec();
        cut.sort_unstable();
        cut.dedup();
        for n in cut {
            let id = r.g.ops[r.g.nodes[n.0 as usize].op].id.clone();
            let at = r
                .by_rows(n, rows.lines)
                .map_err(|why| format!("node {} ({id}): {why}", n.0))?;
            nodes.push((n, AxisWire::Output));
            row_of.insert(n, at);
        }
        first.extend(rows.first);
        handed = rows.handed(r.g);
    }
    let Rows { parts, laws, .. } = r;
    let id = |n: &NodeIxWire| &g.ops[g.nodes[n.0 as usize].op].id;
    let whole = |n: &NodeIxWire| {
        let one_card = first.contains(n) || shared.iter().any(|(m, _)| m == n);
        let computed = !one_card && !nodes.iter().any(|(m, _)| m == n);
        !alone && computed && line(id(n)).is_some_and(|h| h.replicates_state)
    };
    let kept: Vec<_> = g
        .nodes_read_over_steps()
        .into_iter()
        .chain(keeps.iter().copied())
        .collect();
    let whole: Vec<_> = kept
        .iter()
        .copied()
        .chain(g.carried())
        .filter(whole)
        .collect();
    let halved = |n: &NodeIxWire| {
        whole.contains(n) || nodes.iter().any(|(m, a)| m == n && *a == AxisWire::Output)
    };
    if let Some(n) = kept.iter().find(|n| !alone && !halved(n)) {
        return Err(format!(
            "node {}: a card's page holds its share of each kept value, and this one is not cut",
            n.0
        ));
    }
    if let Some(n) = g.carried().iter().find(|n| !alone && !halved(n)) {
        return Err(format!(
            "node {}: a card holds its share of each state, and this one is not cut",
            n.0
        ));
    }
    let laws = laws
        .iter()
        .map(|law| RegisteredSpecWire {
            id: law.to_string(),
            attributes: vec![],
        })
        .collect();
    let units = row_of
        .into_iter()
        .map(|(n, at)| (n, parts[at].extent))
        .filter(|(_, units)| *units != shares)
        .collect();
    let cards = if alone { 1 } else { shares };
    Ok(Split {
        shares,
        cards,
        parts,
        laws,
        nodes,
        units,
        first,
        shared,
        whole,
        handed,
        laid: laid_operators(how),
    })
}

/// On how many GPUs a model is served, and how several of them compute its operators: what a target
/// says about its plans.
#[derive(Clone, Copy, Debug)]
pub struct Parallelism<'a> {
    /// The numbers of GPUs.
    serves: &'a [usize],
    /// A line for each operator that needs one. Empty for a model that one GPU computes whole.
    how: &'a [DeviceOpSplit],
    /// The nodes that one GPU computes in two halves, if a kernel takes them so. Only
    /// [`Parallelism::in_halves`] names any, and it serves one GPU.
    halved: Option<&'a [NodeIxWire]>,
    /// The nodes that are one value on all cards, and which of them each card computes for its own
    /// rows alone.
    own_rows: Option<&'a super::OwnRows>,
}

impl<'a> Parallelism<'a> {
    /// One GPU, which computes everything whole.
    pub const ONE: Parallelism<'static> = Parallelism {
        serves: &[1],
        how: &[],
        halved: None,
        own_rows: None,
    };

    /// These numbers of GPUs, by the model's lines.
    pub const fn of(serves: &'a [usize], how: &'a [DeviceOpSplit]) -> Parallelism<'a> {
        Parallelism {
            serves,
            how,
            halved: None,
            own_rows: None,
        }
    }

    /// One GPU, which computes the nodes `halved` in two halves by the lines `how`, one after the
    /// other ([`split_on_one`]), and everything else whole: for a kernel that takes a wide product
    /// as several narrow ones.
    pub const fn in_halves(how: &'a [DeviceOpSplit], halved: &'a [NodeIxWire]) -> Parallelism<'a> {
        Parallelism {
            serves: &[1],
            how,
            halved: Some(halved),
            own_rows: None,
        }
    }

    /// The same, where the nodes of `own_rows` are one value on all cards, and each card computes
    /// its own rows of them in large steps.
    pub const fn by_rows(self, own_rows: &'a super::OwnRows) -> Parallelism<'a> {
        Parallelism {
            own_rows: Some(own_rows),
            ..self
        }
    }

    /// Refused: `at` has a number of GPUs that is not served, or none.
    fn serve(&self, at: &Placement) -> Result<(), BuildError> {
        let given = at.devices.len();
        if given > 0 && self.serves.contains(&given) {
            Ok(())
        } else {
            Err(BuildError::OtherCards {
                given,
                serves: self.serves.to_vec(),
            })
        }
    }
}

/// Kernels, and the classes of plan invocations that they are for.
pub type ForInvocations<'a> = (&'a KernelCatalogWire, &'a [BatchBucketWire]);

/// The further plans of a model whose requests have auxiliary inputs
/// ([`plans_on_gpus_with_aux_inputs`]).
#[derive(Clone, Copy)]
pub struct AuxInputKernels<'a> {
    /// The plans that compute such a value. A plan invocation computes one, so each class has one
    /// step.
    pub makes: ForInvocations<'a>,
    /// How the GPUs compute it together. `None`: each computes all of it.
    pub rows: Option<ByRows<'a>>,
    /// The plans whose steps read one: the model's own steps again. Empty: no step of the model
    /// reads any.
    pub reads: ForInvocations<'a>,
}

/// Whether a step of `steps` reads the part that op spec `op` cuts out of weight `leaf`.
pub(super) fn reads_part(steps: &[WalkStep], leaf: NodeIxWire, op: u64) -> bool {
    steps
        .iter()
        .flat_map(|s| &s.inputs)
        .any(|s| *s == Src::Node(leaf, 1 + op))
}

/// **`m` with the parts of the weights of the network `p` that each of `cards` GPUs holds**, where
/// both are cut by the lines `how`. The model's graph gains a node, made by the load step
/// ([`ModelGraph::add_loaded_node`]), for each part that no step of the model reads. If there is no
/// such part, `m` is returned unchanged. Refused: what [`split`] refuses for either graph, a weight
/// of `p` that is not one of the model's, and a reference without a load step.
pub fn with_parts_for(
    mut m: TokenModel,
    p: &Proposer,
    how: &[DeviceOpSplit],
    cards: u64,
) -> Result<TokenModel, String> {
    let mut of_model = m.graph.clone();
    let steps = split_but(
        &mut of_model,
        how,
        &BTreeSet::from([p.start_node]),
        None,
        cards,
    )?
    .steps(&of_model)?;
    for part in &p.parts {
        let mut g = part.graph.clone();
        let parts = split_part(&mut g, part, how, cards)?.steps(&g)?;
        for s in parts.iter().flat_map(|s| &s.inputs) {
            let Src::Node(own, sub @ 1..) = *s else {
                continue;
            };
            if g.kind(own) != Kind::Weight {
                continue;
            }
            let row = &g.ops[sub as usize - 1];
            let (_, leaf) = part
                .weights
                .iter()
                .find(|(n, _)| *n == own)
                .ok_or(format!("node {} has no weight", own.0))?;
            let at = of_model
                .ops
                .iter()
                .position(|r| (&r.id, &r.attributes) == (&row.id, &row.attributes));
            if at.is_some_and(|at| reads_part(&steps, *leaf, at as u64))
                || made_part(&m.graph, *leaf, row).is_some()
            {
                continue;
            }
            let spec = RegisteredSpecWire {
                id: row.id.clone(),
                attributes: row.attributes.clone(),
            };
            let len = part_len(&spec, &laid_operators(how)).ok_or(format!(
                "{} {:?} cuts no equal part",
                row.id, row.attributes
            ))?;
            let op = m.graph.op_index(&row.id, &row.attributes, row.kind)?;
            m.graph.add_loaded_node(op, *leaf, len)?;
            m.region_of.push(None);
        }
    }
    // The reference gains the same nodes in its load step, which is its last stage. No other node
    // reads them.
    let data = &mut m.reference.data;
    let first = data.graph.nodes.len();
    if first == m.graph.nodes.len() {
        return Ok(m);
    }
    let load = data
        .graph
        .stages
        .last_mut()
        .ok_or("the reference has no load step")?;
    load.nodes.extend(first as u64..m.graph.nodes.len() as u64);
    data.graph
        .nodes
        .extend(m.graph.node_data().into_iter().skip(first));
    data.graph.kinds = m.graph.kinds();
    data.graph.lens = m.graph.lens();
    data.ops = m.graph.registered_specs();
    Ok(m)
}

/// The operators that cut a GPU's part out of a weight, beside those that lay it out anew.
const CUTS: [&str; 2] = [SLICE, SECTION_SLICE];

/// The operators by which the lines `how` have weights laid out as a GPU's kernel reads them.
pub fn laid_operators(how: &[DeviceOpSplit]) -> Vec<LaidOperator> {
    how.iter()
        .filter_map(|line| line.experts?.weight_layout)
        .flat_map(|laid| [laid.codes_by, laid.scales_by])
        .collect()
}

/// **Nothing that a step computes or emits depends on what the load step makes for a network beside
/// the model.** In the reference `m`, each node of the load step (its last stage) that is not a
/// weight is a cut of a weight, or lays one out by an operator of `laid`. It is in no other stage,
/// no stage emits it, and no node reads it. So the tokens that a claim is about are those of the
/// model without these nodes.
///
/// # Errors
/// The first node for which one of these conditions fails.
pub fn loaded_stands_alone(m: &ModelWire, laid: &[LaidOperator]) -> Result<(), String> {
    let g = &m.graph;
    let is_weight = |n: u64| {
        let op = g.nodes.get(n as usize).map(|node| node.op as usize);
        op.and_then(|op| g.kinds.get(op)) == Some(&OpKindWire::Weight)
    };
    let Some((load, steps)) = g.stages.split_last() else {
        return Ok(());
    };
    let made: BTreeSet<u64> = load
        .nodes
        .iter()
        .copied()
        .filter(|n| !is_weight(*n))
        .collect();
    for n in &made {
        let node = &g.nodes[*n as usize];
        let id = &m.ops[node.op as usize].id;
        if !CUTS.contains(&&id[..]) && laid.iter().all(|l| l.id != id) {
            return Err(format!(
                "node {n} of the load step is {id}, which cuts no weight"
            ));
        }
        if let Some(i) = node.inputs.iter().find(|i| !is_weight(i.source.base.0)) {
            return Err(format!(
                "node {n} of the load step reads node {}, which is no weight",
                i.source.base.0
            ));
        }
        if steps.iter().any(|s| s.nodes.contains(n)) {
            return Err(format!("node {n} of the load step stands in a step too"));
        }
        if g.stages.iter().any(|s| s.outputs.contains(n)) {
            return Err(format!("node {n} of the load step is given out"));
        }
    }
    let read = |n: usize| {
        g.nodes[n]
            .inputs
            .iter()
            .map(|i| i.source.base.0)
            .find(|s| made.contains(s))
    };
    match (0..g.nodes.len()).find_map(|n| read(n).map(|s| (n, s))) {
        Some((n, s)) => Err(format!(
            "node {n} reads node {s}, which the load step makes for the network beside the model"
        )),
        None => Ok(()),
    }
}

/// The node of `g` that the load step makes from weight `leaf` by the cut `row`.
pub(super) fn made_part(
    g: &ModelGraph,
    leaf: NodeIxWire,
    row: &RegisteredOp,
) -> Option<NodeIxWire> {
    let is = |n: &&NodeIxWire| {
        let node = &g.nodes[n.0 as usize];
        let op = &g.ops[node.op];
        (&op.id, &op.attributes) == (&row.id, &row.attributes)
            && node.inputs.first().is_some_and(|(s, _)| *s == leaf)
    };
    g.loaded.iter().find(is).copied()
}

/// What `then` makes of the layout of `m` on the GPUs of `at` and of the target. `on_these` makes
/// the target from the values that each GPU keeps whole. `apart`: nodes that each GPU computes
/// whole though a line would cut them. An error of the target is returned before one of the split.
fn laid_out<R>(
    m: &TokenModel,
    on: &Parallelism<'_>,
    at: &Placement,
    apart: &BTreeSet<NodeIxWire>,
    on_these: impl FnOnce(&[NodeIxWire]) -> Result<Target, BuildError>,
    then: impl FnOnce(PlanLayout<'_>, &Target) -> Result<R, BuildError>,
) -> Result<R, BuildError> {
    let mut graph = m.graph.clone();
    let split = match on.halved {
        None => split_but(&mut graph, on.how, apart, None, at.devices.len() as u64),
        Some(which) => split_on_one(&mut graph, on.how, which),
    };
    let layer_of = |n: NodeIxWire| m.region_of.get(n.0 as usize).copied().flatten();
    let t = on_these(split.as_ref().map_or(&[], |s| &s.whole))?;
    let mut layout = split
        .and_then(|s| s.layout(m, &graph, &layer_of))
        .map_err(BuildError::NoSplit)?;
    if let Some(own_rows) = on.own_rows {
        layout.own_rows = own_rows.clone();
    }
    then(layout, &t)
}

impl Split {
    /// What the builder walks for `m` with this split. `graph` is the model's graph with the rows
    /// that the split added, and `layer_of` gives the region of each node.
    pub fn layout<'a>(
        self,
        m: &TokenModel,
        graph: &'a ModelGraph,
        layer_of: &'a (dyn Fn(NodeIxWire) -> Option<u64> + Sync),
    ) -> Result<PlanLayout<'a>, String> {
        let steps = self.steps(graph)?;
        let mg = m.reference.clone();
        let mut g1 = mg.data.graph;
        g1.kinds = graph.kinds();
        let cert = self.cert(g1.nodes.len());
        let policy = PolicyWire {
            ops: graph.registered_specs(),
            codecs: mg.codecs,
            decode: mg.data.decode,
            laws: vec![],
            parts: self.laws,
        };
        g1.parts = self.parts;
        let place = |of: &RegisteredSpecWire| {
            policy
                .codecs
                .iter()
                .position(|c| c == of)
                .map(|at| at as u64)
        };
        let weight_file_formats = mg
            .data
            .weights
            .iter()
            .filter_map(|w| Some((w.node.0, place(&w.codec)?)))
            .collect();
        Ok(PlanLayout {
            own_rows: crate::plan::OwnRows::default(),
            graph,
            reference_graph: g1,
            policy,
            leaves: mg.data.leaves,
            steps,
            cert,
            layer_of,
            weight_file_formats,
            laid: self.laid,
        })
    }
}

#[cfg(test)]
mod tests;
