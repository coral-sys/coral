//! The optimizer: ordinary Rust, outside every proof. It splits each matrix product that has enough
//! units for the parts asked for, along the axis that leaves the longest part the least work.
use crate::Proposal;
use coral_graph_ir::data::{
    AxisData, GraphData, IntervalsData, NodeData, OpKindData, OpListData, PartUseData, RewriteData,
    RegisteredSpec,
};
use crate::RowTables;
use std::collections::BTreeMap;

/// Why the optimizer makes no proposal at all. A graph without a product to split is no such case:
/// its nodes all stay as they are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Unfit {
    /// Fewer than two parts are no split.
    FewerThanTwoParts,
    /// The operators' table and the kinds, or the nodes and their lengths, differ in number.
    TablesDiffer,
    /// The graph lists splits already.
    AlreadySplit,
}

/// The half-open run of units that a part has.
type Run = (u64, u64);

/// The words of a matrix product: `places` rows of `inner` numbers times a weight of `out` rows of
/// `inner`.
#[derive(Clone, Copy)]
struct Product {
    places: u64,
    out: u64,
    inner: u64,
    format: u64,
}

impl Product {
    fn words(self) -> [u64; 4] {
        [self.places, self.out, self.inner, self.format]
    }
}

/// The two ways to split a product.
#[derive(Clone, Copy)]
enum Cut {
    /// By the rows of the weight. The parts' results are joined.
    Rows,
    /// By the numbers that are summed over. The parts' results are added.
    Sums,
}

/// Proposes a split in `parts` parts of each matrix product of `graph` that has at least `parts`
/// units along one of its axes. The parts are as even as they can be; the first ones are one unit
/// longer when the units do not divide. Every other node stays as it is.
pub fn propose(graph: &GraphData, policy: &RowTables, parts: u64) -> Result<Proposal, Unfit> {
    if parts < 2 {
        return Err(Unfit::FewerThanTwoParts);
    }
    if policy.ops.len() != graph.kinds.len() || graph.lens.len() != graph.nodes.len() {
        return Err(Unfit::TablesDiffer);
    }
    if !graph.parts.is_empty() || !policy.parts.is_empty() {
        return Err(Unfit::AlreadySplit);
    }
    let mut rows = Rows::after(policy);
    // Nodes of one operator share its split: a table has one row for it.
    let mut splits: BTreeMap<u64, RewriteData> = BTreeMap::new();
    for node in &graph.nodes {
        let rewrite = match product_at(graph, policy, node) {
            None => RewriteData::Identity,
            Some(z) => {
                if let Some(split) = splits.get(&node.op) {
                    split.clone()
                } else if let Some(cut) = best_cut(z, parts) {
                    let split = rows.split(node.op, z, cut, parts);
                    splits.insert(node.op, split.clone());
                    split
                } else {
                    RewriteData::Identity
                }
            }
        };
        rows.proposal.rewrites.push(rewrite);
    }
    Ok(rows.proposal)
}

/// The product that `node` computes, when it is one whose inputs have the lengths that its words
/// say.
fn product_at(graph: &GraphData, policy: &RowTables, node: &NodeData) -> Option<Product> {
    let spec = policy.ops.get(usize::try_from(node.op).ok()?)?;
    let (&[places, out, inner, format], [x, weight]) =
        (spec.attributes.as_slice(), node.inputs.as_slice())
    else {
        return None;
    };
    let len = |base: u64| graph.lens.get(usize::try_from(base).ok()?).copied();
    let fits = spec.id == "coral/matmul"
        && len(x.source.base.0) == Some(places.checked_mul(inner)?)
        && len(weight.source.base.0) == Some(out.checked_mul(inner)?)
        && places.checked_mul(out).is_some();
    fits.then_some(Product {
        places,
        out,
        inner,
        format,
    })
}

/// The cut whose longest part has the least work, the rows first when both have the same. `None`:
/// neither axis has a unit for each part.
fn best_cut(z: Product, parts: u64) -> Option<Cut> {
    let work = |units: u64, each: u64| {
        (units >= parts).then(|| u128::from(units.div_ceil(parts)) * u128::from(each))
    };
    match (work(z.out, z.inner), work(z.inner, z.out)) {
        (Some(rows), Some(sums)) if sums < rows => Some(Cut::Sums),
        (Some(_), _) => Some(Cut::Rows),
        (None, Some(_)) => Some(Cut::Sums),
        (None, None) => None,
    }
}

/// `units` in `parts` runs, one behind the other, whose lengths differ by one at the most.
fn runs(units: u64, parts: u64) -> Vec<Run> {
    let (least, longer) = (units / parts, units % parts);
    let start = |k: u64| k * least + k.min(longer);
    (0..parts).map(|k| (start(k), start(k + 1))).collect()
}

/// A proposal in the making, and the number of its next operator.
struct Rows {
    proposal: Proposal,
    next_op: u64,
}

impl Rows {
    fn after(policy: &RowTables) -> Rows {
        let proposal = Proposal {
            ops: vec![],
            kinds: vec![],
            parts: vec![],
            laws: vec![],
            rewrites: vec![],
        };
        Rows {
            proposal,
            next_op: policy.ops.len() as u64,
        }
    }

    fn op(&mut self, id: &str, words: &[u64]) -> u64 {
        self.proposal.ops.push(RegisteredSpec {
            id: id.to_string(),
            attributes: words.to_vec(),
        });
        self.proposal.kinds.push(OpKindData::Continuous);
        self.next_op += 1;
        self.next_op - 1
    }

    /// For each run the slice that takes it, `each` numbers a unit, out of `rows` rows of `units`
    /// units.
    fn slices(&mut self, cut: &[Run], units: u64, rows: u64, each: u64) -> Option<OpListData> {
        let ops = cut.iter().map(|&(lo, hi)| {
            self.op(
                "coral/slice",
                &[rows, units * each, lo * each, (hi - lo) * each],
            )
        });
        Some(OpListData { ops: ops.collect() })
    }

    /// Adds the split of the product `z`, which operator `op` is, and gives the rewrite that asks
    /// for it.
    fn split(&mut self, op: u64, z: Product, cut: Cut, parts: u64) -> RewriteData {
        let units = match cut {
            Cut::Rows => z.out,
            Cut::Sums => z.inner,
        };
        let cuts = runs(units, parts);
        let part = |&(lo, hi): &Run| match cut {
            Cut::Rows => Product { out: hi - lo, ..z },
            Cut::Sums => Product {
                inner: hi - lo,
                ..z
            },
        };
        let ops = cuts
            .iter()
            .map(|run| self.op("coral/matmul", &part(run).words()))
            .collect();
        let axis = match cut {
            Cut::Rows => AxisData::Output,
            Cut::Sums => AxisData::Reduction,
        };
        let intervals: Vec<IntervalsData> = cuts
            .iter()
            .map(|&run| IntervalsData { ranges: vec![run] })
            .collect();
        let (combine, in_axes, in_slices, out_slices) = match cut {
            Cut::Rows => {
                let widths = cuts.iter().map(|&(lo, hi)| hi - lo);
                let join: Vec<u64> = std::iter::once(z.places).chain(widths).collect();
                (
                    self.op("coral/concat", &join),
                    vec![None, Some(AxisData::Output)],
                    vec![None, self.slices(&cuts, units, 1, z.inner)],
                    self.slices(&cuts, units, z.places, 1),
                )
            }
            Cut::Sums => (
                self.op("coral/add", &[z.places * z.out, parts, z.format]),
                vec![Some(AxisData::Output), Some(AxisData::Reduction)],
                vec![
                    self.slices(&cuts, units, z.places, 1),
                    self.slices(&cuts, units, z.out, 1),
                ],
                None,
            ),
        };
        self.proposal.parts.push(PartUseData {
            op,
            axis: axis.clone(),
            extent: units,
            parts: intervals.clone(),
            ops,
            combine,
            in_axes,
            in_slices,
            out_slices,
        });
        self.proposal.laws.push(RegisteredSpec {
            id: "coral/partition".to_string(),
            attributes: vec![],
        });
        RewriteData::Partition {
            axis,
            extent: units,
            parts: intervals,
        }
    }
}
