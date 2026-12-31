//! The optimizer over many shapes. Each answer goes through the verified check, and the parts that
//! came out are held against an own search for the best split.
#![allow(
    clippy::result_large_err,
    reason = "a refusal carries what a user reads"
)]
use coral_graph_verifier::check_admissible;
use coral_graph_verifier::model_graph::refuse_node;
use coral_graph_ir::data::*;
use external_optimizer::RowTables;
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::plugin::specs::{check_graph_specs, LibraryRefusal, SpecKind};
use coral_graph_ir::refusal::GraphRefusal;
use external_graph::{Laws, Operators};
use external_optimizer::{adopt, propose, Optimized, Proposal, Unfit};
use std::collections::BTreeSet;

/// The half-open run of units that a part has.
type Run = (u64, u64);
/// Moves one bound of a part.
type Shift = fn(&mut u64);

/// What the structure says of a certificate whose bounds do not fit together, and of such a row.
const REWRITE_COVER: &str =
    "split's parts are not one ascending interval each that cover the extent";
const ROW_COVER: &str =
    "parts table has a use whose parts are not one ascending interval each that cover the extent";

/// A model in the making.
struct Model {
    graph: GraphData,
    policy: RowTables,
}

impl Model {
    /// The number of the operator. Equal ones are one row.
    fn op(&mut self, id: &str, words: &[u64], kind: OpKindData) -> u64 {
        if let Some(at) = self
            .policy
            .ops
            .iter()
            .position(|spec| spec.id == id && spec.attributes == words)
        {
            return at as u64;
        }
        self.policy.ops.push(RegisteredSpec {
            id: id.to_string(),
            attributes: words.to_vec(),
        });
        self.graph.kinds.push(kind);
        self.policy.ops.len() as u64 - 1
    }

    fn node(&mut self, op: u64, reads: &[u64], len: u64) -> u64 {
        let now = |&b: &u64| InputData {
            source: NodeIdData {
                base: NodeIx(b),
                sub: 0,
            },
            edge: 0,
            lo: 0,
            hi: Some(1),
            pick: PickData::Each,
        };
        self.graph.nodes.push(NodeData {
            op,
            inputs: reads.iter().map(now).collect(),
        });
        self.graph.lens.push(len);
        self.graph.nodes.len() as u64 - 1
    }
}

/// `places` rows go through one product after the other, each with the weight `(out, inner)` of its
/// own. Node 0 is the input; product `k` is node `2 k + 2`, and its weight the node before.
fn chain(places: u64, weights: &[(u64, u64)]) -> Model {
    let graph = GraphData {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    };
    let policy = RowTables {
        ops: vec![],
        laws: vec![],
        parts: vec![],
    };
    let mut m = Model { graph, policy };
    let first = places * weights[0].1;
    let input = m.op("coral/input", &[first], OpKindData::ClientInput);
    let mut read = m.node(input, &[], first);
    for (k, &(out, inner)) in weights.iter().enumerate() {
        let weight = m.op("coral/weight", &[k as u64, out * inner], OpKindData::Weight);
        let weight = m.node(weight, &[], out * inner);
        let product = m.op(
            "coral/matmul",
            &[places, out, inner, places % 2],
            OpKindData::Continuous,
        );
        read = m.node(product, &[read, weight], places * out);
    }
    m.graph.stages.push(StageData {
        nodes: (0..=read).collect(),
        outputs: vec![read],
    });
    m
}

/// What came of a node.
#[derive(PartialEq, Eq, Debug)]
enum Fate {
    /// It stays.
    Whole,
    /// Split by the rows of its weight, in these runs.
    Rows(Vec<Run>),
    /// Split by the numbers it sums over, in these runs.
    Sums(Vec<Run>),
}

fn bounds(parts: &[IntervalsData]) -> Vec<Run> {
    parts
        .iter()
        .map(|p| {
            assert_eq!(p.ranges.len(), 1);
            p.ranges[0]
        })
        .collect()
}

fn fate(rewrite: &RewriteData) -> Fate {
    match rewrite {
        RewriteData::Identity => Fate::Whole,
        RewriteData::Partition {
            axis: AxisData::Output,
            parts,
            ..
        } => Fate::Rows(bounds(parts)),
        RewriteData::Partition {
            axis: AxisData::Reduction,
            parts,
            ..
        } => Fate::Sums(bounds(parts)),
        _ => panic!("no rewrite of this optimizer"),
    }
}

fn fates(o: &Optimized) -> Vec<Fate> {
    o.rewrites.iter().map(fate).collect()
}

fn asked(m: &Model, parts: u64) -> Proposal {
    propose(&m.graph, &m.policy, parts).unwrap()
}

fn adopted(m: &Model, proposal: Proposal) -> Result<Optimized, GraphRefusal> {
    adopt(m.graph.clone(), m.policy.clone(), proposal)
}

/// Optimizes and adopts. Nodes that are no product stay whole.
fn optimized(m: &Model, parts: u64) -> Optimized {
    let o = adopted(m, asked(m, parts)).unwrap();
    assert_eq!(o.rewrites.len(), m.graph.nodes.len());
    for (b, rewrite) in o.rewrites.iter().enumerate() {
        assert!([2, 4].contains(&b) || fate(rewrite) == Fate::Whole);
    }
    o
}

/// The row of the partition table that node `b` is split by.
fn row_of(o: &Optimized, b: usize) -> usize {
    let (op, runs) = (o.graph.nodes[b].op, fate(&o.rewrites[b]));
    let same = |u: &PartUseData| match u.axis {
        AxisData::Output => Fate::Rows(bounds(&u.parts)) == runs,
        _ => Fate::Sums(bounds(&u.parts)) == runs,
    };
    o.graph
        .parts
        .iter()
        .position(|u| u.op == op && same(u))
        .unwrap()
}

/// The runs lie one behind the other from 0 to `units`, and their lengths differ by one at the
/// most. Gives the longest, and whether all are the same.
fn longest(runs: &[Run], units: u64) -> (u64, bool) {
    assert_eq!((runs[0].0, runs[runs.len() - 1].1), (0, units));
    assert!(runs.windows(2).all(|two| two[0].1 == two[1].0));
    let lens: Vec<u64> = runs.iter().map(|&(lo, hi)| hi - lo).collect();
    let (least, most) = (*lens.iter().min().unwrap(), *lens.iter().max().unwrap());
    assert!(least >= 1 && most - least <= 1);
    (most, least == most)
}

/// The least work that the longest part can have: the smallest length that `parts` parts of an axis
/// can all keep to, on the better axis. `None`: no axis has a unit for each part.
fn best_work(out: u64, inner: u64, parts: u64) -> Option<u64> {
    let on = |units: u64, each: u64| {
        (units >= parts).then(|| (1..=units).find(|len| len * parts >= units).unwrap() * each)
    };
    [on(out, inner), on(inner, out)].into_iter().flatten().min()
}

/// **Every shape is split in the best way, or left whole when it has too few units, and the check
/// accepts each.** 300 shapes; each axis is met with even and with uneven parts.
#[test]
fn every_shape_is_split_as_well_as_it_can_be_and_accepted() {
    let (mut kinds, mut split, mut whole) = (BTreeSet::new(), 0, 0);
    for (places, out, inner, parts) in (1..=3)
        .flat_map(|p| (1..=5).flat_map(move |o| (1..=5).map(move |i| (p, o, i))))
        .flat_map(|(p, o, i)| (2..=5).map(move |n| (p, o, i, n)))
    {
        let o = optimized(&chain(places, &[(out, inner)]), parts);
        let best = best_work(out, inner, parts);
        let (runs, units, each, by_rows) = match fate(&o.rewrites[2]) {
            Fate::Whole => {
                assert_eq!(
                    (best, o.graph.parts.len()),
                    (None, 0),
                    "{places} {out} {inner} in {parts}"
                );
                whole += 1;
                continue;
            }
            Fate::Rows(runs) => (runs, out, inner, true),
            Fate::Sums(runs) => (runs, inner, out, false),
        };
        let (most, even) = longest(&runs, units);
        assert_eq!(runs.len() as u64, parts);
        assert_eq!(Some(most * each), best, "{places} {out} {inner} in {parts}");
        // Each part is a product of its own size.
        for (k, &(lo, hi)) in runs.iter().enumerate() {
            let spec = &o.policy.ops[o.graph.parts[0].ops[k] as usize];
            let (rows, sums) = if by_rows {
                (hi - lo, inner)
            } else {
                (out, hi - lo)
            };
            assert_eq!(
                (spec.id.as_str(), &spec.attributes[..]),
                ("coral/matmul", &[places, rows, sums, places % 2][..])
            );
        }
        kinds.insert((by_rows, even));
        split += 1;
    }
    assert_eq!((split + whole, kinds.len()), (300, 4));
    assert!(split > 0 && whole > 0);
}

/// Four shapes with their cuts written out: each axis with even and with uneven parts.
#[test]
fn four_shapes_and_their_cuts() {
    let cut = |places, out, inner, parts| {
        fates(&optimized(&chain(places, &[(out, inner)]), parts))
            .pop()
            .unwrap()
    };
    assert_eq!(cut(2, 4, 6, 2), Fate::Rows(vec![(0, 2), (2, 4)]));
    assert_eq!(cut(1, 7, 2, 3), Fate::Rows(vec![(0, 3), (3, 5), (5, 7)]));
    assert_eq!(
        cut(1, 3, 8, 4),
        Fate::Sums(vec![(0, 2), (2, 4), (4, 6), (6, 8)])
    );
    assert_eq!(cut(3, 7, 5, 3), Fate::Sums(vec![(0, 2), (2, 4), (4, 5)]));
}

/// Two products, and only the first has four units along an axis.
#[test]
fn a_product_that_is_too_small_stays_whole_beside_one_that_is_split() {
    let o = optimized(&chain(2, &[(3, 8), (2, 3)]), 4);
    let split = Fate::Sums(vec![(0, 2), (2, 4), (4, 6), (6, 8)]);
    assert_eq!(
        fates(&o),
        [Fate::Whole, Fate::Whole, split, Fate::Whole, Fate::Whole]
    );
    assert_eq!(o.graph.parts.len(), 1);
}

/// Two products that can both be split, each best along another axis, in both orders.
#[test]
fn each_product_is_split_along_its_own_best_axis() {
    let halves = |n: u64| vec![(0, n), (n, 2 * n)];
    let o = optimized(&chain(2, &[(6, 4), (5, 6)]), 2);
    assert_eq!(
        (fate(&o.rewrites[2]), fate(&o.rewrites[4])),
        (Fate::Rows(halves(3)), Fate::Sums(halves(3)))
    );
    assert_eq!(
        (row_of(&o, 2), row_of(&o, 4), o.graph.parts.len()),
        (0, 1, 2)
    );
    let o = optimized(&chain(2, &[(5, 6), (4, 5)]), 2);
    assert_eq!(
        (fate(&o.rewrites[2]), fate(&o.rewrites[4])),
        (Fate::Sums(halves(3)), Fate::Rows(halves(2)))
    );
    assert_eq!(
        (row_of(&o, 2), row_of(&o, 4), o.graph.parts.len()),
        (0, 1, 2)
    );
}

/// Two nodes of one operator are split by one row: the table may not list a split twice.
#[test]
fn nodes_of_one_operator_share_a_row() {
    let o = optimized(&chain(1, &[(5, 5), (5, 5)]), 2);
    assert_eq!(o.graph.nodes[2].op, o.graph.nodes[4].op);
    assert_eq!(fate(&o.rewrites[2]), Fate::Rows(vec![(0, 3), (3, 5)]));
    assert_eq!(
        (row_of(&o, 2), row_of(&o, 4), o.graph.parts.len()),
        (0, 0, 1)
    );
}

/// Nothing to split is an answer and no error: every node stays, no row is added, and the check
/// accepts.
#[test]
fn a_graph_with_nothing_to_split_stays_as_it_is() {
    let m = chain(2, &[(1, 1)]);
    let o = optimized(&m, 2);
    assert!(fates(&o).iter().all(|f| *f == Fate::Whole));
    assert_eq!(
        (o.policy.ops.len(), o.graph.parts.len()),
        (m.policy.ops.len(), 0)
    );
}

#[test]
fn what_the_optimizer_does_not_take_is_refused_by_name() {
    let mut m = chain(1, &[(4, 4)]);
    assert_eq!(
        propose(&m.graph, &m.policy, 1).err(),
        Some(Unfit::FewerThanTwoParts)
    );
    let o = optimized(&m, 2);
    assert_eq!(
        propose(&o.graph, &o.policy, 2).err(),
        Some(Unfit::AlreadySplit)
    );
    m.graph.kinds.pop();
    assert_eq!(
        propose(&m.graph, &m.policy, 2).err(),
        Some(Unfit::TablesDiffer)
    );
}

/// The caller's tables with the rows of a proposal, not checked.
fn grown(m: &Model, proposal: &Proposal) -> (GraphData, RowTables) {
    let (mut graph, mut policy) = (m.graph.clone(), m.policy.clone());
    graph.kinds.extend(proposal.kinds.iter().cloned());
    graph.parts.extend(proposal.parts.iter().cloned());
    policy.ops.extend(proposal.ops.iter().cloned());
    policy.parts.extend(proposal.laws.iter().cloned());
    (graph, policy)
}

/// What the laws alone say of a proposal's rows.
fn laws_say(m: &Model, proposal: &Proposal) -> Result<(), LibraryRefusal> {
    let (graph, policy) = grown(m, proposal);
    check_graph_specs::<Operators, Laws>(&policy.lent(), &graph)
}

fn by_the_law(cause: &'static str) -> LibraryRefusal {
    LibraryRefusal::LawRefused(SpecKind::Partition, 0, "coral/partition".to_string(), cause)
}

/// A model that is split by rows, and one that is split by sums. Node 2 is the product.
fn split_models() -> [(Model, u64, u64); 2] {
    [(chain(2, &[(7, 2)]), 3, 7), (chain(2, &[(3, 8)]), 4, 8)]
}

fn bound_of_the_rewrite(p: &mut Proposal) -> &mut u64 {
    match &mut p.rewrites[2] {
        RewriteData::Partition { parts, .. } => &mut parts[1].ranges[0].0,
        _ => panic!("node 2 is split"),
    }
}

/// **A gap or an overlap of one unit is refused**, on either axis: the start of the second part is
/// moved by one, and nothing else. The same proposal without that change is accepted. In the
/// rewrite, in its row, or in both, the structure refuses, and has one cause for the two faults.
/// The law, asked alone, tells them apart.
#[test]
fn a_gap_and_an_overlap_are_refused() {
    let gap = "partition: a part starts after the part ahead of it ends";
    let overlap = "partition: a part starts before the part ahead of it ends";
    for (m, parts, extent) in split_models() {
        assert_eq!(adopted(&m, asked(&m, parts)).map(|_| ()), Ok(()));
        assert_eq!(laws_say(&m, &asked(&m, parts)), Ok(()));
        let shifts: [(Shift, &'static str); 2] = [(|lo| *lo += 1, gap), (|lo| *lo -= 1, overlap)];
        for (shift, cause) in shifts {
            let mut p = asked(&m, parts);
            shift(bound_of_the_rewrite(&mut p));
            let refused = refuse_node(REWRITE_COVER, Some(NodeIx(2)), extent);
            assert_eq!(adopted(&m, p).map(|_| ()), Err(refused));

            let mut p = asked(&m, parts);
            shift(&mut p.parts[0].parts[1].ranges[0].0);
            assert_eq!(laws_say(&m, &p), Err(by_the_law(cause)));
            assert_eq!(
                adopted(&m, p).map(|_| ()),
                Err(refuse_node(ROW_COVER, None, 0))
            );

            let mut p = asked(&m, parts);
            shift(bound_of_the_rewrite(&mut p));
            shift(&mut p.parts[0].parts[1].ranges[0].0);
            assert_eq!(laws_say(&m, &p), Err(by_the_law(cause)));
            assert_eq!(
                adopted(&m, p).map(|_| ()),
                Err(refuse_node(ROW_COVER, None, 0))
            );
        }
    }
}

/// Two parts that read each other's piece of the weight: the structure accepts the proposal, and
/// `adopt` refuses it by its law alone.
#[test]
fn a_false_split_that_is_well_formed_is_refused_by_its_law() {
    let cause = "partition: an input's slices are not the parts' runs";
    for (m, parts, _) in split_models() {
        let mut p = asked(&m, parts);
        p.parts[0].in_slices[1].as_mut().unwrap().ops.swap(0, 1);
        let (graph, _) = grown(&m, &p);
        assert_eq!(check_admissible(&graph, &p.rewrites, &mut 0), Ok(()));
        assert_eq!(
            adopted(&m, p).map(|_| ()),
            Err(GraphRefusal::Library(by_the_law(cause)))
        );
    }
}

/// A node of the caller's that names the first number behind the caller's table: a proposal could
/// give it a meaning. It is refused, though the proposal has a row there.
#[test]
fn a_proposal_cannot_give_a_node_its_meaning() {
    let mut m = chain(1, &[(4, 4)]);
    let p = asked(&m, 2);
    let behind = m.policy.ops.len() as u64;
    assert!(!p.ops.is_empty());
    m.graph.nodes[2].op = behind;
    let refused = refuse_node("operation without a kind", Some(NodeIx(2)), behind);
    assert_eq!(adopted(&m, p).map(|_| ()), Err(refused));

    // Nor can it make up for a row that the caller's table lacks.
    let mut m = chain(1, &[(4, 4)]);
    let p = asked(&m, 2);
    m.graph.kinds.pop();
    let rows = LibraryRefusal::SpecCount {
        kind: SpecKind::Op,
        specs: 3,
        named: 2,
    };
    assert_eq!(adopted(&m, p).map(|_| ()), Err(GraphRefusal::Library(rows)));
}
