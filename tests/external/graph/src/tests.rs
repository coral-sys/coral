//! A true rewrite and a false one that is as well formed.
use super::check;
use coral_graph_verifier::certificate::check_admissible;
use coral_graph_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::plugin::specs::{GraphSpecs, LibraryRefusal, SpecKind};
use coral_graph_ir::refusal::GraphRefusal;

const HALVES: [(u64, u64); 2] = [(0, 2), (2, 4)];

/// The rows that name the operators and the law of the split.
struct Rows {
    ops: Vec<RegisteredSpec>,
    parts: Vec<RegisteredSpec>,
}

impl Rows {
    fn lent(&self) -> GraphSpecs<'_> {
        GraphSpecs {
            ops: &self.ops,
            laws: &[],
            parts: &self.parts,
        }
    }
}

/// The operators of the graph, a number for each, with their kinds.
#[derive(Default)]
struct Table(Vec<RegisteredSpec>, Vec<OpKindData>);

impl Table {
    fn op(&mut self, id: &str, words: &[u64], kind: OpKindData) -> u64 {
        self.0.push(RegisteredSpec {
            id: id.to_string(),
            attributes: words.to_vec(),
        });
        self.1.push(kind);
        self.0.len() as u64 - 1
    }

    /// One slice a part: `rows` rows of 4 units of `w`.
    fn slices(&mut self, parts: &[(u64, u64)], rows: u64, w: u64) -> Option<OpListData> {
        let slice = |&(lo, hi): &(u64, u64)| {
            self.op(
                "coral/slice",
                &[rows, 4 * w, lo * w, (hi - lo) * w],
                OpKindData::Continuous,
            )
        };
        Some(OpListData {
            ops: parts.iter().map(slice).collect(),
        })
    }
}

fn node(op: u64, reads: &[u64]) -> NodeData {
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
    NodeData {
        op,
        inputs: reads.iter().map(now).collect(),
    }
}

/// Two rows of 6 (node 0) times a weight of 4 rows of 6 (node 1), split in the two halves of the
/// weight's rows. Half `i` reads the part `read[i]` of the weight.
fn split(read: [(u64, u64); 2]) -> (GraphData, Vec<RewriteData>, Rows) {
    let mut t = Table::default();
    let input = t.op("coral/input", &[12], OpKindData::ClientInput);
    let weight = t.op("coral/weight", &[0, 24], OpKindData::Weight);
    let whole = t.op("coral/matmul", &[2, 4, 6, 0], OpKindData::Continuous);
    let half = |t: &mut Table| t.op("coral/matmul", &[2, 2, 6, 0], OpKindData::Continuous);
    let ops = vec![half(&mut t), half(&mut t)];
    let combine = t.op("coral/concat", &[2, 2, 2], OpKindData::Continuous);
    let parts = || {
        HALVES
            .iter()
            .map(|&p| IntervalsData { ranges: vec![p] })
            .collect()
    };
    let partition = PartUseData {
        op: whole,
        axis: AxisData::Output,
        extent: 4,
        parts: parts(),
        ops,
        combine,
        in_axes: vec![None, Some(AxisData::Output)],
        in_slices: vec![None, t.slices(&read, 1, 6)],
        out_slices: t.slices(&HALVES, 2, 1),
    };
    let reference = GraphData {
        nodes: vec![node(input, &[]), node(weight, &[]), node(whole, &[0, 1])],
        kinds: t.1,
        laws: vec![],
        parts: vec![partition],
        stages: vec![StageData {
            nodes: vec![0, 1, 2],
            outputs: vec![2],
        }],
        lens: vec![12, 24, 8],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    };
    let rewrites = vec![
        RewriteData::Identity,
        RewriteData::Identity,
        RewriteData::Partition {
            axis: AxisData::Output,
            extent: 4,
            parts: parts(),
        },
    ];
    let rows = Rows {
        ops: t.0,
        parts: vec![RegisteredSpec {
            id: "coral/partition".to_string(),
            attributes: vec![],
        }],
    };
    (reference, rewrites, rows)
}

#[test]
fn a_true_split_is_accepted() {
    let (reference, rewrites, rows) = split(HALVES);
    assert_eq!(check(&reference, &rewrites, &rows.lent()), Ok(()));
}

/// Each half reads the other half's rows of the weight. The certificate alone cannot tell: the law
/// does, and nothing else.
#[test]
fn a_false_split_is_refused_by_its_law_alone() {
    let (reference, rewrites, rows) = split([HALVES[1], HALVES[0]]);
    assert_eq!(check_admissible(&reference, &rewrites, &mut 0), Ok(()));
    let cause = "partition: an input's slices are not the parts' runs";
    let refused =
        LibraryRefusal::LawRefused(SpecKind::Partition, 0, "coral/partition".to_string(), cause);
    assert_eq!(
        check(&reference, &rewrites, &rows.lent()),
        Err(GraphRefusal::Library(refused))
    );
}
