//! The law of a row of rows on a small row: it takes the row's pieces in any runs, and refuses each
//! planted fault for its reason. The one that matters most is a node that reads one input twice.
use coral_graph_ir::data::{
    InputData, LawUseData, LenRuleData, NodeData, NodeIdData, PickData, RegisteredSpec,
};
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::operators;
use coral_graph_ir::plugin::law::LawSpec;
use coral_rewrite_dense::row_of_rows::{RowOfRows, RowRefusal};
use coral_op_dense::copy::{Concat, Slice};

operators! {
    type Ops = [Slice, Concat];
    struct Held;
}
type Law = RowOfRows<Held>;

const PLACES: u64 = 2;
const WIDTHS: [u64; 4] = [3, 1, 2, 5];
/// The replaced node.
const ROW: u64 = 9;

/// Node `base`.`sub`, of this step.
fn reads(base: u64, sub: u64) -> InputData {
    InputData {
        source: NodeIdData {
            base: NodeIx(base),
            sub,
        },
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    }
}

/// One use of the law, to be planted with a fault.
struct Use {
    ops: Vec<RegisteredSpec>,
    node: NodeData,
    law: LawUseData,
}

impl Use {
    fn op(&mut self, words: Vec<u64>) -> u64 {
        self.ops.push(RegisteredSpec {
            id: "coral/concat".into(),
            attributes: words,
        });
        self.ops.len() as u64 - 1
    }

    /// The join of `WIDTHS`, as runs of so many pieces.
    fn of(runs: &[usize]) -> Use {
        let node = NodeData {
            op: 0,
            inputs: (0..WIDTHS.len() as u64).map(|k| reads(k, 0)).collect(),
        };
        let mut all = Use {
            ops: vec![],
            node: node.clone(),
            law: LawUseData {
                law: 0,
                node: ROW,
                nodes: vec![],
                lens: vec![],
            },
        };
        let words = |widths: &[u64]| [&[PLACES], widths].concat();
        all.op(words(&WIDTHS));
        let id = |sub: u64| NodeIdData {
            base: NodeIx(ROW),
            sub,
        };
        let (mut parts, mut wide, mut from) = (vec![], vec![], 0);
        for (sub, many) in (1..).zip(runs) {
            let own = from..from + many;
            let sum = WIDTHS[own.clone()].iter().sum();
            let op = all.op(words(&WIDTHS[own.clone()]));
            let inputs = node.inputs[own].to_vec();
            parts.push((id(sub), NodeData { op, inputs }));
            let rule = LenRuleData {
                konst: PLACES * sum,
                coeff: 0,
                of: id(0),
            };
            all.law.lens.push((id(sub), rule));
            wide.push(sum);
            from += many;
        }
        let top = NodeData {
            op: all.op(words(&wide)),
            inputs: (1..=runs.len() as u64).map(|sub| reads(ROW, sub)).collect(),
        };
        all.law.nodes = [vec![(id(0), top)], parts].concat();
        all
    }

    fn check(&self) -> Result<(), &'static str> {
        <Law as LawSpec<Ops>>::check_rewrite(&self.ops, &[], &self.law, &self.node)
    }

    fn words(&mut self, sub: usize) -> &mut Vec<u64> {
        let op = self.law.nodes[sub].1.op;
        &mut self.ops[op as usize].attributes
    }
}

/// **A length that is not the run's own is refused by a phrase of its own.** No proof needs this
/// check, so this test is all that holds it.
#[test]
fn another_length_of_a_run_is_refused() {
    type Plant = fn(&mut LenRuleData);
    let plants: [(&str, Plant); 4] = [
        ("one more", |rule| rule.konst += 1),
        ("the width alone", |rule| rule.konst /= PLACES),
        ("a part of the row's length", |rule| rule.coeff = 1),
        ("the row's length alone", |rule| {
            (rule.konst, rule.coeff) = (0, 1);
        }),
    ];
    for (what, plant) in plants {
        for run in 0..2 {
            let mut planted = Use::of(&[1, 3]);
            plant(&mut planted.law.lens[run].1);
            let why = planted.check();
            assert_eq!(why, Err(RowRefusal::RunSize.cause()), "{what}, run {run}");
        }
    }
}

/// Every way to cut four pieces into runs: 8 of 8.
#[test]
fn a_row_in_any_runs_is_taken() {
    let all: [&[usize]; 8] = [
        &[4],
        &[1, 3],
        &[2, 2],
        &[3, 1],
        &[1, 1, 2],
        &[1, 2, 1],
        &[2, 1, 1],
        &[1, 1, 1, 1],
    ];
    for runs in all {
        assert_eq!(Use::of(runs).check(), Ok(()), "{runs:?}");
    }
}

/// **A node that reads one input twice is refused by a phrase of its own**, wherever the two stand,
/// also where all else is right.
#[test]
fn a_node_that_reads_one_input_twice_is_refused() {
    for runs in [&[2, 2][..], &[1, 3], &[4], &[1, 1, 1, 1]] {
        for (a, b) in [(0, 1), (0, 3), (1, 2), (2, 3)] {
            let mut twice = Use::of(runs);
            twice.node.inputs[b] = twice.node.inputs[a].clone();
            let all = twice.node.inputs.clone();
            let mut from = 0;
            for (_, part) in &mut twice.law.nodes[1..] {
                let many = part.inputs.len();
                part.inputs = all[from..from + many].to_vec();
                from += many;
            }
            let why = twice.check();
            assert_eq!(why, Err(RowRefusal::ReadTwice.cause()), "{runs:?} {a} {b}");
        }
    }
}

#[test]
fn each_other_fault_is_refused_for_its_reason() {
    type Plant = fn(&mut Use);
    let plants: [(&str, Plant, RowRefusal); 13] = [
        (
            "two pieces exchanged, in one run",
            |u| u.law.nodes[1].1.inputs.swap(0, 1),
            RowRefusal::Pieces,
        ),
        (
            "two pieces exchanged, over two runs",
            |u| {
                let one = u.law.nodes[1].1.inputs[0].clone();
                u.law.nodes[1].1.inputs[0] =
                    std::mem::replace(&mut u.law.nodes[2].1.inputs[1], one);
            },
            RowRefusal::Pieces,
        ),
        (
            "a run leaves its last piece out",
            |u| {
                u.law.nodes[2].1.inputs.pop();
                u.words(2).pop();
            },
            RowRefusal::LeftOut,
        ),
        (
            "a run leaves its first piece out",
            |u| {
                u.law.nodes[2].1.inputs.remove(0);
                u.words(2).remove(1);
            },
            RowRefusal::Pieces,
        ),
        (
            "the widths of the last join exchanged",
            |u| u.words(0).swap(1, 2),
            RowRefusal::TopWords,
        ),
        (
            "the widths of a run exchanged",
            |u| u.words(1).swap(1, 2),
            RowRefusal::RunWords,
        ),
        (
            "a run of other places",
            |u| u.words(2)[0] += 1,
            RowRefusal::RunWords,
        ),
        (
            "the runs read in another order",
            |u| u.law.nodes[0].1.inputs.swap(0, 1),
            RowRefusal::TopInputs,
        ),
        (
            "a run of the step before",
            |u| u.law.nodes[0].1.inputs[1].lo = 1,
            RowRefusal::TopInputs,
        ),
        (
            "a run of no piece",
            |u| u.law.nodes[1].1.inputs.clear(),
            RowRefusal::RunLength,
        ),
        (
            "a node of the law under another number",
            |u| u.law.nodes[2].0.sub = 3,
            RowRefusal::NodeIds,
        ),
        (
            "a piece that is a node of the law",
            |u| u.node.inputs[1] = reads(ROW, 1),
            RowRefusal::ReadsOwn,
        ),
        (
            "a node that is no join",
            |u| u.ops[0].id = "coral/slice".into(),
            RowRefusal::NotARow,
        ),
    ];
    for (what, plant, why) in plants {
        let mut planted = Use::of(&[2, 2]);
        plant(&mut planted);
        assert_eq!(planted.check(), Err(why.cause()), "{what}");
    }
    let right = Use::of(&[2, 2]);
    let words = <Law as LawSpec<Ops>>::check_rewrite(&right.ops, &[1], &right.law, &right.node);
    assert_eq!(words, Err(RowRefusal::LawWords.cause()));
}
