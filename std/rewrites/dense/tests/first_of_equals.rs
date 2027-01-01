//! The law of the first of equal numbers on one small product: it takes any number of them, and
//! refuses each planted fault for its reason. The one that matters most is a number that is made of
//! another input than the others.
use coral_graph_ir::data::{
    InputData, LawUseData, LenRuleData, NodeData, NodeIdData, PickData, RegisteredSpec,
};
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::operators;
use coral_graph_ir::plugin::law::LawSpec;
use coral_op_dense::copy::{Concat, Slice};
use coral_op_dense::linear::Matmul;
use coral_rewrite_dense::first_of_equals::{FirstOfEquals, FirstRefusal};

operators! {
    type Ops = [Slice, Concat, Matmul];
    struct Held;
}
type Law = FirstOfEquals<Held>;

/// The replaced node.
const NODE: u64 = 9;

/// Node `base`.`sub`, of this step.
fn reads(base: u64, sub: u64) -> InputData {
    InputData {
        source: id(base, sub),
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    }
}

fn id(base: u64, sub: u64) -> NodeIdData {
    NodeIdData {
        base: NodeIx(base),
        sub,
    }
}

/// One use of the law, to be planted with a fault. Operators: the product, the row, the slice.
struct Use {
    ops: Vec<RegisteredSpec>,
    words: Vec<u64>,
    node: NodeData,
    law: LawUseData,
}

impl Use {
    /// `n` numbers of a product over 16.
    fn of(n: u64) -> Use {
        let op = |id: &str, attributes| RegisteredSpec {
            id: id.into(),
            attributes,
        };
        let node = NodeData {
            op: 0,
            inputs: vec![reads(3, 0), reads(5, 0)],
        };
        let rule = |konst| LenRuleData {
            konst,
            coeff: 0,
            of: id(NODE, 0),
        };
        let first = NodeData {
            op: 2,
            inputs: vec![reads(NODE, n + 1)],
        };
        let row = NodeData {
            op: 1,
            inputs: (1..=n).map(|sub| reads(NODE, sub)).collect(),
        };
        let numbers = (1..=n).map(|sub| (id(NODE, sub), node.clone()));
        let nodes = [(id(NODE, 0), first)]
            .into_iter()
            .chain(numbers)
            .chain([(id(NODE, n + 1), row)]);
        let lens = (1..=n)
            .map(|sub| (id(NODE, sub), rule(1)))
            .chain([(id(NODE, n + 1), rule(n))]);
        Use {
            ops: vec![
                op("coral/matmul", vec![1, 1, 16, 1]),
                op("coral/concat", vec![1; 1 + n as usize]),
                op("coral/slice", vec![1, n, 0, 1]),
            ],
            words: vec![],
            law: LawUseData {
                law: 0,
                node: NODE,
                nodes: nodes.collect(),
                lens: lens.collect(),
            },
            node,
        }
    }

    fn check(&self) -> Result<(), &'static str> {
        <Law as LawSpec<Ops>>::check_rewrite(&self.ops, &self.words, &self.law, &self.node)
    }
}

#[test]
fn the_first_of_any_number_of_equals_is_taken() {
    for n in [1, 2, 3, 8, 64] {
        assert_eq!(Use::of(n).check(), Ok(()), "{n}");
    }
}

/// **Wherever the number stands that is made of another input or by another operator**, also in the
/// first place and in the last.
#[test]
fn a_number_that_is_not_equal_is_refused() {
    for at in 1..=8 {
        for port in 0..2 {
            let mut planted = Use::of(8);
            planted.law.nodes[at].1.inputs[port] = reads(7, 0);
            let why = planted.check();
            assert_eq!(why, Err(FirstRefusal::NotEqual.cause()), "{at} {port}");
        }
        let mut planted = Use::of(8);
        planted.ops.push(planted.ops[0].clone());
        planted.law.nodes[at].1.op = 3;
        assert_eq!(planted.check(), Err(FirstRefusal::NotEqual.cause()), "{at}");
        let mut before = Use::of(8);
        before.law.nodes[at].1.inputs[0].edge = 1;
        assert_eq!(before.check(), Err(FirstRefusal::NotEqual.cause()), "{at}");
    }
}

#[test]
fn each_other_fault_is_refused_for_its_reason() {
    type Plant = fn(&mut Use);
    let plants: [(&str, Plant, FirstRefusal); 15] = [
        (
            "a word of the law",
            |u| u.words = vec![1],
            FirstRefusal::LawWords,
        ),
        (
            "two numbers a product",
            |u| u.ops[0].attributes[1] = 2,
            FirstRefusal::NotANumber,
        ),
        (
            "two places",
            |u| u.ops[0].attributes[0] = 2,
            FirstRefusal::NotANumber,
        ),
        (
            "a join is replaced",
            |u| u.node.op = 1,
            FirstRefusal::NotANumber,
        ),
        (
            "one input read twice, in all numbers too",
            |u| {
                u.node.inputs[1] = reads(3, 0);
                let twice = u.node.clone();
                u.law.nodes[1..=8]
                    .iter_mut()
                    .for_each(|n| n.1 = twice.clone());
            },
            FirstRefusal::ReadTwice,
        ),
        (
            "the node reads a number of its own",
            |u| {
                u.node.inputs[0] = reads(NODE, 2);
                let own = u.node.clone();
                u.law.nodes[1..=8]
                    .iter_mut()
                    .for_each(|n| n.1 = own.clone());
            },
            FirstRefusal::ReadsOwn,
        ),
        (
            "two numbers change names",
            |u| u.law.nodes[3].0.sub = 4,
            FirstRefusal::NodeIds,
        ),
        (
            "no number",
            |u| u.law.nodes.truncate(2),
            FirstRefusal::NodeIds,
        ),
        (
            "a row of wider pieces",
            |u| u.ops[1].attributes[4] = 2,
            FirstRefusal::RowWords,
        ),
        (
            "a row of seven",
            |u| u.ops[1].attributes.truncate(8),
            FirstRefusal::RowWords,
        ),
        (
            "a number twice in the row",
            |u| u.law.nodes[9].1.inputs[5] = reads(NODE, 5),
            FirstRefusal::RowInputs,
        ),
        (
            "the second is taken",
            |u| u.ops[2].attributes[2] = 1,
            FirstRefusal::FirstWords,
        ),
        (
            "two are taken",
            |u| u.ops[2].attributes[3] = 2,
            FirstRefusal::FirstWords,
        ),
        (
            "the first of something else",
            |u| u.law.nodes[0].1.inputs[0] = reads(NODE, 8),
            FirstRefusal::FirstInput,
        ),
        (
            "a row of nine by its length",
            |u| u.law.lens[8].1.konst = 9,
            FirstRefusal::Size,
        ),
    ];
    for (what, plant, cause) in plants {
        let mut planted = Use::of(8);
        plant(&mut planted);
        assert_eq!(planted.check(), Err(cause.cause()), "{what}");
    }
}
