//! The split law for whole experts, called as a deployment calls it: a library lists the law and
//! checks a policy table. The accepted rows are Qwen3.6's three products and some of other sizes.
//! Each refused row has one fault and is refused by name.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_rewrite_experts::law::PartitionExperts;
use coral_op_dense::copy::{Concat, Slice};
use coral_op_dense::experts::product::ExpertProduct;
use coral_op_dense::linear::Add;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::plugin::law::LawSpec;
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_plan_ir::plugin::{Library, Plugins};
use coral_plan_ir::refusal::Refusal;
use coral_graph_ir::{list, operators};

operators! {
    /// The three operators that the law names, and the join that it refuses.
    type Ops = [
        Slice,
        Concat,
        Add,
        ExpertProduct,
    ];
    struct Held;
}

/// A library with this law, as a serving root names it.
type Lib = Plugins<Ops, list![PartitionExperts<Held>], (), ()>;

const PRODUCT: &str = "coral/expert-product";
const LAW: &str = "coral/partition-experts";

type Runs = [(u64, u64)];

/// The sizes of a product with experts, each with a matrix of `out` rows of `inner` numbers.
#[derive(Clone, Copy)]
struct Sizes {
    experts: u64,
    chosen: u64,
    inner: u64,
    out: u64,
    own: u64,
    format: u64,
}

/// Qwen3.6's gate projection, or its up projection: 256 experts, of which a row takes 8.
const GATE: Sizes = Sizes {
    experts: 256,
    chosen: 8,
    inner: 2048,
    out: 512,
    own: 0,
    format: 0,
};
/// Its down projection, where each chosen expert has a row of its own.
const DOWN: Sizes = Sizes {
    experts: 256,
    chosen: 8,
    inner: 512,
    out: 2048,
    own: 1,
    format: 0,
};
/// A small model: five experts, of which a row takes three.
const SMALL: Sizes = Sizes {
    experts: 5,
    chosen: 3,
    inner: 7,
    out: 3,
    own: 0,
    format: 1,
};

const HALVES: &Runs = &[(0, 1), (1, 2)];

/// An op table and one partition over it.
struct Case {
    ops: Vec<RegisteredSpec>,
    part_use: PartUseData,
}

impl Case {
    fn op(&mut self, id: &str, words: &[u64]) -> u64 {
        self.ops.push(RegisteredSpec {
            id: id.into(),
            attributes: words.to_vec(),
        });
        self.ops.len() as u64 - 1
    }

    /// The words of op `o`.
    fn words(&mut self, o: u64) -> &mut Vec<u64> {
        &mut self.ops[o as usize].attributes
    }

    /// The slices of one row of `extent` units of `w` numbers, one for each run.
    fn slices(&mut self, runs: &Runs, extent: u64, w: u64) -> Option<OpListData> {
        let words = |&(lo, hi): &(u64, u64)| [1, extent * w, lo * w, (hi - lo) * w];
        Some(OpListData {
            ops: runs
                .iter()
                .map(|r| self.op("coral/slice", &words(r)))
                .collect(),
        })
    }
}

impl Sizes {
    fn words(&self, from: u64, count: u64) -> [u64; 9] {
        [
            self.experts,
            self.chosen,
            self.inner,
            self.out,
            self.own,
            from,
            count,
            1,
            self.format,
        ]
    }

    /// The product with the experts from `from` on, split into `runs` of whole experts, with `w`
    /// experts a unit.
    fn split_from(&self, runs: &Runs, w: u64, from: u64) -> Case {
        let extent = runs.last().map_or(0, |r| r.1);
        let part_use = PartUseData {
            op: 0,
            axis: AxisData::Expert,
            extent,
            parts: runs
                .iter()
                .map(|&r| IntervalsData { ranges: vec![r] })
                .collect(),
            ops: vec![],
            combine: 0,
            in_axes: vec![None, None, Some(AxisData::Output)],
            in_slices: vec![None, None],
            out_slices: None,
        };
        let mut c = Case {
            ops: vec![],
            part_use,
        };
        c.op(PRODUCT, &self.words(from, extent * w));
        c.part_use.ops = runs
            .iter()
            .map(|&(lo, hi)| c.op(PRODUCT, &self.words(from + lo * w, (hi - lo) * w)))
            .collect();
        let weight = c.slices(runs, extent, w * self.out * self.inner);
        c.part_use.in_slices.push(weight);
        c.part_use.combine = c.op(
            "coral/add",
            &[self.chosen * self.out, runs.len() as u64, self.format],
        );
        c
    }

    /// The split of the product with all of its experts.
    fn split(&self, runs: &Runs) -> Case {
        self.split_from(runs, self.experts / runs.last().map_or(1, |r| r.1), 0)
    }
}

/// What the library says of a deployment that holds this one row. It checks the partition table
/// before the decode rules, and this deployment has no decode rule. So a row is accepted if the
/// missing decode rule is all that the library reports.
fn check(c: Case) -> Result<(), &'static str> {
    let kinds = c.ops.iter().map(|_| OpKindData::Continuous).collect();
    let d = DeploymentData {
        policy: PolicyData {
            ops: c.ops,
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![RegisteredSpec {
                id: LAW.into(),
                attributes: vec![],
            }],
        },
        devices: vec![],
        reference_graph: GraphData {
            nodes: vec![],
            kinds,
            laws: vec![],
            parts: vec![c.part_use],
            stages: vec![],
            lens: vec![],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    };
    match <Lib as Library>::check(&d).expect_err("it has no decode rule") {
        Refusal::Library(LibraryRefusal::NoDecodeRule) => Ok(()),
        Refusal::Library(LibraryRefusal::LawRefused(SpecKind::Partition, 0, _, cause)) => {
            Err(cause)
        }
        other => panic!("not about the partition: {other:?}"),
    }
}

/// The law's own answer, for rows whose ops the library refuses before it calls a law.
fn alone(c: &Case) -> Result<(), &'static str> {
    <PartitionExperts<Held> as LawSpec<Ops>>::check_part(&c.ops, &[], &c.part_use)
}

const PARTS: Result<(), &str> =
    Err("partition: a part's op is not the split op at the part's size");
const INPUTS: Result<(), &str> = Err("partition: an input's slices are not the parts' runs");
const SHAPE: Result<(), &str> = Err("partition: the wrong inputs are read sliced");
const SUM: Result<(), &str> = Err("partition-experts: the parts are not added up");
const FORMAT: Result<(), &str> =
    Err("partition: a part or the sum has another number format than the op");
const UNKNOWN: Result<(), &str> = Err("partition: no split of this op along this axis is proved");

/// **Qwen3.6 on two GPUs**: experts 0 to 127 on one and 128 to 255 on the other. The words are
/// written out as they are in a plan's table.
#[test]
fn qwen36s_experts_whole_on_two_gpus_are_accepted() {
    let mut c = GATE.split(HALVES);
    assert_eq!(*c.words(0), [256, 8, 2048, 512, 0, 0, 256, 1, 0]);
    assert_eq!(*c.words(1), [256, 8, 2048, 512, 0, 0, 128, 1, 0]);
    assert_eq!(*c.words(2), [256, 8, 2048, 512, 0, 128, 128, 1, 0]);
    let half = 128 * 512 * 2048;
    assert_eq!(
        (c.words(3).clone(), c.words(4).clone()),
        (vec![1, 2 * half, 0, half], vec![1, 2 * half, half, half])
    );
    assert_eq!(*c.words(5), [8 * 512, 2, 0]);
    assert_eq!(check(c), Ok(()));
    assert_eq!(check(DOWN.split(HALVES)), Ok(()));
}

/// The number of GPUs, equal shares and the first expert are all free.
#[test]
fn other_runs_of_experts_are_accepted() {
    for runs in [
        &[(0, 3), (3, 5)][..],
        &[(0, 5)],
        &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
    ] {
        assert_eq!(check(SMALL.split(runs)), Ok(()), "{runs:?}");
    }
    assert_eq!(
        check(GATE.split(&[(0, 1), (1, 4), (4, 16), (16, 256)])),
        Ok(())
    );
    // A product that has only the last two of the five experts, one on each GPU.
    assert_eq!(check(SMALL.split_from(HALVES, 1, 3)), Ok(()));
}

/// A run that begins late, in the parts of the axis or in the experts that a part names; and a run
/// that two GPUs have.
#[test]
fn a_run_that_begins_late_or_stands_twice_is_refused() {
    let runs = |parts: &Runs, cause: &'static str| {
        let mut c = SMALL.split(&[(0, 3), (3, 5)]);
        c.part_use.parts = parts
            .iter()
            .map(|&r| IntervalsData { ranges: vec![r] })
            .collect();
        assert_eq!(check(c), Err(cause), "{parts:?}");
    };
    runs(
        &[(0, 3), (4, 5)],
        "partition: a part starts after the part ahead of it ends",
    );
    runs(
        &[(0, 3), (0, 3)],
        "partition: a part starts before the part ahead of it ends",
    );
    runs(
        &[(0, 3), (2, 5)],
        "partition: a part starts before the part ahead of it ends",
    );
    runs(
        &[(0, 3), (3, 4)],
        "partition: the last part does not end at the extent",
    );
    // The axis is cut correctly, but the second GPU's product names other experts than its run: one
    // late, one early, or the first GPU's.
    for (from, count) in [(4, 1), (2, 3), (0, 3), (0, 2), (3, 1)] {
        let mut c = SMALL.split(&[(0, 3), (3, 5)]);
        *c.words(2) = SMALL.words(from, count).to_vec();
        assert_eq!(check(c), PARTS, "{count} experts from {from} on");
    }
    // It names its own experts but reads other matrices: the first GPU's, or its own from one
    // matrix late or one number early.
    let one = SMALL.out * SMALL.inner;
    for words in [
        [1, 5 * one, 0, 2 * one],
        [1, 5 * one, 4 * one, one],
        [1, 5 * one, 3 * one - 1, 2 * one],
    ] {
        let mut c = SMALL.split(&[(0, 3), (3, 5)]);
        *c.words(4) = words.to_vec();
        assert_eq!(check(c), INPUTS, "{words:?}");
    }
}

/// The parts joined in place of added, a sum of one part or of three, a sum of another length, a
/// sum in another number format, and a split that also gives slices of its result.
#[test]
fn another_combine_is_refused() {
    let mut c = GATE.split(HALVES);
    c.part_use.combine = c.op("coral/concat", &[1, 8 * 512, 8 * 512]);
    assert_eq!(check(c), SUM);
    for words in [[8 * 512, 1, 0], [8 * 512, 3, 0], [8 * 2048, 2, 0]] {
        let mut c = GATE.split(HALVES);
        c.part_use.combine = c.op("coral/add", &words);
        assert_eq!(check(c), SUM, "{words:?}");
    }
    let mut c = GATE.split(HALVES);
    c.part_use.combine = c.op("coral/add", &[8 * 512, 2, 1]);
    assert_eq!(check(c), FORMAT);
    let mut c = GATE.split(HALVES);
    c.part_use.out_slices = c.slices(HALVES, 2, 4 * 512);
    assert_eq!(
        check(c),
        Err("partition-experts: a split by experts gives slices of its result")
    );
}

/// Each word of a part is changed in turn.
#[test]
fn a_part_with_another_word_is_refused() {
    for j in 0..9 {
        let mut c = GATE.split(HALVES);
        c.words(2)[j] += 1;
        assert_eq!(alone(&c), PARTS, "word {j}");
    }
}

/// Every GPU reads the rows and the chosen experts whole, and only its own matrices.
#[test]
fn inputs_read_the_other_way_are_refused() {
    for input in [0, 1] {
        let mut c = GATE.split(HALVES);
        c.part_use.in_slices[input] = c.slices(HALVES, 2, 4);
        assert_eq!(check(c), SHAPE, "input {input}");
    }
    let mut c = GATE.split(HALVES);
    c.part_use.in_slices[2] = None;
    assert_eq!(check(c), SHAPE);
    let mut c = GATE.split(HALVES);
    c.part_use.in_slices.pop();
    assert_eq!(check(c), SHAPE);
}

/// Another axis or operator, units that are not whole experts, a separate weight for each expert,
/// and experts past the model's last.
#[test]
fn what_is_no_split_by_whole_experts_is_refused() {
    for axis in [AxisData::Output, AxisData::Reduction] {
        let mut c = GATE.split(HALVES);
        c.part_use.axis = axis;
        assert_eq!(check(c), UNKNOWN);
    }
    let mut c = GATE.split(HALVES);
    c.part_use.op = c.part_use.combine;
    assert_eq!(check(c), UNKNOWN);
    let uneven = "partition: the extent does not divide the split dimension";
    let mut c = SMALL.split(&[(0, 3), (3, 5)]);
    *c.words(0) = SMALL.words(0, 4).to_vec();
    assert_eq!(check(c), Err(uneven));
    let mut c = GATE.split(HALVES);
    c.words(0)[7] = 256;
    assert_eq!(
        check(c),
        Err("partition-experts: the experts' matrices lie in several weights")
    );
    // The library refuses such an operator before it calls the law; the law refuses it too.
    for (from, count) in [(1, 256), (257, 1), (u64::MAX, 256), (0, 0)] {
        let mut c = GATE.split(HALVES);
        *c.words(0) = GATE.words(from, count).to_vec();
        let cause = "partition-experts: the product names experts that the model does not have";
        assert_eq!(alone(&c), Err(cause), "{count} from {from} on");
    }
    // The law takes no words of its own.
    let c = GATE.split(HALVES);
    let words = <PartitionExperts<Held> as LawSpec<Ops>>::check_part(&c.ops, &[1], &c.part_use);
    assert_eq!(words, Err("partition: the law takes no words"));
}
