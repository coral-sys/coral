//! The split law for V4's experts plus the shared expert's last product as one operator, called as
//! a deployment calls a law. The accepted rows are DeepSeek-V4-Flash's on four GPUs, with the
//! experts' weights in both forms, and on one GPU. Each refused row differs from an accepted one by
//! a fault.
#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
use coral_rewrite_quant::experts_and_product::PartitionExpertsAndProduct;
use coral_op_dense::copy::{Concat, Slice};
use coral_op_dense::linear::{Add, Matmul};
use coral_op_quant::humming::card_scales::Fp4Scales;
use coral_op_quant::experts::RoundedExperts;
use coral_op_quant::experts_and_product::ExpertsAndProduct;
use coral_op_quant::humming::tiled::Fp4Tiles;
use coral_graph_ir::data::*;
use coral_graph_ir::operators;
use coral_graph_ir::plugin::law::LawSpec;

operators! {
    /// The operators that the law names.
    type Ops = [
        Slice,
        Concat,
        Add,
        Matmul,
        RoundedExperts,
        ExpertsAndProduct,
        Fp4Tiles,
        Fp4Scales,
    ];
    struct Held;
}

const BOTH: &str = "coral/rounded-experts-and-product";

/// DeepSeek-V4-Flash: the words of the experts with the checkpoint's weights, then the 2,048
/// numbers of the row that the shared expert's product takes.
const FLASH: [u64; 15] = [
    256, 6, 4096, 2048, 10, 1, 128, 33, 32, 0, 256, 0, 0, 117, 2048,
];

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

    /// The words of part `k`'s operator.
    fn part(&mut self, k: usize) -> &mut Vec<u64> {
        let o = self.part_use.ops[k] as usize;
        &mut self.ops[o].attributes
    }

    /// The words of the slice of input `i` for part `k`.
    fn slice(&mut self, i: usize, k: usize) -> &mut Vec<u64> {
        let o = self.part_use.in_slices[i]
            .as_ref()
            .expect("a sliced input")
            .ops[k] as usize;
        &mut self.ops[o].attributes
    }

    /// Appends four ops, one for each GPU, and lists them.
    fn list(&mut self, id: &str, words: impl Fn(u64) -> Vec<u64>) -> Option<OpListData> {
        Some(OpListData {
            ops: (0..4).map(|k| self.op(id, &words(k))).collect(),
        })
    }

    fn answer(&self) -> Result<(), &'static str> {
        <PartitionExpertsAndProduct<Held> as LawSpec<Ops>>::check_part(
            &self.ops,
            &[],
            &self.part_use,
        )
    }
}

/// Flash's row on four GPUs: 64 experts and 512 columns each. `tiles`: the parts read the experts'
/// weights in the GPU kernel's form, not the checkpoint's.
fn flash(tiles: bool) -> Case {
    let part_use = PartUseData {
        op: 0,
        axis: AxisData::Expert,
        extent: 4,
        parts: (0..4)
            .map(|k| IntervalsData {
                ranges: vec![(k, k + 1)],
            })
            .collect(),
        ops: vec![],
        combine: 0,
        in_axes: (0..9)
            .map(|i| (i > 2).then_some(AxisData::Expert))
            .collect(),
        in_slices: vec![None, None, None],
        out_slices: None,
    };
    let mut c = Case {
        ops: vec![],
        part_use,
    };
    c.op(BOTH, &FLASH);
    let part = |k: u64| {
        let mut w = FLASH;
        (w[9], w[10], w[14]) = (64 * k, 64, 512);
        if tiles {
            (w[12], w[13]) = (1, 117);
        }
        w.to_vec()
    };
    c.part_use.ops = c.list(BOTH, part).expect("ops").ops;
    let run =
        |rows: u64, columns: u64| move |k: u64| vec![rows, columns, k * columns / 4, columns / 4];
    let weights = if tiles {
        [
            c.list("coral/fp4-tiles", |k| vec![4096, 4096, 256, 64 * k, 64]),
            c.list("coral/fp4-scales", |k| {
                vec![4096, 128, 256, 64 * k, 64, 117]
            }),
            c.list("coral/fp4-tiles", |k| vec![4096, 2048, 256, 64 * k, 64]),
            c.list("coral/fp4-scales", |k| vec![4096, 64, 256, 64 * k, 64, 117]),
        ]
    } else {
        [8_388_608, 524_288, 4_194_304, 262_144]
            .map(|unit| c.list("coral/slice", run(1, 256 * unit)))
    };
    c.part_use.in_slices.extend(weights);
    let shared = [
        c.list("coral/slice", run(1, 2048)),
        c.list("coral/slice", run(4096, 2048)),
    ];
    c.part_use.in_slices.extend(shared);
    c.part_use.combine = c.op("coral/add", &[4096, 4, 0]);
    c
}

/// The law's answer to the row with one fault.
fn with(tiles: bool, fault: impl Fn(&mut Case)) -> Result<(), &'static str> {
    let mut c = flash(tiles);
    fault(&mut c);
    c.answer()
}

const PART: Result<(), &str> =
    Err("partition-experts-and-product: a part is another operator, or gives a row of another width or format");
const COLUMNS: Result<(), &str> =
    Err("partition-experts-and-product: a part does not read its own columns of the product");
const RUN: Result<(), &str> =
    Err("partition-experts-and-product: a part's product has not the width of its run");
const SUM: Result<(), &str> = Err("partition-experts-and-product: the parts are not added up");
const EXPERTS: Result<(), &str> =
    Err("partition: a part's op is not the split op at the part's size");
const INPUTS: Result<(), &str> = Err("partition: an input's slices are not the parts' runs");
const SHAPE: Result<(), &str> = Err("partition: the wrong inputs are read sliced");
const UNKNOWN: Result<(), &str> = Err("partition: no split of this op along this axis is proved");

/// **V4's experts and its shared expert on four GPUs, in one sum**, with the weights in the
/// checkpoint's form and in the GPU kernel's.
#[test]
fn flash_on_four_gpus_is_accepted() {
    assert_eq!(
        [flash(false).answer(), flash(true).answer()],
        [Ok(()), Ok(())]
    );
}

/// Flash's row with a single part, as one GPU computes it: the whole product, and the experts'
/// weights in the GPU kernel's form.
fn alone() -> Case {
    let mut c = flash(true);
    c.part_use.extent = 1;
    c.part_use.parts.truncate(1);
    c.part_use.ops.truncate(1);
    (c.part(0)[10], c.part(0)[14]) = (256, 2048);
    for input in 3..7 {
        c.slice(input, 0)[4] = 256;
        c.part_use.in_slices[input]
            .as_mut()
            .expect("sliced")
            .ops
            .truncate(1);
    }
    (c.part_use.in_slices[7], c.part_use.in_slices[8]) = (None, None);
    c.part_use.combine = c.op("coral/add", &[4096, 1, 0]);
    c
}

/// **One GPU is a split into one part**, which reads the product's row and matrix whole. The part
/// may not leave out a column of the product, and it may not read only one of the two inputs whole.
#[test]
fn one_gpu_has_the_whole_product() {
    assert_eq!(alone().answer(), Ok(()));
    let with = |fault: &dyn Fn(&mut Case)| {
        let mut c = alone();
        fault(&mut c);
        c.answer()
    };
    assert_eq!(with(&|c| c.part(0)[14] = 512), RUN);
    assert_eq!(with(&|c| c.part(0)[10] = 64), EXPERTS);
    assert_eq!(
        with(&|c| c.part_use.in_slices[8] = c.list("coral/slice", |_| vec![4096, 2048, 0, 2048])),
        INPUTS
    );
    // Four parts that each read the whole product would add it four times.
    let mut four = flash(true);
    (four.part_use.in_slices[7], four.part_use.in_slices[8]) = (None, None);
    for k in 0..4 {
        four.part(k)[14] = 2048;
    }
    assert!(four.answer().is_err());
}

/// The product's half: the columns of another GPU, those of one GPU twice, a run that begins one
/// column early, and a part of another width.
#[test]
fn another_gpus_columns_are_refused() {
    for tiles in [false, true] {
        for input in [7, 8] {
            assert_eq!(
                with(tiles, |c| c.slice(input, 1)[2] = 1024),
                COLUMNS,
                "input {input} of the third GPU"
            );
            assert_eq!(
                with(tiles, |c| c.slice(input, 3)[2] = 1024),
                COLUMNS,
                "input {input}, twice the third's"
            );
            assert_eq!(
                with(tiles, |c| c.slice(input, 3)[2] -= 1),
                COLUMNS,
                "input {input} begins early"
            );
        }
        assert_eq!(with(tiles, |c| c.part(2)[14] = 256), RUN);
        assert_eq!(
            with(tiles, |c| c.part(2)[14] = 2048),
            RUN,
            "the whole product on one GPU"
        );
    }
}

/// The experts' half: the experts of one GPU twice, another GPU's weights, and a part whose shift
/// is not the one that the slices subtract from the scales.
#[test]
fn another_gpus_experts_are_refused() {
    for tiles in [false, true] {
        assert_eq!(with(tiles, |c| c.part(3)[9] = 128), EXPERTS);
        for input in 3..7 {
            let place = if tiles { 3 } else { 2 };
            assert_eq!(
                with(tiles, |c| c.slice(input, 1)[place] = 0),
                INPUTS,
                "input {input}"
            );
        }
    }
    assert_eq!(with(true, |c| c.part(1)[13] = 116), EXPERTS);
}

/// A part without the product or without the experts, a part of another width or format, a part
/// with a word too few, and a row with a part too few.
#[test]
fn a_part_that_is_half_the_operator_is_refused() {
    let alone = |id: &'static str, words: Vec<u64>| {
        with(false, move |c| {
            c.part_use.ops[2] = c.op(id, &words);
        })
    };
    let mut experts = FLASH[..14].to_vec();
    (experts[9], experts[10]) = (128, 64);
    assert_eq!(alone("coral/rounded-experts", experts), PART);
    assert_eq!(alone("coral/matmul", vec![1, 4096, 512, 0]), PART);
    for word in [2, 11] {
        assert_eq!(with(false, |c| c.part(2)[word] += 1), PART, "word {word}");
    }
    assert_eq!(with(false, |c| c.part(2).truncate(14)), PART);
    assert_eq!(with(false, |c| c.part_use.ops.truncate(3)), PART);
}

/// A concatenation in place of the sum, a sum of three, a sum of another width or format, and
/// slices of the result.
#[test]
fn another_combine_is_refused() {
    let joined =
        |c: &mut Case| c.part_use.combine = c.op("coral/concat", &[1, 1024, 1024, 1024, 1024]);
    assert_eq!(with(false, joined), SUM);
    for words in [[4096, 3, 0], [2048, 4, 0], [4096, 4, 1]] {
        assert_eq!(
            with(false, |c| c.part_use.combine = c.op("coral/add", &words)),
            SUM,
            "{words:?}"
        );
    }
    let sliced = |c: &mut Case| {
        c.part_use.out_slices = c.list("coral/slice", |k| vec![1, 4096, 1024 * k, 1024])
    };
    assert_eq!(
        with(false, sliced),
        Err("partition-experts-and-product: the split gives slices of its result")
    );
}

/// A sliced input read whole, a whole input read by slices, one input too few, and a slice op that
/// the table does not have.
#[test]
fn inputs_read_the_other_way_are_refused() {
    for input in 3..9 {
        assert_eq!(
            with(false, |c| c.part_use.in_slices[input] = None),
            SHAPE,
            "input {input}"
        );
    }
    for input in 0..3 {
        let sliced = |c: &mut Case| {
            c.part_use.in_slices[input] = c.list("coral/slice", |k| vec![1, 8, 2 * k, 2])
        };
        assert_eq!(with(false, sliced), SHAPE, "input {input}");
    }
    assert_eq!(with(false, |c| c.part_use.in_slices.truncate(8)), SHAPE);
    // The first index past the table. In the check's own copy of the table, the experts' half of
    // the whole operator is there.
    let past = |c: &mut Case| {
        let end = c.ops.len() as u64;
        c.part_use.in_slices[8].as_mut().expect("sliced").ops[1] = end;
    };
    assert_eq!(with(false, past), INPUTS);
}

/// Another axis, another operator, parts that overlap, and words for the law itself.
#[test]
fn other_rows_are_refused() {
    for axis in [AxisData::Output, AxisData::Reduction] {
        assert_eq!(with(false, |c| c.part_use.axis = axis.clone()), UNKNOWN);
    }
    assert_eq!(with(false, |c| c.part_use.op = c.part_use.combine), UNKNOWN);
    let late = |c: &mut Case| {
        c.part_use.parts[2] = IntervalsData {
            ranges: vec![(1, 3)],
        }
    };
    assert_eq!(
        with(false, late),
        Err("partition: a part starts before the part ahead of it ends")
    );
    let c = flash(false);
    let words =
        <PartitionExpertsAndProduct<Held> as LawSpec<Ops>>::check_part(&c.ops, &[1], &c.part_use);
    assert_eq!(words, Err("partition: the law takes no words"));
}
