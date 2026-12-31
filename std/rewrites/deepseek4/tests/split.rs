//! The split law for DeepSeek-V4's operators, called as a library calls it, with the published
//! model's sizes over four GPUs. Each correct partition is accepted, and with one part wrong it is
//! refused for the right reason. Each case states by hand how it is split and does not use the
//! law's own functions (`SplitCase`).
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_rewrite_deepseek4::law::PartitionDeepSeek4;
use coral_op_shaped::rms_scale::RmsScale;
use coral_op_sparse_attention::attend::{AttendBlock, AttendBlocks, GroupedMatmul, UnrotatePairs};
use coral_op_shaped::cut_gated_silu::CutGatedSilu;
use coral_op_shaped::shaped::ShapedOp;
use coral_op_dense::copy::{Concat, Slice};
use coral_op_dense::linear::{Add, Matmul};
use coral_op_dense::rotate::RotatePairs;
use coral_op_quant::mx::QuantMx;
use coral_graph_ir::data::*;
use coral_graph_ir::operators;
use coral_graph_ir::plugin::law::LawSpec;

operators! {
    /// The operators that the law splits, or splits with.
    type Ops = [
        Slice,
        Concat,
        Matmul,
        Add,
        RotatePairs,
        QuantMx,
        ShapedOp<RmsScale>,
        ShapedOp<UnrotatePairs>,
        ShapedOp<GroupedMatmul>,
        ShapedOp<CutGatedSilu>,
        ShapedOp<AttendBlocks>,
        ShapedOp<AttendBlock>,
    ];
    struct Held;
}

/// An operator split over four GPUs: its words; the words of one part; for each input, how many
/// numbers of it one GPU reads, or `None` for all; and how many numbers of the result one GPU
/// gives.
struct SplitCase {
    op: &'static str,
    words: &'static [u64],
    part: &'static [u64],
    reads: &'static [Option<u64>],
    gives: u64,
}

const GPUS: u64 = 4;

/// The operators of a layer that are split: 64 heads of 512 numbers, 8 groups, a shared expert of
/// 2,048.
const CASES: &[SplitCase] = &[
    SplitCase {
        op: "coral/rms-scale",
        words: &[64, 512, 1, 1_000_000, 0],
        part: &[16, 512, 1, 1_000_000, 0],
        reads: &[Some(8_192)],
        gives: 8_192,
    },
    // Three kinds of layer: one that reads the window alone; one that also reads every entry, each
    // for a block of 128 tokens; and one whose index chooses 512 entries, each for 4 tokens.
    SplitCase {
        op: "coral/attend-blocks",
        words: &[64, 512, 64, 64, 128, 0, 0, 0],
        part: &[16, 512, 64, 64, 128, 0, 0, 0],
        reads: &[Some(8_192), Some(16), None, None, None],
        gives: 8_192,
    },
    SplitCase {
        op: "coral/attend-blocks",
        words: &[64, 512, 64, 64, 128, 128, 0, 0],
        part: &[16, 512, 64, 64, 128, 128, 0, 0],
        reads: &[Some(8_192), Some(16), None, None, None, None, None, None],
        gives: 8_192,
    },
    SplitCase {
        op: "coral/attend-blocks",
        words: &[64, 512, 64, 64, 128, 4, 512, 0],
        part: &[16, 512, 64, 64, 128, 4, 512, 0],
        reads: &[
            Some(8_192),
            Some(16),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
        gives: 8_192,
    },
    // The drafter's attention, over the last 128 rows and a block of 5 tokens.
    SplitCase {
        op: "coral/attend-block",
        words: &[64, 512, 64, 64, 128, 5, 0],
        part: &[16, 512, 64, 64, 128, 5, 0],
        reads: &[Some(8_192), Some(16), None, None, None],
        gives: 8_192,
    },
    // Of a query and of a result, the last 64 numbers of each head are rotated.
    SplitCase {
        op: "coral/rotate-pairs",
        words: &[1, 64, 64, 0],
        part: &[1, 16, 64, 0],
        reads: &[Some(1_024), None, None],
        gives: 1_024,
    },
    SplitCase {
        op: "coral/unrotate-pairs",
        words: &[64, 64, 0],
        part: &[16, 64, 0],
        reads: &[Some(1_024), None, None],
        gives: 1_024,
    },
    // The heads' result before its product, the shorter row after it, and the shared expert's row.
    SplitCase {
        op: "coral/quant-mx",
        words: &[32_768, 128, 8, 42],
        part: &[8_192, 128, 8, 42],
        reads: &[Some(8_192)],
        gives: 8_192,
    },
    SplitCase {
        op: "coral/quant-mx",
        words: &[8_192, 128, 8, 33],
        part: &[2_048, 128, 8, 33],
        reads: &[Some(2_048)],
        gives: 2_048,
    },
    SplitCase {
        op: "coral/quant-mx",
        words: &[2_048, 128, 8, 33],
        part: &[512, 128, 8, 33],
        reads: &[Some(512)],
        gives: 512,
    },
    // A group has 8 of the 64 heads and 1,024 rows of the weight.
    SplitCase {
        op: "coral/grouped-matmul",
        words: &[8, 1_024, 4_096, 0],
        part: &[2, 1_024, 4_096, 0],
        reads: &[Some(8_192), Some(8_388_608)],
        gives: 2_048,
    },
    SplitCase {
        op: "coral/cut-gated-silu",
        words: &[2_048, 10, 1, 0],
        part: &[512, 10, 1, 0],
        reads: &[Some(512), Some(512)],
        gives: 512,
    },
];

fn op(ops: &mut Vec<RegisteredSpec>, id: &str, words: &[u64]) -> u64 {
    ops.push(RegisteredSpec {
        id: id.into(),
        attributes: words.to_vec(),
    });
    ops.len() as u64 - 1
}

/// The op table and the partition of `r`.
fn case(r: &SplitCase) -> (Vec<RegisteredSpec>, PartUseData) {
    let mut ops = vec![];
    let whole = op(&mut ops, r.op, r.words);
    let each: Vec<u64> = (0..GPUS).map(|_| op(&mut ops, r.op, r.part)).collect();
    let mut runs = |n: u64| {
        let run = (0..GPUS).map(|k| op(&mut ops, "coral/slice", &[1, GPUS * n, k * n, n]));
        OpListData { ops: run.collect() }
    };
    let in_slices: Vec<_> = r.reads.iter().map(|n| n.map(&mut runs)).collect();
    let out_slices = Some(runs(r.gives));
    let combine = op(
        &mut ops,
        "coral/concat",
        &[1, r.gives, r.gives, r.gives, r.gives],
    );
    let part_use = PartUseData {
        op: whole,
        axis: AxisData::Output,
        extent: GPUS,
        parts: (0..GPUS)
            .map(|k| IntervalsData {
                ranges: vec![(k, k + 1)],
            })
            .collect(),
        ops: each,
        in_axes: in_slices
            .iter()
            .map(|s| s.as_ref().map(|_| AxisData::Output))
            .collect(),
        in_slices,
        out_slices,
        combine,
    };
    (ops, part_use)
}

fn check(ops: &[RegisteredSpec], part_use: &PartUseData) -> Result<(), &'static str> {
    <PartitionDeepSeek4<Held, ShapedOp<AttendBlock>> as LawSpec<Ops>>::check_part(
        ops,
        &[],
        part_use,
    )
}

#[test]
fn each_operator_of_the_model_is_shared_out_over_four_gpus() {
    for r in CASES {
        let (ops, part_use) = case(r);
        assert_eq!(check(&ops, &part_use), Ok(()), "{} {:?}", r.op, r.words);
    }
}

/// Planted faults: one part's run given to two GPUs, the runs of two GPUs exchanged, an input that
/// should be split read whole, an input that should be read whole split, two of the result's runs
/// exchanged, a part with one changed word, a join with other lengths, and a sum in place of the
/// join.
#[test]
fn a_wrong_part_of_each_is_refused_for_its_reason() {
    let inputs = "partition: an input's slices are not the parts' runs";
    let outputs = "partition: the output's slices are not the parts' runs";
    let part = "partition: a part's op is not the split op at the part's size";
    let shape = "partition: the wrong inputs are read sliced";
    for r in CASES {
        let why = |plant: &dyn Fn(&mut Vec<RegisteredSpec>, &mut PartUseData)| {
            let (mut ops, mut part_use) = case(r);
            plant(&mut ops, &mut part_use);
            check(&ops, &part_use)
        };
        let of = format!("{} {:?}", r.op, r.words);
        for i in (0..r.reads.len()).filter(|i| r.reads[*i].is_some()) {
            let list = |part_use: &mut PartUseData| part_use.in_slices[i].take().expect("cut").ops;
            let put = |part_use: &mut PartUseData, ops: Vec<u64>| {
                part_use.in_slices[i] = Some(OpListData { ops })
            };
            let twice = |_: &mut Vec<RegisteredSpec>, part_use: &mut PartUseData| {
                let mut l = list(part_use);
                l[3] = l[2];
                put(part_use, l);
            };
            assert_eq!(why(&twice), Err(inputs), "{of}: input {i} twice");
            let exchanged = |_: &mut Vec<RegisteredSpec>, part_use: &mut PartUseData| {
                let mut l = list(part_use);
                l.swap(1, 2);
                put(part_use, l);
            };
            assert_eq!(why(&exchanged), Err(inputs), "{of}: input {i} exchanged");
            assert_eq!(
                why(&|_, part_use| part_use.in_slices[i] = None),
                Err(shape),
                "{of}: input {i} whole"
            );
        }
        for i in (0..r.reads.len()).filter(|i| r.reads[*i].is_none()) {
            let cut = |_: &mut Vec<RegisteredSpec>, part_use: &mut PartUseData| {
                part_use.in_slices[i] = part_use.in_slices[0].clone()
            };
            assert_eq!(why(&cut), Err(shape), "{of}: input {i} cut");
        }
        assert_eq!(
            why(&|_, part_use| part_use.out_slices.as_mut().expect("cut").ops.swap(0, 1)),
            Err(outputs),
            "{of}"
        );
        for (at, _) in r.words.iter().enumerate() {
            let other = |ops: &mut Vec<RegisteredSpec>, part_use: &mut PartUseData| {
                let mut words = r.part.to_vec();
                words[at] = if words[at] == 0 { 1 } else { words[at] - 1 };
                part_use.ops[3] = op(ops, r.op, &words);
            };
            assert_eq!(why(&other), Err(part), "{of}: word {at}");
        }
        let joined = |id: &'static str, words: Vec<u64>| {
            why(
                &move |ops: &mut Vec<RegisteredSpec>, part_use: &mut PartUseData| {
                    part_use.combine = op(ops, id, &words)
                },
            )
        };
        let join = Err("partition: an output split's combine is not the parts joined in order");
        let n = r.gives;
        assert_eq!(
            joined("coral/concat", vec![1, n - 1, n + 1, n, n]),
            join,
            "{of}"
        );
        assert_eq!(joined("coral/add", vec![GPUS * n, GPUS, 0]), join, "{of}");
    }
}

/// Every part is a valid operator by itself, reads its own run and is joined in order. The only
/// fault is that two GPUs would share a group and compute a scale each for it.
#[test]
fn a_cut_inside_a_group_is_refused_by_name() {
    let halves = |numbers: u64, group: u64| {
        let share = numbers / GPUS;
        let r = SplitCase {
            op: "coral/quant-mx",
            words: vec![numbers, group, 8, 22].leak(),
            part: vec![share, group, 8, 22].leak(),
            reads: vec![Some(share)].leak(),
            gives: share,
        };
        let (ops, part_use) = case(&r);
        check(&ops, &part_use)
    };
    assert_eq!(halves(2_048, 512), Ok(()));
    let together =
        Err("partition-deepseek4: a part begins or ends among numbers that share a scale");
    assert_eq!(halves(2_048, 1_024), together);
    assert_eq!(halves(1_536, 256), together);
    assert_eq!(halves(256, 128), together);
}

/// The words count rows that four GPUs cannot share evenly, and then the operator is one that the
/// law does not split.
#[test]
fn what_cannot_be_shared_is_refused() {
    let (mut ops, part_use) = case(&CASES[0]);
    ops[0].attributes[0] = 62;
    assert_eq!(
        check(&ops, &part_use),
        Err("partition: the extent does not divide the split dimension")
    );
    ops[0].id = "coral/hyper-out".into();
    assert_eq!(
        check(&ops, &part_use),
        Err("partition: no split of this op along this axis is proved")
    );
}
