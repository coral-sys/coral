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
use coral_op_dense::sections::{SectionConcat, SectionSlice};
use coral_op_sparse_attention::entry::{BlockEntry, LookupInBlock};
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
        ShapedOp<LookupInBlock>,
        SectionSlice,
        SectionConcat,
        ShapedOp<BlockEntry>,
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

// ---------------------------------------------------------------- A raw row, by its halves
const CHIPS: u64 = 8;

/// The raw rows of the published model: how many tokens a block has, and the widths of the row's
/// halves. The rows for blocks of 4, those of the index, and those for blocks of 128.
const RAW_ROWS: [(u64, &[u64]); 3] = [(4, &[512, 512]), (4, &[128, 128]), (128, &[512])];

/// The slice of `rows` rows that gives a chip's run of each half, each number of the row being
/// `each` numbers wide.
fn by_halves(ops: &mut Vec<RegisteredSpec>, rows: u64, halves: &[u64], each: u64) -> OpListData {
    let run = |k: u64| {
        let mut words = vec![rows, halves.iter().sum::<u64>() * each];
        for h in halves {
            let share = h * each / CHIPS;
            words.extend([h * each, k * share, share]);
        }
        words
    };
    OpListData {
        ops: (0..CHIPS)
            .map(|k| op(ops, "coral/section-slice", &run(k)))
            .collect(),
    }
}

/// The product, the weight of a place, or the sum that makes a raw row, cut over eight chips.
fn raw_row(id: &str, block: u64, halves: &[u64]) -> (Vec<RegisteredSpec>, PartUseData) {
    let (mut ops, width) = (vec![], halves.iter().sum::<u64>());
    let hidden = 4_096;
    let words = |width: u64| match id {
        "coral/add" => vec![width, 2, 0],
        "coral/lookup-in-block" => vec![block, width],
        _ => vec![1, width, hidden, 0],
    };
    let whole = op(&mut ops, id, &words(width));
    let each = (0..CHIPS)
        .map(|_| op(&mut ops, id, &words(width / CHIPS)))
        .collect();
    let in_slices = match id {
        "coral/add" => vec![
            Some(by_halves(&mut ops, 1, halves, 1)),
            Some(by_halves(&mut ops, 1, halves, 1)),
        ],
        "coral/lookup-in-block" => vec![None, Some(by_halves(&mut ops, block, halves, 1))],
        _ => vec![None, Some(by_halves(&mut ops, 1, halves, hidden))],
    };
    let out_slices = Some(by_halves(&mut ops, 1, halves, 1));
    let mut joined = vec![1, width, CHIPS];
    for h in halves {
        joined.push(*h);
        joined.extend((0..CHIPS).map(|_| h / CHIPS));
    }
    let combine = op(&mut ops, "coral/section-concat", &joined);
    let part_use = PartUseData {
        op: whole,
        axis: AxisData::Output,
        extent: CHIPS,
        parts: (0..CHIPS)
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

const MAKERS: [&str; 3] = ["coral/matmul", "coral/lookup-in-block", "coral/add"];

#[test]
fn a_raw_row_is_shared_out_over_eight_chips_by_its_halves() {
    for id in MAKERS {
        for (block, halves) in RAW_ROWS {
            let (ops, part_use) = raw_row(id, block, halves);
            assert_eq!(check(&ops, &part_use), Ok(()), "{id} {block} {halves:?}");
        }
    }
}

/// Planted faults, each alone: a chip reads the next chip's columns of an input; an eighth of the
/// WHOLE row, which is no eighth of each half; an input that should be cut read whole; the position
/// cut; the parts joined as one plain row; and a sum with a term that is missing.
#[test]
fn another_piece_of_a_raw_row_is_refused_for_its_reason() {
    let inputs = Err("partition-sections: an input's slices are not each part's run of every section or of the heads");
    let shape = Err("partition-sections: the wrong inputs are read sliced");
    for id in MAKERS {
        for (block, halves) in RAW_ROWS {
            let of = format!("{id} {block} {halves:?}");
            let (ops, good) = raw_row(id, block, halves);
            for i in (0..good.in_slices.len()).filter(|i| good.in_slices[*i].is_some()) {
                let mut next = good.clone();
                let list = &mut next.in_slices[i].as_mut().expect("cut").ops;
                list[3] = list[4];
                assert_eq!(check(&ops, &next), inputs, "{of}: input {i}");
                let mut whole = good.clone();
                whole.in_slices[i] = None;
                assert_eq!(check(&ops, &whole), shape, "{of}: input {i} whole");
                if halves.len() == 2 {
                    let mut ops = ops.clone();
                    for (k, o) in (0..).zip(&good.in_slices[i].as_ref().expect("cut").ops) {
                        let words = &mut ops[*o as usize].attributes;
                        let (rows, width) = (words[0], words[1]);
                        *words = vec![rows, width, width, k * width / CHIPS, width / CHIPS];
                    }
                    assert_eq!(
                        check(&ops, &good),
                        inputs,
                        "{of}: an eighth of the whole row"
                    );
                }
            }
            if good.in_slices[0].is_none() {
                let mut cut = good.clone();
                cut.in_slices[0] = cut.in_slices[1].clone();
                assert_eq!(check(&ops, &cut), shape, "{of}: the first input cut");
            }
        }
    }
    let (ops, mut one) = raw_row("coral/add", 4, &[512, 512]);
    one.in_slices.truncate(1);
    one.in_axes.truncate(1);
    assert_eq!(check(&ops, &one), shape, "a sum of one term");
}

// ---------------------------------------------------------------- An entry, by the halves of its
// rows
/// An entry over eight chips: its words, and for a chip what it reads of each half of a row.
struct Entry {
    words: [u64; 4],
    chip: u64,
}

/// The entries of the model: of blocks of 4 and of 128, and the index's. An entry of a block of 4
/// reads the block before too.
const ENTRIES: [Entry; 3] = [
    Entry {
        words: [4, 1, 512, 0],
        chip: 64,
    },
    Entry {
        words: [128, 0, 512, 0],
        chip: 64,
    },
    Entry {
        words: [4, 1, 128, 0],
        chip: 16,
    },
];

/// The slice of chip `k`: of each section its width, the first number and how many.
fn sections(each: &[[u64; 3]]) -> Vec<u64> {
    let row = each.iter().map(|s| s[0]).sum();
    [1, row]
        .into_iter()
        .chain(each.iter().flatten().copied())
        .collect()
}

/// The op table and the partition of `e`, where chip `k` reads `of(k)` of the values and of the
/// gates.
fn entry_by(e: &Entry, of: impl Fn(u64) -> [Vec<u64>; 2]) -> (Vec<RegisteredSpec>, PartUseData) {
    let (mut ops, [block, before, width, format], m) = (vec![], e.words, e.chip);
    let whole = op(&mut ops, "coral/block-entry", &e.words);
    let each = (0..CHIPS).map(|_| op(&mut ops, "coral/block-entry", &[block, before, m, format]));
    let each: Vec<u64> = each.collect();
    let in_slices: Vec<_> = (0..2)
        .map(|i| {
            let cuts = (0..CHIPS).map(|k| op(&mut ops, "coral/section-slice", &of(k)[i]));
            Some(OpListData {
                ops: cuts.collect(),
            })
        })
        .collect();
    let out = (0..CHIPS).map(|k| op(&mut ops, "coral/slice", &[1, width, k * m, m]));
    let out_slices = Some(OpListData { ops: out.collect() });
    let combine = op(&mut ops, "coral/concat", &[1, m, m, m, m, m, m, m, m]);
    let part_use = PartUseData {
        op: whole,
        axis: AxisData::Output,
        extent: CHIPS,
        parts: (0..CHIPS)
            .map(|k| IntervalsData {
                ranges: vec![(k, k + 1)],
            })
            .collect(),
        ops: each,
        in_axes: vec![Some(AxisData::Output); 2],
        in_slices,
        out_slices,
        combine,
    };
    (ops, part_use)
}

/// Run `k` of each half.
fn halves(e: &Entry, k: u64) -> Vec<u64> {
    let (width, m) = (e.words[2], e.chip);
    sections(&vec![[width, k * m, m]; 1 + e.words[1] as usize])
}

#[test]
fn an_entry_is_shared_out_by_the_same_run_of_each_half() {
    for e in &ENTRIES {
        let (ops, part_use) = entry_by(e, |k| [halves(e, k), halves(e, k)]);
        assert_eq!(check(&ops, &part_use), Ok(()), "{:?}", e.words);
    }
}

/// **An eighth of the whole row is not an eighth of each half.** Planted beside it: the gates of
/// another chip, two runs that are not the same in the two halves, one half in place of two, the
/// plain slice of the same numbers, a part of another block, another reach or another format, parts
/// that the join exchanges, and an entry whose width no eight chips share.
#[test]
fn an_entry_by_other_columns_is_refused_for_its_reason() {
    let inputs = Err("partition: an input's slices are not the parts' runs");
    let part = Err("partition: a part's op is not the split op at the part's size");
    for e in &ENTRIES {
        let ([block, before, width, format], m) = (e.words, e.chip);
        let of = format!("{:?}", e.words);
        let all = (1 + before) * width;
        let by = |of: &dyn Fn(u64) -> [Vec<u64>; 2]| {
            let (ops, part_use) = entry_by(e, of);
            check(&ops, &part_use)
        };
        let next = |k: u64| (k + 1) % CHIPS;
        assert_eq!(
            by(&|k| [halves(e, k), halves(e, next(k))]),
            inputs,
            "{of}: gates"
        );
        assert_eq!(
            by(&|k| [halves(e, next(k)), halves(e, k)]),
            inputs,
            "{of}: values"
        );
        if before == 1 {
            let row = |k| sections(&[[all, 2 * k * m, 2 * m]]);
            assert_eq!(
                by(&|k| [row(k), row(k)]),
                inputs,
                "{of}: an eighth of the row"
            );
            let two = |k| sections(&[[width, k * m, m], [width, next(k) * m, m]]);
            assert_eq!(by(&|k| [two(k), two(k)]), inputs, "{of}: two runs");
            let one = |k| sections(&[[width, k * m, m]]);
            assert_eq!(by(&|k| [one(k), one(k)]), inputs, "{of}: one half");
        }
        let why = |plant: &dyn Fn(&mut Vec<RegisteredSpec>, &mut PartUseData)| {
            let (mut ops, mut part_use) = entry_by(e, |k| [halves(e, k), halves(e, k)]);
            plant(&mut ops, &mut part_use);
            check(&ops, &part_use)
        };
        let plain = |ops: &mut Vec<RegisteredSpec>, u: &mut PartUseData| {
            let cuts = (0..CHIPS).map(|k| op(ops, "coral/slice", &[1 + before, width, k * m, m]));
            u.in_slices[0] = Some(OpListData {
                ops: cuts.collect(),
            });
        };
        assert_eq!(why(&plain), inputs, "{of}: a slice by another name");
        for other in [
            [block + 1, before, m, format],
            [block, 1 - before, m, format],
            [block, before, m, 1 - format],
            [block, before, 2 * m, format],
        ] {
            let one = |ops: &mut Vec<RegisteredSpec>, u: &mut PartUseData| {
                u.ops[3] = op(ops, "coral/block-entry", &other);
            };
            assert_eq!(why(&one), part, "{of}: a part with {other:?}");
        }
        let whole = |_: &mut Vec<RegisteredSpec>, u: &mut PartUseData| u.in_slices[1] = None;
        let shape = Err("partition: the wrong inputs are read sliced");
        assert_eq!(why(&whole), shape, "{of}: the gates whole");
        let turned = |_: &mut Vec<RegisteredSpec>, u: &mut PartUseData| {
            u.out_slices.as_mut().expect("cut").ops.swap(1, 2);
        };
        let outputs = Err("partition: the output's slices are not the parts' runs");
        assert_eq!(
            why(&turned),
            outputs,
            "{of}: two runs of the entry exchanged"
        );
        let uneven = |ops: &mut Vec<RegisteredSpec>, u: &mut PartUseData| {
            u.op = op(
                ops,
                "coral/block-entry",
                &[block, before, width + 1, format],
            );
        };
        assert!(
            why(&uneven).is_err(),
            "{of}: a width that eight do not share"
        );
    }
}
