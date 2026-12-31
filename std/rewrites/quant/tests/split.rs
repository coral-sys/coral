//! The split law for quantized operators, called as a deployment calls it: a library lists the law
//! and checks a policy table. The accepted rows are Qwen3.6's and some of other sizes. Each refused
//! row has one fault and is refused by name.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_rewrite_quant::law::PartitionQuant;
use coral_op_dense::copy::{Concat, Slice};
use coral_op_quant::fp8::QuantFp8;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::plugin::law::LawSpec;
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_plan_ir::plugin::{Library, Plugins};
use coral_plan_ir::refusal::Refusal;
use coral_graph_ir::{list, operators};

operators! {
    /// The three operators that the law names. A server with FP8 weights lists more: the dense
    /// operators and their laws too.
    type Ops = [
        Slice,
        Concat,
        QuantFp8,
    ];
    struct Held;
}

/// A library with this law, as a serving root names it.
type Lib = Plugins<Ops, list![PartitionQuant<Held>], (), ()>;

const QUANT: &str = "coral/quant-fp8-e4m3";
const LAW: &str = "coral/partition-quant";

/// An op table and one partition over it.
struct Case {
    ops: Vec<RegisteredSpec>,
    part_use: PartUseData,
}

fn op(ops: &mut Vec<RegisteredSpec>, id: &str, words: &[u64]) -> u64 {
    ops.push(RegisteredSpec {
        id: id.into(),
        attributes: words.to_vec(),
    });
    ops.len() as u64 - 1
}

/// `rows` rows of `extent` units of `w` numbers in blocks of `group`, split into `parts` (in
/// units).
fn split(parts: &[(u64, u64)], extent: u64, w: u64, rows: u64, (group, form): (u64, u64)) -> Case {
    let mut ops = vec![];
    let whole = op(&mut ops, QUANT, &[rows, extent * w, group, form]);
    let each = parts
        .iter()
        .map(|&(lo, hi)| op(&mut ops, QUANT, &[rows, (hi - lo) * w, group, form]))
        .collect();
    let mut join = vec![rows];
    join.extend(parts.iter().map(|&(lo, hi)| (hi - lo) * w));
    let combine = op(&mut ops, "coral/concat", &join);
    let mut slices = || {
        let each = parts.iter().map(|&(lo, hi)| {
            op(
                &mut ops,
                "coral/slice",
                &[rows, extent * w, lo * w, (hi - lo) * w],
            )
        });
        OpListData {
            ops: each.collect(),
        }
    };
    let (input, output) = (slices(), slices());
    let part_use = PartUseData {
        op: whole,
        axis: AxisData::Output,
        extent,
        parts: parts
            .iter()
            .map(|&p| IntervalsData { ranges: vec![p] })
            .collect(),
        ops: each,
        combine,
        in_axes: vec![Some(AxisData::Output)],
        in_slices: vec![Some(input)],
        out_slices: Some(output),
    };
    Case { ops, part_use }
}

/// What the library says of a deployment that holds this one row. It checks the partition table
/// before the decode rules, and this deployment has no decode rule. So a row is accepted if the
/// missing decode rule is all that the library reports.
fn check(c: Case) -> Result<(), &'static str> {
    match library(c) {
        Refusal::Library(LibraryRefusal::NoDecodeRule) => Ok(()),
        Refusal::Library(LibraryRefusal::LawRefused(SpecKind::Partition, 0, _, cause)) => {
            Err(cause)
        }
        other => panic!("not about the partition: {other:?}"),
    }
}

/// The library's own refusal of that deployment.
fn library(c: Case) -> Refusal {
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
    <Lib as Library>::check(&d).expect_err("it has no decode rule")
}

const HALVES: [(u64, u64); 2] = [(0, 1), (1, 2)];
const FP8: (u64, u64) = (128, 0);

/// **The real case**: the activations that Qwen3.6's down projection reads, 512 numbers for each
/// expert, over two GPUs. The sizes are the published checkpoint's: blocks of 128 and, since it has
/// no `scale_fmt`, scale form 0.
#[test]
fn qwen36s_down_product_over_two_gpus_is_accepted() {
    let config: String = include_str!("../../../models/configs/qwen36_35b_a3b_fp8.config.json")
        .split_whitespace()
        .collect();
    assert!(
        config.contains("\"moe_intermediate_size\":512")
            && config.contains("\"weight_block_size\":[128,128]")
    );
    assert!(!config.contains("scale_fmt"));
    // The 8 experts of one token, and those of 32 tokens.
    for rows in [8, 256] {
        assert_eq!(check(split(&HALVES, 2, 256, rows, FP8)), Ok(()));
    }
}

/// The block size, the form of the scale, the unit and the number of parts are all free.
#[test]
fn other_blocks_forms_and_parts_are_accepted() {
    for form in [0, 1] {
        assert_eq!(
            check(split(
                &[(0, 1), (1, 2), (2, 3), (3, 4)],
                4,
                128,
                3,
                (128, form)
            )),
            Ok(())
        );
        assert_eq!(
            check(split(&[(0, 128), (128, 512)], 512, 1, 1, (128, form))),
            Ok(())
        );
        assert_eq!(check(split(&HALVES, 2, 48, 5, (16, form))), Ok(()));
        assert_eq!(check(split(&HALVES, 2, 3, 5, (1, form))), Ok(()));
    }
}

const INSIDE: Result<(), &str> =
    Err("partition-quant: a part begins inside a block, whose scale would be another one");

#[test]
fn a_cut_inside_a_block_is_refused_by_name() {
    // In a row of 512, parts of 128 are whole blocks and parts of 64 are not. A block of 512 leaves
    // no place to cut.
    let eighths: Vec<_> = (0..8).map(|i| (i, i + 1)).collect();
    for (parts, extent, w, blocks) in [
        (&[(0, 64), (64, 512)][..], 512, 1, FP8),
        (&eighths[..], 8, 64, FP8),
        (&HALVES[..], 2, 256, (512, 0)),
    ] {
        let c = split(parts, extent, w, 1, blocks);
        assert_eq!(
            <PartitionQuant<Held> as LawSpec<Ops>>::check_part(&c.ops, &[], &c.part_use),
            INSIDE
        );
        // The library refuses even earlier: a part's own row does not consist of whole blocks, so
        // its words are not a quantizer's.
        let refused = library(c);
        assert!(
            matches!(&refused, Refusal::Library(LibraryRefusal::WordsRefused(SpecKind::Op, _, id)) if id == QUANT),
            "{refused:?}"
        );
    }
}

/// A plan that only the law can refuse: each part has smaller blocks that fit it, so every operator
/// is a quantizer by itself.
#[test]
fn a_cut_inside_a_block_is_refused_when_the_parts_have_blocks_that_fit() {
    let parts = [(0, 64), (64, 512)];
    let mut c = split(&parts, 512, 1, 1, FP8);
    c.ops
        .iter_mut()
        .filter(|o| o.id == QUANT && o.attributes[1] < 512)
        .for_each(|o| o.attributes[2] = 64);
    assert_eq!(check(c), INSIDE);
}

#[test]
fn two_exchanged_parts_are_refused() {
    let thirds = [(0, 1), (1, 4)];
    let case = || split(&thirds, 4, 128, 1, FP8);
    let mut c = case();
    c.part_use.ops.swap(0, 1);
    assert_eq!(
        check(c),
        Err("partition: a part's op is not the split op at the part's size")
    );
    let mut c = case();
    c.part_use.parts.swap(0, 1);
    assert_eq!(
        check(c),
        Err("partition: a part starts after the part ahead of it ends")
    );
    // Equal halves: the parts' ops are the same, so only the slices show the exchange.
    let mut c = split(&HALVES, 2, 256, 1, FP8);
    c.part_use.in_slices[0]
        .as_mut()
        .expect("sliced")
        .ops
        .swap(0, 1);
    assert_eq!(
        check(c),
        Err("partition: an input's slices are not the parts' runs")
    );
    let mut c = split(&HALVES, 2, 256, 1, FP8);
    c.part_use
        .out_slices
        .as_mut()
        .expect("sliced")
        .ops
        .swap(0, 1);
    assert_eq!(
        check(c),
        Err("partition: the output's slices are not the parts' runs")
    );
    let mut c = case();
    c.part_use.combine = op(&mut c.ops, "coral/concat", &[1, 384, 128]);
    assert_eq!(
        check(c),
        Err("partition: an output split's combine is not the parts joined in order")
    );
}

/// A plan may not choose another block size or another form of the scale for a part.
#[test]
fn a_part_with_other_words_is_refused() {
    for words in [
        [1, 256, 64, 0],
        [1, 256, 256, 0],
        [1, 256, 128, 1],
        [2, 256, 128, 0],
    ] {
        let mut c = split(&HALVES, 2, 256, 1, FP8);
        c.part_use.ops[1] = op(&mut c.ops, QUANT, &words);
        assert_eq!(
            check(c),
            Err("partition: a part's op is not the split op at the part's size")
        );
    }
}

#[test]
fn other_rows_are_refused() {
    let unknown = Err("partition: no split of this op along this axis is proved");
    let mut c = split(&HALVES, 2, 256, 1, FP8);
    c.part_use.axis = AxisData::Reduction;
    assert_eq!(check(c), unknown);
    let mut c = split(&HALVES, 2, 256, 1, FP8);
    c.part_use.op = c.part_use.combine;
    assert_eq!(check(c), unknown);
    let mut c = split(&HALVES, 2, 256, 1, FP8);
    c.part_use.in_slices[0] = None;
    assert_eq!(check(c), Err("partition: the wrong inputs are read sliced"));
    let mut c = split(&HALVES, 2, 256, 1, FP8);
    c.part_use.op = op(&mut c.ops, QUANT, &[1, 384, 128, 0]);
    c.part_use.extent = 2;
    assert_eq!(check(c), INSIDE);
}

/// What the library refuses before it calls a law, or what never reaches this law: the law refuses
/// it by itself too.
#[test]
fn the_law_alone_refuses_what_a_library_never_hands_it() {
    type Law = PartitionQuant<Held>;
    let ask =
        |c: &Case, words: &[u64]| <Law as LawSpec<Ops>>::check_part(&c.ops, words, &c.part_use);
    let good = split(&HALVES, 2, 256, 1, FP8);
    assert_eq!(ask(&good, &[]), Ok(()));
    assert_eq!(ask(&good, &[7]), Err("partition: the law takes no words"));
    for words in [
        &[1, 512, 0, 0][..],
        &[1, 512, 100, 0],
        &[1, 512, 128, 3],
        &[1, 512, 128],
    ] {
        let mut c = split(&HALVES, 2, 256, 1, FP8);
        c.part_use.op = op(&mut c.ops, QUANT, words);
        assert_eq!(
            ask(&c, &[]),
            Err("partition-quant: the operator's words are not a quantizer's"),
            "{words:?}"
        );
    }
    let mut c = split(&[(0, 1), (1, 3)], 3, 128, 1, FP8);
    c.part_use.op = op(&mut c.ops, QUANT, &[1, 512, 128, 0]);
    assert_eq!(
        ask(&c, &[]),
        Err("partition: the extent does not divide the split dimension")
    );
    let (rewrite, node) = (
        LawUseData {
            law: 0,
            node: 0,
            nodes: vec![],
            lens: vec![],
        },
        NodeData {
            op: 0,
            inputs: vec![],
        },
    );
    let refused = <Law as LawSpec<Ops>>::check_rewrite(&good.ops, &[], &rewrite, &node);
    assert_eq!(refused, Err("partition-quant: this law only splits"));
}
