//! The split law for whole experts with FP4 weights, called as a deployment calls it: a library
//! lists the law and checks a policy table. The accepted rows are DeepSeek-V4-Flash's experts on
//! four GPUs and on one, and some of small sizes. Each refused row has one fault and is refused by
//! name.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_rewrite_quant::experts_law::PartitionRoundedExperts;
use coral_op_dense::copy::{Concat, Slice};
use coral_op_dense::linear::Add;
use coral_op_quant::humming::card_scales::Fp4Scales;
use coral_op_quant::experts::RoundedExperts;
use coral_op_quant::humming::tiled::Fp4Tiles;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::plugin::law::LawSpec;
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_plan_ir::plugin::{Library, Plugins};
use coral_plan_ir::refusal::Refusal;
use coral_graph_ir::{list, operators};

operators! {
    /// The operators that the law names, and the join that it refuses.
    type Ops = [
        Slice,
        Concat,
        Add,
        RoundedExperts,
        Fp4Tiles,
        Fp4Scales,
    ];
    struct Held;
}

/// A library with this law, as a serving root names it.
type Lib = Plugins<Ops, list![PartitionRoundedExperts<Held>], (), ()>;

const EXPERTS: &str = "coral/rounded-experts";
const LAW: &str = "coral/partition-rounded-experts";

type Runs = [(u64, u64)];

/// An operator's words for all the experts of a model.
type Words = [u64; 14];

/// DeepSeek-V4-Flash: 256 experts, of which a token takes 6; a width of 4,096, an inner width of
/// 2,048, and blocks of 32 codes.
const FLASH: Words = [256, 6, 4096, 2048, 10, 1, 128, 33, 32, 0, 256, 1, 0, 117];
/// Five experts, of which a token takes three; a width of 8, an inner width of 12, and blocks of 4.
const SMALL: Words = [5, 3, 8, 12, 5, 2, 4, 22, 4, 0, 5, 1, 0, 117];

const FOUR: &Runs = &[(0, 1), (1, 2), (2, 3), (3, 4)];
const TWO: &Runs = &[(0, 3), (3, 5)];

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

    /// The op of the slice of input `i` for part `k`.
    fn slice(&self, i: usize, k: usize) -> u64 {
        self.part_use.in_slices[i]
            .as_ref()
            .expect("a sliced input")
            .ops[k]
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

/// `words` for `count` experts from number `from` on.
fn own(words: Words, from: u64, count: u64) -> Words {
    let mut w = words;
    (w[9], w[10]) = (from, count);
    w
}

/// What one expert has in inputs 3 to 6: the bytes of its gate and up projections, their scales,
/// the bytes of its down projection, and the scales of that.
fn units(words: Words) -> [u64; 4] {
    let matrix = words[2] * words[3];
    [matrix, 2 * matrix / words[8], matrix / 2, matrix / words[8]]
}

/// The operator of `words`, split into `runs` of whole experts, with `w` experts a unit.
fn split(words: Words, runs: &Runs, w: u64) -> Case {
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
        in_axes: [None, None, None]
            .into_iter()
            .chain((0..4).map(|_| Some(AxisData::Output)))
            .collect(),
        in_slices: vec![None, None, None],
        out_slices: None,
    };
    let mut c = Case {
        ops: vec![],
        part_use,
    };
    c.op(EXPERTS, &words);
    c.part_use.ops = runs
        .iter()
        .map(|&(lo, hi)| c.op(EXPERTS, &own(words, words[9] + lo * w, (hi - lo) * w)))
        .collect();
    for unit in units(words) {
        let weight = c.slices(runs, extent, w * unit);
        c.part_use.in_slices.push(weight);
    }
    c.part_use.combine = c.op("coral/add", &[words[2], runs.len() as u64, words[11]]);
    c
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
    <PartitionRoundedExperts<Held> as LawSpec<Ops>>::check_part(&c.ops, &[], &c.part_use)
}

const PARTS: Result<(), &str> =
    Err("partition: a part's op is not the split op at the part's size");
const INPUTS: Result<(), &str> = Err("partition: an input's slices are not the parts' runs");
const SHAPE: Result<(), &str> = Err("partition: the wrong inputs are read sliced");
const SUM: Result<(), &str> = Err("partition-rounded-experts: the parts are not added up");
const FORMAT: Result<(), &str> =
    Err("partition: a part or the sum has another number format than the op");
const UNKNOWN: Result<(), &str> = Err("partition: no split of this op along this axis is proved");

/// **DeepSeek-V4-Flash on four GPUs**: 64 experts each, in order. The words are written out as they
/// are in a plan's table.
#[test]
fn flashs_experts_whole_on_four_gpus_and_on_one_are_accepted() {
    let mut c = split(FLASH, FOUR, 64);
    assert_eq!(
        *c.words(4),
        [256, 6, 4096, 2048, 10, 1, 128, 33, 32, 192, 64, 1, 0, 117]
    );
    // The third GPU's bytes and scales of the gate and up projections, then those of the down
    // projection.
    let third: Vec<Vec<u64>> = (3..7)
        .map(|i| c.ops[c.slice(i, 2) as usize].attributes.clone())
        .collect();
    let words = |all: u64| vec![1, all, all / 2, all / 4];
    // 256 experts with 8,388,608 bytes and 524,288 scales each, and half as many for the down
    // projection.
    let all = [2_147_483_648, 134_217_728, 1_073_741_824, 67_108_864];
    assert_eq!(third, all.map(words));
    assert_eq!(check(c), Ok(()));
    assert_eq!(
        check(split(FLASH, &[(0, 1)], 256)),
        Ok(()),
        "one GPU is a split into one part"
    );
}

/// The number of GPUs, equal shares and the first expert are all free.
#[test]
fn other_runs_of_experts_are_accepted() {
    for runs in [TWO, &[(0, 5)], &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]] {
        assert_eq!(check(split(SMALL, runs, 1)), Ok(()), "{runs:?}");
    }
    // An operator that has only the last two of the five experts, one on each GPU.
    assert_eq!(check(split(own(SMALL, 3, 2), &[(0, 1), (1, 2)], 1)), Ok(()));
}

/// The axis is cut correctly, but the second GPU names other experts than its run, or reads the
/// bytes or the scales of other experts. Last, a run that overlaps the one before it.
#[test]
fn a_run_that_begins_late_or_stands_twice_is_refused() {
    for (from, count) in [(4, 1), (2, 3), (0, 3), (0, 2), (3, 1)] {
        let mut c = split(SMALL, TWO, 1);
        *c.words(2) = own(SMALL, from, count).to_vec();
        assert_eq!(check(c), PARTS, "{count} experts from {from} on");
    }
    for (i, unit) in (3..7).zip(units(SMALL)) {
        for words in [
            [1, 5 * unit, 0, 2 * unit],
            [1, 5 * unit, 4 * unit, unit],
            [1, 5 * unit, 3 * unit - 1, 2 * unit],
        ] {
            let mut c = split(SMALL, TWO, 1);
            let o = c.slice(i, 1);
            *c.words(o) = words.to_vec();
            assert_eq!(check(c), INPUTS, "input {i}: {words:?}");
        }
    }
    let mut c = split(SMALL, TWO, 1);
    c.part_use.parts[1] = IntervalsData {
        ranges: vec![(2, 5)],
    };
    assert_eq!(
        check(c),
        Err("partition: a part starts before the part ahead of it ends")
    );
}

/// The scales of the down projection in place of those of the gate and up projections, and the two
/// weights exchanged.
#[test]
fn the_slices_of_another_weight_are_refused() {
    for (i, j) in [(4, 6), (3, 5)] {
        let mut c = split(FLASH, FOUR, 64);
        c.part_use.in_slices.swap(i, j);
        assert_eq!(check(c), INPUTS, "{i} and {j}");
    }
}

/// The parts joined in place of added, a sum of another number of parts or of another length, a sum
/// in another number format, and a split that also gives slices of its result.
#[test]
fn another_combine_is_refused() {
    let mut c = split(FLASH, FOUR, 64);
    c.part_use.combine = c.op("coral/concat", &[1, 1024, 1024, 1024, 1024]);
    assert_eq!(alone(&c), SUM);
    for (words, why) in [
        ([4096, 3, 1], SUM),
        ([2048, 4, 1], SUM),
        ([4096, 4, 0], FORMAT),
    ] {
        let mut c = split(FLASH, FOUR, 64);
        c.part_use.combine = c.op("coral/add", &words);
        assert_eq!(check(c), why, "{words:?}");
    }
    let mut c = split(FLASH, FOUR, 64);
    c.part_use.out_slices = c.slices(FOUR, 4, 1024);
    assert_eq!(
        check(c),
        Err("partition-rounded-experts: a split by experts gives slices of its result")
    );
}

/// Each word of a part is changed in turn; a whole operator that does not read the weights as the
/// checkpoint has them; and a whole operator that takes other scales than its parts.
#[test]
fn a_part_with_another_word_is_refused() {
    for j in 0..14 {
        let mut c = split(FLASH, FOUR, 64);
        c.words(3)[j] += 1;
        assert_eq!(alone(&c), PARTS, "word {j}");
    }
    for (j, value, why) in [(12, 1, UNKNOWN), (13, 116, PARTS)] {
        let mut c = split(FLASH, FOUR, 64);
        c.words(0)[j] = value;
        assert_eq!(alone(&c), why, "word {j} of the whole");
    }
}

/// The same split where every part reads its codes in tiles, and its scales in the order of the
/// H100 kernel and less by `shift`.
fn tiled(words: Words, runs: &Runs, w: u64, shift: u64) -> Case {
    let mut c = split(words, runs, w);
    let extent = runs.last().map_or(0, |r| r.1);
    c.words(0)[13] = shift;
    for k in 0..runs.len() {
        let part = c.part_use.ops[k];
        c.words(part)[12] = 1;
        c.words(part)[13] = shift;
    }
    let (width, inner, block) = (words[2], words[3], words[8]);
    for (input, rows, columns) in [(3, 2 * inner, width), (5, width, inner)] {
        let ops = runs
            .iter()
            .map(|&(lo, hi)| {
                c.op(
                    "coral/fp4-tiles",
                    &[rows, columns, extent * w, lo * w, (hi - lo) * w],
                )
            })
            .collect();
        c.part_use.in_slices[input] = Some(OpListData { ops });
    }
    for (input, rows, groups) in [(4, 2 * inner, width / block), (6, width, inner / block)] {
        let ops = runs
            .iter()
            .map(|&(lo, hi)| {
                c.op(
                    "coral/fp4-scales",
                    &[rows, groups, extent * w, lo * w, (hi - lo) * w, shift],
                )
            })
            .collect();
        c.part_use.in_slices[input] = Some(OpListData { ops });
    }
    c
}

/// **The parts may read their codes in tiles and their scales less by any one number**, on any
/// number of GPUs. The words of the third GPU's slices are written out.
#[test]
fn parts_that_read_tiles_are_accepted() {
    let mut c = tiled(FLASH, FOUR, 64, 117);
    assert_eq!(
        *c.words(3),
        [256, 6, 4096, 2048, 10, 1, 128, 33, 32, 128, 64, 1, 1, 117]
    );
    let third: Vec<Vec<u64>> = (3..7)
        .map(|i| c.ops[c.slice(i, 2) as usize].attributes.clone())
        .collect();
    assert_eq!(third[0], [4096, 4096, 256, 128, 64]);
    assert_eq!(third[1], [4096, 128, 256, 128, 64, 117]);
    assert_eq!(third[2], [4096, 2048, 256, 128, 64]);
    assert_eq!(third[3], [4096, 64, 256, 128, 64, 117]);
    assert_eq!(check(c), Ok(()));
    assert_eq!(check(tiled(FLASH, &[(0, 1)], 256, 117)), Ok(()), "one GPU");
    assert_eq!(
        check(tiled(FLASH, &[(0, 1), (1, 4)], 64, 0)),
        Ok(()),
        "unequal shares, and nothing taken off"
    );
}

/// Slices that do not match the parts' words: another shift, a plain slice, other matrices, another
/// run, and each form used for parts that read the other.
#[test]
fn slices_of_another_form_are_refused() {
    for (input, word, value) in [
        (3, 0, 2048),
        (3, 1, 2048),
        (3, 3, 0),
        (4, 0, 2048),
        (4, 1, 64),
        (4, 3, 0),
        (4, 5, 116),
        (5, 0, 2048),
        (5, 4, 63),
        (6, 1, 128),
        (6, 4, 63),
        (6, 5, 0),
    ] {
        let mut c = tiled(FLASH, FOUR, 64, 117);
        let o = c.slice(input, 2);
        assert_ne!(c.words(o)[word], value);
        c.words(o)[word] = value;
        assert_eq!(check(c), INPUTS, "input {input}, word {word} is {value}");
    }
    for input in 3..7 {
        let (mut plain, mut tiles) = (split(FLASH, FOUR, 64), tiled(FLASH, FOUR, 64, 117));
        let unit = 64 * units(FLASH)[input - 3];
        tiles.part_use.in_slices[input] = tiles.slices(FOUR, 4, unit);
        assert_eq!(
            check(tiles),
            INPUTS,
            "a plain slice of input {input} for parts that read tiles"
        );
        let other = tiled(FLASH, FOUR, 64, 0);
        let rows: Vec<RegisteredSpec> = (0..4)
            .map(|k| other.ops[other.slice(input, k) as usize].clone())
            .collect();
        let ops = rows
            .iter()
            .map(|o| plain.op(&o.id, &o.attributes))
            .collect();
        plain.part_use.in_slices[input] = Some(OpListData { ops });
        assert_eq!(
            check(plain),
            INPUTS,
            "input {input} in the other form for parts that read the file's"
        );
    }
}

/// One GPU has another shift, or reads another form than the first GPU; matrices that do not
/// consist of whole tiles; and a form that does not exist.
#[test]
fn parts_that_read_unlike_each_other_are_refused() {
    for (word, value) in [(12, 0), (13, 116), (13, 0)] {
        let mut c = tiled(FLASH, FOUR, 64, 117);
        c.words(3)[word] = value;
        assert_eq!(alone(&c), PARTS, "word {word} is {value}");
    }
    let tiles =
        Err("partition-rounded-experts: the parts read a weight in a form that it cannot have");
    assert_eq!(alone(&tiled(SMALL, TWO, 1, 117)), tiles);
    let mut c = tiled(FLASH, FOUR, 64, 117);
    c.words(1)[12] = 2;
    assert_eq!(alone(&c), tiles);
}

/// Every GPU reads the row, the chosen experts and their shares whole, and only its own weights.
#[test]
fn inputs_read_the_other_way_are_refused() {
    for input in 0..3 {
        let mut c = split(FLASH, FOUR, 64);
        c.part_use.in_slices[input] = c.slices(FOUR, 4, 2);
        assert_eq!(check(c), SHAPE, "input {input}");
    }
    for input in 3..7 {
        let mut c = split(FLASH, FOUR, 64);
        c.part_use.in_slices[input] = None;
        assert_eq!(check(c), SHAPE, "input {input}");
    }
    let mut c = split(FLASH, FOUR, 64);
    c.part_use.in_slices.pop();
    assert_eq!(check(c), SHAPE);
}

/// Another axis or operator, units that are not whole experts, experts past the model's last, and
/// rows that do not consist of whole blocks.
#[test]
fn what_is_no_split_by_whole_experts_is_refused() {
    for axis in [AxisData::Output, AxisData::Reduction] {
        let mut c = split(FLASH, FOUR, 64);
        c.part_use.axis = axis;
        assert_eq!(check(c), UNKNOWN);
    }
    let mut c = split(FLASH, FOUR, 64);
    c.part_use.op = c.part_use.combine;
    assert_eq!(check(c), UNKNOWN);
    let mut c = split(SMALL, TWO, 1);
    *c.words(0) = own(SMALL, 0, 4).to_vec();
    assert_eq!(
        check(c),
        Err("partition: the extent does not divide the split dimension")
    );
    // The library refuses such an operator before it calls the law; the law refuses it too.
    for (from, count) in [(1, 256), (257, 1), (u64::MAX, 256), (0, 0)] {
        let mut c = split(FLASH, FOUR, 64);
        *c.words(0) = own(FLASH, from, count).to_vec();
        let cause =
            "partition-rounded-experts: the operator names experts that the model does not have";
        assert_eq!(alone(&c), Err(cause), "{count} from {from} on");
    }
    for (j, value) in [
        (2, 0),
        (3, 0),
        (2, 4097),
        (3, 2049),
        (8, 0),
        (8, 1),
        (8, 33),
    ] {
        let mut c = split(FLASH, FOUR, 64);
        c.words(0)[j] = value;
        let cause = "partition-rounded-experts: a row of a weight has no whole blocks of codes";
        assert_eq!(alone(&c), Err(cause), "word {j} is {value}");
    }
    let c = split(FLASH, FOUR, 64);
    let words =
        <PartitionRoundedExperts<Held> as LawSpec<Ops>>::check_part(&c.ops, &[1], &c.part_use);
    assert_eq!(words, Err("partition: the law takes no words"));
}
