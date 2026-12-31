//! The splits of a layer's experts over two devices: the slices that take the gate and up matrices
//! from the one weight that holds both, and the products with the gate, up and down matrices. One
//! case has Qwen3.6's published sizes. The refused ones cover each way in which a split can be
//! wrong.
use coral_rewrite_dense::partition::law::Partition;
use coral_op_dense::activation::GatedSilu;
use coral_op_dense::attention::Attend;
use coral_op_dense::attention_rows::AttendRows;
use coral_op_dense::attention_scaled::AttendScaled;
use coral_op_dense::copy::{Concat, Lookup, RepeatSlice, Slice};
use coral_op_dense::experts::product::ExpertProduct;
use coral_op_dense::gate::GatedSigmoid;
use coral_op_dense::gated::GatedGeluTanh;
use coral_op_dense::gelu::GeluTanh;
use coral_op_dense::layer_norm::LayerNorm;
use coral_op_dense::linear::{Add, Matmul};
use coral_op_dense::lookup_rows::LookupRows;
use coral_op_dense::norm::RmsNorm;
use coral_op_dense::norm_plus_one::RmsNormPlusOne;
use coral_op_dense::rotate::Rotate;
use coral_graph_ir::data::{AxisData, IntervalsData, OpListData, PartUseData, RegisteredSpec};
use coral_graph_ir::operators;
use coral_graph_ir::plugin::law::LawSpec;

operators! {
    type Ops = [
        Matmul,
        Add,
        Slice,
        Concat,
        Rotate,
        GatedSilu,
        Attend,
        RmsNormPlusOne,
        GatedGeluTanh,
        AttendScaled,
        RmsNorm,
        GatedSigmoid,
        ExpertProduct,
        LayerNorm,
        GeluTanh,
        RepeatSlice,
        AttendRows,
        Lookup,
        LookupRows,
    ];
    struct Held;
}

const PARTS: &str = "partition: a part's op is not the split op at the part's size";
const INPUTS: &str = "partition: an input's slices are not the parts' runs";
const OUTPUTS: &str = "partition: the output's slices are not the parts' runs";
const SHAPE: &str = "partition: the wrong inputs are read sliced";
const JOIN: &str = "partition: an output split's combine is not the parts joined in order";
const SUM: &str = "partition: a reduction split's combine is not the sum of its parts";
const FORMAT: &str = "partition: a part or the sum has another number format than the op";
const UNKNOWN: &str = "partition: no split of this op along this axis is proved";

type Runs = [(u64, u64)];

/// The first and the second half of an axis of two units.
const HALF: &Runs = &[(0, 1), (1, 2)];

/// The same two halves, exchanged.
const EXCHANGED: &Runs = &[(1, 2), (0, 1)];

/// A layer's experts: how many there are, how many a row takes, the width of a row, and the inner
/// width of an expert.
#[derive(Clone, Copy)]
struct Sizes {
    experts: u64,
    chosen: u64,
    hidden: u64,
    inner: u64,
    /// How many inputs the down matrices are in.
    tensors: u64,
}

/// The sizes of Qwen3.6.
const QWEN: Sizes = Sizes {
    experts: 256,
    chosen: 8,
    hidden: 2048,
    inner: 512,
    tensors: 1,
};

/// A partition, and the op table whose ops it names.
struct Case {
    ops: Vec<RegisteredSpec>,
    part_use: PartUseData,
}

impl Case {
    fn op(&mut self, id: &str, words: &[u64]) -> u64 {
        self.ops.push(RegisteredSpec {
            id: id.to_string(),
            attributes: words.to_vec(),
        });
        self.ops.len() as u64 - 1
    }

    /// The slices of `rows` rows of `extent` units of `w` entries, one slice for each run.
    fn slices(&mut self, runs: &Runs, extent: u64, rows: u64, w: u64) -> Option<OpListData> {
        let words = |&(lo, hi): &(u64, u64)| [rows, extent * w, lo * w, (hi - lo) * w];
        Some(OpListData {
            ops: runs
                .iter()
                .map(|r| self.op("coral/slice", &words(r)))
                .collect(),
        })
    }

    fn check(&self) -> Result<(), &'static str> {
        <Partition<Held> as LawSpec<Ops>>::check_part(&self.ops, &[], &self.part_use)
    }
}

/// A partition that splits the op `id` with the words `whole` into parts with the words
/// `part(entries)`, with `w` entries per unit. The caller adds the inputs' slices, the combine and
/// the result's slices.
fn split(
    axis: AxisData,
    runs: &Runs,
    (id, whole): (&str, &[u64]),
    w: u64,
    part: impl Fn(u64) -> Vec<u64>,
) -> Case {
    let part_use = PartUseData {
        op: 0,
        axis,
        extent: runs.last().map_or(0, |r| r.1),
        parts: runs
            .iter()
            .map(|&r| IntervalsData { ranges: vec![r] })
            .collect(),
        ops: Vec::new(),
        combine: 0,
        in_axes: Vec::new(),
        in_slices: Vec::new(),
        out_slices: None,
    };
    let mut c = Case {
        ops: Vec::new(),
        part_use,
    };
    c.op(id, whole);
    c.part_use.ops = runs
        .iter()
        .map(|&(lo, hi)| c.op(id, &part((hi - lo) * w)))
        .collect();
    c
}

/// Adds the concatenation of the parts of a result of `rows` rows, in order, and the result's
/// slices.
fn joined(mut c: Case, runs: &Runs, rows: u64, w: u64) -> Case {
    let mut join = vec![rows];
    join.extend(runs.iter().map(|&(lo, hi)| (hi - lo) * w));
    c.part_use.combine = c.op("coral/concat", &join);
    c.part_use.out_slices = c.slices(runs, c.part_use.extent, rows, w);
    c.part_use.in_axes = c
        .part_use
        .in_slices
        .iter()
        .map(|s| s.as_ref().map(|_| AxisData::Output))
        .collect();
    c
}

impl Sizes {
    /// The gate matrices (`at` 0) or the up matrices (`at` 1) taken from the weight that holds both
    /// for every expert, split by the inner width.
    fn cut(&self, at: u64, runs: &Runs) -> Case {
        let one = self.inner * self.hidden;
        let extent = runs.last().map_or(0, |r| r.1);
        let words = |m: u64| vec![self.experts, 2 * m, at * m, m];
        let mut c = split(
            AxisData::Output,
            runs,
            ("coral/slice", &words(one)),
            one / extent,
            words,
        );
        c.part_use.in_slices = vec![c.slices(runs, extent, 2 * self.experts, one / extent)];
        joined(c, runs, self.experts, one / extent)
    }

    /// The words of a product with matrices of `out` rows of `inn` numbers, in `tensors` inputs.
    fn product(&self, inn: u64, out: u64, own: u64, tensors: u64) -> Vec<u64> {
        vec![
            self.experts,
            self.chosen,
            inn,
            out,
            own,
            0,
            self.experts,
            tensors,
            0,
        ]
    }

    /// The products with the gate or the up matrices, split by the matrices' rows: with two parts,
    /// each GPU has half of the inner width of every expert.
    fn gate(&self, runs: &Runs) -> Case {
        let extent = runs.last().map_or(0, |r| r.1);
        let words = |m: u64| self.product(self.hidden, m, 0, 1);
        let mut c = split(
            AxisData::Output,
            runs,
            ("coral/expert-product", &words(self.inner)),
            self.inner / extent,
            words,
        );
        let w = self.inner / extent;
        c.part_use.in_slices = vec![
            None,
            None,
            c.slices(runs, extent, self.experts, w * self.hidden),
        ];
        joined(c, runs, self.chosen, w)
    }

    /// The products with the down matrices, split by the matrices' columns: those of each GPU are a
    /// partial sum.
    fn down(&self, runs: &Runs) -> Case {
        let extent = runs.last().map_or(0, |r| r.1);
        let words = |m: u64| self.product(m, self.hidden, 1, self.tensors);
        let w = self.inner / extent;
        let mut c = split(
            AxisData::Reduction,
            runs,
            ("coral/expert-product", &words(self.inner)),
            w,
            words,
        );
        c.part_use.in_slices = vec![c.slices(runs, extent, self.chosen, w), None];
        for _ in 0..self.tensors {
            let weight = c.slices(runs, extent, self.experts / self.tensors * self.hidden, w);
            c.part_use.in_slices.push(weight);
        }
        c.part_use.in_axes = c
            .part_use
            .in_slices
            .iter()
            .map(|s| s.as_ref().map(|_| AxisData::Reduction))
            .collect();
        c.part_use.combine = c.op(
            "coral/add",
            &[self.chosen * self.hidden, runs.len() as u64, 0],
        );
        c
    }

    /// Every split of a layer.
    fn all(&self, runs: &Runs) -> [Case; 4] {
        [
            self.cut(0, runs),
            self.cut(1, runs),
            self.gate(runs),
            self.down(runs),
        ]
    }
}

/// **Qwen3.6 on two GPUs**: 256 experts with an inner width of 512, rows of 2,048 numbers, 8
/// experts taken. Each GPU has 256 of the inner numbers of every expert. The words are written out
/// as in a plan's op table.
#[test]
fn accepts_qwens_experts_over_two_cards() {
    let words = |c: &Case, o: u64| c.ops[o as usize].attributes.clone();
    let slices = |c: &Case, l: &Option<OpListData>| -> Vec<Vec<u64>> {
        l.as_ref()
            .map_or(Vec::new(), |l| l.ops.iter().map(|&o| words(c, o)).collect())
    };
    let half = 256 * 2048;
    let [gates, ups, gate, down] = QWEN.all(HALF);
    // Both slices read the same piece of the weight on each GPU: half of the rows of each of its
    // 512 matrices, which are gate and up in turn.
    let piece = vec![
        vec![512, 2 * half, 0, half],
        vec![512, 2 * half, half, half],
    ];
    for (c, whole, part) in [
        (
            &gates,
            vec![256, 4 * half, 0, 2 * half],
            vec![256, 2 * half, 0, half],
        ),
        (
            &ups,
            vec![256, 4 * half, 2 * half, 2 * half],
            vec![256, 2 * half, half, half],
        ),
    ] {
        assert_eq!(
            (
                words(c, c.part_use.op),
                words(c, c.part_use.ops[0]),
                words(c, c.part_use.ops[1])
            ),
            (whole, part.clone(), part)
        );
        assert_eq!(slices(c, &c.part_use.in_slices[0]), piece);
        assert_eq!(words(c, c.part_use.combine), [256, half, half]);
    }
    assert_eq!(
        words(&gate, gate.part_use.op),
        [256, 8, 2048, 512, 0, 0, 256, 1, 0]
    );
    assert_eq!(
        words(&gate, gate.part_use.ops[0]),
        [256, 8, 2048, 256, 0, 0, 256, 1, 0]
    );
    // A product reads what the slice gives: the ops have the same words.
    assert_eq!(
        slices(&gate, &gate.part_use.in_slices[2]),
        slices(&gates, &gates.part_use.out_slices)
    );
    assert_eq!(
        words(&down, down.part_use.op),
        [256, 8, 512, 2048, 1, 0, 256, 1, 0]
    );
    assert_eq!(
        words(&down, down.part_use.ops[0]),
        [256, 8, 256, 2048, 1, 0, 256, 1, 0]
    );
    assert_eq!(
        slices(&down, &down.part_use.in_slices[0]),
        slices(&gate, &gate.part_use.out_slices)
    );
    assert_eq!(
        slices(&down, &down.part_use.in_slices[2])[1],
        [256 * 2048, 512, 256, 256]
    );
    assert_eq!(words(&down, down.part_use.combine), [8 * 2048, 2, 0]);
    for c in [gates, ups, gate, down] {
        assert_eq!(c.check(), Ok(()));
    }
}

/// Other numbers of GPUs, uneven runs, and a checkpoint with one tensor per expert.
#[test]
fn accepts_other_runs() {
    let small = Sizes {
        experts: 6,
        chosen: 2,
        hidden: 5,
        inner: 12,
        tensors: 6,
    };
    for runs in [
        HALF,
        &[(0, 1), (1, 4)],
        &[(0, 1), (1, 3), (3, 6)],
        &[(0, 3), (3, 6), (6, 9), (9, 12)],
    ] {
        for tensors in [1, 2, 6] {
            for c in (Sizes { tensors, ..small }).all(runs) {
                assert_eq!(
                    c.check(),
                    Ok(()),
                    "{runs:?}, {tensors} tensors: {}",
                    c.ops[0].id
                );
            }
        }
    }
}

/// A missing part, a part given twice, and two parts exchanged are refused by the parts themselves.
#[test]
fn refuses_runs_that_are_no_split() {
    for (runs, cause) in [
        (
            vec![(0, 1)],
            "partition: the last part does not end at the extent",
        ),
        (
            vec![(1, 2)],
            "partition: a part starts after the part ahead of it ends",
        ),
        (
            vec![(0, 1), (0, 1), (1, 2)],
            "partition: a part starts before the part ahead of it ends",
        ),
        (
            vec![(0, 1), (1, 2), (1, 2)],
            "partition: a part starts before the part ahead of it ends",
        ),
        (
            EXCHANGED.to_vec(),
            "partition: a part starts after the part ahead of it ends",
        ),
    ] {
        for mut c in QWEN.all(HALF) {
            c.part_use.parts = runs
                .iter()
                .map(|&r| IntervalsData { ranges: vec![r] })
                .collect();
            assert_eq!(c.check(), Err(cause), "{runs:?}: {}", c.ops[0].id);
        }
    }
}

/// The partition has two parts, but the op of one GPU is missing, both GPUs have the same half, or
/// each has the other's.
#[test]
fn refuses_halves_on_the_wrong_card() {
    for mut c in QWEN.all(HALF) {
        c.part_use.ops.pop();
        assert_eq!(c.check(), Err(PARTS), "{}", c.ops[0].id);
    }
    for i in 0..4 {
        let inputs = QWEN.all(HALF)[i].part_use.in_slices.len();
        for input in 0..inputs {
            for change in [
                |l: &mut Vec<u64>| l[1] = l[0],
                |l: &mut Vec<u64>| l[0] = l[1],
                |l: &mut Vec<u64>| l.swap(0, 1),
            ] {
                let [a, b, g, d] = QWEN.all(HALF);
                let mut c = [a, b, g, d].into_iter().nth(i).expect("one of four");
                let Some(l) = c.part_use.in_slices[input].as_mut() else {
                    continue;
                };
                change(&mut l.ops);
                assert_eq!(c.check(), Err(INPUTS), "{} input {input}", c.ops[0].id);
            }
        }
    }
    for mut c in [QWEN.cut(0, HALF), QWEN.cut(1, HALF), QWEN.gate(HALF)] {
        c.part_use
            .out_slices
            .as_mut()
            .expect("an output split")
            .ops
            .swap(0, 1);
        assert_eq!(c.check(), Err(OUTPUTS), "{}", c.ops[0].id);
    }
}

/// If the parts' values are added, every input and every op must be cut at the same inner numbers.
/// Halves of different widths would give values of the same length that add up to something else.
#[test]
fn refuses_halves_of_different_widths_where_the_join_adds() {
    let quarters: &Runs = &[(0, 1), (1, 4)];
    let lopsided = |c: &mut Case, rows: u64| c.slices(quarters, 4, rows, 128);
    for (input, rows) in [(0, 8), (2, 256 * 2048)] {
        let mut c = QWEN.down(HALF);
        c.part_use.in_slices[input] = lopsided(&mut c, rows);
        assert_eq!(c.check(), Err(INPUTS), "input {input}");
    }
    let mut c = QWEN.down(HALF);
    c.part_use.ops[0] = c.op("coral/expert-product", &QWEN.product(128, 2048, 1, 1));
    c.part_use.ops[1] = c.op("coral/expert-product", &QWEN.product(384, 2048, 1, 1));
    assert_eq!(c.check(), Err(PARTS));
    // With all of them at the same uneven cut, it is a split.
    assert_eq!(QWEN.down(quarters).check(), Ok(()));
}

/// A sum instead of the concatenation, and the reverse; a sum of one part, or of three; a sum of
/// another length; slices of a partial sum.
#[test]
fn refuses_another_combine() {
    let mut c = QWEN.gate(HALF);
    c.part_use.combine = c.op("coral/add", &[8 * 256, 2, 0]);
    assert_eq!(c.check(), Err(JOIN));
    for words in [&[8 * 2048, 1, 0][..], &[8 * 2048, 3, 0], &[8 * 1024, 2, 0]] {
        let mut c = QWEN.down(HALF);
        c.part_use.combine = c.op("coral/add", words);
        assert_eq!(c.check(), Err(SUM));
    }
    let mut c = QWEN.down(HALF);
    c.part_use.combine = c.op("coral/concat", &[8, 2048, 2048]);
    assert_eq!(c.check(), Err(SUM));
    let mut c = QWEN.down(HALF);
    c.part_use.out_slices = c.slices(HALF, 2, 8, 1024);
    assert_eq!(
        c.check(),
        Err("partition: a reduction split gives slices of its result")
    );
}

/// The numbers of the experts taken are read whole on both GPUs, and so is the input row of the
/// gate product. The input rows of the down product are not.
#[test]
fn refuses_inputs_read_the_other_way() {
    for (make, input, rows) in [
        (Sizes::gate as fn(&Sizes, &Runs) -> Case, 0, 1),
        (Sizes::gate, 1, 1),
        (Sizes::down, 1, 1),
    ] {
        let mut c = make(&QWEN, HALF);
        c.part_use.in_slices[input] = c.slices(HALF, 2, rows, 4);
        assert_eq!(c.check(), Err(SHAPE), "input {input}");
    }
    for (make, input) in [
        (Sizes::gate as fn(&Sizes, &Runs) -> Case, 2),
        (Sizes::down, 0),
        (Sizes::down, 2),
    ] {
        let mut c = make(&QWEN, HALF);
        c.part_use.in_slices[input] = None;
        assert_eq!(c.check(), Err(SHAPE), "input {input}");
        c.part_use.in_slices.pop();
        assert_eq!(c.check(), Err(SHAPE), "input {input} left out");
    }
}

/// Changes each word of a part of a product. A different format is refused as such.
#[test]
fn refuses_a_part_with_another_word() {
    for make in [Sizes::gate as fn(&Sizes, &Runs) -> Case, Sizes::down] {
        for j in 0..9 {
            let mut c = make(&QWEN, HALF);
            let o = c.part_use.ops[1] as usize;
            c.ops[o].attributes[j] += 1;
            assert_eq!(
                c.check(),
                Err(if j == 8 { FORMAT } else { PARTS }),
                "word {j}"
            );
        }
    }
    let mut c = QWEN.down(HALF);
    let o = c.part_use.combine as usize;
    c.ops[o].attributes[2] = 1;
    assert_eq!(c.check(), Err(FORMAT));
    // A matrix product in a part.
    let mut c = QWEN.gate(HALF);
    c.part_use.ops[1] = c.op("coral/matmul", &[8, 256, 2048, 0]);
    assert_eq!(c.check(), Err(PARTS));
}

/// The gate matrices cut in a wrong way.
#[test]
fn refuses_wrong_cuts_of_the_gates() {
    let half = 256 * 2048;
    // The first GPU would have all gate matrices and the second all up matrices.
    let mut c = QWEN.cut(0, HALF);
    c.part_use.in_slices[0] = c.slices(HALF, 2, 256, 2 * half);
    assert_eq!(c.check(), Err(INPUTS));
    // A GPU that takes its up matrices for the gates, or cuts the whole weight a second time.
    for words in [
        [256, 2 * half, half, half],
        [256, 4 * half, 0, half],
        [256, 4 * half, half, half],
        [128, 2 * half, 0, half],
    ] {
        let mut c = QWEN.cut(0, HALF);
        c.part_use.ops[1] = c.op("coral/slice", &words);
        assert_eq!(c.check(), Err(PARTS), "{words:?}");
    }
    // A run that is not one of several equal blocks of its row: it goes from the middle of the gate
    // matrix to that of the up matrix, the row has one block and a half, or the run starts at the
    // row's end.
    for words in [
        [256, 4 * half, half, 2 * half],
        [256, 3 * half, 0, 2 * half],
        [256, 4 * half, 4 * half, 2 * half],
    ] {
        let mut c = QWEN.cut(0, HALF);
        c.ops[0].attributes = words.to_vec();
        assert_eq!(c.check(), Err(UNKNOWN), "{words:?}");
    }
    let mut c = QWEN.cut(0, HALF);
    c.part_use.axis = AxisData::Reduction;
    assert_eq!(c.check(), Err(UNKNOWN));
}

/// The split by whole experts belongs to another law. Words that no expert product has are no
/// split.
#[test]
fn refuses_what_is_not_proved_here() {
    let mut c = QWEN.gate(HALF);
    c.part_use.axis = AxisData::Expert;
    assert_eq!(c.check(), Err(UNKNOWN));
    for (j, word) in [(7, 0), (7, 3)] {
        let mut c = QWEN.down(HALF);
        c.ops[0].attributes[j] = word;
        assert_eq!(c.check(), Err(UNKNOWN), "word {j}");
    }
    let mut c = QWEN.down(HALF);
    c.ops[0].attributes[2] = 511;
    assert_eq!(
        c.check(),
        Err("partition: the extent does not divide the split dimension")
    );
    let mut c = QWEN.down(HALF);
    c.ops[0].attributes[7] = 1 << 7;
    assert_eq!(
        c.check(),
        Err(SHAPE),
        "the weights lie in 128 inputs, and the partition names one"
    );
}
