//! The partition law on small tables: the splits that it accepts, and refused partitions for its
//! reasons.
use coral_rewrite_dense::partition::format::check_format;
use coral_rewrite_dense::partition::law::Partition;
use coral_rewrite_dense::partition::laws::operator_descriptions;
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
use coral_graph_ir::operators;
use coral_graph_ir::data::{AxisData, IntervalsData, OpListData, PartUseData, RegisteredSpec};
use coral_graph_ir::plugin::law::LawSpec;
use coral_graph_ir::plugin::list::Named;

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
type Law = Partition<Held>;

/// An op table under construction. An op's number is its position.
struct Table(Vec<RegisteredSpec>);

impl Table {
    fn op(&mut self, id: &str, words: &[u64]) -> u64 {
        self.0.push(RegisteredSpec {
            id: id.to_string(),
            attributes: words.to_vec(),
        });
        self.0.len() as u64 - 1
    }

    /// The slices of `rows` rows of `extent` units of `w` entries, one slice for each part.
    fn slices(&mut self, parts: &[(u64, u64)], extent: u64, rows: u64, w: u64) -> OpListData {
        let ops = parts
            .iter()
            .map(|&(lo, hi)| self.op("coral/slice", &[rows, extent * w, lo * w, (hi - lo) * w]))
            .collect();
        OpListData { ops }
    }
}

fn runs(parts: &[(u64, u64)]) -> Vec<IntervalsData> {
    parts
        .iter()
        .map(|&p| IntervalsData { ranges: vec![p] })
        .collect()
}

/// A product of `places` rows of 6 with a weight of `extent * w` rows, split by the weight's rows.
fn output(parts: &[(u64, u64)], extent: u64, w: u64, places: u64) -> (Table, PartUseData) {
    let mut t = Table(Vec::new());
    let op = t.op("coral/matmul", &[places, extent * w, 6, 0]);
    let ops = parts
        .iter()
        .map(|&(lo, hi)| t.op("coral/matmul", &[places, (hi - lo) * w, 6, 0]))
        .collect();
    let mut join = vec![places];
    join.extend(parts.iter().map(|&(lo, hi)| (hi - lo) * w));
    let combine = t.op("coral/concat", &join);
    let weight = t.slices(parts, extent, 1, w * 6);
    let out = t.slices(parts, extent, places, w);
    let part_use = PartUseData {
        op,
        axis: AxisData::Output,
        extent,
        parts: runs(parts),
        ops,
        combine,
        in_axes: vec![None, Some(AxisData::Output)],
        in_slices: vec![None, Some(weight)],
        out_slices: Some(out),
    };
    (t, part_use)
}

/// A product of `places` rows of `extent * w` with a weight of 6 rows, split by the weight's
/// columns.
fn reduction(parts: &[(u64, u64)], extent: u64, w: u64, places: u64) -> (Table, PartUseData) {
    let mut t = Table(Vec::new());
    let op = t.op("coral/matmul", &[places, 6, extent * w, 0]);
    let ops = parts
        .iter()
        .map(|&(lo, hi)| t.op("coral/matmul", &[places, 6, (hi - lo) * w, 0]))
        .collect();
    let combine = t.op("coral/add", &[places * 6, parts.len() as u64, 0]);
    let input = t.slices(parts, extent, places, w);
    let weight = t.slices(parts, extent, 6, w);
    let part_use = PartUseData {
        op,
        axis: AxisData::Reduction,
        extent,
        parts: runs(parts),
        ops,
        combine,
        in_axes: vec![Some(AxisData::Output), Some(AxisData::Reduction)],
        in_slices: vec![Some(input), Some(weight)],
        out_slices: None,
    };
    (t, part_use)
}

/// A rotation of `places` rows of `extent * n` heads of 4, split by heads. The angles are read
/// whole.
fn rotation(parts: &[(u64, u64)], extent: u64, n: u64, places: u64) -> (Table, PartUseData) {
    let mut t = Table(Vec::new());
    let op = t.op("coral/rotate", &[places, extent * n, 4, 0]);
    let ops = parts
        .iter()
        .map(|&(lo, hi)| t.op("coral/rotate", &[places, (hi - lo) * n, 4, 0]))
        .collect();
    let mut join = vec![places];
    join.extend(parts.iter().map(|&(lo, hi)| (hi - lo) * n * 4));
    let combine = t.op("coral/concat", &join);
    let heads = t.slices(parts, extent, places, n * 4);
    let out = t.slices(parts, extent, places, n * 4);
    let part_use = PartUseData {
        op,
        axis: AxisData::Output,
        extent,
        parts: runs(parts),
        ops,
        combine,
        in_axes: vec![Some(AxisData::Output), None, None],
        in_slices: vec![Some(heads), None, None],
        out_slices: Some(out),
    };
    (t, part_use)
}

/// A gated product of `places` rows of `extent * w`, with a gate and a value, split by columns.
fn gated(parts: &[(u64, u64)], extent: u64, w: u64, places: u64) -> (Table, PartUseData) {
    gate_of("coral/gated-silu", parts, extent, w, places)
}

/// Every gated product, by its operator.
const GATES: [&str; 2] = ["coral/gated-silu", "coral/gated-gelu-tanh"];

/// The same split of any gated product.
fn gate_of(
    id: &str,
    parts: &[(u64, u64)],
    extent: u64,
    w: u64,
    places: u64,
) -> (Table, PartUseData) {
    let mut t = Table(Vec::new());
    let op = t.op(id, &[places * extent * w, 0]);
    let ops = parts
        .iter()
        .map(|&(lo, hi)| t.op(id, &[places * (hi - lo) * w, 0]))
        .collect();
    let mut join = vec![places];
    join.extend(parts.iter().map(|&(lo, hi)| (hi - lo) * w));
    let combine = t.op("coral/concat", &join);
    let (gate, up, out) = (
        t.slices(parts, extent, places, w),
        t.slices(parts, extent, places, w),
        t.slices(parts, extent, places, w),
    );
    let part_use = PartUseData {
        op,
        axis: AxisData::Output,
        extent,
        parts: runs(parts),
        ops,
        combine,
        in_axes: vec![Some(AxisData::Output), Some(AxisData::Output)],
        in_slices: vec![Some(gate), Some(up)],
        out_slices: Some(out),
    };
    (t, part_use)
}

/// An attention with `extent * keys` key heads of 4 and `share` query heads for each, split by
/// heads. `marks`: 1 if the attention has marks.
fn attention(
    parts: &[(u64, u64)],
    extent: u64,
    heads: (u64, u64),
    marks: u64,
) -> (Table, PartUseData) {
    attention_of(None, parts, extent, heads, marks)
}

/// The same split, of attention whose scores have another divisor if `divisor` is given.
fn attention_of(
    divisor: Option<u64>,
    parts: &[(u64, u64)],
    extent: u64,
    (keys, share): (u64, u64),
    marks: u64,
) -> (Table, PartUseData) {
    let mut t = Table(Vec::new());
    let (places, n) = (2, keys * share);
    let id = if divisor.is_some() {
        "coral/attention-scaled"
    } else {
        "coral/attention"
    };
    let words = |t: &mut Table, units: u64| {
        let mut w = vec![places, units * n, units * keys, 4, 1, 0, marks, 0];
        w.extend(divisor);
        t.op(id, &w)
    };
    let op = words(&mut t, extent);
    let ops = parts
        .iter()
        .map(|&(lo, hi)| words(&mut t, hi - lo))
        .collect();
    let mut join = vec![places];
    join.extend(parts.iter().map(|&(lo, hi)| (hi - lo) * n * 4));
    let combine = t.op("coral/concat", &join);
    let mut in_slices = vec![
        Some(t.slices(parts, extent, places, n * 4)),
        Some(t.slices(parts, extent, places, keys * 4)),
        Some(t.slices(parts, extent, places, keys * 4)),
    ];
    let mut in_axes = vec![
        Some(AxisData::Output),
        Some(AxisData::Output),
        Some(AxisData::Output),
    ];
    if marks == 1 {
        in_slices.push(None);
        in_axes.push(None);
    }
    let out = t.slices(parts, extent, places, n * 4);
    let part_use = PartUseData {
        op,
        axis: AxisData::Output,
        extent,
        parts: runs(parts),
        ops,
        combine,
        in_axes,
        in_slices,
        out_slices: Some(out),
    };
    (t, part_use)
}

/// A norm of `places` rows of `extent * n` heads of 4, split by heads. All heads have one weight of
/// 4, stored as its distance from 1, which is read whole.
fn normed(parts: &[(u64, u64)], extent: u64, n: u64, places: u64) -> (Table, PartUseData) {
    let mut t = Table(Vec::new());
    let words = |t: &mut Table, units: u64| {
        t.op(
            "coral/rms-norm-plus-one",
            &[places * units * n, 4, 1, 1_000_000, 0],
        )
    };
    let op = words(&mut t, extent);
    let ops = parts
        .iter()
        .map(|&(lo, hi)| words(&mut t, hi - lo))
        .collect();
    let mut join = vec![places];
    join.extend(parts.iter().map(|&(lo, hi)| (hi - lo) * n * 4));
    let combine = t.op("coral/concat", &join);
    let heads = t.slices(parts, extent, places, n * 4);
    let out = t.slices(parts, extent, places, n * 4);
    let part_use = PartUseData {
        op,
        axis: AxisData::Output,
        extent,
        parts: runs(parts),
        ops,
        combine,
        in_axes: vec![Some(AxisData::Output), None],
        in_slices: vec![Some(heads), None],
        out_slices: Some(out),
    };
    (t, part_use)
}

/// An operator that makes its result row by row, split by rows: `places` places of `extent * n`
/// rows. `more` has the words after the number of rows, and `out` the numbers in a row of the
/// result. For each input, `reads` has the numbers per row if it is read by rows, and `None` if it
/// is read whole.
struct ByRows {
    id: &'static str,
    more: &'static [u64],
    reads: &'static [Option<u64>],
    out: u64,
}

impl ByRows {
    fn split(
        &self,
        parts: &[(u64, u64)],
        extent: u64,
        n: u64,
        places: u64,
    ) -> (Table, PartUseData) {
        let mut t = Table(Vec::new());
        let words =
            |t: &mut Table, units: u64| t.op(self.id, &[&[places * units * n], self.more].concat());
        let op = words(&mut t, extent);
        let ops = parts
            .iter()
            .map(|&(lo, hi)| words(&mut t, hi - lo))
            .collect();
        let mut join = vec![places];
        join.extend(parts.iter().map(|&(lo, hi)| (hi - lo) * n * self.out));
        let combine = t.op("coral/concat", &join);
        let in_slices: Vec<_> = self
            .reads
            .iter()
            .map(|r| r.map(|w| t.slices(parts, extent, places, n * w)))
            .collect();
        let out = t.slices(parts, extent, places, n * self.out);
        let part_use = PartUseData {
            op,
            axis: AxisData::Output,
            extent,
            parts: runs(parts),
            ops,
            combine,
            in_axes: self
                .reads
                .iter()
                .map(|r| r.map(|_| AxisData::Output))
                .collect(),
            in_slices,
            out_slices: Some(out),
        };
        (t, part_use)
    }
}

/// Columns 2 to 4 of rows of 6; rows of 1, of 2 and of 3 joined; a gate and its 3 values; the RMS
/// norm and the layer norm of rows of 4; an activation; a sum of two; and rows of 6 times a matrix
/// of 5 rows.
const BY_ROWS: [ByRows; 8] = [
    ByRows {
        id: "coral/slice",
        more: &[6, 2, 3],
        reads: &[Some(6)],
        out: 3,
    },
    ByRows {
        id: "coral/concat",
        more: &[1, 2, 3],
        reads: &[Some(1), Some(2), Some(3)],
        out: 6,
    },
    ByRows {
        id: "coral/gated-sigmoid",
        more: &[3, 0],
        reads: &[Some(1), Some(3)],
        out: 3,
    },
    ByRows {
        id: "coral/rms-norm",
        more: &[4, 1, 1_000_000, 0],
        reads: &[Some(4), None],
        out: 4,
    },
    ByRows {
        id: "coral/layer-norm",
        more: &[4, 1, 1_000_000, 0],
        reads: &[Some(4), None, None],
        out: 4,
    },
    ByRows {
        id: "coral/gelu-tanh",
        more: &[0],
        reads: &[Some(1)],
        out: 1,
    },
    ByRows {
        id: "coral/add",
        more: &[2, 0],
        reads: &[Some(1), Some(1)],
        out: 1,
    },
    ByRows {
        id: "coral/matmul",
        more: &[5, 6, 0],
        reads: &[Some(6), None],
        out: 5,
    },
];

fn check(t: &Table, u: &PartUseData) -> Result<(), &'static str> {
    <Law as LawSpec<Ops>>::check_part(&t.0, &[], u)
}

const HALVES: [(u64, u64); 2] = [(0, 2), (2, 4)];

#[test]
fn accepts_every_split() {
    for places in [1, 3] {
        for (parts, extent) in [(&HALVES[..], 4), (&[(0, 1), (1, 4), (4, 5)][..], 5)] {
            for w in [1, 8] {
                let (t, u) = output(parts, extent, w, places);
                assert_eq!(check(&t, &u), Ok(()));
                let (t, u) = reduction(parts, extent, w, places);
                assert_eq!(check(&t, &u), Ok(()));
                let (t, u) = rotation(parts, extent, w, places);
                assert_eq!(check(&t, &u), Ok(()));
                let (t, u) = gated(parts, extent, w, places);
                assert_eq!(check(&t, &u), Ok(()));
                let (t, u) = attention(parts, extent, (w, 4), places / 3);
                assert_eq!(check(&t, &u), Ok(()));
                let (t, u) = attention_of(Some(168), parts, extent, (w, 4), places / 3);
                assert_eq!(check(&t, &u), Ok(()));
                let (t, u) = normed(parts, extent, w, places);
                assert_eq!(check(&t, &u), Ok(()));
                for op in BY_ROWS {
                    let (t, u) = op.split(parts, extent, w, places);
                    assert_eq!(check(&t, &u), Ok(()), "{}", op.id);
                }
                for id in GATES {
                    let (t, u) = gate_of(id, parts, extent, w, places);
                    assert_eq!(check(&t, &u), Ok(()), "{id}");
                }
            }
        }
    }
}

#[test]
fn refuses_parts_that_are_no_split() {
    for (parts, cause) in [
        (
            vec![(0, 3), (2, 4)],
            "partition: a part starts before the part ahead of it ends",
        ),
        (
            vec![(0, 1), (2, 4)],
            "partition: a part starts after the part ahead of it ends",
        ),
        (
            vec![(1, 2), (2, 4)],
            "partition: a part starts after the part ahead of it ends",
        ),
        (
            vec![(0, 2), (2, 3)],
            "partition: the last part does not end at the extent",
        ),
        (vec![(0, 0), (0, 4)], "partition: a part is empty"),
        (vec![], "partition: there are no parts"),
    ] {
        let (t, u) = output(&parts, 4, 1, 1);
        assert_eq!(check(&t, &u), Err(cause));
        let (t, u) = reduction(&parts, 4, 1, 1);
        assert_eq!(check(&t, &u), Err(cause));
    }
    let (t, mut u) = output(&HALVES, 4, 1, 1);
    u.parts[1].ranges = vec![(2, 3), (3, 4)];
    assert_eq!(check(&t, &u), Err("partition: a part is not one interval"));
}

#[test]
fn refuses_the_other_splits_combine() {
    let (mut t, mut u) = reduction(&HALVES, 4, 1, 1);
    u.combine = t.op("coral/concat", &[1, 6, 6]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a reduction split's combine is not the sum of its parts")
    );
    let (mut t, mut u) = output(&HALVES, 4, 1, 1);
    u.combine = t.op("coral/add", &[2, 2, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: an output split's combine is not the parts joined in order")
    );
}

#[test]
fn refuses_wrong_slices() {
    let (mut t, mut u) = output(&HALVES, 4, 1, 1);
    let swapped = t.slices(&[(2, 4), (0, 2)], 4, 1, 6);
    u.in_slices[1] = Some(swapped);
    assert_eq!(
        check(&t, &u),
        Err("partition: an input's slices are not the parts' runs")
    );
    let (t, mut u) = output(&HALVES, 4, 1, 1);
    u.out_slices = None;
    assert_eq!(
        check(&t, &u),
        Err("partition: the output's slices are not the parts' runs")
    );
    let (mut t, mut u) = reduction(&HALVES, 4, 1, 1);
    u.out_slices = Some(t.slices(&HALVES, 4, 1, 1));
    assert_eq!(
        check(&t, &u),
        Err("partition: a reduction split gives slices of its result")
    );
    let (t, mut u) = reduction(&HALVES, 4, 1, 1);
    u.in_slices[0] = None;
    assert_eq!(
        check(&t, &u),
        Err("partition: the wrong inputs are read sliced")
    );
}

#[test]
fn refuses_wrong_ops() {
    let (mut t, mut u) = output(&HALVES, 4, 1, 1);
    u.ops[1] = t.op("coral/matmul", &[1, 3, 6, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a part's op is not the split op at the part's size")
    );
    let (mut t, mut u) = output(&HALVES, 4, 1, 1);
    u.op = t.op("coral/scale", &[4, 3, 2, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: no split of this op along this axis is proved")
    );
    let (t, mut u) = output(&HALVES, 4, 1, 1);
    u.axis = AxisData::Expert;
    assert_eq!(
        check(&t, &u),
        Err("partition: no split of this op along this axis is proved")
    );
    let (mut t, mut u) = output(&HALVES, 4, 1, 1);
    u.op = t.op("coral/matmul", &[1, 5, 6, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: the extent does not divide the split dimension")
    );
    let (t, u) = output(&HALVES, 4, 1, 1);
    assert_eq!(
        <Law as LawSpec<Ops>>::check_part(&t.0, &[7], &u),
        Err("partition: the law takes no words")
    );
}

#[test]
fn refuses_wrong_rotations() {
    let (mut t, mut u) = rotation(&HALVES, 4, 2, 1);
    u.in_slices[1] = Some(t.slices(&HALVES, 4, 1, 1));
    assert_eq!(
        check(&t, &u),
        Err("partition: the wrong inputs are read sliced")
    );
    let (t, mut u) = rotation(&HALVES, 4, 2, 1);
    u.axis = AxisData::Reduction;
    assert_eq!(
        check(&t, &u),
        Err("partition: no split of this op along this axis is proved")
    );
    let (mut t, mut u) = rotation(&HALVES, 4, 2, 1);
    u.ops[0] = t.op("coral/rotate", &[1, 4, 2, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a part's op is not the split op at the part's size")
    );
}

/// Two partitions chain if the output slices of the first and the input slices of the second are
/// the same ops of the table: here a split product and the rotation of its result, over one list of
/// slices.
#[test]
fn accepts_a_chain_through_shared_slices() {
    let parts = [(0, 1), (1, 2)];
    let (mut t, first) = output(&parts, 2, 8, 1);
    let shared = first
        .out_slices
        .as_ref()
        .map(|s| OpListData { ops: s.ops.clone() });
    let op = t.op("coral/rotate", &[1, 4, 4, 0]);
    let half = t.op("coral/rotate", &[1, 2, 4, 0]);
    let turned = PartUseData {
        op,
        axis: AxisData::Output,
        extent: 2,
        parts: runs(&parts),
        ops: vec![half, half],
        combine: first.combine,
        in_axes: vec![Some(AxisData::Output), None, None],
        in_slices: vec![shared, None, None],
        out_slices: first
            .out_slices
            .as_ref()
            .map(|s| OpListData { ops: s.ops.clone() }),
    };
    assert_eq!(check(&t, &first), Ok(()));
    assert_eq!(check(&t, &turned), Ok(()));
}

#[test]
fn refuses_wrong_gated_products() {
    for id in GATES {
        let split = || gate_of(id, &HALVES, 4, 2, 1);
        let (t, mut u) = split();
        u.in_slices[1] = None;
        assert_eq!(
            check(&t, &u),
            Err("partition: the wrong inputs are read sliced")
        );
        for input in 0..2 {
            let (mut t, mut u) = split();
            u.in_slices[input] = Some(t.slices(&[(2, 4), (0, 2)], 4, 1, 2));
            assert_eq!(
                check(&t, &u),
                Err("partition: an input's slices are not the parts' runs")
            );
        }
        let (t, mut u) = split();
        u.axis = AxisData::Reduction;
        assert_eq!(
            check(&t, &u),
            Err("partition: no split of this op along this axis is proved")
        );
        let (mut t, mut u) = split();
        u.ops[1] = t.op(id, &[3, 0]);
        assert_eq!(
            check(&t, &u),
            Err("partition: a part's op is not the split op at the part's size")
        );
        // A part with another activation: its words are the same, so only the operator's name
        // differs.
        for other in GATES.into_iter().filter(|o| *o != id) {
            let (mut t, mut u) = split();
            u.ops[1] = t.op(other, &[4, 0]);
            assert_eq!(
                check(&t, &u),
                Err("partition: a part's op is not the split op at the part's size")
            );
        }
    }
}

#[test]
fn refuses_wrong_attentions() {
    // 12 query heads on 8 key heads: a unit has 3 query heads and 2 key heads.
    let (mut t, mut u) = attention(&HALVES, 4, (2, 2), 0);
    u.op = t.op("coral/attention", &[2, 12, 8, 4, 1, 0, 0, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a unit of heads cuts a group that shares a key head")
    );
    let (mut t, mut u) = attention(&HALVES, 4, (2, 2), 0);
    u.op = t.op("coral/attention", &[2, 16, 2, 4, 1, 0, 0, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: the extent does not divide the split dimension")
    );
    // A part with another mask.
    let (mut t, mut u) = attention(&HALVES, 4, (2, 2), 0);
    u.ops[1] = t.op("coral/attention", &[2, 8, 4, 4, 0, 0, 0, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a part's op is not the split op at the part's size")
    );
    // The marks read sliced, and the keys read by the slices of the other part.
    let (mut t, mut u) = attention(&HALVES, 4, (2, 2), 1);
    u.in_slices[3] = Some(t.slices(&HALVES, 4, 2, 1));
    assert_eq!(
        check(&t, &u),
        Err("partition: the wrong inputs are read sliced")
    );
    let (mut t, mut u) = attention(&HALVES, 4, (2, 2), 0);
    u.in_slices[1] = Some(t.slices(&[(2, 4), (0, 2)], 4, 2, 8));
    assert_eq!(
        check(&t, &u),
        Err("partition: an input's slices are not the parts' runs")
    );
    let (t, mut u) = attention(&HALVES, 4, (2, 2), 0);
    u.axis = AxisData::Reduction;
    assert_eq!(
        check(&t, &u),
        Err("partition: no split of this op along this axis is proved")
    );
}

/// The splits of the operators that Gemma 3 has and Llama does not.
fn of_gemma() -> Vec<(Table, PartUseData)> {
    vec![
        gate_of("coral/gated-gelu-tanh", &HALVES, 4, 2, 1),
        attention_of(Some(168), &HALVES, 4, (2, 2), 0),
        normed(&HALVES, 4, 2, 1),
    ]
}

/// The parts joined in the other order. The runs have different sizes, so the words of the
/// concatenation show it.
#[test]
fn refuses_parts_joined_in_another_order() {
    let parts = [(0, 1), (1, 4)];
    for (mut t, mut u) in [
        gate_of("coral/gated-gelu-tanh", &parts, 4, 2, 1),
        attention_of(Some(168), &parts, 4, (2, 2), 0),
        normed(&parts, 4, 2, 1),
    ] {
        assert_eq!(check(&t, &u), Ok(()));
        let w = t.0[u.combine as usize].attributes.clone();
        u.combine = t.op("coral/concat", &[w[0], w[2], w[1]]);
        assert_eq!(
            check(&t, &u),
            Err("partition: an output split's combine is not the parts joined in order")
        );
    }
}

/// Parts of one size, exchanged: the words of the concatenation are the same in both orders, so
/// only the slices of the result can show it.
#[test]
fn refuses_equal_halves_exchanged() {
    for (mut t, mut u) in of_gemma() {
        let whole = t.0[u.combine as usize].attributes.clone();
        let w = whole[1] / 2;
        u.out_slices = Some(t.slices(&[(2, 4), (0, 2)], 4, whole[0], w));
        assert_eq!(
            check(&t, &u),
            Err("partition: the output's slices are not the parts' runs")
        );
    }
}

#[test]
fn refuses_wrong_norms() {
    // The weight read sliced: each part would scale its heads by a piece of it.
    let (mut t, mut u) = normed(&HALVES, 4, 2, 1);
    u.in_slices[1] = Some(t.slices(&HALVES, 4, 1, 1));
    assert_eq!(
        check(&t, &u),
        Err("partition: the wrong inputs are read sliced")
    );
    // The heads read whole.
    let (t, mut u) = normed(&HALVES, 4, 2, 1);
    u.in_slices[0] = None;
    assert_eq!(
        check(&t, &u),
        Err("partition: the wrong inputs are read sliced")
    );
    // 5 heads over 2 units: the cut goes through the middle of head 2, counted from 0.
    let half = [(0, 1), (1, 2)];
    let (mut t, mut u) = normed(&half, 2, 3, 1);
    u.op = t.op("coral/rms-norm-plus-one", &[5, 4, 1, 1_000_000, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: the extent does not divide the split dimension")
    );
    // 6 heads of 4 cut at entry 10 or 14, each in the middle of a head: once in the input's slices,
    // once in the result's.
    for at in [10, 14] {
        let (mut t, mut u) = normed(&half, 2, 3, 1);
        let ops = vec![
            t.op("coral/slice", &[1, 24, 0, at]),
            t.op("coral/slice", &[1, 24, at, 24 - at]),
        ];
        u.in_slices[0] = Some(OpListData { ops });
        assert_eq!(
            check(&t, &u),
            Err("partition: an input's slices are not the parts' runs")
        );
        let (mut t, mut u) = normed(&half, 2, 3, 1);
        let ops = vec![
            t.op("coral/slice", &[1, 24, 0, at]),
            t.op("coral/slice", &[1, 24, at, 24 - at]),
        ];
        u.out_slices = Some(OpListData { ops });
        assert_eq!(
            check(&t, &u),
            Err("partition: the output's slices are not the parts' runs")
        );
    }
    // The heads of two places cut as one run: the first part would have both heads of place 0 and
    // none of place 1.
    let (mut t, mut u) = normed(&half, 2, 1, 2);
    u.in_slices[0] = Some(t.slices(&half, 2, 1, 8));
    assert_eq!(
        check(&t, &u),
        Err("partition: an input's slices are not the parts' runs")
    );
    // A part with another width or epsilon, or with the norm that applies its weight as stored.
    for (id, words) in [
        ("coral/rms-norm-plus-one", [8, 2, 1, 1_000_000, 0]),
        ("coral/rms-norm-plus-one", [4, 4, 1, 100_000, 0]),
        ("coral/rms-norm-plus-one", [4, 4, 2, 1_000_000, 0]),
        ("coral/rms-norm", [4, 4, 1, 1_000_000, 0]),
    ] {
        let (mut t, mut u) = normed(&HALVES, 4, 2, 1);
        u.ops[1] = t.op(id, &words);
        assert_eq!(
            check(&t, &u),
            Err("partition: a part's op is not the split op at the part's size")
        );
    }
    let (t, mut u) = normed(&HALVES, 4, 2, 1);
    u.axis = AxisData::Reduction;
    assert_eq!(
        check(&t, &u),
        Err("partition: no split of this op along this axis is proved")
    );
    // Without a positive epsilon a row of zeros has no value, so values for one part's rows do not
    // mean that the other rows have any.
    for (place, word) in [(1, 0), (2, 0), (3, 0)] {
        let (mut t, u) = normed(&HALVES, 4, 2, 1);
        for o in [u.op, u.ops[0], u.ops[1]] {
            t.0[o as usize].attributes[place] = word;
        }
        assert_eq!(
            check(&t, &u),
            Err("partition: a norm's width or epsilon is not positive")
        );
    }
}

#[test]
fn refuses_wrong_scaled_attentions() {
    let split = || attention_of(Some(168), &HALVES, 4, (2, 2), 0);
    // A part with another divisor, and a part that is the plain attention, which has none.
    let (mut t, mut u) = split();
    u.ops[1] = t.op("coral/attention-scaled", &[2, 8, 4, 4, 1, 0, 0, 0, 128]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a part's op is not the split op at the part's size")
    );
    let (mut t, mut u) = split();
    u.ops[1] = t.op("coral/attention", &[2, 8, 4, 4, 1, 0, 0, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a part's op is not the split op at the part's size")
    );
    let (mut t, mut u) = attention(&HALVES, 4, (2, 2), 0);
    u.ops[1] = t.op("coral/attention-scaled", &[2, 8, 4, 4, 1, 0, 0, 0, 168]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a part's op is not the split op at the part's size")
    );
    // 12 query heads on 8 key heads: a unit cuts a group.
    let (mut t, mut u) = split();
    u.op = t.op("coral/attention-scaled", &[2, 12, 8, 4, 1, 0, 0, 0, 168]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a unit of heads cuts a group that shares a key head")
    );
    for input in 0..3 {
        let (mut t, mut u) = split();
        u.in_slices[input] =
            Some(t.slices(&[(2, 4), (0, 2)], 4, 2, if input == 0 { 16 } else { 8 }));
        assert_eq!(
            check(&t, &u),
            Err("partition: an input's slices are not the parts' runs")
        );
    }
    // The word of the divisor is missing.
    let (mut t, u) = split();
    t.0[u.op as usize].attributes.pop();
    assert_eq!(
        check(&t, &u),
        Err("partition: no split of this op along this axis is proved")
    );
}

/// Halves of another format than the whole. In the scaled attention the format is not the last
/// word: that is the divisor, which is the same in all.
#[test]
fn refuses_gemmas_halves_of_another_format() {
    for changed in [&[0, 1][..], &[1][..]] {
        for (mut t, u) in of_gemma() {
            for &k in changed {
                let r = &mut t.0[u.ops[k] as usize];
                let at = if r.id == "coral/attention-scaled" {
                    7
                } else {
                    r.attributes.len() - 1
                };
                r.attributes[at] = 1;
            }
            assert_eq!(
                check(&t, &u),
                Err("partition: a part or the sum has another number format than the op")
            );
        }
    }
}

/// Gemma 3 27B over two devices, one place: the norm of 32 query heads and of 16 key heads of 128,
/// the attention with its divisor 168, and the gated product of 21,504 columns.
#[test]
fn accepts_the_gemma_rows() {
    let half = [(0, 1), (1, 2)];
    let mut t = Table(Vec::new());
    let mut part_use =
        |id: &str, whole: &[u64], part: &[u64], sliced: &[u64], reads: usize, out: u64| {
            let slices = |t: &mut Table, w: u64| Some(t.slices(&half, 2, 1, w));
            let (op, one) = (t.op(id, whole), t.op(id, part));
            let mut in_slices: Vec<_> = sliced.iter().map(|&w| slices(&mut t, w)).collect();
            in_slices.resize_with(reads, || None);
            let u = PartUseData {
                op,
                axis: AxisData::Output,
                extent: 2,
                parts: runs(&half),
                ops: vec![one, one],
                combine: t.op("coral/concat", &[1, out, out]),
                in_axes: in_slices
                    .iter()
                    .map(|s| s.as_ref().map(|_| AxisData::Output))
                    .collect(),
                in_slices,
                out_slices: slices(&mut t, out),
            };
            assert_eq!(check(&t, &u), Ok(()), "{id}");
        };
    part_use(
        "coral/rms-norm-plus-one",
        &[32, 128, 1, 1_000_000, 1],
        &[16, 128, 1, 1_000_000, 1],
        &[2048],
        2,
        2048,
    );
    part_use(
        "coral/rms-norm-plus-one",
        &[16, 128, 1, 1_000_000, 1],
        &[8, 128, 1, 1_000_000, 1],
        &[1024],
        2,
        1024,
    );
    let (whole, part) = (
        [1, 32, 16, 128, 2, 1024, 0, 0, 168],
        [1, 16, 8, 128, 2, 1024, 0, 0, 168],
    );
    part_use(
        "coral/attention-scaled",
        &whole,
        &part,
        &[2048, 1024, 1024],
        3,
        2048,
    );
    part_use(
        "coral/gated-gelu-tanh",
        &[21504, 0],
        &[10752, 0],
        &[10752, 10752],
        2,
        10752,
    );
}

/// Llama 3.1 8B over two devices: attention with 32 query heads and 8 key heads of 128, as the plan
/// builder writes the partition, with the operator `whole` for the whole and `halves` for the
/// parts.
fn llama(whole: &str, halves: [&str; 2]) -> (Table, PartUseData) {
    let parts = [(0, 1), (1, 2)];
    let mut t = Table(Vec::new());
    let op = t.op(whole, &[1, 32, 8, 128, 1, 0, 0, 0]);
    let ops = halves
        .iter()
        .map(|id| t.op(id, &[1, 16, 4, 128, 1, 0, 0, 0]))
        .collect();
    let combine = t.op("coral/concat", &[1, 2048, 2048]);
    let (q, kv) = (t.slices(&parts, 2, 1, 2048), t.slices(&parts, 2, 1, 512));
    let shared = |l: &OpListData| Some(OpListData { ops: l.ops.clone() });
    let part_use = PartUseData {
        op,
        axis: AxisData::Output,
        extent: 2,
        parts: runs(&parts),
        ops,
        combine,
        in_axes: vec![
            Some(AxisData::Output),
            Some(AxisData::Output),
            Some(AxisData::Output),
        ],
        in_slices: vec![shared(&q), shared(&kv), shared(&kv)],
        out_slices: shared(&q),
    };
    (t, part_use)
}

const PLAIN: &str = "coral/attention";
const SCALED: &str = "coral/attention-scaled";

/// Llama's partition with the divisor 168 for each operator that has one.
fn scaled(whole: &str, halves: [&str; 2]) -> (Table, PartUseData) {
    let (mut t, u) = llama(whole, halves);
    for r in t.0.iter_mut().filter(|r| r.id == SCALED) {
        r.attributes.push(168);
    }
    (t, u)
}

/// Halves with the whole's operator are accepted, in both of its forms.
#[test]
fn accepts_the_llama_row() {
    for op in [PLAIN, SCALED] {
        let (t, u) = scaled(op, [op; 2]);
        assert_eq!(check(&t, &u), Ok(()), "{op}");
    }
}

/// A half may not be the other attention. The halves must have the whole's mask and format, and
/// half of its heads.
#[test]
fn refuses_other_halves_of_llamas_row() {
    let part = Err("partition: a part's op is not the split op at the part's size");
    for (whole, halves) in [
        (PLAIN, [PLAIN, SCALED]),
        (PLAIN, [SCALED, PLAIN]),
        (PLAIN, [SCALED; 2]),
        (SCALED, [PLAIN, SCALED]),
        (SCALED, [SCALED, PLAIN]),
        (SCALED, [PLAIN; 2]),
    ] {
        let (t, u) = scaled(whole, halves);
        assert_eq!(check(&t, &u), part, "{whole}: {halves:?}");
    }
    let format = Err("partition: a part or the sum has another number format than the op");
    for op in [PLAIN, SCALED] {
        for (word, n, cause) in [(1, 32, part), (4, 0, part), (7, 1, format)] {
            let (mut t, u) = scaled(op, [op; 2]);
            for k in &u.ops {
                t.0[*k as usize].attributes[word] = n;
            }
            assert_eq!(check(&t, &u), cause, "{op}, word {word}");
        }
    }
    let (mut t, u) = scaled(SCALED, [SCALED; 2]);
    for k in &u.ops {
        *t.0[*k as usize].attributes.last_mut().unwrap() = 128;
    }
    assert_eq!(
        check(&t, &u),
        part,
        "halves with another divisor than the whole"
    );
}

/// A result has its op's format, so a split may not change the format: not of all parts, not of
/// one, and not of the sum.
#[test]
fn refuses_another_format() {
    let cause = Err("partition: a part or the sum has another number format than the op");
    for split in [output, reduction, rotation, gated] {
        for changed in [&[0, 1][..], &[1][..]] {
            let (mut t, u) = split(&HALVES, 4, 1, 1);
            for &k in changed {
                *t.0[u.ops[k] as usize].attributes.last_mut().unwrap() = 1;
            }
            assert_eq!(check(&t, &u), cause);
        }
        let (mut t, u) = split(&HALVES, 4, 1, 1);
        *t.0[u.op as usize].attributes.last_mut().unwrap() = 1;
        assert_eq!(check(&t, &u), cause);
    }
    let (mut t, u) = reduction(&HALVES, 4, 1, 1);
    t.0[u.combine as usize].attributes[2] = 1;
    assert_eq!(check(&t, &u), cause);
    // The same format everywhere, whichever it is.
    for f in [1, 5] {
        let (mut t, u) = reduction(&HALVES, 4, 1, 1);
        for r in t.0.iter_mut().filter(|r| r.id != "coral/slice") {
            *r.attributes.last_mut().unwrap() = f;
        }
        assert_eq!(check(&t, &u), Ok(()));
    }
}

#[test]
fn refuses_sizes_past_a_word() {
    let big = 1 << 40;
    let (mut t, mut u) = output(&HALVES, 4, 1, 1);
    u.op = t.op("coral/matmul", &[1, 4 * big, big, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a size does not fit in 64 bits")
    );
    let (mut t, mut u) = reduction(&HALVES, 4, 1, 1);
    u.op = t.op("coral/matmul", &[big, big, 4, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a size does not fit in 64 bits")
    );
}

#[test]
fn refuses_wrong_reductions() {
    let (mut t, mut u) = reduction(&HALVES, 4, 1, 1);
    u.ops[1] = t.op("coral/matmul", &[1, 6, 3, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a part's op is not the split op at the part's size")
    );
    for i in 0..2 {
        let (mut t, mut u) = reduction(&HALVES, 4, 1, 1);
        u.in_slices[i] = Some(t.slices(&[(2, 4), (0, 2)], 4, [1, 6][i], 1));
        assert_eq!(
            check(&t, &u),
            Err("partition: an input's slices are not the parts' runs")
        );
    }
    let (mut t, mut u) = reduction(&HALVES, 4, 1, 1);
    u.op = t.op("coral/matmul", &[1, 6, 5, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: the extent does not divide the split dimension")
    );
}

/// Qwen3.6 over two devices, one place. Attention has 16 query heads and 2 key heads of 256. The
/// query and its gate are sliced from one row of 512 per head, 64 numbers of a head are rotated and
/// joined with the other 192, and each number of the result has its own gate. The recurrent layer's
/// read has 32 heads of 128, normed by one weight.
#[test]
fn accepts_the_qwen_rows() {
    let half = [(0, 1), (1, 2)];
    for (rows, op) in [
        (
            16,
            ByRows {
                id: "coral/slice",
                more: &[512, 0, 256],
                reads: &[Some(512)],
                out: 256,
            },
        ),
        (
            16,
            ByRows {
                id: "coral/slice",
                more: &[512, 256, 256],
                reads: &[Some(512)],
                out: 256,
            },
        ),
        (
            16,
            ByRows {
                id: "coral/slice",
                more: &[256, 0, 64],
                reads: &[Some(256)],
                out: 64,
            },
        ),
        (
            2,
            ByRows {
                id: "coral/slice",
                more: &[256, 0, 64],
                reads: &[Some(256)],
                out: 64,
            },
        ),
        (
            16,
            ByRows {
                id: "coral/slice",
                more: &[256, 64, 192],
                reads: &[Some(256)],
                out: 192,
            },
        ),
        (
            2,
            ByRows {
                id: "coral/slice",
                more: &[256, 64, 192],
                reads: &[Some(256)],
                out: 192,
            },
        ),
        (
            16,
            ByRows {
                id: "coral/concat",
                more: &[64, 192],
                reads: &[Some(64), Some(192)],
                out: 256,
            },
        ),
        (
            2,
            ByRows {
                id: "coral/concat",
                more: &[64, 192],
                reads: &[Some(64), Some(192)],
                out: 256,
            },
        ),
        (
            4096,
            ByRows {
                id: "coral/gated-sigmoid",
                more: &[1, 0],
                reads: &[Some(1), Some(1)],
                out: 1,
            },
        ),
        (
            32,
            ByRows {
                id: "coral/rms-norm",
                more: &[128, 1, 1_000_000, 0],
                reads: &[Some(128), None],
                out: 128,
            },
        ),
    ] {
        let (t, u) = op.split(&half, 2, rows / 2, 1);
        assert_eq!(t.0[u.op as usize].attributes[0], rows);
        assert_eq!(t.0[u.ops[0] as usize].attributes[0], rows / 2);
        assert_eq!(check(&t, &u), Ok(()), "{} of {rows} rows", op.id);
    }
}

/// The query and its gate cut in the wrong way: the first device would hold all queries and the
/// second all gates.
#[test]
fn refuses_queries_on_one_device_and_gates_on_the_other() {
    let half = [(0, 1), (1, 2)];
    let q = ByRows {
        id: "coral/slice",
        more: &[512, 0, 256],
        reads: &[Some(512)],
        out: 256,
    };
    let (mut t, mut u) = q.split(&half, 2, 8, 1);
    u.in_slices[0] = Some(t.slices(&half, 2, 16, 256));
    assert_eq!(
        check(&t, &u),
        Err("partition: an input's slices are not the parts' runs")
    );
    // A device that takes half of each query, where it should take each of its queries whole.
    let (mut t, mut u) = q.split(&half, 2, 8, 1);
    u.ops = vec![
        t.op("coral/slice", &[16, 512, 0, 128]),
        t.op("coral/slice", &[16, 512, 128, 128]),
    ];
    assert_eq!(
        check(&t, &u),
        Err("partition: a part's op is not the split op at the part's size")
    );
}

/// The rotated 64 numbers of a head and its other 192, exchanged or cut within a head.
#[test]
fn refuses_wrong_joins_of_a_head() {
    let half = [(0, 1), (1, 2)];
    let head = ByRows {
        id: "coral/concat",
        more: &[64, 192],
        reads: &[Some(64), Some(192)],
        out: 256,
    };
    for words in [[8, 192, 64], [16, 32, 96]] {
        let (mut t, mut u) = head.split(&half, 2, 8, 1);
        u.ops[1] = t.op("coral/concat", &words);
        assert_eq!(
            check(&t, &u),
            Err("partition: a part's op is not the split op at the part's size")
        );
    }
    let (t, mut u) = head.split(&half, 2, 8, 1);
    u.in_slices.swap(0, 1);
    assert_eq!(
        check(&t, &u),
        Err("partition: an input's slices are not the parts' runs")
    );
    let (t, mut u) = head.split(&half, 2, 8, 1);
    u.in_slices.pop();
    assert_eq!(
        check(&t, &u),
        Err("partition: the wrong inputs are read sliced")
    );
}

#[test]
fn refuses_wrong_splits_by_rows() {
    for op in BY_ROWS {
        let split = || op.split(&HALVES, 4, 2, 1);
        for (i, read) in op.reads.iter().enumerate() {
            let (mut t, mut u) = split();
            // An input that is read by rows is read whole, and one that every row needs whole is
            // read by rows.
            u.in_slices[i] = if read.is_some() {
                None
            } else {
                Some(t.slices(&HALVES, 4, 1, 1))
            };
            assert_eq!(
                check(&t, &u),
                Err("partition: the wrong inputs are read sliced"),
                "{} {i}",
                op.id
            );
            if let Some(w) = read {
                let (mut t, mut u) = split();
                u.in_slices[i] = Some(t.slices(&[(2, 4), (0, 2)], 4, 1, 2 * w));
                assert_eq!(
                    check(&t, &u),
                    Err("partition: an input's slices are not the parts' runs"),
                    "{} {i}",
                    op.id
                );
            }
        }
        // Exchanged halves of the result.
        let (mut t, mut u) = split();
        u.out_slices = Some(t.slices(&[(2, 4), (0, 2)], 4, 1, 2 * op.out));
        assert_eq!(
            check(&t, &u),
            Err("partition: the output's slices are not the parts' runs"),
            "{}",
            op.id
        );
        // Changes each word of a part: the rows, and each word after them. The last word is the
        // format, except in the two copies.
        for j in 0..=op.more.len() {
            let (mut t, u) = split();
            t.0[u.ops[1] as usize].attributes[j] += 1;
            let format = j == op.more.len() && !matches!(op.id, "coral/slice" | "coral/concat");
            let cause = if format {
                "partition: a part or the sum has another number format than the op"
            } else {
                "partition: a part's op is not the split op at the part's size"
            };
            assert_eq!(check(&t, &u), Err(cause), "{} word {j}", op.id);
        }
        // 5 rows over 2 units.
        let (mut t, mut u) = op.split(&[(0, 1), (1, 2)], 2, 3, 1);
        u.op = t.op(op.id, &[&[5], op.more].concat());
        assert_eq!(
            check(&t, &u),
            Err("partition: the extent does not divide the split dimension"),
            "{}",
            op.id
        );
        let (t, mut u) = split();
        u.axis = AxisData::Reduction;
        // A product has a reduction split, by the 6 columns of its matrix, but these are not 4
        // equal units.
        let cause = if op.id == "coral/matmul" {
            "partition: the extent does not divide the split dimension"
        } else {
            "partition: no split of this op along this axis is proved"
        };
        assert_eq!(check(&t, &u), Err(cause), "{}", op.id);
        // No words at all.
        let (mut t, u) = split();
        t.0[u.op as usize].attributes.clear();
        assert_eq!(
            check(&t, &u),
            Err("partition: no split of this op along this axis is proved"),
            "{}",
            op.id
        );
    }
    // The other RMS norm in a part: the words are the same, but the weight is applied differently.
    let (mut t, mut u) = BY_ROWS[3].split(&HALVES, 4, 2, 1);
    u.ops[1] = t.op("coral/rms-norm-plus-one", &[4, 4, 1, 1_000_000, 0]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a part's op is not the split op at the part's size")
    );
}

/// **A sum has a split by rows up to 16 terms**, and one of more terms has none, because the check
/// makes a list with one entry for each input. A sum of no terms is 0 in each part as in the whole.
#[test]
fn a_sum_of_more_terms_than_are_read_has_no_split() {
    const EACH: [Option<u64>; 17] = [Some(1); 17];
    let of = |more: &'static [u64], terms: usize| {
        let (t, u) = ByRows {
            id: "coral/add",
            more,
            reads: &EACH[..terms],
            out: 1,
        }
        .split(&HALVES, 4, 2, 1);
        check(&t, &u)
    };
    assert_eq!(of(&[0, 0], 0), Ok(()));
    assert_eq!(of(&[16, 0], 16), Ok(()));
    assert_eq!(
        of(&[17, 0], 17),
        Err("partition: no split of this op along this axis is proved")
    );
}

/// What each kind of operator says of its number format: a copy has none, `gated-delta` always has
/// f32 (1), and the others name it in a word.
#[test]
fn an_operator_says_its_format() {
    let same = |whole: (&str, &[u64]), part: (&str, &[u64])| {
        let (mut t, mut u) = output(&HALVES, 4, 1, 1);
        u.op = t.op(whole.0, whole.1);
        u.ops[1] = t.op(part.0, part.1);
        u.ops[0] = u.ops[1];
        check_format(&t.0, &u)
    };
    let delta: (&str, &[u64]) = ("coral/gated-delta", &[16, 32, 128, 128, 1, 1_000_000]);
    for copy in [
        "coral/slice",
        "coral/concat",
        "coral/conv-shift",
        "coral/lookup",
        "coral/lookup-rows",
    ] {
        assert!(same((copy, &[4, 2]), (copy, &[2, 2])), "{copy}");
        assert!(!same((copy, &[4, 2]), ("coral/add", &[4, 2, 0])), "{copy}");
        assert!(!same(("coral/add", &[4, 2, 0]), (copy, &[4, 2])), "{copy}");
    }
    assert!(same(
        delta,
        ("coral/gated-delta", &[8, 16, 128, 128, 1, 1_000_000])
    ));
    assert!(same(delta, ("coral/add", &[4, 2, 1])) && !same(delta, ("coral/add", &[4, 2, 0])));
    assert!(!same(delta, ("coral/slice", &[1, 4, 0, 2])));
    // An operator that says nothing, and one whose words end before the format.
    assert!(!same(
        ("coral/scale", &[4, 2, 1, 0]),
        ("coral/scale", &[4, 2, 1, 0])
    ));
    assert!(!same(
        ("coral/gated-sigmoid", &[4, 1]),
        ("coral/gated-sigmoid", &[2, 1])
    ));
}

/// **A repeated run is split by the number of repetitions**, its last word, and each part reads the
/// whole input. Refused are a part that has all the repetitions, one that repeats another run, and
/// one whose first word was cut.
#[test]
fn a_repeated_run_is_split_by_its_last_word() {
    let split = |parts: [[u64; 4]; 2]| {
        let mut t = Table(Vec::new());
        let op = t.op("coral/repeat-slice", &[8, 0, 8, 6]);
        let ops = parts
            .iter()
            .map(|words| t.op("coral/repeat-slice", words))
            .collect();
        let combine = t.op("coral/concat", &[1, 24, 24]);
        let out = t.slices(&[(0, 1), (1, 2)], 2, 1, 24);
        let part_use = PartUseData {
            op,
            axis: AxisData::Output,
            extent: 2,
            parts: runs(&[(0, 1), (1, 2)]),
            ops,
            combine,
            in_axes: vec![None],
            in_slices: vec![None],
            out_slices: Some(out),
        };
        check(&t, &part_use)
    };
    assert_eq!(split([[8, 0, 8, 3]; 2]), Ok(()));
    let wrong = Err("partition: a part's op is not the split op at the part's size");
    assert_eq!(split([[8, 0, 8, 3], [8, 0, 8, 6]]), wrong);
    assert_eq!(split([[8, 0, 8, 3], [8, 1, 7, 3]]), wrong);
    assert_eq!(split([[4, 0, 8, 6]; 2]), wrong);
}

/// **An attention is split by the rows of its queries**: each part has its run of them over all
/// keys, and only the queries are cut. Refused are a part over its own keys only, one with too many
/// rows, one with another format, keys that are cut too, and an attention with a mask.
#[test]
fn an_attention_is_split_by_its_queries_rows() {
    let split = |mask: u64, part: [u64; 6], keys: bool| {
        let mut t = Table(Vec::new());
        let op = t.op("coral/attention", &[8, 2, 2, 3, mask, 0, 0, 0]);
        let ops = (0..2)
            .map(|_| t.op("coral/attention-rows", &part))
            .collect();
        let combine = t.op("coral/concat", &[1, 24, 24]);
        let own = t.slices(&[(0, 1), (1, 2)], 2, 1, 24);
        let cut = keys.then(|| own.clone());
        let part_use = PartUseData {
            op,
            axis: AxisData::Output,
            extent: 2,
            parts: runs(&[(0, 1), (1, 2)]),
            ops,
            combine,
            in_axes: vec![Some(AxisData::Output), None, None],
            in_slices: vec![Some(own.clone()), cut, None],
            out_slices: Some(own),
        };
        check(&t, &part_use)
    };
    let right = [4, 8, 2, 2, 3, 0];
    assert_eq!(split(0, right, false), Ok(()));
    let wrong = Err("partition: a part's op is not the split op at the part's size");
    assert_eq!(split(0, [4, 4, 2, 2, 3, 0], false), wrong);
    assert_eq!(split(0, [8, 8, 2, 2, 3, 0], false), wrong);
    let format = Err("partition: a part or the sum has another number format than the op");
    assert_eq!(split(0, [4, 8, 2, 2, 3, 1], false), format);
    assert_eq!(
        split(0, right, true),
        Err("partition: the wrong inputs are read sliced")
    );
    assert_eq!(
        split(1, right, false),
        Err("partition: no split of this op along this axis is proved")
    );
}

/// **An attention of no places has no such split.** The whole has a value there and no part has
/// one, so the law would be false.
#[test]
fn an_attention_of_no_place_is_not_split() {
    let mut t = Table(Vec::new());
    let op = t.op("coral/attention", &[0, 2, 2, 3, 0, 0, 0, 0]);
    let ops = (0..2)
        .map(|_| t.op("coral/attention-rows", &[0, 0, 2, 2, 3, 0]))
        .collect();
    let combine = t.op("coral/concat", &[1, 0, 0]);
    let own = t.slices(&[(0, 1), (1, 2)], 2, 1, 0);
    let part_use = PartUseData {
        op,
        axis: AxisData::Output,
        extent: 2,
        parts: runs(&[(0, 1), (1, 2)]),
        ops,
        combine,
        in_axes: vec![Some(AxisData::Output), None, None],
        in_slices: vec![Some(own.clone()), None, None],
        out_slices: Some(own),
    };
    assert_eq!(
        check(&t, &part_use),
        Err("partition: the extent does not divide the split dimension")
    );
}

/// A look-up of `places` rows in a table of `extent * n` rows of `width`, split by the table's
/// rows: a part gives zeros for an index whose row another part has.
fn looked_up(
    parts: &[(u64, u64)],
    extent: u64,
    n: u64,
    places: u64,
    width: u64,
) -> (Table, PartUseData) {
    let mut t = Table(Vec::new());
    let op = t.op("coral/lookup", &[places, extent * n, width]);
    let ops = parts
        .iter()
        .map(|&(lo, hi)| t.op("coral/lookup-rows", &[places, (hi - lo) * n, width, lo * n]))
        .collect();
    let combine = t.op("coral/add", &[places * width, parts.len() as u64, 0]);
    let table = t.slices(parts, extent, 1, n * width);
    let row = PartUseData {
        op,
        axis: AxisData::Reduction,
        extent,
        parts: runs(parts),
        ops,
        combine,
        in_axes: vec![None, Some(AxisData::Output)],
        in_slices: vec![None, Some(table)],
        out_slices: None,
    };
    (t, row)
}

/// **A look-up is split by the rows of its table, and its parts are added**: Gemma's embedding
/// table on two GPUs, uneven parts, several places, and a table that is not split.
#[test]
fn a_look_up_is_split_by_its_tables_rows() {
    let gemma = looked_up(&[(0, 1), (1, 2)], 2, 131_104, 1, 5376);
    let words = |o: u64| {
        gemma
            .0
             .0
            .get(o as usize)
            .map(|r| r.attributes.clone())
            .unwrap_or_default()
    };
    assert_eq!(
        gemma.1.ops.iter().map(|o| words(*o)).collect::<Vec<_>>(),
        [[1, 131_104, 5376, 0], [1, 131_104, 5376, 131_104]]
    );
    // The output head's product cuts the same table by its outputs, so both read the same part.
    let cut = |s: &OpListData| s.ops.iter().map(|o| words(*o)).collect::<Vec<_>>();
    let half = 131_104 * 5376;
    let table = gemma.1.in_slices.get(1).and_then(Option::as_ref).map(cut);
    assert_eq!(
        table,
        Some(vec![
            vec![1, 2 * half, 0, half],
            vec![1, 2 * half, half, half]
        ])
    );
    for (which, (t, row)) in [
        gemma,
        looked_up(&[(0, 1), (1, 4)], 4, 3, 2, 5),
        looked_up(&[(0, 1), (1, 2), (2, 3)], 3, 7, 1, 2),
        looked_up(&[(0, 2)], 2, 3, 1, 4),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(check(&t, &row), Ok(()), "split {which}");
    }
    // A sum in f32 is accepted too: a copy is exact in both formats.
    let (mut t, mut row) = looked_up(&[(0, 1), (1, 2)], 2, 3, 1, 4);
    row.combine = t.op("coral/add", &[4, 2, 1]);
    assert_eq!(check(&t, &row), Ok(()));
}

/// Each fault in such a split is refused for its own reason.
#[test]
fn refuses_wrong_look_ups() {
    type Fault = fn(&mut Table, &mut PartUseData);
    let faults: [(&str, Fault, &str); 14] = [
        (
            "both parts begin at row 0",
            |t, u| u.ops = vec![u.ops[0], t.op("coral/lookup-rows", &[1, 3, 4, 0])],
            "part's op",
        ),
        (
            "a part begins one row late",
            |t, u| u.ops[1] = t.op("coral/lookup-rows", &[1, 3, 4, 4]),
            "part's op",
        ),
        (
            "a part has one row less",
            |t, u| u.ops[1] = t.op("coral/lookup-rows", &[1, 2, 4, 3]),
            "part's op",
        ),
        ("the parts exchanged", |_, u| u.ops.reverse(), "part's op"),
        (
            "a part is the whole look-up",
            |_, u| u.ops[1] = u.op,
            "part's op",
        ),
        (
            "a part looks up two rows",
            |t, u| u.ops[1] = t.op("coral/lookup-rows", &[2, 3, 4, 3]),
            "part's op",
        ),
        (
            "rows of another width",
            |t, u| u.ops[1] = t.op("coral/lookup-rows", &[1, 3, 5, 3]),
            "part's op",
        ),
        (
            "the table's slices exchanged",
            |_, u| u.in_slices[1].iter_mut().for_each(|s| s.ops.reverse()),
            "slices are not",
        ),
        (
            "the table read whole",
            |_, u| u.in_slices[1] = None,
            "wrong inputs",
        ),
        (
            "the numbers cut too",
            |_, u| u.in_slices[0] = u.in_slices[1].clone(),
            "wrong inputs",
        ),
        (
            "joined and not added",
            |t, u| u.combine = t.op("coral/concat", &[1, 4, 4]),
            "not the sum",
        ),
        (
            "a sum of three",
            |t, u| u.combine = t.op("coral/add", &[4, 3, 0]),
            "not the sum",
        ),
        (
            "slices of the result",
            |_, u| u.out_slices = u.in_slices[1].clone(),
            "slices of its result",
        ),
        (
            "a sum in no known format",
            |t, u| u.combine = t.op("coral/add", &[4, 2, 7]),
            "number format",
        ),
    ];
    for (name, fault, why) in faults {
        let (mut t, mut row) = looked_up(&[(0, 1), (1, 2)], 2, 3, 1, 4);
        assert_eq!(check(&t, &row), Ok(()));
        fault(&mut t, &mut row);
        let said = check(&t, &row).expect_err(name);
        assert!(said.contains(why), "{name}: {said}");
    }
    // A gap between the parts, and a table whose rows are not a whole number per unit.
    let (t, row) = looked_up(&[(0, 1), (2, 3)], 3, 2, 1, 4);
    assert_eq!(
        check(&t, &row),
        Err("partition: a part starts after the part ahead of it ends")
    );
    let (mut t, mut row) = looked_up(&[(0, 1), (1, 2)], 2, 3, 1, 4);
    row.op = t.op("coral/lookup", &[1, 7, 4]);
    assert_eq!(
        check(&t, &row),
        Err("partition: the extent does not divide the split dimension")
    );
    // No split of a look-up is known along another axis.
    let (t, mut row) = looked_up(&[(0, 1), (1, 2)], 2, 3, 1, 4);
    row.axis = AxisData::Output;
    assert_eq!(
        check(&t, &row),
        Err("partition: no split of this op along this axis is proved")
    );
}

/// **The start names each operator that the laws bring in and that accepts the exact result alone,
/// and says "exactly"**: a line that says nobody knows its error would be wrong. The other one that
/// they bring in, the attention over rows of queries, rounds, and has no line.
#[test]
fn an_exact_operator_of_a_split_is_said_to_be_exact() {
    let said = |id: &str| {
        operator_descriptions()
            .iter()
            .find(|(of, _)| *of == id)
            .map(|(_, said)| *said)
    };
    for id in [Slice::id_exec(), Concat::id_exec(), LookupRows::id_exec()] {
        assert!(
            said(id).is_some_and(|s| s.ends_with(", exactly")),
            "{id}: {:?}",
            said(id)
        );
    }
    assert_eq!(said(AttendRows::id_exec()), None);
}

/// An attention of `extent * share` query heads of 4 over ONE key head, split by its query heads:
/// the keys, the values and the marks are read whole.
fn over_one_key(
    divisor: Option<u64>,
    parts: &[(u64, u64)],
    extent: u64,
    share: u64,
    marks: u64,
) -> (Table, PartUseData) {
    let (mut t, mut u) = attention_of(divisor, parts, extent, (1, share), marks);
    let mut words = |units: u64| {
        let mut w = vec![2, units * share, 1, 4, 1, 0, marks, 0];
        w.extend(divisor);
        let id = if divisor.is_some() {
            "coral/attention-scaled"
        } else {
            "coral/attention"
        };
        t.op(id, &w)
    };
    u.op = words(extent);
    u.ops = parts.iter().map(|&(lo, hi)| words(hi - lo)).collect();
    for i in 1..3 {
        u.in_slices[i] = None;
        u.in_axes[i] = None;
    }
    (t, u)
}

/// Any runs of the query heads: equal ones, unequal ones, single heads, with marks and with another
/// divisor.
#[test]
fn an_attention_over_one_key_head_is_split_by_its_query_heads() {
    let uneven = [(0, 1), (1, 4), (4, 5)];
    let eighths: Vec<_> = (0..8).map(|k| (k, k + 1)).collect();
    for (parts, extent) in [(&HALVES[..], 4), (&uneven[..], 5), (&eighths[..], 8)] {
        for share in [1, 2, 3] {
            for marks in [0, 1] {
                for divisor in [None, Some(168)] {
                    let (t, u) = over_one_key(divisor, parts, extent, share, marks);
                    assert_eq!(
                        check(&t, &u),
                        Ok(()),
                        "{parts:?} {share} {marks} {divisor:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn refuses_wrong_attentions_over_one_key_head() {
    let split = || over_one_key(None, &HALVES, 4, 2, 0);
    let wrong_op = Err("partition: a part's op is not the split op at the part's size");
    let wrong_shape = Err("partition: the wrong inputs are read sliced");
    let uneven = Err("partition: the extent does not divide the split dimension");
    // Each run of the queries begins one head later.
    let (mut t, mut u) = split();
    let later =
        [(0u64, 4u64), (4, 4)].map(|(lo, n)| t.op("coral/slice", &[2, 32, (lo + 1) * 4, n * 4]));
    u.in_slices[0] = Some(OpListData {
        ops: later.to_vec(),
    });
    assert_eq!(
        check(&t, &u),
        Err("partition: an input's slices are not the parts' runs")
    );
    // The runs of the queries exchanged.
    let (mut t, mut u) = split();
    u.in_slices[0] = Some(t.slices(&[(2, 4), (0, 2)], 4, 2, 8));
    assert_eq!(
        check(&t, &u),
        Err("partition: an input's slices are not the parts' runs")
    );
    // A part of one head more than its run, with two key heads, or with another mask.
    for words in [
        [2, 5, 1, 4, 1, 0, 0, 0],
        [2, 4, 2, 4, 1, 0, 0, 0],
        [2, 4, 1, 4, 0, 0, 0, 0],
    ] {
        let (mut t, mut u) = split();
        u.ops[1] = t.op("coral/attention", &words);
        assert_eq!(check(&t, &u), wrong_op, "{words:?}");
    }
    // The queries read whole; the keys, the values or the marks cut.
    let (t, mut u) = split();
    u.in_slices[0] = None;
    assert_eq!(check(&t, &u), wrong_shape);
    for i in 1..4 {
        let (mut t, mut u) = over_one_key(None, &HALVES, 4, 2, 1);
        u.in_slices[i] = Some(t.slices(&HALVES, 4, 2, 1));
        assert_eq!(check(&t, &u), wrong_shape, "input {i}");
    }
    // A whole over two key heads is for the cut by key heads, which has no four parts of them.
    let (mut t, mut u) = split();
    u.op = t.op("coral/attention", &[2, 8, 2, 4, 1, 0, 0, 0]);
    assert_eq!(check(&t, &u), uneven);
    // Six query heads in four units.
    let (mut t, mut u) = split();
    u.op = t.op("coral/attention", &[2, 6, 1, 4, 1, 0, 0, 0]);
    assert_eq!(check(&t, &u), uneven);
    // A part in another number format.
    let (mut t, mut u) = split();
    u.ops[1] = t.op("coral/attention", &[2, 4, 1, 4, 1, 0, 0, 1]);
    assert_eq!(
        check(&t, &u),
        Err("partition: a part or the sum has another number format than the op")
    );
    // The results joined in runs of other lengths, and a split that adds them up.
    let (mut t, mut u) = split();
    u.combine = t.op("coral/concat", &[2, 12, 20]);
    assert_eq!(
        check(&t, &u),
        Err("partition: an output split's combine is not the parts joined in order")
    );
    let (t, mut u) = split();
    u.axis = AxisData::Reduction;
    assert_eq!(
        check(&t, &u),
        Err("partition: no split of this op along this axis is proved")
    );
}
