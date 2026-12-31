//! The law for splits by sections, on Qwen3.6's recurrent row `[q | k | v]`: 2,048, 2,048 and 4,096
//! channels, and a convolution over three earlier inputs. It accepts correct splits and refuses
//! each kind of mistake for its reason.
use coral_rewrite_dense::partition::section_law::{SectionPartition, SectionRefusal};
use coral_rewrite_dense::partition::small_ops::SplitAxis;
use coral_rewrite_dense::partition::section_rows::check_section_slices;
use coral_op_dense::copy::{Concat, Slice};
use coral_op_dense::linear::Matmul;
use coral_op_dense::recurrent::conv::{ConvShift, ConvStep};
use coral_op_dense::recurrent::delta::{GatedDelta, GatedDeltaRead};
use coral_op_dense::sections::{SectionConcat, SectionSlice};
use coral_graph_ir::data::{AxisData, IntervalsData, OpListData, PartUseData, RegisteredSpec};
use coral_graph_ir::operators;
use coral_graph_ir::plugin::op::OpSpec;

#[path = "sections/heads.rs"]
mod heads;
#[path = "sections/product.rs"]
mod product;

operators! {
    type Ops = [SectionSlice, SectionConcat, ConvShift, ConvStep, Matmul, Slice, Concat, GatedDelta, GatedDeltaRead];
    struct Held;
}
type Law = SectionPartition<Held>;

const SECTIONS: [u64; 3] = [2048, 2048, 4096];
const CHANNELS: u64 = 8192;
const TAPS: u64 = 3;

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

    /// The slices of `rows` rows whose sections have `widths` elements, for the parts of an axis of
    /// `extent` units.
    fn slices(
        &mut self,
        parts: &[(u64, u64)],
        extent: u64,
        rows: u64,
        widths: &[u64],
    ) -> OpListData {
        let cut = |&(lo, hi): &(u64, u64)| {
            let mut w = vec![rows, widths.iter().sum()];
            w.extend(
                widths
                    .iter()
                    .flat_map(|n| [*n, lo * n / extent, (hi - lo) * n / extent]),
            );
            assert!(SectionSlice::check(&w).is_some(), "{w:?}");
            w
        };
        OpListData {
            ops: parts
                .iter()
                .map(|p| self.op("coral/section-slice", &cut(p)))
                .collect(),
        }
    }

    /// The op that joins those parts.
    fn join(&mut self, parts: &[(u64, u64)], extent: u64, rows: u64, widths: &[u64]) -> u64 {
        let mut w = vec![rows, widths.iter().sum(), parts.len() as u64];
        for n in widths {
            w.push(*n);
            w.extend(parts.iter().map(|(lo, hi)| (hi - lo) * n / extent));
        }
        assert!(SectionConcat::check(&w).is_some(), "{w:?}");
        self.op("coral/section-concat", &w)
    }
}

/// The split of the convolution over two or more parts, or with `shift` that of the step that
/// updates its state.
fn split(shift: bool, parts: &[(u64, u64)], extent: u64) -> (Table, PartUseData) {
    split_of(shift, parts, extent, &SECTIONS)
}

/// The same with the channels in other sections.
fn split_of(
    shift: bool,
    parts: &[(u64, u64)],
    extent: u64,
    sections: &[u64],
) -> (Table, PartUseData) {
    let mut t = Table(Vec::new());
    let words = |channels: u64| {
        if shift {
            vec![channels, TAPS]
        } else {
            vec![channels, TAPS, 0]
        }
    };
    let id = if shift {
        "coral/conv-shift"
    } else {
        "coral/conv-step"
    };
    let channels: u64 = sections.iter().sum();
    let op = t.op(id, &words(channels));
    let ops = parts
        .iter()
        .map(|(lo, hi)| t.op(id, &words((hi - lo) * channels / extent)))
        .collect();
    let state = t.slices(parts, extent, TAPS, sections);
    let step = t.slices(parts, extent, 1, sections);
    let mut in_slices = vec![
        Some(OpListData {
            ops: state.ops.clone(),
        }),
        Some(OpListData {
            ops: step.ops.clone(),
        }),
    ];
    if !shift {
        let rows: Vec<u64> = sections.iter().map(|n| n * (TAPS + 1)).collect();
        in_slices.push(Some(t.slices(parts, extent, 1, &rows)));
    }
    let part_use = PartUseData {
        op,
        axis: AxisData::Output,
        extent,
        parts: parts
            .iter()
            .map(|&p| IntervalsData { ranges: vec![p] })
            .collect(),
        ops,
        combine: t.join(parts, extent, if shift { TAPS } else { 1 }, sections),
        in_axes: in_slices.iter().map(|_| Some(AxisData::Output)).collect(),
        in_slices,
        out_slices: Some(if shift { state } else { step }),
    };
    (t, part_use)
}

fn check(t: &Table, u: &PartUseData) -> Result<(), SectionRefusal> {
    Law::check_partition_use::<Ops>(&t.0, &[], u)
}

const HALVES: [(u64, u64); 2] = [(0, 1), (1, 2)];

/// **The real case**: the row of a Qwen3.6 layer over two GPUs, with the axis counted in halves and
/// in the 16 key heads; and an uneven split over three.
#[test]
fn takes_the_halves_of_every_section() {
    for shift in [true, false] {
        for (parts, extent) in [
            (&HALVES[..], 2),
            (&[(0, 8), (8, 16)][..], 16),
            (&[(0, 4), (4, 12), (12, 16)][..], 16),
        ] {
            let (t, u) = split(shift, parts, extent);
            assert_eq!(check(&t, &u), Ok(()), "shift {shift}, extent {extent}");
        }
    }
}

/// Changes each slice in `list` to the plain half of its row: all of q and k for the first part,
/// all of v for the second.
fn plain(t: &mut Table, list: &OpListData) {
    for (k, op) in list.ops.iter().enumerate() {
        let (rows, width) = (
            t.0[*op as usize].attributes[0],
            t.0[*op as usize].attributes[1],
        );
        let words = vec![rows, width, width, k as u64 * width / 2, width / 2];
        assert!(SectionSlice::check(&words).is_some());
        t.0[*op as usize].attributes = words;
    }
}

/// **The `gated-delta` step refuses the plain half.** Its words fix the sections of the row that it
/// reads: for each key head, 128 numbers of q, 128 of k and the 256 of its two value heads. So all
/// of q and k on one GPU and all of v on the other is no split of it, though each of the two slices
/// is valid by itself.
#[test]
fn the_memory_row_is_not_cut_in_plain_halves() {
    let (key_heads, value_heads, key, value) = (16, 32, 128, 128);
    let delta = [key_heads, value_heads, key, value, 1, 1_000_000];
    assert!(GatedDelta::check(&delta).is_some());
    let units = [key, key, value_heads / key_heads * value];
    for (parts, extent) in [(&[(0, 8), (8, 16)][..], 16), (&HALVES[..], 2)] {
        let ws = units.map(|w| w * key_heads / extent);
        let runs: Vec<IntervalsData> = parts
            .iter()
            .map(|&p| IntervalsData { ranges: vec![p] })
            .collect();
        let mut t = Table(Vec::new());
        let list = t.slices(parts, extent, 1, &SECTIONS);
        let takes = |t: &Table| {
            check_section_slices(
                &SplitAxis {
                    ops: &t.0,
                    parts: &runs,
                    extent,
                },
                &list.ops,
                1,
                &ws,
            )
        };
        assert!(takes(&t), "a run of each section");
        plain(&mut t, &list);
        assert!(!takes(&t), "all of q and k on one GPU");
    }
}

/// The right sections with other bounds are refused: a GPU's slice is off by one key head.
#[test]
fn the_memory_row_is_not_cut_at_other_heads() {
    let runs: Vec<IntervalsData> = [(0, 8), (8, 16)]
        .map(|p| IntervalsData { ranges: vec![p] })
        .into();
    for (parts, taken) in [
        ([(0, 8), (8, 16)], true),
        ([(1, 9), (8, 16)], false),
        ([(0, 8), (7, 15)], false),
    ] {
        let mut t = Table(Vec::new());
        let list = t.slices(&parts, 16, 1, &SECTIONS);
        let x = SplitAxis {
            ops: &t.0,
            parts: &runs,
            extent: 16,
        };
        assert_eq!(
            check_section_slices(&x, &list.ops, 1, &[128, 128, 256]),
            taken,
            "{parts:?}"
        );
    }
}

/// A unit of the axis may have a single number of a section.
#[test]
fn takes_one_number_a_unit() {
    for shift in [true, false] {
        let (t, u) = split_of(shift, &[(0, 1), (1, 4), (4, 16)], 16, &[16, 32, 16]);
        assert_eq!(check(&t, &u), Ok(()));
    }
}

/// For a convolution, which works channel by channel, the plain half is a split too. It is accepted
/// if all slices and the join use it.
#[test]
fn takes_plain_halves_of_the_channels() {
    for shift in [true, false] {
        let (t, u) = split_of(shift, &HALVES, 2, &[CHANNELS]);
        assert_eq!(check(&t, &u), Ok(()));
    }
}

/// **Plain halves are refused where the parts are joined by sections.** Only one list of slices is
/// changed, so nothing else can cause the refusal.
#[test]
fn refuses_one_list_in_plain_halves() {
    for shift in [true, false] {
        let fresh = |change: &dyn Fn(&mut Table, &mut PartUseData)| {
            let (mut t, mut u) = split(shift, &HALVES, 2);
            change(&mut t, &mut u);
            check(&t, &u)
        };
        for i in 0..if shift { 2 } else { 3 } {
            let refusal = fresh(&|t, u| {
                let list = u.in_slices[i].as_ref().expect("read sliced");
                let words: Vec<Vec<u64>> = list
                    .ops
                    .iter()
                    .map(|o| t.0[*o as usize].attributes.clone())
                    .collect();
                let own = OpListData {
                    ops: words
                        .iter()
                        .map(|w| t.op("coral/section-slice", w))
                        .collect(),
                };
                plain(t, &own);
                u.in_slices[i] = Some(own);
            });
            assert_eq!(refusal, Err(SectionRefusal::InputSlices), "input {i}");
        }
        let refusal = fresh(&|t, u| {
            let own = t.slices(&HALVES, 2, if shift { TAPS } else { 1 }, &SECTIONS);
            plain(t, &own);
            u.out_slices = Some(own);
        });
        assert_eq!(refusal, Err(SectionRefusal::OutputSlices));
    }
}

/// A correct split, changed by `change`, is refused for `why`.
fn refused(shift: bool, why: SectionRefusal, change: impl Fn(&mut Table, &mut PartUseData)) {
    let (mut t, mut u) = split(shift, &HALVES, 2);
    change(&mut t, &mut u);
    assert_eq!(check(&t, &u), Err(why));
}

#[test]
fn refuses_each_other_mistake() {
    // A part in another number format.
    refused(false, SectionRefusal::PartOp, |t, u| {
        t.0[u.ops[1] as usize].attributes[2] = 1
    });
    for shift in [true, false] {
        refused(shift, SectionRefusal::UnknownSplit, |_, u| {
            u.axis = AxisData::Reduction
        });
        refused(shift, SectionRefusal::PartOp, |_, u| u.ops[1] = u.op);
        refused(shift, SectionRefusal::PartOp, |t, u| {
            t.0[u.ops[1] as usize].attributes[1] = TAPS + 1
        });
        refused(shift, SectionRefusal::UnknownSplit, |t, u| {
            t.0[u.op as usize].attributes[1] = 0
        });
        refused(shift, SectionRefusal::InputShape, |_, u| {
            u.in_slices[1] = None
        });
        refused(shift, SectionRefusal::InputShape, |_, u| {
            u.in_slices.truncate(1)
        });
        refused(shift, SectionRefusal::OutputSlices, |_, u| {
            u.out_slices = None
        });
        // The parts in the other order.
        refused(shift, SectionRefusal::InputSlices, |_, u| {
            u.in_slices
                .iter_mut()
                .flatten()
                .for_each(|l| l.ops.reverse())
        });
        // One part after the other, as `concat` puts them.
        refused(shift, SectionRefusal::Join, |t, u| {
            u.combine = t.op("coral/concat", &[1, CHANNELS / 2, CHANNELS / 2]);
        });
        // A row of q and k alone.
        refused(shift, SectionRefusal::Sections, |t, u| {
            u.combine = t.join(&HALVES, 2, 1, &SECTIONS[..2]);
        });
    }
}
