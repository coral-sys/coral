//! Qwen3.6 on two GPUs, as data for the plan builder: how each of its operators is halved. Both
//! kinds of layer are split by heads: a GPU has 8 of the 16 heads of an attention layer with their
//! key head, and 8 of the 16 key heads of a recurrent layer with their 16 value heads. The
//! recurrent layer's row `[q | k | v]` is one value of the graph, so a GPU has a run of each of the
//! three, in the row, in the convolution's kept inputs and in the weights. Every expert is halved
//! by its inner width. The first GPU chooses the experts.
use crate::graph::own_ops as own;
use coral_plan_schema::halves::{DeviceOpSplit, RowSections};
use coral_plan_schema::token_step::ops;

/// The token's row as the memory's step and its read take it: q and k of every key head, v of every
/// value head. The operators' words 0 to 3 are the key heads, the value heads, the elements of a
/// key and those of a value.
const QKV: Option<RowSections> = Some(RowSections {
    inputs: &[1],
    width_words: &[&[0, 2], &[0, 2], &[1, 3]],
    more_word: None,
});

/// The operators beside the products, the choice of experts and the sampler.
pub const HALVES: [DeviceOpSplit; 17] = [
    DeviceOpSplit::unsplit(ops::LOOKUP),
    DeviceOpSplit::unsplit(ops::REPEAT_SLICE),
    DeviceOpSplit::unsplit(ops::ADD),
    DeviceOpSplit::unsplit(own::EXPERT_SUM),
    DeviceOpSplit::first(own::EXPERT_WEIGHTS),
    DeviceOpSplit::dense(own::RMS_NORM_PLUS_ONE, &[0], &[0]),
    DeviceOpSplit::dense(ops::RMS_NORM, &[0], &[0]),
    DeviceOpSplit::dense(own::GATED_SILU, &[0, 1], &[0]),
    DeviceOpSplit::dense(own::GATED_SIGMOID, &[0, 1], &[0]),
    DeviceOpSplit::dense(own::SLICE, &[0], &[0]),
    DeviceOpSplit::dense(own::CONCAT, &[0, 1], &[0]),
    DeviceOpSplit::dense(ops::ROTATE, &[0], &[1]),
    DeviceOpSplit::dense(ops::ATTENTION, &[0, 1, 2], &[1, 2]),
    DeviceOpSplit::sections(own::CONV_SHIFT, &[0, 1], &[0], None),
    DeviceOpSplit::sections(own::CONV_STEP, &[0, 1, 2], &[0], None),
    DeviceOpSplit::sections(own::GATED_DELTA, &[0, 1, 2, 3, 4, 5], &[0, 1], QKV),
    DeviceOpSplit::sections(own::GATED_DELTA_READ, &[0, 1], &[0, 1], QKV),
];
