//! Llama 3.1 on two GPUs, as data for the plan builder ([`DeviceOpSplit`]): how each of its
//! operators is halved. The products halve q, k, v, gate, up and the head by output; rotation and
//! attention are halved by heads and the gated activation by columns, so that a halved value flows
//! from producer to consumer without being joined; o and down take that half as input, and their
//! two results are summed.
use super::drafter::CONCAT;
use super::ops;
use coral_plan_schema::halves::DeviceOpSplit;

/// Llama's operators other than the matrix product and the sampler.
pub const HALVES: [DeviceOpSplit; 8] = [
    DeviceOpSplit::unsplit(ops::LOOKUP),
    DeviceOpSplit::unsplit(ops::REPEAT_SLICE),
    DeviceOpSplit::unsplit(ops::RMS_NORM),
    DeviceOpSplit::unsplit(ops::ADD),
    // Of the drafter alone: a row that a product reads whole on each card.
    DeviceOpSplit::unsplit(CONCAT),
    DeviceOpSplit::dense(ops::ROTATE, &[0], &[1]),
    DeviceOpSplit::dense(ops::ATTENTION, &[0, 1, 2], &[1, 2]),
    DeviceOpSplit::dense(ops::GATED_SILU, &[0, 1], &[0]),
];
