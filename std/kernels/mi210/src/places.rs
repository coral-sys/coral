//! **What the lists of `catalog/` say with where a contract is served**: a class of rows, the parts
//! of an operation, and the rules by which a family says which of several kernels runs at a step
//! ([`coral_plan_schema::family`]). The classes themselves stand in each list.
use coral_plan_schema::contract_entry::{AxisWire, PartPatternWire, BatchBucketWire};

/// A row bucket `(rows, steps)`: the most requests in a batch and the most steps (token rows) over
/// all of them.
pub(crate) const fn bucket(rows: u64, steps: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: rows,
        tokens: steps,
    }
}

/// The whole operation.
pub(crate) const WHOLE: PartPatternWire = PartPatternWire::Whole;
/// Each of two ranks computes the whole operation for itself.
pub(crate) const COPY: PartPatternWire = PartPatternWire::Copy { count: 2 };
/// Each of two ranks computes half of the outputs.
pub(crate) const HALF_OUT: PartPatternWire = PartPatternWire::Split {
    axis: AxisWire::Output,
    count: 2,
};
/// Each of two ranks sums over half of the inputs; an all-reduce joins them.
pub(crate) const HALF_SUM: PartPatternWire = PartPatternWire::Split {
    axis: AxisWire::Reduction,
    count: 2,
};
