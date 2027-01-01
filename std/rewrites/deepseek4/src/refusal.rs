//! Why the law refuses a row of the partition table.
use coral_rewrite_dense::partition::law::PartitionRefusal;
use coral_rewrite_dense::partition::section_law::SectionRefusal;
use vstd::prelude::*;

verus! {

/// Why a partition is not a split that this law takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum V4Refusal {
    /// What any split needs is missing.
    Partition(PartitionRefusal),
    /// What a split of each half of a row needs is missing.
    Sections(SectionRefusal),
    /// A part begins or ends inside a group of rows that must stay together.
    Together,
}

impl V4Refusal {
    /// The phrase a refusal reports.
    pub fn cause(self) -> &'static str {
        match self {
            V4Refusal::Partition(e) => e.cause(),
            V4Refusal::Sections(e) => e.cause(),
            V4Refusal::Together => "partition-deepseek4: a part begins or ends among numbers that share a scale",
        }
    }
}

} // verus!
