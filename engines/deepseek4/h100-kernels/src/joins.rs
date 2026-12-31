//! The joins of the four H100s, each at the steps that have it: the sum of the parts of a row, the
//! words of the shards, the experts and the entries that were chosen, and the draft token of a pass
//! in every step; and of a value that the GPUs have by rows, the sum on the owner of each row and
//! the rows of all.
use coral_kernel_h100::catalog::by_vocab::{joins_of_four as of, NamedEntries};
use coral_kernel_h100::places::{rows, EntrySteps, TWO_GPU, TWO_GPU_DECODE, TWO_GPU_MIXED};
use coral_plan_schema::kernel::{PartPatternWire, BatchBucketWire};

use crate::GPUS;

/// A step of `steps` rows whose value the GPUs have by rows, each its part.
const fn by_rows_of(steps: u64) -> EntrySteps {
    EntrySteps::of(rows(steps, steps), PartPatternWire::ByRows { count: GPUS })
}
/// The steps whose value goes by owners: one for each size that the two contracts are written for,
/// in their order.
const BY_OWNERS: [EntrySteps; 4] = [
    by_rows_of(512),
    by_rows_of(1_024),
    by_rows_of(2_048),
    by_rows_of(4_096),
];

/// The contracts, for an application with the step sizes `sizes`.
#[must_use]
pub fn by_contract(sizes: &[BatchBucketWire]) -> NamedEntries {
    let owners = BY_OWNERS.map(|steps| steps.among(sizes));
    vec![
        ("sum_join", of::sum_join::entries(TWO_GPU.among(sizes))),
        (
            "head_join",
            of::head_join::entries([TWO_GPU_MIXED.among(sizes), TWO_GPU_DECODE.among(sizes)]),
        ),
        (
            "expert_ids_join",
            of::expert_ids_join::entries(TWO_GPU.among(sizes)),
        ),
        (
            "draft_token_join",
            of::draft_token_join::entries(TWO_GPU.among(sizes)),
        ),
        (
            "choice_of_parts_join",
            of::choice_of_parts_join::entries(TWO_GPU.among(sizes)),
        ),
        ("sum_to_owner_join", of::sum_to_owner_join::entries(owners)),
        ("gather_rows_join", of::gather_rows_join::entries(owners)),
    ]
}
