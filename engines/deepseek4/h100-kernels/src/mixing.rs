//! The mixing of the copies where it is one value on the four H100s. In a step of few rows each GPU
//! computes it whole from its own copies, all in one unit, and so the embedded token and its first
//! copies in every step. In a large one each GPU computes its own quarter of the rows: the same
//! contracts as on one GPU, at a quarter of the step's rows, each with the build that the step's
//! rows have (`mixing_of_four` of the card's crate).
use coral_kernel_h100::catalog::by_vocab::{mixing_of_four as of, NamedEntries};
use coral_kernel_h100::places::{rows, EntrySteps};
use coral_plan_schema::kernel::{PartPatternWire, BatchBucketWire};

use crate::GPUS;

/// The fewest rows of a step whose mixing the GPUs share by rows: at 192 rows the two halves of the
/// sum cost more than they save (measured on H100s).
pub const SHARED_FROM: u64 = 512;

/// Steps of `from` to `to` rows in which every GPU makes the one value.
const fn alike(from: u64, to: u64) -> EntrySteps {
    EntrySteps::of(rows(from, to), PartPatternWire::Alike { count: GPUS })
}
/// A quarter of the steps of `from` to `to` rows.
const fn quarter(from: u64, to: u64) -> EntrySteps {
    EntrySteps::of(
        rows(from / GPUS, to / GPUS),
        PartPatternWire::ByRows { count: GPUS },
    )
}

const EVERY: EntrySteps = alike(1, u64::MAX);
/// The steps below [`SHARED_FROM`]: those below 16 rows, where vLLM changes from the one build to
/// the other, of 32, and those above, which go by parts.
const SMALL: EntrySteps = alike(1, SHARED_FROM - 1);
const FEW: EntrySteps = alike(1, 15);
const OF_32: EntrySteps = alike(32, 32);
const UP_TO_32: EntrySteps = alike(1, 32);
const OVER_32: EntrySteps = alike(33, SHARED_FROM - 1);
/// The steps from there on, by their builds.
const BY_16_PARTS: EntrySteps = quarter(512, 1_024);
const BY_4_PARTS: EntrySteps = quarter(2_048, 4_096);
const A_QUARTER: EntrySteps = quarter(512, 4_096);
const QUARTER_OF_512: EntrySteps = quarter(512, 512);
const FROM_1024: EntrySteps = quarter(1_024, 4_096);

/// The contracts, for an application with the step sizes `sizes`.
#[must_use]
pub fn by_contract(sizes: &[BatchBucketWire]) -> NamedEntries {
    let shared = sizes.iter().filter(|s| s.tokens >= SHARED_FROM);
    let quarters: Vec<BatchBucketWire> = shared
        .map(|s| BatchBucketWire {
            requests: s.requests,
            tokens: s.tokens / GPUS,
        })
        .collect();
    let quarters = &quarters[..];
    vec![
        (
            "embed_alike, four",
            of::embed_alike::entries(EVERY.among(sizes)),
        ),
        (
            "hyper_copies, four",
            of::copies_alike::entries(EVERY.among(sizes)),
        ),
        (
            "hyper_in, four",
            of::in_alike::entries(UP_TO_32.among(sizes)),
        ),
        (
            "hyper_in_by_parts, 16, four",
            of::in_alike_by_parts::entries(OVER_32.among(sizes)),
        ),
        (
            "hyper_out_in, four",
            of::out_in_alike_few::entries(FEW.among(sizes)),
        ),
        (
            "hyper_out_in, 32 rows, four",
            of::out_in_alike_many::entries(OF_32.among(sizes)),
        ),
        (
            "hyper_out_in_by_parts, 16, four",
            of::out_in_alike_by_parts::entries(OVER_32.among(sizes)),
        ),
        (
            "hyper_out, four",
            of::out_alike::entries(SMALL.among(sizes)),
        ),
        (
            "hyper_last, four",
            of::last_alike::entries(SMALL.among(sizes)),
        ),
        (
            "hyper_in_by_parts, 16, a quarter",
            of::in_quarter_16::entries(BY_16_PARTS.among(quarters)),
        ),
        (
            "hyper_in_by_parts, 4, a quarter",
            of::in_quarter_4::entries(BY_4_PARTS.among(quarters)),
        ),
        (
            "hyper_out_in_by_parts, 16, a quarter",
            of::out_in_quarter_16::entries(BY_16_PARTS.among(quarters)),
        ),
        (
            "hyper_out_in_by_parts, 4, a quarter",
            of::out_in_quarter_4::entries(BY_4_PARTS.among(quarters)),
        ),
        (
            "hyper_out, a quarter",
            of::out_quarter::entries(A_QUARTER.among(quarters)),
        ),
        (
            "hyper_last, a quarter",
            of::last_quarter::entries(A_QUARTER.among(quarters)),
        ),
        (
            "drafter_means, a quarter",
            of::means_quarter::entries(A_QUARTER.among(quarters)),
        ),
        (
            "quantize_mx_by_group, 12288, a quarter",
            of::rounded_means_quarter::entries(A_QUARTER.among(quarters)),
        ),
        (
            "fp8_many1, the drafter's start, a quarter of 512",
            of::start_quarter_512::entries(QUARTER_OF_512.among(quarters)),
        ),
        (
            "fp8_many1, the drafter's start, a quarter",
            of::start_quarter::entries(FROM_1024.among(quarters)),
        ),
        (
            "norm_by_width, the drafter's start, a quarter",
            of::start_norm_quarter::entries(A_QUARTER.among(quarters)),
        ),
    ]
}
