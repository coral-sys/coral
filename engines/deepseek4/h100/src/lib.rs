//! **DeepSeek-V4-Flash on four H100s** (plain Rust, no proof): the served target with draft tokens
//! (`drafts.rs`), and here the one without, on which it stands. The card, its driver's list and the
//! vendor's files are `coral-server-device-h100`'s, with what several GPUs need; here is what
//! differs: the serving root, which links V4's library (`coral_deepseek4_h100_session`), that
//! root's own lists of kernels, and all of the target's numbers.
//!
//! The one without draft tokens is on no list of served targets, and [`STAND_INS`] keeps
//! `coral serve` from every start of it that is not for tests.
#![forbid(unsafe_code)]

use coral_format_fp4_tiles::{SCALES, TILES};
use coral_deepseek4_h100_session as root;
use coral_deepseek4_h100_kernels::{joins, mixing};
use coral_kernel_h100::catalog::by_vocab::vocab_129280;
use coral_kernel_h100::catalog::by_vocab::vocab_129280::own_choice;
use coral_kernel_h100::pools::{V4_INDEX_PAGES, LONGEST_OF_128, V4_ROWS};
use coral_model_deepseek4::cards::{drafters_start, lines, one_value};
use coral_model_deepseek4::{DeepSeek4, WindowReads};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::{side_by_side, OwnRows, Plans};
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::data::AxisWire;
use coral_plan_schema::open::TargetConstants;
use coral_plan_schema::kernel::{KernelCatalogWire, PartPatternWire, BatchBucketWire};
use coral_plan_schema::token_step::{ops::SAMPLE_ONE, vocab_of, TokenModel};
use coral_server_startup::{
    BootConfig, Application, Card, CardKernels, token_settings, DecodeRule, Files, Root,
    TargetGroup, OwnHostCache, WorldConfig,
};
use coral_server_device_h100::{CARD, CUBLASLT, CUDA_RUNTIME, NOT_MEASURED, NCCL_OF_FOUR};
use coral_deepseek4_h100_policy::{DeepSeek4Policy, LARGEST};
use std::ops::RangeInclusive;

mod drafts;
mod session;

pub use drafts::{
    BLOCK, plans_with_drafter, CLASSES as DRAFTS_CLASSES, H100_DEEPSEEK4_DRAFTS, ModelAndDrafter,
};

/// How the GPUs share the model: its own lines, with the experts' weights in the form that the
/// H100's kernel reads.
pub const LINES: &[coral_plan_schema::halves::DeviceOpSplit] = &lines(TILES, SCALES);
/// The GPUs that the model is spread over.
pub const GPUS: usize = coral_deepseek4_h100_kernels::GPUS as usize;
/// The tokens of the longest text, its prompt and its answer together, and the rows of the tables
/// of angles, for which the kernels are made: of 1,048,576 that the checkpoint allows. An index
/// chooses among the entries of so long a text; of one of up to 2,051 tokens it takes them all.
pub const LONGEST: u64 = LONGEST_OF_128 as u64;
/// The tokens of the longest text that the server takes.
pub const MAX_REQUEST_TOKENS: u64 = LONGEST;
/// The tokens of a page: a whole block of the layers whose entries stand for 128 tokens.
pub const PAGE_ROWS: u64 = V4_ROWS.PAGE as u64;
/// The pages of the store that keeps every step's entries, of either server: 4.59 million tokens,
/// for the 35,376 pages that the longest recorded sessions need together. The index's scorer is
/// made for this very number.
pub const PAGES: u64 = 35_840;
const _: () = assert!(
    PAGES == V4_INDEX_PAGES as u64,
    "the index's scorer is made for a store of another size"
);
/// The sizes of a step: a token of 1, of up to 8 and of up to 32 requests, and 128, 512, 1,024,
/// 2,048 or 4,096 rows for up to 32 requests with prompts in pieces.
///
/// A piece ends where a page does, so prompts go in by pieces only with a step of 32 requests and
/// 128 rows or more. vLLM takes up to 8,192.
pub const CLASSES: [BatchBucketWire; 8] = [
    size(1, 1),
    size(8, 8),
    size(32, 32),
    size(32, 128),
    size(32, 512),
    size(32, 1_024),
    size(32, 2_048),
    size(32, LARGEST as u64),
];

/// A step of `steps` rows for up to `rows` requests.
const fn size(rows: u64, steps: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: rows,
        tokens: steps,
    }
}

/// The most device memory that the plans of either server may need on a card, in bytes: the card's
/// 81,559 MiB less 3.25 GiB. Measured on 27 December 2026 with driver 580.196.07, 43 layers: with
/// its drafter and the sums of four by our own kernel a card held 69,650,000,000 bytes for a plan
/// of 66,470,000,000. The collective library had 318,767,104 of the 3.18 GB between them, and the
/// start counts what it takes since 28 December, 385,875,968, beside the plans; 2.86 GB nothing
/// counts: what the card's own limit names (`coral_device_h100::constants`), with 1,292 buffers to
/// round up where Llama has few, and what the library takes at its first use. The rest of the 3.25
/// GiB is margin, 0.6 GB. **With NCCL's sums at every size it was 5.6 to 6.1 GB**, which this does
/// not cover.
const DEVICE_LIMIT: u64 = 82_031_149_056;

/// The model as this target reads it.
pub const MODEL: DeepSeek4 = DeepSeek4 {
    longest: Some(LONGEST),
    max_request_tokens: Some(MAX_REQUEST_TOKENS),
    reads: WindowReads::LastSteps,
    chips: None,
    floats: false,
};

/// **The target.** `coral serve` does not list it.
pub const H100_DEEPSEEK4: Application = Application {
    name: "h100-deepseek4",
    card: Card {
        kernels: CardKernels {
            manifests: Files::CommittedList(root::kernels()),
            ..CARD.kernels
        },
        groups: &[
            TargetGroup {
                name: "pick manifests",
                files: Files::CommittedList(root::picks()),
            },
            TargetGroup {
                name: "struct tables",
                files: Files::CommittedList(root::structs()),
            },
            CUDA_RUNTIME,
            CUBLASLT,
        ],
        several: Some(NCCL_OF_FOUR),
        root: Root {
            // With V4's own limit of memory a plan that no card holds is refused at the start and
            // not after the load.
            constants: || TargetConstants {
                max_plan_device_bytes: DEVICE_LIMIT,
                ..root::constants()
            },
            runtime: root::cuda_runtime,
            operator_descriptions: root::operator_descriptions(),
            open: session::open_and_start::<false>,
            untested_driver: coral_server_device_h100::untested(session::open_and_start::<true>),
            ..CARD.root
        },
        ..CARD
    },
    model: &MODEL,
    catalog,
    plans: |source, m, kernels, at, copies| plans(source, m, kernels, at)?.planned(copies),
    pictures: None,
    stand_ins: STAND_INS,
    config: BootConfig {
        world: WorldConfig {
            devices: GPUS,
            ranks: GPUS,
            // The start multiplies this by the GPUs, since each of several holds its part of a page
            // elsewhere. Here every GPU holds each page whole.
            max_pages: Some(PAGES / GPUS as u64),
            page_rows: PAGE_ROWS,
            max_in_flight_batches: 1,
            recurrent_states: None,
            // Texts with an equal beginning share it. So many pages of the window's stores stand
            // beside those of the request slots, so that a chat that goes on finds its tokens again
            // once every request slot was taken: 4.57 GB more on a card (reckoned, not measured).
            // `--prefix-cache off` ends the sharing.
            window_kept_pages: Some(128),
            host_cache_pages: OwnHostCache::NONE,
            prompt_ends_offloaded: false,
            tokens_per_host_state: None,
        },
        rules: &[DecodeRule {
            id: SAMPLE_ONE,
            vocab: vocab_of,
            settings: token_settings,
        }],
        // No step of this model was timed: the limit of Llama's target.
        step_limit_secs: 60,
    },
    policy: || Box::new(DeepSeek4Policy::default()),
    measured: NOT_MEASURED,
};

const _: () = assert!(H100_DEEPSEEK4.config.right_for(&H100_DEEPSEEK4.card));

/// **What stands between [`H100_DEEPSEEK4`] and being served**, a row each. A row goes with the
/// change that brings its piece.
pub const STAND_INS: &[&str] = &[
    "it gives each answer one token a step, where the server with draft tokens gives some five: it is here for comparisons alone",
    "none of its plans of today was compared with its launches on four cards",
];

/// **V4's kernels for four GPUs**: the one list of its contracts, and the joins of four. The
/// contracts are made at one GPU's sizes, which say by themselves whether an operator is whole or a
/// part: so each stands for the whole, a copy on each GPU, or a part of four, and the plan verifier
/// judges what a plan makes of it.
fn catalog() -> KernelCatalogWire {
    catalog_for(&CLASSES, &[])
}

/// The same for a server whose steps are of `classes` and whose drafter runs passes at `passes`. In
/// a step of the model each GPU chooses its experts itself, and the step's plan compares the lists
/// ([`own_choice`]): the engine lets no token out before every count of what differs is 0.
fn catalog_for(classes: &[BatchBucketWire], passes: &[BatchBucketWire]) -> KernelCatalogWire {
    let count = GPUS as u64;
    let part = |axis| PartPatternWire::Split { axis, count };
    let parts = [
        PartPatternWire::Whole,
        PartPatternWire::Copy { count },
        part(AxisWire::Output),
        part(AxisWire::Reduction),
        part(AxisWire::Expert),
    ];
    let mut all = vocab_129280::catalog_for(count, classes, passes, BLOCK);
    all.entries
        .iter_mut()
        .for_each(|e| e.covers.parts = parts.to_vec());
    let every = &[classes, passes].concat();
    let joins = joins::by_contract(every)
        .into_iter()
        .flat_map(|(_, entries)| entries.into_iter().flatten());
    all.entries.extend(joins.map(|mut e| {
        // One of a value that the GPUs have by rows is for one size of a step.
        if !e.covers.parts.contains(&PartPatternWire::ByRows { count }) {
            e.covers.buckets = every.to_vec();
        }
        e
    }));
    let mixing = mixing::by_contract(every);
    all.entries.extend(
        mixing
            .into_iter()
            .chain(own_choice(classes))
            .flat_map(|(_, entries)| entries.into_iter().flatten()),
    );
    all
}

/// The nodes that are one value on all GPUs, and from which size of a step on each GPU computes its
/// own rows of the mixing alone.
pub(crate) fn own_rows(m: &TokenModel) -> OwnRows {
    let one = one_value(&m.graph);
    let start = drafters_start(&m.graph).into_iter().collect();
    OwnRows {
        nodes: one.mixing.into_iter().collect(),
        from: mixing::SHARED_FROM,
        start,
        alike: one.alike.into_iter().collect(),
    }
}

/// Its plans, by the model's own lines for several GPUs.
///
/// # Errors
/// The builder's own word.
pub fn plans(
    _: ConfigReader,
    m: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let made = plans_on_gpus(
        m,
        &Parallelism::of(&[GPUS], LINES).by_rows(&own_rows(m)),
        catalog,
        at,
    );
    made.map(packed).map_err(|e| format!("plan builder: {e:?}"))
}

/// The bytes of the weights that lie side by side. The driver gives an allocation of a card whole
/// pieces of 2 MiB. Counted from the plans of all 43 layers with the drafter, on the first card:
/// buffers of 1 MiB and more lose 763 MiB to that, 695 of them the 611 buffers of these sizes, and
/// 123 once those lie side by side. A card was measured to lose 751 before; so shorter ones cost
/// nothing, for the driver puts them together by itself.
const MIDDLE: RangeInclusive<i64> = 1 << 20..=32 << 20;

/// `plans` with the weights of [`MIDDLE`] sizes side by side.
fn packed(mut plans: Plans) -> Plans {
    side_by_side(&mut plans, MIDDLE);
    plans
}

#[cfg(test)]
mod tests;
