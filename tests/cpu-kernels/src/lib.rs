//! Kernels for the simulated CPU device, for tests: plain Rust functions for the operators of a
//! dense model, with their contracts as data and a [`KernelCatalogWire`] for the target `cpu`. They
//! are written as an outside kernel crate would write them. They compute in 64 bits and round once,
//! so they are accurate and slow: they serve tests, not users.
//!
//! One file a kernel. A kernel's digest is of its source ([`code`]), its contract comes from
//! [`build`], and [`table`] gives the device the functions by digest.
#![forbid(unsafe_code)]

use coral_simulated_driver::device;
use device::{CpuKernel, DuplicateDigest, KernelTable};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::kernel::{
    KernelBuild, BuiltWire, BatchBucketListWire, CodeImageWire, CoversWire, ItemFormWire,
    KernelCatalogWire, KernelEntryWire, NeedOpWire, NeedWire, OpPatternWire, PartPatternWire,
    BatchBucketWire, StepsWire, WordRuleWire,
};

mod add;
mod apart_attention;
mod block_ids;
mod block_marks;
mod block_places;
mod block_reads;
mod block_rows;
pub mod aux_inputs;
pub mod build;
mod closed_blocks;
pub mod code;
mod concat;
mod expert_choice;
mod expert_pairs;
mod expert_product;
mod expert_sum;
mod expert_weights;
mod feed_token;
mod first_attention;
mod full_attention;
mod gated_delta;
mod gated_delta_runs;
mod gated_experts;
mod gated_sigmoid;
mod gated_gelu;
mod gated_silu;
mod gather_rows;
mod heads;
mod ints;
mod keep_row;
mod keep_end;
mod keep_rows;
mod latent_attention;
mod lists_join;
mod lists_unlike;
mod lookup;
mod matmul;
mod paged_attention;
mod pages;
mod repeat_slice;
mod rms_norm;
mod rotate;
mod rotate_pairs;
mod sample;
mod runs;
mod short_conv;
mod short_conv_runs;
mod scale;
mod slice;
mod turn;
mod two_products;
mod unmask;
pub mod unsent;
mod words;

use build::paged::Attention;
use build::{consts, op, rows, shared, Format, Shape, Slot};
use code::Code;

/// The target the catalog's kernels run on.
pub const TARGET: &str = "cpu";

/// The word that names f32 as an operator's result format.
const F32: u64 = 1;

/// One kernel: what it covers, its code, and how its contract is made.
struct Kernel {
    id: &'static str,
    code: &'static Code,
    run: CpuKernel,
    ops: fn() -> Vec<OpPatternWire>,
    buckets: &'static [BatchBucketWire],
    build: fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>,
}

macro_rules! kernel {
    ($id:expr, $code:ident, $module:ident, $rows:expr, $ops:expr, $make:expr) => {
        Kernel {
            id: $id,
            code: &code::$code,
            run: $module::run,
            ops: || $ops,
            buckets: $rows,
            build: $make,
        }
    };
}

// After the macro, which it uses.
mod block_need;

/// The row buckets, as requests and steps: one request with a prompt of up to 8 tokens or one token
/// to decode, then the same for several requests. The functions take any number of rows; an entry
/// covers only the buckets of its list.
const ALL: &[BatchBucketWire] = &[
    BatchBucketWire {
        requests: 1,
        tokens: 8,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 1,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 64,
    },
    BatchBucketWire {
        requests: 4,
        tokens: 4,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 32,
    },
];
/// The buckets of the block-diffusion model, whose records are of one request.
const ONE: &[BatchBucketWire] = &[ALL[0], ALL[1]];
/// The buckets whose keys and values lie in pages.
const SEVERAL: &[BatchBucketWire] = &[ALL[2], ALL[3], ALL[4]];

/// The buckets with one row a request.
const ONE_ROW: &[BatchBucketWire] = &[ALL[1], ALL[3], ALL[4]];

/// The buckets with several rows a request.
const RUNS: &[BatchBucketWire] = &[ALL[2]];

const KERNELS: &[Kernel] = &[
    kernel!(
        "coral.cpu/lookup-f32",
        LOOKUP,
        lookup,
        ALL,
        vec![compute("coral/lookup", vec![any(), any(), any()])],
        make_lookup
    ),
    kernel!(
        "coral.cpu/feed-word",
        FEED_TOKEN,
        feed_token,
        SEVERAL,
        vec![compute("coral/feed-word", vec![any()])],
        make_feed_token
    ),
    kernel!(
        "coral.cpu/matmul-f32",
        MATMUL,
        matmul,
        ALL,
        vec![compute("coral/matmul", vec![any(), any(), any(), is(F32)])],
        make_matmul
    ),
    kernel!(
        "coral.cpu/matmul-emitting-f32",
        MATMUL,
        matmul,
        ALL,
        vec![emitting("coral/matmul", vec![is(1), any(), any(), is(F32)])],
        make_matmul
    ),
    kernel!(
        "coral.cpu/rms-norm-f32",
        RMS_NORM,
        rms_norm,
        ALL,
        vec![compute(
            "coral/rms-norm",
            vec![any(), any(), any(), any(), is(F32)]
        )],
        make_rms_norm
    ),
    kernel!(
        "coral.cpu/rms-norm-plus-one-f32",
        RMS_NORM,
        rms_norm,
        ALL,
        vec![compute(
            "coral/rms-norm-plus-one",
            vec![any(), any(), any(), any(), is(F32)]
        )],
        make_rms_norm_plus_one
    ),
    kernel!(
        "coral.cpu/scale-f32",
        SCALE,
        scale,
        ALL,
        vec![compute("coral/scale", vec![any(), any(), any(), is(F32)])],
        make_scale
    ),
    kernel!(
        "coral.cpu/add-f32",
        ADD,
        add,
        ALL,
        vec![compute("coral/add", vec![any(), is(2), is(F32)])],
        make_add
    ),
    kernel!(
        "coral.cpu/gated-silu-f32",
        GATED_SILU,
        gated_silu,
        ALL,
        vec![compute("coral/gated-silu", vec![any(), is(F32)])],
        make_gated_silu
    ),
    kernel!(
        "coral.cpu/gated-gelu-tanh-f32",
        GATED_GELU,
        gated_gelu,
        ALL,
        vec![compute("coral/gated-gelu-tanh", vec![any(), is(F32)])],
        make_gated_gelu
    ),
    kernel!(
        "coral.cpu/repeat-slice-f32",
        REPEAT_SLICE,
        repeat_slice,
        ALL,
        vec![compute(
            "coral/repeat-slice",
            vec![any(), any(), any(), any()]
        )],
        make_repeat_slice
    ),
    kernel!(
        "coral.cpu/rotate-f32",
        ROTATE,
        rotate,
        ALL,
        vec![compute("coral/rotate", vec![is(1), any(), any(), is(F32)])],
        make_rotate
    ),
    // Neighbouring numbers of a head turn together, by half a row of cosines and of sines.
    kernel!(
        "coral.cpu/rotate-pairs-f32",
        ROTATE_PAIRS,
        rotate_pairs,
        ALL,
        vec![compute(
            "coral/rotate-pairs",
            vec![is(1), any(), any(), is(F32)]
        )],
        make_rotate_pairs
    ),
    kernel!(
        "coral.cpu/turn-cos-f32",
        TURN,
        turn,
        ALL,
        vec![compute("coral/turn-cos", vec![is(1), any(), is(F32)])],
        make_turn_cos
    ),
    kernel!(
        "coral.cpu/turn-sin-f32",
        TURN,
        turn,
        ALL,
        vec![compute("coral/turn-sin", vec![is(1), any(), is(F32)])],
        make_turn_sin
    ),
    kernel!(
        "coral.cpu/slice-f32",
        SLICE,
        slice,
        ALL,
        vec![compute("coral/slice", vec![any(), any(), any(), any()])],
        make_slice
    ),
    // One row of each request out of a block of rows, whole.
    kernel!(
        "coral.cpu/row-of-block-f32",
        GATHER_ROWS,
        gather_rows,
        SEVERAL,
        vec![emitting("coral/slice", vec![is(1), any(), is(0), any()])],
        make_row_of_block
    ),
    // Two inputs: its words are the places and one width for each.
    kernel!(
        "coral.cpu/concat-f32",
        CONCAT,
        concat,
        ALL,
        vec![compute("coral/concat", vec![any(), any(), any()])],
        make_concat
    ),
    kernel!(
        "coral.cpu/sample-f32",
        SAMPLE,
        sample,
        ALL,
        vec![compute("coral/sample", vec![any()])],
        make_sample
    ),
    kernel!(
        "coral.cpu/sample-emitting-f32",
        SAMPLE,
        sample,
        ALL,
        vec![emitting("coral/sample", vec![any()])],
        make_sample
    ),
    kernel!(
        "coral.cpu/paged-attention-f32",
        PAGED_ATTENTION,
        paged_attention,
        SEVERAL,
        vec![compute(
            "coral/attention",
            vec![is(1), any(), any(), any(), is(1), is(0), is(0), is(F32)]
        )],
        make_paged_attention
    ),
    kernel!(
        "coral.cpu/paged-attention-scaled-f32",
        PAGED_ATTENTION,
        paged_attention,
        SEVERAL,
        vec![compute(
            "coral/attention-scaled",
            vec![
                is(1),
                any(),
                any(),
                any(),
                is(1),
                is(0),
                is(0),
                is(F32),
                any()
            ]
        )],
        make_paged_attention
    ),
    kernel!(
        "coral.cpu/latent-attention-f32",
        LATENT_ATTENTION,
        latent_attention,
        SEVERAL,
        vec![compute(
            "coral/mla-attend-latent",
            vec![
                is(1),
                any(),
                any(),
                any(),
                any(),
                any(),
                any(),
                any(),
                is(F32)
            ]
        )],
        make_latent_attention
    ),
    // It copies the keys and values that attention will read: a rotation's result, then a matrix
    // product's.
    kernel!(
        "coral.cpu/keep-rows-f32",
        KEEP_ROWS,
        keep_rows,
        SEVERAL,
        vec![
            kept("coral/rotate", vec![is(1), any(), any(), is(F32)]),
            kept("coral/matmul", vec![is(1), any(), any(), is(F32)]),
        ],
        make_keep_rows
    ),
    // The same for keys of which a part is turned: the joined key, then a matrix product's result.
    kernel!(
        "coral.cpu/keep-rows-concat-f32",
        KEEP_ROWS,
        keep_rows,
        SEVERAL,
        vec![
            kept("coral/concat", vec![any(), any(), any()]),
            kept("coral/matmul", vec![is(1), any(), any(), is(F32)])
        ],
        make_keep_rows
    ),
    // The same for attention over a latent: a norm's result, then a few turned key numbers, in rows
    // of another length.
    kernel!(
        "coral.cpu/keep-latent-f32",
        KEEP_ROWS,
        keep_rows,
        SEVERAL,
        vec![
            kept("coral/rms-norm", vec![is(1), any(), any(), any(), is(F32)]),
            kept("coral/rotate-pairs", vec![is(1), any(), any(), is(F32)]),
        ],
        make_keep_rows
    ),
    // A round of block diffusion: its places all see each other, except the ones marked 0.
    kernel!(
        "coral.cpu/full-attention-f32",
        FULL_ATTENTION,
        full_attention,
        ONE,
        vec![compute(
            "coral/attention",
            vec![any(), any(), any(), any(), is(0), is(0), is(1), is(F32)]
        )],
        make_full_attention
    ),
    kernel!(
        "coral.cpu/block-ids",
        BLOCK_IDS,
        block_ids,
        ONE,
        vec![compute("coral/block-ids", vec![any(), any(), any(), any()])],
        make_block_ids
    ),
    kernel!(
        "coral.cpu/block-places",
        BLOCK_PLACES,
        block_places,
        ONE,
        vec![compute("coral/block-places", vec![any(), any(), any()])],
        make_block_places
    ),
    kernel!(
        "coral.cpu/block-marks-f32",
        BLOCK_MARKS,
        block_marks,
        ONE,
        vec![compute("coral/block-marks", vec![any(), any(), any()])],
        make_block_marks
    ),
    // The schedule is in the op's words, so an entry is for one number of rounds.
    kernel!(
        "coral.cpu/unmask-3-rounds-f32",
        UNMASK,
        unmask,
        ONE,
        vec![compute("coral/unmask", vec![any(); 7])],
        make_unmask
    ),
    // The layers that carry a state from step to step (Qwen3.6): each makes the state that the next
    // step reads, and a result of the row. The ones over runs take several rows of a request, and
    // leave a state on the way too.
    kernel!(
        "coral.cpu/gated-delta-f32",
        GATED_DELTA,
        gated_delta,
        ONE_ROW,
        vec![
            compute("coral/gated-delta", vec![any(); 6]),
            compute(
                "coral/gated-delta-read",
                vec![any(), any(), any(), any(), any(), any(), is(F32)]
            ),
        ],
        make_gated_delta
    ),
    kernel!(
        "coral.cpu/gated-delta-runs-f32",
        GATED_DELTA_RUNS,
        gated_delta_runs,
        RUNS,
        vec![
            compute("coral/gated-delta", vec![any(); 6]),
            compute(
                "coral/gated-delta-read",
                vec![any(), any(), any(), any(), any(), any(), is(F32)]
            ),
        ],
        make_gated_delta_runs
    ),
    kernel!(
        "coral.cpu/short-conv-f32",
        SHORT_CONV,
        short_conv,
        ONE_ROW,
        vec![
            compute("coral/conv-shift", vec![any(), any()]),
            compute("coral/conv-step", vec![any(), any(), is(F32)]),
        ],
        make_short_conv
    ),
    kernel!(
        "coral.cpu/short-conv-runs-f32",
        SHORT_CONV_RUNS,
        short_conv_runs,
        RUNS,
        vec![
            compute("coral/conv-shift", vec![any(), any()]),
            compute("coral/conv-step", vec![any(), any(), is(F32)]),
        ],
        make_short_conv_runs
    ),
    kernel!(
        "coral.cpu/gated-sigmoid-f32",
        GATED_SIGMOID,
        gated_sigmoid,
        ALL,
        vec![compute("coral/gated-sigmoid", vec![any(), any(), is(F32)])],
        make_gated_sigmoid
    ),
    // It brings the emitting rows of the last norm together.
    kernel!(
        "coral.cpu/gather-rows-f32",
        GATHER_ROWS,
        gather_rows,
        SEVERAL,
        vec![OpPatternWire {
            mode: OpModeWire::Gather,
            ..compute("coral/rms-norm", vec![is(1), any(), any(), any(), is(F32)])
        }],
        make_gather_rows
    ),
    kernel!(
        "coral.cpu/gather-rows-plus-one-f32",
        GATHER_ROWS,
        gather_rows,
        SEVERAL,
        vec![OpPatternWire {
            mode: OpModeWire::Gather,
            ..compute(
                "coral/rms-norm-plus-one",
                vec![is(1), any(), any(), any(), is(F32)]
            )
        }],
        make_gather_rows
    ),
    // A mixture of experts, one kernel an operator: softmax scores, no groups of experts.
    kernel!(
        "coral.cpu/expert-choice-f32",
        EXPERT_CHOICE,
        expert_choice,
        ALL,
        vec![compute(
            "coral/expert-choice",
            vec![any(), any(), is(0), is(1), is(1)]
        )],
        make_expert_choice
    ),
    kernel!(
        "coral.cpu/expert-weights-f32",
        EXPERT_WEIGHTS,
        expert_weights,
        ALL,
        vec![compute(
            "coral/expert-weights",
            vec![any(), any(), is(0), any(), any(), any(), is(F32)]
        )],
        make_expert_weights
    ),
    kernel!(
        "coral.cpu/expert-product-f32",
        EXPERT_PRODUCT,
        expert_product,
        ALL,
        vec![compute(
            "coral/expert-product",
            vec![
                any(),
                any(),
                any(),
                any(),
                any(),
                any(),
                any(),
                any(),
                is(F32)
            ]
        )],
        make_expert_product
    ),
    // A weight that has each expert's gate and then its up, of some of the experts: what one GPU
    // has where each expert is whole on one.
    kernel!(
        "coral.cpu/expert-pairs-f32",
        EXPERT_PAIRS,
        expert_pairs,
        ALL,
        vec![
            compute("coral/slice", vec![any(), any(), any(), any()]),
            compute("coral/slice", vec![any(), any(), any(), any()]),
            compute(
                "coral/expert-product",
                vec![
                    any(),
                    any(),
                    any(),
                    any(),
                    is(0),
                    any(),
                    any(),
                    is(1),
                    is(F32)
                ]
            ),
            compute(
                "coral/expert-product",
                vec![
                    any(),
                    any(),
                    any(),
                    any(),
                    is(0),
                    any(),
                    any(),
                    is(1),
                    is(F32)
                ]
            ),
        ],
        make_expert_pairs
    ),
    // A weight that has each expert's gate and then its up.
    kernel!(
        "coral.cpu/gated-experts-f32",
        GATED_EXPERTS,
        gated_experts,
        ALL,
        vec![
            compute("coral/slice", vec![any(), any(), any(), any()]),
            compute("coral/slice", vec![any(), any(), any(), any()]),
            compute(
                "coral/expert-product",
                vec![
                    any(),
                    any(),
                    any(),
                    any(),
                    is(0),
                    is(0),
                    any(),
                    is(1),
                    is(F32)
                ]
            ),
            compute(
                "coral/expert-product",
                vec![
                    any(),
                    any(),
                    any(),
                    any(),
                    is(0),
                    is(0),
                    any(),
                    is(1),
                    is(F32)
                ]
            ),
            compute("coral/gated-silu", vec![any(), is(F32)]),
        ],
        make_gated_experts
    ),
    kernel!(
        "coral.cpu/expert-sum-f32",
        EXPERT_SUM,
        expert_sum,
        ALL,
        vec![compute("coral/expert-sum", vec![any(), any(), is(F32)])],
        make_expert_sum
    ),
];

/// The attention and the write of a store whose requests give back the pages that the window has
/// passed: kernels of [`KERNELS`] under contracts that name the pages which left. They cover the
/// same operators, so no catalog has both ([`sliding_window_catalog`]).
const SLID: &[Kernel] = &[
    kernel!(
        "coral.cpu/slid-attention-f32",
        PAGED_ATTENTION,
        paged_attention,
        SEVERAL,
        vec![compute(
            "coral/attention",
            vec![is(1), any(), any(), any(), is(2), any(), is(0), is(F32)]
        )],
        make_slid_attention
    ),
    kernel!(
        "coral.cpu/slid-attention-scaled-f32",
        PAGED_ATTENTION,
        paged_attention,
        SEVERAL,
        vec![compute(
            "coral/attention-scaled",
            vec![
                is(1),
                any(),
                any(),
                any(),
                is(2),
                any(),
                is(0),
                is(F32),
                any()
            ]
        )],
        make_slid_attention
    ),
    kernel!(
        "coral.cpu/keep-slid-f32",
        KEEP_ROWS,
        keep_rows,
        SEVERAL,
        vec![
            kept("coral/rotate", vec![is(1), any(), any(), is(F32)]),
            kept("coral/matmul", vec![is(1), any(), any(), is(F32)]),
        ],
        make_keep_slid
    ),
];

/// The attention of a network that may not look at all of a request's kept rows: that of
/// [`KERNELS`] from the request's first row on ([`with_first_rows`]).
const FROM: &[Kernel] = &[kernel!(
    "coral.cpu/paged-attention-from-f32",
    FIRST_ATTENTION,
    first_attention,
    SEVERAL,
    vec![compute(
        "coral/attention",
        vec![is(1), any(), any(), any(), is(1), is(0), is(0), is(F32)]
    )],
    make_first_attention
)];

/// The attention of a text whose rows may be computed together, in a record in which each is alone
/// ([`aux_inputs::token_only_catalog`]): the kernels of [`KERNELS`], told of the window by the
/// store and not by the operator, which is given the steps that a row sees and masks none.
const ALONE: &[Kernel] = &[kernel!(
    "coral.cpu/alone-attention-scaled-f32",
    PAGED_ATTENTION,
    paged_attention,
    SEVERAL,
    vec![compute(
        "coral/attention-scaled",
        vec![
            is(1),
            any(),
            any(),
            any(),
            any(),
            is(0),
            is(0),
            is(F32),
            any()
        ]
    )],
    make_alone_attention
)];

/// The write of a record with pictures ([`aux_inputs::places`]): both of its attentions count from
/// the first page that a request lists, so the write into either store names that table. It is 0
/// for every request where all pages stay. The kernel and its launch are those of the other writes.
const NAMED: &[Kernel] = &[kernel!(
    "coral.cpu/keep-named-f32",
    KEEP_ROWS,
    keep_rows,
    SEVERAL,
    vec![
        kept("coral/rotate", vec![is(1), any(), any(), is(F32)]),
        kept("coral/matmul", vec![is(1), any(), any(), is(F32)]),
    ],
    make_keep_named
)];

/// For a model some of whose layers have their keys in one store of pages and their values in
/// another: the attention that reads both, and the write of the one and of the other, each by
/// itself. They cover what kernels of [`KERNELS`] cover, so no catalog has both
/// ([`apart_catalog`]).
const APART: &[Kernel] = &[
    kernel!(
        "coral.cpu/apart-attention-scaled-f32",
        APART_ATTENTION,
        apart_attention,
        SEVERAL,
        vec![compute(
            "coral/attention-scaled",
            vec![
                is(1),
                any(),
                any(),
                any(),
                is(1),
                is(0),
                is(0),
                is(F32),
                any()
            ]
        )],
        make_apart_attention
    ),
    kernel!(
        "coral.cpu/keep-keys-f32",
        KEEP_ROW,
        keep_row,
        SEVERAL,
        vec![kept("coral/rotate", vec![is(1), any(), any(), is(F32)])],
        make_keep_keys
    ),
    kernel!(
        "coral.cpu/keep-values-f32",
        KEEP_ROW,
        keep_row,
        SEVERAL,
        vec![kept("coral/matmul", vec![is(1), any(), any(), is(F32)])],
        make_keep_values
    ),
];

fn is(word: u64) -> WordRuleWire {
    WordRuleWire::Is(word)
}

fn any() -> WordRuleWire {
    WordRuleWire::Any
}

fn compute(op: &str, words: Vec<WordRuleWire>) -> OpPatternWire {
    OpPatternWire {
        mode: OpModeWire::Compute,
        steps: StepsWire::All,
        op: op.to_string(),
        words,
        len: WordRuleWire::Any,
    }
}

/// An op that only the steps that emit compute.
fn emitting(op: &str, words: Vec<WordRuleWire>) -> OpPatternWire {
    OpPatternWire {
        steps: StepsWire::Emitting,
        ..compute(op, words)
    }
}

fn kept(op: &str, words: Vec<WordRuleWire>) -> OpPatternWire {
    kept_ends(1, op, words)
}

/// A value that is kept once in `k` places.
fn kept_ends(k: u64, op: &str, words: Vec<WordRuleWire>) -> OpPatternWire {
    OpPatternWire {
        mode: OpModeWire::Store(k),
        ..compute(op, words)
    }
}

fn entry(k: &Kernel) -> KernelEntryWire {
    KernelEntryWire {
        id: k.id.to_string(),
        covers: CoversWire {
            target: TARGET.to_string(),
            ops: (k.ops)(),
            buckets: k.buckets.to_vec(),
            items: vec![ItemFormWire::Row],
            parts: vec![PartPatternWire::Whole],
            followed_by: None,
        },
        build: KernelBuild::Whole(k.build),
    }
}

/// [`catalog`] for a model with a store whose requests give back the pages that a window has
/// passed: the attention with a sliding window and the write of the rows it reads have the
/// contracts that name the pages which left. The write's says so in such a store alone.
pub fn sliding_window_catalog() -> KernelCatalogWire {
    slid(catalog())
}

/// `all`, which has the kernels of [`catalog`], for such a model. The new kernels cover the steps
/// that the write for a store that keeps every page did, if `all` is for a list of steps
/// ([`catalog_for`]).
pub fn slid(mut all: KernelCatalogWire) -> KernelCatalogWire {
    let keep = "coral.cpu/keep-rows-f32";
    let steps = all
        .entries
        .iter()
        .find(|e| e.id == keep)
        .map(|e| e.covers.buckets.clone());
    let listed = !all.batch_buckets.is_empty();
    all.entries.retain(|e| e.id != keep);
    all.entries.extend(SLID.iter().map(|k| {
        let mut e = entry(k);
        if let Some(steps) = steps.as_ref().filter(|_| listed) {
            e.covers.buckets.clone_from(steps);
        }
        e
    }));
    all
}

/// [`catalog`] for a model whose layers that see every place have their keys and values in two
/// stores, and the sliding-window ones both in a third, which gives old pages back.
pub fn apart_catalog() -> KernelCatalogWire {
    let together = [
        "coral.cpu/paged-attention-scaled-f32",
        "coral.cpu/keep-rows-f32",
    ];
    let mut all = catalog();
    all.entries.retain(|e| !together.contains(&e.id.as_str()));
    all.entries.extend(APART.iter().map(entry));
    all.entries.extend(
        SLID.iter()
            .filter(|k| k.id == "coral.cpu/slid-attention-scaled-f32")
            .map(entry),
    );
    all.images.extend(APART.iter().map(|k| CodeImageWire {
        digest: k.code.digest(),
        bytes: k.code.image(),
    }));
    all
}

/// [`catalog`] with the kernels of a model that has entries for blocks of words.
pub fn blocks_catalog() -> KernelCatalogWire {
    let mut all = catalog();
    all.entries.extend(block_kernels().map(entry));
    let codes = block_kernels()
        .map(|k| k.code)
        .chain(block_need::IN_FRONT.iter().map(|(code, _)| *code));
    all.images.extend(codes.map(|c| CodeImageWire {
        digest: c.digest(),
        bytes: c.image(),
    }));
    all
}

/// The entries that only eight chips ask for. Their code is that of other kernels of
/// [`blocks_catalog`].
pub fn entries_of_eight() -> Vec<KernelEntryWire> {
    block_need::OF_EIGHT.iter().map(entry).collect()
}

fn block_kernels() -> impl Iterator<Item = &'static Kernel> {
    block_need::ROW_OPS
        .iter()
        .chain(block_need::ONE_PART)
        .chain(block_need::TWO)
        .chain(block_need::KEEPS)
        .chain(block_need::PAGED_OPS)
}

/// The kernels as a catalog.
pub fn catalog() -> KernelCatalogWire {
    KernelCatalogWire {
        entries: KERNELS.iter().map(entry).collect(),
        weight_relayouts: vec![],
        images: KERNELS
            .iter()
            .map(|k| CodeImageWire {
                digest: k.code.digest(),
                bytes: k.code.image(),
            })
            .collect(),
        // Each test names its own classes.
        batch_buckets: vec![],
    }
}

/// [`catalog`] for a device whose steps are of `classes`. The kernels take any number of rows, but
/// one for steps with one row a request, or with several, covers no other step.
pub fn catalog_for(classes: &[BatchBucketWire]) -> KernelCatalogWire {
    let mut all = catalog();
    all.batch_buckets = vec![BatchBucketListWire {
        devices: 1,
        buckets: classes.to_vec(),
    }];
    for e in &mut all.entries {
        let own = std::mem::take(&mut e.covers.buckets);
        let alike = |c: &&BatchBucketWire| {
            own.iter()
                .any(|o| (o.requests < o.tokens) == (c.requests < c.tokens))
        };
        e.covers.buckets = classes.iter().filter(alike).copied().collect();
    }
    all
}

/// `all` for the passes of a small network that keeps rows of its own beside the model's: its
/// attention begins at the first row that the record names for each request.
pub fn with_first_rows(mut all: KernelCatalogWire) -> KernelCatalogWire {
    for e in all
        .entries
        .iter_mut()
        .filter(|e| e.id == "coral.cpu/paged-attention-f32")
    {
        let from = entry(&FROM[0]);
        let rows = std::mem::take(&mut e.covers.buckets);
        *e = from;
        e.covers.buckets = rows;
    }
    all.images.extend(FROM.iter().map(|k| CodeImageWire {
        digest: k.code.digest(),
        bytes: k.code.image(),
    }));
    all
}

/// The two launches by which cards that each chose experts compare their lists. No catalog has
/// them: no plan asks for them yet.
const LISTS: [(&Code, CpuKernel); 2] = [
    (&code::LISTS_JOIN, lists_join::run),
    (&code::LISTS_UNLIKE, lists_unlike::run),
];

/// The kernels as the device runs them, by code digest.
pub fn table() -> Result<KernelTable, DuplicateDigest> {
    // One kernel may have several entries.
    let mut entries: Vec<([u8; 32], CpuKernel)> = vec![];
    let of_entries = KERNELS
        .iter()
        .chain(APART)
        .chain(FROM)
        .chain(block_kernels())
        .map(|k| (k.code, k.run));
    let of_entries = of_entries.chain(aux_inputs::RUNS.iter().map(|(_, code, run)| (*code, *run)));
    for (code, run) in of_entries
        .chain(block_need::IN_FRONT.iter().copied())
        .chain(LISTS)
    {
        let digest = code.digest();
        if !entries.iter().any(|(d, _)| *d == digest) {
            entries.push((digest, run));
        }
    }
    KernelTable::new(entries)
}

/// The code of every kernel, each once.
pub fn codes() -> impl Iterator<Item = &'static Code> {
    let own = KERNELS
        .iter()
        .chain(APART)
        .chain(FROM)
        .chain(block_kernels())
        .map(|k| k.code);
    // Of a model with pictures those that no other has.
    let of_pictures = aux_inputs::RUNS
        .iter()
        .map(|(_, code, _)| *code)
        .filter(|c| c.name.starts_with("aux_inputs/"));
    own.chain(block_need::IN_FRONT.iter().map(|(code, _)| *code))
        .chain(LISTS.map(|(code, _)| code))
        .chain(of_pictures)
}

/// The contract of a kernel that runs over rows of one place each, for steps of `places` places:
/// the launch has a row for every place.
fn by_place(
    built: Result<BuiltWire, &'static str>,
    places: u64,
) -> Result<BuiltWire, &'static str> {
    let mut built = built?;
    let places = i64::try_from(places).map_err(|_| "too many places")?;
    for l in built
        .contract
        .events
        .iter_mut()
        .flat_map(|e| &mut e.launches)
    {
        let rows = l.grid.first_mut().ok_or("a launch has no grid")?;
        rows.linear.constant = rows
            .linear
            .constant
            .checked_mul(places)
            .ok_or("too many places")?;
    }
    Ok(built)
}

fn make_lookup(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (op, w) = op(need, 0)?;
    let numbers = op.inputs.first().ok_or("a lookup reads its row numbers")?;
    let format = build::row_numbers(need, numbers)?;
    let ids = Slot {
        role: "ids",
        len: w[0],
        shape: Shape::Rows,
        format,
    };
    let inputs = [ids, shared("table", w[1] * w[2])];
    let out = [rows("out", w[0] * w[2])];
    by_place(
        build::contract(
            need,
            &code::LOOKUP,
            &inputs,
            &out,
            consts(&[w[1], w[2], format.width()]),
        ),
        w[0],
    )
}

fn make_feed_token(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    build::feed::word(need, &code::FEED_TOKEN, w[0])
}

fn make_matmul(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let inputs = [rows("x", w[0] * w[2]), shared("weight", w[1] * w[2])];
    by_place(
        build::contract(
            need,
            &code::MATMUL,
            &inputs,
            &[rows("out", w[0] * w[1])],
            consts(&w[1..3]),
        ),
        w[0],
    )
}

/// A norm whose weight is what the plan gives plus `offset`.
fn make_norm(need: &NeedWire<'_>, offset: u64) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let inputs = [rows("x", w[0] * w[1]), shared("weight", w[1])];
    let extra = consts(&[w[1], w[2], w[3], offset]);
    by_place(
        build::contract(
            need,
            &code::RMS_NORM,
            &inputs,
            &[rows("out", w[0] * w[1])],
            extra,
        ),
        w[0],
    )
}

fn make_rms_norm(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    make_norm(need, 0)
}

fn make_rms_norm_plus_one(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    make_norm(need, 1)
}

fn make_scale(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    build::contract(
        need,
        &code::SCALE,
        &[rows("x", w[0])],
        &[rows("out", w[0])],
        consts(&w[..3]),
    )
}

/// An input or result of rows of ids.
fn ids(role: &'static str, len: u64) -> Slot {
    Slot {
        role,
        len,
        shape: Shape::Rows,
        format: Format::I64,
    }
}

fn make_add(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    build::contract(
        need,
        &code::ADD,
        &[rows("a", w[0]), rows("b", w[0])],
        &[rows("out", w[0])],
        consts(&w[..1]),
    )
}

/// A gate's activation times a value, by the kernel `code`.
fn make_gated(need: &NeedWire<'_>, code: &Code) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    build::contract(
        need,
        code,
        &[rows("gate", w[0]), rows("up", w[0])],
        &[rows("out", w[0])],
        consts(&w[..1]),
    )
}

fn make_gated_silu(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    make_gated(need, &code::GATED_SILU)
}

fn make_gated_gelu(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    make_gated(need, &code::GATED_GELU)
}

fn make_gated_sigmoid(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    build::contract(
        need,
        &code::GATED_SIGMOID,
        &[rows("gate", w[0]), rows("up", w[0] * w[1])],
        &[rows("out", w[0] * w[1])],
        consts(&w[..2]),
    )
}

fn make_gated_delta(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    build::slots::gated_delta(need, &code::GATED_DELTA, false)
}

fn make_gated_delta_runs(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    build::slots::gated_delta(need, &code::GATED_DELTA_RUNS, true)
}

fn make_short_conv(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    build::slots::short_conv(need, &code::SHORT_CONV, false)
}

fn make_short_conv_runs(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    build::slots::short_conv(need, &code::SHORT_CONV_RUNS, true)
}

fn make_repeat_slice(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    build::contract(
        need,
        &code::REPEAT_SLICE,
        &[rows("x", w[0])],
        &[rows("out", w[2] * w[3])],
        consts(w),
    )
}

fn make_rotate(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let inputs = [rows("x", w[1] * w[2]), rows("cos", w[2]), rows("sin", w[2])];
    build::contract(
        need,
        &code::ROTATE,
        &inputs,
        &[rows("out", w[1] * w[2])],
        consts(&w[1..3]),
    )
}

fn make_rotate_pairs(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    if !w[2].is_multiple_of(2) {
        return Err("a head of an odd length has no pairs");
    }
    let inputs = [
        rows("x", w[1] * w[2]),
        rows("cos", w[2] / 2),
        rows("sin", w[2] / 2),
    ];
    build::contract(
        need,
        &code::ROTATE_PAIRS,
        &inputs,
        &[rows("out", w[1] * w[2])],
        consts(&w[1..3]),
    )
}

fn make_turn_cos(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    make_turn(need, 0)
}

fn make_turn_sin(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    make_turn(need, 1)
}

/// The cosines (`sine` 0) or the sines of a row's angles, its place times each frequency.
fn make_turn(need: &NeedWire<'_>, sine: u64) -> Result<BuiltWire, &'static str> {
    let (op, w) = op(need, 0)?;
    let places = op.inputs.first().ok_or("the angles are of a place")?;
    let format = build::row_numbers(need, places)?;
    let place = Slot {
        role: "places",
        len: 1,
        shape: Shape::Rows,
        format,
    };
    let inputs = [place, shared("frequencies", w[1])];
    build::contract(
        need,
        &code::TURN,
        &inputs,
        &[rows("out", w[1])],
        consts(&[w[1], format.width(), sine]),
    )
}

fn make_slice(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    if w[2].checked_add(w[3]).is_none_or(|end| end > w[1]) {
        return Err("the slice ends after the row");
    }
    by_place(
        build::contract(
            need,
            &code::SLICE,
            &[rows("x", w[0] * w[1])],
            &[rows("out", w[0] * w[3])],
            consts(&w[1..4]),
        ),
        w[0],
    )
}

/// The slice of a whole row, which a table names among those of a block of rows.
fn make_row_of_block(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    if w[3] != w[1] {
        return Err("the kernel takes whole rows");
    }
    build::paged::row_of_block(need, &code::GATHER_ROWS, w[1])
}

fn make_concat(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let inputs = [rows("a", w[0] * w[1]), rows("b", w[0] * w[2])];
    let out = [rows("out", w[0] * (w[1] + w[2]))];
    by_place(
        build::contract(need, &code::CONCAT, &inputs, &out, consts(&w[1..3])),
        w[0],
    )
}

fn make_sample(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let word = |role, len, format| Slot {
        role,
        len,
        shape: Shape::Rows,
        format,
    };
    let inputs = [
        rows("logits", w[0]),
        word("settings", 7, Format::U32),
        word("positions", 1, Format::I64),
    ];
    let mut built = build::contract(
        need,
        &code::SAMPLE,
        &inputs,
        &[word("token", 1, Format::I64)],
        consts(&w[..1]),
    )?;
    build::feed::promise_token(need, &mut built.contract, w[0]);
    Ok(built)
}

/// Attention over pages. Its window is word 5, 0 where every place up to the row's own is seen, and
/// its divisor word 8, the head's size for the op that has none.
fn paged(need: &NeedWire<'_>, slid: Option<u64>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    over_pages(need, slid, (w[5], None), |made| {
        build::paged::attention(need, &code::PAGED_ATTENTION, made)
    })
}

/// The same from each request's first row on.
fn make_first_attention(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    over_pages(need, None, (w[5], None), |made| {
        build::paged::attention_from(need, &code::FIRST_ATTENTION, made)
    })
}

fn make_apart_attention(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    over_pages(need, None, (w[5], None), |made| {
        build::paged::attention_apart(need, &code::APART_ATTENTION, made)
    })
}

/// What `build` makes of the attention that `need` asks for, with a kernel that sees the last
/// `seen` places, 0 for all.
fn over_pages(
    need: &NeedWire<'_>,
    slid: Option<u64>,
    (seen, slots): (u64, Option<ParamIxWire>),
    build: impl Fn(&Attention<'_>) -> Result<BuiltWire, &'static str>,
) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let divisor = w.get(8).copied().unwrap_or(w[3]);
    let (width, kept) = (w[1] * w[3], w[2] * w[3]);
    let made = Attention {
        given: &[rows("q", width)],
        kept: [kept; 2],
        out: width,
        sizes: &w[1..4],
        rest: &[seen, divisor],
        sliding_window: slid,
        slots,
    };
    build(&made)
}

fn make_paged_attention(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    paged(need, None)
}

/// The same kernel with a window, for requests that give back the pages behind it.
fn make_slid_attention(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    paged(need, Some(w[5]))
}

/// The same where the store says the window.
fn make_alone_attention(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let back = need.state_layout.as_ref().and_then(|s| s.steps_read);
    // The attention of a record with pictures says the block table's facts so
    // (`aux_inputs::contracts`).
    let slots = need
        .param("slots")
        .ok_or("the frame has no parameter 'slots'")?;
    let seen = (back.unwrap_or(0), Some(slots));
    over_pages(need, back, seen, |made| {
        build::paged::attention(need, &code::PAGED_ATTENTION, made)
    })
}

/// Attention over kept latents. Its words: places, heads, nope, rope, latent, value, the gain's
/// numerator and denominator.
fn make_latent_attention(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let (heads, nope, rope, latent, value) = (w[1], w[2], w[3], w[4], w[5]);
    let made = Attention {
        given: &[
            rows("qn", heads * nope),
            rows("qr", heads * rope),
            shared("weight", heads * (nope + value) * latent),
        ],
        kept: [latent, rope],
        out: heads * value,
        sizes: &w[1..8],
        rest: &[],
        sliding_window: None,
        slots: None,
    };
    build::paged::attention(need, &code::LATENT_ATTENTION, &made)
}

fn make_keep_rows(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let ((keys, _), (values, _)) = (op(need, 0)?, op(need, 1)?);
    build::paged::keep(need, &code::KEEP_ROWS, [keys.len, values.len], false)
}

/// The keys alone.
fn make_keep_keys(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    build::paged::keep_alone(need, &code::KEEP_ROW, 0)
}

/// The values alone, which are as long as the keys.
fn make_keep_values(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    build::paged::keep_alone(need, &code::KEEP_ROW, op(need, 0)?.0.len)
}

/// [`make_keep_rows`], under the contract that names the pages which left where the need's store
/// gives old pages back.
fn make_keep_slid(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let ((keys, _), (values, _)) = (op(need, 0)?, op(need, 1)?);
    let slid = need.state_layout.is_some_and(|s| s.steps_read.is_some());
    build::paged::keep(need, &code::KEEP_ROWS, [keys.len, values.len], slid)
}

/// The same, under the contract that names the pages which left, whether the store gives any back
/// or not.
fn make_keep_named(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let ((keys, _), (values, _)) = (op(need, 0)?, op(need, 1)?);
    build::paged::keep(need, &code::KEEP_ROWS, [keys.len, values.len], true)
}

fn make_gather_rows(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (value, _) = op(need, 0)?;
    build::paged::gather(need, &code::GATHER_ROWS, value.len)
}

fn make_full_attention(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let (q, kv) = (w[0] * w[1] * w[3], w[0] * w[2] * w[3]);
    let inputs = [
        rows("q", q),
        rows("k", kv),
        rows("v", kv),
        rows("marks", w[0]),
    ];
    build::contract(
        need,
        &code::FULL_ATTENTION,
        &inputs,
        &[rows("out", q)],
        consts(&w[..4]),
    )
}

fn make_block_ids(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    build::block::ids(need, &code::BLOCK_IDS, w[0], w[1], &w[2..])
}

fn make_block_places(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let places = w[0] + w[1];
    build::contract(
        need,
        &code::BLOCK_PLACES,
        &[ids("ids", places)],
        &[ids("places", places)],
        consts(&[places, w[2]]),
    )
}

fn make_block_marks(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let places = w[0] + w[1];
    build::contract(
        need,
        &code::BLOCK_MARKS,
        &[ids("ids", places)],
        &[rows("marks", places)],
        consts(&[places, w[2]]),
    )
}

fn make_unmask(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let inputs = [rows("logits", w[1] * w[2]), ids("ids", w[0])];
    build::contract(
        need,
        &code::UNMASK,
        &inputs,
        &[ids("block", w[1])],
        consts(w),
    )
}

fn make_expert_choice(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    build::contract(
        need,
        &code::EXPERT_CHOICE,
        &[rows("logits", w[0])],
        &[ids("ids", w[1])],
        consts(&w[..2]),
    )
}

fn make_expert_weights(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let inputs = [rows("logits", w[0]), ids("ids", w[1])];
    let words = consts(&[w[0], w[1], w[3], w[4], w[5]]);
    build::contract(
        need,
        &code::EXPERT_WEIGHTS,
        &inputs,
        &[rows("weights", w[1])],
        words,
    )
}

fn make_expert_product(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let (chosen, inner, out) = (w[1], w[2], w[3]);
    let mut inputs = vec![
        rows("x", if w[4] == 0 { inner } else { chosen * inner }),
        ids("ids", chosen),
    ];
    let (count, parts) = (w[6], w[7]);
    if parts == 0 || count == 0 || count % parts != 0 {
        return Err("the parts of an expert table have equally many experts, at least one");
    }
    let each = count / parts;
    inputs.extend((0..parts).map(|_| shared("weight", each * out * inner)));
    build::contract(
        need,
        &code::EXPERT_PRODUCT,
        &inputs,
        &[rows("out", chosen * out)],
        consts(&[chosen, inner, out, w[4], w[5], each]),
    )
}

/// The gates' part of the weight, the ups' part, and the product with each, for the experts that
/// the weight has. The kernel has one weight, one row and one list of experts in it, so four ops
/// that read anything else are refused.
fn make_expert_pairs(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 2)?;
    let (chosen, width, inner, first, count) = (w[1], w[2], w[3], w[5], w[6]);
    let one = width * inner;
    let words = |i| op(need, i).map(|(_, words)| words);
    if words(0)? != [count, 2 * one, 0, one] || words(1)? != [count, 2 * one, one, one] {
        return Err(
            "the kernel takes the gate of each expert that it has and then its up in one weight",
        );
    }
    if words(3)? != w {
        return Err("the kernel takes two products of one form with the same experts");
    }
    let [gates, ups, gate, up] = &need.ops[..4] else {
        return Err("four ops");
    };
    let source = |of: &NeedOpWire, i: usize| of.inputs.get(i).map(|n| (n.base, n.sub));
    let node = |of: &NeedOpWire| Some((of.node.base, of.node.sub));
    if source(gates, 0) != source(ups, 0) {
        return Err("the kernel takes the gates and the ups out of one weight");
    }
    if source(gate, 0) != source(up, 0) || source(gate, 1) != source(up, 1) {
        return Err("the kernel multiplies one row by the gate and the up of the same experts");
    }
    if source(gate, 2) != node(gates) || source(up, 2) != node(ups) {
        return Err("the kernel multiplies by the gates first and by the ups second");
    }
    let inputs = [
        shared("weight", count * 2 * one),
        rows("x", width),
        ids("ids", chosen),
    ];
    let out = [rows("gate", chosen * inner), rows("up", chosen * inner)];
    let extra = consts(&[chosen, width, inner, first, count]);
    build::fused(
        need,
        &code::EXPERT_PAIRS,
        &inputs,
        &[count * one, count * one],
        &out,
        extra,
    )
}

/// The gates' part of the weight, the ups' part, the product with each, and the silu of the first
/// times the second. The kernel has one weight, one row, one list of experts and this order in it,
/// so five ops that read anything else are refused.
fn make_gated_experts(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 2)?;
    let (experts, chosen, width, inner) = (w[0], w[1], w[2], w[3]);
    let one = width * inner;
    let words = |i| op(need, i).map(|(_, words)| words);
    let halves = [[experts, 2 * one, 0, one], [experts, 2 * one, one, one]];
    if words(0)? != halves[0] || words(1)? != halves[1] {
        return Err("the kernel takes the gate of each expert and then its up in one weight");
    }
    if words(3)? != w || w[6] != experts || words(4)?[0] != chosen * inner {
        return Err("the kernel takes two products of one form with all experts, and the silu of the whole of them");
    }
    let [gates, ups, gate, up, act] = &need.ops[..5] else {
        return Err("five ops");
    };
    let source = |of: &NeedOpWire, i: usize| of.inputs.get(i).map(|n| (n.base, n.sub));
    let node = |of: &NeedOpWire| Some((of.node.base, of.node.sub));
    if source(gates, 0) != source(ups, 0) {
        return Err("the kernel takes the gates and the ups out of one weight");
    }
    if source(gate, 0) != source(up, 0) || source(gate, 1) != source(up, 1) {
        return Err("the kernel multiplies one row by the gate and the up of the same experts");
    }
    let chained = [(gate, 2, gates), (up, 2, ups), (act, 0, gate), (act, 1, up)];
    if chained
        .iter()
        .any(|(reader, i, of)| source(reader, *i) != node(of))
    {
        return Err("the kernel multiplies the silu of the gates' product by the ups'");
    }
    let inputs = [
        shared("weight", experts * 2 * one),
        rows("x", width),
        ids("ids", chosen),
    ];
    let inside = [experts * one, experts * one, chosen * inner, chosen * inner];
    let out = [rows("out", chosen * inner)];
    build::fused(
        need,
        &code::GATED_EXPERTS,
        &inputs,
        &inside,
        &out,
        consts(&[chosen, width, inner, experts]),
    )
}

fn make_expert_sum(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (_, w) = op(need, 0)?;
    let inputs = [rows("weights", w[0]), rows("results", w[0] * w[1])];
    build::contract(
        need,
        &code::EXPERT_SUM,
        &inputs,
        &[rows("out", w[1])],
        consts(&w[..2]),
    )
}
