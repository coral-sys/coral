//! **Which step sizes Llama has on the MI210, and which attention kernel runs at each**, by timings
//! of this model on that card. A matter of speed alone: where a kernel is right the card's catalog
//! says (`coral_kernel_mi210::catalog`), which holds no size of a model. Of the lines of a choice
//! the first runs whose kernel is right at a step and has it among its own.
use coral_kernel_mi210::catalog::drafts_two::draft_head;
use coral_kernel_mi210::catalog::{
    Chosen, Kernel, KernelList, H4096_ONE_GPU, H4096_TWO_GPUS, H4096_TWO_GPUS_EVERY_ROW_FED,
};
use coral_plan_schema::family::{BatchBucketRange, KernelChoice};
use coral_plan_schema::kernel::BatchBucketWire;

const fn of(requests: u64, rows: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests,
        tokens: rows,
    }
}

const ANY: BatchBucketRange = BatchBucketRange::ANY;

/// The steps of up to `rows` rows.
const fn to(rows: u64) -> BatchBucketRange {
    ANY.with_tokens(1, rows)
}

/// The large steps, which run the build with 128 query rows a block. A block reads all keys and
/// values of its head once, so this build reads them an eighth as often as the one with 16.
/// MEASURED with bare launches on one MI210, 32 layers, in ms, this build against the one with 16,
/// first for one GPU and then for each of two: 2,048 rows after 60,000 tokens beside six answers,
/// 1,104 against 2,918 and 586 against 1,402. It is slower where most blocks have one row: 2,048
/// rows with no text before them beside 24 answers, 122 against 104 and 94 against 71.
const LARGE: BatchBucketRange = ANY.with_tokens(1_024, u64::MAX);

/// The step sizes on one GPU: a token of each of up to 32 requests, those with draft tokens or
/// prompts, and prompts of one request alone. A small one of `n` rows is for up to `n - 1`
/// requests, so it takes every mix of them in which one has a draft token.
const ONE_GPU_SIZES: &[BatchBucketWire] = &[
    of(1, 1),
    of(1, 2),
    of(2, 2),
    of(3, 4),
    of(4, 4),
    of(7, 8),
    of(8, 8),
    of(12, 12),
    of(15, 16),
    of(16, 16),
    of(24, 24),
    of(31, 32),
    of(32, 32),
    of(32, 48),
    of(32, 64),
    of(32, 96),
    of(32, 128),
    of(32, 192),
    of(32, 256),
    of(32, 384),
    of(32, 512),
    of(32, 768),
    of(32, 1_024),
    of(32, 1_536),
    of(32, 2_048),
    of(1, 384),
    of(1, 512),
    of(1, 768),
    of(1, 1_024),
    of(1, 1_536),
    of(1, 2_048),
];

/// Those on two, by their rows: the same with a prompt of one request alone beside each larger one,
/// and longest ones of 2,432 and 4,864 rows. Both attentions of a prompt give it 4 blocks for each
/// 32 rows here, and an MI210 calculates 104 blocks at a time: 2,048 rows begin the third round and
/// fill half of it, 2,432 all but fill it. So steps that requests share have no size of 2,048:
/// MEASURED in a server, the size of 2,432 took 271 ms where that of 2,048 took 312.
pub(crate) const TWO_GPUS_SIZES: &[BatchBucketWire] = &[
    of(1, 1),
    of(1, 2),
    of(2, 2),
    of(3, 4),
    of(4, 4),
    of(7, 8),
    of(8, 8),
    of(12, 12),
    of(15, 16),
    of(16, 16),
    of(24, 24),
    of(31, 32),
    of(32, 32),
    of(32, 48),
    of(32, 64),
    of(32, 96),
    of(32, 128),
    of(32, 192),
    of(1, 256),
    of(32, 256),
    of(1, 384),
    of(32, 384),
    of(1, 512),
    of(32, 512),
    of(1, 768),
    of(32, 768),
    of(1, 1_024),
    of(32, 1_024),
    of(1, 1_536),
    of(32, 1_536),
    of(1, 2_048),
    of(32, 2_432),
    of(32, 4_864),
];

/// The choice on one GPU. The split pair for one row per request is the quickest at 1 to 12 rows
/// once the text has 300 tokens; above them the unified kernel has the steps of one row per
/// request.
///
/// Where a request may have several rows, the unified kernel reads the text of each request in one
/// piece, and the split pair reads it in 16 segments side by side. MEASURED on one MI210 after
/// texts of 13,490 tokens: a whole step took 26 ms with 4 requests in 16 rows by the pair, and 44
/// ms with 4 requests in 24 rows by the unified kernel. So the pair has these steps up to 64 rows;
/// above that nothing was timed.
///
/// Steps of 384 rows and more that requests share run the build with 128 query rows a block.
/// MEASURED with bare launches on one MI210, us a layer, for a prompt beside six answers of two
/// rows, against the one with 16: after 20,000 tokens 4,117 against 5,453 at 384 rows and 5,946
/// against 10,397 at 768, after 6,000 tokens 1,237 against 1,571 and 1,751 against 2,912.
pub const ONE_GPU: Chosen = H4096_ONE_GPU.chosen(KernelChoice {
    classes: ONE_GPU_SIZES,
    preferences: &[
        ("pair of 32", to(1)),
        ("pair of 16", to(12)),
        ("unified", BatchBucketRange::A_TOKEN_A_REQUEST),
        ("prefix", ANY.with_requests(1, 1).with_tokens(384, u64::MAX)),
        ("pair of several rows", to(64)),
        ("unified, wide blocks", ANY.with_tokens(384, u64::MAX)),
        ("unified", ANY),
    ],
});

/// The choice on each of two GPUs. A step with several rows per request uses the split pair up to
/// 128 rows. MEASURED with bare launches on one MI210, us a layer, at 128 rows against the unified
/// kernel: 32 answers of four rows took 1,042 against 2,125 after 17,000 tokens and 244 against 316
/// after 2,500, and 14 answers beside 100 rows of a prompt 1,159 against 2,125 and 218 against 314.
/// Above 128 rows nothing was timed.
///
/// **In the smallest of these steps the pair reads each text in more segments than 16**, side by
/// side: in 64 up to 8 rows, in 32 at 16. MEASURED with bare launches on one MI210, us a layer:
/// one answer of six rows took 63 in 64 segments against 111 in 16 after 17,000 tokens and 20
/// against 25 after 2,500; two of them 128 in 32 against 179, and 30 against 33. At 16 rows 64
/// segments lose up to 27 % after short texts, 32 at most 7 %.
///
/// **At 384 and 512 rows the unified kernel has 128 query rows a block.** MEASURED in the same
/// way, us a layer, beside 12 answers: after 20,000 tokens 2,012 against 3,194 and 2,044 against
/// 3,855, after 6,000 tokens 610 against 862 and 619 against 1,131.
///
/// **From 768 rows on, answers and prompts use different kernels** where requests share a step. The
/// unified kernel gives each request a block of its own, which reads the request's whole text. An
/// MI210 computes 104 blocks at a time, so the time grows by a whole round for every 104 blocks
/// begun. MEASURED in a server after 17,000 tokens, 32 layers: 2,048 rows took 166 ms beside one
/// answer and 218 beside 12. Up to 768 rows the prefix kernel takes one round of 75 ms.
///
/// **From 1,024 rows on AMD's kernel reads the prompts**, also a prompt alone. MEASURED with bare
/// launches on one MI210, after 17,000 tokens beside 12 answers, 32 layers, against the same split
/// with the unified kernel: 92 ms against 117 at 1,024 rows, 132 against 178 at 2,048 and 142
/// against 187 at 2,432. At 768 rows it is slower, 90 ms against 68.
const ON_TWO_GPUS: KernelChoice<'static> = KernelChoice {
    classes: TWO_GPUS_SIZES,
    preferences: &[
        ("prefix", ANY.with_requests(1, 1).with_tokens(256, 768)),
        ("pair of 64", to(2)),
        ("pair of 32", to(4)),
        ("pair of 16", to(32)),
        ("pair of several rows, 64 segments", to(8)),
        ("pair of several rows, 32 segments", to(16)),
        ("pair of several rows", to(128)),
        ("prompts by AMD's kernel", LARGE),
        (
            "decode_prefill_split",
            ANY.with_requests(2, u64::MAX).with_tokens(768, u64::MAX),
        ),
        ("unified, wide blocks", ANY.with_tokens(384, 512)),
        ("unified", ANY),
    ],
};

/// Those on each of two GPUs.
pub const TWO_GPUS: Chosen = H4096_TWO_GPUS.chosen(ON_TWO_GPUS);

/// The sizes where a draft head's passes follow a step: all but the longest, for whose rows the
/// passes have no kernels.
pub(crate) const DRAFT_HEAD_SIZES: &[BatchBucketWire] = match TWO_GPUS_SIZES.split_last() {
    Some((_, shorter)) => shorter,
    None => &[],
};

/// The kernels of a pass of its draft head, in the order of a pass.
const OF_A_PASS: &[Kernel] = &[
    draft_head::THREE_ROWS,
    draft_head::START,
    draft_head::START_ROWS,
    draft_head::INPUT,
    draft_head::KEPT,
    draft_head::KEPT_TURN,
    draft_head::KV_WRITE,
    draft_head::QUERY,
    draft_head::ATTENTION,
    draft_head::LOGITS,
    draft_head::LOGITS_JOIN,
    draft_head::PICK,
    draft_head::TOKEN_JOIN,
];

/// The kernels of a step on two GPUs, and those of the passes behind it. No plan without a draft
/// head is offered them.
const WITH_DRAFT_HEAD: &KernelList = &H4096_TWO_GPUS_EVERY_ROW_FED.with_passes(
    "engines/llama31/mi210/src/kernels.rs, with the draft head",
    OF_A_PASS,
);

/// The same choice where a draft head's passes follow a step: the model's steps take the kernels
/// that they take without.
pub const TWO_GPUS_DRAFT_HEAD: Chosen = WITH_DRAFT_HEAD.chosen(KernelChoice {
    classes: DRAFT_HEAD_SIZES,
    preferences: ON_TWO_GPUS.preferences,
});
