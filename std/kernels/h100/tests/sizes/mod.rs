//! Step sizes for the tests of this crate, which names none for these models: an application does.
#![allow(dead_code, reason = "each test file uses some of it")]
use coral_plan_schema::family::{BatchBucketRange, KernelChoice};
use coral_plan_schema::kernel::BatchBucketWire;

/// Step sizes at which every kernel for Llama's widths has one or more: a token of each request,
/// then up to 32 requests with more rows, then one request's prompt alone.
#[rustfmt::skip]
pub const LLAMA: [BatchBucketWire; 27] = [
    size(1, 1), size(2, 2), size(4, 4), size(8, 8), size(12, 12), size(16, 16), size(24, 24), size(32, 32),
    size(32, 64), size(32, 128), size(32, 256), size(32, 512), size(32, 640), size(32, 768), size(32, 944),
    size(32, 1280), size(32, 1536), size(32, 1872), size(32, 2048),
    size(1, 512), size(1, 640), size(1, 768), size(1, 944), size(1, 1280), size(1, 1536), size(1, 1872), size(1, 2048),
];
/// Llama's kernels at those sizes: the attention with several parts where there is one, else that
/// with room for fewer requests.
pub const LLAMA_KERNELS: KernelChoice<'static> = KernelChoice {
    classes: &LLAMA,
    preferences: &[
        ("fa3_prepare_varlen_w1_split", BatchBucketRange::ANY),
        ("fa3_prepare_varlen_w1_split_8", BatchBucketRange::ANY),
        ("fa3_prepare_varlen_w2_split", BatchBucketRange::ANY),
        ("fa3_prepare_varlen_w1", BatchBucketRange::ANY),
        ("fa3_prepare_varlen_w1_half", BatchBucketRange::ANY),
    ],
};
/// The same for Qwen3.6's kernels on 16-bit weights.
pub const QWEN36: [BatchBucketWire; 7] = [
    size(1, 1),
    size(2, 2),
    size(4, 4),
    size(8, 8),
    size(32, 32),
    size(32, 512),
    size(32, 2048),
];

/// The same for DeepSeek-V2-Lite's, ten of them for steps with draft tokens.
#[rustfmt::skip]
pub const DEEPSEEK_V2: [BatchBucketWire; 27] = [
    size(1, 1), size(1, 2), size(2, 2), size(3, 3), size(3, 4), size(4, 4), size(7, 8), size(8, 8), size(15, 16), size(16, 16),
    size(23, 24), size(24, 24), size(31, 32), size(32, 32), size(32, 48), size(32, 64), size(32, 96), size(32, 128),
    size(32, 256), size(32, 512), size(32, 768), size(32, 1024), size(32, 1536), size(32, 2048), size(32, 4096), size(32, 8192), size(32, 16_384),
];

/// DeepSeek-V2-Lite's kernels at those sizes: a token of each request on the attention without a
/// causal mask.
pub const DEEPSEEK_V2_KERNELS: KernelChoice<'static> = KernelChoice {
    classes: &DEEPSEEK_V2,
    preferences: &[
        ("latent_split_4", BatchBucketRange::ANY),
        ("latent_split_8", BatchBucketRange::ANY),
        ("latent_split_16", BatchBucketRange::ANY),
        ("latent_split_24", BatchBucketRange::ANY),
    ],
};

/// The same for DeepSeek-V4-Flash's, whose drafter runs passes of one row and of six rows a
/// request.
#[rustfmt::skip]
pub const DEEPSEEK_V4: [BatchBucketWire; 13] = [
    size(1, 1), size(1, 6), size(1, 7), size(1, 12), size(8, 8), size(8, 48), size(32, 32), size(32, 128), size(32, 192),
    size(32, 512), size(32, 1024), size(32, 2048), size(32, 4096),
];
/// The rows of a request in a pass of its drafter over a block.
pub const DEEPSEEK_V4_BLOCK: u64 = 6;

const fn size(requests: u64, rows: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests,
        tokens: rows,
    }
}
