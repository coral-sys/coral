//! **Which kernel runs at a step size where several are right**, for both servers of this
//! checkpoint. A matter of speed alone: where a kernel is right the card's catalog says
//! (`coral_kernel_h100::places`). Of the lines of a choice the first runs whose kernel is right at
//! a step and has it among its own.
//!
//! **The products** go as in vLLM: its kernel for a few rows, and from 16 rows on its other one,
//! with the build that DeepGEMM's rule names for each size from 32 rows on. The steps of 16 and of
//! 24 rows run the build for 32, where that rule still names the first kernel: the two were not
//! compared there.
//!
//! **The experts** go without an order for up to 7 rows, and from 8 on in vLLM's order by expert,
//! on its tile for the rows; the steps of 16 rows run the tile of 17 to 64.
//!
//! **The norm behind the recurrent layers** has as many rows in a block as in vLLM on the H100's
//! 132 cores: the next power of 2 from the rows over 264, and at most 4 (`calc_rows_per_block`,
//! `third_party/flash_linear_attention/ops/layernorm_guard.py:179`).
//!
//! **The attention** has a request's keys in one part from 513 rows on, and below in several,
//! wherever there is a kernel with the numbers of that size. With more rows one part takes no
//! longer.
use coral_plan_schema::family::BatchBucketRange;

/// The steps of up to `rows` rows.
const fn to(rows: u64) -> BatchBucketRange {
    BatchBucketRange::ANY.with_tokens(1, rows)
}

/// The choice of the server without draft tokens, which has no step of 33 to 256 rows and none of
/// 513 to 1,024.
pub const PREFERENCES: &[(&str, BatchBucketRange)] = &[
    ("recurrent_in, few rows", to(8)),
    ("recurrent_in, 32 rows", to(32)),
    ("recurrent_in, 512 rows", to(512)),
    ("recurrent_in, 4096 rows", BatchBucketRange::ANY),
    ("attention_in, few rows", to(8)),
    ("attention_in, 32 rows", to(32)),
    ("attention_in, 512 rows", to(512)),
    ("attention_in, 2048 rows", to(2_048)),
    ("attention_in, 4096 rows", BatchBucketRange::ANY),
    ("layer_out, few rows", to(8)),
    ("layer_out, 32 rows", to(32)),
    ("layer_out, 512 rows", to(512)),
    ("layer_out, 2048 rows", to(2_048)),
    ("layer_out, 4096 rows", BatchBucketRange::ANY),
    ("experts, no order", to(7)),
    ("experts, 8 rows", to(8)),
    ("experts, 64 rows", to(64)),
    ("experts, more rows", BatchBucketRange::ANY),
    ("recurrent_norm, 1 row a block", to(264)),
    ("recurrent_norm, 2 rows a block", to(528)),
    ("recurrent_norm, 4 rows a block", BatchBucketRange::ANY),
    (
        "flash_rows",
        BatchBucketRange::ANY.with_tokens(513, u64::MAX),
    ),
];

/// The choice of the server that tries draft tokens. Beside a piece of a prompt the other requests
/// submit draft tokens in all steps but the shortest one with prompts, of 64 rows, for the end of a
/// prompt.
pub const PREFERENCES_WITH_DRAFTS: &[(&str, BatchBucketRange)] = &[
    ("recurrent_in, few rows", to(8)),
    ("recurrent_in, 32 rows", to(32)),
    ("recurrent_in, 64 rows", to(64)),
    ("recurrent_in, 96 rows", to(128)),
    ("recurrent_in, 512 rows", to(512)),
    ("recurrent_in, 4096 rows", BatchBucketRange::ANY),
    ("attention_in, few rows", to(8)),
    ("attention_in, 32 rows", to(32)),
    ("attention_in, 64 rows", to(64)),
    ("attention_in, 96 rows", to(128)),
    ("attention_in, 512 rows", to(512)),
    ("attention_in, 2048 rows", to(2_048)),
    ("attention_in, 4096 rows", BatchBucketRange::ANY),
    ("layer_out, few rows", to(8)),
    ("layer_out, 32 rows", to(32)),
    ("layer_out, 64 rows", to(64)),
    ("layer_out, 96 rows", to(128)),
    ("layer_out, 512 rows", to(512)),
    ("layer_out, 1024 rows", to(1_024)),
    ("layer_out, 2048 rows", to(2_048)),
    ("layer_out, 4096 rows", BatchBucketRange::ANY),
    ("experts, no order", to(7)),
    ("experts, 8 rows", to(8)),
    ("experts, 64 rows", to(64)),
    ("experts, more rows", BatchBucketRange::ANY),
    ("recurrent_norm, 1 row a block", to(264)),
    ("recurrent_norm, 2 rows a block", to(528)),
    ("recurrent_norm, 4 rows a block", BatchBucketRange::ANY),
    (
        "pieces beside draft tokens",
        BatchBucketRange::ANY.with_tokens(65, u64::MAX),
    ),
    (
        "flash_rows",
        BatchBucketRange::ANY.with_tokens(513, u64::MAX),
    ),
];
