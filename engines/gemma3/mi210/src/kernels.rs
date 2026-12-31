//! **The step sizes of Gemma on two MI210s, and which kernel runs at each where several are
//! right.** Every choice here is about speed, measured with this model's layers and loads. Where a
//! kernel is right is for its own crate to say (`coral_kernel_mi210::catalog`), which holds no size
//! of a model.
use coral_kernel_mi210::catalog::{in_order, Chosen, H5376_PLACES, H5376_TEXT, H5376_TEXT_ONLY};
use coral_plan_schema::family::{BatchBucketRange, KernelChoice};
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};

const fn of(requests: u64, rows: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests,
        tokens: rows,
    }
}

/// The steps of up to `rows` rows.
const fn to(rows: u64) -> BatchBucketRange {
    BatchBucketRange::ANY.with_tokens(1, rows)
}

/// The largest step size of the text's server, beside [`TEXT_SIZES`]. The server with pictures has
/// other kernels over the whole text and no such size. Each 32 rows of a prompt here give both
/// attentions 4 blocks, and an MI210 runs 104 blocks at a time: 2,048 rows begin the third round
/// and fill half of it, 2,432 nearly fill it. MEASURED on one MI210, the ten layers over the whole
/// text after 60,000 tokens: 146 ms at 2,048 rows, 158 at 2,432, and 184 at 2,496, which begin a
/// fourth round. The products of all 62 layers with the norms and the activation between them, each
/// by the quickest of all the library's answers for that size: 402 ms at 2,048 rows and 456 at
/// 2,432.
const LONGEST: u64 = 2_432;

/// The step sizes that both servers have for batches without a picture, sorted by rows. A server
/// has as many request slots as the largest size holds, and each size for prompts holds as many, so
/// a prompt can go in beside every running request. A size of `n` rows and `n - 1` requests is for
/// draft tokens: it takes every batch in which some request has one, since a separate size for each
/// number of requests would run the same kernels. There is none of 5, 6 or 7 rows, as 5 to 8 rows
/// run the same builds, which are told how many rows a batch has.
const TEXT_SIZES: &[BatchBucketWire] = &[
    of(1, 1),
    of(1, 2),
    of(2, 2),
    of(2, 3),
    of(3, 3),
    of(3, 4),
    of(4, 4),
    of(7, 8),
    of(8, 8),
    of(11, 12),
    of(12, 12),
    of(23, 24),
    of(24, 24),
    of(31, 32),
    of(32, 32),
    of(32, 48),
    of(32, 64),
    of(32, 128),
    of(32, 256),
    of(32, 512),
    of(32, 1_024),
    of(32, 2_048),
];

/// The attention over the whole text of a request. `PAIR` is vLLM's split pair, which reads a
/// request in 16 segments side by side, and `PAIR_IN_64` the same source built for 64. `MIXED` is
/// one contract in which AMD's paged attention reads each prompt up to the end of its last full
/// page, 128 rows of one head a block, and the rows of answers and the last rows of each prompt go
/// by the pair in 16.
const PAIR: &str = "vua_decode_bf16_qh16_g2_d128_p16_s16";
const PAIR_IN_64: &str = "vua_decode_bf16_qh16_g2_d128_p16_s64";
const MIXED: &str = "prompts_parted";
/// The attention over the last 1,024 positions: the pair, for steps of one row per request, and the
/// unified kernel with 16 and with 128 rows a block.
const WINDOW_PAIR: &str = "vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_r32";
/// `WINDOW_PAIR_OF_ROWS` is the pair for steps in which a request may have several rows.
const WINDOW_PAIR_OF_ROWS: &str = "vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_rows_r32";
const WINDOW_UNIFIED: &str = "uattn_bf16_qh16_kvh8_d128_p16_w1024_r32";
const WINDOW_UNIFIED_WIDE: &str = "uattn_bf16_qh16_kvh8_d128_p16_w1024_r32_m128";
/// q, k and v, o, and the last product of the MLP: by the library at every number of rows, and up
/// to 16 by this project's kernel, on the same weights. The first two also by vLLM's small-batch
/// kernel up to four.
const QKV: &str = "lt_g3_tp2_qkv";
const O: &str = "lt_g3_tp2_o";
const DOWN: &str = "lt_g3_tp2_down";
const QKV_FEW: &str = "few_rows_g3_tp2_qkv";
const O_FEW: &str = "few_rows_g3_tp2_o";
const DOWN_FEW: &str = "few_rows_g3_tp2_down";
const QKV_SMALL: &str = "wvsplitk_g3_tp2_qkv";
const O_SMALL: &str = "wvsplitk_g3_tp2_o";

/// The kernels of the text's plans.
///
/// **Layers with a window** use the pair up to 24 rows, since the unified kernel's time grows with
/// the longest text of a step and the pair's with the mean. MEASURED on an MI210 with the lengths
/// of recorded chats, the attention of a step in all 62 layers: at 24 rows 14.17 ms with the
/// unified kernel and 10.23 with the pair; at 32 rows 14.91, and 12.74 with the pair only for the
/// whole text. Steps of more than 512 rows use the build with 128 rows a block, which is the
/// quicker one there beside every load tried: 52 layers, 2,048 rows, 17.9 ms against 37.5 after
/// 60,000 tokens, 23.9 against 33.0 beside 24 answers. **Small steps with draft tokens** use the
/// pair for several rows: a block of the unified kernel walks through the whole window, tile after
/// tile, however few rows it has. MEASURED on one MI210, ms for the 52 layers with the unified
/// kernel and with the pair: one answer of 4 rows 3.5 and 0.7, three of 4 3.8 and 1.5, eight of 2
/// 5.2 and 2.5, eight of 4 5.3 and 2.8, twelve of 4 5.4 and 3.9; twelve of 5, in a step of 64 rows,
/// 5.4 and 5.4.
///
/// **Layers over the whole text** use the pair up to 512 rows, also beside a prompt, where the
/// unified kernel would wait until the longest text is read in one piece: ten layers beside a text
/// of 75,000 tokens take 56 to 81 ms with it and 15 to 32 with the pair. Above 512 rows the pair is
/// slower beside short texts, by 10 ms at 1,024. There only the rows of answers and the last few of
/// each prompt use it: a kernel with many rows a block gives an answer a block of its own, which
/// reads the answer's whole text for only a few rows. MEASURED on one MI210, the ten layers beside
/// six answers, with vLLM's unified kernel for the prompts and with AMD's: at 2,048 rows 98 and 79
/// ms after 33,000 tokens, 178 and 146 after 60,000; at 1,024 rows 63 and 54, 112 and 99.
///
/// Up to twelve rows the pair reads a text in 64 segments. With 16 a step with one or two decoding
/// requests leaves most of the GPU waiting for memory. MEASURED on one MI210 with bare launches
/// that have the blocks of the step's plan, one layer, in microseconds with 16 and with 64: one
/// request with six rows in the plan for seven requests 27 and 25 after 2,000 tokens, 143 and 82
/// after 17,000; two requests with eight rows 39 and 35, 230 and 160; seven requests 67 and 72, 441
/// and 414. Two requests with four rows in the plan for four take 34 and 31, 204 and 146; one with
/// three rows in the plan for two 23 and 21, 112 and 72; eight requests with a row each 73 and 78,
/// 506 and 464. With twelve rows two requests take 44 and 45 after 2,000 tokens, 325 and 244 after
/// 20,000, eleven requests 95 and 107, 776 and 750, and twelve 100 and 114, 850 and 813: ten layers
/// lose 0.14 ms at the most. A full step of 24 rows is slower in 64 at both lengths, 178 and 224,
/// 1,543 and 1,577, and so is one of 32. The layers with a window gain nothing.
///
/// **The products of a layer** use the library, and three of the four this project's kernel up to
/// 16 rows. MEASURED on one MI210, on finite numbers, all products of 62 layers in the step's
/// order, with the norms and the activation between them, by the library's builds that were served
/// before, by its best builds in that order, and with this project's kernel: 24.9, 22.8 and 21.5 ms
/// at 4 rows, 25.0, 22.7 and 22.2 at 8, 24.7, 24.2 and 24.0 at 12, 25.3, 24.7 and 24.2 at 16. Three
/// of the four best builds need scratch of their own there. The gate-and-up product by that kernel
/// gave nothing more. Above 16 rows it was not measured beside the library's present builds on
/// finite numbers.
///
/// The library's builds read weights stored with a row for each input. MEASURED on one MI210, the
/// four products of 62 layers, the median of three processes, against builds for weights stored
/// with a row for each output: 22.3 ms against 32.1 at 12 rows, 25 against 33 at 24 and 32, 36.5
/// against 38.5 at 128, 116 against 114 at 512, and 425 against 422 at 2,048.
const TEXT: Chosen = H5376_TEXT.chosen(KernelChoice {
    classes: &in_order::<{ TEXT_SIZES.len() + 1 }>(TEXT_SIZES, &[of(32, LONGEST)]),
    preferences: &[
        (WINDOW_PAIR, to(24)),
        // The step of 32 answers, for which the pair for several rows would be right too.
        (WINDOW_UNIFIED, BatchBucketRange::A_TOKEN_A_REQUEST),
        (WINDOW_PAIR_OF_ROWS, to(48)),
        (WINDOW_UNIFIED, to(512)),
        (WINDOW_UNIFIED_WIDE, BatchBucketRange::ANY),
        (PAIR_IN_64, to(12)),
        (PAIR, to(512)),
        (MIXED, BatchBucketRange::ANY),
        (QKV_FEW, to(16)),
        (O_FEW, to(16)),
        (DOWN_FEW, to(16)),
        (QKV, BatchBucketRange::ANY),
        (O, BatchBucketRange::ANY),
        (DOWN, BatchBucketRange::ANY),
    ],
});

/// The kernels for batches without a picture, in the target that takes pictures. The sizes are the
/// text's and one of 192 rows, for a question of 129 to 192 new tokens: a chat's next question
/// often has that many, and 256 rows take some 20 ms longer. Each attention entry has a kernel for
/// both kinds of layer.
///
/// Steps of one row per request use the text's kernels: the pair for both kinds of layer up to 24
/// rows, and up to 32 only for the layers over the whole text. A small step with draft tokens uses
/// the pair for both kinds, up to 48 rows. MEASURED on one MI210 with bare launches, the 52 layers
/// with a window, in ms with the unified kernel and with the pair: one answer of 4 rows 3.5 and
/// 0.7, three of 4 rows 3.8 and 1.5, eight of 2 rows 5.2 and 2.5, eight of 4 rows 5.3 and 2.8,
/// twelve of 4 rows 5.4 and 3.9; twelve of 5 rows, in a step of 64, 5.4 and 5.4. A step with a
/// prompt reads the whole text in one piece at every size, with one plan for each size.
///
/// Steps of more than 512 rows use the builds with 128 rows a block. MEASURED on one MI210 with
/// bare launches, one prompt beside 6 answers, in ms with 16 and with 128 rows a block. The ten
/// layers over the whole text: at 1,024 rows 5.7 and 3.0 after 800 tokens, 34.9 and 16.4 after
/// 8,000; at 2,048 rows 14.3 and 6.6, 69.3 and 29.4, and 250 and 99 after 30,000. The 52 with a
/// window, after 8,000 tokens: 21.5 and 12.1 at 1,024 rows, 39.6 and 22.0 at 2,048. At 512 rows the
/// two were equal.
///
/// **This server keeps q, k and v, and o twice**, 4.1 GB on each GPU, for the small-batch kernel in
/// steps of up to four rows. MEASURED on one MI210, all products of 62 layers in the step's order,
/// with the norms and the activation between them: 22.1, 22.4, 23.4 and 24.0 ms at 1 to 4 rows,
/// against 24.4, 24.5, 24.9 and 24.9 with the library alone, whose products leave nothing in the
/// GPU's caches of what the next kernels need.
const WITHOUT_PICTURE: Chosen = H5376_TEXT_ONLY.chosen(KernelChoice {
    classes: &in_order::<{ TEXT_SIZES.len() + 1 }>(TEXT_SIZES, &[of(32, 192)]),
    preferences: &[
        ("g3_tp2_attention_pairs", to(24)),
        ("g3_tp2_attention_unified_and_pair", to(32)),
        ("g3_tp2_attention_pairs_of_several_rows", to(48)),
        ("g3_tp2_attention_unified", to(512)),
        ("g3_tp2_attention_unified_wide", BatchBucketRange::ANY),
        (QKV_SMALL, BatchBucketRange::ANY),
        (O_SMALL, BatchBucketRange::ANY),
        (QKV, BatchBucketRange::ANY),
        (O, BatchBucketRange::ANY),
        (DOWN, BatchBucketRange::ANY),
    ],
});

/// The kernels for batches in which some token stands for a row of a picture. A picture has 256
/// rows, all in one batch. The smallest size takes a picture with a short question beside one row
/// of each other running request, and that of 384 rows one with a longer question, which left some
/// 150 rows empty in the step of 512. The sizes of 576 and 704 rows take two pictures with a
/// question, which left some 460 rows empty in the step of 1,024. A batch without a picture may
/// also use one of the sizes of 320, 384, 576 and 704 rows, where that leaves fewer rows empty.
/// None has draft tokens.
const WITH_PICTURE: Chosen = H5376_PLACES.chosen(KernelChoice {
    classes: &[
        of(32, 320),
        of(32, 384),
        of(32, 512),
        of(32, 576),
        of(32, 704),
        of(32, 1_024),
        of(32, 2_048),
    ],
    preferences: &[],
});

/// The kernels of the text's plans.
#[must_use]
pub fn text() -> KernelCatalogWire {
    TEXT.catalog()
}

/// The kernels of the target with pictures, for batches without one.
#[must_use]
pub fn without_picture() -> KernelCatalogWire {
    WITHOUT_PICTURE.catalog()
}

/// The same for batches with a picture.
#[must_use]
pub fn with_picture() -> KernelCatalogWire {
    WITH_PICTURE.catalog()
}

#[cfg(test)]
#[path = "tests/kernels.rs"]
mod tests;
