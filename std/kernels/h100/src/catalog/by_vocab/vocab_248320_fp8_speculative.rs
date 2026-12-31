//! A vocabulary of 248,320 tokens on one H100, for an application that tries draft tokens on
//! Qwen3.6-35B-A3B's FP8 checkpoint. A step with four rows for each request, of which one may have
//! up to nine for its last token and its draft tokens, has kernels of its own for the recurrent
//! layers, which keep a state after each draft token, and for the attention; the others, prompts in
//! pieces and a token of each request, have those of [`vocab_248320_fp8`]. The application names
//! the step sizes, and says which kernel runs where several are right.
//!
//! The store of states is this model's own with draft tokens, so what reads or writes one has rows
//! of its own at every size. A draft token may be rejected, so no step writes a state over the one
//! that it began with: a token of each request takes the pair that leaves the old one.
use super::*;
use crate::contracts::paged::flash_split::parts;
use crate::places::{
    DRAFT_ATTENTION, DRAFT_DELTA_RULE, EMITTING_AND_PIECES, FP8_ATTENTION, FP8_BESIDE, FP8_NORM,
    ONE_GPU, ONE_GPU_DECODE,
};

// The state after each token of a request, any of which may be the last that counts.
entries_of!(
    conv_drafts,
    crate::contracts::rows::recurrent_drafts::conv_drafts_step,
    for c: KernelChoice<'_>,
    [0, None, [ONE_GPU.among(c)], "conv_drafts"],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        contract::variant(variant, live, rows, requests, most)
    }
);
entries_of!(
    gated_delta_drafts,
    crate::contracts::rows::recurrent_drafts::gated_delta_drafts_step,
    for c: KernelChoice<'_>,
    [
        1, None, [EntrySteps::kernel(DRAFT_DELTA_RULE, "gated_delta_drafts_2").among(c)], "gated_delta_drafts_2";
        2, None, [EntrySteps::kernel(DRAFT_DELTA_RULE, "gated_delta_drafts_4").among(c)], "gated_delta_drafts_4";
        0, None, [EntrySteps::kernel(DRAFT_DELTA_RULE, "gated_delta_drafts_32").among(c)], "gated_delta_drafts_32"
    ],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        contract::variant(variant, live, rows, requests, most)
    }
);
// A token of each request, which leaves the old state, and pieces of prompts: the plain server's
// texts for this store.
entries_of!(
    conv_step,
    crate::contracts::rows::recurrent_step::conv_step,
    for c: KernelChoice<'_>,
    [1, None, [ONE_GPU_DECODE.among(c)]],
    |at, variant| {
        let (live, most) = at.live("ROWS")?;
        contract::variant(variant, live, most)
    }
);
entries_of!(
    gated_delta_step,
    crate::contracts::rows::recurrent_step::gated_delta_step,
    for c: KernelChoice<'_>,
    [1, None, [ONE_GPU_DECODE.among(c)]],
    |at, variant| {
        let (live, most) = at.live("ROWS")?;
        contract::variant(variant, live, most)
    }
);
entries_of!(
    conv_runs,
    crate::contracts::rows::recurrent_runs::conv_runs_step,
    for c: KernelChoice<'_>,
    [2, None, [EntrySteps::kernel(FP8_RUNS, "pieces").among(c)], "conv_runs"],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        contract::variant(variant, live, rows, requests, most)
    }
);
entries_of!(
    gated_delta_runs,
    crate::contracts::rows::recurrent_runs::gated_delta_prompt,
    for p: PlaceAmong<'_>,
    [
        1,
        None,
        [p],
        "gated_delta_runs"
    ],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        contract::variant(variant, live, rows, requests, most)
    }
);
// Pieces of prompts beside requests with draft tokens: vLLM's two kernels, each over its own
// requests.
entries_of!(
    conv_beside,
    crate::contracts::rows::recurrent_beside::conv_words_and_runs,
    for c: KernelChoice<'_>,
    [
        0, None, [EntrySteps::kernel(FP8_BESIDE, "conv_beside").among(c)], "conv_beside";
        1, None, [EntrySteps::kernel(FP8_BESIDE, "conv_beside_4096").among(c)], "conv_beside_4096";
        2, None, [EntrySteps::kernel(FP8_BESIDE, "conv_beside_6144").among(c)], "conv_beside_6144";
        3, None, [EntrySteps::kernel(FP8_BESIDE, "conv_beside_8192").among(c)], "conv_beside_8192";
        4, None, [EntrySteps::kernel(FP8_BESIDE, "conv_beside_12288").among(c)], "conv_beside_12288";
        5, None, [EntrySteps::kernel(FP8_BESIDE, "conv_beside_16384").among(c)], "conv_beside_16384"
    ],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        contract::variant(variant, live, rows, requests, most)
    }
);
entries_of!(
    gated_delta_beside,
    crate::contracts::rows::recurrent_beside::gated_delta_drafts_and_runs,
    for c: KernelChoice<'_>,
    [
        0, None, [EntrySteps::kernel(FP8_NORM, "recurrent_norm, 1 row a block").among(c)], "gated_delta_beside_1";
        1, None, [EntrySteps::kernel(FP8_NORM, "recurrent_norm, 2 rows a block").among(c)], "gated_delta_beside_2";
        2, None, [EntrySteps::kernel(FP8_NORM, "recurrent_norm, 4 rows a block").among(c)], "gated_delta_beside_4"
    ],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        contract::variant(variant, live, rows, requests, most)
    }
);
// The attention over draft tokens, with a request's keys in up to 32 parts and one schedule a step,
// as the plain server has it for its tokens.
entries_of!(
    flash_drafts,
    crate::contracts::paged::flash_split::fa3_split,
    for c: KernelChoice<'_>,
    [
        15, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_4").among(c)], "flash_drafts_4";
        16, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_8").among(c)], "flash_drafts_8";
        17, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_16").among(c)], "flash_drafts_16";
        18, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_32").among(c)], "flash_drafts_32";
        19, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_64").among(c)], "flash_drafts_64";
        20, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_96").among(c)], "flash_drafts_96";
        21, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_128").among(c)], "flash_drafts_128"
    ],
    |at, variant| {
        let pages = all_pages(&HEADS_16_2)?;
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        let variant = contract::variant(variant, live, rows, requests, most, at.param("pages")?, pages, at.param("slots")?)?;
        if matches!(at, At::Need(_)) && variant.P != parts(rows, most, variant.S.HEADS) {
            return Err("the variant has the parts of a step of another size");
        }
        at.pool_is(&variant.S, pages)?;
        Ok(variant)
    }
);

// **The attention of the draft model's passes**: of the kept rows of a request it looks at those
// from its first one on, which the engine names (`attend_from`). The sizes are the model's own
// attention's.
entries_of!(
    passes_split,
    crate::contracts::paged::first_row::fa3_split_from,
    for c: KernelChoice<'_>,
    [
        0, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r1").among(c)];
        1, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r2").among(c)];
        2, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r3").among(c)];
        3, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r4").among(c)];
        4, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r7").among(c)];
        5, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r8").among(c)];
        6, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r16").among(c)];
        7, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r24").among(c)];
        8, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w2.r32").among(c)];
        9, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w2.r64").among(c)];
        10, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w2.r96").among(c)];
        11, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w2.r512").among(c)]
    ],
    |at, variant| {
        let pages = all_pages(&HEADS_16_2)?;
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        let variant = contract::variant(variant, live, rows, requests, most, at.param("pages")?, pages, at.param("slots")?)?;
        if matches!(at, At::Need(_)) && variant.P != parts(rows, most, variant.S.HEADS) {
            return Err("the variant has the parts of a step of another size");
        }
        at.pool_is(&variant.S, pages)?;
        Ok(variant)
    }
);
entries_of!(
    passes_drafts,
    crate::contracts::paged::first_row::fa3_split_from,
    for c: KernelChoice<'_>,
    [
        12, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_4").among(c)], "flash_drafts_4_from";
        13, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_8").among(c)], "flash_drafts_8_from";
        14, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_16").among(c)], "flash_drafts_16_from";
        15, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_32").among(c)], "flash_drafts_32_from";
        16, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_64").among(c)], "flash_drafts_64_from";
        17, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_96").among(c)], "flash_drafts_96_from";
        18, None, [EntrySteps::kernel(DRAFT_ATTENTION, "flash_drafts_128").among(c)], "flash_drafts_128_from"
    ],
    |at, variant| {
        let pages = all_pages(&HEADS_16_2)?;
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        let variant = contract::variant(variant, live, rows, requests, most, at.param("pages")?, pages, at.param("slots")?)?;
        if matches!(at, At::Need(_)) && variant.P != parts(rows, most, variant.S.HEADS) {
            return Err("the variant has the parts of a step of another size");
        }
        at.pool_is(&variant.S, pages)?;
        Ok(variant)
    }
);

// The head where each of more than 32 rows gives a word: the FP8 server's own list of its builds
// ends at 32, the 16-bit one's goes on.
product!(logits_of_many, for c: KernelChoice<'_>, 8, true, ONE_GPU.among(c), "lt_q36_head");

// What the draft model (`mtp.*`) has beside the model's own kernels: what each pass starts from,
// with the 16-bit product `mtp.fc` in it, and the token of a later pass. The first asks a token of
// the vocabulary in every captured row, and of the texts of `feed` for this vocabulary the fourth
// alone says that.
by_rows!(draft_start, crate::contracts::rows::draft_input::mtp_in_fc, for c: KernelChoice<'_>, 0, ONE_GPU.among(c),
    "mtp_in_fc"
);
entries_of!(
    feed_every_row,
    crate::contracts::rows::feed_token::feed,
    for c: KernelChoice<'_>,
    [3, None, [ONE_GPU_DECODE.among(c)], "feed_word_every_row"],
    |at, variant| {
        let (live, rows) = at.live("ROWS")?;
        contract::variant(
            variant,
            live,
            rows,
            at.param("prev")?,
            KEPT_PICKS,
        )
    }
);

// The head of a pass: the drafter's own copy of the output matrix in FP8, for the rows that give a
// token and where every token does. The model's steps keep the 16-bit one.
entries_of!(
    fp8_head,
    crate::contracts::products::fp8_head::fp8_head,
    for c: KernelChoice<'_>,
    [0, Some(true), [EMITTING_AND_PIECES.among(c)], "fp8_head"],
    |at, variant| {
        let (emitted, most) = at.picked(true)?;
        contract::variant(variant, emitted, most, at.param("rows")?)
    }
);
entries_of!(
    every_fp8_head,
    crate::contracts::products::fp8_head::fp8_head,
    for c: KernelChoice<'_>,
    [1, Some(false), [ONE_GPU_DECODE.among(c)], "fp8_head"],
    |at, variant| {
        let (emitted, most) = at.picked(false)?;
        contract::variant(variant, emitted, most, at.param("rows")?)
    }
);

// The token of a pass: the first of the largest logits, by a pick table and where every token gives
// a draft token.
entries_of!(
    draft_token,
    crate::contracts::rows::sample::first_largest,
    for c: KernelChoice<'_>,
    [0, Some(true), [EMITTING_AND_PIECES.among(c)]],
    |at, variant| {
        let (emitted, picks) = at.picked(true)?;
        contract::variant(variant, emitted, picks, at.param("rows")?)
    }
);
entries_of!(
    every_draft_token,
    crate::contracts::rows::sample::first_largest,
    for c: KernelChoice<'_>,
    [1, Some(false), [ONE_GPU_DECODE.among(c)]],
    |at, variant| {
        let (emitted, picks) = at.picked(false)?;
        contract::variant(variant, emitted, picks, at.param("rows")?)
    }
);
