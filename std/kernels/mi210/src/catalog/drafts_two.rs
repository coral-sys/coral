//! **The same as `catalog/drafts.rs` on two GPUs**, each of which computes half of what can be cut.
use super::blocks::blocks;
use super::choice::{
    all, alternative, at_any, one_row_each, several_rows, Kernel, KernelList, Operation,
};
use super::drafts::{REQUESTS, ROWS_EACH};
use super::served::Numbers;
use super::{kv_write_row, pfx_row, rotary_row, split_row, uattn_row};
use crate::contracts::paged::attention::{mixed_ck, mixed_kv, split_kv_rows};
use crate::contracts::products::matmul::{
    matmul1, matmul1_by_input, matmul2_by_input, matmul3_by_input,
};
use crate::contracts::products::skinny::{skinny1, skinny2, skinny3, WV_1_TO_4};
use crate::contracts::rows::add_norm::add_norm_split;
use crate::contracts::rows::collective::{head_join, sum_join, word_join};
use crate::contracts::rows::embed::embed;
use crate::contracts::rows::feed_token::feed;
use crate::contracts::rows::gated_act::gated_act;
use crate::contracts::rows::head_rows::head_rows;
use crate::contracts::rows::norm::norm;
use crate::contracts::rows::rope_rows::rope;
use crate::contracts::rows::sample::sampler;
use crate::picks::*;
use crate::places::{COPY, HALF_OUT, HALF_SUM, WHOLE};
use crate::pools::{in_range32, MOST_PAGES};
use coral_plan_schema::contract_entry::EntryPlace;
use coral_plan_schema::family::BuildTokens::{OfPicks, OfTokens};
use coral_plan_schema::family::{BatchBucketRange, KernelFamily};

/// One launch over both GPUs, each for itself, and half of the outputs on each.
const BOTH: EntryPlace = EntryPlace {
    buckets: &[],
    part: WHOLE,
};
const EACH: EntryPlace = EntryPlace {
    buckets: &[],
    part: COPY,
};
const HALF: EntryPlace = EntryPlace {
    buckets: &[],
    part: HALF_OUT,
};

/// The entries of the kept picks: as many as a step gives tokens.
const KEPT: usize = REQUESTS * ROWS_EACH;

// The variants that this list uses, by their places in the tables of `contracts::paged::attention`:
// each for 16 query heads and 4 key-value heads, the half of Llama's that one GPU computes.
/// Of `split_kv`, a row for each request.
const SPLIT_64_SEGMENTS: usize = 2;
const SPLIT_32_SEGMENTS: usize = 3;
const SPLIT_16_SEGMENTS: usize = 4;
/// Of `split_kv_rows`, where a request may have several rows.
const ROWS_SPLIT_16_SEGMENTS: usize = 2;
const ROWS_SPLIT_64_SEGMENTS: usize = 4;
const ROWS_SPLIT_32_SEGMENTS: usize = 5;
/// Of `uattn`, the unified kernel: with 16 query rows a block, which are 4 rows of a step, and with
/// 128, which are 32.
const UNIFIED: usize = 1;
const UNIFIED_WIDE_BLOCKS: usize = 6;
/// Of `rotary_qk`, the rotary turn.
const ROTARY_HALF: usize = 1;

/// The attention: vLLM's prefix kernel, its split pair with 64, 32 and 16 segments a request for a
/// row a request, the same three where a request may have several, two contracts in which the rows
/// of the answers go by the pair with 16 and those of the prompts by another kernel, up to their
/// last full page by AMD's paged attention or all by the unified kernel, and the unified kernel
/// alone, with 128 query rows a block and with 16.
const ATTENTION: Operation = Operation {
    part: HALF_OUT,
    kernels: &[
        alternative(
            "prefix",
            BatchBucketRange::ANY,
            served!(&[], None, |n| pfx_row(n, 1, MOST_PAGES)),
        ),
        alternative(
            "pair of 64",
            BatchBucketRange::A_TOKEN_A_REQUEST,
            served!(&[], None, |n| split_row(n, SPLIT_64_SEGMENTS)),
        ),
        alternative(
            "pair of 32",
            BatchBucketRange::A_TOKEN_A_REQUEST,
            served!(&[], None, |n| split_row(n, SPLIT_32_SEGMENTS)),
        ),
        alternative(
            "pair of 16",
            BatchBucketRange::A_TOKEN_A_REQUEST,
            served!(&[], None, |n| split_row(n, SPLIT_16_SEGMENTS)),
        ),
        // Its buffer of parts grows with rows and segments: past 4,095 rows its kernel cannot reach
        // the end.
        alternative(
            "pair of several rows, 64 segments",
            BatchBucketRange::ANY.with_tokens(1, 2_432),
            served!(&[], None, |n| pair_of_rows(n, ROWS_SPLIT_64_SEGMENTS)),
        ),
        alternative(
            "pair of several rows, 32 segments",
            BatchBucketRange::ANY,
            served!(&[], None, |n| pair_of_rows(n, ROWS_SPLIT_32_SEGMENTS)),
        ),
        alternative(
            "pair of several rows",
            BatchBucketRange::ANY,
            served!(&[], None, |n| pair_of_rows(n, ROWS_SPLIT_16_SEGMENTS)),
        ),
        // AMD's paged attention, a block of which takes 128 rows.
        alternative(
            "prompts by AMD's kernel",
            BatchBucketRange::ANY.with_tokens(128, u64::MAX),
            served!(&[], None, |n| by_amd(n)),
        ),
        // Its contract asks for as many rows as a block of the unified kernel takes, 128 query
        // rows, which are 32 of a step.
        alternative(
            "decode_prefill_split",
            BatchBucketRange::ANY.with_tokens(32, u64::MAX),
            served!(&[], None, |n| decode_prefill_split(n)),
        ),
        alternative(
            "unified, wide blocks",
            BatchBucketRange::ANY,
            served!(&[], None, |n| uattn_row(n, UNIFIED_WIDE_BLOCKS)),
        ),
        alternative(
            "unified",
            BatchBucketRange::ANY,
            served!(&[], None, |n| uattn_row(n, UNIFIED)),
        ),
    ],
};

/// The products of a layer: by the library from five rows on, with their weights stored a row for
/// each input; to four rows by the small-batch kernel, on a second copy as the file has it.
const QKV: &KernelFamily<2> = &at_any(
    HALF_OUT,
    [
        ("small", OfTokens(WV_1_TO_4)),
        ("library", OfTokens(LT_L31_TP2_QKV)),
    ],
);
const O: &KernelFamily<2> = &at_any(
    HALF_SUM,
    [
        ("small", OfTokens(WV_1_TO_4)),
        ("library", OfTokens(LT_L31_TP2_O)),
    ],
);
const GATE_UP: &KernelFamily<2> = &at_any(
    HALF_OUT,
    [
        ("small", OfTokens(WV_1_TO_4)),
        ("library", OfTokens(LT_L31_TP2_GATE_UP)),
    ],
);
const DOWN: &KernelFamily<2> = &at_any(
    HALF_SUM,
    [
        ("small", OfTokens(WV_1_TO_4)),
        ("library", OfTokens(LT_L31_TP2_DOWN)),
    ],
);
const HEAD: &KernelFamily<2> = &at_any(
    HALF_OUT,
    [
        ("small", OfTokens(WV_BY_ROWS)),
        ("library", OfTokens(LT_L31_TP2_HEAD)),
    ],
);
const HEAD_EMITTING: &KernelFamily<1> = &at_any(HALF_OUT, [("library", OfPicks(LT_L31_TP2_HEAD))]);

/// Variant `variant` of the split pair where a request may have several rows.
fn pair_of_rows(
    n: &Numbers<'_, '_>,
    variant: usize,
) -> Result<split_kv_rows::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let variant = in_range32(
        |most| {
            let blocks = blocks(split_kv_rows::LAUNCHES, variant, rows, reqs);
            split_kv_rows::variant(
                variant, live, rows, requests, reqs, pages, most, slots, blocks,
            )
        },
        |r| r.S,
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// The answers' rows by the split pair and the prompts' by the unified kernel with 128 query rows a
/// block, in one contract.
fn decode_prefill_split(n: &Numbers<'_, '_>) -> Result<mixed_kv::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let variant = in_range32(
        |most| mixed_kv::variant(0, live, rows, requests, reqs, pages, most, slots),
        |r| r.S,
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// The most pages of a store that AMD's kernel reads: its places are 32-bit words.
pub(super) const CK_PAGES: usize = 65_535;

/// The rows behind each request's last full page by the split pair, those of the answers among
/// them, and the prompts' other rows by AMD's paged attention, 128 rows of one head a block, in one
/// contract.
fn by_amd(n: &Numbers<'_, '_>) -> Result<mixed_ck::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let variant = mixed_ck::variant(0, live, rows, requests, reqs, pages, CK_PAGES, slots)?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// Variant `$variant` of a contract by the rows of the step alone.
macro_rules! by_rows {
    ($place:expr, $contract:ident, $variant:literal) => {
        served!(&[$place], None, |n| {
            let (live, rows) = n.live("ROWS")?;
            $contract::variant($variant, live, rows)
        })
    };
}

/// Variant `$nth` of a contract of one weight: on every token, or on the gathered ones (`$picked`).
macro_rules! one {
    ($n:ident, $contract:ident, $nth:literal, $picked:literal) => {{
        let (live, most) = $n.live(if $picked { "PICKS" } else { "ROWS" })?;
        $contract::variant($nth, live, most, $n.param("rows")?)
    }};
}

/// Variant `$nth` of a contract by the rows alone.
macro_rules! several {
    ($n:ident, $contract:ident, $nth:literal) => {{
        let (live, most) = $n.live("ROWS")?;
        $contract::variant($nth, live, most)
    }};
}

// Below the macros, which it uses.
pub mod draft_head;

/// The token that each row computes on.
const FEED: &[Kernel] = &[all(served!(&[EACH], None, |n| {
    let (live, rows) = n.live("ROWS")?;
    feed::variant(0, live, rows, n.param("prev")?, KEPT)
}))];

/// The same for a drafter that reads the table at every captured row: the token of each is one of
/// the vocabulary.
const FEED_EVERY_ROW: &[Kernel] = &[all(served!(&[EACH], None, |n| {
    let (live, rows) = n.live("ROWS")?;
    feed::variant(2, live, rows, n.param("prev")?, KEPT)
}))];

/// The rows that alone do their operations, each with the steps at which it is right, in the order
/// of a step, behind [`FEED`].
const ALONE: &[Kernel] = &[
    all(by_rows!(EACH, embed, 0)),
    all(by_rows!(EACH, rope, 0)),
    all(by_rows!(EACH, norm, 0)),
    all(by_rows!(EACH, add_norm_split, 0)),
    all(by_rows!(HALF, gated_act, 1)),
    all(served!(&[HALF], None, |n| rotary_row(n, ROTARY_HALF))),
    all(served!(&[HALF], None, |n| kv_write_row(n, 1, MOST_PAGES))),
    all(shared!(QKV, None, "lt_l31_tp2_qkv", |n| {
        "small" => several!(n, skinny3, 2),
        "library" => several!(n, matmul3_by_input, 1),
    })),
    all(shared!(O, Some(false), "lt_l31_tp2_o", |n| {
        "small" => one!(n, skinny1, 8, false),
        "library" => several!(n, matmul1_by_input, 2),
    })),
    all(shared!(GATE_UP, None, "lt_l31_tp2_gate_up", |n| {
        "small" => several!(n, skinny2, 1),
        "library" => several!(n, matmul2_by_input, 1),
    })),
    all(shared!(DOWN, Some(false), "lt_l31_tp2_down", |n| {
        "small" => one!(n, skinny1, 9, false),
        "library" => several!(n, matmul1_by_input, 3),
    })),
    several_rows(served!(&[EACH], None, |n| {
        let ((picks, most), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
        head_rows::variant(0, picks, most, live, rows)
    })),
    one_row_each(shared!(HEAD, Some(false), "lt_l31_tp2_head", |n| {
        "small" => one!(n, skinny1, 4, false),
        "library" => one!(n, matmul1, 4, false),
    })),
    several_rows(shared!(HEAD_EMITTING, Some(true), "lt_l31_tp2_head", |n| {
        "library" => one!(n, matmul1, 5, true),
    })),
    // GPU 0 samples, by a table of the picked rows in every step.
    all(served!(&[BOTH], Some(true), |n| {
        let (live, picks) = n.live("PICKS")?;
        sampler::variant(0, live, picks, n.param("rows")?)
    })),
    all(served!(&[BOTH], None, |n| {
        n.joins_its_parts()?;
        let (live, rows) = n.live("ROWS")?;
        sum_join::variant(0, live, rows)
    })),
    several_rows(served!(&[BOTH], Some(true), |n| {
        n.joins_its_parts()?;
        let (live, picks) = n.live("PICKS")?;
        head_join::variant(0, live, picks, n.param("rows")?)
    })),
    one_row_each(served!(&[BOTH], Some(false), |n| {
        n.joins_its_parts()?;
        let (live, rows) = n.live("ROWS")?;
        head_join::variant(1, live, rows, n.param("rows")?)
    })),
    // The sampled tokens on both GPUs, for a plan whose next step takes its token on the GPU and
    // whose requests give one token a step. No plan of a server does: the rule that judges draft
    // tokens has them from the host. Where every token gives a token it is one contract for all
    // classes.
    several_rows(served!(&[BOTH], Some(true), |n| {
        let (live, picks) = n.live("PICKS")?;
        word_join::variant(0, live, picks, n.param("rows")?)
    })),
    one_row_each(served!(&[BOTH], Some(false), |n| {
        let (live, _) = n.live("ROWS")?;
        word_join::variant(1, live, REQUESTS, n.param("rows")?)
    })),
];

/// The list.
pub(super) const TWO_GPUS: KernelList = KernelList {
    file: "catalog/drafts_two.rs",
    devices: 2,
    requests: REQUESTS as u64,
    alone: &[FEED, ALONE],
    operations: &[ATTENTION],
    layouts: super::by_input::layouts,
    passes: &[],
};

/// [`TWO_GPUS`] with [`FEED_EVERY_ROW`].
pub(super) const TWO_GPUS_EVERY_ROW_FED: KernelList = KernelList {
    alone: &[FEED_EVERY_ROW, ALONE],
    ..TWO_GPUS
};

#[cfg(test)]
#[path = "drafts_two_tests.rs"]
mod tests;
