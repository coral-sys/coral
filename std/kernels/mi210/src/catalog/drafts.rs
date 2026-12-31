//! **The kernels of a dense model of width 4,096 on one GPU**, whose requests may have draft
//! tokens, and the steps at which each is right: those of a row a request, those in which a request
//! has several rows that each give a token, its last one and its draft tokens, and prompts. Which
//! step sizes there are, and which attention runs at each, is the target's to say
//! ([`super::KernelChoice`]). Two GPUs have a list of their own, `drafts_two.rs`.
use super::blocks::blocks;
use super::choice::{
    all, alternative, at_any, one_row_each, several_rows, Kernel, KernelList, Operation,
};
use super::served::Numbers;
use crate::contracts::paged::attention::{split_kv, split_kv_rows, uattn};
use crate::contracts::paged::{kv_write::kv_write, prefix::pfx_fwd, rotary::rotary_qk};
use crate::contracts::products::matmul::{matmul1, matmul2, matmul3};
use crate::contracts::products::skinny::{skinny1, skinny2, skinny3, WV_BY_ROWS_1_2};
use crate::contracts::rows::add_norm::add_norm_split;
use crate::contracts::rows::embed::embed;
use crate::contracts::rows::feed_token::feed;
use crate::contracts::rows::gated_act::gated_act;
use crate::contracts::rows::head_rows::head_rows;
use crate::contracts::rows::norm::norm;
use crate::contracts::rows::rope_rows::rope;
use crate::contracts::rows::sample::sampler;
use crate::picks::*;
use crate::places::WHOLE;
use crate::pools::{in_range32, page_count, MOST_PAGES};
use coral_plan_schema::contract_entry::EntryPlace;
use coral_plan_schema::family::BuildTokens::{OfPicks, OfTokens};
use coral_plan_schema::family::{BatchBucketRange, KernelFamily};

/// The most rows of a request that each give a token: its last token and its draft tokens.
pub(super) const ROWS_EACH: usize = 6;

/// The most requests of a step.
pub(super) const REQUESTS: usize = 32;

/// The entries of the kept picks: as many as a step gives tokens.
const KEPT: usize = REQUESTS * ROWS_EACH;

const EVERY: EntryPlace = EntryPlace {
    buckets: &[],
    part: WHOLE,
};

/// The attention.
const ATTENTION: Operation = Operation {
    part: WHOLE,
    kernels: &[
        // vLLM's split pair with 32 segments a request, for a row a request, and with 16.
        alternative(
            "pair of 32",
            BatchBucketRange::A_TOKEN_A_REQUEST,
            served!(&[], None, |n| split_attention(n, 0)),
        ),
        alternative(
            "pair of 16",
            BatchBucketRange::A_TOKEN_A_REQUEST,
            served!(&[], None, |n| split_attention(n, 1)),
        ),
        // vLLM's prefix kernel. It is right for several requests, and slow there: its grid has as
        // many as the step size, most of them empty.
        alternative(
            "prefix",
            BatchBucketRange::ANY,
            served!(&[], None, |n| first_piece(n)),
        ),
        // The split pair where a request may have several rows.
        alternative(
            "pair of several rows",
            BatchBucketRange::ANY,
            served!(&[], None, |n| pair_of_rows(n)),
        ),
        // The unified kernel with 128 query rows a block, and with 16.
        alternative(
            "unified, wide blocks",
            BatchBucketRange::ANY,
            served!(&[], None, |n| unified(n, 5)),
        ),
        alternative(
            "unified",
            BatchBucketRange::ANY,
            served!(&[], None, |n| unified(n, 0)),
        ),
    ],
};

const QKV: &KernelFamily<2> = &at_any(
    WHOLE,
    [
        ("small", OfTokens(WV_BY_ROWS)),
        ("library", OfTokens(LT_L31_TP1_QKV)),
    ],
);
const O: &KernelFamily<2> = &at_any(
    WHOLE,
    [
        ("small", OfTokens(WV_BY_ROWS)),
        ("library", OfTokens(LT_L31_TP1_O)),
    ],
);
const GATE_UP: &KernelFamily<2> = &at_any(
    WHOLE,
    [
        ("small", OfTokens(WV_BY_ROWS)),
        ("library", OfTokens(LT_L31_TP1_GATE_UP)),
    ],
);
const DOWN: &KernelFamily<2> = &at_any(
    WHOLE,
    [
        ("small", OfTokens(WV_BY_ROWS_1_2)),
        ("library", OfTokens(LT_L31_TP1_DOWN)),
    ],
);
const HEAD: &KernelFamily<2> = &at_any(
    WHOLE,
    [
        ("small", OfTokens(WV_BY_ROWS)),
        ("library", OfTokens(LT_L31_TP1_HEAD)),
    ],
);
/// The small-batch kernel takes one gathered row, and a request here may have several.
const HEAD_EMITTING: &KernelFamily<1> = &at_any(WHOLE, [("library", OfPicks(LT_L31_TP1_HEAD))]);

/// The variant `$row` of a contract over the pool, from the live rows and requests, the pages and
/// the slots. Refused where the plan's pool has another page.
macro_rules! paged {
    ($n:ident, |$live:ident, $rows:ident, $requests:ident, $reqs:ident, $pages:ident, $slots:ident| $variant:expr) => {{
        let (($live, $rows), ($requests, $reqs)) = ($n.live("ROWS")?, $n.live("REQS")?);
        let ($pages, $slots) = ($n.param("pages")?, $n.param("slots")?);
        let variant = $variant?;
        $n.page_row(&[variant.S.PAGE_BYTES as u64])?;
        Ok(variant)
    }};
}

fn unified(n: &Numbers<'_, '_>, variant: usize) -> Result<uattn::Variant, &'static str> {
    paged!(n, |live, rows, requests, reqs, pages, slots| in_range32(
        |most| uattn::variant(variant, live, rows, requests, reqs, pages, most, slots),
        |r| r.S
    ))
}

fn split_attention(n: &Numbers<'_, '_>, variant: usize) -> Result<split_kv::Variant, &'static str> {
    paged!(n, |live, rows, requests, _reqs, pages, slots| in_range32(
        |most| {
            let blocks = blocks(split_kv::LAUNCHES, variant, rows, rows);
            split_kv::variant(variant, live, rows, requests, pages, most, slots, blocks)
        },
        |r| r.S
    ))
}

fn pair_of_rows(n: &Numbers<'_, '_>) -> Result<split_kv_rows::Variant, &'static str> {
    paged!(n, |live, rows, requests, reqs, pages, slots| in_range32(
        |most| {
            let blocks = blocks(split_kv_rows::LAUNCHES, 1, rows, reqs);
            split_kv_rows::variant(1, live, rows, requests, reqs, pages, most, slots, blocks)
        },
        |r| r.S
    ))
}

fn write(n: &Numbers<'_, '_>) -> Result<kv_write::Variant, &'static str> {
    let most = page_count(MOST_PAGES)?;
    paged!(n, |live, rows, requests, reqs, pages, slots| {
        kv_write::variant(0, live, rows, requests, reqs, pages, most, slots)
    })
}

fn first_piece(n: &Numbers<'_, '_>) -> Result<pfx_fwd::Variant, &'static str> {
    let most = page_count(MOST_PAGES)?;
    paged!(n, |live, rows, requests, reqs, pages, slots| {
        pfx_fwd::variant(0, live, rows, requests, reqs, pages, most, slots)
    })
}

/// Row 0 of a contract by the rows of the step alone.
macro_rules! by_rows {
    ($contract:ident) => {
        served!(&[EVERY], None, |n| {
            let (live, rows) = n.live("ROWS")?;
            $contract::variant(0, live, rows)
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

/// Row 0 of a contract of several weights.
macro_rules! several {
    ($n:ident, $contract:ident) => {{
        let (live, most) = $n.live("ROWS")?;
        $contract::variant(0, live, most)
    }};
}

/// The rows that alone do their operations, each with the steps at which it is right, in the order
/// of a step.
const ALONE: &[Kernel] = &[
    all(served!(&[EVERY], None, |n| {
        let (live, rows) = n.live("ROWS")?;
        feed::variant(0, live, rows, n.param("prev")?, KEPT)
    })),
    all(by_rows!(embed)),
    all(by_rows!(rope)),
    all(by_rows!(norm)),
    all(by_rows!(add_norm_split)),
    all(by_rows!(gated_act)),
    all(by_rows!(rotary_qk)),
    all(served!(&[EVERY], None, |n| write(n))),
    all(shared!(QKV, None, "lt_l31_tp1_qkv", |n| {
        "small" => several!(n, skinny3),
        "library" => several!(n, matmul3),
    })),
    all(shared!(O, Some(false), "lt_l31_tp1_o", |n| {
        "small" => one!(n, skinny1, 0, false),
        "library" => one!(n, matmul1, 0, false),
    })),
    all(shared!(GATE_UP, None, "lt_l31_tp1_gate_up", |n| {
        "small" => several!(n, skinny2),
        "library" => several!(n, matmul2),
    })),
    all(shared!(DOWN, Some(false), "lt_l31_tp1_down", |n| {
        "small" => one!(n, skinny1, 1, false),
        "library" => one!(n, matmul1, 1, false),
    })),
    several_rows(served!(&[EVERY], None, |n| {
        let ((picks, most), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
        head_rows::variant(0, picks, most, live, rows)
    })),
    one_row_each(shared!(HEAD, Some(false), "lt_l31_tp1_head", |n| {
        "small" => one!(n, skinny1, 2, false),
        "library" => one!(n, matmul1, 2, false),
    })),
    several_rows(shared!(HEAD_EMITTING, Some(true), "lt_l31_tp1_head", |n| {
        "library" => one!(n, matmul1, 3, true),
    })),
    several_rows(served!(&[EVERY], Some(true), |n| {
        let (live, picks) = n.live("PICKS")?;
        sampler::variant(0, live, picks, n.param("rows")?)
    })),
    one_row_each(served!(&[EVERY], Some(false), |n| {
        let (live, rows) = n.live("ROWS")?;
        sampler::variant(1, live, rows, n.param("rows")?)
    })),
];

/// The list.
pub(super) const ONE_GPU: KernelList = KernelList {
    file: "catalog/drafts.rs",
    devices: 1,
    requests: REQUESTS as u64,
    alone: &[ALONE],
    operations: &[ATTENTION],
    layouts: Vec::new,
    passes: &[],
};

#[cfg(test)]
#[path = "drafts_tests.rs"]
mod tests;
