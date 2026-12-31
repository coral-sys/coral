//! **The kernels at width 5,376 on two GPUs**, for a model with a store of its own for the
//! sliding-window layers, whose old pages can go, and the steps at which each is right: those of
//! one row a request, those in which a request may have several, or both. Which step sizes there
//! are, and which kernel runs at each where several are right, is the target's to say
//! ([`super::KernelChoice`]). [`super::picture`] has the lists of a model with pictures, which
//! share most of this one.
//!
//! It is a value of its own beside [`super::catalog`], since a catalog has one list of classes for
//! a number of GPUs.
//!
//! A variant is found by its sizes and never by its number ([`only`]): the numbers of a contract's
//! variants move when another is put in before them.
use super::blocks::blocks;
use super::choice::{
    all, at_any, by_builds, entry, one_row_each, several_rows, Kernel, KernelList, Operation,
};
use super::drafts_two::CK_PAGES;
use super::served::{Numbers, Row, Served};
use coral_plan_contract_builders::Builds;
use std::ops::Deref;
use crate::contracts::paged::attention::{mixed_ck, split_kv, split_kv_rows, uattn};
use crate::contracts::paged::attention_slid::{split_kv_rows_slid, split_kv_slid, uattn_slid};
use crate::contracts::paged::kv_write::kv_write;
use crate::contracts::paged::kv_write_slid::kv_write_slid;
use crate::contracts::products::by_input::{few_rows1_by_input, few_rows3_by_input, FEW_ROWS};
use crate::contracts::products::matmul::{
    matmul1, matmul1_by_input, matmul2_by_input, matmul3_by_input,
};
use crate::contracts::products::skinny::{skinny1, skinny3, WV_1_TO_4, WV_WIDE};
use crate::contracts::rows::collective::{head_join, sum_join, word_join};
use crate::contracts::rows::embed::embed_rows;
use crate::contracts::rows::embed_scaled::scale_rows;
use crate::contracts::rows::feed_token::feed;
use crate::contracts::rows::gated_gelu::gated_gelu;
use crate::contracts::rows::head_rows::head_rows;
use crate::contracts::rows::norm_generated::{
    norm_add_norm_add_norm_generated, norm_of_add_norm_generated,
};
use crate::contracts::rows::norm_plus_one::norm_plus_one;
use crate::contracts::rows::rotary_normed::rotary_normed_qk;
use crate::contracts::rows::sample::sampler;
use crate::picks::{LT_G3_TP2_DOWN, LT_G3_TP2_GATE_UP, LT_G3_TP2_HEAD, LT_G3_TP2_O, LT_G3_TP2_QKV};
use crate::places::{COPY, HALF_OUT, HALF_SUM};
use crate::pools::{in_range32, HEADS_16_8, MOST_PAGES};
use coral_plan_schema::contract_entry::EntryPlace;
use coral_plan_schema::family::BuildTokens::{OfPicks, OfTokens};
use coral_plan_schema::family::{BatchBucketRange, KernelFamily, KernelApplicability};
use coral_plan_schema::kernel::*;

/// The width of the model, of its MLP on one GPU, of its logits there and of q, and of k and v
/// each.
const WIDTH: usize = 5_376;
const MLP: usize = 10_752;
const LOGITS: usize = 131_104;
const Q: usize = HEADS_16_8.Q;
const KV: usize = HEADS_16_8.KV;
/// The rows of the embedding.
const VOCAB: usize = 2 * LOGITS;
/// The most requests of a step, each of which leaves a token for the next one.
const KEPT: usize = 32;
/// How many of the last positions a layer with a window sees.
pub(super) const WINDOW: usize = 1_024;

const fn at(part: PartPatternWire) -> EntryPlace {
    EntryPlace { buckets: &[], part }
}

/// One launch over both ranks, or on the rank that has the value; each rank for itself; half of the
/// outputs a rank; half of the sum a rank.
const BOTH: EntryPlace = at(PartPatternWire::Whole);
pub(super) const EACH: EntryPlace = at(COPY);
pub(super) const HALVES: EntryPlace = at(HALF_OUT);
/// One rank's part of a sum that a joint launch makes.
const SUMMED: EntryPlace = at(HALF_SUM);

/// The split pair over the whole chat: one contract where a request has one token, and one where it
/// may have several.
const PAIR_WHOLE: &KernelFamily<2> = &KernelFamily::among(
    &[],
    HALF_OUT,
    [
        KernelApplicability::always("pair", BatchBucketRange::A_TOKEN_A_REQUEST),
        KernelApplicability::always("pair of several rows", BatchBucketRange::ANY),
    ],
);

/// Two products of a layer, each named after its entry, by the library: their weights are stored a
/// row for each input.
const GATE_UP: &KernelFamily<1> = &at_any(HALF_OUT, [("library", OfTokens(LT_G3_TP2_GATE_UP))]);
/// The head's weight is stored a row for each output: which rows the small-batch kernel and the
/// library take, their lists of builds say.
const HEAD: &KernelFamily<2> = &at_any(
    HALF_OUT,
    [
        ("small", OfTokens(WV_WIDE)),
        ("library", OfTokens(LT_G3_TP2_HEAD)),
    ],
);
/// The gathered rows go to the library's builds alone.
const HEAD_EMITTING: &KernelFamily<1> = &at_any(HALF_OUT, [("library", OfPicks(LT_G3_TP2_HEAD))]);

/// The only row that `is` takes of the first `most` of a contract; `variant` gives one by its
/// number. Refused: none, and two. Of none the reason is what a row was refused for, if that is
/// another than that no build takes so many rows. `is` sees the row alone, so that it cannot ask
/// what the whole contract says: a plan asks this for each of its units, and to make a contract is
/// dear.
fn only<V: Deref>(
    most: usize,
    variant: impl Fn(usize) -> Result<V, &'static str>,
    is: impl Fn(&V::Target) -> bool,
) -> Result<V, &'static str> {
    let (mut found, mut why) = (None, None);
    for row in (0..most).map(variant) {
        match row {
            Ok(row) if !is(&row) => {}
            Ok(_) if found.is_some() => return Err("two rows of the contract have these sizes"),
            Ok(row) => found = Some(row),
            Err(NO_BUILD) => {}
            Err(other) => why = why.or(Some(other)),
        }
    }
    found
        .ok_or(why.unwrap_or("no row of the contract has these sizes and a build for so many rows"))
}

/// Whether a launch of a row is given the build `name`, and no list to choose from.
fn named(of: Builds, name: &str) -> bool {
    matches!(of, Builds::One(build) if build.entry == name)
}

/// The variant of `$contract` for which `$is` holds, at the live counts and parameters `$at`. A
/// contract has no more rows than lists of builds.
macro_rules! variant {
    ($contract:ident($($at:expr),+), |$variant:ident| $is:expr) => {
        only($contract::LAUNCHES.len(), |n| $contract::variant(n, $($at),+), |$variant| $is)
    };
}

/// A served row whose live count is the rows of the step alone.
macro_rules! by_rows {
    ($places:expr, $contract:ident, |$variant:ident| $is:expr) => {
        served!($places, None, |n| {
            let (live, rows) = n.live("ROWS")?;
            variant!($contract(live, rows), |$variant| $is)
        })
    };
}

/// The variant of a contract that can run on the picks, `$picked`, and on every token.
macro_rules! picks {
    ($n:ident, $contract:ident, $picked:literal, |$variant:ident| $is:expr) => {{
        let (live, most) = $n.live(if $picked { "PICKS" } else { "ROWS" })?;
        let rows = $n.param("rows")?;
        variant!($contract(live, most, rows), |$variant| $variant.PICKED
            == $picked
            && $is)
    }};
}

/// A served variant that runs on the picks, `$picked`, or on every token.
macro_rules! by_picks {
    ($places:expr, $picked:literal, $contract:ident, |$variant:ident| $is:expr) => {
        served!($places, Some($picked), |n| picks!(
            n,
            $contract,
            $picked,
            |$variant| $is
        ))
    };
}

/// The variant of a product of one weight, `$inner` by `$out`.
macro_rules! one {
    ($n:ident, $contract:ident, $inner:expr, $out:expr, $picked:literal) => {
        picks!($n, $contract, $picked, |r| (r.K, r.N0) == ($inner, $out))
    };
}

/// The variant of a product of two weights, or of three, by the sizes that it names.
macro_rules! several {
    ($n:ident, $contract:ident, |$variant:ident| $is:expr) => {{
        let (live, most) = $n.live("ROWS")?;
        variant!($contract(live, most), |$variant| $is)
    }};
}

/// The builds with 128 rows a block of [`unified`] and of [`unified_slid`].
pub(super) const IN_WIDE_BLOCKS: &str = "uattn_bf16_qh16_kvh8_d128_p16_m128";
pub(super) const SLID_IN_WIDE_BLOCKS: &str = "uattn_bf16_qh16_kvh8_d128_p16_w1024_r32_m128";

/// The unified attention over the whole request. Refused where the plan's pool has another page.
pub(super) fn unified(n: &Numbers<'_, '_>) -> Result<uattn::Variant, &'static str> {
    unified_as(n, "uattn_bf16_qh16_kvh8_d128_p16")
}

/// [`unified`] in the build `build`: there are two of this size, which differ in the rows of a
/// block.
pub(super) fn unified_as(n: &Numbers<'_, '_>, build: &str) -> Result<uattn::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let variant = variant!(
        uattn(live, rows, requests, reqs, pages, MOST_PAGES, slots),
        |r| { (r.S, r.WINDOW) == (HEADS_16_8, 0) && named(r.binary, build) }
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// Both kernels in one step, the prompts' full pages by AMD's paged attention and the other rows by
/// the split pair, as [`unified`]. It reads no more than [`CK_PAGES`] pages.
fn mixed(n: &Numbers<'_, '_>) -> Result<mixed_ck::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let variant = variant!(
        mixed_ck(live, rows, requests, reqs, pages, CK_PAGES, slots),
        |r| { (r.S, r.WINDOW) == (HEADS_16_8, 0) }
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// The split pair in 16 parts of a request, as vLLM launches it, and in 64: the decode kernel and
/// the sum of its parts.
const IN_16_PARTS: [&str; 2] = [
    "vua_decode_bf16_qh16_g2_d128_p16_s16",
    "vua_reduce_bf16_qh16_g2_d128_s16",
];
const IN_64_PARTS: [&str; 2] = [
    "vua_decode_bf16_qh16_g2_d128_p16_s64",
    "vua_reduce_bf16_qh16_g2_d128_s64",
];

/// The split pair for steps of one row a request, as [`unified`].
pub(super) fn split(n: &Numbers<'_, '_>) -> Result<split_kv::Variant, &'static str> {
    split_as(n, IN_16_PARTS)
}

/// [`split`] in the builds `builds`: there are two pairs of this size, which differ in the parts of
/// a request.
fn split_as(n: &Numbers<'_, '_>, builds: [&str; 2]) -> Result<split_kv::Variant, &'static str> {
    let ((live, rows), (requests, _)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let variant = only(
        split_kv::LAUNCHES.len(),
        |v| {
            let blocks = blocks(split_kv::LAUNCHES, v, rows, rows);
            split_kv::variant(v, live, rows, requests, pages, MOST_PAGES, slots, blocks)
        },
        |r| {
            (r.S, r.WINDOW) == (HEADS_16_8, 0)
                && named(r.decode, builds[0])
                && named(r.reduce, builds[1])
        },
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// The split pair for steps in which a request may have several rows, as [`unified`].
pub(super) fn split_rows(n: &Numbers<'_, '_>) -> Result<split_kv_rows::Variant, &'static str> {
    split_rows_as(n, IN_16_PARTS)
}

/// [`split_rows`] in the builds `builds`, as [`split_as`].
fn split_rows_as(
    n: &Numbers<'_, '_>,
    builds: [&str; 2],
) -> Result<split_kv_rows::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let variant = only(
        split_kv_rows::LAUNCHES.len(),
        |v| {
            let blocks = blocks(split_kv_rows::LAUNCHES, v, rows, reqs);
            split_kv_rows::variant(
                v, live, rows, requests, reqs, pages, MOST_PAGES, slots, blocks,
            )
        },
        |r| {
            (r.S, r.WINDOW) == (HEADS_16_8, 0)
                && named(r.decode, builds[0])
                && named(r.reduce, builds[1])
        },
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// The write of k and v into the pool, as [`unified`].
fn store(n: &Numbers<'_, '_>) -> Result<kv_write::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let variant = variant!(
        kv_write(live, rows, requests, reqs, pages, MOST_PAGES, slots),
        |r| (r.S, r.HIDDEN) == (HEADS_16_8, WIDTH)
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// [`unified`] over a window whose older pages may have left, in a store that keeps as many steps.
/// Its build counts bytes in 32 bits, so the store has no more pages than end within that reach.
pub(super) fn unified_slid(
    n: &Numbers<'_, '_>,
    seen: usize,
) -> Result<uattn_slid::Variant, &'static str> {
    unified_slid_as(n, seen, "uattn_bf16_qh16_kvh8_d128_p16_w1024_r32")
}

/// [`unified_slid`] in the build `build`, as [`unified_as`].
pub(super) fn unified_slid_as(
    n: &Numbers<'_, '_>,
    seen: usize,
    build: &str,
) -> Result<uattn_slid::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    n.keeps(WINDOW)?;
    let variant = in_range32(
        |most| {
            variant!(
                uattn_slid(live, rows, requests, reqs, pages, most, slots),
                |r| (r.S, r.WINDOW, r.SEEN) == (HEADS_16_8, WINDOW, seen) && named(r.binary, build)
            )
        },
        |r| r.S,
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// [`split_rows`] as [`unified_slid`].
pub(super) fn split_rows_slid(
    n: &Numbers<'_, '_>,
    seen: usize,
) -> Result<split_kv_rows_slid::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    n.keeps(WINDOW)?;
    let variant = in_range32(
        |most| {
            variant!(
                split_kv_rows_slid(live, rows, requests, reqs, pages, most, slots),
                |r| (r.S, r.WINDOW, r.SEEN) == (HEADS_16_8, WINDOW, seen)
            )
        },
        |r| r.S,
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// [`split`] as [`unified_slid`].
pub(super) fn split_slid(
    n: &Numbers<'_, '_>,
    seen: usize,
) -> Result<split_kv_slid::Variant, &'static str> {
    let ((live, rows), (requests, _)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    n.keeps(WINDOW)?;
    let variant = in_range32(
        |most| {
            variant!(
                split_kv_slid(live, rows, requests, pages, most, slots),
                |r| (r.S, r.WINDOW, r.SEEN) == (HEADS_16_8, WINDOW, seen)
            )
        },
        |r| r.S,
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// [`store`] into a store whose older pages may have left, or one whose reader counts from the
/// first page that a request lists.
pub(super) fn store_slid(n: &Numbers<'_, '_>) -> Result<kv_write_slid::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let variant = variant!(
        kv_write_slid(live, rows, requests, reqs, pages, MOST_PAGES, slots),
        |r| (r.S, r.HIDDEN) == (HEADS_16_8, WIDTH)
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// The write into the store that asks: [`store_slid`] where old pages leave, [`store`] where every
/// page stays. One build does both, so they are one entry.
fn store_by_kind(n: &Numbers<'_, '_>) -> Result<Row<'static>, &'static str> {
    let of = if n.back().is_some() {
        served!(&[HALVES], None, |n| store_slid(n))
    } else {
        served!(&[HALVES], None, |n| store(n))
    };
    (of.variant)(n)
}

/// The write for a model that has a store of each kind ([`store_by_kind`]).
pub(super) const WRITE: Served = Served {
    variant: store_by_kind,
    picked: None,
    places: &[HALVES],
    list: None,
    text: text_of!(store_by_kind),
};

/// What every list at this width has: each contract's row with the steps at which it is right, in
/// the order of a step.
pub(super) const COMMON: &[Kernel] = &[
    // The word a token goes on from, for a plan whose step takes it on the GPU. No plan of a server
    // does.
    all(served!(&[EACH], None, |n| {
        let (live, rows) = n.live("ROWS")?;
        variant!(feed(live, rows, n.param("prev")?, KEPT), |r| r.VOCAB
            == VOCAB)
    })),
    all(by_rows!(&[EACH], norm_plus_one, |r| r.WIDTH == WIDTH)),
    all(by_rows!(&[HALVES], rotary_normed_qk, |r| (
        r.HEADS, r.KV_HEADS, r.HEAD
    ) == (
        HEADS_16_8.HEADS,
        HEADS_16_8.KV_HEADS,
        HEADS_16_8.HEAD
    ))),
    // The sum of both ranks' products: of the attention's and of the MLP's.
    all(served!(&[BOTH], None, |n| {
        n.joins_its_parts()?;
        let (live, rows) = n.live("ROWS")?;
        variant!(sum_join(live, rows), |r| r.WIDTH == WIDTH)
    })),
    // Behind the attention the norm before the MLP alone; behind the MLP both adds at once, so that
    // a layer rounds its residual once.
    all(by_rows!(&[EACH], norm_of_add_norm_generated, |r| r.WIDTH == WIDTH)),
    all(by_rows!(&[EACH], norm_add_norm_add_norm_generated, |r| r
        .WIDTH
        == WIDTH)),
    all(shared!(GATE_UP, None, "lt_g3_tp2_gate_up", |n| {
        "library" => several!(n, matmul2_by_input, |r| (r.K, r.N0, r.N1) == (WIDTH, MLP, MLP)),
    })),
    all(by_rows!(&[HALVES], gated_gelu, |r| r.WIDTH == MLP)),
    several_rows(served!(&[EACH], None, |n| {
        let ((picks, most), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
        variant!(head_rows(picks, most, live, rows), |r| r.WIDTH == WIDTH)
    })),
    // The head, its join and the sampler: on every token, then on the gathered rows.
    one_row_each(shared!(HEAD, Some(false), "lt_g3_tp2_head", |n| {
        "small" => one!(n, skinny1, WIDTH, LOGITS, false),
        "library" => one!(n, matmul1, WIDTH, LOGITS, false),
    })),
    several_rows(shared!(HEAD_EMITTING, Some(true), "lt_g3_tp2_head", |n| {
        "library" => one!(n, matmul1, WIDTH, LOGITS, true),
    })),
    one_row_each(served!(&[BOTH], Some(false), |n| {
        n.joins_its_parts()?;
        picks!(n, head_join, false, |r| r.WIDTH == LOGITS)
    })),
    several_rows(served!(&[BOTH], Some(true), |n| {
        n.joins_its_parts()?;
        picks!(n, head_join, true, |r| r.WIDTH == LOGITS)
    })),
    one_row_each(by_picks!(&[BOTH], false, sampler, |r| r.VOCAB == VOCAB)),
    several_rows(by_picks!(&[BOTH], true, sampler, |r| r.VOCAB == VOCAB)),
    // The sampled tokens on both ranks, for a plan whose next step takes its token on the GPU.
    // Where every token emits it is one contract for all classes.
    one_row_each(served!(&[BOTH], Some(false), |n| {
        let (live, _) = n.live("ROWS")?;
        variant!(word_join(live, KEPT, n.param("rows")?), |r| r.VOCAB
            == VOCAB
            && !r.PICKED)
    })),
    several_rows(by_picks!(&[BOTH], true, word_join, |r| r.VOCAB == VOCAB)),
];

/// The attention over the whole chat: vLLM's split pair, in 16 parts of a request and in 64, and
/// one contract in which the prompts' full pages go by AMD's paged attention, a block of which
/// takes 128 rows, and the other rows by the pair in 16.
const WHOLE_CHAT: Operation = Operation {
    part: HALF_OUT,
    kernels: &[
        entry(
            "vua_decode_bf16_qh16_g2_d128_p16_s16",
            BatchBucketRange::ANY,
            shared!(PAIR_WHOLE, None, "vua_decode_bf16_qh16_g2_d128_p16_s16", |n| {
                "pair" => split(n),
                "pair of several rows" => split_rows(n),
            }),
        ),
        entry(
            "vua_decode_bf16_qh16_g2_d128_p16_s64",
            BatchBucketRange::ANY,
            shared!(PAIR_WHOLE, None, "vua_decode_bf16_qh16_g2_d128_p16_s64", |n| {
                "pair" => split_as(n, IN_64_PARTS),
                "pair of several rows" => split_rows_as(n, IN_64_PARTS),
            }),
        ),
        entry(
            "prompts_parted",
            BatchBucketRange::ANY.with_tokens(128, u64::MAX),
            served!(&[], None, |n| mixed(n)),
        ),
    ],
};

/// The attention over the window, whose store is under 2 GiB: the pair for one row a request and
/// for several, and the unified kernel with 16 rows a block and with 128.
const WINDOWED: Operation = Operation {
    part: HALF_OUT,
    kernels: &[
        entry(
            "vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_r32",
            BatchBucketRange::A_TOKEN_A_REQUEST,
            served!(&[], None, |n| split_slid(n, WINDOW)),
        ),
        entry(
            "vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_rows_r32",
            BatchBucketRange::ANY,
            served!(&[], None, |n| split_rows_slid(n, WINDOW)),
        ),
        entry(
            "uattn_bf16_qh16_kvh8_d128_p16_w1024_r32",
            BatchBucketRange::ANY,
            served!(&[], None, |n| unified_slid(n, WINDOW)),
        ),
        entry(
            SLID_IN_WIDE_BLOCKS,
            BatchBucketRange::ANY,
            served!(&[], None, |n| {
                unified_slid_as(n, WINDOW, SLID_IN_WIDE_BLOCKS)
            }),
        ),
    ],
};

/// q, k and v, and o, by the library, whose weights are stored a row for each input, and by the
/// small-batch kernel for steps of up to four rows. That one reads a weight as its file has it, so
/// a target that takes both keeps these weights twice, 4.1 GB on each GPU.
pub(super) const QKV: Operation = Operation {
    part: HALF_OUT,
    kernels: &[
        by_builds(
            "lt_g3_tp2_qkv",
            OfTokens(LT_G3_TP2_QKV),
            served!(&[], None, |n| {
                several!(n, matmul3_by_input, |r| (r.K, r.N0, r.N1, r.N2)
                    == (WIDTH, Q, KV, KV))
            }),
        ),
        by_builds(
            "wvsplitk_g3_tp2_qkv",
            OfTokens(WV_1_TO_4),
            served!(&[], None, |n| {
                several!(n, skinny3, |r| (r.K, r.N0, r.N1, r.N2)
                    == (WIDTH, Q, KV, KV))
            }),
        ),
        by_builds(
            "few_rows_g3_tp2_qkv",
            OfTokens(FEW_ROWS),
            served!(&[], None, |n| {
                several!(n, few_rows3_by_input, |r| (r.K, r.N0, r.N1, r.N2)
                    == (WIDTH, Q, KV, KV))
            }),
        ),
    ],
};
pub(super) const O: Operation = Operation {
    part: HALF_SUM,
    kernels: &[
        by_builds(
            "lt_g3_tp2_o",
            OfTokens(LT_G3_TP2_O),
            served!(&[], Some(false), |n| {
                several!(n, matmul1_by_input, |r| (r.K, r.N0) == (Q, WIDTH))
            }),
        ),
        by_builds(
            "wvsplitk_g3_tp2_o",
            OfTokens(WV_1_TO_4),
            served!(&[], Some(false), |n| { one!(n, skinny1, Q, WIDTH, false) }),
        ),
        by_builds(
            "few_rows_g3_tp2_o",
            OfTokens(FEW_ROWS),
            served!(&[], Some(false), |n| {
                several!(n, few_rows1_by_input, |r| (r.K, r.N0) == (Q, WIDTH))
            }),
        ),
    ],
};

/// The last product of the MLP, by the library and by this project's kernel for few rows, both on
/// weights stored a row for each input.
pub(super) const DOWN: Operation = Operation {
    part: HALF_SUM,
    kernels: &[
        by_builds(
            "lt_g3_tp2_down",
            OfTokens(LT_G3_TP2_DOWN),
            served!(&[], Some(false), |n| {
                several!(n, matmul1_by_input, |r| (r.K, r.N0) == (MLP, WIDTH))
            }),
        ),
        by_builds(
            "few_rows_g3_tp2_down",
            OfTokens(FEW_ROWS),
            served!(&[], Some(false), |n| {
                several!(n, few_rows1_by_input, |r| (r.K, r.N0) == (MLP, WIDTH))
            }),
        ),
    ],
};

/// A list at this width: `own` beside [`COMMON`], and the operations among whose kernels a target
/// chooses.
pub(super) const fn list(
    file: &'static str,
    alone: &'static [&'static [Kernel]],
    operations: &'static [Operation],
) -> KernelList {
    KernelList {
        file,
        devices: 2,
        requests: KEPT as u64,
        alone,
        operations,
        layouts: super::by_input::layouts,
        passes: &[],
    }
}

/// The list of the text's model.
pub(super) const TEXT: KernelList = list(
    "catalog/h5376.rs",
    &[
        &[
            // The embedding, scaled. The table lies in halves, where the head's product reads half
            // of its rows on each GPU and the look-up the same half, so that no GPU has the whole
            // of it, 2.8 GB: each gives its rows' words and zeros, the sum of [`COMMON`] joins
            // them, and the scale stands behind that.
            all(by_rows!(&[SUMMED], embed_rows, |r| (
                r.VOCAB, r.HELD, r.WIDTH, r.FROM
            ) == (
                VOCAB, LOGITS, WIDTH, 0
            ))),
            // The other GPU's has a name of its own: the same build on other rows.
            all(Served {
                list: Some("embed_rows_bf16.second"),
                ..by_rows!(&[SUMMED], embed_rows, |r| (
                    r.VOCAB, r.HELD, r.WIDTH, r.FROM
                ) == (
                    VOCAB, LOGITS, WIDTH, LOGITS
                ))
            }),
            all(by_rows!(&[EACH], scale_rows, |r| r.WIDTH == WIDTH)),
            all(WRITE),
        ],
        COMMON,
    ],
    &[WHOLE_CHAT, WINDOWED, QKV, O, DOWN],
);

#[cfg(test)]
#[path = "h5376_tests.rs"]
mod tests;
