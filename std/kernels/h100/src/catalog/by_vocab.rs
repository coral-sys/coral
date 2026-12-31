//! The catalogs of the models after Llama 3.1 8B, each named by the tokens of its vocabulary: two
//! models may give one build other sizes, and an entry is known by its build. The contracts' rows
//! say `on: UNSERVED`, which means that Llama's catalog lacks them, and each place stands here;
//! `SERVED` in `cli` says what is served.
use super::*;
use crate::places::{
    PlaceAmong, EXPERT_TILES, FP8_ATTENTION, FP8_EXPERTS, FP8_NORM, FP8_PRODUCT_IN_2,
    FP8_PRODUCT_IN_3, FP8_PRODUCT_OUT, FP8_RUNS, KEPT_PICKS, EntrySteps, SPLIT_ONCE,
};
use crate::contracts::paged::flash_split::parts;
use crate::pools::{HEADS_16_2, LATENT_16};
use coral_plan_schema::family::KernelChoice;

/// The contracts of a catalog: each by its name, with its entries or the fault of its text.
pub type NamedEntries = Vec<(&'static str, Result<Vec<KernelEntryWire>, NoEntry>)>;

/// The step sizes of an application, for the models at none of whose sizes two kernels are right.
type Sizes<'a> = &'a [BatchBucketWire];

/// `sizes` with the one of a token each for the most requests behind the others: who asks a kernel
/// over the picks of so many requests takes the first size with them, which is then one with
/// prompts.
pub fn widest_last(sizes: Sizes<'_>) -> Vec<BatchBucketWire> {
    let most = sizes.iter().map(|c| c.requests).max();
    let (last, mut out): (Vec<_>, Vec<_>) = sizes
        .iter()
        .partition(|c| c.requests == c.tokens && Some(c.requests) == most);
    out.extend(last);
    out
}

/// Those of `contracts` that have no fault, as a catalog for plans on `devices` GPUs, one for each
/// of `classes`.
pub fn catalog_of(
    devices: u64,
    classes: &[BatchBucketWire],
    contracts: NamedEntries,
) -> KernelCatalogWire {
    KernelCatalogWire {
        entries: contracts
            .into_iter()
            .flat_map(|(_, entries)| entries.into_iter().flatten())
            .collect(),
        weight_relayouts: vec![],
        images: Vec::new(),
        batch_buckets: vec![BatchBucketListWire {
            devices,
            buckets: classes.to_vec(),
        }],
    }
}

/// The one entry of `entries` under another name. A build that a model launches at two widths gives
/// two entries, and the second says its width: `coral.h100/<build>.w2816`.
pub fn wide(
    entries: Result<Vec<KernelEntryWire>, NoEntry>,
    width: usize,
) -> Result<Vec<KernelEntryWire>, NoEntry> {
    let named = |e: KernelEntryWire| KernelEntryWire {
        id: format!("{}.w{width}", e.id),
        ..e
    };
    Ok(entries?.into_iter().map(named).collect())
}

/// `entries` with their most rows in their names, `coral.h100/<build>.r512`: a contract whose first
/// launch has one build at several sizes gives one entry a size, and an entry is known by its
/// build.
pub fn by_most_rows(entries: Vec<KernelEntryWire>) -> Vec<KernelEntryWire> {
    let named = |e: KernelEntryWire| {
        let rows = e.covers.buckets.iter().map(|r| r.tokens).max().unwrap_or(0);
        KernelEntryWire {
            id: format!("{}.r{rows}", e.id),
            ..e
        }
    };
    entries.into_iter().map(named).collect()
}

/// One entry of a contract whose sizes all follow from the rows of a step: its row in the text, its
/// place, and the name of the list if it takes its build from one.
macro_rules! by_rows {
    ($name:ident, $($contract:ident)::+, $(for $s:ident: $steps:ty,)? $nth:literal, $place:expr $(, $list:literal)?) => {
        entries_of!($name, $($contract)::+, $(for $s: $steps,)? [$nth, None, [$place] $(, $list)?], |at, variant| {
            let (live, rows) = at.live("ROWS")?;
            contract::variant(variant, live, rows)
        });
    };
}

/// One entry of the product with one weight: its row in the text, whether it runs on the rows that
/// emit, its place, and its list.
macro_rules! product {
    ($name:ident, $(for $s:ident: $steps:ty,)? $nth:literal, $picked:literal, $place:expr, $list:literal) => {
        entries_of!(
            $name,
            crate::contracts::products::matmul::matmul1,
            $(for $s: $steps,)?
            [$nth, Some($picked), [$place], $list],
            |at, variant| {
                let (emitted, most) = at.picked($picked)?;
                contract::variant(variant, emitted, most, at.param("rows")?)
            }
        );
    };
}

/// The two ends of a step that all models share: the token that a batch token goes on from, at
/// every size of a step, `$fed`, of `$most` requests at most; the rows that emit, at `$place`, and
/// the tokens they give. No server's plan launches the first.
macro_rules! ends {
    ($(@for $s:ident: $steps:ty,)? $fed:expr, $place:expr, $most:expr, $feed:literal, $head_rows:literal, $sampler:literal) => {
        entries_of!(feed, crate::contracts::rows::feed_token::feed, $(for $s: $steps,)? [$feed, None, [$fed]], |at, variant| {
            let (live, rows) = at.live("ROWS")?;
            contract::variant(variant, live, rows, at.param("prev")?, $most)
        });
        entries_of!(
            head_rows,
            crate::contracts::rows::head_rows::head_rows,
            $(for $s: $steps,)?
            [$head_rows, None, [$place]],
            |at, variant| {
                let ((picks, most), (live, rows)) = (at.live("PICKS")?, at.live("ROWS")?);
                contract::variant(variant, picks, most, live, rows)
            }
        );
        entries_of!(sampler, crate::contracts::rows::sample::sampler, $(for $s: $steps,)? [$sampler, Some(true), [$place]], |at, variant| {
            let (emitted, picks) = at.picked(true)?;
            contract::variant(variant, emitted, picks, at.param("rows")?)
        });
    };
}

/// 248,320 tokens: Qwen3.6-35B-A3B on one H100, up to 32 rows a step, one a request, and prompts in
/// pieces of 512 or 2,048 rows. The fed token, which no plan of its server launches, counts 32 kept
/// picks at every size, since a step of 32 rows can come before one of 2.
pub mod vocab_248320 {
    use super::*;

    by_rows!(embed, crate::contracts::rows::embed::embed, for p: PlaceAmong<'_>, 2, p);
    by_rows!(norm, crate::contracts::rows::norm_plus_one::norm_plus_one, for p: PlaceAmong<'_>, 0, p);
    by_rows!(add_norm, crate::contracts::rows::norm_plus_one::add_norm_plus_one, for p: PlaceAmong<'_>, 0, p);
    by_rows!(silu_and_mul, crate::contracts::rows::silu_and_mul::silu_and_mul, for p: PlaceAmong<'_>, 1, p);
    by_rows!(recurrent_norm, crate::contracts::rows::gate::recurrent_norm, for p: PlaceAmong<'_>, 0, p);
    by_rows!(norm_rotary, crate::contracts::rows::norm_rotary::norm_rotary, for p: PlaceAmong<'_>, 0, p);
    by_rows!(attention_gate, crate::contracts::rows::gate::attention_gate, for p: PlaceAmong<'_>, 0, p);
    by_rows!(shared_expert_add, crate::contracts::rows::gate::shared_expert_add, for p: PlaceAmong<'_>, 0, p);
    by_rows!(recurrent_in, crate::contracts::products::matmul::matmul2, for p: PlaceAmong<'_>, 1, p, "lt_q36_qkvz");
    by_rows!(
        recurrent_rates,
        crate::contracts::products::matmul::matmul2,
        for p: PlaceAmong<'_>,
        2, p, "lt_q36_ba_dense"
    );
    // One row a request, so the two counts are one number. It is the plan's count of rows, as at
    // the products beside these: the plan verifier wants one bound for a value where it is made and
    // where it is read.
    entries_of!(
        conv_step,
        crate::contracts::rows::recurrent_step::conv_step,
        for p: PlaceAmong<'_>,
        [0, None, [p]],
        |at, variant| {
            let (live, most) = at.live("ROWS")?;
            contract::variant(variant, live, most)
        }
    );
    entries_of!(
        gated_delta_step,
        crate::contracts::rows::recurrent_step::gated_delta_step,
        for p: PlaceAmong<'_>,
        [0, None, [p]],
        |at, variant| {
            let (live, most) = at.live("ROWS")?;
            contract::variant(variant, live, most)
        }
    );
    // A piece of each request: a token goes on from the token before it. Named for themselves:
    // their first launch is the one-row contracts' build.
    entries_of!(
        conv_runs,
        crate::contracts::rows::recurrent_runs::conv_runs_step,
        for p: PlaceAmong<'_>,
        [0, None, [p], "conv_runs"],
        |at, variant| {
            let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
            contract::variant(variant, live, rows, requests, most)
        }
    );
    entries_of!(
        gated_delta_runs,
        crate::contracts::rows::recurrent_runs::gated_delta_prompt,
        for p: PlaceAmong<'_>,
        [0, None, [p], "gated_delta_runs"],
        |at, variant| {
            let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
            contract::variant(variant, live, rows, requests, most)
        }
    );
    by_rows!(attention_in, crate::contracts::products::matmul::matmul3, for p: PlaceAmong<'_>, 1, p, "lt_q36_qkv");
    entries_of!(
        kv_write,
        crate::contracts::paged::kv_write::kv_write,
        for p: PlaceAmong<'_>,
        [1, None, [p]],
        |at, variant| {
            let pages = all_pages(&HEADS_16_2)?;
            let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
            let variant = contract::variant(variant, live, rows, requests, most, at.param("pages")?, pages, at.param("slots")?)?;
            at.pool_is(&variant.S, pages)?;
            Ok(variant)
        }
    );
    entries_of!(
        split_kv,
        crate::contracts::paged::split_kv::split_kv,
        for p: PlaceAmong<'_>,
        [0, None, [p]],
        |at, variant| {
            let pages = all_pages(&HEADS_16_2)?;
            // Its launches count requests by rows: a step has one row a request at most, so the
            // text has one size for both.
            let ((live, rows), (requests, _)) = (at.live("ROWS")?, at.live("REQS")?);
            let variant = contract::variant(variant, live, rows, requests, at.param("pages")?, pages, at.param("slots")?)?;
            at.pool_is(&variant.S, pages)?;
            Ok(variant)
        }
    );
    // The attention of a step whose requests have several rows; the pair above takes one row a
    // request.
    entries_of!(
        flash_rows,
        crate::contracts::paged::flash_rows::flash_rows,
        for p: PlaceAmong<'_>,
        [0, None, [p]],
        |at, variant| {
            let pages = all_pages(&HEADS_16_2)?;
            let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
            let variant = contract::variant(variant, live, rows, requests, most, at.param("pages")?, pages, at.param("slots")?)?;
            at.pool_is(&variant.S, pages)?;
            Ok(variant)
        }
    );
    // vLLM's attention with the keys of a request in up to 32 parts, for one row a request and for
    // requests with several: one schedule a step. Its numbers for the join are of one step's sizes,
    // so each class has a variant of its own.
    entries_of!(
        split_once,
        crate::contracts::paged::flash_split::fa3_split,
        for c: Sizes<'_>,
        [
            3, None, [EntrySteps::kernel(SPLIT_ONCE, "fa3_prepare_varlen_w1.r1").among(c)];
            4, None, [EntrySteps::kernel(SPLIT_ONCE, "fa3_prepare_varlen_w1.r2").among(c)];
            6, None, [EntrySteps::kernel(SPLIT_ONCE, "fa3_prepare_varlen_w1.r4").among(c)];
            8, None, [EntrySteps::kernel(SPLIT_ONCE, "fa3_prepare_varlen_w1.r8").among(c)];
            11, None, [EntrySteps::kernel(SPLIT_ONCE, "fa3_prepare_varlen_w2.r32").among(c)];
            14, None, [EntrySteps::kernel(SPLIT_ONCE, "fa3_prepare_varlen_w2.r512").among(c)]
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
    product!(layer_out, for p: PlaceAmong<'_>, 4, false, p, "lt_q36_out");
    product!(router_logits, for p: PlaceAmong<'_>, 5, false, p, "lt_q36_router");
    by_rows!(router_bf16, crate::contracts::rows::experts::router_bf16, for p: PlaceAmong<'_>, 0, p);
    // vLLM takes the tuned tile whose row count is nearest to the step's, the smaller of two as
    // near (`fused_moe.py:1538`): one for 1 to 3 rows, one for 4 to 6 and one for 7 to 12. A class
    // has the tile of its most rows, so 3 rows run with that of 4, and 5 or 6 with that of 8.
    entries_of!(
        few_rows_experts_034,
        crate::contracts::rows::experts::few_rows_experts_034,
        for c: Sizes<'_>,
        [0, None, [EntrySteps::kernel(EXPERT_TILES, "2 rows").among(c)]; 1, None, [EntrySteps::kernel(EXPERT_TILES, "4 rows").among(c)]; 2, None, [EntrySteps::kernel(EXPERT_TILES, "8 rows").among(c)]],
        |at, variant| {
            let (live, rows) = at.live("ROWS")?;
            contract::variant(variant, live, rows)
        }
    );
    by_rows!(
        shared_gate_up,
        crate::contracts::products::matmul::matmul2,
        for p: PlaceAmong<'_>,
        3, p, "lt_q36_shared_gu"
    );
    product!(shared_down, for p: PlaceAmong<'_>, 6, false, p, "lt_q36_shared_down");
    by_rows!(
        shared_gate,
        crate::contracts::products::matmul::matmul1_f32,
        for p: PlaceAmong<'_>,
        0,
        p,
        "lt_q36_shared_gate"
    );
    product!(logits, for p: PlaceAmong<'_>, 8, true, p, "lt_q36_head");
    // Where every batch token gives a token there is no table of picks: a step without a piece of a
    // prompt, in a plan that has pieces.
    product!(every_logits, for p: PlaceAmong<'_>, 7, false, p, "lt_q36_head");
    entries_of!(
        every_sampler,
        crate::contracts::rows::sample::sampler,
        for p: PlaceAmong<'_>,
        [5, Some(false), [p]],
        |at, variant| {
            let (emitted, picks) = at.picked(false)?;
            contract::variant(variant, emitted, picks, at.param("rows")?)
        }
    );
    ends!(@for p: PlaceAmong<'_>, p, p, KEPT_PICKS, 2, 2, 4);

    entries_of!(
        folded_experts,
        crate::contracts::rows::experts::folded_experts,
        for c: Sizes<'_>,
        [0, None, [EntrySteps::kernel(EXPERT_TILES, "2 rows").among(c)]; 1, None, [EntrySteps::kernel(EXPERT_TILES, "4 rows").among(c)]],
        |at, variant| {
            let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
            contract::variant(variant, live, rows, requests, most)
        }
    );

    // The same in vLLM's order by expert, with its tile for each token count. At 8 tokens the
    // experts without an order are right too, and slower on a card.
    entries_of!(
        folded_sorted_experts,
        crate::contracts::rows::experts_folded_sorted::folded_sorted_experts,
        for c: Sizes<'_>,
        [
            3, None, [EntrySteps::kernel(EXPERT_TILES, "8 rows").among(c)];
            0, None, [EntrySteps::kernel(EXPERT_TILES, "32 rows").among(c)];
            1, None, [EntrySteps::kernel(EXPERT_TILES, "512 rows").among(c)];
            2, None, [EntrySteps::kernel(EXPERT_TILES, "2048 rows").among(c)]
        ],
        |at, variant| {
            let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
            contract::variant(variant, live, rows, requests, most)
        }
    );

    /// The experts with the shared one as one more pick, for up to 2 and for 4 rows, and in vLLM's
    /// order by expert for 8, 32, 512 and 2,048. They cover the operations of six other contracts,
    /// so a plan takes them in the place of those. The FP8 checkpoint's experts have a contract of
    /// their own. The first launch has one build for all, so each name says its rows.
    ///
    /// # Errors
    /// The fault of a contract's text.
    pub fn folded(sizes: Sizes<'_>) -> Result<Vec<KernelEntryWire>, NoEntry> {
        Ok(by_most_rows(
            [
                folded_experts::entries(sizes)?,
                folded_sorted_experts::entries(sizes)?,
            ]
            .concat(),
        ))
    }

    /// The attention in parts with one schedule a step, for up to 1, 2, 4, 8 and 32 rows and for
    /// 512 with prompts in pieces: what a plan takes in the place of `split_kv` and, at 512 rows,
    /// of `flash_rows`. No server has it.
    ///
    /// # Errors
    /// The fault of the contract's text.
    pub fn one_schedule_a_step(sizes: Sizes<'_>) -> Result<Vec<KernelEntryWire>, NoEntry> {
        Ok(by_most_rows(split_once::entries(sizes)?))
    }
}

/// 248,320 tokens: Qwen3.6-35B-A3B's FP8 checkpoint on one H100. Its products read rows rounded to
/// 8 bits and weights stored so, but for those that the checkpoint keeps
/// (`modules_to_not_convert`): the recurrent rates, the router, the gate of the shared expert and
/// the head. All else is [`vocab_248320`]'s.
pub mod vocab_248320_fp8 {
    use super::*;

    // A norm behind a sum, with the rounding of its row for the products that read it. The model's
    // first norm has no sum in front of it, so its row is rounded by a launch of its own.
    by_rows!(add_norm_rounded, crate::contracts::rows::norm_rounded::add_norm_rounded, for p: PlaceAmong<'_>, 0, p);
    by_rows!(
        add_norm_rounded_by_row,
        crate::contracts::rows::norm_rounded::add_norm_rounded_by_row,
        for p: PlaceAmong<'_>,
        0,
        p,
        "add_rmsnorm_fp8_bf16_h2048.by_row"
    );

    /// The entries of a norm with its rounding, for the readers in front of which the op `then`
    /// stands, whose first words are `words`.
    pub fn for_readers(
        entries: Result<Vec<KernelEntryWire>, NoEntry>,
        then: &str,
        words: &[u64],
    ) -> Result<Vec<KernelEntryWire>, NoEntry> {
        let words: Vec<_> = words.iter().map(|w| WordRuleWire::Is(*w)).collect();
        Ok(entries?
            .into_iter()
            .map(|e| e.before(then, &words))
            .collect())
    }

    by_rows!(fp8_row, crate::contracts::rows::quantize::quantize_by_group, for p: PlaceAmong<'_>, 0, p);
    by_rows!(fp8_gated, crate::contracts::rows::quantize::quantize_by_group, for p: PlaceAmong<'_>, 1, p);
    // The dense products: vLLM's kernel for a few rows, and the builds of its other one, some of
    // them in clusters of two blocks. Which one runs at a size an application says.
    by_rows!(
        fp8_recurrent_in,
        crate::contracts::products::fp8_matmul::fp8_matmul2,
        for c: KernelChoice<'_>,
        0,
        EntrySteps::kernel(FP8_PRODUCT_IN_2, "recurrent_in, few rows").among(c)
    );
    by_rows!(
        fp8_attention_in,
        crate::contracts::products::fp8_matmul::fp8_matmul3,
        for c: KernelChoice<'_>,
        0,
        EntrySteps::kernel(FP8_PRODUCT_IN_3, "attention_in, few rows").among(c)
    );
    by_rows!(
        fp8_layer_out,
        crate::contracts::products::fp8_matmul::fp8_matmul1,
        for c: KernelChoice<'_>,
        0, EntrySteps::kernel(FP8_PRODUCT_OUT, "layer_out, few rows").among(c)
    );
    entries_of!(
        fp8_recurrent_in_many,
        crate::contracts::products::fp8_many_rows::fp8_many2,
        for c: KernelChoice<'_>,
        [
            0, None, [EntrySteps::kernel(FP8_PRODUCT_IN_2, "recurrent_in, 32 rows").among(c)];
            3, None, [EntrySteps::kernel(FP8_PRODUCT_IN_2, "recurrent_in, 64 rows").among(c)];
            4, None, [EntrySteps::kernel(FP8_PRODUCT_IN_2, "recurrent_in, 96 rows").among(c)];
            1, None, [EntrySteps::kernel(FP8_PRODUCT_IN_2, "recurrent_in, 512 rows").among(c)];
            2, None, [EntrySteps::kernel(FP8_PRODUCT_IN_2, "recurrent_in, 4096 rows").among(c)]
        ],
        |at, variant| {
            let (live, rows) = at.live("ROWS")?;
            contract::variant(variant, live, rows)
        }
    );
    entries_of!(
        fp8_attention_in_many,
        crate::contracts::products::fp8_many_rows::fp8_many3,
        for c: KernelChoice<'_>,
        [
            0, None, [EntrySteps::kernel(FP8_PRODUCT_IN_3, "attention_in, 32 rows").among(c)];
            3, None, [EntrySteps::kernel(FP8_PRODUCT_IN_3, "attention_in, 64 rows").among(c)];
            4, None, [EntrySteps::kernel(FP8_PRODUCT_IN_3, "attention_in, 96 rows").among(c)];
            1, None, [EntrySteps::kernel(FP8_PRODUCT_IN_3, "attention_in, 512 rows").among(c)];
            2, None, [EntrySteps::kernel(FP8_PRODUCT_IN_3, "attention_in, 2048 rows").among(c)];
            5, None, [EntrySteps::kernel(FP8_PRODUCT_IN_3, "attention_in, 4096 rows").among(c)]
        ],
        |at, variant| {
            let (live, rows) = at.live("ROWS")?;
            contract::variant(variant, live, rows)
        }
    );
    entries_of!(
        fp8_layer_out_many,
        crate::contracts::products::fp8_many_rows::fp8_many1,
        for c: KernelChoice<'_>,
        [
            0, None, [EntrySteps::kernel(FP8_PRODUCT_OUT, "layer_out, 32 rows").among(c)];
            3, None, [EntrySteps::kernel(FP8_PRODUCT_OUT, "layer_out, 64 rows").among(c)];
            4, None, [EntrySteps::kernel(FP8_PRODUCT_OUT, "layer_out, 96 rows").among(c)];
            1, None, [EntrySteps::kernel(FP8_PRODUCT_OUT, "layer_out, 512 rows").among(c)];
            5, None, [EntrySteps::kernel(FP8_PRODUCT_OUT, "layer_out, 1024 rows").among(c)];
            2, None, [EntrySteps::kernel(FP8_PRODUCT_OUT, "layer_out, 2048 rows").among(c)];
            6, None, [EntrySteps::kernel(FP8_PRODUCT_OUT, "layer_out, 4096 rows").among(c)]
        ],
        |at, variant| {
            let (live, rows) = at.live("ROWS")?;
            contract::variant(variant, live, rows)
        }
    );
    // The experts with the shared one among them, which is matrix 257 of their weights: without an
    // order for up to 7 rows, and from 8 rows on in vLLM's order by expert. Seven rows run the tile
    // of up to 4, and 16 rows that of 17 to 64.
    entries_of!(
        folded_experts_fp8,
        crate::contracts::rows::experts_fp8::folded_experts_fp8,
        for c: KernelChoice<'_>,
        [0, None, [EntrySteps::kernel(FP8_EXPERTS, "experts, no order").among(c)]],
        |at, variant| {
            let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
            contract::variant(variant, live, rows, requests, most)
        }
    );
    // Each is named by the most rows of its tile, on a server of fewer steps too.
    entries_of!(
        folded_sorted_experts_fp8,
        crate::contracts::rows::experts_folded_sorted_fp8::folded_sorted_experts_fp8,
        for c: KernelChoice<'_>,
        [
            0, None, [EntrySteps::kernel(FP8_EXPERTS, "experts, 8 rows").among(c)], "moe_pick9_live_bf16_h2048_e256_k8.r8";
            1, None, [EntrySteps::kernel(FP8_EXPERTS, "experts, 64 rows").among(c)], "moe_pick9_live_bf16_h2048_e256_k8.r64"
        ],
        |at, variant| {
            let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
            contract::variant(variant, live, rows, requests, most)
        }
    );
    entries_of!(
        folded_many_experts_fp8,
        crate::contracts::rows::experts_folded_many_fp8::folded_many_experts_fp8,
        for c: KernelChoice<'_>,
        [0, None, [EntrySteps::kernel(FP8_EXPERTS, "experts, more rows").among(c)], "moe_pick9_live_bf16_h2048_e256_k8.r4096"],
        |at, variant| {
            let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
            contract::variant(variant, live, rows, requests, most)
        }
    );
    // Two products of our own behind the same three launches: for the long steps, where the target
    // says so.
    entries_of!(
        experts_in_two_fp8,
        crate::contracts::rows::experts_in_two_fp8::experts_in_two_fp8,
        for c: KernelChoice<'_>,
        [0, None, [EntrySteps::kernel(FP8_EXPERTS, "experts, more rows").among(c)], "moe_pick9_live_bf16_h2048_e256_k8.r16384"],
        |at, variant| {
            let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
            contract::variant(variant, live, rows, requests, most)
        }
    );
    // The recurrent layers' step of one token a request, for running requests alone: vLLM's two
    // kernels by themselves. A request without a state goes through a step with prompts.
    entries_of!(
        conv_in_place,
        crate::contracts::rows::recurrent_in_place::conv_step_in_place,
        for p: PlaceAmong<'_>,
        [0, None, [p]],
        |at, variant| {
            let (live, most) = at.live("ROWS")?;
            contract::variant(variant, live, most)
        }
    );
    entries_of!(
        gated_delta_in_place,
        crate::contracts::rows::recurrent_in_place::gated_delta_step_in_place,
        for p: PlaceAmong<'_>,
        [0, None, [p]],
        |at, variant| {
            let (live, most) = at.live("ROWS")?;
            contract::variant(variant, live, most)
        }
    );
    // Blocks for 4,096 rows are more than for 2,048, and so on, so each size from there on has a
    // text of its own.
    entries_of!(
        conv_runs,
        crate::contracts::rows::recurrent_runs::conv_runs_step,
        for c: KernelChoice<'_>,
        [
            0, None, [EntrySteps::kernel(FP8_RUNS, "pieces").among(c)], "conv_runs";
            1, None, [EntrySteps::kernel(FP8_RUNS, "pieces of 4096 rows").among(c)], "conv_runs_4096";
            3, None, [EntrySteps::kernel(FP8_RUNS, "pieces of 6144 rows").among(c)], "conv_runs_6144";
            4, None, [EntrySteps::kernel(FP8_RUNS, "pieces of 8192 rows").among(c)], "conv_runs_8192";
            5, None, [EntrySteps::kernel(FP8_RUNS, "pieces of 12288 rows").among(c)], "conv_runs_12288";
            6, None, [EntrySteps::kernel(FP8_RUNS, "pieces of 16384 rows").among(c)], "conv_runs_16384"
        ],
        |at, variant| {
            let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
            contract::variant(variant, live, rows, requests, most)
        }
    );
    // The rule behind it, with a variant of its own for the steps over 4,096 rows, where less was
    // measured of it.
    entries_of!(
        gated_delta_runs,
        crate::contracts::rows::recurrent_runs::gated_delta_prompt,
        for c: KernelChoice<'_>,
        [
            0, None, [EntrySteps::kernel(FP8_RUNS, "pieces").among(c)], "gated_delta_runs";
            0, None, [EntrySteps::kernel(FP8_RUNS, "pieces of 4096 rows").among(c)], "gated_delta_runs_4096";
            2, None, [EntrySteps::kernel(FP8_RUNS, "pieces of 6144 rows").among(c)], "gated_delta_runs_6144";
            2, None, [EntrySteps::kernel(FP8_RUNS, "pieces of 8192 rows").among(c)], "gated_delta_runs_8192";
            3, None, [EntrySteps::kernel(FP8_RUNS, "pieces of 12288 rows").among(c)], "gated_delta_runs_12288";
            3, None, [EntrySteps::kernel(FP8_RUNS, "pieces of 16384 rows").among(c)], "gated_delta_runs_16384"
        ],
        |at, variant| {
            let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
            contract::variant(variant, live, rows, requests, most)
        }
    );
    // vLLM's attention with the keys of a request in up to 32 parts, for tokens and for prompts of
    // up to 512 rows, with one schedule a step. Its numbers for the join are of one step's sizes,
    // so each size has a variant of its own. For more rows all keys in one part take no longer.
    entries_of!(
        flash_split,
        crate::contracts::paged::flash_split::fa3_split,
        for c: KernelChoice<'_>,
        [
            3, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r1").among(c)];
            4, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r2").among(c)];
            5, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r3").among(c)];
            6, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r4").among(c)];
            7, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r7").among(c)];
            8, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r8").among(c)];
            9, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r16").among(c)];
            10, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w1.r24").among(c)];
            11, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w2.r32").among(c)];
            12, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w2.r64").among(c)];
            13, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w2.r96").among(c)];
            14, None, [EntrySteps::kernel(FP8_ATTENTION, "fa3_prepare_varlen_w2.r512").among(c)]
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
    // Three products of the library whose own pick at the exact number of rows is quicker than the
    // one listed for a range of them. The lists are this server's own: the other targets' contracts
    // stand on theirs. The tokens' product gains the most, 20 us a step.
    by_rows!(
        recurrent_rates,
        crate::contracts::products::matmul::matmul2,
        for p: PlaceAmong<'_>,
        6, p, "lt_q36fp8_ba_dense"
    );
    product!(router_logits, for p: PlaceAmong<'_>, 19, false, p, "lt_q36fp8_router");
    product!(logits, for p: PlaceAmong<'_>, 21, true, p, "lt_q36fp8_head");
    product!(every_logits, for p: PlaceAmong<'_>, 20, false, p, "lt_q36fp8_head");
    // vLLM's norm at the end of a recurrent layer reads the gates where they stand, so no launch
    // packs them.
    entries_of!(
        recurrent_norm,
        crate::contracts::rows::gate::gated_norm,
        for c: KernelChoice<'_>,
        [
            0, None, [EntrySteps::kernel(FP8_NORM, "recurrent_norm, 1 row a block").among(c)];
            1, None, [EntrySteps::kernel(FP8_NORM, "recurrent_norm, 2 rows a block").among(c)];
            2, None, [EntrySteps::kernel(FP8_NORM, "recurrent_norm, 4 rows a block").among(c)]
        ],
        |at, variant| {
            let (live, rows) = at.live("ROWS")?;
            contract::variant(variant, live, rows)
        }
    );
}

pub mod joins_of_four;
pub mod mixing_of_four;
pub mod vocab_102400;
pub mod vocab_102400_draft_head;
pub mod vocab_129280;
pub mod vocab_248320_fp8_speculative;
