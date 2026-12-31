//! 102,400 tokens: DeepSeek-V2-Lite on one H100, up to 32 rows a step, one a request, and prompts
//! in pieces of up to 16,384 rows. Its application names its step sizes and, where two kernels are
//! right at one, the one that runs.
//!
//! In a step with a token of each request the attention plans its parts once, in front of the first
//! layer. The experts take their choices from one launch, which gives a token without a request no
//! expert, and go in vLLM's order by expert from two rows on. The shared experts are two more of
//! the routed ones, so a plan with the whole shared experts finds no entry.
use super::*;
use crate::places::{
    EMITTING_AND_PIECES, ONE_GPU, ONE_GPU_DECODE, SIX_PIECES_ATTENTION, SIX_PIECES_EXPERTS,
    SIX_PIECES_ROW,
};

by_rows!(embed, crate::contracts::rows::embed::embed, for c: KernelChoice<'_>, 1, ONE_GPU.among(c));
by_rows!(norm, crate::contracts::rows::norm::norm, for c: KernelChoice<'_>, 1, ONE_GPU.among(c));
by_rows!(add_norm, crate::contracts::rows::add_norm::add_norm_split, for c: KernelChoice<'_>, 1, ONE_GPU.among(c));
by_rows!(dense_act, crate::contracts::rows::silu_and_mul::silu_and_mul, for c: KernelChoice<'_>, 0, ONE_GPU.among(c));
// The norm of the latent, the turn and the store as one unit. Behind the product with both weights
// it reads their one row. MEASURED on one H100, the launches of all layers by themselves: 0.054 to
// 0.061 ms less a step at 16 to 128 rows, where 0.07 was asked.
entries_of!(
    latent_in,
    crate::contracts::paged::latent_in::latent_in,
    for c: KernelChoice<'_>,
    [0, None, [EntrySteps::kernel(SIX_PIECES_ROW, "a row each").among(c)]],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        let (pages, slots) = (at.param("pages")?, at.param("slots")?);
        let variant = contract::variant(
            variant,
            live,
            rows,
            requests,
            most,
            pages,
            LATENT_16.MAX_PAGES,
            slots,
        )?;
        at.page_is(variant.S.PAGE_BYTES as u64)?;
        Ok(variant)
    }
);
entries_of!(
    latent_in_apart,
    crate::contracts::paged::latent_in::latent_in_apart,
    for c: KernelChoice<'_>,
    [0, None, [EntrySteps::kernel(SIX_PIECES_ROW, "one row").among(c)]],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        let (pages, slots) = (at.param("pages")?, at.param("slots")?);
        let variant = contract::variant(
            variant,
            live,
            rows,
            requests,
            most,
            pages,
            LATENT_16.MAX_PAGES,
            slots,
        )?;
        at.page_is(variant.S.PAGE_BYTES as u64)?;
        Ok(variant)
    }
);
// The join of the parts is laid out by the rows and the requests, so each size has its own.
entries_of!(
    latent_split,
    crate::contracts::paged::latent_split::latent_split,
    for c: KernelChoice<'_>,
    [
        0, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_split_1").among(c)], "latent_split_1";
        1, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_split_2").among(c)], "latent_split_2";
        7, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_split_3").among(c)], "latent_split_3";
        4, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_split_4").among(c)], "latent_split_4";
        2, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_split_8").among(c)], "latent_split_8";
        5, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_split_16").among(c)], "latent_split_16";
        6, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_split_24").among(c)], "latent_split_24";
        3, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_split_32").among(c)], "latent_split_32";
        8, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_drafts_2").among(c)], "latent_drafts_2";
        9, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_drafts_4").among(c)], "latent_drafts_4";
        10, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_drafts_8").among(c)], "latent_drafts_8";
        11, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_drafts_16").among(c)], "latent_drafts_16";
        12, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_drafts_24").among(c)], "latent_drafts_24";
        13, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_drafts_32").among(c)], "latent_drafts_32";
        14, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_drafts_48").among(c)], "latent_drafts_48";
        15, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_drafts_64").among(c)], "latent_drafts_64";
        16, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_drafts_96").among(c)], "latent_drafts_96";
        17, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_drafts_128").among(c)], "latent_drafts_128"
    ],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        let (pages, slots) = (at.param("pages")?, at.param("slots")?);
        let variant = contract::variant(variant, live, rows, requests, most, pages, LATENT_16.MAX_PAGES, slots)?;
        at.page_is(variant.S.PAGE_BYTES as u64)?;
        Ok(variant)
    }
);
entries_of!(
    latent_rows,
    crate::contracts::paged::latent_rows_long::latent_rows_long,
    for c: KernelChoice<'_>,
    [
        0, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_rows_256").among(c)], "latent_rows_256";
        1, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_rows_512").among(c)], "latent_rows_512";
        2, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_rows_768").among(c)], "latent_rows_768";
        3, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_rows_1024").among(c)], "latent_rows_1024";
        4, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_rows_1536").among(c)], "latent_rows_1536";
        5, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_rows_2048").among(c)], "latent_rows_2048";
        6, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_rows_4096").among(c)], "latent_rows_4096";
        7, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_rows_8192").among(c)], "latent_rows_8192";
        8, None, [EntrySteps::kernel(SIX_PIECES_ATTENTION, "latent_rows_16384").among(c)], "latent_rows_16384"
    ],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        let (pages, slots) = (at.param("pages")?, at.param("slots")?);
        let variant = contract::variant(variant, live, rows, requests, most, pages, LATENT_16.MAX_PAGES, slots)?;
        at.page_is(variant.S.PAGE_BYTES as u64)?;
        Ok(variant)
    }
);
by_rows!(query_and_latent, crate::contracts::products::matmul::matmul2, for c: KernelChoice<'_>, 7, EntrySteps::kernel(SIX_PIECES_ROW, "one row").among(c), "lt_dsv2_q_kv_cat");
product!(query, for c: KernelChoice<'_>, 9, false, EntrySteps::kernel(SIX_PIECES_ROW, "a row each").among(c), "lt_dsv2_q");
product!(latent_and_key, for c: KernelChoice<'_>, 10, false, EntrySteps::kernel(SIX_PIECES_ROW, "a row each").among(c), "lt_dsv2_kv_a");
product!(attention_out, for c: KernelChoice<'_>, 11, false, ONE_GPU.among(c), "lt_dsv2_o");
by_rows!(dense_gate_up, crate::contracts::products::matmul::matmul2, for c: KernelChoice<'_>, 4, ONE_GPU.among(c), "lt_dsv2_gate_up_cat");
product!(dense_down, for c: KernelChoice<'_>, 12, false, ONE_GPU.among(c), "lt_dsv2_down");
by_rows!(router_logits, crate::contracts::products::matmul::matmul1_f32, for c: KernelChoice<'_>, 1, ONE_GPU.among(c), "lt_dsv2_router_f32");
by_rows!(router, crate::contracts::rows::experts::router, for c: KernelChoice<'_>, 0, ONE_GPU.among(c));
entries_of!(
    halved_experts,
    crate::contracts::rows::experts_halved_live::halved_experts_live,
    for c: KernelChoice<'_>,
    [0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_1").among(c)], "halved_experts_live_1"],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        contract::variant(variant, live, rows, requests, most)
    }
);
// Of two rows too: without the order each row reads the weights of the wide expert for itself. The
// tile is vLLM's for the rows, 64 up to 512 and 128 above; of 48 and 64 rows, no more than there
// are experts, it is that of 16, vLLM's where it has no table for a model. None of the steps with
// draft tokens was timed.
entries_of!(
    halved_sorted_experts,
    crate::contracts::rows::experts_halved_live::halved_sorted_experts_live,
    for c: KernelChoice<'_>,
    [
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_2").among(c)], "halved_experts_live_2";
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_3").among(c)], "halved_experts_live_3";
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_4").among(c)], "halved_experts_live_4";
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_8").among(c)], "halved_experts_live_8";
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_16").among(c)], "halved_experts_live_16";
        1, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_24").among(c)], "halved_experts_live_24";
        1, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_32").among(c)], "halved_experts_live_32";
        1, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_48").among(c)], "halved_experts_live_48";
        1, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_64").among(c)], "halved_experts_live_64";
        2, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_96").among(c)], "halved_experts_live_96";
        2, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_128").among(c)], "halved_experts_live_128";
        2, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_256").among(c)], "halved_experts_live_256";
        2, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_512").among(c)], "halved_experts_live_512";
        3, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_768").among(c)], "halved_experts_live_768"
    ],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        contract::variant(variant, live, rows, requests, most)
    }
);
// The choice of the experts and the experts as one unit, in four launches for seven, from 2 to 96
// rows. A plan takes the unit with the most operations, so in these sizes the router's choice and
// the experts above stand in no plan. On an H100 a step of 2 to 16 rows is 0.14 to 0.15 ms shorter,
// of 64 0.09 and of 96 0.03; of 128 it is 0.01 longer.
entries_of!(
    routed_experts,
    crate::contracts::rows::experts_routed::routed_experts_live,
    for c: KernelChoice<'_>,
    [
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_2").among(c)], "routed_experts_live_2";
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_3").among(c)], "routed_experts_live_3";
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_4").among(c)], "routed_experts_live_4";
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_8").among(c)], "routed_experts_live_8";
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_16").among(c)], "routed_experts_live_16";
        1, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_24").among(c)], "routed_experts_live_24";
        1, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_32").among(c)], "routed_experts_live_32";
        1, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_48").among(c)], "routed_experts_live_48";
        1, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_64").among(c)], "routed_experts_live_64";
        2, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_96").among(c)], "routed_experts_live_96"
    ],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        contract::variant(variant, live, rows, requests, most)
    }
);
// From 1,024 rows on tiles of 128 by 256.
entries_of!(
    halved_wide_experts,
    crate::contracts::rows::experts_halved_wide::halved_wide_experts_live,
    for c: KernelChoice<'_>,
    [
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_1024").among(c)], "halved_experts_live_1024";
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_1536").among(c)], "halved_experts_live_1536";
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_2048").among(c)], "halved_experts_live_2048";
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_4096").among(c)], "halved_experts_live_4096";
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_8192").among(c)], "halved_experts_live_8192";
        0, None, [EntrySteps::kernel(SIX_PIECES_EXPERTS, "halved_experts_live_16384").among(c)], "halved_experts_live_16384"
    ],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        contract::variant(variant, live, rows, requests, most)
    }
);
product!(logits, for c: KernelChoice<'_>, 14, true, EMITTING_AND_PIECES.among(c), "lt_dsv2_head");
product!(every_logits, for c: KernelChoice<'_>, 13, false, ONE_GPU_DECODE.among(c), "lt_dsv2_head");
entries_of!(
    every_sampler,
    crate::contracts::rows::sample::sampler,
    for c: KernelChoice<'_>,
    [3, Some(false), [ONE_GPU_DECODE.among(c)]],
    |at, variant| {
        let (emitted, picks) = at.picked(false)?;
        contract::variant(variant, emitted, picks, at.param("rows")?)
    }
);
ends!(@for c: KernelChoice<'_>, ONE_GPU.among(c), EMITTING_AND_PIECES.among(c), KEPT_PICKS, 1, 1, 2);

/// The contracts, in the order of the model's graph, for an application with the choice `choice`.
#[must_use]
pub fn by_contract(choice: KernelChoice<'_>) -> NamedEntries {
    vec![
        ("feed", feed::entries(choice)),
        ("embed", embed::entries(choice)),
        ("norm", norm::entries(choice)),
        ("query_and_latent", query_and_latent::entries(choice)),
        ("query", query::entries(choice)),
        ("latent_and_key", latent_and_key::entries(choice)),
        ("latent_in", latent_in::entries(choice)),
        ("latent_in_apart", latent_in_apart::entries(choice)),
        ("latent_split", latent_split::entries(choice)),
        ("latent_rows", latent_rows::entries(choice)),
        ("attention_out", attention_out::entries(choice)),
        ("add_norm", add_norm::entries(choice)),
        ("dense_gate_up", dense_gate_up::entries(choice)),
        ("dense_act", dense_act::entries(choice)),
        ("dense_down", dense_down::entries(choice)),
        ("router_logits", router_logits::entries(choice)),
        ("router", router::entries(choice)),
        ("halved_experts", halved_experts::entries(choice)),
        (
            "halved_sorted_experts",
            halved_sorted_experts::entries(choice),
        ),
        ("halved_wide_experts", halved_wide_experts::entries(choice)),
        ("routed_experts", routed_experts::entries(choice)),
        ("head_rows", head_rows::entries(choice)),
        ("logits", logits::entries(choice)),
        ("sampler", sampler::entries(choice)),
        ("every_logits", every_logits::entries(choice)),
        ("every_sampler", every_sampler::entries(choice)),
    ]
}

/// **What an application says of these kernels, checked as it compiles.** The choice is the
/// attention's: at a token of each request the build without a causal mask is right, and so is the
/// one for draft tokens where it has the numbers of so many requests.
#[must_use]
pub const fn checked(choice: KernelChoice<'static>) -> KernelChoice<'static> {
    crate::places::checked(
        choice,
        &[
            &SIX_PIECES_ATTENTION.kernels,
            &SIX_PIECES_EXPERTS.kernels,
            &SIX_PIECES_ROW.kernels,
        ],
    )
}

/// The model's catalog for an application with a plan for each step size of `choice`. The plan
/// builder refuses a size that no kernel has, by that size. A contract whose text has a fault has
/// no entry here; the crate's test names it.
#[must_use]
pub fn catalog_for(choice: KernelChoice<'_>) -> KernelCatalogWire {
    catalog_of(1, choice.classes, by_contract(choice))
}
