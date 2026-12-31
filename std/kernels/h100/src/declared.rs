//! **What the H100's kernels are, each by the name of its contract** ([`KERNELS`]): the one table
//! from a name to the function that gives a variant of it and to the most of each size, and
//! [`declared`], which asks it. A startup holds each launch of a plan against what stands here. It
//! is made of the contracts' texts alone: no catalog, and nothing that a plan says.
//!
//! A kernel that is not in the table is none, whatever a plan calls it. The crate's test `declared`
//! names each contract that is not in it, with the reason.
use crate::collective_digests::COLLECTIVE_DIGESTS;
use crate::contracts::{paged, products, rows};
use crate::launch_digests::LAUNCH_DIGESTS;
use coral_plan_schema::binary::NamedBuilds;
use coral_plan_contract_builders::card::of_card;
use coral_plan_schema::declared::{builds_of, codes, CardKernel, DeclaredText, DeclaredWire};

/// The most rows that a step may have, and the most requests, picks and kept words, of which there
/// are no more than rows. Each kernel has a block or a lane for each token, and its text takes any
/// number; the matrix products are recorded up to so many. A text that takes fewer says so itself
/// (`requires!`, a build of a list).
const ROWS: i64 = 8_192;

/// The most rows of the kernels that a step of 12,288 or 16,384 rows of a prompt runs at so many,
/// and of no other kernel: each of them is asked for by its name on a card before it stands here
/// with this limit. The steps are those of Qwen3.6 FP8 with draft tokens, whose passes run some of
/// them too, and that of 16,384 rows of DeepSeek-V2-Lite.
const LONG_ROWS: i64 = 16_384;

/// The most requests of a delta rule for one token each: its launch has a block for each of 32
/// heads of a request along the grid's second side, and an H100 takes 65,535 there.
const REQUESTS_OF_32_HEADS: i64 = 65_535 / 32;

/// The most pages of a pool: the attentions keep the number of a position in 32 bits with a sign,
/// and a page has 16 positions or more. A variant whose pages have 64 takes a quarter of them and
/// says so in its text; a plan is written at the most pages of its own pool, so a smaller number
/// here would refuse a right one.
const PAGES: i64 = (i32::MAX / 16) as i64;

/// The kernel of `text`, with the most of each size. A plan may run each of its variants.
const fn kernel(text: &'static DeclaredText, most: &'static [i64]) -> CardKernel {
    CardKernel {
        text,
        most,
        without: &[],
    }
}

/// The contracts that a plan may run, sorted by name, each with the most of each size. A plan may
/// also run a contract's rows that no served target has.
pub const KERNELS: &[CardKernel] = &[
    kernel(&rows::norm_plus_one::add_norm_plus_one::TEXT, &[LONG_ROWS]),
    kernel(&rows::norm_rounded::add_norm_rounded::TEXT, &[LONG_ROWS]),
    kernel(
        &rows::norm_rounded::add_norm_rounded_by_row::TEXT,
        &[LONG_ROWS],
    ),
    kernel(&rows::add_norm::add_norm_split::TEXT, &[LONG_ROWS]),
    kernel(&rows::draft_head::add_rows::TEXT, &[ROWS]),
    kernel(&rows::gate::attention_gate::TEXT, &[LONG_ROWS]),
    kernel(&paged::drafter::block_attention::TEXT, &[ROWS, ROWS, PAGES]),
    kernel(&rows::collective::choice_of_parts_join::TEXT, &[ROWS]),
    kernel(
        &paged::chosen_attention::chosen_attention::TEXT,
        &[ROWS, ROWS, PAGES, PAGES],
    ),
    kernel(
        &rows::recurrent_drafts::conv_drafts_step::TEXT,
        &[ROWS, ROWS],
    ),
    kernel(&rows::recurrent_runs::conv_runs_step::TEXT, &[ROWS, ROWS]),
    kernel(&rows::recurrent_step::conv_step::TEXT, &[ROWS]),
    kernel(&rows::recurrent_in_place::conv_step_in_place::TEXT, &[ROWS]),
    kernel(
        &rows::recurrent_beside::conv_words_and_runs::TEXT,
        &[LONG_ROWS, ROWS],
    ),
    kernel(&rows::cut_silu_and_mul::cut_silu_and_mul::TEXT, &[ROWS]),
    kernel(&rows::draft_head::draft_head_start::TEXT, &[LONG_ROWS]),
    kernel(&rows::collective::draft_token_join::TEXT, &[ROWS]),
    kernel(&paged::drafter::drafter_chain::TEXT, &[ROWS, ROWS]),
    kernel(&paged::drafter::drafter_means::TEXT, &[ROWS]),
    kernel(&rows::embed::embed::TEXT, &[LONG_ROWS]),
    kernel(&rows::embed::embed_alike::TEXT, &[ROWS]),
    kernel(
        &paged::window_attention::entries_attention::TEXT,
        &[ROWS, ROWS, PAGES, PAGES],
    ),
    kernel(
        &paged::entry_rows::entry_row::TEXT,
        &[ROWS, ROWS, PAGES, PAGES],
    ),
    kernel(&rows::collective::expert_ids_join::TEXT, &[ROWS]),
    kernel(
        &rows::experts_in_two_fp8::experts_in_two_fp8::TEXT,
        &[LONG_ROWS, ROWS],
    ),
    kernel(&paged::attention::fa3::TEXT, &[ROWS, ROWS, PAGES]),
    kernel(&paged::flash_split::fa3_split::TEXT, &[ROWS, ROWS, PAGES]),
    kernel(
        &paged::first_row::fa3_split_from::TEXT,
        &[ROWS, ROWS, PAGES],
    ),
    kernel(&rows::feed_token::feed::TEXT, &[ROWS, ROWS]),
    kernel(&rows::experts::few_rows_experts_034::TEXT, &[ROWS]),
    kernel(&rows::sample::first_largest::TEXT, &[ROWS]),
    kernel(&rows::draft_head::first_largest_at_once::TEXT, &[ROWS]),
    kernel(
        &paged::flash_rows::flash_rows::TEXT,
        &[LONG_ROWS, ROWS, PAGES],
    ),
    kernel(&rows::experts::folded_experts::TEXT, &[ROWS, ROWS]),
    kernel(&rows::experts_fp8::folded_experts_fp8::TEXT, &[ROWS, ROWS]),
    kernel(
        &rows::experts_folded_many_fp8::folded_many_experts_fp8::TEXT,
        &[LONG_ROWS, ROWS],
    ),
    kernel(
        &rows::experts_folded_sorted::folded_sorted_experts::TEXT,
        &[ROWS, ROWS],
    ),
    kernel(
        &rows::experts_folded_sorted_fp8::folded_sorted_experts_fp8::TEXT,
        &[ROWS, ROWS],
    ),
    kernel(&products::fp8_groups::fp8_groups::TEXT, &[ROWS]),
    kernel(&products::fp8_head::fp8_head::TEXT, &[ROWS]),
    kernel(&products::fp8_many_rows::fp8_many1::TEXT, &[LONG_ROWS]),
    kernel(&products::fp8_many_rows::fp8_many2::TEXT, &[LONG_ROWS]),
    kernel(&products::fp8_many_rows::fp8_many3::TEXT, &[LONG_ROWS]),
    kernel(&products::fp8_matmul::fp8_matmul1::TEXT, &[ROWS]),
    kernel(&products::fp8_matmul::fp8_matmul2::TEXT, &[ROWS]),
    kernel(&products::fp8_matmul::fp8_matmul3::TEXT, &[ROWS]),
    kernel(&rows::gated_act::gated_act::TEXT, &[ROWS]),
    kernel(
        &rows::recurrent_beside::gated_delta_drafts_and_runs::TEXT,
        &[LONG_ROWS, ROWS],
    ),
    kernel(
        &rows::recurrent_drafts::gated_delta_drafts_step::TEXT,
        &[ROWS, ROWS],
    ),
    kernel(
        &rows::recurrent_runs::gated_delta_prompt::TEXT,
        &[ROWS, ROWS],
    ),
    kernel(
        &rows::recurrent_step::gated_delta_step::TEXT,
        &[REQUESTS_OF_32_HEADS],
    ),
    kernel(
        &rows::recurrent_in_place::gated_delta_step_in_place::TEXT,
        &[REQUESTS_OF_32_HEADS],
    ),
    kernel(&rows::gate::gated_norm::TEXT, &[ROWS]),
    kernel(&rows::collective::gather_rows_join::TEXT, &[]),
    kernel(
        &rows::experts_halved_live::halved_experts_live::TEXT,
        &[ROWS, ROWS],
    ),
    kernel(
        &rows::experts_halved_live::halved_sorted_experts_live::TEXT,
        &[ROWS, ROWS],
    ),
    kernel(
        &rows::experts_halved_wide::halved_wide_experts_live::TEXT,
        &[LONG_ROWS, ROWS],
    ),
    kernel(&rows::collective::head_join::TEXT, &[ROWS]),
    kernel(&rows::head_rows::head_rows::TEXT, &[ROWS, LONG_ROWS]),
    kernel(&rows::hyper::hyper_copies::TEXT, &[ROWS]),
    kernel(&rows::hyper::hyper_in::TEXT, &[ROWS]),
    kernel(&rows::hyper::hyper_in_by_parts::TEXT, &[ROWS]),
    kernel(&rows::hyper::hyper_last::TEXT, &[ROWS]),
    kernel(&rows::hyper::hyper_out::TEXT, &[ROWS]),
    kernel(&rows::hyper::hyper_out_in::TEXT, &[ROWS]),
    kernel(&rows::hyper::hyper_out_in_by_parts::TEXT, &[ROWS]),
    kernel(
        &paged::index_choice::index_choice::TEXT,
        &[ROWS, ROWS, PAGES],
    ),
    kernel(
        &paged::index_choice::index_choice_many::TEXT,
        &[ROWS, ROWS, PAGES],
    ),
    kernel(
        &paged::index_entry::index_entry_row::TEXT,
        &[ROWS, ROWS, PAGES, PAGES],
    ),
    kernel(
        &paged::entry_rows::keep_raw_rows::TEXT,
        &[ROWS, ROWS, PAGES],
    ),
    kernel(&paged::drafter::kept_row_alone::TEXT, &[ROWS, ROWS, PAGES]),
    kernel(&paged::drafter::kept_row_norm::TEXT, &[ROWS]),
    kernel(&paged::kv_write::kv_write::TEXT, &[LONG_ROWS, ROWS, PAGES]),
    kernel(
        &paged::latent_in::latent_in::TEXT,
        &[LONG_ROWS, ROWS, PAGES],
    ),
    kernel(
        &paged::latent_in::latent_in_apart::TEXT,
        &[LONG_ROWS, ROWS, PAGES],
    ),
    kernel(
        &paged::latent_rows_long::latent_rows_long::TEXT,
        &[LONG_ROWS, ROWS, PAGES],
    ),
    kernel(
        &paged::latent_split::latent_split::TEXT,
        &[ROWS, ROWS, PAGES],
    ),
    kernel(&rows::lists_alike::lists_alike::TEXT, &[ROWS, ROWS]),
    kernel(&products::matmul::matmul1::TEXT, &[LONG_ROWS]),
    kernel(&products::matmul::matmul1_f32::TEXT, &[LONG_ROWS]),
    kernel(&products::matmul::matmul2::TEXT, &[LONG_ROWS]),
    kernel(&products::matmul::matmul2_f32::TEXT, &[ROWS]),
    kernel(&products::matmul::matmul3::TEXT, &[ROWS]),
    kernel(&products::matmul::matmul5_f32::TEXT, &[ROWS]),
    kernel(&rows::draft_input::mtp_in_fc::TEXT, &[LONG_ROWS]),
    kernel(&rows::norm::norm::TEXT, &[LONG_ROWS]),
    kernel(&rows::norm::norm_by_width::TEXT, &[ROWS]),
    kernel(&rows::norm_plus_one::norm_plus_one::TEXT, &[LONG_ROWS]),
    kernel(&rows::norm_rotary::norm_rotary::TEXT, &[LONG_ROWS]),
    kernel(&rows::lists_alike::one_list_alike::TEXT, &[ROWS, ROWS]),
    kernel(
        &paged::prompt_attention::prompt_chosen::TEXT,
        &[ROWS, ROWS, PAGES, PAGES],
    ),
    kernel(
        &paged::prompt_attention::prompt_chosen_at_once::TEXT,
        &[ROWS, ROWS, PAGES, PAGES],
    ),
    kernel(
        &paged::prompt_attention::prompt_entries::TEXT,
        &[ROWS, ROWS, PAGES, PAGES],
    ),
    kernel(&rows::quantize::quantize_by_group::TEXT, &[LONG_ROWS]),
    kernel(&rows::quantize_mx::quantize_mx_by_group::TEXT, &[ROWS]),
    kernel(&paged::drafter::query_and_block::TEXT, &[ROWS, ROWS, PAGES]),
    kernel(
        &paged::kept_rows::query_and_kept_row::TEXT,
        &[ROWS, ROWS, PAGES],
    ),
    kernel(&rows::gate::recurrent_norm::TEXT, &[ROWS]),
    kernel(&rows::rope_rows::rope::TEXT, &[LONG_ROWS]),
    kernel(&rows::rotary::rotary_qk::TEXT, &[ROWS]),
    kernel(
        &rows::experts_routed::routed_experts_live::TEXT,
        &[ROWS, ROWS],
    ),
    kernel(&rows::experts::router::TEXT, &[LONG_ROWS]),
    kernel(&rows::experts::router_bf16::TEXT, &[LONG_ROWS]),
    kernel(&rows::router_root_softplus::router_by_token::TEXT, &[ROWS]),
    kernel(&rows::router_root_softplus::router_choice::TEXT, &[ROWS]),
    kernel(&rows::router_root_softplus::router_on_each::TEXT, &[ROWS]),
    kernel(
        &rows::router_root_softplus::router_root_softplus::TEXT,
        &[ROWS],
    ),
    kernel(&rows::router_root_softplus::router_weights::TEXT, &[ROWS]),
    kernel(&rows::sample::sampler::TEXT, &[ROWS]),
    kernel(&rows::gate::shared_expert_add::TEXT, &[ROWS]),
    kernel(&rows::short_rows::short_norms::TEXT, &[ROWS]),
    kernel(&rows::silu_and_mul::silu_and_mul::TEXT, &[LONG_ROWS]),
    kernel(
        &rows::experts_fp4_tiled::sorted_fp4_experts::TEXT,
        &[ROWS, ROWS],
    ),
    kernel(
        &paged::entry_rows::split_entry_row::TEXT,
        &[ROWS, ROWS, PAGES, PAGES],
    ),
    kernel(&paged::split_kv::split_kv::TEXT, &[ROWS, PAGES]),
    kernel(&rows::collective::sum_join::TEXT, &[ROWS]),
    kernel(&rows::shared_add::sum_of_one::TEXT, &[ROWS]),
    kernel(&rows::collective::sum_to_owner_join::TEXT, &[ROWS]),
    kernel(&rows::draft_head::turn_rows::TEXT, &[LONG_ROWS]),
    kernel(&rows::short_rows::unturn_and_round::TEXT, &[ROWS]),
    kernel(
        &paged::window_attention::window_attention::TEXT,
        &[ROWS, ROWS, PAGES],
    ),
];

/// The builds that the rows of each kernel name, for the judge of a start: the constants that the
/// contracts read.
pub const BUILDS: &[&[NamedBuilds]] = &builds_of::<{ KERNELS.len() }>(KERNELS);

/// The launch digest of each build, from the generated table: of its code and its launch key,
/// without grid and block.
pub const CODES: &[(&str, [u8; 32])] = &codes::<{ LAUNCH_DIGESTS.len() }>(LAUNCH_DIGESTS);

/// The digest of each collective, by which a start holds the one in [`CODES`].
pub const COLLECTIVES: &[(&str, [u8; 32])] =
    &codes::<{ COLLECTIVE_DIGESTS.len() }>(COLLECTIVE_DIGESTS);

/// **The launch digest of `entry`** ([`CODES`]). None for an entry that the table does not hold.
#[must_use]
pub fn table_digest_of(entry: &str) -> Option<[u8; 32]> {
    CODES.iter().find(|(name, _)| *name == entry).map(|c| c.1)
}

/// Variant `variant` of the kernel `name`, captured at the sizes `args` in the order of the
/// contract's header, with the digest of each launch. `None`: no such kernel or variant, a size
/// below 1 or above its most, one that the text refuses, or a build without a digest.
#[must_use]
pub fn declared(name: &str, variant: u64, args: &[i64]) -> Option<DeclaredWire> {
    of_card(KERNELS, table_digest_of, name, variant, args)
}
