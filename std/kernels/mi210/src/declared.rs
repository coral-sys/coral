//! **What the MI210's kernels are, each by the name of its contract** ([`KERNELS`]): the one table
//! from a name to the function that gives a variant of it and to the most of each size, and
//! [`declared`], which asks it. A server's startup holds each launch of a plan against what stands
//! here. It is made of the contracts' texts alone: no catalog, and nothing that a plan says.
//!
//! A kernel that is not in the table is none, whatever a plan calls it.
//! A bound on a size may stand here alone: the table is the target root's own, as the texts are,
//! and no plan has a say in it.
use crate::collective_digests::COLLECTIVE_DIGESTS;
use crate::contracts;
use crate::launch_digests::LAUNCH_DIGESTS;
use crate::pools::{MORE_BLOCKS, MOST_PAGES};
use coral_plan_schema::binary::NamedBuilds;
use coral_plan_contract_builders::card::of_card;
use coral_plan_schema::declared::{builds_of, codes, CardKernel, DeclaredText, DeclaredWire};

/// The most rows of a step, and so the most gathered rows and kept words: the bound that the
/// kernels' `.family` entries in `kernels/gfx90a` state of their own 32-bit words and pointers. A
/// text may say a tighter one.
const ROWS: i64 = 16_384;

/// The most requests of a step, by the attentions' `.family` entries.
const REQUESTS: i64 = 1_024;

/// The most blocks along the rows of a step: one for each row and each request, and `MORE_BLOCKS`.
/// A text says the tighter bound for its step.
const BLOCKS: i64 = 2 * ROWS + MORE_BLOCKS as i64;

/// The most pages of a pool.
const PAGES: i64 = MOST_PAGES as i64;

/// The most rows that a gather of both cards joins: the largest step whose sums and gathers had run
/// on two cards on 28 December 2026. RCCL names no end of its own, and nobody looked past this one.
const JOINED: i64 = 2_432;

/// The most rows that a sum of both cards joins: the largest that was tried. Sums of 2,432, 2,433,
/// 3,648, 4,400 and 4,864 rows of 4,096 and of 5,376 numbers were right to the bit on two cards on
/// 29 December 2026, 40 behind each other and 64 in a captured graph.
const SUMMED: i64 = 4_864;

/// The most pictures of a step. The generated kernels count a picture's 4,096 places times a width
/// in signed 32 bits and check nothing: at width 1,152 that is wrong from 456 pictures on.
const PICTURES: i64 = 1;

/// The kernel of `text`, with the most of each size, and the variants that nothing may run.
const fn kernel(
    text: &'static DeclaredText,
    most: &'static [i64],
    without: &'static [u64],
) -> CardKernel {
    CardKernel {
        text,
        most,
        without,
    }
}

/// The contracts that a server runs, sorted by name, each with the most of each size. The tokens of
/// a step that `word_join` and `draft_word_join` bring to both cards are at most as many as the 32
/// words that the call moves.
pub const KERNELS: &[CardKernel] = &[
    kernel(
        &contracts::rows::add_norm::add_norm_split::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(
        &contracts::picture::attention::attend_picture_rows::TEXT,
        &[PICTURES],
        &[],
    ),
    kernel(
        &contracts::picture::generated::bias_add_layer_norm_generated::TEXT,
        &[PICTURES],
        &[],
    ),
    kernel(
        &contracts::picture::generated::bias_add_table_layer_norm_generated::TEXT,
        &[PICTURES],
        &[],
    ),
    kernel(
        &contracts::picture::generated::bias_gelu_generated::TEXT,
        &[PICTURES],
        &[],
    ),
    kernel(
        &contracts::picture::generated::bias_generated::TEXT,
        &[PICTURES],
        &[],
    ),
    kernel(
        &contracts::rows::draft_head::draft_head_input::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(
        &contracts::rows::draft_head::draft_head_pick::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(
        &contracts::rows::draft_head::draft_head_start::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(
        &contracts::rows::draft_head::draft_start_rows::TEXT,
        &[ROWS, ROWS],
        &[],
    ),
    kernel(
        &contracts::rows::collective::draft_word_join::TEXT,
        &[32],
        &[],
    ),
    kernel(&contracts::rows::embed::embed::TEXT, &[ROWS], &[]),
    kernel(
        &contracts::rows::embed_auxiliary::embed_auxiliary::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(
        &contracts::rows::embed_auxiliary::embed_none_auxiliary::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(&contracts::rows::embed::embed_rows::TEXT, &[ROWS], &[]),
    kernel(&contracts::rows::feed_token::feed::TEXT, &[ROWS, ROWS], &[]),
    kernel(
        &contracts::products::by_input::few_rows1_by_input::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(
        &contracts::products::by_input::few_rows3_by_input::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(&contracts::rows::gated_act::gated_act::TEXT, &[ROWS], &[]),
    kernel(&contracts::rows::gated_gelu::gated_gelu::TEXT, &[ROWS], &[]),
    kernel(
        &contracts::rows::collective::head_join::TEXT,
        &[JOINED],
        &[],
    ),
    kernel(
        &contracts::rows::head_rows::head_rows::TEXT,
        &[ROWS, ROWS],
        &[],
    ),
    kernel(
        &contracts::paged::kv_write::kv_write::TEXT,
        &[ROWS, REQUESTS, PAGES],
        &[],
    ),
    kernel(
        &contracts::paged::kv_write_slid::kv_write_slid::TEXT,
        &[ROWS, REQUESTS, PAGES],
        &[],
    ),
    kernel(&contracts::products::matmul::matmul1::TEXT, &[ROWS], &[]),
    kernel(
        &contracts::products::matmul::matmul1_by_input::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(&contracts::products::matmul::matmul2::TEXT, &[ROWS], &[]),
    kernel(
        &contracts::products::matmul::matmul2_by_input::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(&contracts::products::matmul::matmul3::TEXT, &[ROWS], &[]),
    kernel(
        &contracts::products::matmul::matmul3_by_input::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(
        &contracts::picture::products::matmul_picture::TEXT,
        &[PICTURES],
        &[],
    ),
    kernel(
        &contracts::picture::products::matmul_picture_of_part::TEXT,
        &[PICTURES],
        &[],
    ),
    kernel(
        &contracts::picture::products::matmul_picture_turned::TEXT,
        &[PICTURES],
        &[],
    ),
    kernel(
        &contracts::picture::generated::mean_generated::TEXT,
        &[PICTURES],
        &[],
    ),
    kernel(
        &contracts::paged::attention::mixed_ck::TEXT,
        &[ROWS, REQUESTS, PAGES],
        &[],
    ),
    kernel(
        &contracts::paged::attention::mixed_kv::TEXT,
        &[ROWS, REQUESTS, PAGES],
        &[],
    ),
    kernel(&contracts::rows::norm::norm::TEXT, &[ROWS], &[]),
    kernel(
        &contracts::rows::norm_generated::norm_add_norm_add_norm_generated::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(
        &contracts::rows::norm_generated::norm_of_add_norm_generated::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(
        &contracts::rows::norm_plus_one::norm_plus_one::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(
        &contracts::picture::generated::norm_plus_one_generated::TEXT,
        &[PICTURES],
        &[],
    ),
    kernel(
        &contracts::picture::generated::patches_generated::TEXT,
        &[PICTURES],
        &[],
    ),
    kernel(
        &contracts::picture::joins::patches_join::TEXT,
        &[PICTURES],
        &[],
    ),
    kernel(
        &contracts::paged::prefix::pfx_fwd::TEXT,
        &[ROWS, REQUESTS, PAGES],
        &[],
    ),
    kernel(
        &contracts::picture::joins::picture_rows_join::TEXT,
        &[PICTURES],
        &[],
    ),
    kernel(&contracts::rows::rope_rows::rope::TEXT, &[ROWS], &[]),
    kernel(&contracts::rows::draft_head::rotary_k::TEXT, &[ROWS], &[]),
    kernel(
        &contracts::rows::rotary_normed::rotary_normed_qk::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(&contracts::paged::rotary::rotary_qk::TEXT, &[ROWS], &[]),
    kernel(&contracts::rows::sample::sampler::TEXT, &[ROWS], &[]),
    kernel(
        &contracts::rows::embed_scaled::scale_rows::TEXT,
        &[ROWS],
        &[],
    ),
    kernel(&contracts::products::skinny::skinny1::TEXT, &[ROWS], &[]),
    kernel(&contracts::products::skinny::skinny2::TEXT, &[ROWS], &[]),
    kernel(&contracts::products::skinny::skinny3::TEXT, &[ROWS], &[]),
    // But for its last row, as `uattn` (`split_kv_slid`).
    kernel(
        &contracts::paged::attention::split_kv::TEXT,
        &[ROWS, PAGES, BLOCKS],
        &[6],
    ),
    kernel(
        &contracts::paged::attention_last::split_kv_last::TEXT,
        &[ROWS, PAGES],
        &[],
    ),
    kernel(
        &contracts::paged::attention::split_kv_rows::TEXT,
        &[ROWS, REQUESTS, PAGES, BLOCKS],
        &[],
    ),
    kernel(
        &contracts::paged::attention_slid::split_kv_rows_slid::TEXT,
        &[ROWS, REQUESTS, PAGES],
        &[],
    ),
    kernel(
        &contracts::paged::attention_slid::split_kv_slid::TEXT,
        &[ROWS, PAGES],
        &[],
    ),
    kernel(
        &contracts::products::by_input::store1_by_input::TEXT,
        &[],
        &[],
    ),
    kernel(
        &contracts::products::by_input::store2_by_input::TEXT,
        &[],
        &[],
    ),
    kernel(
        &contracts::products::by_input::store3_by_input::TEXT,
        &[],
        &[],
    ),
    kernel(&contracts::rows::collective::sum_join::TEXT, &[SUMMED], &[]),
    // But for its last row, a build with a window over a store of whole chats: Gemma's layers with
    // a window have a store of their own (`uattn_slid`).
    kernel(
        &contracts::paged::attention::uattn::TEXT,
        &[ROWS, REQUESTS, PAGES],
        &[3],
    ),
    kernel(
        &contracts::paged::attention_group::uattn_group::TEXT,
        &[ROWS, REQUESTS, PAGES],
        &[],
    ),
    kernel(
        &contracts::paged::attention_group::uattn_group_slid::TEXT,
        &[ROWS, REQUESTS, PAGES],
        &[],
    ),
    kernel(
        &contracts::paged::attention_slid::uattn_slid::TEXT,
        &[ROWS, REQUESTS, PAGES],
        &[],
    ),
    kernel(&contracts::rows::collective::word_join::TEXT, &[32], &[]),
];

/// The contracts of the source that no server of an MI210 runs, those of Qwen3.6's recurrent
/// layers: nobody asked them on such a card, so a plan that names one is refused. A plan of tests
/// may build with them.
pub const NOT_SERVED: &[&str] = &[];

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
/// contract's header, with the digest of each launch. `None`: no such kernel or variant, or sizes
/// that its text refuses.
#[must_use]
pub fn declared(name: &str, variant: u64, args: &[i64]) -> Option<DeclaredWire> {
    of_card(KERNELS, table_digest_of, name, variant, args)
}
