//! **What the kernels of the mesh are, each by the name of its contract** ([`KERNELS`]), and
//! [`declared`], which asks it. A server's startup holds each launch of a plan against what stands
//! here. A kernel that is not in the table is none, whatever a plan calls it.
use crate::launch_digests::LAUNCH_DIGESTS;
use crate::binaries::ranks::pictures_5376::BUILT_FOR_PICTURES;
use crate::binaries::ranks::width_5376::BUILT_FOR;
use crate::v6e::{
    deepseek2_digests, deepseek4_digests, gemma3_digests, llama31_digests, pictures_digests,
};
use crate::pools::{v4, width_2048, v6e, LATENTS_2, MAX_SLOTS, MOST_PAGES, SLOTS_4_2};
use crate::contracts::{dealt, ranks};
use coral_plan_contract_builders::card::of_card;
use coral_plan_schema::binary::NamedBuilds;
use coral_plan_schema::declared::{builds_of, codes, CardKernel, DeclaredText, DeclaredWire};

/// The most rows of a step, of all forms.
const ROWS: i64 = v6e::ROWS as i64;
/// The most requests of a step.
const REQUESTS: i64 = v6e::REQUESTS as i64;
/// The most pages of a pool, and of one with the half of a layer's heads.
const PAGES: i64 = v6e::PAGES as i64;
const PAGES_OWN: i64 = width_2048::PAGES as i64;
const _: () = assert!(MOST_PAGES <= v6e::PAGES && MOST_PAGES <= width_2048::PAGES);
const _: () = assert!(MAX_SLOTS <= v6e::REQUESTS && width_2048::REQUESTS == v6e::REQUESTS);
const _: () = assert!(width_2048::ROWS == v6e::ROWS);
/// The most pages of a pool of latents.
const LATENT_PAGES: i64 = LATENTS_2.MAX_PAGES as i64;
/// The most rows, requests and pages of the form whose pages are dealt to the chips. The kernels
/// that it shares with the others have as many rows.
const DEALT_ROWS: i64 = crate::pools::dealt::ROWS as i64;
const DEALT_REQUESTS: i64 = crate::pools::dealt::REQUESTS as i64;
const DEALT_PAGES: i64 = crate::pools::dealt::PAGES as i64;
const _: () = assert!(DEALT_ROWS <= ROWS && DEALT_REQUESTS <= REQUESTS);
/// The most rows of a step of DeepSeek-V4-Flash.
const ROWS_V4: i64 = v4::ROWS as i64;
/// The most rows, requests and pages of the kernels that only Gemma 3 27B has, and pages of its
/// layers with a window: a chip of 32 GB has room for more pages than those of the other models.
const ROWS_5376: i64 = 1_024;
const REQUESTS_5376: i64 = SLOTS_4_2 as i64;
const PAGES_5376: i64 = BUILT_FOR[0] as i64;
/// The most pages of any store.
const MOST_OF_ALL: i64 = if PAGES < PAGES_5376 {
    PAGES_5376
} else {
    PAGES
};
const OF_A_WINDOW: i64 = BUILT_FOR[1] as i64;
/// The most pages of the whole text's store with pictures.
const WITH_PICTURES: i64 = BUILT_FOR_PICTURES[0] as i64;

/// The most pictures of a launch of the picture's encoder.
const PICTURES: i64 = 1;

const fn kernel(text: &'static DeclaredText, most: &'static [i64]) -> CardKernel {
    CardKernel {
        text,
        most,
        without: &[],
    }
}

/// The contracts that a server runs, sorted by name, each with the most of each size.
pub const KERNELS: &[CardKernel] = &[
    kernel(&ranks::all_adds::TEXT, &[ROWS]),
    kernel(&ranks::all_angles::TEXT, &[ROWS]),
    kernel(&ranks::all_attend::TEXT, &[ROWS, REQUESTS, PAGES]),
    kernel(
        &ranks::v4_attention::all_attend_entries::TEXT,
        &[
            v4::ROWS as i64,
            v4::REQUESTS as i64,
            v4::WINDOW_PAGES as i64,
            v4::ENTRY_PAGES as i64,
        ],
    ),
    kernel(
        &ranks::v4_attention::all_attend_entries_groups::TEXT,
        &[
            v4::ROWS as i64,
            v4::REQUESTS as i64,
            v4::WINDOW_PAGES as i64,
            v4::ENTRY_PAGES as i64,
        ],
    ),
    kernel(
        &ranks::pictures::all_attend_group::TEXT,
        &[ROWS_5376, REQUESTS_5376, WITH_PICTURES],
    ),
    kernel(
        &ranks::pictures::all_attend_group_slid::TEXT,
        &[ROWS_5376, REQUESTS_5376, OF_A_WINDOW],
    ),
    kernel(
        &ranks::latent::all_attend_latent::TEXT,
        &[ROWS, REQUESTS, LATENT_PAGES],
    ),
    kernel(
        &ranks::attention::all_attend_own_heads::TEXT,
        &[ROWS, REQUESTS, PAGES_OWN],
    ),
    kernel(
        &ranks::windowed::all_attend_scaled::TEXT,
        &[ROWS_5376, REQUESTS_5376, PAGES_5376],
    ),
    kernel(
        &ranks::windowed::all_attend_slid::TEXT,
        &[ROWS_5376, REQUESTS_5376, OF_A_WINDOW],
    ),
    kernel(
        &ranks::v4_attention::all_attend_taken_entries::TEXT,
        &[
            v4::ROWS as i64,
            v4::REQUESTS as i64,
            v4::WINDOW_PAGES as i64,
            v4::ENTRY_PAGES as i64,
        ],
    ),
    kernel(
        &ranks::v4_attention::all_attend_taken_entries_groups::TEXT,
        &[
            v4::ROWS as i64,
            v4::REQUESTS as i64,
            v4::WINDOW_PAGES as i64,
            v4::ENTRY_PAGES as i64,
        ],
    ),
    kernel(
        &ranks::v4_attention::all_attend_window::TEXT,
        &[
            v4::ROWS as i64,
            v4::REQUESTS as i64,
            v4::WINDOW_PAGES as i64,
        ],
    ),
    kernel(
        &ranks::v4_attention::all_attend_window_groups::TEXT,
        &[
            v4::ROWS as i64,
            v4::REQUESTS as i64,
            v4::WINDOW_PAGES as i64,
        ],
    ),
    kernel(&ranks::attention::all_attention_gate::TEXT, &[ROWS]),
    kernel(
        &ranks::v4_search::all_choices_of_entries::TEXT,
        &[v4::ROWS as i64, v4::REQUESTS as i64, v4::ENTRY_PAGES as i64],
    ),
    kernel(&ranks::v4_rows::all_copies::TEXT, &[ROWS_V4]),
    kernel(&ranks::attention::all_cut_gates::TEXT, &[ROWS]),
    kernel(&ranks::v4_rows::all_cut_gates_mul::TEXT, &[ROWS_V4]),
    kernel(&ranks::all_embeds::TEXT, &[ROWS]),
    kernel(&ranks::pictures::all_embeds_auxiliary::TEXT, &[ROWS_5376]),
    kernel(&ranks::windowed::all_embeds_by_rows::TEXT, &[ROWS_5376]),
    kernel(&ranks::all_embeds_fed::TEXT, &[ROWS]),
    kernel(&ranks::windowed::all_embeds_fed_by_rows::TEXT, &[ROWS_5376]),
    kernel(
        &ranks::pictures::all_embeds_none_auxiliary::TEXT,
        &[ROWS_5376],
    ),
    kernel(&ranks::v4_rows::all_embeds_of_one_table::TEXT, &[ROWS_V4]),
    kernel(
        &ranks::v4_entries::all_entry_rows::TEXT,
        &[
            v4::ROWS as i64,
            v4::REQUESTS as i64,
            v4::WINDOW_PAGES as i64,
            v4::ENTRY_PAGES as i64,
        ],
    ),
    kernel(
        &ranks::v4_entries::all_entry_rows_of_128::TEXT,
        &[
            v4::ROWS as i64,
            v4::REQUESTS as i64,
            v4::WINDOW_PAGES as i64,
            v4::ENTRY_PAGES as i64,
        ],
    ),
    kernel(&ranks::experts::all_experts::TEXT, &[ROWS]),
    kernel(&ranks::v4_rows::all_experts_and_product::TEXT, &[ROWS_V4]),
    kernel(&ranks::experts::all_experts_shared::TEXT, &[ROWS]),
    kernel(&ranks::all_feeds_once::TEXT, &[ROWS, REQUESTS]),
    kernel(&ranks::all_gate::TEXT, &[ROWS]),
    kernel(&ranks::windowed::all_gelu_gates::TEXT, &[ROWS_5376]),
    kernel(&ranks::v4_rows::all_grouped_products::TEXT, &[ROWS_V4]),
    kernel(&ranks::recurrent::all_head_norms::TEXT, &[ROWS]),
    kernel(&ranks::all_heads_greedy::TEXT, &[ROWS]),
    kernel(&ranks::pictures::all_heads_greedy_unfed::TEXT, &[ROWS_5376]),
    kernel(&ranks::all_heads_once::TEXT, &[ROWS]),
    kernel(&ranks::all_heads_sampled::TEXT, &[ROWS]),
    kernel(
        &ranks::v4_entries::all_index_entry_rows::TEXT,
        &[
            v4::ROWS as i64,
            v4::REQUESTS as i64,
            v4::WINDOW_PAGES as i64,
            v4::ENTRY_PAGES as i64,
        ],
    ),
    // Llama's store and Gemma's of the whole text.
    kernel(&ranks::all_keep::TEXT, &[ROWS, REQUESTS, MOST_OF_ALL]),
    kernel(
        &ranks::attention::all_keep_own_head::TEXT,
        &[ROWS, REQUESTS, PAGES_OWN],
    ),
    kernel(
        &ranks::windowed::all_keep_slid::TEXT,
        &[ROWS_5376, REQUESTS_5376, WITH_PICTURES],
    ),
    kernel(
        &ranks::latent::all_latent_in::TEXT,
        &[ROWS, REQUESTS, LATENT_PAGES],
    ),
    kernel(&ranks::v4_rows::all_mix_in::TEXT, &[ROWS_V4]),
    kernel(&ranks::v4_rows::all_mix_last::TEXT, &[ROWS_V4]),
    kernel(&ranks::v4_rows::all_mix_out::TEXT, &[ROWS_V4]),
    kernel(&ranks::v4_rows::all_mix_out_in::TEXT, &[ROWS_V4]),
    kernel(&ranks::attention::all_norm_queries::TEXT, &[ROWS]),
    kernel(&ranks::all_norms::TEXT, &[ROWS]),
    kernel(&ranks::windowed::all_norms_of_heads::TEXT, &[ROWS_5376]),
    kernel(&ranks::v4_rows::all_norms_of_one_weight::TEXT, &[ROWS_V4]),
    kernel(&ranks::dense::all_norms_plus_one::TEXT, &[ROWS]),
    kernel(&ranks::all_picked_heads_greedy::TEXT, &[ROWS, ROWS]),
    kernel(
        &ranks::dense::all_picked_heads_greedy_plus_one::TEXT,
        &[ROWS, ROWS],
    ),
    kernel(
        &ranks::pictures::all_picked_heads_greedy_unfed_plus_one::TEXT,
        &[ROWS_5376, ROWS_5376],
    ),
    kernel(&ranks::all_picked_heads_once::TEXT, &[ROWS, ROWS]),
    kernel(
        &ranks::dense::all_picked_heads_once_plus_one::TEXT,
        &[ROWS, ROWS],
    ),
    kernel(
        &ranks::dense::all_picked_heads_plus_one::TEXT,
        &[ROWS_5376, ROWS_5376],
    ),
    kernel(&ranks::all_picked_heads_sampled::TEXT, &[ROWS, ROWS]),
    kernel(&ranks::picture::all_picture_attends::TEXT, &[PICTURES]),
    kernel(
        &ranks::picture_cut::all_picture_attends_rows::TEXT,
        &[PICTURES],
    ),
    kernel(
        &ranks::picture::all_picture_biased_positions::TEXT,
        &[PICTURES],
    ),
    kernel(&ranks::picture::all_picture_biased_sums::TEXT, &[PICTURES]),
    kernel(&ranks::picture::all_picture_biases::TEXT, &[PICTURES]),
    kernel(
        &ranks::picture_cut::all_picture_biases_joined::TEXT,
        &[PICTURES],
    ),
    kernel(&ranks::picture::all_picture_gelus::TEXT, &[PICTURES]),
    kernel(&ranks::picture::all_picture_layer_norms::TEXT, &[PICTURES]),
    kernel(
        &ranks::picture_cut::all_picture_layer_norms_joined::TEXT,
        &[PICTURES],
    ),
    kernel(&ranks::picture::all_picture_means::TEXT, &[PICTURES]),
    kernel(
        &ranks::picture::all_picture_norms_plus_one::TEXT,
        &[PICTURES],
    ),
    kernel(&ranks::picture::all_picture_patches::TEXT, &[PICTURES]),
    kernel(
        &ranks::picture_cut::all_picture_patches_cut::TEXT,
        &[PICTURES],
    ),
    kernel(&ranks::picture::all_picture_products::TEXT, &[PICTURES]),
    kernel(&ranks::picture::all_picture_projections::TEXT, &[PICTURES]),
    kernel(
        &ranks::pictures::all_picture_projections_kept::TEXT,
        &[PICTURES],
    ),
    kernel(&ranks::all_products::TEXT, &[ROWS]),
    kernel(&ranks::coded::all_products_in_codes::TEXT, &[ROWS]),
    kernel(
        &ranks::v4_rows::all_products_in_codes_summed::TEXT,
        &[ROWS_V4],
    ),
    kernel(&ranks::all_products_summed::TEXT, &[ROWS]),
    kernel(&ranks::v4_rows::all_queries::TEXT, &[ROWS_V4]),
    kernel(&ranks::v4_rows::all_raw_products::TEXT, &[ROWS_V4]),
    kernel(&ranks::v4_rows::all_raw_products_of_own::TEXT, &[ROWS_V4]),
    kernel(
        &ranks::v4_stores::all_raw_rows::TEXT,
        &[
            v4::ROWS as i64,
            v4::REQUESTS as i64,
            v4::WINDOW_PAGES as i64,
        ],
    ),
    kernel(
        &ranks::v4_stores::all_raw_rows_of_two::TEXT,
        &[
            v4::ROWS as i64,
            v4::REQUESTS as i64,
            v4::WINDOW_PAGES as i64,
        ],
    ),
    kernel(&ranks::v4_rows::all_rounded_rows::TEXT, &[ROWS_V4]),
    kernel(&ranks::experts::all_routes::TEXT, &[ROWS]),
    kernel(&ranks::v4_rows::all_routes_biased::TEXT, &[ROWS_V4]),
    kernel(&ranks::v4_rows::all_routes_named::TEXT, &[ROWS_V4]),
    kernel(&ranks::windowed::all_scales::TEXT, &[ROWS_5376]),
    kernel(&ranks::all_turn::TEXT, &[ROWS]),
    kernel(&ranks::attention::all_turn_first::TEXT, &[ROWS]),
    kernel(&ranks::v4_rows::all_turned_back::TEXT, &[ROWS_V4]),
    kernel(
        &ranks::v4_stores::all_window_rows::TEXT,
        &[
            v4::ROWS as i64,
            v4::REQUESTS as i64,
            v4::WINDOW_PAGES as i64,
        ],
    ),
    kernel(&dealt::dealt_add::TEXT, &[DEALT_ROWS]),
    kernel(&dealt::dealt_angles::TEXT, &[DEALT_ROWS]),
    kernel(
        &dealt::dealt_attend::TEXT,
        &[DEALT_ROWS, DEALT_REQUESTS, DEALT_PAGES],
    ),
    kernel(&dealt::dealt_embed::TEXT, &[DEALT_ROWS]),
    kernel(&dealt::dealt_experts::TEXT, &[DEALT_ROWS]),
    kernel(&dealt::dealt_head::TEXT, &[DEALT_REQUESTS]),
    kernel(&dealt::dealt_head_greedy::TEXT, &[DEALT_REQUESTS]),
    kernel(&dealt::dealt_last_norm::TEXT, &[DEALT_ROWS]),
    kernel(
        &dealt::dealt_latent_in::TEXT,
        &[DEALT_ROWS, DEALT_REQUESTS, DEALT_PAGES],
    ),
    kernel(&dealt::dealt_norm::TEXT, &[DEALT_ROWS]),
    kernel(
        &dealt::dealt_picked_head::TEXT,
        &[DEALT_REQUESTS, DEALT_ROWS],
    ),
    kernel(
        &dealt::dealt_picked_head_greedy::TEXT,
        &[DEALT_REQUESTS, DEALT_ROWS],
    ),
    kernel(&dealt::dealt_product::TEXT, &[DEALT_ROWS]),
    kernel(&dealt::dealt_products::TEXT, &[DEALT_ROWS]),
    kernel(&dealt::dealt_products_summed::TEXT, &[DEALT_ROWS]),
    kernel(&dealt::dealt_routes::TEXT, &[DEALT_ROWS]),
];

/// The entries that the rows of each kernel name.
pub const BUILDS: &[&[NamedBuilds]] = &builds_of::<{ KERNELS.len() }>(KERNELS);

/// The digest of each entry of `tpu`'s form.
pub const CODES: &[(&str, [u8; 32])] = &codes::<{ LAUNCH_DIGESTS.len() }>(LAUNCH_DIGESTS);

/// Those of the forms for v6e, a list for each model.
pub const CODES_V6E: [&[(&str, [u8; 32])]; 5] = [
    &codes::<{ deepseek2_digests::LAUNCH_DIGESTS.len() }>(deepseek2_digests::LAUNCH_DIGESTS),
    &codes::<{ deepseek4_digests::LAUNCH_DIGESTS.len() }>(deepseek4_digests::LAUNCH_DIGESTS),
    &codes::<{ llama31_digests::LAUNCH_DIGESTS.len() }>(llama31_digests::LAUNCH_DIGESTS),
    &codes::<{ gemma3_digests::LAUNCH_DIGESTS.len() }>(gemma3_digests::LAUNCH_DIGESTS),
    &codes::<{ pictures_digests::LAUNCH_DIGESTS.len() }>(pictures_digests::LAUNCH_DIGESTS),
];

/// The digest of each entry of every form.
pub fn all_codes() -> impl Iterator<Item = &'static (&'static str, [u8; 32])> {
    CODES.iter().chain(CODES_V6E.into_iter().flatten())
}

/// The digest of `entry`; none for one that the table does not hold.
#[must_use]
pub fn table_digest_of(entry: &str) -> Option<[u8; 32]> {
    all_codes().find(|(name, _)| *name == entry).map(|c| c.1)
}

/// Variant `variant` of the kernel `name`, captured at the sizes `args` in the order of the
/// contract's header. `None`: no such kernel or variant, or sizes that its text refuses.
#[must_use]
pub fn declared(name: &str, variant: u64, args: &[i64]) -> Option<DeclaredWire> {
    of_card(KERNELS, table_digest_of, name, variant, args)
}
