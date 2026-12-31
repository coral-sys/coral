//! Generated from the crates beside this one, never edited by hand: `contract-scaffold sync` writes
//! it.
use coral_plan_schema::binary::ContractBuilds;

/// The contracts of `paged`, each from the crate that has it.
#[rustfmt::skip]
pub mod paged {
    pub use coral_kernel_h100_attention::contracts::paged::attention;
    pub use coral_kernel_h100_entries::contracts::paged::chosen_attention;
    pub use coral_kernel_h100_entries::contracts::paged::drafter;
    pub use coral_kernel_h100_entries::contracts::paged::entry_rows;
    pub use coral_kernel_h100_attention::contracts::paged::first_row;
    pub use coral_kernel_h100_attention::contracts::paged::flash_rows;
    pub use coral_kernel_h100_attention::contracts::paged::flash_split;
    pub use coral_kernel_h100_entries::contracts::paged::index_choice;
    pub use coral_kernel_h100_entries::contracts::paged::index_entry;
    pub use coral_kernel_h100_entries::contracts::paged::kept_rows;
    pub use coral_kernel_h100_attention::contracts::paged::kv_write;
    pub use coral_kernel_h100_attention::contracts::paged::latent_in;
    pub use coral_kernel_h100_attention::contracts::paged::latent_rows_long;
    pub use coral_kernel_h100_attention::contracts::paged::latent_split;
    pub use coral_kernel_h100_entries::contracts::paged::prompt_attention;
    pub use coral_kernel_h100_attention::contracts::paged::split_kv;
    pub use coral_kernel_h100_entries::contracts::paged::window_attention;
}

/// The contracts of `products`, each from the crate that has it.
#[rustfmt::skip]
pub mod products {
    pub use coral_kernel_h100_products::contracts::products::fp8_groups;
    pub use coral_kernel_h100_products::contracts::products::fp8_head;
    pub use coral_kernel_h100_products::contracts::products::fp8_many_rows;
    pub use coral_kernel_h100_products::contracts::products::fp8_matmul;
    pub use coral_kernel_h100_products::contracts::products::matmul;
}

/// The contracts of `rows`, each from the crate that has it.
#[rustfmt::skip]
pub mod rows {
    pub use coral_kernel_h100_rows::contracts::rows::add_norm;
    pub use coral_kernel_h100_rows::contracts::rows::collective;
    pub use coral_kernel_h100_rows::contracts::rows::cut_silu_and_mul;
    pub use coral_kernel_h100_rows::contracts::rows::draft_head;
    pub use coral_kernel_h100_rows::contracts::rows::draft_input;
    pub use coral_kernel_h100_rows::contracts::rows::embed;
    pub use coral_kernel_h100_experts::contracts::rows::experts;
    pub use coral_kernel_h100_experts_fp8::contracts::rows::experts_folded_many_fp8;
    pub use coral_kernel_h100_experts::contracts::rows::experts_folded_sorted;
    pub use coral_kernel_h100_experts_fp8::contracts::rows::experts_folded_sorted_fp8;
    pub use coral_kernel_h100_experts_fp8::contracts::rows::experts_fp4_tiled;
    pub use coral_kernel_h100_experts_fp8::contracts::rows::experts_fp8;
    pub use coral_kernel_h100_experts::contracts::rows::experts_halved_live;
    pub use coral_kernel_h100_experts::contracts::rows::experts_halved_wide;
    pub use coral_kernel_h100_experts_fp8::contracts::rows::experts_in_two_fp8;
    pub use coral_kernel_h100_experts::contracts::rows::experts_routed;
    pub use coral_kernel_h100_rows::contracts::rows::feed_token;
    pub use coral_kernel_h100_rows::contracts::rows::gate;
    pub use coral_kernel_h100_rows::contracts::rows::gated_act;
    pub use coral_kernel_h100_rows::contracts::rows::head_rows;
    pub use coral_kernel_h100_rows::contracts::rows::hyper;
    pub use coral_kernel_h100_rows::contracts::rows::lists_alike;
    pub use coral_kernel_h100_rows::contracts::rows::norm;
    pub use coral_kernel_h100_rows::contracts::rows::norm_plus_one;
    pub use coral_kernel_h100_rows::contracts::rows::norm_rotary;
    pub use coral_kernel_h100_rows::contracts::rows::norm_rounded;
    pub use coral_kernel_h100_rows::contracts::rows::quantize;
    pub use coral_kernel_h100_rows::contracts::rows::quantize_mx;
    pub use coral_kernel_h100_recurrent::contracts::rows::recurrent_beside;
    pub use coral_kernel_h100_recurrent::contracts::rows::recurrent_drafts;
    pub use coral_kernel_h100_recurrent::contracts::rows::recurrent_in_place;
    pub use coral_kernel_h100_recurrent::contracts::rows::recurrent_runs;
    pub use coral_kernel_h100_recurrent::contracts::rows::recurrent_step;
    pub use coral_kernel_h100_rows::contracts::rows::rope_rows;
    pub use coral_kernel_h100_rows::contracts::rows::rotary;
    pub use coral_kernel_h100_rows::contracts::rows::router_root_softplus;
    pub use coral_kernel_h100_rows::contracts::rows::sample;
    pub use coral_kernel_h100_rows::contracts::rows::shared_add;
    pub use coral_kernel_h100_rows::contracts::rows::short_rows;
    pub use coral_kernel_h100_rows::contracts::rows::silu_and_mul;
}

/// Every contract of this device, by crate and group.
#[rustfmt::skip]
pub const ALL: &[&[ContractBuilds]] = &[
    coral_kernel_h100_attention::contracts::paged::ALL,
    coral_kernel_h100_entries::contracts::paged::ALL,
    coral_kernel_h100_experts::contracts::rows::ALL,
    coral_kernel_h100_experts_fp8::contracts::rows::ALL,
    coral_kernel_h100_products::contracts::products::ALL,
    coral_kernel_h100_recurrent::contracts::rows::ALL,
    coral_kernel_h100_rows::contracts::rows::ALL,
];
