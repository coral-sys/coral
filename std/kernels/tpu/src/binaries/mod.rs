//! **The programs of the mesh and what each takes.** A program is one kernel: one unit of a plan
//! launches it once. It is made for one step size, so an operator has a list of programs, one for
//! each number of rows, and its name holds all sizes but two of Gemma's width: how many pages a
//! request may list (`TABLE_ROW`, a constant of [`crate::pools`]) and how many a store has
//! ([`ranks::width_5376::BUILT_FOR`]). Its arguments
//! are addresses of whole arrays alone, in the order of the lists in [`ranks::slots`]. The tables
//! that the host writes for a step (tokens, positions, settings, `slots`, `lens`, `starts`,
//! `pick_rows`) stand side by side in one block, each at an offset that a plan fixes; every other
//! array starts at its buffer's first byte. How many rows, requests and picks of a step are live
//! says no argument: `starts[Q]` is the number of live rows.
//!
//! `R` rows, `Q` requests, `P` picks. Shapes are row-major and those of a rank's own array, which
//! lies whole on its chip. **Every byte of a result is written, the rows past the live ones too**:
//! what they hold nobody promises and nobody reads. A pool is given and comes back in place, and
//! what the program does not name in it stays as it was.
use coral_plan_schema::binary::{all_laid_out, Binary, BinaryCall::Code, BinaryParam};

/// The program `entry` of the sizes `consts`, its rows first, that takes `params`. A crate that has
/// programs of its own sizes makes them by it too.
#[must_use]
pub const fn program(
    entry: &'static str,
    consts: &'static [(&'static str, usize)],
    params: &'static [BinaryParam],
) -> Binary {
    Binary {
        entry,
        call: Code,
        block: [1, 1, 1],
        consts,
        tune: &[],
        texts: &[],
        picks: &["ROWS"],
        masks: &[],
        params,
        structs: &[],
    }
}

/// The programs of one operator, a list by their rows: `ROWS` is the number of rows, or of picks,
/// that each is made for.
macro_rules! programs {
    ($(#[$doc:meta])* $list:ident, $params:ident, $stem:literal, [$(($name:literal, $value:expr)),*], [$($rows:literal),+]) => {
        programs!(@list [$(#[$doc])*] $list, $params, $stem, [("ROWS", 0) $(, ($name, $value))*], [$($rows),+]);
    };
    (@list [$(#[$doc:meta])*] $list:ident, $params:ident, $stem:literal, $consts:tt, [$($rows:literal),+]) => {
        $(#[$doc])*
        pub const $list: &[&Binary] = &[$(programs!(@one $params, $stem, $consts, $rows)),+];
    };
    (@one $params:ident, $stem:literal, [("ROWS", 0) $(, ($name:literal, $value:expr))*], $rows:literal) => {
        &$crate::binaries::program(
            concat!($stem, "_r", $rows, "_bf16"),
            &[("ROWS", $rows) $(, ($name, $value))*],
            $params,
        )
    };
}

/// Every list of programs that the tree has: each has its digest. Those of [`width_2048`] have none
/// yet, and no start takes a launch of them.
pub const ALL: &[&[&Binary]] = &[
    ranks::PRODUCTS_SUMMED_1792_4096,
    ranks::PRODUCTS_SUMMED_512_4096,
    ranks::PRODUCTS_4096_512,
    ranks::PRODUCTS_4096_128,
    ranks::PRODUCTS_4096_1792,
    ranks::EMBEDS_4096,
    ranks::ANGLES_64,
    ranks::NORMS_4096,
    ranks::ADDS_4096,
    ranks::TURNS_4_128,
    ranks::TURNS_1_128,
    ranks::GATES_1792,
    ranks::KEEPS_1,
    ranks::ATTENDS_4_1,
    ranks::HEADS_SAMPLED_128256,
    ranks::PICKED_HEADS_SAMPLED_128256,
    ranks::latent::ADDS_2048,
    ranks::latent::EMBEDS_2048_102400,
    ranks::latent::NORMS_2048,
    ranks::latent::PRODUCTS_2048_384,
    ranks::latent::PRODUCTS_2048_576,
    ranks::latent::LATENTS_IN_2,
    ranks::latent::ATTENDS_LATENT_2,
    ranks::latent::PRODUCTS_SUMMED_256_2048,
    ranks::latent::PRODUCTS_2048_1368,
    ranks::latent::GATES_1368,
    ranks::latent::PRODUCTS_SUMMED_1368_2048,
    ranks::latent::ROUTES_64_6,
    ranks::latent::EXPERTS_SHARED_64_6,
    ranks::latent::HEADS_SAMPLED_102400,
    ranks::latent::PICKED_HEADS_SAMPLED_102400,
    dealt::FEEDS,
    dealt::EMBEDS,
    dealt::ANGLES,
    dealt::NORMS,
    dealt::ADDS,
    dealt::PRODUCTS_3072,
    dealt::PRODUCTS_576,
    dealt::PRODUCTS_2048,
    dealt::LATENTS_IN,
    dealt::ATTENDS,
    dealt::ATTENDS_OF_FEW,
    dealt::EXPERTS_SHARED_64_6,
    dealt::PICKED_HEADS_ONCE_OF_512,
    dealt::PICKED_HEADS_ONCE_OF_1024,
    dealt::PICKED_HEADS_ONCE_OF_2048,
    dealt::PRODUCTS_CUT_1368,
    dealt::PRODUCTS_SUMMED_1368,
    dealt::ROUTES_64_6,
    dealt::HEADS,
    dealt::HEADS_GREEDY,
    dealt::PICKED_HEADS_GREEDY_OF_512,
    dealt::PICKED_HEADS_GREEDY_OF_1024,
    dealt::PICKED_HEADS_GREEDY_OF_2048,
    v6e::FEEDS,
    v6e::EMBEDS,
    v6e::ANGLES_64,
    v6e::NORMS_4096,
    v6e::ADDS_4096,
    v6e::PRODUCTS_4096_512,
    v6e::PRODUCTS_4096_128,
    v6e::PRODUCTS_4096_1792,
    v6e::PRODUCTS_SUMMED_1792_4096,
    v6e::PRODUCTS_SUMMED_512_4096,
    v6e::TURNS_4_128,
    v6e::TURNS_1_128,
    v6e::GATES_1792,
    v6e::KEEPS_1,
    v6e::HEADS_ONCE,
    v6e::PICKED_HEADS_ONCE_OF_512,
    v6e::PICKED_HEADS_ONCE_OF_1024,
    v6e::PICKED_HEADS_ONCE_OF_2048,
    v6e::HEADS_GREEDY,
    v6e::PICKED_HEADS_GREEDY_OF_512,
    v6e::PICKED_HEADS_GREEDY_OF_1024,
    v6e::PICKED_HEADS_GREEDY_OF_2048,
    v6e::ATTENDS_4_1,
    v6e::ATTENDS_OF_FEW,
    ranks::width_5376::EMBEDS_BY_ROWS_5376,
    ranks::width_5376::SCALES_5376,
    ranks::width_5376::NORMS_PLUS_ONE_1_5376,
    ranks::width_5376::NORMS_OF_HEADS_4_128,
    ranks::width_5376::NORMS_OF_HEADS_2_128,
    ranks::width_5376::ADDS_5376,
    ranks::width_5376::PRODUCTS_5376_512,
    ranks::width_5376::PRODUCTS_5376_256,
    ranks::width_5376::PRODUCTS_5376_2688,
    ranks::width_5376::PRODUCTS_SUMMED_512_5376,
    ranks::width_5376::PRODUCTS_SUMMED_2688_5376,
    ranks::width_5376::TURNS_2_128,
    ranks::width_5376::GELU_GATES_2688,
    ranks::width_5376::HEADS_SAMPLED_262208,
    ranks::width_5376::PICKED_HEADS_SAMPLED_262208_OF_128,
    ranks::width_5376::PICKED_HEADS_SAMPLED_262208_OF_256,
    ranks::width_5376::PICKED_HEADS_SAMPLED_262208_OF_512,
    ranks::width_5376::PICKED_HEADS_SAMPLED_262208_OF_1024,
    ranks::width_5376::KEEPS_2,
    ranks::width_5376::ATTENDS_SCALED_4_2,
    ranks::width_5376::KEEPS_SLID_2,
    ranks::width_5376::ATTENDS_SLID_4_2,
    ranks::width_5376::FEEDS_262208,
    ranks::width_5376::EMBEDS_FED_BY_ROWS_5376,
    ranks::width_5376::HEADS_ONCE_262208,
    ranks::width_5376::PICKED_HEADS_ONCE_262208_OF_128,
    ranks::width_5376::PICKED_HEADS_ONCE_262208_OF_256,
    ranks::width_5376::PICKED_HEADS_ONCE_262208_OF_512,
    ranks::width_5376::PICKED_HEADS_ONCE_262208_OF_1024,
    ranks::width_5376::HEADS_GREEDY_262208,
    ranks::width_5376::PICKED_HEADS_GREEDY_262208_OF_128,
    ranks::width_5376::PICKED_HEADS_GREEDY_262208_OF_256,
    ranks::width_5376::PICKED_HEADS_GREEDY_262208_OF_512,
    ranks::width_5376::PICKED_HEADS_GREEDY_262208_OF_1024,
    dealt::LAST_NORMS,
    ranks::picture::PICTURE_PATCHES,
    ranks::picture::PICTURE_PRODUCTS_588_1152,
    ranks::picture::PICTURE_PRODUCTS_1152_1152,
    ranks::picture::PICTURE_PRODUCTS_1152_4304,
    ranks::picture::PICTURE_PRODUCTS_4304_1152,
    ranks::picture::PICTURE_BIASES_1152,
    ranks::picture::PICTURE_BIASES_4304,
    ranks::picture::PICTURE_BIASED_POSITIONS_1152,
    ranks::picture::PICTURE_BIASED_SUMS_1152,
    ranks::picture::PICTURE_LAYER_NORMS_1152,
    ranks::picture::PICTURE_ATTENDS_16_72,
    ranks::picture::PICTURE_GELUS_4304,
    ranks::picture::PICTURE_MEANS_16_4,
    ranks::picture::PICTURE_NORMS_PLUS_ONE_1152,
    ranks::picture::PICTURE_PROJECTIONS_1152_5376,
    ranks::pictures_5376::KEEPS_2_BY_PICTURES,
    ranks::pictures_5376::ATTENDS_SCALED_4_2_BY_PICTURES,
    ranks::picture::PICTURE_PRODUCTS_588_1152_CUT,
    ranks::picture::PICTURE_PRODUCTS_1152_1152_CUT,
    ranks::picture::PICTURE_PRODUCTS_1152_4304_CUT,
    ranks::picture::PICTURE_PRODUCTS_4304_1152_CUT,
    ranks::picture::PICTURE_BIASES_1152_CUT,
    ranks::picture::PICTURE_BIASES_4304_CUT,
    ranks::picture::PICTURE_BIASED_POSITIONS_1152_CUT,
    ranks::picture::PICTURE_BIASED_SUMS_1152_CUT,
    ranks::picture::PICTURE_LAYER_NORMS_1152_CUT,
    ranks::picture::PICTURE_GELUS_4304_CUT,
    ranks::picture::PICTURE_PATCHES_CUT,
    ranks::picture::PICTURE_BIASES_JOINED_1152,
    ranks::picture::PICTURE_LAYER_NORMS_JOINED_1152,
    ranks::picture::PICTURE_ATTENDS_ROWS_16_72,
    ranks::pictures_5376::EMBEDS_NONE_AUXILIARY_5376,
    ranks::pictures_5376::EMBEDS_AUXILIARY_5376,
    ranks::pictures_5376::ATTENDS_GROUP_4_2,
    ranks::pictures_5376::ATTENDS_GROUP_SLID_4_2,
    ranks::pictures_5376::HEADS_GREEDY_UNFED_262208,
    ranks::pictures_5376::PICKED_HEADS_GREEDY_UNFED_262208_OF_128,
    ranks::pictures_5376::PICKED_HEADS_GREEDY_UNFED_262208_OF_256,
    ranks::pictures_5376::PICKED_HEADS_GREEDY_UNFED_262208_OF_512,
    ranks::pictures_5376::PICKED_HEADS_GREEDY_UNFED_262208_OF_1024,
    ranks::v4_stores::WINDOW_ROWS,
    ranks::v4_stores::RAW_ROWS_128,
    ranks::v4_stores::RAW_ROWS_4,
    ranks::v4_entries::ENTRIES_4,
    ranks::v4_attention::ATTEND_WINDOW,
    ranks::v4_attention::ATTEND_WINDOW_GROUPS,
    ranks::v4_attention::ATTEND_ENTRIES,
    ranks::v4_attention::ATTEND_ENTRIES_GROUPS,
    ranks::v4_attention::ATTEND_TAKEN,
    ranks::v4_attention::ATTEND_TAKEN_GROUPS,
    ranks::v4_entries::INDEX_ENTRIES,
    ranks::v4_search::CHOICES,
    ranks::v4_fed::FEEDS_129280,
    ranks::v4_fed::EMBEDS_FED_4096,
    ranks::v4_entries::ENTRIES_128,
    ranks::v4_rows::COPIES_4096,
    ranks::v4_rows::MIX_IN_4096,
    ranks::v4_rows::MIX_OUT_IN_4096,
    ranks::v4_rows::MIX_OUT_4096,
    ranks::v4_rows::MIX_LAST_4096,
    ranks::v4_rows::NORMS_4096,
    ranks::v4_rows::NORMS_1024,
    ranks::v4_rows::NORMS_512,
    ranks::v4_rows::ROUNDED_256,
    ranks::v4_rows::ROUNDED_1024,
    ranks::v4_rows::ROUNDED_4096,
    ranks::v4_rows::PRODUCTS_4096_64,
    ranks::v4_rows::CODED_SUMMED_1024_4096,
    ranks::v4_rows::RAW_PRODUCTS_OWN_2X64,
    ranks::v4_rows::RAW_PRODUCTS_OWN_2X16,
    ranks::v4_rows::RAW_PRODUCTS_OWN_64,
    ranks::v4_rows::RAW_PRODUCTS_4096_256,
    ranks::v4_rows::CODED_GROUPED_4096_1024,
    ranks::v4_rows::QUERIES_8_512,
    ranks::v4_rows::TURNED_BACK_8_512,
    ranks::v4_rows::ROUTES_BIASED_256_6,
    ranks::v4_rows::ROUTES_NAMED_256_6,
    ranks::v4_rows::CUT_GATES_256,
    ranks::v4_rows::EXPERTS_32_OF_256,
    ranks::v4_rows::HEADS_ONCE_129280,
    ranks::v4_rows::PICKED_HEADS_ONCE_129280,
    ranks::coded::CODED_1024_4096,
    ranks::coded::CODED_4096_1024,
    ranks::coded::CODED_4096_512,
    ranks::coded::CODED_4096_256,
    ranks::coded::CODED_1024_8192,
];

const _: () = {
    let mut i = 0;
    while i < ALL.len() {
        all_laid_out(ALL[i]);
        i += 1;
    }
    let mut i = 0;
    while i < width_2048::ALL.len() {
        all_laid_out(width_2048::ALL[i]);
        i += 1;
    }
};

pub mod dealt;
pub mod width_2048;
pub mod ranks;
pub mod v6e;
