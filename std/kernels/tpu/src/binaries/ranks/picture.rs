//! **The programs over all eight chips of the picture's encoder of Gemma 3 27B**, for one picture
//! each: 4,096 patches of 1,152 numbers. Every chip has all weights of the encoder and computes the
//! whole picture for itself. `S` in a name is the number of its rows.
use super::slots::{p, slots};
use coral_plan_schema::binary::formats::{bf16, u8};
use coral_plan_schema::binary::{Binary, BinaryParam};

const TAKES_PATCHES: &[BinaryParam] = slots!(@ [] once "picture" u8, each "y" bf16);
programs!(
    /// The patches of a picture.
    PICTURE_PATCHES,
    TAKES_PATCHES,
    "all8_picture_patches_g64_p14",
    [
        ("CHANNELS", 3),
        ("GRID", 64),
        ("PATCH", 14),
        ("UP", 2),
        ("LESS", 255),
        ("PARTS", 255)
    ],
    [1]
);
const TAKES_PRODUCTS: &[BinaryParam] = slots!(@ [] each "x" bf16, each "w" bf16, each "y" bf16);
programs!(
    /// The patches' product; those of q, k, v and of an attention's output; the wide one and the
    /// narrow one.
    PICTURE_PRODUCTS_588_1152,
    TAKES_PRODUCTS,
    "all8_picture_product_s4096_k588_n1152",
    [("PLACES", 4096), ("K", 588), ("N", 1152)],
    [1]
);
programs!(
    /// The patches' product; those of q, k, v and of an attention's output; the wide one and the
    /// narrow one.
    PICTURE_PRODUCTS_1152_1152,
    TAKES_PRODUCTS,
    "all8_picture_product_s4096_k1152_n1152",
    [("PLACES", 4096), ("K", 1152), ("N", 1152)],
    [1]
);
programs!(
    /// The patches' product; those of q, k, v and of an attention's output; the wide one and the
    /// narrow one.
    PICTURE_PRODUCTS_1152_4304,
    TAKES_PRODUCTS,
    "all8_picture_product_s4096_k1152_n4304",
    [("PLACES", 4096), ("K", 1152), ("N", 4304)],
    [1]
);
programs!(
    /// The patches' product; those of q, k, v and of an attention's output; the wide one and the
    /// narrow one.
    PICTURE_PRODUCTS_4304_1152,
    TAKES_PRODUCTS,
    "all8_picture_product_s4096_k4304_n1152",
    [("PLACES", 4096), ("K", 4304), ("N", 1152)],
    [1]
);
const TAKES_BIASES: &[BinaryParam] = slots!(@ [] each "x" bf16, each "b" bf16, each "y" bf16);
programs!(
    /// A product with its bias.
    PICTURE_BIASES_1152,
    TAKES_BIASES,
    "all8_picture_bias_s4096_w1152",
    [("PLACES", 4096), ("WIDTH", 1152)],
    [1]
);
programs!(
    /// A product with its bias.
    PICTURE_BIASES_4304,
    TAKES_BIASES,
    "all8_picture_bias_s4096_w4304",
    [("PLACES", 4096), ("WIDTH", 4304)],
    [1]
);
const TAKES_BIASED_POSITIONS: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "b" bf16, each "p" bf16, each "y" bf16);
programs!(
    /// The patches with their positions.
    PICTURE_BIASED_POSITIONS_1152,
    TAKES_BIASED_POSITIONS,
    "all8_picture_biased_positions_s4096_w1152",
    [("PLACES", 4096), ("WIDTH", 1152)],
    [1]
);
const TAKES_BIASED_SUMS: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "b" bf16, each "a" bf16, each "y" bf16);
programs!(
    /// A part of a layer, with its bias, on top of what it read.
    PICTURE_BIASED_SUMS_1152,
    TAKES_BIASED_SUMS,
    "all8_picture_biased_sum_s4096_w1152",
    [("PLACES", 4096), ("WIDTH", 1152)],
    [1]
);
const TAKES_LAYER_NORMS: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "w" bf16, each "c" bf16, each "y" bf16);
programs!(
    /// The norm before each part of a layer, and the last one.
    PICTURE_LAYER_NORMS_1152,
    TAKES_LAYER_NORMS,
    "all8_picture_layer_norm_s4096_w1152",
    [
        ("PLACES", 4096),
        ("WIDTH", 1152),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [1]
);
const TAKES_ATTENDS: &[BinaryParam] =
    slots!(@ [] each "q" bf16, each "k" bf16, each "v" bf16, each "out" bf16);
programs!(
    /// The attention of a layer.
    PICTURE_ATTENDS_16_72,
    TAKES_ATTENDS,
    "all8_picture_attend_s4096_h16_d72",
    [("PLACES", 4096), ("HEADS", 16), ("HEAD", 72)],
    [1]
);
const TAKES_GELUS: &[BinaryParam] = slots!(@ [] each "x" bf16, each "y" bf16);
programs!(
    /// The activation of a layer.
    PICTURE_GELUS_4304,
    TAKES_GELUS,
    "all8_picture_gelu_s4096_w4304",
    [("PLACES", 4096), ("WIDTH", 4304)],
    [1]
);
const TAKES_MEANS: &[BinaryParam] = slots!(@ [] each "x" bf16, each "y" bf16);
programs!(
    /// The rows of the text's places, each from a square of patches.
    PICTURE_MEANS_16_4,
    TAKES_MEANS,
    "all8_picture_mean_s16_b4_w1152",
    [("SIDE", 16), ("BLOCK", 4), ("WIDTH", 1152)],
    [1]
);
const TAKES_NORMS_PLUS_ONE: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "w" bf16, each "y" bf16);
programs!(
    /// The norm of the rows of the text's places.
    PICTURE_NORMS_PLUS_ONE_1152,
    TAKES_NORMS_PLUS_ONE,
    "all8_picture_norm_plus_one_s256_w1152",
    [
        ("PLACES", 256),
        ("WIDTH", 1152),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [1]
);
const TAKES_PROJECTIONS: &[BinaryParam] = slots!(@ [] each "x" bf16, each "w" bf16, each "y" bf16);
programs!(
    /// The rows of a picture as the text takes them.
    PICTURE_PROJECTIONS_1152_5376,
    TAKES_PROJECTIONS,
    "all8_picture_projection_s256_k1152_n5376",
    [("PLACES", 256), ("K", 1152), ("N", 5376)],
    [1]
);

programs!(
    /// [`PICTURE_PRODUCTS_588_1152`] of a rank's own 512 patches.
    PICTURE_PRODUCTS_588_1152_CUT,
    TAKES_PRODUCTS,
    "all8_picture_product_s512_k588_n1152",
    [("PLACES", 512), ("K", 588), ("N", 1152)],
    [1]
);
programs!(
    /// [`PICTURE_PRODUCTS_1152_1152`] of a rank's own 512 patches.
    PICTURE_PRODUCTS_1152_1152_CUT,
    TAKES_PRODUCTS,
    "all8_picture_product_s512_k1152_n1152",
    [("PLACES", 512), ("K", 1152), ("N", 1152)],
    [1]
);
programs!(
    /// [`PICTURE_PRODUCTS_1152_4304`] of a rank's own 512 patches.
    PICTURE_PRODUCTS_1152_4304_CUT,
    TAKES_PRODUCTS,
    "all8_picture_product_s512_k1152_n4304",
    [("PLACES", 512), ("K", 1152), ("N", 4304)],
    [1]
);
programs!(
    /// [`PICTURE_PRODUCTS_4304_1152`] of a rank's own 512 patches.
    PICTURE_PRODUCTS_4304_1152_CUT,
    TAKES_PRODUCTS,
    "all8_picture_product_s512_k4304_n1152",
    [("PLACES", 512), ("K", 4304), ("N", 1152)],
    [1]
);
programs!(
    /// [`PICTURE_BIASES_1152`] of a rank's own 512 patches.
    PICTURE_BIASES_1152_CUT,
    TAKES_BIASES,
    "all8_picture_bias_s512_w1152",
    [("PLACES", 512), ("WIDTH", 1152)],
    [1]
);
programs!(
    /// [`PICTURE_BIASES_4304`] of a rank's own 512 patches.
    PICTURE_BIASES_4304_CUT,
    TAKES_BIASES,
    "all8_picture_bias_s512_w4304",
    [("PLACES", 512), ("WIDTH", 4304)],
    [1]
);
programs!(
    /// [`PICTURE_BIASED_POSITIONS_1152`] of a rank's own 512 patches.
    PICTURE_BIASED_POSITIONS_1152_CUT,
    TAKES_BIASED_POSITIONS,
    "all8_picture_biased_positions_s512_w1152",
    [("PLACES", 512), ("WIDTH", 1152)],
    [1]
);
programs!(
    /// [`PICTURE_BIASED_SUMS_1152`] of a rank's own 512 patches.
    PICTURE_BIASED_SUMS_1152_CUT,
    TAKES_BIASED_SUMS,
    "all8_picture_biased_sum_s512_w1152",
    [("PLACES", 512), ("WIDTH", 1152)],
    [1]
);
programs!(
    /// [`PICTURE_LAYER_NORMS_1152`] of a rank's own 512 patches.
    PICTURE_LAYER_NORMS_1152_CUT,
    TAKES_LAYER_NORMS,
    "all8_picture_layer_norm_s512_w1152",
    [
        ("PLACES", 512),
        ("WIDTH", 1152),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [1]
);
programs!(
    /// [`PICTURE_GELUS_4304`] of a rank's own 512 patches.
    PICTURE_GELUS_4304_CUT,
    TAKES_GELUS,
    "all8_picture_gelu_s512_w4304",
    [("PLACES", 512), ("WIDTH", 4304)],
    [1]
);
const TAKES_PATCHES_CUT: &[BinaryParam] =
    slots!(@ [] once "picture" u8, each "all" bf16, each "y" bf16);
programs!(
    /// The patches of a picture, made by chip 0 and handed to all as they are, bit by bit, and each
    /// chip's own 512 of them.
    PICTURE_PATCHES_CUT,
    TAKES_PATCHES_CUT,
    "all8_picture_patches_cut_g64_p14_s512",
    [
        ("CHANNELS", 3),
        ("GRID", 64),
        ("PATCH", 14),
        ("UP", 2),
        ("LESS", 255),
        ("PARTS", 255),
        ("PLACES", 512),
        ("K", 588)
    ],
    [1]
);
const TAKES_BIASES_JOINED: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "b" bf16, each "y" bf16, each "all" bf16);
programs!(
    /// [`PICTURE_BIASES_1152_CUT`], and the rows of all chips side by side on each.
    PICTURE_BIASES_JOINED_1152,
    TAKES_BIASES_JOINED,
    "all8_picture_bias_joined_s512_w1152",
    [("PLACES", 512), ("WIDTH", 1152), ("RANKS", 8)],
    [1]
);
const TAKES_LAYER_NORMS_JOINED: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "w" bf16, each "c" bf16, each "y" bf16, each "all" bf16);
programs!(
    /// [`PICTURE_LAYER_NORMS_1152_CUT`], and the rows of all chips side by side on each.
    PICTURE_LAYER_NORMS_JOINED_1152,
    TAKES_LAYER_NORMS_JOINED,
    "all8_picture_layer_norm_joined_s512_w1152",
    [
        ("PLACES", 512),
        ("WIDTH", 1152),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000),
        ("RANKS", 8)
    ],
    [1]
);
programs!(
    /// The attention of a layer: a chip's own 512 patches over the keys and values of all 4,096.
    PICTURE_ATTENDS_ROWS_16_72,
    TAKES_ATTENDS,
    "all8_picture_attend_rows_o512_s4096_h16_d72",
    [("OWN", 512), ("PLACES", 4096), ("HEADS", 16), ("HEAD", 72)],
    [1]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[
    PICTURE_PATCHES,
    PICTURE_PRODUCTS_588_1152,
    PICTURE_PRODUCTS_1152_1152,
    PICTURE_PRODUCTS_1152_4304,
    PICTURE_PRODUCTS_4304_1152,
    PICTURE_BIASES_1152,
    PICTURE_BIASES_4304,
    PICTURE_BIASED_POSITIONS_1152,
    PICTURE_BIASED_SUMS_1152,
    PICTURE_LAYER_NORMS_1152,
    PICTURE_ATTENDS_16_72,
    PICTURE_GELUS_4304,
    PICTURE_MEANS_16_4,
    PICTURE_NORMS_PLUS_ONE_1152,
    PICTURE_PROJECTIONS_1152_5376,
    PICTURE_PRODUCTS_588_1152_CUT,
    PICTURE_PRODUCTS_1152_1152_CUT,
    PICTURE_PRODUCTS_1152_4304_CUT,
    PICTURE_PRODUCTS_4304_1152_CUT,
    PICTURE_BIASES_1152_CUT,
    PICTURE_BIASES_4304_CUT,
    PICTURE_BIASED_POSITIONS_1152_CUT,
    PICTURE_BIASED_SUMS_1152_CUT,
    PICTURE_LAYER_NORMS_1152_CUT,
    PICTURE_GELUS_4304_CUT,
    PICTURE_PATCHES_CUT,
    PICTURE_BIASES_JOINED_1152,
    PICTURE_LAYER_NORMS_JOINED_1152,
    PICTURE_ATTENDS_ROWS_16_72,
];
