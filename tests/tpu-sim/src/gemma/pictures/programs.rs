//! The programs of the small picture part's encoder over eight ranks: those of the mesh
//! (`std/kernels/tpu/src/binaries/ranks/picture.rs`) with small numbers.
use coral_kernel_tpu::binaries::program;
use coral_plan_schema::binary::formats::{bf16, u8};
use coral_plan_schema::binary::{Binary, BinaryFormat, BinaryParam, BinaryParamKind::PtrTo};

const fn p(name: &'static str, format: BinaryFormat) -> BinaryParam {
    BinaryParam {
        name,
        kind: PtrTo(format),
        field: None,
        range32: false,
        multiple_of: 1,
    }
}

/// What a program of the encoder takes: an operand that each rank has is eight slots.
macro_rules! slots {
    (@ [$($done:tt)*]) => { &[$($done)*] };
    (@ [$($done:tt)*] each $n:literal $f:ident $(, $($rest:tt)*)?) => {
        slots!(@ [$($done)*
            p(concat!($n, 0), $f), p(concat!($n, 1), $f), p(concat!($n, 2), $f), p(concat!($n, 3), $f),
            p(concat!($n, 4), $f), p(concat!($n, 5), $f), p(concat!($n, 6), $f), p(concat!($n, 7), $f),
        ] $($($rest)*)?)
    };
    (@ [$($done:tt)*] once $n:literal $f:ident $(, $($rest:tt)*)?) => {
        slots!(@ [$($done)* p($n, $f),] $($($rest)*)?)
    };
}

/// The program of one operator, for one picture.
macro_rules! programs {
    ($(#[$doc:meta])* $list:ident, $params:ident, $stem:literal, [$($sized:tt),*], [1]) => {
        $(#[$doc])*
        pub const $list: &[&Binary] = &[&program(
            concat!($stem, "_r1_bf16"),
            &[("ROWS", 1), $($sized),*],
            $params,
        )];
    };
}
const TAKES_PATCHES: &[BinaryParam] = slots!(@ [] once "picture" u8, each "y" bf16);
programs!(
    /// The patches of a picture.
    PATCHES,
    TAKES_PATCHES,
    "all8_picture_patches_g4_p4",
    [
        ("CHANNELS", 3),
        ("GRID", 4),
        ("PATCH", 4),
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
    PRODUCTS_48_16,
    TAKES_PRODUCTS,
    "all8_picture_product_s16_k48_n16",
    [("PLACES", 16), ("K", 48), ("N", 16)],
    [1]
);
programs!(
    /// The patches' product; those of q, k, v and of an attention's output; the wide one and the
    /// narrow one.
    PRODUCTS_16_16,
    TAKES_PRODUCTS,
    "all8_picture_product_s16_k16_n16",
    [("PLACES", 16), ("K", 16), ("N", 16)],
    [1]
);
programs!(
    /// The patches' product; those of q, k, v and of an attention's output; the wide one and the
    /// narrow one.
    PRODUCTS_16_32,
    TAKES_PRODUCTS,
    "all8_picture_product_s16_k16_n32",
    [("PLACES", 16), ("K", 16), ("N", 32)],
    [1]
);
programs!(
    /// The patches' product; those of q, k, v and of an attention's output; the wide one and the
    /// narrow one.
    PRODUCTS_32_16,
    TAKES_PRODUCTS,
    "all8_picture_product_s16_k32_n16",
    [("PLACES", 16), ("K", 32), ("N", 16)],
    [1]
);
const TAKES_BIASES: &[BinaryParam] = slots!(@ [] each "x" bf16, each "b" bf16, each "y" bf16);
programs!(
    /// A product with its bias.
    BIASES_16,
    TAKES_BIASES,
    "all8_picture_bias_s16_w16",
    [("PLACES", 16), ("WIDTH", 16)],
    [1]
);
programs!(
    /// A product with its bias.
    BIASES_32,
    TAKES_BIASES,
    "all8_picture_bias_s16_w32",
    [("PLACES", 16), ("WIDTH", 32)],
    [1]
);
const TAKES_BIASED_POSITIONS: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "b" bf16, each "p" bf16, each "y" bf16);
programs!(
    /// The patches with their positions.
    BIASED_POSITIONS_16,
    TAKES_BIASED_POSITIONS,
    "all8_picture_biased_positions_s16_w16",
    [("PLACES", 16), ("WIDTH", 16)],
    [1]
);
const TAKES_BIASED_SUMS: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "b" bf16, each "a" bf16, each "y" bf16);
programs!(
    /// A part of a layer, with its bias, on top of what it read.
    BIASED_SUMS_16,
    TAKES_BIASED_SUMS,
    "all8_picture_biased_sum_s16_w16",
    [("PLACES", 16), ("WIDTH", 16)],
    [1]
);
const TAKES_LAYER_NORMS: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "w" bf16, each "c" bf16, each "y" bf16);
programs!(
    /// The norm before each part of a layer, and the last one.
    LAYER_NORMS_16,
    TAKES_LAYER_NORMS,
    "all8_picture_layer_norm_s16_w16",
    [
        ("PLACES", 16),
        ("WIDTH", 16),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [1]
);
const TAKES_ATTENDS: &[BinaryParam] =
    slots!(@ [] each "q" bf16, each "k" bf16, each "v" bf16, each "out" bf16);
programs!(
    /// The attention of a layer.
    ATTENDS_2_8,
    TAKES_ATTENDS,
    "all8_picture_attend_s16_h2_d8",
    [("PLACES", 16), ("HEADS", 2), ("HEAD", 8)],
    [1]
);
const TAKES_GELUS: &[BinaryParam] = slots!(@ [] each "x" bf16, each "y" bf16);
programs!(
    /// The activation of a layer.
    GELUS_32,
    TAKES_GELUS,
    "all8_picture_gelu_s16_w32",
    [("PLACES", 16), ("WIDTH", 32)],
    [1]
);
const TAKES_MEANS: &[BinaryParam] = slots!(@ [] each "x" bf16, each "y" bf16);
programs!(
    /// The rows of the text's places, each from a square of patches.
    MEANS_2_2,
    TAKES_MEANS,
    "all8_picture_mean_s2_b2_w16",
    [("SIDE", 2), ("BLOCK", 2), ("WIDTH", 16)],
    [1]
);
const TAKES_NORMS_PLUS_ONE: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "w" bf16, each "y" bf16);
programs!(
    /// The norm of the rows of the text's places.
    NORMS_PLUS_ONE_16,
    TAKES_NORMS_PLUS_ONE,
    "all8_picture_norm_plus_one_s4_w16",
    [
        ("PLACES", 4),
        ("WIDTH", 16),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [1]
);
const TAKES_PROJECTIONS: &[BinaryParam] = slots!(@ [] each "x" bf16, each "w" bf16, each "y" bf16);
programs!(
    /// The rows of a picture as the text takes them.
    PROJECTIONS_16_64,
    TAKES_PROJECTIONS,
    "all8_picture_projection_s4_k16_n64",
    [("PLACES", 4), ("K", 16), ("N", 64)],
    [1]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[
    PATCHES,
    PRODUCTS_48_16,
    PRODUCTS_16_16,
    PRODUCTS_16_32,
    PRODUCTS_32_16,
    BIASES_16,
    BIASES_32,
    BIASED_POSITIONS_16,
    BIASED_SUMS_16,
    LAYER_NORMS_16,
    ATTENDS_2_8,
    GELUS_32,
    MEANS_2_2,
    NORMS_PLUS_ONE_16,
    PROJECTIONS_16_64,
];
