//! **The programs of the small DeepSeek**, those of the served form with its small widths, at the
//! served step sizes. A script wrote the file from the served one's lists.
use super::{MAX_LEN, PAGE, PAGES, REQUESTS, STEPS_OF_FEW};
use coral_kernel_tpu::binaries::program;
use coral_kernel_tpu::binaries::ranks::slots::{
    GATE, FEED_ONCE, LAST_NORM, DEALT_ATTEND, DEALT_LATENT_IN, ONE_ADD, ONE_ANGLES, ONE_EMBED,
    ONE_EXPERTS_SHARED, ONE_NORM, ONE_PICKED_HEAD, ONE_PRODUCT, ONE_HEAD, ONE_ROUTE,
    ONE_TO_PRODUCTS, PRODUCTS_TO_ONE,
};
use coral_plan_schema::binary::Binary;

const _: () = assert!(STEPS_OF_FEW.len() == ATTENDS_OF_FEW.len());

/// The programs of one operator, one for each number of rows, or of picks.
macro_rules! of_rows {
    (@one $params:ident, $stem:literal, [$(($name:literal, $value:expr)),*], $rows:literal) => {
        &program(
            concat!($stem, "_r", $rows, "_bf16"),
            &[("ROWS", $rows) $(, ($name, $value))*],
            $params,
        )
    };
    ($(#[$doc:meta])* $list:ident, $params:ident, $stem:literal, $consts:tt, [$($rows:literal),+]) => {
        $(#[$doc])*
        pub const $list: &[&Binary] = &[$(of_rows!(@one $params, $stem, $consts, $rows)),+];
    };
}

/// The attention, for each number of rows with the most requests of its step.
macro_rules! attends {
    ($stem:literal, $(($rows:literal, $requests:literal)),+) => {
        &[$(
            &program(
                concat!($stem, "_r", $rows, "_q", $requests, "_bf16"),
                &[
                    ("ROWS", $rows),
                    ("HEADS", 16),
                    ("NOPE", 2),
                    ("ROPE", 4),
                    ("LATENT", 16),
                    ("VALUE", 2),
                    ("CELL", 24),
                    ("PAGE", PAGE),
                    ("PAGES", PAGES),
                    ("TABLE_ROW", MAX_LEN / PAGE),
                    ("REQUESTS", $requests),
                ],
                DEALT_ATTEND,
            )
        ),+]
    };
}

of_rows!(
    /// The token of each row: the host's, or a pick of an earlier step, which chip 0 has.
    FEEDS,
    FEED_ONCE,
    "dealt8_feed_once_v48",
    [("VOCAB", 48), ("KEPT", REQUESTS)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The embedding: `VOCAB` = 48, `WIDTH` = 32.
    EMBEDS,
    ONE_EMBED,
    "dealt8_embed_v48_w32",
    [("VOCAB", 48), ("WIDTH", 32)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The cosines and sines of the positions: `TABLE_ROWS` = 256, `HALF` = 2.
    ANGLES,
    ONE_ANGLES,
    "dealt8_angles_p256_d2",
    [("TABLE_ROWS", MAX_LEN), ("HALF", 2)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The RMS norm.
    NORMS,
    ONE_NORM,
    "dealt8_norm_w32",
    [("WIDTH", 32), ("EPS_NUM", 1), ("EPS_DEN", 100)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The sum of two rows.
    ADDS,
    ONE_ADD,
    "dealt8_add_w32",
    [("WIDTH", 32)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The queries of all 16 heads, 6 numbers each.
    PRODUCTS_96,
    ONE_PRODUCT,
    "dealt8_product_k32_n96",
    [("K", 32), ("N", 96)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The latent, 16 numbers, and behind it the key's part that is turned, 4.
    PRODUCTS_20,
    ONE_PRODUCT,
    "dealt8_product_k32_n20",
    [("K", 32), ("N", 20)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The output of the attention, of all heads' 2 numbers.
    PRODUCTS_32,
    ONE_PRODUCT,
    "dealt8_product_k32_n32",
    [("K", 32), ("N", 32)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// What comes before the attention, with the store into the dealt pool.
    LATENTS_IN,
    DEALT_LATENT_IN,
    "dealt8_latent_in_h16_n2_t4_l16_w24",
    [
        ("HEADS", 16),
        ("NOPE", 2),
        ("ROPE", 4),
        ("LATENT", 16),
        ("CELL", 24),
        ("PAGE", PAGE),
        ("PAGES", PAGES),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The experts of each row and the shared block, cut in eight inside, from one row to one.
    EXPERTS_SHARED_16_3,
    ONE_EXPERTS_SHARED,
    "dealt8_experts_shared_e16_k3_w32_i2_s4",
    [
        ("EXPERTS", 16),
        ("TOP_K", 3),
        ("HIDDEN", 32),
        ("INNER", 2),
        ("SHARED", 4)
    ],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The head with the sampler, whose tokens chip 0 has, over the rows picked out of 512.
    PICKED_HEADS_ONCE_OF_512,
    ONE_PICKED_HEAD,
    "dealt8_picked_heads_once_k32_n6_of512",
    [("K", 32), ("N", 6), ("OF_ROWS", 512)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 1,024.
    PICKED_HEADS_ONCE_OF_1024,
    ONE_PICKED_HEAD,
    "dealt8_picked_heads_once_k32_n6_of1024",
    [("K", 32), ("N", 6), ("OF_ROWS", 1024)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 2,048.
    PICKED_HEADS_ONCE_OF_2048,
    ONE_PICKED_HEAD,
    "dealt8_picked_heads_once_k32_n6_of2048",
    [("K", 32), ("N", 6), ("OF_ROWS", 2048)],
    [32, 256]
);

of_rows!(
    /// A chip's inner numbers of the dense layer's gate, or of its up.
    PRODUCTS_CUT_5,
    ONE_TO_PRODUCTS,
    "dealt8_products_k32_n5",
    [("K", 32), ("N", 5)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The last product of the dense layer, summed over the chips.
    PRODUCTS_SUMMED_5,
    PRODUCTS_TO_ONE,
    "dealt8_products_summed_k5_n32",
    [("K", 5), ("N", 32)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The router's scores in f32, 2 a chip, and each row's 3 of 16 experts, with their shares as
    /// they are.
    ROUTES_16_3,
    ONE_ROUTE,
    "dealt8_routes_f32_undivided_k32_n2_t3",
    [("K", 32), ("N", 2), ("TOP_K", 3)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The head with the sampler, whose tokens chip 0 has, where every row gives one.
    HEADS,
    ONE_HEAD,
    "dealt8_heads_once_k32_n6",
    [("K", 32), ("N", 6)],
    [32, 64, 128, 256]
);

of_rows!(
    /// [`HEADS`] for a step in which nobody draws, which finds the largest logit alone.
    HEADS_GREEDY,
    ONE_HEAD,
    "dealt8_heads_greedy_k32_n6",
    [("K", 32), ("N", 6)],
    [32, 64, 128, 256]
);

of_rows!(
    /// The same over the rows picked out of 512.
    PICKED_HEADS_GREEDY_OF_512,
    ONE_PICKED_HEAD,
    "dealt8_picked_heads_greedy_k32_n6_of512",
    [("K", 32), ("N", 6), ("OF_ROWS", 512)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 1,024.
    PICKED_HEADS_GREEDY_OF_1024,
    ONE_PICKED_HEAD,
    "dealt8_picked_heads_greedy_k32_n6_of1024",
    [("K", 32), ("N", 6), ("OF_ROWS", 1024)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 2,048.
    PICKED_HEADS_GREEDY_OF_2048,
    ONE_PICKED_HEAD,
    "dealt8_picked_heads_greedy_k32_n6_of2048",
    [("K", 32), ("N", 6), ("OF_ROWS", 2048)],
    [32, 256]
);

of_rows!(
    /// The last sum and norm of the steps whose head is a program of its own.
    LAST_NORMS,
    LAST_NORM,
    "dealt8_last_norm_w32",
    [("WIDTH", 32), ("EPS_NUM", 1), ("EPS_DEN", 100)],
    [512, 1024, 2048]
);

/// The attention of all 16 heads over the dealt pool.
pub const ATTENDS: &[&Binary] = attends!(
    "dealt8_attend_latent_h16_n2_t4_l16_v2_w24",
    (32, 32),
    (64, 64),
    (128, 128),
    (256, 256),
    (512, 256),
    (1024, 256),
    (2048, 256)
);

/// The same for the steps of few requests ([`STEPS_OF_FEW`]).
pub const ATTENDS_OF_FEW: &[&Binary] = attends!(
    "dealt8_attend_latent_of_few_h16_n2_t4_l16_v2_w24",
    (512, 32),
    (1024, 32),
    (2048, 32)
);

of_rows!(
    /// The gated activation of a chip's inner numbers of the dense layer.
    GATES_5,
    GATE,
    "all8_gate_w5",
    [("WIDTH", 5)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

/// Every list.
pub const PROGRAMS: &[&[&Binary]] = &[
    FEEDS,
    EMBEDS,
    ANGLES,
    NORMS,
    ADDS,
    PRODUCTS_96,
    PRODUCTS_20,
    PRODUCTS_32,
    LATENTS_IN,
    ATTENDS,
    ATTENDS_OF_FEW,
    EXPERTS_SHARED_16_3,
    PICKED_HEADS_ONCE_OF_512,
    PICKED_HEADS_ONCE_OF_1024,
    PICKED_HEADS_ONCE_OF_2048,
    GATES_5,
    PRODUCTS_CUT_5,
    PRODUCTS_SUMMED_5,
    ROUTES_16_3,
    HEADS,
    HEADS_GREEDY,
    PICKED_HEADS_GREEDY_OF_512,
    PICKED_HEADS_GREEDY_OF_1024,
    PICKED_HEADS_GREEDY_OF_2048,
    LAST_NORMS,
];
