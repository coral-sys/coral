//! **The programs of DeepSeek-V2-Lite's form in which the pages are dealt to the chips**
//! ([`crate::pools::dealt`]). A value that all chips need is one, and every chip has it whole; what
//! is cut over the chips stays cut. What each takes says [`super::ranks::slots`]. The gate of
//! the dense layer is that of [`super::ranks::latent`].
use super::program;
use super::ranks::slots::{
    FEED_ONCE, LAST_NORM, DEALT_ATTEND, DEALT_LATENT_IN, ONE_ADD, ONE_ANGLES, ONE_EMBED,
    ONE_EXPERTS_SHARED, ONE_NORM, ONE_PICKED_HEAD, ONE_PRODUCT, ONE_HEAD, ONE_ROUTE,
    ONE_TO_PRODUCTS, PRODUCTS_TO_ONE,
};
use crate::pools::dealt::{MAX_LEN, PAGE, PAGES, REQUESTS};
use coral_plan_schema::binary::Binary;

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
                    ("NOPE", 128),
                    ("ROPE", 64),
                    ("LATENT", 512),
                    ("VALUE", 128),
                    ("CELL", 640),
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
    "dealt8_feed_once_v102400",
    [("VOCAB", 102400), ("KEPT", REQUESTS)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The embedding: `VOCAB` = 102400, `WIDTH` = 2048.
    EMBEDS,
    ONE_EMBED,
    "dealt8_embed_v102400_w2048",
    [("VOCAB", 102400), ("WIDTH", 2048)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The cosines and sines of the positions: `TABLE_ROWS` = 131072, `HALF` = 32.
    ANGLES,
    ONE_ANGLES,
    "dealt8_angles_p131072_d32",
    [("TABLE_ROWS", MAX_LEN), ("HALF", 32)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The RMS norm.
    NORMS,
    ONE_NORM,
    "dealt8_norm_w2048",
    [("WIDTH", 2048), ("EPS_NUM", 1), ("EPS_DEN", 1000000)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The sum of two rows.
    ADDS,
    ONE_ADD,
    "dealt8_add_w2048",
    [("WIDTH", 2048)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The queries of all 16 heads, 192 numbers each.
    PRODUCTS_3072,
    ONE_PRODUCT,
    "dealt8_product_k2048_n3072",
    [("K", 2048), ("N", 3072)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The latent, 512 numbers, and behind it the key's part that is turned, 64.
    PRODUCTS_576,
    ONE_PRODUCT,
    "dealt8_product_k2048_n576",
    [("K", 2048), ("N", 576)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The output of the attention, of all heads' 128 numbers.
    PRODUCTS_2048,
    ONE_PRODUCT,
    "dealt8_product_k2048_n2048",
    [("K", 2048), ("N", 2048)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// What comes before the attention, with the store into the dealt pool.
    LATENTS_IN,
    DEALT_LATENT_IN,
    "dealt8_latent_in_h16_n128_t64_l512_w640",
    [
        ("HEADS", 16),
        ("NOPE", 128),
        ("ROPE", 64),
        ("LATENT", 512),
        ("CELL", 640),
        ("PAGE", PAGE),
        ("PAGES", PAGES),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The experts of each row and the shared block, cut in eight inside, from one row to one.
    EXPERTS_SHARED_64_6,
    ONE_EXPERTS_SHARED,
    "dealt8_experts_shared_e64_k6_w2048_i176_s352",
    [
        ("EXPERTS", 64),
        ("TOP_K", 6),
        ("HIDDEN", 2048),
        ("INNER", 176),
        ("SHARED", 352)
    ],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The head with the sampler, whose tokens chip 0 has, over the rows picked out of 512.
    PICKED_HEADS_ONCE_OF_512,
    ONE_PICKED_HEAD,
    "dealt8_picked_heads_once_k2048_n12800_of512",
    [("K", 2048), ("N", 12800), ("OF_ROWS", 512)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 1,024.
    PICKED_HEADS_ONCE_OF_1024,
    ONE_PICKED_HEAD,
    "dealt8_picked_heads_once_k2048_n12800_of1024",
    [("K", 2048), ("N", 12800), ("OF_ROWS", 1024)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 2,048.
    PICKED_HEADS_ONCE_OF_2048,
    ONE_PICKED_HEAD,
    "dealt8_picked_heads_once_k2048_n12800_of2048",
    [("K", 2048), ("N", 12800), ("OF_ROWS", 2048)],
    [32, 256]
);

of_rows!(
    /// A chip's inner numbers of the dense layer's gate, or of its up.
    PRODUCTS_CUT_1368,
    ONE_TO_PRODUCTS,
    "dealt8_products_k2048_n1368",
    [("K", 2048), ("N", 1368)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The last product of the dense layer, summed over the chips.
    PRODUCTS_SUMMED_1368,
    PRODUCTS_TO_ONE,
    "dealt8_products_summed_k1368_n2048",
    [("K", 1368), ("N", 2048)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The router's scores in f32, 8 a chip, and each row's 6 of 64 experts, with their shares as
    /// they are.
    ROUTES_64_6,
    ONE_ROUTE,
    "dealt8_routes_f32_undivided_k2048_n8_t6",
    [("K", 2048), ("N", 8), ("TOP_K", 6)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The head with the sampler, whose tokens chip 0 has, where every row gives one.
    HEADS,
    ONE_HEAD,
    "dealt8_heads_once_k2048_n12800",
    [("K", 2048), ("N", 12800)],
    [32, 64, 128, 256]
);

of_rows!(
    /// [`HEADS`] for a step in which nobody draws, which finds the largest logit alone.
    HEADS_GREEDY,
    ONE_HEAD,
    "dealt8_heads_greedy_k2048_n12800",
    [("K", 2048), ("N", 12800)],
    [32, 64, 128, 256]
);

of_rows!(
    /// The same over the rows picked out of 512.
    PICKED_HEADS_GREEDY_OF_512,
    ONE_PICKED_HEAD,
    "dealt8_picked_heads_greedy_k2048_n12800_of512",
    [("K", 2048), ("N", 12800), ("OF_ROWS", 512)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 1,024.
    PICKED_HEADS_GREEDY_OF_1024,
    ONE_PICKED_HEAD,
    "dealt8_picked_heads_greedy_k2048_n12800_of1024",
    [("K", 2048), ("N", 12800), ("OF_ROWS", 1024)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 2,048.
    PICKED_HEADS_GREEDY_OF_2048,
    ONE_PICKED_HEAD,
    "dealt8_picked_heads_greedy_k2048_n12800_of2048",
    [("K", 2048), ("N", 12800), ("OF_ROWS", 2048)],
    [32, 256]
);

of_rows!(
    /// The last sum and norm of the steps whose head is a program of its own.
    LAST_NORMS,
    LAST_NORM,
    "dealt8_last_norm_w2048",
    [("WIDTH", 2048), ("EPS_NUM", 1), ("EPS_DEN", 1000000)],
    [512, 1024, 2048]
);

/// The attention of all 16 heads over the dealt pool.
pub const ATTENDS: &[&Binary] = attends!(
    "dealt8_attend_latent_h16_n128_t64_l512_v128_w640",
    (32, 32),
    (64, 64),
    (128, 128),
    (256, 256),
    (512, 256),
    (1024, 256),
    (2048, 256)
);

/// The same for the steps of few requests ([`crate::pools::dealt::STEPS_OF_FEW`]).
pub const ATTENDS_OF_FEW: &[&Binary] = attends!(
    "dealt8_attend_latent_of_few_h16_n128_t64_l512_v128_w640",
    (512, 32),
    (1024, 32),
    (2048, 32)
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[
    FEEDS,
    EMBEDS,
    ANGLES,
    NORMS,
    ADDS,
    PRODUCTS_3072,
    PRODUCTS_576,
    PRODUCTS_2048,
    LATENTS_IN,
    ATTENDS,
    ATTENDS_OF_FEW,
    EXPERTS_SHARED_64_6,
    PICKED_HEADS_ONCE_OF_512,
    PICKED_HEADS_ONCE_OF_1024,
    PICKED_HEADS_ONCE_OF_2048,
    PRODUCTS_CUT_1368,
    PRODUCTS_SUMMED_1368,
    ROUTES_64_6,
    HEADS,
    HEADS_GREEDY,
    PICKED_HEADS_GREEDY_OF_512,
    PICKED_HEADS_GREEDY_OF_1024,
    PICKED_HEADS_GREEDY_OF_2048,
    LAST_NORMS,
];
