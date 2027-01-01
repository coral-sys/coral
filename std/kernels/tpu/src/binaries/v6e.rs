//! **The programs of the form for eight chips with 32 GB each** ([`crate::pools::v6e`]), Llama 3.1
//! 8B's alone. What each takes says [`super::ranks::slots`]; a name does not hold the number of
//! pages, which stands in one place.
use super::program;
use super::ranks::slots::{
    ADD, ANGLES, ATTEND, EMBED_FED, FEED_ONCE, GATE, HEAD_ONCE, KEEP, NORM, PICKED_HEAD_ONCE,
    PRODUCT, TURN,
};
use crate::pools::v6e::{MAX_LEN, PAGE, PAGES, REQUESTS};
use coral_plan_schema::binary::Binary;

/// The programs of one operator, one for each number of rows, or of picks.
macro_rules! of_rows {
    (@one $params:ident, $stem:literal, [$(($name:literal, $value:expr)),*], $rows:literal) => {
        &program(
            concat!($stem, "_v6e_r", $rows, "_bf16"),
            &[("ROWS", $rows) $(, ($name, $value))*],
            $params,
        )
    };
    ($(#[$doc:meta])* $list:ident, $params:ident, $stem:literal, $consts:tt, [$($rows:literal),+]) => {
        $(#[$doc])*
        pub const $list: &[&Binary] = &[$(of_rows!(@one $params, $stem, $consts, $rows)),+];
    };
}

pub(super) use of_rows;

/// The attention of a rank's 4 query heads over its own pool, for each number of rows with the most
/// requests of its step.
macro_rules! attends {
    ($stem:literal, $(($rows:literal, $requests:literal)),+) => {
        &[$(
            &program(
                concat!($stem, "_v6e_r", $rows, "_q", $requests, "_bf16"),
                &[
                    ("ROWS", $rows),
                    ("HEADS", 4),
                    ("KV_HEADS", 1),
                    ("HEAD", 128),
                    ("PAGE", PAGE),
                    ("PAGES", PAGES),
                    ("TABLE_ROW", MAX_LEN / PAGE),
                    ("REQUESTS", $requests),
                ],
                ATTEND,
            )
        ),+]
    };
}

of_rows!(
    /// The token of each row: the host's, or a pick of an earlier step, which chip 0 has.
    FEEDS,
    FEED_ONCE,
    "all8_feed_once_v128256",
    [("VOCAB", 128256), ("KEPT", REQUESTS)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The embedding of the token that each rank has.
    EMBEDS,
    EMBED_FED,
    "all8_embed_fed_v128256_w4096",
    [("VOCAB", 128256), ("WIDTH", 4096)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The angles of each position on each rank.
    ANGLES_64,
    ANGLES,
    "all8_angles_t131072_h64",
    [("TABLE_ROWS", 131072), ("HALF", 64)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The RMS norm on each rank.
    NORMS_4096,
    NORM,
    "all8_norm_w4096",
    [("WIDTH", 4096), ("EPS_NUM", 1), ("EPS_DEN", 100000)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The sum of two rows on each rank.
    ADDS_4096,
    ADD,
    "all8_add_w4096",
    [("WIDTH", 4096)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// A part of a product to each rank.
    PRODUCTS_4096_512,
    PRODUCT,
    "all8_product_k4096_n512",
    [("K", 4096), ("N", 512)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// A part of a product to each rank.
    PRODUCTS_4096_128,
    PRODUCT,
    "all8_product_k4096_n128",
    [("K", 4096), ("N", 128)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// A part of a product to each rank.
    PRODUCTS_4096_1792,
    PRODUCT,
    "all8_product_k4096_n1792",
    [("K", 4096), ("N", 1792)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// A product cut by its inputs, with the sum of its parts to each rank.
    PRODUCTS_SUMMED_1792_4096,
    PRODUCT,
    "all8_products_summed_k1792_n4096",
    [("K", 1792), ("N", 4096)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// A product cut by its inputs, with the sum of its parts to each rank.
    PRODUCTS_SUMMED_512_4096,
    PRODUCT,
    "all8_products_summed_k512_n4096",
    [("K", 512), ("N", 4096)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The rotary turn of a rank's query heads.
    TURNS_4_128,
    TURN,
    "all8_turn_h4_d128",
    [("HEADS", 4), ("HEAD", 128)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The rotary turn of a rank's key head.
    TURNS_1_128,
    TURN,
    "all8_turn_h1_d128",
    [("HEADS", 1), ("HEAD", 128)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The gated activation of a rank's inner numbers.
    GATES_1792,
    GATE,
    "all8_gate_w1792",
    [("WIDTH", 1792)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The store of a rank's keys and values in its own pool.
    KEEPS_1,
    KEEP,
    "all8_keep_g1_d128",
    [
        ("KV_HEADS", 1),
        ("HEAD", 128),
        ("PAGE", PAGE),
        ("PAGES", PAGES)
    ],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The head with the sampler, whose tokens chip 0 has, where every row gives one.
    HEADS_ONCE,
    HEAD_ONCE,
    "all8_heads_once_k4096_n16032",
    [("K", 4096), ("N", 16032)],
    [32, 64, 128, 256]
);

of_rows!(
    /// The same over the rows picked out of 512.
    PICKED_HEADS_ONCE_OF_512,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_once_k4096_n16032_of512",
    [("K", 4096), ("N", 16032), ("OF_ROWS", 512)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 1,024.
    PICKED_HEADS_ONCE_OF_1024,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_once_k4096_n16032_of1024",
    [("K", 4096), ("N", 16032), ("OF_ROWS", 1024)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 2,048.
    PICKED_HEADS_ONCE_OF_2048,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_once_k4096_n16032_of2048",
    [("K", 4096), ("N", 16032), ("OF_ROWS", 2048)],
    [32, 256]
);

of_rows!(
    /// The same as [`HEADS_ONCE`], where no row draws its token.
    HEADS_GREEDY,
    HEAD_ONCE,
    "all8_heads_greedy_k4096_n16032",
    [("K", 4096), ("N", 16032)],
    [32, 64, 128, 256]
);

of_rows!(
    /// The same over the rows picked out of 512.
    PICKED_HEADS_GREEDY_OF_512,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_greedy_k4096_n16032_of512",
    [("K", 4096), ("N", 16032), ("OF_ROWS", 512)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 1,024.
    PICKED_HEADS_GREEDY_OF_1024,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_greedy_k4096_n16032_of1024",
    [("K", 4096), ("N", 16032), ("OF_ROWS", 1024)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 2,048.
    PICKED_HEADS_GREEDY_OF_2048,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_greedy_k4096_n16032_of2048",
    [("K", 4096), ("N", 16032), ("OF_ROWS", 2048)],
    [32, 256]
);

/// The attention over pages.
pub const ATTENDS_4_1: &[&Binary] = attends!(
    "all8_attend_h4_g1_d128",
    (32, 32),
    (64, 64),
    (128, 128),
    (256, 256),
    (512, 256),
    (1024, 256),
    (2048, 256)
);

/// The same for the steps of few requests ([`crate::pools::v6e::STEPS_OF_FEW`]).
pub const ATTENDS_OF_FEW: &[&Binary] = attends!(
    "all8_attend_of_few_h4_g1_d128",
    (512, 32),
    (1024, 32),
    (2048, 32)
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[
    FEEDS,
    EMBEDS,
    ANGLES_64,
    NORMS_4096,
    ADDS_4096,
    PRODUCTS_4096_512,
    PRODUCTS_4096_128,
    PRODUCTS_4096_1792,
    PRODUCTS_SUMMED_1792_4096,
    PRODUCTS_SUMMED_512_4096,
    TURNS_4_128,
    TURNS_1_128,
    GATES_1792,
    KEEPS_1,
    HEADS_ONCE,
    PICKED_HEADS_ONCE_OF_512,
    PICKED_HEADS_ONCE_OF_1024,
    PICKED_HEADS_ONCE_OF_2048,
    HEADS_GREEDY,
    PICKED_HEADS_GREEDY_OF_512,
    PICKED_HEADS_GREEDY_OF_1024,
    PICKED_HEADS_GREEDY_OF_2048,
    ATTENDS_4_1,
    ATTENDS_OF_FEW,
];
