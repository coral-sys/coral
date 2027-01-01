//! The programs over all eight chips of Gemma 3 27B's width, 5,376: each rank has 4 of the 32 query
//! heads and 2 of the 16 key heads, an eighth of an MLP's inner numbers and an eighth of the rows
//! of the embedding, which the head reads too. They are for v6e chips. The turn of the queries is
//! [`crate::binaries::v6e::TURNS_4_128`], and the angles of either of its two tables are
//! [`crate::binaries::v6e::ANGLES_64`]. What a program takes says
//! [`super::slots`].
//!
//! Each list has a program for a step of 32 and of 64 requests with a token each, and for steps of
//! 128 to 1,024 rows of up to 64 requests.
use super::slots::{
    EMBED_FED_BY_ROWS, FEED_ONCE, HEAD_ONCE, PICKED_HEAD_ONCE, ADD, ATTEND, ATTEND_SLID,
    EMBED_BY_ROWS, GELU_GATE, HEAD, KEEP, NORM, PICKED_HEAD, PRODUCT, SCALE, TURN,
};
use crate::pools::{SLOTS_4_2, WHOLE_TABLE_ROW, WINDOW_TABLE_ROW};
use coral_plan_schema::binary::Binary;

/// **The pages that these programs are built for**, in the store of the layers that see the whole
/// text and in that of the layers with a window. It is a record of the build and no more: how many
/// pages a store has says the target's plan, and a plan with other numbers finds no program. This
/// line alone says them here, and no name of a program has them. The form with pictures has fewer
/// pages for the whole text, and programs of its own for them
/// ([`super::pictures_5376::BUILT_FOR_PICTURES`]).
pub const BUILT_FOR: [usize; 2] = [11_264, 1_408];

/// The programs of an attention, one for each step size: so many rows, and so many requests at the
/// most in the step. The requests stand behind the rows in a name, since a program's name up to its
/// rows is that of its operator at every step size.
macro_rules! attention_programs {
    // Steps of the given sizes.
    (of $sizes:tt $(#[$doc:meta])* $list:ident, $params:ident, $stem:literal, $consts:tt) => {
        attention_programs!(@ $(#[$doc])* $list, $params, $stem, $consts, $sizes);
    };
    ($(#[$doc:meta])* $list:ident, $params:ident, $stem:literal, $consts:tt) => {
        attention_programs!(@ $(#[$doc])* $list, $params, $stem, $consts, [(32, 32), (64, 64), (128, 64), (256, 64), (512, 64), (1024, 64)]);
    };
    (@ $(#[$doc:meta])* $list:ident, $params:ident, $stem:literal, $consts:tt, [$(($rows:literal, $requests:literal)),+]) => {
        $(#[$doc])*
        pub const $list: &[&Binary] = &[$(attention_programs!(@one $params, $stem, $rows, $requests, $consts)),+];
    };
    (@one $params:ident, $stem:literal, $rows:literal, $requests:literal, [$(($name:literal, $value:expr)),*]) => {
        &$crate::binaries::program(
            concat!($stem, "_r", $rows, "_q", $requests, "_bf16"),
            &[("ROWS", $rows), $(($name, $value),)* ("REQUESTS", $requests)],
            $params,
        )
    };
}

programs!(
    /// The embedding of which each rank has an eighth of the rows, and the sum of the eight parts:
    /// `heldq bf16[HELD, WIDTH]`, rows `q * HELD` on of the `VOCAB`.
    EMBEDS_BY_ROWS_5376,
    EMBED_BY_ROWS,
    "all8_embed_by_rows_v262208_h32776_w5376",
    [("VOCAB", 262208), ("HELD", 32776), ("WIDTH", 5376)],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// The token of each row on each chip: the host's, or one of the [`SLOTS_4_2`] picks that chip
    /// 0 kept of an earlier step.
    FEEDS_262208,
    FEED_ONCE,
    "all8_feed_once_v262208",
    [("VOCAB", 262208), ("KEPT", SLOTS_4_2)],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// [`EMBEDS_BY_ROWS_5376`] of the token that each chip has.
    EMBEDS_FED_BY_ROWS_5376,
    EMBED_FED_BY_ROWS,
    "all8_embed_fed_by_rows_v262208_h32776_w5376",
    [("VOCAB", 262208), ("HELD", 32776), ("WIDTH", 5376)],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// The scale of the embedding on each rank: `yq = xq * NUM / DEN`, each `bf16[R, WIDTH]`.
    SCALES_5376,
    SCALE,
    "all8_scale_w5376_n147_d2",
    [("WIDTH", 5376), ("NUM", 147), ("DEN", 2)],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// The RMS norm by `1 + w` of a row on each rank.
    NORMS_PLUS_ONE_1_5376,
    NORM,
    "all8_norm_plus_one_h1_d5376",
    [
        ("HEADS", 1),
        ("HEAD", 5376),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// The same of a rank's 4 query heads, each for itself, by one weight.
    NORMS_OF_HEADS_4_128,
    NORM,
    "all8_norm_plus_one_h4_d128",
    [
        ("HEADS", 4),
        ("HEAD", 128),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// The same of a rank's 2 key heads.
    NORMS_OF_HEADS_2_128,
    NORM,
    "all8_norm_plus_one_h2_d128",
    [
        ("HEADS", 2),
        ("HEAD", 128),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// `yq = aq + bq` on each rank, each `bf16[R, 5376]`.
    ADDS_5376,
    ADD,
    "all8_add_w5376",
    [("WIDTH", 5376)],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// A rank's queries: `yq[t] = xq[t] * wq`.
    PRODUCTS_5376_512,
    PRODUCT,
    "all8_product_k5376_n512",
    [("K", 5376), ("N", 512)],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// The same: a rank's keys, or its values.
    PRODUCTS_5376_256,
    PRODUCT,
    "all8_product_k5376_n256",
    [("K", 5376), ("N", 256)],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// The same: a rank's part of the gate, or of up.
    PRODUCTS_5376_2688,
    PRODUCT,
    "all8_product_k5376_n2688",
    [("K", 5376), ("N", 2688)],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// `y[t] = sum over the ranks q of xq[t] * wq`, the same to each rank: the output of an
    /// attention.
    PRODUCTS_SUMMED_512_5376,
    PRODUCT,
    "all8_products_summed_k512_n5376",
    [("K", 512), ("N", 5376)],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// The same: the last product of an MLP.
    PRODUCTS_SUMMED_2688_5376,
    PRODUCT,
    "all8_products_summed_k2688_n5376",
    [("K", 2688), ("N", 5376)],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// The rotary turn of a rank's 2 key heads. That of its 4 query heads is
    /// [`super::TURNS_4_128`].
    TURNS_2_128,
    TURN,
    "all8_turn_h2_d128",
    [("HEADS", 2), ("HEAD", 128)],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// The gated activation by GELU of a rank's inner numbers.
    GELU_GATES_2688,
    GELU_GATE,
    "all8_gelu_gate_w2688",
    [("WIDTH", 2688)],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// `outq` = the token chosen from the parts `xq[t] * wq` side by side: `xq bf16[P, 5376]`,
    /// `wq bf16[32776, 5376]`.
    HEADS_SAMPLED_262208,
    HEAD,
    "all8_heads_sampled_k5376_n32776",
    [("K", 5376), ("N", 32776)],
    [32, 64]
);

programs!(
    /// The same of the rows that `pick_rows i32[P]` names: `xq bf16[OF_ROWS, 5376]`, and the rows
    /// themselves `kq bf16[P, 5376]`. Here OF_ROWS = 128.
    PICKED_HEADS_SAMPLED_262208_OF_128,
    PICKED_HEAD,
    "all8_picked_heads_sampled_k5376_n32776_of128",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 128)],
    [64]
);

programs!(
    /// The same of a step of 256 rows.
    PICKED_HEADS_SAMPLED_262208_OF_256,
    PICKED_HEAD,
    "all8_picked_heads_sampled_k5376_n32776_of256",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 256)],
    [64]
);

programs!(
    /// The same of a step of 512 rows.
    PICKED_HEADS_SAMPLED_262208_OF_512,
    PICKED_HEAD,
    "all8_picked_heads_sampled_k5376_n32776_of512",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 512)],
    [64]
);

programs!(
    /// The same of a step of 1,024 rows.
    PICKED_HEADS_SAMPLED_262208_OF_1024,
    PICKED_HEAD,
    "all8_picked_heads_sampled_k5376_n32776_of1024",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 1024)],
    [64]
);

programs!(
    /// [`HEADS_SAMPLED_262208`], whose tokens stay on chip 0 for the next step.
    HEADS_ONCE_262208,
    HEAD_ONCE,
    "all8_heads_once_k5376_n32776",
    [("K", 5376), ("N", 32776)],
    [32, 64]
);

programs!(
    /// The same over the rows picked out of 128.
    PICKED_HEADS_ONCE_262208_OF_128,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_once_k5376_n32776_of128",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 128)],
    [64]
);

programs!(
    /// The same over the rows picked out of 256.
    PICKED_HEADS_ONCE_262208_OF_256,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_once_k5376_n32776_of256",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 256)],
    [64]
);

programs!(
    /// The same over the rows picked out of 512.
    PICKED_HEADS_ONCE_262208_OF_512,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_once_k5376_n32776_of512",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 512)],
    [64]
);

programs!(
    /// The same over the rows picked out of 1,024.
    PICKED_HEADS_ONCE_262208_OF_1024,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_once_k5376_n32776_of1024",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 1024)],
    [64]
);

programs!(
    /// [`HEADS_ONCE_262208`], where no row draws its token.
    HEADS_GREEDY_262208,
    HEAD_ONCE,
    "all8_heads_greedy_k5376_n32776",
    [("K", 5376), ("N", 32776)],
    [32, 64]
);

programs!(
    /// The same over the rows picked out of 128.
    PICKED_HEADS_GREEDY_262208_OF_128,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_greedy_k5376_n32776_of128",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 128)],
    [64]
);

programs!(
    /// The same over the rows picked out of 256.
    PICKED_HEADS_GREEDY_262208_OF_256,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_greedy_k5376_n32776_of256",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 256)],
    [64]
);

programs!(
    /// The same over the rows picked out of 512.
    PICKED_HEADS_GREEDY_262208_OF_512,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_greedy_k5376_n32776_of512",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 512)],
    [64]
);

programs!(
    /// The same over the rows picked out of 1,024.
    PICKED_HEADS_GREEDY_262208_OF_1024,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_greedy_k5376_n32776_of1024",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 1024)],
    [64]
);

programs!(
    /// The store of a rank's 2 keys and values in its own pool, for a layer that sees the whole
    /// text.
    KEEPS_2,
    KEEP,
    "all8_keep_g2_d128_c128",
    [
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR[0])
    ],
    [32, 64, 128, 256, 512, 1024]
);

attention_programs!(
    /// The attention of a rank's 4 query heads over its 2 key heads, the whole text of each
    /// request, the scores divided by the root of `DIVISOR`.
    ATTENDS_SCALED_4_2,
    ATTEND,
    "all8_attend_scaled_h4_g2_d128_c128_s168",
    [
        ("HEADS", 4),
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR[0]),
        ("TABLE_ROW", WHOLE_TABLE_ROW),
        ("DIVISOR", 168)
    ]
);

programs!(
    /// [`KEEPS_2`] into the pool of a layer with a window, which has fewer pages.
    KEEPS_SLID_2,
    KEEP,
    "all8_keep_slid_g2_d128_c128",
    [
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR[1])
    ],
    [32, 64, 128, 256, 512, 1024]
);

attention_programs!(
    /// [`ATTENDS_SCALED_4_2`] over the last `WINDOW` positions, in the pool of [`KEEPS_SLID_2`]: a
    /// request's table begins at the first page that it still lists.
    ATTENDS_SLID_4_2,
    ATTEND_SLID,
    "all8_attend_slid_h4_g2_d128_c128_w1024_s168",
    [
        ("HEADS", 4),
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR[1]),
        ("TABLE_ROW", WINDOW_TABLE_ROW),
        ("WINDOW", 1024),
        ("DIVISOR", 168)
    ]
);

pub(super) use attention_programs;

/// Every list.
pub const ALL: &[&[&Binary]] = &[
    EMBEDS_BY_ROWS_5376,
    SCALES_5376,
    NORMS_PLUS_ONE_1_5376,
    NORMS_OF_HEADS_4_128,
    NORMS_OF_HEADS_2_128,
    ADDS_5376,
    PRODUCTS_5376_512,
    PRODUCTS_5376_256,
    PRODUCTS_5376_2688,
    PRODUCTS_SUMMED_512_5376,
    PRODUCTS_SUMMED_2688_5376,
    TURNS_2_128,
    GELU_GATES_2688,
    HEADS_SAMPLED_262208,
    PICKED_HEADS_SAMPLED_262208_OF_128,
    PICKED_HEADS_SAMPLED_262208_OF_256,
    PICKED_HEADS_SAMPLED_262208_OF_512,
    PICKED_HEADS_SAMPLED_262208_OF_1024,
    KEEPS_2,
    ATTENDS_SCALED_4_2,
    KEEPS_SLID_2,
    ATTENDS_SLID_4_2,
    FEEDS_262208,
    EMBEDS_FED_BY_ROWS_5376,
    HEADS_ONCE_262208,
    PICKED_HEADS_ONCE_262208_OF_128,
    PICKED_HEADS_ONCE_262208_OF_256,
    PICKED_HEADS_ONCE_262208_OF_512,
    PICKED_HEADS_ONCE_262208_OF_1024,
    HEADS_GREEDY_262208,
    PICKED_HEADS_GREEDY_262208_OF_128,
    PICKED_HEADS_GREEDY_262208_OF_256,
    PICKED_HEADS_GREEDY_262208_OF_512,
    PICKED_HEADS_GREEDY_262208_OF_1024,
];
