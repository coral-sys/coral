//! **The programs of Qwen3.6 35B-A3B's form for eight chips with 32 GB each**
//! ([`crate::pools::width_2048`]). What each takes says [`super::ranks::slots`]; a name does not
//! hold the numbers of pages and of states, each of which stands in one place.
//! No target of this tree launches the rows that it has alone.
use super::program;
use super::ranks::slots::{
    ADD, ANGLES, ATTENTION_GATE, ATTEND_OWN_HEADS, CUT_GATES, EMBED_FED, EXPERTS, FEED_ONCE,
    HEAD_NORMS, HEAD_ONCE, KEEP_OWN_HEAD, NORM, PICKED_HEAD_ONCE, PRODUCT, ROUTE, TURN,
};
use super::v6e::of_rows;
use crate::pools::width_2048::{MAX_LEN, PAGE, PAGES, REQUESTS};
use coral_plan_schema::binary::Binary;

/// The programs of one operator that takes requests too, one for each number of rows with the most
/// requests of its step.
macro_rules! of_steps {
    (@one $params:ident, $stem:literal, [$(($name:literal, $value:expr)),*], $rows:literal, $requests:literal) => {
        &program(
            concat!($stem, "_v6e_r", $rows, "_q", $requests, "_bf16"),
            &[("ROWS", $rows), $(($name, $value),)* ("REQUESTS", $requests)],
            $params,
        )
    };
    ($(#[$doc:meta])* $list:ident, $params:ident, $stem:literal, $consts:tt, [$(($rows:literal, $requests:literal)),+]) => {
        $(#[$doc])*
        pub const $list: &[&Binary] = &[$(of_steps!(@one $params, $stem, $consts, $rows, $requests)),+];
    };
}

of_rows!(
    /// The token of each row: the host's, or a pick of an earlier step, which chip 0 has.
    FEEDS,
    FEED_ONCE,
    "all8_feed_once_v248320",
    [("VOCAB", 248320), ("KEPT", REQUESTS)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The embedding of the token that each rank has.
    EMBEDS,
    EMBED_FED,
    "all8_embed_fed_v248320_w2048",
    [("VOCAB", 248320), ("WIDTH", 2048)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The angles of each position on each rank.
    ANGLES_32,
    ANGLES,
    "all8_angles_t262144_h32",
    [("TABLE_ROWS", 262144), ("HALF", 32)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The RMS norm by `1 + w` of a row on each rank.
    NORMS_PLUS_ONE_1_2048,
    NORM,
    "all8_norm_plus_one_h1_d2048",
    [
        ("HEADS", 1),
        ("HEAD", 2048),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The same of two key heads, each for itself.
    NORMS_PLUS_ONE_2_256,
    NORM,
    "all8_norm_plus_one_h2_d256",
    [
        ("HEADS", 2),
        ("HEAD", 256),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The sum of two rows on each rank.
    ADDS_2048,
    ADD,
    "all8_add_w2048",
    [("WIDTH", 2048)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// 16 heads' queries, each with its gate behind it, on each rank.
    PRODUCTS_2048_8192,
    PRODUCT,
    "all8_product_k2048_n8192",
    [("K", 2048), ("N", 8192)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// Both heads' keys, or their values, and a rank's part of a recurrent layer's `z`.
    PRODUCTS_2048_512,
    PRODUCT,
    "all8_product_k2048_n512",
    [("K", 2048), ("N", 512)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The output of an attention.
    PRODUCTS_4096_2048,
    PRODUCT,
    "all8_product_k4096_n2048",
    [("K", 4096), ("N", 2048)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// A rank's part of a recurrent layer's row `[q | k | v]`.
    PRODUCTS_2048_1024,
    PRODUCT,
    "all8_product_k2048_n1024",
    [("K", 2048), ("N", 1024)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// A rank's part of one of a recurrent layer's two rates.
    PRODUCTS_2048_4,
    PRODUCT,
    "all8_product_k2048_n4",
    [("K", 2048), ("N", 4)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The output of a recurrent layer, the sum over the ranks to each.
    PRODUCTS_SUMMED_512_2048,
    PRODUCT,
    "all8_products_summed_k512_n2048",
    [("K", 512), ("N", 2048)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The norm of the 16 queries on each rank, read from the row that has their gates too.
    NORM_QUERIES_16_256,
    NORM,
    "all8_norm_queries_h16_d256",
    [
        ("HEADS", 16),
        ("HEAD", 256),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The gates of that row, bit by bit.
    CUT_GATES_16,
    CUT_GATES,
    "all8_cut_gates_h16_d256",
    [("HEADS", 16), ("HEAD", 256)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The rotary turn of the first 64 numbers of the 16 queries on each rank.
    TURNS_FIRST_16,
    TURN,
    "all8_turn_first_h16_d256_t64",
    [("HEADS", 16), ("HEAD", 256), ("TURNED", 64)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The same of the two keys.
    TURNS_FIRST_2,
    TURN,
    "all8_turn_first_h2_d256_t64",
    [("HEADS", 2), ("HEAD", 256), ("TURNED", 64)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The store of one key head's keys and values on each rank, in its own pool.
    KEEPS_OWN_2_1,
    KEEP_OWN_HEAD,
    "all8_keep_own_head_d256",
    [
        ("KV_HEADS", 2),
        ("HEAD", 256),
        ("PAGE", PAGE),
        ("PAGES", PAGES)
    ],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The attention's output by its gates.
    ATTENTION_GATES_4096,
    ATTENTION_GATE,
    "all8_attention_gate_w4096",
    [("WIDTH", 4096)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The router's scores and the one choice of each row's experts.
    ROUTES_256_8,
    ROUTE,
    "all8_routes_k2048_n32_t8",
    [("K", 2048), ("N", 32), ("TOP_K", 8)],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The experts of each row with the shared one, and the sum over the ranks.
    EXPERTS_SUMMED_256_8,
    EXPERTS,
    "all8_experts_e256_k8_w2048_i64",
    [
        ("EXPERTS", 256),
        ("TOP_K", 8),
        ("HIDDEN", 2048),
        ("INNER", 64)
    ],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The norm of a rank's 4 value heads and its gate.
    HEAD_NORMS_4_128,
    HEAD_NORMS,
    "all8_head_norm_h4_d128",
    [
        ("HEADS", 4),
        ("HEAD", 128),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 64, 128, 256, 512, 1024, 2048]
);

of_rows!(
    /// The head with the sampler, whose tokens chip 0 has, where every row gives one.
    HEADS_ONCE,
    HEAD_ONCE,
    "all8_heads_once_k2048_n31040",
    [("K", 2048), ("N", 31040)],
    [32, 64, 128, 256]
);

of_rows!(
    /// The same over the rows picked out of 512, which are values of the norm by `1 + w`.
    PICKED_HEADS_ONCE_OF_512,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_once_k2048_n31040_of512",
    [("K", 2048), ("N", 31040), ("OF_ROWS", 512)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 1024, which are values of the norm by `1 + w`.
    PICKED_HEADS_ONCE_OF_1024,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_once_k2048_n31040_of1024",
    [("K", 2048), ("N", 31040), ("OF_ROWS", 1024)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 2048, which are values of the norm by `1 + w`.
    PICKED_HEADS_ONCE_OF_2048,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_once_k2048_n31040_of2048",
    [("K", 2048), ("N", 31040), ("OF_ROWS", 2048)],
    [32, 256]
);

of_rows!(
    /// The same as [`HEADS_ONCE`], where no row draws its token.
    HEADS_GREEDY,
    HEAD_ONCE,
    "all8_heads_greedy_k2048_n31040",
    [("K", 2048), ("N", 31040)],
    [32, 64, 128, 256]
);

of_rows!(
    /// The same as [`PICKED_HEADS_ONCE_OF_512`], where no row draws its token.
    PICKED_HEADS_GREEDY_OF_512,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_greedy_k2048_n31040_of512",
    [("K", 2048), ("N", 31040), ("OF_ROWS", 512)],
    [32, 256]
);

of_rows!(
    /// The same as [`PICKED_HEADS_ONCE_OF_1024`], where no row draws its token.
    PICKED_HEADS_GREEDY_OF_1024,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_greedy_k2048_n31040_of1024",
    [("K", 2048), ("N", 31040), ("OF_ROWS", 1024)],
    [32, 256]
);

of_rows!(
    /// The same as [`PICKED_HEADS_ONCE_OF_2048`], where no row draws its token.
    PICKED_HEADS_GREEDY_OF_2048,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_greedy_k2048_n31040_of2048",
    [("K", 2048), ("N", 31040), ("OF_ROWS", 2048)],
    [32, 256]
);

of_rows!(
    /// The same over the rows picked out of 256, which are values of the norm by `1 + w`.
    PICKED_HEADS_ONCE_OF_256,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_once_k2048_n31040_of256",
    [("K", 2048), ("N", 31040), ("OF_ROWS", 256)],
    [32]
);

of_rows!(
    /// The same as [`PICKED_HEADS_ONCE_OF_256`], where no row draws its token.
    PICKED_HEADS_GREEDY_OF_256,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_greedy_k2048_n31040_of256",
    [("K", 2048), ("N", 31040), ("OF_ROWS", 256)],
    [32]
);

of_steps!(
    /// The attention of 16 query heads, two on each rank over its own pool, and all 16 results
    /// on each.
    ATTENDS_OWN_2_1,
    ATTEND_OWN_HEADS,
    "all8_attend_own_heads_h2_g1_d256",
    [
        ("HEADS", 16),
        ("KV_HEADS", 2),
        ("HEAD", 256),
        ("PAGE", PAGE),
        ("PAGES", PAGES),
        ("TABLE_ROW", MAX_LEN / PAGE)
    ],
    [
        (32, 32),
        (64, 64),
        (128, 128),
        (256, 256),
        (512, 256),
        (1024, 256),
        (2048, 256)
    ]
);

of_steps!(
    /// The same as [`ATTENDS_OWN_2_1`] for the steps of few requests
    /// ([`crate::pools::width_2048::STEPS_OF_FEW`]).
    ATTENDS_OWN_OF_FEW,
    ATTEND_OWN_HEADS,
    "all8_attend_own_heads_of_few_h2_g1_d256",
    [
        ("HEADS", 16),
        ("KV_HEADS", 2),
        ("HEAD", 256),
        ("PAGE", PAGE),
        ("PAGES", PAGES),
        ("TABLE_ROW", MAX_LEN / PAGE)
    ],
    [(256, 32), (512, 32), (1024, 32), (2048, 32)]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[
    FEEDS,
    EMBEDS,
    ANGLES_32,
    NORMS_PLUS_ONE_1_2048,
    NORMS_PLUS_ONE_2_256,
    ADDS_2048,
    PRODUCTS_2048_8192,
    PRODUCTS_2048_512,
    PRODUCTS_4096_2048,
    PRODUCTS_2048_1024,
    PRODUCTS_2048_4,
    PRODUCTS_SUMMED_512_2048,
    NORM_QUERIES_16_256,
    CUT_GATES_16,
    TURNS_FIRST_16,
    TURNS_FIRST_2,
    KEEPS_OWN_2_1,
    ATTENTION_GATES_4096,
    ROUTES_256_8,
    EXPERTS_SUMMED_256_8,
    HEAD_NORMS_4_128,
    HEADS_ONCE,
    PICKED_HEADS_ONCE_OF_512,
    PICKED_HEADS_ONCE_OF_1024,
    PICKED_HEADS_ONCE_OF_2048,
    HEADS_GREEDY,
    PICKED_HEADS_GREEDY_OF_512,
    PICKED_HEADS_GREEDY_OF_1024,
    PICKED_HEADS_GREEDY_OF_2048,
    PICKED_HEADS_ONCE_OF_256,
    PICKED_HEADS_GREEDY_OF_256,
    ATTENDS_OWN_2_1,
    ATTENDS_OWN_OF_FEW,
];
