//! **The programs that compute one operator on all eight chips, each chip its rank's share.** A
//! rank's values are arrays of its own chip, each whole: nothing is cut inside a program. The
//! number behind an argument's name is its rank; what each program takes says [`slots`].
use coral_plan_schema::binary::Binary;
use slots::{ADD, ANGLES, ATTEND, EMBED, GATE, HEAD, KEEP, NORM, PICKED_HEAD, PRODUCT, TURN};

pub mod coded;
pub mod latent;
pub mod picture;
pub mod pictures_5376;
pub mod slots;
pub mod v4_attention;
pub mod v4_entries;
pub mod v4_fed;
pub mod v4_rows;
pub mod v4_search;
pub mod v4_stores;
pub mod width_5376;

programs!(
    /// `y[t] = sum over the ranks q of xq[t] * wq`, the same to each rank: `xq bf16[R, K]`,
    /// `wq bf16[N, K]`, `yq bf16[R, N]`. Here K = 1792, N = 4096: the last product of an MLP.
    PRODUCTS_SUMMED_1792_4096,
    PRODUCT,
    "all8_products_summed_k1792_n4096",
    [("K", 1792), ("N", 4096)],
    [32, 512]
);

programs!(
    /// `y[t] = sum over the ranks q of xq[t] * wq`, the same to each rank: `xq bf16[R, K]`,
    /// `wq bf16[N, K]`, `yq bf16[R, N]`. Here K = 512, N = 4096: the last product of an attention.
    PRODUCTS_SUMMED_512_4096,
    PRODUCT,
    "all8_products_summed_k512_n4096",
    [("K", 512), ("N", 4096)],
    [32, 512]
);

programs!(
    /// `yq[t] = xq[t] * wq`, a part of a product to each rank: `xq bf16[R, K]`, `wq bf16[N, K]`,
    /// `yq bf16[R, N]`. Here K = 4096, N = 512.
    PRODUCTS_4096_512,
    PRODUCT,
    "all8_product_k4096_n512",
    [("K", 4096), ("N", 512)],
    [32, 512]
);

programs!(
    /// `yq[t] = xq[t] * wq`, a part of a product to each rank: `xq bf16[R, K]`, `wq bf16[N, K]`,
    /// `yq bf16[R, N]`. Here K = 4096, N = 128.
    PRODUCTS_4096_128,
    PRODUCT,
    "all8_product_k4096_n128",
    [("K", 4096), ("N", 128)],
    [32, 512]
);

programs!(
    /// `yq[t] = xq[t] * wq`, a part of a product to each rank: `xq bf16[R, K]`, `wq bf16[N, K]`,
    /// `yq bf16[R, N]`. Here K = 4096, N = 1792.
    PRODUCTS_4096_1792,
    PRODUCT,
    "all8_product_k4096_n1792",
    [("K", 4096), ("N", 1792)],
    [32, 512]
);

programs!(
    /// `outq[t] = tableq[tok[t]]`: `tok i32[R]`, `tableq bf16[VOCAB, WIDTH]`,
    /// `outq bf16[R, WIDTH]`. Here VOCAB = 128256, WIDTH = 4096.
    EMBEDS_4096,
    EMBED,
    "all8_embed_v128256_w4096",
    [("VOCAB", 128256), ("WIDTH", 4096)],
    [32, 512]
);

programs!(
    /// The angles of each position on each rank: `pos i64[R]`, `tableq bf16[TABLE_ROWS, 2 HALF]`,
    /// `cosq`, `sinq bf16[R, 2 HALF]`. Here TABLE_ROWS = 131072, HALF = 64.
    ANGLES_64,
    ANGLES,
    "all8_angles_t131072_h64",
    [("TABLE_ROWS", 131072), ("HALF", 64)],
    [32, 512]
);

programs!(
    /// The RMS norm on each rank: `xq`, `yq bf16[R, WIDTH]`, `wq bf16[WIDTH]`.
    /// Here WIDTH = 4096, EPS_NUM = 1, EPS_DEN = 100000.
    NORMS_4096,
    NORM,
    "all8_norm_w4096",
    [("WIDTH", 4096), ("EPS_NUM", 1), ("EPS_DEN", 100000)],
    [32, 512]
);

programs!(
    /// `yq = aq + bq` on each rank, each `bf16[R, WIDTH]`.
    /// Here WIDTH = 4096.
    ADDS_4096,
    ADD,
    "all8_add_w4096",
    [("WIDTH", 4096)],
    [32, 512]
);

programs!(
    /// The rotary turn of a rank's 4 query heads.
    TURNS_4_128,
    TURN,
    "all8_turn_h4_d128",
    [("HEADS", 4), ("HEAD", 128)],
    [32, 512]
);

programs!(
    /// The rotary turn of a rank's key head.
    TURNS_1_128,
    TURN,
    "all8_turn_h1_d128",
    [("HEADS", 1), ("HEAD", 128)],
    [32, 512]
);

programs!(
    /// The gated activation of a rank's inner numbers.
    GATES_1792,
    GATE,
    "all8_gate_w1792",
    [("WIDTH", 1792)],
    [32, 512]
);

programs!(
    /// The store of a rank's keys and values in its own pool.
    KEEPS_1,
    KEEP,
    "all8_keep_g1_d128_c128_p2048",
    [
        ("KV_HEADS", 1),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", 2048)
    ],
    [32, 512]
);

programs!(
    /// The attention of a rank's 4 query heads over its own pool.
    ATTENDS_4_1,
    ATTEND,
    "all8_attend_h4_g1_d128_c128_p2048_m64_q32",
    [
        ("HEADS", 4),
        ("KV_HEADS", 1),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", 2048),
        ("TABLE_ROW", 64),
        ("REQUESTS", 32)
    ],
    [32, 512]
);

programs!(
    /// `outq` = the token chosen from the parts `xq[t] * wq` side by side, by `words u32[P, 7]` and
    /// `pos i64[P]`: `xq bf16[P, K]`, `wq bf16[N, K]`, `outq i64[P]`. The token is chosen once, on
    /// chip 0, and goes to all chips as an integer.
    HEADS_SAMPLED_128256,
    HEAD,
    "all8_heads_sampled_k4096_n16032",
    [("K", 4096), ("N", 16032)],
    [32]
);

programs!(
    /// The same of the rows that `pick_rows i32[P]` names: `xq bf16[OF_ROWS, K]`, and the rows
    /// themselves `kq bf16[P, K]`.
    PICKED_HEADS_SAMPLED_128256,
    PICKED_HEAD,
    "all8_picked_heads_sampled_k4096_n16032_of512",
    [("K", 4096), ("N", 16032), ("OF_ROWS", 512)],
    [32]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[
    PRODUCTS_SUMMED_1792_4096,
    PRODUCTS_SUMMED_512_4096,
    PRODUCTS_4096_512,
    PRODUCTS_4096_128,
    PRODUCTS_4096_1792,
    EMBEDS_4096,
    ANGLES_64,
    NORMS_4096,
    ADDS_4096,
    TURNS_4_128,
    TURNS_1_128,
    GATES_1792,
    KEEPS_1,
    ATTENDS_4_1,
    HEADS_SAMPLED_128256,
    PICKED_HEADS_SAMPLED_128256,
];
