//! The programs over all eight chips that DeepSeek-V2-Lite has at its width, 2,048: its attention
//! over latents, the experts with a shared block that has no gate, and the sum, products, norms and
//! heads at its sizes. What a program takes says [`super::slots`].
use super::slots::{
    ADD, ATTEND_LATENT, EMBED, EXPERTS_SHARED, GATE, HEAD, LATENT_IN, NORM, PICKED_HEAD, PRODUCT,
    ROUTE,
};
use coral_plan_schema::binary::Binary;

programs!(
    /// The embedding, of which each rank has the table: VOCAB = 102400, WIDTH = 2048.
    EMBEDS_2048_102400,
    EMBED,
    "all8_embed_v102400_w2048",
    [("VOCAB", 102400), ("WIDTH", 2048)],
    [32, 512]
);
programs!(
    /// The sum of two rows on each rank.
    ADDS_2048,
    ADD,
    "all8_add_w2048",
    [("WIDTH", 2048)],
    [32, 512]
);
programs!(
    /// The RMS norm on each rank: `xq`, `yq bf16[R, 2048]`, `wq bf16[2048]`.
    NORMS_2048,
    NORM,
    "all8_norm_w2048",
    [("WIDTH", 2048), ("EPS_NUM", 1), ("EPS_DEN", 1000000)],
    [32, 512]
);
programs!(
    /// `yq[t] = xq[t] * wq` on each rank: the queries of its 2 heads, 192 numbers each.
    PRODUCTS_2048_384,
    PRODUCT,
    "all8_product_k2048_n384",
    [("K", 2048), ("N", 384)],
    [32, 512]
);
programs!(
    /// The same: the latent, 512 numbers, and behind it the key's part that is turned, 64.
    PRODUCTS_2048_576,
    PRODUCT,
    "all8_product_k2048_n576",
    [("K", 2048), ("N", 576)],
    [32, 512]
);
programs!(
    /// What comes before the attention over latents, with the store ([`super::slots::LATENT_IN`]).
    LATENTS_IN_2,
    LATENT_IN,
    "all8_latent_in_h2_n128_t64_l512_w640_c128_p5120",
    [
        ("HEADS", 2),
        ("NOPE", 128),
        ("ROPE", 64),
        ("LATENT", 512),
        ("CELL", 640),
        ("PAGE", 128),
        ("PAGES", 5120),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [32, 512]
);
programs!(
    /// The attention over latents of a rank's 2 heads over its own pool
    /// ([`super::slots::ATTEND_LATENT`]).
    ATTENDS_LATENT_2,
    ATTEND_LATENT,
    "all8_attend_latent_h2_n128_t64_l512_v128_w640_c128_p5120_m1024_q32",
    [
        ("HEADS", 2),
        ("NOPE", 128),
        ("ROPE", 64),
        ("LATENT", 512),
        ("VALUE", 128),
        ("CELL", 640),
        ("PAGE", 128),
        ("PAGES", 5120),
        ("TABLE_ROW", 1024),
        ("REQUESTS", 32)
    ],
    [32, 512]
);
programs!(
    /// `y[t] = sum over the ranks q of xq[t] * wq`, the same to each rank: the output of an
    /// attention.
    PRODUCTS_SUMMED_256_2048,
    PRODUCT,
    "all8_products_summed_k256_n2048",
    [("K", 256), ("N", 2048)],
    [32, 512]
);
programs!(
    /// `yq[t] = xq[t] * wq` on each rank: its inner numbers of the dense layer's gate, or of its
    /// up.
    PRODUCTS_2048_1368,
    PRODUCT,
    "all8_product_k2048_n1368",
    [("K", 2048), ("N", 1368)],
    [32, 512]
);
programs!(
    /// The gated activation of a rank's inner numbers of the dense layer.
    GATES_1368,
    GATE,
    "all8_gate_w1368",
    [("WIDTH", 1368)],
    [32, 64, 128, 256, 512, 1024, 2048]
);
programs!(
    /// The products summed over the ranks: the last product of the dense layer.
    PRODUCTS_SUMMED_1368_2048,
    PRODUCT,
    "all8_products_summed_k1368_n2048",
    [("K", 1368), ("N", 2048)],
    [32, 512]
);
programs!(
    /// The router's scores in f32, 8 a rank, and each row's 6 of 64 experts by the one choice over
    /// all of them, with their shares of the softmax as they are.
    ROUTES_64_6,
    ROUTE,
    "all8_routes_f32_undivided_k2048_n8_t6",
    [("K", 2048), ("N", 8), ("TOP_K", 6)],
    [32, 512]
);
programs!(
    /// The experts of each row and the shared block without a gate, a rank's inner numbers of each,
    /// and the sum over the ranks ([`super::slots::EXPERTS_SHARED`]).
    EXPERTS_SHARED_64_6,
    EXPERTS_SHARED,
    "all8_experts_shared_e64_k6_w2048_i176_s352",
    [
        ("EXPERTS", 64),
        ("TOP_K", 6),
        ("HIDDEN", 2048),
        ("INNER", 176),
        ("SHARED", 352)
    ],
    [32, 512]
);
programs!(
    /// The token chosen from the parts of the head side by side, which each rank gets:
    /// `xq bf16[P, 2048]`, `wq bf16[12800, 2048]`, `outq i64[P]`.
    HEADS_SAMPLED_102400,
    HEAD,
    "all8_heads_sampled_k2048_n12800",
    [("K", 2048), ("N", 12800)],
    [32]
);
programs!(
    /// The same of the rows that `pick_rows i32[P]` names: `xq bf16[512, 2048]`, and the rows
    /// themselves `kq bf16[P, 2048]`.
    PICKED_HEADS_SAMPLED_102400,
    PICKED_HEAD,
    "all8_picked_heads_sampled_k2048_n12800_of512",
    [("K", 2048), ("N", 12800), ("OF_ROWS", 512)],
    [32]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[
    ADDS_2048,
    EMBEDS_2048_102400,
    NORMS_2048,
    PRODUCTS_2048_384,
    PRODUCTS_2048_576,
    LATENTS_IN_2,
    ATTENDS_LATENT_2,
    PRODUCTS_SUMMED_256_2048,
    PRODUCTS_2048_1368,
    GATES_1368,
    PRODUCTS_SUMMED_1368_2048,
    ROUTES_64_6,
    EXPERTS_SHARED_64_6,
    HEADS_SAMPLED_102400,
    PICKED_HEADS_SAMPLED_102400,
];
