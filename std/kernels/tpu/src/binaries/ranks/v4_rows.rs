//! **The programs of DeepSeek-V4-Flash row by row**, on all eight chips, each chip its rank's: what
//! each takes says [`super::slots`].
use super::slots::{
    PRODUCT_IN_CODES, COPIES, CUT_GATE, EXPERTS_FP4, HEAD_ONCE, MIX_IN, MIX_LAST, MIX_OUT,
    MIX_OUT_IN, NORM, PICKED_HEAD_ONCE, PRODUCT, QUERIES, RAW_PRODUCT, ROUNDED, ROUTE_BIASED,
    ROUTE_NAMED, TURNED_BACK,
};
use crate::pools::v4;
use coral_plan_schema::binary::Binary;

programs!(
    /// Four copies of a row.
    COPIES_4096,
    COPIES,
    "all8_copies_c4_w4096",
    [("COPIES", 4), ("WIDTH", 4096)],
    [32, 1024]
);

programs!(
    /// The copies mixed into the row of a layer's first half.
    MIX_IN_4096,
    MIX_IN,
    "all8_mix_in_c4_w4096",
    [
        ("COPIES", 4),
        ("WIDTH", 4096),
        ("ROUNDS", 20),
        ("SCALES", 3)
    ],
    [32, 1024]
);

programs!(
    /// A half's result mixed out, and the new copies mixed in.
    MIX_OUT_IN_4096,
    MIX_OUT_IN,
    "all8_mix_out_in_c4_w4096",
    [
        ("COPIES", 4),
        ("WIDTH", 4096),
        ("ROUNDS", 20),
        ("SCALES", 3)
    ],
    [32, 1024]
);

programs!(
    /// The last half's result mixed out.
    MIX_OUT_4096,
    MIX_OUT,
    "all8_mix_out_c4_w4096",
    [("COPIES", 4), ("WIDTH", 4096)],
    [32, 1024]
);

programs!(
    /// The copies behind the last layer mixed into one row.
    MIX_LAST_4096,
    MIX_LAST,
    "all8_mix_last_c4_w4096",
    [("COPIES", 4), ("WIDTH", 4096)],
    [32, 1024]
);

programs!(
    /// The norm of the last row.
    NORMS_4096,
    NORM,
    "all8_norm_v4_w4096",
    [("WIDTH", 4096), ("EPS_NUM", 1), ("EPS_DEN", 1000000)],
    [32, 1024]
);

programs!(
    /// The norm of a query's 1,024 numbers.
    NORMS_1024,
    NORM,
    "all8_norm_v4_w1024",
    [("WIDTH", 1024), ("EPS_NUM", 1), ("EPS_DEN", 1000000)],
    [32, 1024]
);

programs!(
    /// The norm of a kept row, and of an entry.
    NORMS_512,
    NORM,
    "all8_norm_v4_w512",
    [("WIDTH", 512), ("EPS_NUM", 1), ("EPS_DEN", 1000000)],
    [32, 1024]
);

programs!(
    /// Rows of 256 numbers rounded to FP8.
    ROUNDED_256,
    ROUNDED,
    "all8_rounded_k256_l33",
    [("K", 256), ("GROUP", 128), ("BITS", 8), ("LEAST", 33)],
    [32, 1024]
);

programs!(
    /// Rows of 1,024 numbers rounded to FP8.
    ROUNDED_1024,
    ROUNDED,
    "all8_rounded_k1024_l33",
    [("K", 1024), ("GROUP", 128), ("BITS", 8), ("LEAST", 33)],
    [32, 1024]
);

programs!(
    /// Rows of 4,096 numbers rounded to FP8.
    ROUNDED_4096,
    ROUNDED,
    "all8_rounded_k4096_l33",
    [("K", 4096), ("GROUP", 128), ("BITS", 8), ("LEAST", 33)],
    [32, 1024]
);

programs!(
    /// To the 64 weights of the index's heads.
    PRODUCTS_4096_64,
    PRODUCT,
    "all8_product_v4_k4096_n64",
    [("K", 4096), ("N", 64)],
    [32, 1024]
);

programs!(
    /// The last product of an attention, summed over the ranks.
    CODED_SUMMED_1024_4096,
    PRODUCT_IN_CODES,
    "all8_products_in_codes_summed_k1024_n4096",
    [("K", 1024), ("N", 4096), ("BLOCK", 128)],
    [32, 1024]
);

programs!(
    /// A chip's 64 numbers of 32 bits for each of two blocks, by its two runs of the matrix's rows.
    RAW_PRODUCTS_OWN_2X64,
    RAW_PRODUCT,
    "all8_raw_product_own_k4096_n2x64",
    [("K", 4096), ("N", 128)],
    [32, 1024]
);

programs!(
    /// A chip's 16 numbers of 32 bits for each of two blocks, of the index.
    RAW_PRODUCTS_OWN_2X16,
    RAW_PRODUCT,
    "all8_raw_product_own_k4096_n2x16",
    [("K", 4096), ("N", 32)],
    [32, 1024]
);

programs!(
    /// A chip's 64 numbers of 32 bits, by its own piece of the matrix.
    RAW_PRODUCTS_OWN_64,
    RAW_PRODUCT,
    "all8_raw_product_own_k4096_n64",
    [("K", 4096), ("N", 64)],
    [32, 1024]
);

programs!(
    /// 256 numbers of 32 bits.
    RAW_PRODUCTS_4096_256,
    RAW_PRODUCT,
    "all8_raw_product_k4096_n256",
    [("K", 4096), ("N", 256)],
    [32, 1024]
);

programs!(
    /// A rank's 8 heads times the matrix of their group.
    CODED_GROUPED_4096_1024,
    PRODUCT_IN_CODES,
    "all8_grouped_product_in_codes_g1_k4096_n1024",
    [("GROUPS", 1), ("N", 1024), ("K", 4096), ("BLOCK", 128)],
    [32, 1024]
);

programs!(
    /// A rank's 8 queries.
    QUERIES_8_512,
    QUERIES,
    "all8_queries_h8_c448_t64",
    [
        ("HEADS", 8),
        ("STAYS", 448),
        ("PAIRS", 32),
        ("TABLE_ROWS", v4::ANGLES)
    ],
    [32, 1024]
);

programs!(
    /// An attention's 8 results of a rank, turned back and rounded.
    TURNED_BACK_8_512,
    TURNED_BACK,
    "all8_turned_back_h8_c448_t64",
    [
        ("HEADS", 8),
        ("STAYS", 448),
        ("PAIRS", 32),
        ("TABLE_ROWS", v4::ANGLES),
        ("GROUP", 128),
        ("BITS", 8),
        ("LEAST", 42)
    ],
    [32, 1024]
);

programs!(
    /// Six of 256 experts by their scores.
    ROUTES_BIASED_256_6,
    ROUTE_BIASED,
    "all8_route_biased_e256_k6",
    [("EXPERTS", 256), ("TOP_K", 6), ("UP", 15), ("UNDER", 10)],
    [32, 1024]
);

programs!(
    /// Six of 256 experts by the table of tokens.
    ROUTES_NAMED_256_6,
    ROUTE_NAMED,
    "all8_route_named_e256_k6",
    [
        ("VOCAB", 129280),
        ("EXPERTS", 256),
        ("TOP_K", 6),
        ("UP", 15),
        ("UNDER", 10)
    ],
    [32, 1024]
);

programs!(
    /// A gate of 256 numbers, cut at 10.
    CUT_GATES_256,
    CUT_GATE,
    "all8_cut_gate_w256",
    [("WIDTH", 256), ("LIMIT", 10), ("OVER", 1)],
    [32, 1024]
);

programs!(
    /// 32 of 256 experts a rank, and the one that every row takes.
    EXPERTS_32_OF_256,
    EXPERTS_FP4,
    "all8_experts_fp4_e256_k6_n32",
    [
        ("EXPERTS", 256),
        ("TOP_K", 6),
        ("HIDDEN", 4096),
        ("INNER", 2048),
        ("COUNT", 32),
        ("CODES", 32),
        ("SHARED", 256)
    ],
    [32, 1024]
);

programs!(
    /// The head with the sampler, whose words chip 0 has, where every row gives one.
    HEADS_ONCE_129280,
    HEAD_ONCE,
    "all8_heads_once_v4_k4096_n16160",
    [("K", 4096), ("N", 16160)],
    [32]
);

programs!(
    /// The same over the rows picked out of 1,024.
    PICKED_HEADS_ONCE_129280,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_once_v4_k4096_n16160_of1024",
    [("K", 4096), ("N", 16160), ("OF_ROWS", 1024)],
    [32]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[
    COPIES_4096,
    MIX_IN_4096,
    MIX_OUT_IN_4096,
    MIX_OUT_4096,
    MIX_LAST_4096,
    NORMS_4096,
    NORMS_1024,
    NORMS_512,
    ROUNDED_256,
    ROUNDED_1024,
    ROUNDED_4096,
    PRODUCTS_4096_64,
    CODED_SUMMED_1024_4096,
    RAW_PRODUCTS_OWN_2X64,
    RAW_PRODUCTS_OWN_2X16,
    RAW_PRODUCTS_OWN_64,
    RAW_PRODUCTS_4096_256,
    CODED_GROUPED_4096_1024,
    QUERIES_8_512,
    TURNED_BACK_8_512,
    ROUTES_BIASED_256_6,
    ROUTES_NAMED_256_6,
    CUT_GATES_256,
    EXPERTS_32_OF_256,
    HEADS_ONCE_129280,
    PICKED_HEADS_ONCE_129280,
];
