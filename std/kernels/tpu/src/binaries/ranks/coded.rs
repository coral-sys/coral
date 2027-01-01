//! **The programs of DeepSeek-V4-Flash's products by a weight in codes**, on all eight chips, each
//! chip its rank's: what each takes says [`super::slots::PRODUCT_IN_CODES`].
use super::slots::PRODUCT_IN_CODES;
use coral_plan_schema::binary::Binary;

programs!(
    /// The queries of an attention, `attn.wq_b`: a chip has the rows of its 8 heads of 512, an
    /// eighth of the matrix, which begins and ends where blocks do. K = 1024, N = 4096.
    CODED_1024_4096,
    PRODUCT_IN_CODES,
    "all8_product_in_codes_k1024_n4096",
    [("K", 1024), ("N", 4096), ("BLOCK", 128)],
    [32, 1024]
);

programs!(
    /// To a query's 1,024 numbers, `attn.wq_a`, whole on each chip.
    CODED_4096_1024,
    PRODUCT_IN_CODES,
    "all8_product_in_codes_k4096_n1024",
    [("K", 4096), ("N", 1024), ("BLOCK", 128)],
    [32, 1024]
);

programs!(
    /// To the kept row of an attention, `attn.wkv`, whole on each chip.
    CODED_4096_512,
    PRODUCT_IN_CODES,
    "all8_product_in_codes_k4096_n512",
    [("K", 4096), ("N", 512), ("BLOCK", 128)],
    [32, 1024]
);

programs!(
    /// To a rank's eighth of the gate, or of the up, of the expert that every row takes.
    CODED_4096_256,
    PRODUCT_IN_CODES,
    "all8_product_in_codes_k4096_n256",
    [("K", 4096), ("N", 256), ("BLOCK", 128)],
    [32, 1024]
);

programs!(
    /// To the index's 64 queries of 128, whole on each chip.
    CODED_1024_8192,
    PRODUCT_IN_CODES,
    "all8_product_in_codes_k1024_n8192",
    [("K", 1024), ("N", 8192), ("BLOCK", 128)],
    [32, 1024]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[
    CODED_1024_4096,
    CODED_4096_1024,
    CODED_4096_512,
    CODED_4096_256,
    CODED_1024_8192,
];
