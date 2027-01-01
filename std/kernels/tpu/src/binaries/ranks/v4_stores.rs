//! **The programs of DeepSeek-V4-Flash's stores**, on all eight chips, each chip its rank's: what
//! each takes says [`super::slots`].
use super::slots::{RAW_ROW, RAW_ROW_OF_TWO, WINDOW_ROW};
use crate::pools::v4;
use coral_plan_schema::binary::Binary;

programs!(
    /// The window's rows: 448 numbers in codes with a scale for each 64, and 64 turned ones, in
    /// pools of pages of 128 positions.
    WINDOW_ROWS,
    WINDOW_ROW,
    "all8_window_row_c448_t64",
    [
        ("STAYS", 448),
        ("TURNED", 64),
        ("SCALE", 64),
        ("PAGE", 128),
        ("PAGES", v4::WINDOW_PAGES),
        ("TABLE_ROWS", v4::ANGLES)
    ],
    [32, 1024]
);

programs!(
    /// The raw rows of blocks of 128: a chip's 64 of 512 values, and as many gates.
    RAW_ROWS_128,
    RAW_ROW,
    "all8_raw_row_w64_b128",
    [
        ("WIDTH", 64),
        ("BLOCK", 128),
        ("PAGE", 128),
        ("PAGES", v4::WINDOW_PAGES)
    ],
    [32, 1024]
);

programs!(
    /// Those of blocks of 4 and of their index in one row: a chip's 128 of 1,024 values and as many
    /// gates, then 32 of 256 and 32, and zeros up to 384.
    RAW_ROWS_4,
    RAW_ROW_OF_TWO,
    "all8_raw_row_w128_i32_b4",
    [
        ("WIDTH", 128),
        ("INDEX", 32),
        ("ROW", 384),
        ("BLOCK", 4),
        ("PAGE", 128),
        ("PAGES", v4::WINDOW_PAGES)
    ],
    [32, 1024]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[WINDOW_ROWS, RAW_ROWS_128, RAW_ROWS_4];
