//! **The programs of DeepSeek-V4-Flash's entries of closed blocks**, on all eight chips, each chip
//! its rank's: what each takes says [`super::slots::ENTRY_ROW`].
use super::slots::{ENTRY_ROW, INDEX_ENTRY_ROW};
use crate::pools::v4;
use coral_plan_schema::binary::Binary;

programs!(
    /// The entries of blocks of 4, 32 on a page, of a chip's 64 numbers from each of two blocks.
    ENTRIES_4,
    ENTRY_ROW,
    "all8_entry_row_b4_p64",
    [
        ("WIDTH", 128),
        ("ROW", 384),
        ("BLOCK", 4),
        ("PAGE", 128),
        ("PAGES", v4::WINDOW_PAGES),
        ("ENTRY_PAGES", v4::ENTRY_PAGES),
        ("STAYS", 448),
        ("TURNED", 64),
        ("SCALE", 64),
        ("REQUESTS", 32),
        ("TABLE_ROW", v4::WINDOW.TABLE_ROW),
        ("TABLE_ROWS", v4::ANGLES)
    ],
    [32, 1024]
);

programs!(
    /// The entries of blocks of 128, one on a page, of a chip's 64 numbers.
    ENTRIES_128,
    ENTRY_ROW,
    "all8_entry_row_b128_p64",
    [
        ("WIDTH", 64),
        ("ROW", 128),
        ("BLOCK", 128),
        ("PAGE", 128),
        ("PAGES", v4::WINDOW_PAGES),
        ("ENTRY_PAGES", v4::ENTRY_PAGES),
        ("STAYS", 448),
        ("TURNED", 64),
        ("SCALE", 64),
        ("REQUESTS", 32),
        ("TABLE_ROW", v4::WINDOW.TABLE_ROW),
        ("TABLE_ROWS", v4::ANGLES)
    ],
    [32, 1024]
);

programs!(
    /// The index's, of blocks of 4, 32 on a page, of a chip's 16 numbers from each of two blocks.
    INDEX_ENTRIES,
    INDEX_ENTRY_ROW,
    "all8_index_entry_row_b4_p16",
    [
        ("WIDTH", 32),
        ("ROW", 384),
        ("BLOCK", 4),
        ("PAGE", 128),
        ("PAGES", v4::WINDOW_PAGES),
        ("ENTRY_PAGES", v4::ENTRY_PAGES),
        ("CODES", 128),
        ("REQUESTS", 32),
        ("TABLE_ROW", v4::WINDOW.TABLE_ROW),
        ("TABLE_ROWS", v4::ANGLES)
    ],
    [32, 1024]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[ENTRIES_4, ENTRIES_128, INDEX_ENTRIES];
