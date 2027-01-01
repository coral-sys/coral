//! **The programs of DeepSeek-V4-Flash's attention over kept rows**, on all eight chips, each chip
//! its rank's: what each takes says [`super::slots`].
use super::slots::{
    ATTEND_ENTRIES_GROUPS_SLOTS, ATTEND_ENTRIES_SLOTS, ATTEND_KEPT, ATTEND_KEPT_GROUPS,
    ATTEND_TAKEN_GROUPS_SLOTS, ATTEND_TAKEN_SLOTS,
};
use crate::pools::v4;
use coral_plan_schema::binary::Binary;

programs!(
    /// 8 queries a rank over the window's rows, each row by itself.
    ATTEND_WINDOW,
    ATTEND_KEPT,
    "all8_attend_window_h8_c448_t64",
    [
        ("HEADS", 8),
        ("STAYS", 448),
        ("TURNED", 64),
        ("SCALE", 64),
        ("WINDOW", 128),
        ("PAGE", 128),
        ("PAGES", v4::WINDOW_PAGES),
        ("REQUESTS", 32),
        ("TABLE_ROW", v4::WINDOW.TABLE_ROW)
    ],
    [32]
);

programs!(
    /// The same with a step's rows in 6 groups of 256 rows of one request and 32 single rows.
    ATTEND_WINDOW_GROUPS,
    ATTEND_KEPT_GROUPS,
    "all8_attend_window_h8_c448_t64_g6",
    [
        ("HEADS", 8),
        ("STAYS", 448),
        ("TURNED", 64),
        ("SCALE", 64),
        ("WINDOW", 128),
        ("PAGE", 128),
        ("PAGES", v4::WINDOW_PAGES),
        ("REQUESTS", 32),
        ("TABLE_ROW", v4::WINDOW.TABLE_ROW),
        ("GROUPS", 6),
        ("SINGLES", 32),
        ("GROUP", 256),
        ("SMALL", 1)
    ],
    [1024]
);

programs!(
    /// 8 queries a rank over the window's rows and every closed block of 128.
    ATTEND_ENTRIES,
    ATTEND_ENTRIES_SLOTS,
    "all8_attend_entries_h8_c448_t64_b128",
    [
        ("HEADS", 8),
        ("STAYS", 448),
        ("TURNED", 64),
        ("SCALE", 64),
        ("WINDOW", 128),
        ("PAGE", 128),
        ("PAGES", v4::WINDOW_PAGES),
        ("REQUESTS", 32),
        ("TABLE_ROW", v4::WINDOW.TABLE_ROW),
        ("ENTRY_PAGES", v4::ENTRY_PAGES),
        ("BLOCK", 128)
    ],
    [32]
);

programs!(
    /// The same in groups.
    ATTEND_ENTRIES_GROUPS,
    ATTEND_ENTRIES_GROUPS_SLOTS,
    "all8_attend_entries_h8_c448_t64_b128_g6",
    [
        ("HEADS", 8),
        ("STAYS", 448),
        ("TURNED", 64),
        ("SCALE", 64),
        ("WINDOW", 128),
        ("PAGE", 128),
        ("PAGES", v4::WINDOW_PAGES),
        ("REQUESTS", 32),
        ("TABLE_ROW", v4::WINDOW.TABLE_ROW),
        ("ENTRY_PAGES", v4::ENTRY_PAGES),
        ("BLOCK", 128),
        ("GROUPS", 6),
        ("SINGLES", 32),
        ("GROUP", 256),
        ("SMALL", 1)
    ],
    [1024]
);

programs!(
    /// 8 queries a rank over the window's rows and the taken blocks of 4.
    ATTEND_TAKEN,
    ATTEND_TAKEN_SLOTS,
    "all8_attend_taken_h8_c448_t64_b4",
    [
        ("HEADS", 8),
        ("STAYS", 448),
        ("TURNED", 64),
        ("SCALE", 64),
        ("WINDOW", 128),
        ("PAGE", 128),
        ("PAGES", v4::WINDOW_PAGES),
        ("REQUESTS", 32),
        ("TABLE_ROW", v4::WINDOW.TABLE_ROW),
        ("ENTRY_PAGES", v4::ENTRY_PAGES),
        ("BLOCK", 4),
        ("TRUTHS", v4::TRUTHS)
    ],
    [32]
);

programs!(
    /// The same in groups.
    ATTEND_TAKEN_GROUPS,
    ATTEND_TAKEN_GROUPS_SLOTS,
    "all8_attend_taken_h8_c448_t64_b4_g6",
    [
        ("HEADS", 8),
        ("STAYS", 448),
        ("TURNED", 64),
        ("SCALE", 64),
        ("WINDOW", 128),
        ("PAGE", 128),
        ("PAGES", v4::WINDOW_PAGES),
        ("REQUESTS", 32),
        ("TABLE_ROW", v4::WINDOW.TABLE_ROW),
        ("ENTRY_PAGES", v4::ENTRY_PAGES),
        ("BLOCK", 4),
        ("TRUTHS", v4::TRUTHS),
        ("GROUPS", 6),
        ("SINGLES", 32),
        ("GROUP", 256),
        ("SMALL", 1)
    ],
    [1024]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[
    ATTEND_WINDOW,
    ATTEND_WINDOW_GROUPS,
    ATTEND_ENTRIES,
    ATTEND_ENTRIES_GROUPS,
    ATTEND_TAKEN,
    ATTEND_TAKEN_GROUPS,
];
