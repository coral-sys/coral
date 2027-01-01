//! **The programs of DeepSeek-V4-Flash's search of the index**, on all eight chips: what each takes
//! says [`super::slots::CHOICE_OF_ENTRIES`].
use super::slots::CHOICE_OF_ENTRIES;
use crate::pools::v4;
use coral_plan_schema::binary::Binary;

programs!(
    /// The best 512 of up to 10,240 entries, 1,280 a chip.
    CHOICES,
    CHOICE_OF_ENTRIES,
    "all8_choice_of_entries_h64_w128_k512",
    [
        ("HEADS", 64),
        ("WIDTH", 128),
        ("BLOCK", 4),
        ("EACH", 32),
        ("PAGES", v4::ENTRY_PAGES),
        ("REQUESTS", 32),
        ("TABLE_ROW", v4::INDEX.TABLE_ROW),
        ("TABLE_ROWS", v4::ANGLES),
        ("CHOSEN", 512),
        ("RUN", 32),
        ("PLACES", v4::PLACES)
    ],
    [32, 1024]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[CHOICES];
