//! **The programs that begin a step of DeepSeek-V4-Flash which another one runs before**, on all
//! eight chips: the token of each row, the host's or that of an earlier step out of the kept picks,
//! and its embedding. The heads that keep the picks are [`super::v4_rows`]'s.
use super::slots::{EMBED_FED, FEED_ONCE};
use crate::pools::v4;
use coral_plan_schema::binary::Binary;

programs!(
    /// The token of each row.
    FEEDS_129280,
    FEED_ONCE,
    "all8_feed_once_v4_v129280",
    [("VOCAB", 129280), ("KEPT", v4::REQUESTS)],
    [32, 1024]
);

programs!(
    /// The embedding of the token that each rank has.
    EMBEDS_FED_4096,
    EMBED_FED,
    "all8_embed_fed_v4_v129280_w4096",
    [("VOCAB", 129280), ("WIDTH", 4096)],
    [32, 1024]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[FEEDS_129280, EMBEDS_FED_4096];
