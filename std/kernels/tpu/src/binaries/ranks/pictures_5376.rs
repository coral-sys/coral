//! The programs over all eight chips that only a step of Gemma 3 27B with pictures has. What a
//! program takes says [`super::slots`]; all other programs are those of [`super::width_5376`].
//!
//! A step with a picture has 512 or 1,024 rows, and [`PLACES_5376`] pictures are kept.
use super::slots::{ATTEND, ATTEND_GROUP, EMBED, EMBED_AUXILIARY, HEAD, KEEP, PICKED_HEAD};
use super::width_5376::attention_programs;
use crate::pools::{PLACES_5376, WHOLE_TABLE_ROW, WINDOW_TABLE_ROW};
use coral_plan_schema::binary::Binary;

/// **The pages of the two stores with pictures**, as [`super::width_5376::BUILT_FOR`] has them for
/// the text alone. The whole text has 6,144 in the place of 11,264: the encoder and the whole table
/// of words, which each chip has for pictures, take the room. The store with a window has as many
/// as the text's, so its programs are the text's.
pub const BUILT_FOR_PICTURES: [usize; 2] = [6_144, super::width_5376::BUILT_FOR[1]];

programs!(
    /// [`super::width_5376::KEEPS_2`] into the smaller store of the whole text.
    KEEPS_2_BY_PICTURES,
    KEEP,
    "all8_keep_g2_d128_c128_p6144",
    [
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR_PICTURES[0])
    ],
    [32, 64, 128, 256, 512, 1024]
);

attention_programs!(
    /// [`super::width_5376::ATTENDS_SCALED_4_2`] over the smaller store of the whole text, in a
    /// step without a picture.
    ATTENDS_SCALED_4_2_BY_PICTURES,
    ATTEND,
    "all8_attend_scaled_h4_g2_d128_c128_s168_p6144",
    [
        ("HEADS", 4),
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR_PICTURES[0]),
        ("TABLE_ROW", WHOLE_TABLE_ROW),
        ("DIVISOR", 168)
    ]
);

programs!(
    /// The embedding with its scale, where no token of the step stands for a picture's row:
    /// `outq = table[tok] * NUM / DEN`.
    EMBEDS_NONE_AUXILIARY_5376,
    EMBED,
    "all8_embed_none_auxiliary_v262208_w5376_n147_d2",
    [
        ("VOCAB", 262208),
        ("WIDTH", 5376),
        ("NUM", 147),
        ("DEN", 2),
        ("AUXILIARY", 256)
    ],
    [32, 64, 128, 256, 512, 1024]
);

programs!(
    /// The same, where a token may stand for a row of a kept picture, which is given as it is.
    EMBEDS_AUXILIARY_5376,
    EMBED_AUXILIARY,
    "all8_embed_auxiliary_v262208_w5376_n147_d2_a256",
    [
        ("VOCAB", 262208),
        ("WIDTH", 5376),
        ("NUM", 147),
        ("DEN", 2),
        ("AUXILIARY", 256),
        ("UNITS", PLACES_5376)
    ],
    [512, 1024]
);

attention_programs!(
    of [(512, 64), (1024, 64)]
    /// The attention of a rank's 4 query heads over its 2 key heads and the whole text of each
    /// request, where the rows of a picture see all of it.
    ATTENDS_GROUP_4_2,
    ATTEND_GROUP,
    "all8_attend_group_h4_g2_d128_c128_s168",
    [
        ("HEADS", 4),
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR_PICTURES[0]),
        ("TABLE_ROW", WHOLE_TABLE_ROW),
        ("GROUP", 256),
        ("DIVISOR", 168)
    ]
);

attention_programs!(
    of [(512, 64), (1024, 64)]
    /// The same over the last `WINDOW` positions up to a row's own and the rest of its picture.
    ATTENDS_GROUP_SLID_4_2,
    ATTEND_GROUP,
    "all8_attend_group_slid_h4_g2_d128_c128_w1024_s168",
    [
        ("HEADS", 4),
        ("KV_HEADS", 2),
        ("HEAD", 128),
        ("PAGE", 128),
        ("PAGES", BUILT_FOR_PICTURES[1]),
        ("TABLE_ROW", WINDOW_TABLE_ROW),
        ("WINDOW", 1024),
        ("SPAN", 1279),
        ("GROUP", 256),
        ("DIVISOR", 168)
    ]
);

programs!(
    /// [`super::width_5376::HEADS_SAMPLED_262208`], where no row draws its token: each chip gets
    /// the largest logit's.
    HEADS_GREEDY_UNFED_262208,
    HEAD,
    "all8_heads_greedy_unfed_k5376_n32776",
    [("K", 5376), ("N", 32776)],
    [32, 64]
);

programs!(
    /// The same over the rows picked out of 128.
    PICKED_HEADS_GREEDY_UNFED_262208_OF_128,
    PICKED_HEAD,
    "all8_picked_heads_greedy_unfed_k5376_n32776_of128",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 128)],
    [64]
);

programs!(
    /// The same over the rows picked out of 256.
    PICKED_HEADS_GREEDY_UNFED_262208_OF_256,
    PICKED_HEAD,
    "all8_picked_heads_greedy_unfed_k5376_n32776_of256",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 256)],
    [64]
);

programs!(
    /// The same over the rows picked out of 512.
    PICKED_HEADS_GREEDY_UNFED_262208_OF_512,
    PICKED_HEAD,
    "all8_picked_heads_greedy_unfed_k5376_n32776_of512",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 512)],
    [64]
);

programs!(
    /// The same over the rows picked out of 1,024.
    PICKED_HEADS_GREEDY_UNFED_262208_OF_1024,
    PICKED_HEAD,
    "all8_picked_heads_greedy_unfed_k5376_n32776_of1024",
    [("K", 5376), ("N", 32776), ("OF_ROWS", 1024)],
    [64]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[
    KEEPS_2_BY_PICTURES,
    ATTENDS_SCALED_4_2_BY_PICTURES,
    EMBEDS_NONE_AUXILIARY_5376,
    EMBEDS_AUXILIARY_5376,
    ATTENDS_GROUP_4_2,
    ATTENDS_GROUP_SLID_4_2,
    HEADS_GREEDY_UNFED_262208,
    PICKED_HEADS_GREEDY_UNFED_262208_OF_128,
    PICKED_HEADS_GREEDY_UNFED_262208_OF_256,
    PICKED_HEADS_GREEDY_UNFED_262208_OF_512,
    PICKED_HEADS_GREEDY_UNFED_262208_OF_1024,
];
