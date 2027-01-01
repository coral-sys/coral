//! The programs that the small Gemma has for its steps with pictures alone: those of the mesh
//! (`std/kernels/tpu/src/binaries/ranks/pictures_5376.rs`) with small numbers, and the heads whose
//! token every chip has. No step here takes a token on the chips.
use super::super::programs::{attends, programs};
use coral_kernel_tpu::binaries::program;
use coral_kernel_tpu::binaries::ranks::slots;
use coral_plan_schema::binary::Binary;

programs!(
    EMBED_NONE_AUXILIARY,
    EMBED,
    "all8_embed_none_auxiliary_v256_w64_n8_d1",
    [
        ("VOCAB", 256),
        ("WIDTH", 64),
        ("NUM", 8),
        ("DEN", 1),
        ("AUXILIARY", 4)
    ],
    [4, 8, 16]
);
programs!(
    EMBED_AUXILIARY,
    EMBED_AUXILIARY,
    "all8_embed_auxiliary_v256_w64_n8_d1_a4",
    [
        ("VOCAB", 256),
        ("WIDTH", 64),
        ("NUM", 8),
        ("DEN", 1),
        ("AUXILIARY", 4),
        ("UNITS", 1)
    ],
    [16]
);
attends!(
    @ ATTEND_GROUP,
    ATTEND_GROUP,
    "all8_attend_group_h4_g2_d8_c4_s10",
    [
        ("HEADS", 4),
        ("KV_HEADS", 2),
        ("HEAD", 8),
        ("PAGE", 4),
        ("PAGES", 192),
        ("TABLE_ROW", 32),
        ("GROUP", 4),
        ("DIVISOR", 10)
    ],
    [(16, 8)]
);
attends!(
    @ ATTEND_GROUP_SLID,
    ATTEND_GROUP,
    "all8_attend_group_slid_h4_g2_d8_c4_w16_s10",
    [
        ("HEADS", 4),
        ("KV_HEADS", 2),
        ("HEAD", 8),
        ("PAGE", 4),
        ("PAGES", 80),
        ("TABLE_ROW", 16),
        ("WINDOW", 16),
        ("SPAN", 19),
        ("GROUP", 4),
        ("DIVISOR", 10)
    ],
    [(16, 8)]
);
programs!(
    HEAD,
    HEAD,
    "all8_heads_sampled_k64_n32",
    [("K", 64), ("N", 32)],
    [4, 8]
);
programs!(
    PICKED_HEAD,
    PICKED_HEAD,
    "all8_picked_heads_sampled_k64_n32_of16",
    [("K", 64), ("N", 32), ("OF_ROWS", 16)],
    [8]
);
programs!(
    GREEDY,
    HEAD,
    "all8_heads_greedy_unfed_k64_n32",
    [("K", 64), ("N", 32)],
    [4, 8]
);
programs!(
    PICKED_GREEDY,
    PICKED_HEAD,
    "all8_picked_heads_greedy_unfed_k64_n32_of16",
    [("K", 64), ("N", 32), ("OF_ROWS", 16)],
    [8]
);

/// Every list.
pub const ALL: &[&[&Binary]] = &[
    EMBED_NONE_AUXILIARY,
    EMBED_AUXILIARY,
    ATTEND_GROUP,
    ATTEND_GROUP_SLID,
    HEAD,
    PICKED_HEAD,
    GREEDY,
    PICKED_GREEDY,
];
