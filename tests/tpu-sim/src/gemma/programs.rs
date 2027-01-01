//! The programs of the small Gemma over eight ranks: those of the mesh for Gemma 3 27B
//! (`std/kernels/tpu/src/binaries/ranks/width_5376.rs`) with small numbers.
use coral_kernel_tpu::binaries::program;
use coral_kernel_tpu::binaries::ranks::slots;
use coral_plan_schema::binary::Binary;

/// The programs of one operator, one for each of the given numbers of rows.
macro_rules! programs {
    ($list:ident, $params:ident, $stem:literal, $consts:tt, [$($rows:literal),+]) => {
        #[doc = concat!("`", $stem, "`, a program for each step size.")]
        pub const $list: &[&Binary] = &[$(programs!(@one $params, $stem, $consts, $rows)),+];
    };
    (@one $params:ident, $stem:literal, [$($sized:tt),*], $rows:literal) => {
        &program(
            concat!($stem, "_r", $rows, "_bf16"),
            &[("ROWS", $rows), $($sized),*],
            slots::$params,
        )
    };
}

/// An attention, one for each step size: its rows, and its requests at the most.
macro_rules! attends {
    ($list:ident, $params:ident, $stem:literal, $consts:tt) => {
        attends!(@ $list, $params, $stem, $consts, [(4, 4), (8, 8), (16, 8)]);
    };
    (@ $list:ident, $params:ident, $stem:literal, $consts:tt, [$(($rows:literal, $requests:literal)),+]) => {
        #[doc = concat!("`", $stem, "`, a program for each step size.")]
        pub const $list: &[&Binary] = &[$(attends!(@one $params, $stem, $consts, $rows, $requests)),+];
    };
    (@one $params:ident, $stem:literal, [$($sized:tt),*], $rows:literal, $requests:literal) => {
        &program(
            concat!($stem, "_r", $rows, "_q", $requests, "_bf16"),
            &[("ROWS", $rows), $($sized,)* ("REQUESTS", $requests)],
            slots::$params,
        )
    };
}

pub(super) use {attends, programs};

programs!(
    FEED,
    FEED_ONCE,
    "all8_feed_once_v256",
    [("VOCAB", 256), ("KEPT", 8)],
    [4, 8, 16]
);
programs!(
    EMBED,
    EMBED_FED_BY_ROWS,
    "all8_embed_fed_by_rows_v256_h32_w64",
    [("VOCAB", 256), ("HELD", 32), ("WIDTH", 64)],
    [4, 8, 16]
);
programs!(
    SCALE,
    SCALE,
    "all8_scale_w64_n8_d1",
    [("WIDTH", 64), ("NUM", 8), ("DEN", 1)],
    [4, 8, 16]
);
programs!(
    NORM,
    NORM,
    "all8_norm_plus_one_h1_d64",
    [
        ("HEADS", 1),
        ("HEAD", 64),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [4, 8, 16]
);
programs!(
    NORM_4,
    NORM,
    "all8_norm_plus_one_h4_d8",
    [
        ("HEADS", 4),
        ("HEAD", 8),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [4, 8, 16]
);
programs!(
    NORM_2,
    NORM,
    "all8_norm_plus_one_h2_d8",
    [
        ("HEADS", 2),
        ("HEAD", 8),
        ("EPS_NUM", 1),
        ("EPS_DEN", 1000000)
    ],
    [4, 8, 16]
);
programs!(ADD, ADD, "all8_add_w64", [("WIDTH", 64)], [4, 8, 16]);
programs!(
    PRODUCT_32,
    PRODUCT,
    "all8_product_k64_n32",
    [("K", 64), ("N", 32)],
    [4, 8, 16]
);
programs!(
    PRODUCT_16,
    PRODUCT,
    "all8_product_k64_n16",
    [("K", 64), ("N", 16)],
    [4, 8, 16]
);
programs!(
    SUMMED_32,
    PRODUCT,
    "all8_products_summed_k32_n64",
    [("K", 32), ("N", 64)],
    [4, 8, 16]
);
programs!(
    SUMMED_16,
    PRODUCT,
    "all8_products_summed_k16_n64",
    [("K", 16), ("N", 64)],
    [4, 8, 16]
);
programs!(
    ANGLES,
    ANGLES,
    "all8_angles_t128_h4",
    [("TABLE_ROWS", 128), ("HALF", 4)],
    [4, 8, 16]
);
programs!(
    TURN_4,
    TURN,
    "all8_turn_h4_d8",
    [("HEADS", 4), ("HEAD", 8)],
    [4, 8, 16]
);
programs!(
    TURN_2,
    TURN,
    "all8_turn_h2_d8",
    [("HEADS", 2), ("HEAD", 8)],
    [4, 8, 16]
);
programs!(
    GELU_GATE,
    GELU_GATE,
    "all8_gelu_gate_w16",
    [("WIDTH", 16)],
    [4, 8, 16]
);
programs!(
    KEEP,
    KEEP,
    "all8_keep_g2_d8_c4",
    [("KV_HEADS", 2), ("HEAD", 8), ("PAGE", 4), ("PAGES", 192)],
    [4, 8, 16]
);
programs!(
    KEEP_SLID,
    KEEP,
    "all8_keep_slid_g2_d8_c4",
    [("KV_HEADS", 2), ("HEAD", 8), ("PAGE", 4), ("PAGES", 80)],
    [4, 8, 16]
);
attends!(
    ATTEND,
    ATTEND,
    "all8_attend_scaled_h4_g2_d8_c4_s10",
    [
        ("HEADS", 4),
        ("KV_HEADS", 2),
        ("HEAD", 8),
        ("PAGE", 4),
        ("PAGES", 192),
        ("TABLE_ROW", 32),
        ("DIVISOR", 10)
    ]
);
attends!(
    ATTEND_SLID,
    ATTEND_SLID,
    "all8_attend_slid_h4_g2_d8_c4_w16_s10",
    [
        ("HEADS", 4),
        ("KV_HEADS", 2),
        ("HEAD", 8),
        ("PAGE", 4),
        ("PAGES", 80),
        ("TABLE_ROW", 16),
        ("WINDOW", 16),
        ("DIVISOR", 10)
    ]
);
attends!(
    ATTEND_SHORT,
    ATTEND_SLID,
    "all8_attend_slid_h4_g2_d8_c4_w8_s10",
    [
        ("HEADS", 4),
        ("KV_HEADS", 2),
        ("HEAD", 8),
        ("PAGE", 4),
        ("PAGES", 80),
        ("TABLE_ROW", 16),
        ("WINDOW", 8),
        ("DIVISOR", 10)
    ]
);
programs!(
    HEAD_256,
    HEAD_ONCE,
    "all8_heads_once_k64_n32",
    [("K", 64), ("N", 32)],
    [4, 8]
);
programs!(
    GREEDY_256,
    HEAD_ONCE,
    "all8_heads_greedy_k64_n32",
    [("K", 64), ("N", 32)],
    [4, 8]
);
programs!(
    PICKED_HEAD_256,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_once_k64_n32_of16",
    [("K", 64), ("N", 32), ("OF_ROWS", 16)],
    [8]
);
programs!(
    PICKED_GREEDY_256,
    PICKED_HEAD_ONCE,
    "all8_picked_heads_greedy_k64_n32_of16",
    [("K", 64), ("N", 32), ("OF_ROWS", 16)],
    [8]
);

/// Every program.
pub const PROGRAMS: &[&[&Binary]] = &[
    FEED,
    EMBED,
    SCALE,
    NORM,
    NORM_4,
    NORM_2,
    ADD,
    PRODUCT_32,
    PRODUCT_16,
    SUMMED_32,
    SUMMED_16,
    ANGLES,
    TURN_4,
    TURN_2,
    GELU_GATE,
    KEEP,
    KEEP_SLID,
    ATTEND,
    ATTEND_SLID,
    HEAD_256,
    GREEDY_256,
    PICKED_HEAD_256,
    PICKED_GREEDY_256,
];

/// The same and the attention that reads less far back than its store keeps.
pub const PROGRAMS_OF_TWO_WINDOWS: &[&[&Binary]] = &{
    let mut all = [ATTEND_SHORT; PROGRAMS.len() + 1];
    let mut at = 0;
    while at < PROGRAMS.len() {
        all[at] = PROGRAMS[at];
        at += 1;
    }
    all
};
