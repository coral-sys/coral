//! The matrix products of Gemma 3's vision tower on the pinned library. An item is one picture; a
//! product counts its rows.
use crate::binaries::matmul::{LT_G3V_FC2_M2048_8C4E3458, LT_G3V_FC2_M4096_8C4E3458};
use crate::picks::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::picture::{
    picture_product, picture_product_of_part, picture_product_turned,
};

/// One weight: the patches; the queries, the keys, the values and the attention's output, each by
/// its own; the wide product and the narrow one. Then those of the rows that one of two cards
/// computes, half of a picture. A list picks its build by `ROWS`, which are pictures here, so where
/// it has two the row names the one for its places.
#[kernel_contract(
    { binary: each LT_G3V_PATCH, PLACES: 4096, K: 588, N: 1152, on: UNSERVED },
    { binary: each LT_G3V_O, PLACES: 4096, K: 1152, N: 1152, on: UNSERVED },
    { binary: each LT_G3V_FC1, PLACES: 4096, K: 1152, N: 4304, on: UNSERVED },
    { binary: LT_G3V_FC2_M4096_8C4E3458, PLACES: 4096, K: 4304, N: 1152, on: UNSERVED },
    { binary: each LT_G3V_O, PLACES: 2048, K: 1152, N: 1152, on: UNSERVED },
    { binary: each LT_G3V_FC1, PLACES: 2048, K: 1152, N: 4304, on: UNSERVED },
    { binary: LT_G3V_FC2_M2048_8C4E3458, PLACES: 2048, K: 4304, N: 1152, on: UNSERVED },
)]
pub fn matmul_picture<
    const PLACES: usize,
    const K: usize,
    const N: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS>,
    ROWS_HI: Of<binary>,
    ROWS_LO: Of<binary>,
    WORKSPACE_MAX: Of<binary>,
>(
    io: picture_product::Buffers<bf16, PLACES, K, N, rows>,
    workspace: Scratch![f32; WORKSPACE_MAX / size(f32)],
) {
    built(binary { K, N });
    call(binary {
        weight: reads(io.w, flat(io.w, ROWS)),
        x: &io.x,
        d: &mut io.d,
        rows: ROWS * PLACES,
        workspace: space(workspace),
        workspace_bytes: WORKSPACE_MAX,
    });
    requires![ROWS_LO < ROWS * PLACES, ROWS * PLACES <= ROWS_HI];
    in_ranges![];
    picture_product(io);
}

/// The first product of half of a picture, on each of two cards. Card 0 makes the patches and hands
/// all of them to card 1, so each card reads its own from the whole.
#[kernel_contract(
    { binary: each LT_G3V_PATCH, WORLD: 2, CARD: 0, PLACES: 2048, K: 588, N: 1152, on: UNSERVED },
    { binary: each LT_G3V_PATCH, WORLD: 2, CARD: 1, PLACES: 2048, K: 588, N: 1152, on: UNSERVED },
)]
pub fn matmul_picture_of_part<
    const WORLD: usize,
    const CARD: usize,
    const PLACES: usize,
    const K: usize,
    const N: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS>,
    ROWS_HI: Of<binary>,
    ROWS_LO: Of<binary>,
    WORKSPACE_MAX: Of<binary>,
>(
    io: picture_product_of_part::Buffers<bf16, WORLD, CARD, PLACES, K, N, rows>,
    workspace: Scratch![f32; WORKSPACE_MAX / size(f32)],
) {
    built(binary { K, N });
    call(binary {
        weight: reads(io.w, flat(io.w, ROWS)),
        x: &io.x + size(bf16) * CARD * PLACES * K,
        d: &mut io.d,
        rows: PLACES,
        workspace: space(workspace),
        workspace_bytes: WORKSPACE_MAX,
    });
    requires![ROWS == 1];
    checks![ROWS_LO < PLACES, PLACES <= ROWS_HI];
    in_ranges![];
    picture_product_of_part(io);
}

/// The last product, whose weight is stored a row for each number that it reads. The build takes
/// one picture.
#[kernel_contract(
    { binary: each LT_G3V_PROJ, PLACES: 256, K: 1152, N: 5376, on: UNSERVED },
)]
pub fn matmul_picture_turned<
    const PLACES: usize,
    const K: usize,
    const N: usize,
    rows: Live<ROWS>,
    binary: Each<ROWS>,
    ROWS_HI: Of<binary>,
    ROWS_LO: Of<binary>,
    WORKSPACE_MAX: Of<binary>,
>(
    io: picture_product_turned::Buffers<bf16, PLACES, K, N, rows>,
    workspace: Scratch![f32; WORKSPACE_MAX / size(f32)],
) {
    built(binary {
        K,
        N,
        WEIGHT_TRANSPOSED: 0,
    });
    let l = call(binary {
        weight: reads(io.w, flat(io.w, ROWS)),
        x: &io.x,
        d: io.d,
        rows: PLACES,
        workspace: space(workspace),
        workspace_bytes: WORKSPACE_MAX,
    });
    requires![ROWS == 1];
    checks![ROWS_LO < PLACES, PLACES <= ROWS_HI];
    in_ranges![];
    picture_product_turned(l, io);
}
