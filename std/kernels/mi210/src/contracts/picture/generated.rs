//! The kernels of Gemma 3's vision tower that PyTorch's compiler makes of PyTorch's own operations
//! (`kernels/gfx90a/src/torch_ops`), and of vLLM's norm. An item is one picture of 4,096 patches,
//! or the 2,048 of them that one of two cards computes.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::picture::*;

/// The bytes of one picture, scaled and laid out by patch. The build is of one picture: its sizes
/// stand in its text.
#[kernel_contract(
    { binary: IND_D950B47B, CHANNELS: 3, GRID: 64, PATCH: 14, UP: 2, LESS: 255, PARTS: 255, on: UNSERVED },
)]
pub fn patches_generated<
    const CHANNELS: usize,
    const GRID: usize,
    const PATCH: usize,
    const UP: usize,
    const LESS: usize,
    const PARTS: usize,
    XBLOCK: Of<binary>,
    rows: Live<ROWS>,
>(
    io: patches::Buffers<bf16, CHANNELS, GRID, PATCH, UP, LESS, PARTS, rows>,
) {
    built(binary {
        CHANNELS,
        GRID,
        PATCH,
    });
    launch(
        [div_ceil(CHANNELS * GRID * PATCH * GRID * PATCH, XBLOCK)],
        binary {
            in_ptr0: &io.picture,
            out_ptr0: &mut io.y,
            xnumel: CHANNELS * GRID * PATCH * GRID * PATCH,
        },
    );
    requires![ROWS == 1];
    in_ranges![];
    patches(io);
}

/// A bias added to each row of a product: of the queries, the keys and the values.
#[kernel_contract(
    { binary: IND_B344CC49, PLACES: 4096, WIDTH: 1152, TERMS: 2, on: UNSERVED },
    { binary: IND_B344CC49, PLACES: 2048, WIDTH: 1152, TERMS: 2, on: UNSERVED },
)]
pub fn bias_generated<
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    ROWS_MOST: Of<binary>,
    XBLOCK: Of<binary>,
    rows: Live<ROWS>,
>(
    io: picture_bias::Buffers<bf16, PLACES, WIDTH, TERMS, rows>,
) {
    built(binary { WIDTH });
    launch(
        [div_ceil(ROWS * PLACES * WIDTH, XBLOCK)],
        binary {
            in_ptr0: &io.x,
            in_ptr1: reads(io.b, flat(io.b, ROWS)),
            out_ptr0: &mut io.y,
            xnumel: ROWS * PLACES * WIDTH,
        },
    );
    requires![ROWS * PLACES <= ROWS_MOST];
    in_ranges![];
    picture_bias(io);
}

/// The bias of the wide product, and the GELU.
#[kernel_contract(
    { binary: IND_2E2ABE9D, PLACES: 4096, WIDTH: 4304, TERMS: 2, on: UNSERVED },
    { binary: IND_2E2ABE9D, PLACES: 2048, WIDTH: 4304, TERMS: 2, on: UNSERVED },
)]
pub fn bias_gelu_generated<
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    ROWS_MOST: Of<binary>,
    XBLOCK: Of<binary>,
    rows: Live<ROWS>,
>(
    io: picture_bias_gelu_tanh::Buffers<bf16, PLACES, WIDTH, TERMS, rows>,
) {
    built(binary { WIDTH });
    launch(
        [div_ceil(ROWS * PLACES * WIDTH, XBLOCK)],
        binary {
            in_ptr0: &io.x,
            in_ptr1: reads(io.b, flat(io.b, ROWS)),
            out_ptr0: &mut io.y,
            xnumel: ROWS * PLACES * WIDTH,
        },
    );
    requires![ROWS * PLACES <= ROWS_MOST];
    in_ranges![];
    picture_bias_gelu_tanh(io);
}

/// The end of one half of a layer and the norm that the next begins with. The kernel stores the sum
/// and reads it again for the norm; the mean and the variance come from the sum before it is
/// rounded.
#[kernel_contract(
    { binary: IND_6D55453E, PLACES: 4096, WIDTH: 1152, TERMS: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, TILE: 128, on: UNSERVED },
    { binary: IND_6D55453E, PLACES: 2048, WIDTH: 1152, TERMS: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, TILE: 128, on: UNSERVED },
)]
pub fn bias_add_layer_norm_generated<
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const TILE: usize,
    ROWS_MOST: Of<binary>,
    XBLOCK: Of<binary>,
    rows: Live<ROWS>,
>(
    io: picture_bias_add_layer_norm::Buffers<bf16, PLACES, WIDTH, TERMS, EPS_NUM, EPS_DEN, rows>,
) {
    built(binary {
        R0_BLOCK: TILE,
        WIDTH,
        EPS_NUM,
        EPS_DEN,
    });
    launch(
        [div_ceil(ROWS * PLACES, XBLOCK)],
        binary {
            in_ptr0: &io.r,
            in_ptr1: &io.a,
            in_ptr2: reads(io.b, flat(io.b, ROWS)),
            in_ptr3: reads(io.w, flat(io.w, ROWS)),
            in_ptr4: reads(io.c, flat(io.c, ROWS)),
            out_ptr0: &mut io.sum,
            out_ptr3: &mut io.y,
            xnumel: ROWS * PLACES,
            r0_numel: WIDTH,
        },
    );
    requires![ROWS * PLACES <= ROWS_MOST];
    in_ranges![];
    picture_bias_add_layer_norm(io);
}

/// The same kernel at the start of the tower, where the positions, a table of the model, stand in
/// the residual's place. The table is one picture's, so the build takes one.
#[kernel_contract(
    { binary: IND_6D55453E, PLACES: 4096, WIDTH: 1152, TERMS: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, TILE: 128, on: UNSERVED },
    { binary: IND_6D55453E, PLACES: 2048, WIDTH: 1152, TERMS: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, TILE: 128, on: UNSERVED },
)]
pub fn bias_add_table_layer_norm_generated<
    const PLACES: usize,
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const TILE: usize,
    ROWS_MOST: Of<binary>,
    XBLOCK: Of<binary>,
    rows: Live<ROWS>,
>(
    io: picture_bias_add_table_layer_norm::Buffers<
        bf16,
        PLACES,
        WIDTH,
        TERMS,
        EPS_NUM,
        EPS_DEN,
        rows,
    >,
) {
    built(binary {
        R0_BLOCK: TILE,
        WIDTH,
        EPS_NUM,
        EPS_DEN,
    });
    launch(
        [div_ceil(PLACES, XBLOCK)],
        binary {
            in_ptr0: reads(io.r, flat(io.r, ROWS)),
            in_ptr1: &io.a,
            in_ptr2: reads(io.b, flat(io.b, ROWS)),
            in_ptr3: reads(io.w, flat(io.w, ROWS)),
            in_ptr4: reads(io.c, flat(io.c, ROWS)),
            out_ptr0: &mut io.sum,
            out_ptr3: &mut io.y,
            xnumel: PLACES,
            r0_numel: WIDTH,
        },
    );
    requires![ROWS == 1];
    checks![PLACES <= ROWS_MOST];
    in_ranges![];
    picture_bias_add_table_layer_norm(io);
}

/// The mean of each 4 x 4 square of patches. The build is of one picture: its sizes stand in its
/// text.
#[kernel_contract(
    { binary: IND_5E0A4A05, SIDE: 16, BLOCK: 4, WIDTH: 1152, on: UNSERVED },
)]
pub fn mean_generated<
    const SIDE: usize,
    const BLOCK: usize,
    const WIDTH: usize,
    XBLOCK: Of<binary>,
    rows: Live<ROWS>,
>(
    io: picture_mean::Buffers<bf16, SIDE, BLOCK, WIDTH, rows>,
) {
    built(binary { SIDE, BLOCK, WIDTH });
    launch(
        [div_ceil(SIDE * SIDE * WIDTH, XBLOCK)],
        binary {
            in_ptr0: &io.x,
            out_ptr1: &mut io.y,
            xnumel: SIDE * SIDE * WIDTH,
            r0_numel: BLOCK * BLOCK,
        },
    );
    requires![ROWS == 1];
    in_ranges![];
    picture_mean(io);
}

/// vLLM's own norm behind the tower, by `1 + w`.
#[kernel_contract(
    { binary: IND_F6ACC0C1, PLACES: 256, WIDTH: 1152, EPS_NUM: 1, EPS_DEN: 1_000_000, TILE: 2048, on: UNSERVED },
)]
pub fn norm_plus_one_generated<
    const PLACES: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const TILE: usize,
    ROWS_MOST: Of<binary>,
    XBLOCK: Of<binary>,
    rows: Live<ROWS>,
>(
    io: picture_rms_norm_plus_one::Buffers<bf16, PLACES, WIDTH, EPS_NUM, EPS_DEN, rows>,
) {
    built(binary {
        R0_BLOCK: TILE,
        WIDTH,
        EPS_NUM,
        EPS_DEN,
    });
    launch(
        [div_ceil(ROWS * PLACES, XBLOCK)],
        binary {
            in_ptr0: &io.x,
            in_ptr1: reads(io.w, flat(io.w, ROWS)),
            out_ptr1: &mut io.y,
            xnumel: ROWS * PLACES,
            r0_numel: WIDTH,
        },
    );
    requires![ROWS * PLACES <= ROWS_MOST];
    in_ranges![];
    picture_rms_norm_plus_one(io);
}
