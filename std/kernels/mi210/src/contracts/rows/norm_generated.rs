//! The norms by `1 + w` around the two residual adds of a layer, by two kernels that vLLM's
//! compiler makes of vLLM's own operations. The sum behind the attention is stored nowhere: the
//! second kernel adds the residual, the attention's part and the MLP's at once, so a layer rounds
//! its residual once.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::row::{norm_add_norm_add_norm, norm_of_add_norm};

/// Behind the attention: the norm before the MLP, of a sum that is not stored. A sum of squares
/// that is not finite is not caught: no error word.
#[kernel_contract(
    { binary: IND_E8DD7A8E, WIDTH: 5376, TERMS: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, TILE: 1024, on: UNSERVED },
)]
pub fn norm_of_add_norm_generated<
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const TILE: usize,
    rows: Live<ROWS>,
    XBLOCK: Of<binary>,
    ROWS_MOST: Of<binary>,
>(
    io: norm_of_add_norm::Buffers<bf16, WIDTH, TERMS, EPS_NUM, EPS_DEN, rows>,
) {
    built(binary {
        R0_BLOCK: TILE,
        WIDTH,
        EPS_NUM,
        EPS_DEN,
    });
    launch(
        [div_ceil(ROWS, XBLOCK)],
        binary {
            in_ptr0: &io.a,
            in_ptr1: &flat(io.a_w, ROWS),
            in_ptr2: &io.r,
            in_ptr3: &flat(io.w, ROWS),
            out_ptr2: &mut io.y,
            xnumel: ROWS,
            r0_numel: WIDTH,
        },
    );
    norm_of_add_norm(io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}

/// Behind the MLP: both adds of the layer, the sum stored once, and the next norm, for which the
/// kernel keeps the sum in f32.
#[kernel_contract(
    { binary: IND_1FBD4E9C, WIDTH: 5376, TERMS: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, TILE: 1024, on: UNSERVED },
)]
pub fn norm_add_norm_add_norm_generated<
    const WIDTH: usize,
    const TERMS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const TILE: usize,
    rows: Live<ROWS>,
    XBLOCK: Of<binary>,
    ROWS_MOST: Of<binary>,
>(
    io: norm_add_norm_add_norm::Buffers<bf16, WIDTH, TERMS, EPS_NUM, EPS_DEN, rows>,
    exact: Scratch![f32; ROWS, WIDTH],
) {
    built(binary {
        R0_BLOCK: TILE,
        WIDTH,
        EPS_NUM,
        EPS_DEN,
    });
    let l = launch(
        [div_ceil(ROWS, XBLOCK)],
        binary {
            in_ptr0: &io.b,
            in_ptr1: &io.a,
            in_ptr2: &flat(io.b_w, ROWS),
            in_ptr3: &io.r,
            in_ptr4: &flat(io.a_w, ROWS),
            in_ptr5: &flat(io.w, ROWS),
            out_ptr2: both(exact),
            out_ptr3: &mut io.sum,
            out_ptr5: &mut io.y,
            xnumel: ROWS,
            r0_numel: WIDTH,
        },
    );
    // `k_1fbd4e9c.py`: line 96 stores the sum of a row, and line 105 loads it at the same places.
    written_inside![at l: all_of(exact)];
    norm_add_norm_add_norm(io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}
