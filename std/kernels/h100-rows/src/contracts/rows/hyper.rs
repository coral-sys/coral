//! The hyper-connections of DeepSeek-V4-Flash: vLLM's kernels, written by TileLang. Each row is
//! computed from that row alone, and no kernel reads an index word: a row past the live ones is
//! computed from whatever stands there, and nobody reads it. Width, copies, tiles, splits and
//! rounds stand in the texts of the builds alone (`4096`, `16384`, `19` rounds behind the first);
//! `contract-scaffold` names them (`compiled_in`), and each contract here is held against them. The
//! epsilons stand there too (`1.000000e-06`), and nothing but the reader compares those.
//!
//! Each has a row for one card and a row for four (`WORLD`). Over four, each card runs the launches
//! on buffers of its own, and where these hold the same numbers what the cards store is one value.
//! No launch waits for another card.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::hyper::{copied, mix_in, mix_last, mix_out, mix_out_in};

/// The mix out alone, behind the last layer. Above 32 rows [`hyper_out_in_by_parts`] has the same
/// kernel in front of the next mixing in. The new copies go to a buffer of their own. The kernel
/// reads all copies of a column before it writes them, so vLLM also runs it in place.
#[kernel_contract(
    alike = WORLD,
    { binary: MHC_POST_BF16_H4096, COPIES: 4, WIDTH: 4096, WORLD: 1, on: UNSERVED },
    { binary: MHC_POST_BF16_H4096, COPIES: 4, WIDTH: 4096, WORLD: 4, on: UNSERVED },
)]
pub fn hyper_out<const COPIES: usize, const WIDTH: usize, const WORLD: usize, rows: Live<ROWS>>(
    io: mix_out::Buffers<bf16, COPIES, WIDTH, rows>,
) {
    built(binary { COPIES, WIDTH });
    launch(
        [ROWS],
        binary {
            a: &io.comb,
            b: &io.old,
            c: &io.post,
            d: &io.x,
            x: &mut io.new,
            num_tokens: ROWS,
        },
    );
    mix_out(io);
    in_ranges![];
}

/// From the result of one half of a layer to the normed input of the next, up to 32 rows, two
/// launches: above that stands [`hyper_out_in_by_parts`], as at vLLM. `project` mixes the result
/// into the copies, stores them, and takes the copies, not yet rounded, through the matrix of the
/// next weights: a block has a row, `TILE` of the numbers and one of `SPLITS` parts of the width,
/// and leaves partial sums. `finish` adds these up, makes the weights, balances the matrix, mixes
/// the stored copies into one row and norms it.
///
/// `finish` makes the norm's root from the mixed row before it is rounded to bf16 and multiplies
/// the rounded one. Its loop of rounds is left out for a row whose sum of squares is not a number:
/// that row's results are none either.
///
/// `SPLITS` is compiled into `finish`, and `project` is given it. vLLM takes tiles of 2 below 16
/// rows and of 6 from there to 32. Each build is right for any number of rows.
#[kernel_contract(
    alike = WORLD,
    { project: MHC_FUSED_BF16_H4096_T2, finish: MHC_PRE_NORM_BF16_H4096_S8, COPIES: 4, WIDTH: 4096, TILE: 2, SPLITS: 8, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, WORLD: 1, on: UNSERVED },
    { project: MHC_FUSED_BF16_H4096_T6, finish: MHC_PRE_NORM_BF16_H4096_S8, COPIES: 4, WIDTH: 4096, TILE: 6, SPLITS: 8, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, WORLD: 1, on: UNSERVED },
    { project: MHC_FUSED_BF16_H4096_T2, finish: MHC_PRE_NORM_BF16_H4096_S8, COPIES: 4, WIDTH: 4096, TILE: 2, SPLITS: 8, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, WORLD: 4, on: UNSERVED },
    { project: MHC_FUSED_BF16_H4096_T6, finish: MHC_PRE_NORM_BF16_H4096_S8, COPIES: 4, WIDTH: 4096, TILE: 6, SPLITS: 8, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, WORLD: 4, on: UNSERVED },
)]
pub fn hyper_out_in<
    const COPIES: usize,
    const WIDTH: usize,
    const TILE: usize,
    const SPLITS: usize,
    const ROUNDS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    const SCALES: usize,
    const WORLD: usize,
    rows: Live<ROWS>,
>(
    io: mix_out_in::Buffers<
        bf16,
        COPIES,
        WIDTH,
        ROUNDS,
        EPS_NUM,
        EPS_DEN,
        MIX_NUM,
        MIX_DEN,
        SCALES,
        rows,
    >,
    sums: Scratch![f32; SPLITS * ROWS, COPIES + COPIES + COPIES * COPIES],
    squares: Scratch![f32; SPLITS * ROWS],
) {
    built(project {
        COPIES,
        WIDTH,
        TILE,
    });
    built(finish {
        COPIES,
        WIDTH,
        SPLITS,
        ROUNDS,
    });
    let projected = launch(
        [ROWS, (COPIES + COPIES + COPIES * COPIES) / TILE, SPLITS],
        project {
            comb_mix: &io.old_comb,
            post_mix: &io.old_post,
            residual_in: &io.old,
            residual_out: &mut io.new,
            rp_out: &mut squares,
            weight_t: &io.matrix,
            x_in: &io.x,
            yp_out: &mut sums,
            num_tokens: ROWS,
            split_k: SPLITS,
        },
    );
    launch(
        [ROWS],
        finish {
            comb_mix: &mut io.comb,
            gemm_out_mul: &sums,
            gemm_out_sqrsum: &squares,
            hc_base: &flat(io.base, ROWS),
            hc_scale: &flat(io.scale, ROWS),
            layer_input: &mut io.y,
            norm_weight: &flat(io.w, ROWS),
            post_mix: &mut io.post,
            residual: &io.new,
            num_tokens: ROWS,
        },
    )
    .after(projected);
    mix_out_in(io);
    in_ranges![];
}

/// The embedded row as four copies, by a small kernel of this project: a block a row, no list and
/// no word beside.
///
/// vLLM has a kernel for the first layer that takes the row alone; it reads a weight that no
/// checkpoint has, the first one added up over the copies.
#[kernel_contract(
    alike = WORLD,
    { binary: V4_COPIES_BF16, COPIES: 4, WIDTH: 4096, FOUR: 4, WORLD: 1, on: UNSERVED },
    { binary: V4_COPIES_BF16, COPIES: 4, WIDTH: 4096, FOUR: 4, WORLD: 4, on: UNSERVED },
)]
pub fn hyper_copies<
    const COPIES: usize,
    const WIDTH: usize,
    const FOUR: usize,
    const WORLD: usize,
    rows: Live<ROWS>,
>(
    io: copied::Buffers<bf16, COPIES, WIDTH, rows>,
) {
    // It copies four numbers at once, and would leave those behind the last whole four.
    checks![WIDTH % FOUR == 0];
    launch(
        [ROWS],
        binary {
            x: &io.x,
            copies: &mut io.copies,
            width: WIDTH,
            count: COPIES,
        },
    );
    copied(io);
    in_ranges![];
}

/// The normed input of a half from the copies as they are stored, two launches: in the first layer
/// up to 32 rows, and right at any size, where [`hyper_in_by_parts`] is quicker. `project` takes
/// the copies through the matrix in plain f32, `TILE` of the numbers a block; vLLM runs it where
/// DeepGEMM is not there. `finish` is that of [`hyper_out_in`] with one part.
#[kernel_contract(
    alike = WORLD,
    { project: HC_PRENORM_BF16_H4096_T4, finish: MHC_PRE_NORM_BF16_H4096_S1, COPIES: 4, WIDTH: 4096, TILE: 4, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, WORLD: 1, on: UNSERVED },
    { project: HC_PRENORM_BF16_H4096_T4, finish: MHC_PRE_NORM_BF16_H4096_S1, COPIES: 4, WIDTH: 4096, TILE: 4, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, WORLD: 4, on: UNSERVED },
)]
pub fn hyper_in<
    const COPIES: usize,
    const WIDTH: usize,
    const TILE: usize,
    const ROUNDS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    const SCALES: usize,
    const WORLD: usize,
    rows: Live<ROWS>,
>(
    io: mix_in::Buffers<
        bf16,
        COPIES,
        WIDTH,
        ROUNDS,
        EPS_NUM,
        EPS_DEN,
        MIX_NUM,
        MIX_DEN,
        SCALES,
        rows,
    >,
    sums: Scratch![f32; ROWS, COPIES + COPIES + COPIES * COPIES],
    squares: Scratch![f32; ROWS],
) {
    built(project {
        COPIES,
        WIDTH,
        TILE,
    });
    built(finish {
        COPIES,
        WIDTH,
        SPLITS: 1,
        ROUNDS,
    });
    let projected = launch(
        [ROWS, (COPIES + COPIES + COPIES * COPIES) / TILE],
        project {
            r#fn: &io.matrix,
            out: &mut sums,
            sqrsum: &mut squares,
            x: &io.copies,
            num_tokens: ROWS,
        },
    );
    launch(
        [ROWS],
        finish {
            comb_mix: &mut io.comb,
            gemm_out_mul: &sums,
            gemm_out_sqrsum: &squares,
            hc_base: &flat(io.base, ROWS),
            hc_scale: &flat(io.scale, ROWS),
            layer_input: &mut io.y,
            norm_weight: &flat(io.w, ROWS),
            post_mix: &mut io.post,
            residual: &io.copies,
            num_tokens: ROWS,
        },
    )
    .after(projected);
    mix_in(io);
    in_ranges![];
}

/// [`hyper_in`] for many rows, in the first layer, by the launches that vLLM takes above 32:
/// `project` is DeepGEMM's product, `finish` that of [`hyper_out_in`] with as many parts. A block
/// of `project` has `TILE` rows and one of `SPLITS` parts of the width, `BLOCKS` times `TILE`
/// numbers of it, and leaves that part's sums: part by part, row by row. `finish` adds them up.
///
/// **The matrix is multiplied rounded to TF32**: its map loads each f32 number with 11 significant
/// bits, to the nearest, ties to even, which is off by at most 1 part in 2,048. The copies are bf16
/// as they are and the sums f32. So the weights are less fine than those of [`hyper_in`], which
/// multiplies the matrix as it stands. vLLM does the same at these sizes. The operators' words do
/// not name it.
///
/// **What it is for**: 1 to `MOST` rows, with any of its builds; vLLM takes 16 parts up to 1,664
/// rows, 4 up to 4,224 and 1 above. Rows past the live ones are computed from whatever stands
/// there. In a tile that is not full the map gives zeros for the rows that are not there, and
/// nothing is written for them. Both launches work out places in the sums from `ROWS`, so both are
/// given the same number. No launch reads an index word or a page. The numbers of the copies are
/// bounded as the part says.
#[kernel_contract(
    alike = WORLD,
    { project: HC_TF32_BF16_H4096_S16, finish: MHC_PRE_NORM_BF16_H4096_S16, COPIES: 4, WIDTH: 4096, TILE: 64, SPLITS: 16, BLOCKS: 16, MOST: 8192, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, WORLD: 1, on: UNSERVED },
    { project: HC_TF32_BF16_H4096_S4, finish: MHC_PRE_NORM_BF16_H4096_S4, COPIES: 4, WIDTH: 4096, TILE: 64, SPLITS: 4, BLOCKS: 64, MOST: 8192, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, WORLD: 1, on: UNSERVED },
    { project: HC_TF32_BF16_H4096_S16, finish: MHC_PRE_NORM_BF16_H4096_S16, COPIES: 4, WIDTH: 4096, TILE: 64, SPLITS: 16, BLOCKS: 16, MOST: 8192, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, WORLD: 4, on: UNSERVED },
)]
pub fn hyper_in_by_parts<
    const COPIES: usize,
    const WIDTH: usize,
    const TILE: usize,
    const SPLITS: usize,
    const BLOCKS: usize,
    const MOST: usize,
    const ROUNDS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    const SCALES: usize,
    const WORLD: usize,
    rows: Live<ROWS>,
>(
    io: mix_in::Buffers<
        bf16,
        COPIES,
        WIDTH,
        ROUNDS,
        EPS_NUM,
        EPS_DEN,
        MIX_NUM,
        MIX_DEN,
        SCALES,
        rows,
    >,
    sums: Scratch![f32; SPLITS * ROWS, COPIES + COPIES + COPIES * COPIES],
    squares: Scratch![f32; SPLITS * ROWS],
) {
    checks![SPLITS * BLOCKS * TILE == COPIES * WIDTH];
    built(project {
        N: COPIES + COPIES + COPIES * COPIES,
        K: COPIES * WIDTH,
        TILE,
        PART: TILE,
        SPLITS,
    });
    built(finish {
        COPIES,
        WIDTH,
        SPLITS,
        ROUNDS,
    });
    let projected = launch(
        [SPLITS * div_ceil(ROWS, TILE)],
        project {
            shape_m: ROWS,
            tensor_map_a: tmap(&io.copies, [COPIES * WIDTH, 0]),
            tensor_map_b: tmap(
                &io.matrix as tf32,
                [COPIES * WIDTH, COPIES + COPIES + COPIES * COPIES],
            ),
            tensor_map_d: tmap(&mut sums, [COPIES + COPIES + COPIES * COPIES, 0, SPLITS]),
            sqr_sum: &mut squares,
        },
    );
    let finished = launch(
        [ROWS],
        finish {
            comb_mix: &mut io.comb,
            gemm_out_mul: &sums,
            gemm_out_sqrsum: &squares,
            hc_base: &flat(io.base, ROWS),
            hc_scale: &flat(io.scale, ROWS),
            layer_input: &mut io.y,
            norm_weight: &flat(io.w, ROWS),
            post_mix: &mut io.post,
            residual: &io.copies,
            num_tokens: ROWS,
        },
    )
    .after(projected);
    mix_in(io);
    requires![at [projected, finished]: ROWS <= MOST];
    in_ranges![];
}

/// [`hyper_out_in`] for many rows, by vLLM's three launches above 32: `out` is the kernel of
/// [`hyper_out`], and `project` and `finish` are those of [`hyper_in_by_parts`], over the copies
/// that `out` stored. What that contract says of its rows, its places and its limit holds here.
///
/// **It says what [`hyper_out_in`] says, by one more rounding**: there the weights are made from
/// the new copies before they are rounded, and here from the copies as they stand in memory, in
/// bf16; and the matrix is multiplied rounded to TF32. vLLM does both at these sizes. It is one
/// contract and not two behind each other, since the plans of a server have one graph, and in that
/// the new copies stand twice.
#[kernel_contract(
    alike = WORLD,
    { out: MHC_POST_BF16_H4096, project: HC_TF32_BF16_H4096_S16, finish: MHC_PRE_NORM_BF16_H4096_S16, COPIES: 4, WIDTH: 4096, TILE: 64, SPLITS: 16, BLOCKS: 16, MOST: 8192, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, WORLD: 1, on: UNSERVED },
    { out: MHC_POST_BF16_H4096, project: HC_TF32_BF16_H4096_S4, finish: MHC_PRE_NORM_BF16_H4096_S4, COPIES: 4, WIDTH: 4096, TILE: 64, SPLITS: 4, BLOCKS: 64, MOST: 8192, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, WORLD: 1, on: UNSERVED },
    { out: MHC_POST_BF16_H4096, project: HC_TF32_BF16_H4096_S16, finish: MHC_PRE_NORM_BF16_H4096_S16, COPIES: 4, WIDTH: 4096, TILE: 64, SPLITS: 16, BLOCKS: 16, MOST: 8192, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, WORLD: 4, on: UNSERVED },
)]
pub fn hyper_out_in_by_parts<
    const COPIES: usize,
    const WIDTH: usize,
    const TILE: usize,
    const SPLITS: usize,
    const BLOCKS: usize,
    const MOST: usize,
    const ROUNDS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    const SCALES: usize,
    const WORLD: usize,
    rows: Live<ROWS>,
>(
    io: mix_out_in::Buffers<
        bf16,
        COPIES,
        WIDTH,
        ROUNDS,
        EPS_NUM,
        EPS_DEN,
        MIX_NUM,
        MIX_DEN,
        SCALES,
        rows,
    >,
    sums: Scratch![f32; SPLITS * ROWS, COPIES + COPIES + COPIES * COPIES],
    squares: Scratch![f32; SPLITS * ROWS],
) {
    checks![SPLITS * BLOCKS * TILE == COPIES * WIDTH];
    built(out { COPIES, WIDTH });
    built(project {
        N: COPIES + COPIES + COPIES * COPIES,
        K: COPIES * WIDTH,
        TILE,
        PART: TILE,
        SPLITS,
    });
    built(finish {
        COPIES,
        WIDTH,
        SPLITS,
        ROUNDS,
    });
    let mixed = launch(
        [ROWS],
        out {
            a: &io.old_comb,
            b: &io.old,
            c: &io.old_post,
            d: &io.x,
            x: &mut io.new,
            num_tokens: ROWS,
        },
    );
    let projected = launch(
        [SPLITS * div_ceil(ROWS, TILE)],
        project {
            shape_m: ROWS,
            tensor_map_a: tmap(&io.new, [COPIES * WIDTH, 0]),
            tensor_map_b: tmap(
                &io.matrix as tf32,
                [COPIES * WIDTH, COPIES + COPIES + COPIES * COPIES],
            ),
            tensor_map_d: tmap(&mut sums, [COPIES + COPIES + COPIES * COPIES, 0, SPLITS]),
            sqr_sum: &mut squares,
        },
    )
    .after(mixed);
    let finished = launch(
        [ROWS],
        finish {
            comb_mix: &mut io.comb,
            gemm_out_mul: &sums,
            gemm_out_sqrsum: &squares,
            hc_base: &flat(io.base, ROWS),
            hc_scale: &flat(io.scale, ROWS),
            layer_input: &mut io.y,
            norm_weight: &flat(io.w, ROWS),
            post_mix: &mut io.post,
            residual: &io.new,
            num_tokens: ROWS,
        },
    )
    .after(projected);
    mix_out_in(io);
    requires![at [mixed, projected, finished]: ROWS <= MOST];
    in_ranges![];
}

/// The copies behind the last layer as one row, with weights of its own. The model's last norm
/// comes after it and is another kernel's.
#[kernel_contract(
    alike = WORLD,
    { binary: HC_HEAD_BF16_H4096, COPIES: 4, WIDTH: 4096, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, WORLD: 1, on: UNSERVED },
    { binary: HC_HEAD_BF16_H4096, COPIES: 4, WIDTH: 4096, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, WORLD: 4, on: UNSERVED },
)]
pub fn hyper_last<
    const COPIES: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    const WORLD: usize,
    rows: Live<ROWS>,
>(
    io: mix_last::Buffers<bf16, COPIES, WIDTH, EPS_NUM, EPS_DEN, MIX_NUM, MIX_DEN, rows>,
) {
    built(binary { COPIES, WIDTH });
    launch(
        [ROWS],
        binary {
            r#fn: &io.matrix,
            hc_base: &flat(io.base, ROWS),
            hc_scale: &flat(io.scale, ROWS),
            out: &mut io.y,
            residual: &io.copies,
            num_tokens: ROWS,
        },
    );
    mix_last(io);
    in_ranges![];
}
