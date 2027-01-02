//! The first operator of a model whose prompt has tokens that stand for the rows of a picture.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::table::{lookup_none_auxiliary, lookup_or_auxiliary};

/// What PyTorch's compiler makes of PyTorch's own operations
/// (`kernels/gfx90a/src/torch_ops/word_or_picture_row.py`), with 147 / 2 = 73.5, the root of the
/// width as a bf16, in its text. It takes one token a token and one table of all kept rows, of
/// `UNITS` pictures. For a token of the vocabulary it loads row 0 of the kept rows too, for a
/// picture's row that of token 0, and uses neither. A token that names no row of the two tables
/// gets word 0's, so the tokens past the live ones may hold anything.
#[kernel_contract(
    { binary: IND_A35AFD45, VOCAB: 262_208, WIDTH: 5376, NUM: 147, DEN: 2, PLACES: 256, UNITS: 16, ONE: 65_536, on: UNSERVED },
)]
pub fn embed_auxiliary<
    const VOCAB: usize,
    const WIDTH: usize,
    const NUM: usize,
    const DEN: usize,
    const PLACES: usize,
    const UNITS: usize,
    const ONE: usize,
    tokens: Live<ROWS>,
    INDEX_MOST: Of<binary>,
    XBLOCK: Of<binary>,
    ROWS_MOST: Of<binary>,
>(
    io: lookup_or_auxiliary::Buffers<bf16, VOCAB, WIDTH, NUM, DEN, PLACES, UNITS, tokens>,
) {
    // It counts every index in an i32.
    checks![
        VOCAB * WIDTH <= INDEX_MOST,
        UNITS * PLACES * WIDTH <= INDEX_MOST
    ];
    built(binary {
        WIDTH,
        SCALE_Q16: ONE * NUM / DEN,
    });
    let l = launch(
        [div_ceil(ROWS * WIDTH, XBLOCK)],
        binary {
            in_ptr0: &io.at,
            in_ptr1: &io.kept,
            in_ptr2: &io.table,
            out_ptr0: &mut io.out,
            ks0: VOCAB,
            ks1: UNITS * PLACES,
            xnumel: ROWS * WIDTH,
        },
    );
    lookup_or_auxiliary(l, io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}

/// This project's gather with the scale built in, one block a token, for a record without a
/// picture, in the tokens of a model that has them. The build has the scale in 65,536ths: 147 / 2
/// is 73.5, the root of the width as a bf16.
#[kernel_contract(
    { binary: EMBED_GATHER_SCALED_BF16_G3, VOCAB: 262_208, WIDTH: 5376, NUM: 147, DEN: 2, PLACES: 256, ONE: 65_536, on: UNSERVED },
)]
pub fn embed_none_auxiliary<
    const VOCAB: usize,
    const WIDTH: usize,
    const NUM: usize,
    const DEN: usize,
    const PLACES: usize,
    const ONE: usize,
    tokens: Live<ROWS>,
    ROWS_MOST: Of<binary>,
>(
    io: lookup_none_auxiliary::Buffers<bf16, VOCAB, WIDTH, NUM, DEN, PLACES, tokens>,
    err: Flag![u32],
) {
    built(binary {
        SCALE_Q16: ONE * NUM / DEN,
    });
    let l = launch(
        [ROWS],
        binary {
            tok: &io.tok,
            table: &io.table,
            out: &mut io.out,
            err: both(err),
            rows: ROWS,
            n: WIDTH,
            vocab: VOCAB,
        },
    );
    // `embed_scaled.hip`, line 27: the one access is `atomicOr(err, 1u)`, whose old value it drops.
    changes_nothing![at l: all_of(err)];
    lookup_none_auxiliary(l, io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}
