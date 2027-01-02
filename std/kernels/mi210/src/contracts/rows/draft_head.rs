//! The small kernels of a draft head from another checkpoint than its model's: what it starts from,
//! the turn of a key that is only kept, and its token. PyTorch's compiler writes them from
//! PyTorch's own operations (`kernels/gfx90a/src/torch_ops`).
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::draft::{three_rows, word_and_row_normed};
use coral_kernel_contract_parts::row::rotary_key;
use coral_kernel_contract_parts::sampler::named_largest;
use coral_kernel_contract_parts::table::gather_rows;

/// The word's row of the table and the row that the step starts from, each normed, side by side.
/// Two launches, for the compiler makes a kernel of each norm; each writes its half of the rows and
/// none of the other's. The second waits for the first, as it does on the one queue in any case:
/// the plan verifier asks it of two launches that write one buffer. The first takes a word for
/// every captured row, so a row past the live ones needs a word of the vocabulary too, any one.
#[kernel_contract(
    { word: IND_94397B21, row: IND_18337A41, VOCAB: 128_256, WIDTH: 4096, TILE: 4096, EPS_NUM: 1, EPS_DEN: 100_000, on: UNSERVED },
)]
pub fn draft_head_input<
    const VOCAB: usize,
    const WIDTH: usize,
    const TILE: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    ROWS_MOST: Of<word>,
    ROW_ROWS_MOST: Of<row, ROWS_MOST>,
    XBLOCK: Of<word>,
    ROW_XBLOCK: Of<row, XBLOCK>,
>(
    io: word_and_row_normed::Buffers<bf16, VOCAB, WIDTH, EPS_NUM, EPS_DEN, rows>,
) {
    built(word {
        R0_BLOCK: TILE,
        WIDTH,
        VOCAB,
        EPS_NUM,
        EPS_DEN,
    });
    built(row {
        R0_BLOCK: TILE,
        WIDTH,
        EPS_NUM,
        EPS_DEN,
    });
    let named = launch(
        [div_ceil(ROWS, XBLOCK)],
        word {
            in_ptr0: &io.tok,
            in_ptr1: &io.table,
            in_ptr2: &flat(io.w_word, ROWS),
            out_ptr1: &mut io.out,
            xnumel: ROWS,
            r0_numel: WIDTH,
        },
    );
    let normed = launch(
        [div_ceil(ROWS, ROW_XBLOCK)],
        row {
            in_ptr0: &io.x,
            in_ptr1: &flat(io.w_x, ROWS),
            out_ptr1: &mut io.out + size(bf16) * WIDTH,
            xnumel: ROWS,
            r0_numel: WIDTH,
        },
    )
    .after(named);
    reads![at normed: all_rows(io.out)];
    word_and_row_normed(named, io);
    requires![at [named, normed]: ROWS <= ROWS_MOST, ROWS <= ROW_ROWS_MOST];
    requires![at named: forall |t < ROWS| 0 <= io.tok[t] && io.tok[t] < VOCAB];
    in_ranges![];
}

/// The rows of three layers in one, copied as words of 32 bits with two numbers in each: a kernel
/// that moved them as floats would give a NaN other bits.
#[kernel_contract(
    { binary: IND_F6B4122A, WIDTH: 4096, WORDS: 2048, on: UNSERVED },
)]
pub fn draft_head_start<
    const WIDTH: usize,
    const WORDS: usize,
    rows: Live<ROWS>,
    XBLOCK: Of<binary>,
    ROWS_MOST: Of<binary>,
>(
    io: three_rows::Buffers<bf16, WIDTH, rows>,
) {
    checks![WORDS * size(i32) == WIDTH * size(bf16)];
    built(binary { WORDS });
    launch(
        [div_ceil(ROWS * (WORDS + WORDS + WORDS), XBLOCK)],
        binary {
            in_ptr0: &io.a as i32,
            in_ptr1: &io.b as i32,
            in_ptr2: &io.c as i32,
            out_ptr0: &mut io.out as i32,
            xnumel: ROWS * (WORDS + WORDS + WORDS),
        },
    );
    three_rows(io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}

/// The row that the head starts from, of each token that emits: a pick of rows by
/// [`super::head_rows::head_rows`]' code object, out of those that the product over
/// [`draft_head_start`]'s rows made.
#[kernel_contract(
    { binary: HEAD_ROWS_BF16, WIDTH: 4096, INPUTS: 12288, on: UNSERVED },
)]
pub fn draft_start_rows<
    const WIDTH: usize,
    const INPUTS: usize,
    picks: Live<PICKS>,
    tokens: Live<ROWS>,
    ROWS_MOST: Of<binary>,
>(
    io: gather_rows::Buffers<bf16, WIDTH, picks, tokens>,
    err: Flag![u32],
) {
    covers![gather("coral/matmul", [1, WIDTH, INPUTS, code(bf16)])];
    let l = launch(
        [PICKS],
        binary {
            tok: &io.pick_rows,
            table: &io.x,
            out: &mut io.out,
            err: both(err),
            rows: PICKS,
            n: WIDTH,
            vocab: ROWS,
        },
    );
    // `embed.hip`, line 22: the one access is `atomicOr(err, 1u)`, whose old value it drops.
    changes_nothing![at l: all_of(err)];
    gather_rows(l, io);
    in_ranges![];
    requires![PICKS <= ROWS_MOST];
}

/// The turn of the keys of a row that is only kept.
#[kernel_contract(
    { binary: IND_02BB28E7, KV_HEADS: 8, HEAD: 128, on: UNSERVED },
    { binary: IND_835FD1EB, KV_HEADS: 4, HEAD: 128, on: UNSERVED },
)]
pub fn rotary_k<
    const KV_HEADS: usize,
    const HEAD: usize,
    rows: Live<ROWS>,
    XBLOCK: Of<binary>,
    ROWS_MOST: Of<binary>,
>(
    io: rotary_key::Buffers<bf16, KV_HEADS, HEAD, rows>,
) {
    built(binary { KV_HEADS, HEAD });
    let l = launch(
        [div_ceil(ROWS * KV_HEADS * HEAD, XBLOCK)],
        binary {
            in_ptr0: io.kv,
            in_ptr1: &io.cos,
            in_ptr2: &io.sin,
            out_ptr0: &mut io.k_out,
            xnumel: ROWS * KV_HEADS * HEAD,
        },
    );
    rotary_key(l, io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}

/// The draft token of each row of logits, or -2, which is no token, for a row with a logit that is
/// not finite: as the sampler, it reports such a row itself. The compiler calls the result a
/// pointer that is read and written; the kernel only writes it.
#[kernel_contract(
    { binary: IND_8936FE52, ROWS_OF_HEAD: 32_000, TILE: 16384, on: UNSERVED },
)]
pub fn draft_head_pick<
    const ROWS_OF_HEAD: usize,
    const TILE: usize,
    emitted: Live<PICKS>,
    XBLOCK: Of<binary>,
    ROWS_MOST: Of<binary>,
>(
    io: named_largest::Buffers<bf16, ROWS_OF_HEAD, emitted>,
) {
    built(binary {
        R0_BLOCK: TILE,
        ROWS_OF_HEAD,
    });
    launch(
        [div_ceil(PICKS, XBLOCK)],
        binary {
            in_out_ptr0: &mut io.out,
            in_ptr0: &io.logits,
            in_ptr1: &flat(io.names, PICKS),
            xnumel: PICKS,
            r0_numel: ROWS_OF_HEAD,
        },
    );
    named_largest(io);
    in_ranges![];
    requires![PICKS <= ROWS_MOST];
}
