//! The token embedding.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::table::{lookup, lookup_rows};

/// This project's gather, one block a token.
#[kernel_contract(
    { binary: EMBED_GATHER_BF16, VOCAB: 128_256, WIDTH: 4096, on: [ONE_GPU, TWO_GPU_COPY] },
)]
pub fn embed<const VOCAB: usize, const WIDTH: usize, tokens: Live<ROWS>, ROWS_MOST: Of<binary>>(
    io: lookup::Buffers<bf16, VOCAB, WIDTH, tokens>,
    err: Flag![u32],
) {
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
    // `embed.hip`, line 22: the one access is `atomicOr(err, 1u)`, whose old value it drops.
    changes_nothing![at l: all_of(err)];
    lookup(l, io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}

/// One card's part of the gather, where each card holds a run of the table's rows: this project's
/// gather again, one block a row, which writes zeros for a token whose row another card holds. vLLM
/// makes this part of four launches: two that mask the tokens, the framework's gather and a masked
/// fill. The rows here are Gemma 3 27B's on each of two GPUs.
#[kernel_contract(
    { binary: EMBED_ROWS_BF16, VOCAB: 262_208, HELD: 131_104, WIDTH: 5376, FROM: 0, on: UNSERVED },
    { binary: EMBED_ROWS_BF16, VOCAB: 262_208, HELD: 131_104, WIDTH: 5376, FROM: 131_104, on: UNSERVED },
)]
pub fn embed_rows<
    const VOCAB: usize,
    const HELD: usize,
    const WIDTH: usize,
    const FROM: usize,
    rows: Live<ROWS>,
    ROWS_MOST: Of<binary>,
>(
    io: lookup_rows::Buffers<bf16, VOCAB, HELD, WIDTH, FROM, rows>,
) {
    checks![FROM + HELD <= VOCAB];
    let l = launch(
        [ROWS],
        binary {
            tok: &io.tok,
            held: &flat(io.held, ROWS),
            out: &mut io.out,
            rows: ROWS,
            n: WIDTH,
            first: FROM,
            rows_held: HELD,
        },
    );
    lookup_rows(l, io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}
