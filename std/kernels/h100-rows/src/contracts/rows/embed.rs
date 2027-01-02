//! The token embedding.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::table::lookup;

/// This project's gather, the MI210's source built for sm_90, one block a token. A token outside
/// the vocabulary sets a bit of `err` and gives a row of zeros. The last row is the table by which
/// a draft token of DeepSeek-V4-Flash's drafter moves the logits of the next.
#[kernel_contract(
    { binary: EMBED_GATHER_BF16, VOCAB: 128_256, WIDTH: 4096, on: [ONE_GPU, TWO_GPU_COPY] },
    { binary: EMBED_GATHER_BF16, VOCAB: 102_400, WIDTH: 2048, on: UNSERVED },
    { binary: EMBED_GATHER_BF16, VOCAB: 248_320, WIDTH: 2048, on: UNSERVED },
    { binary: EMBED_GATHER_BF16, VOCAB: 129_280, WIDTH: 256, on: UNSERVED },
)]
pub fn embed<const VOCAB: usize, const WIDTH: usize, tokens: Live<ROWS>>(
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
}

/// The embedding of DeepSeek-V4-Flash, by the launch of [`embed`], for one GPU and for four. Over
/// four each looks the same words up in a table of its own, and the rows are one value on all of
/// them: the first mixing reads its copies, and that is one value too.
#[kernel_contract(
    alike = WORLD,
    { binary: EMBED_GATHER_BF16, VOCAB: 129_280, WIDTH: 4096, WORLD: 1, on: UNSERVED },
    { binary: EMBED_GATHER_BF16, VOCAB: 129_280, WIDTH: 4096, WORLD: 4, on: UNSERVED },
)]
pub fn embed_alike<
    const VOCAB: usize,
    const WIDTH: usize,
    const WORLD: usize,
    tokens: Live<ROWS>,
>(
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
}
