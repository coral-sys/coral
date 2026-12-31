//! The device sampler, and vLLM's pick of a draft token.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::facts::picks;
use coral_kernel_contract_parts::sampler::{largest, sample};

/// This project's sampler, the MI210's source built for sm_90, one block a pick. With `PICKED`,
/// pick `j` is token row `pick_rows[j]`, a table that the kernel never reads.
#[kernel_contract(
    { binary: SAMPLE_BF16, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: true, on: ONE_GPU },
    { binary: SAMPLE_BF16, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: false, on: ONE_GPU_DECODE },
    { binary: SAMPLE_BF16, VOCAB: 102_400, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: true, on: UNSERVED },
    { binary: SAMPLE_BF16, VOCAB: 102_400, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: false, on: UNSERVED },
    { binary: SAMPLE_BF16, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: true, on: UNSERVED },
    { binary: SAMPLE_BF16, VOCAB: 248_320, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: false, on: UNSERVED },
    { binary: SAMPLE_BF16, VOCAB: 129_280, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: true, on: UNSERVED },
    { binary: SAMPLE_BF16, VOCAB: 129_280, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: false, on: UNSERVED },
)]
pub fn sampler<
    const VOCAB: usize,
    const SETTINGS: usize,
    const TOP_P: usize,
    const MIN_P: usize,
    const ONE_BITS: u32,
    const REFUSALS: usize,
    const PICKED: bool,
    emitted: Live<PICKS>,
    rows: Param,
>(
    io: sample::Buffers<bf16, VOCAB, SETTINGS, TOP_P, MIN_P, ONE_BITS, REFUSALS, emitted>,
    #[when(PICKED)] pick_rows: Facts![i32; emitted],
) {
    let l = launch(
        [PICKS],
        binary {
            logits: &io.logits,
            words: &io.words,
            pos: &io.pos,
            out: &mut io.out,
            rows: PICKS,
            vocab: VOCAB,
        },
    );
    if PICKED {
        requires![picks::<emitted, rows>(pick_rows)];
    }
    sample(l, io);
    in_ranges![];
}

/// **vLLM's pick of its drafter's token** (`greedy_argmax.py`): the first launch takes the largest
/// number of each block of a row and its first place, the second the first of the largest blocks.
/// Both run over every captured row. With `PICKED`, pick `j` is token row `pick_rows[j]`, a table
/// that the kernels never read. A NaN counts as minus infinity (`greedy_argmax.py:23`). The second
/// loads `LOADS` places of a row at once, so all blocks of the row have to fit in them: a block
/// past them would be left out, and nothing would say so.
#[kernel_contract(
    { partial: GREEDY_ARGMAX_PARTIAL_V034_V248320, finish: GREEDY_ARGMAX_FINISH_V034_S61, VOCAB: 248_320, LOADS: 64, PICKED: true, on: UNSERVED },
    { partial: GREEDY_ARGMAX_PARTIAL_V034_V248320, finish: GREEDY_ARGMAX_FINISH_V034_S61, VOCAB: 248_320, LOADS: 64, PICKED: false, on: UNSERVED },
)]
pub fn first_largest<
    const VOCAB: usize,
    const LOADS: usize,
    const PICKED: bool,
    emitted: Live<PICKS>,
    rows: Param,
    BLOCK: Of<partial>,
    SPLITS: Of<partial>,
>(
    io: largest::Buffers<bf16, VOCAB, emitted>,
    best: Scratch![f32; PICKS, SPLITS],
    place: Scratch![i32; PICKS, SPLITS],
    #[when(PICKED)] pick_rows: Facts![i32; emitted],
) {
    built(partial {
        N: VOCAB,
        SX: VOCAB,
        SPLITS: div_ceil(VOCAB, BLOCK),
    });
    built(finish {
        SPLITS: SPLITS,
        BLOCK: round_up(SPLITS, LOADS),
    });
    let blocks = launch(
        [PICKS, SPLITS],
        partial {
            X: &io.logits,
            PV: &mut best,
            PI: &mut place,
        },
    );
    let picked = launch(
        [PICKS],
        finish {
            PV: &best,
            PI: &place,
            OUT: &mut io.out,
        },
    )
    .after(blocks);
    if PICKED {
        requires![at [blocks, picked]: picks::<emitted, rows>(pick_rows)];
    }
    largest(picked, io);
    in_ranges![];
}
