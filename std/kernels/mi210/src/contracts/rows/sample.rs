//! The device sampler.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::facts::picks;
use coral_kernel_contract_parts::sampler::sample;

/// This project's sampler, one block a pick. With `PICKED`, pick `j` is token `pick_rows[j]`, a
/// table that the kernel never reads.
#[kernel_contract(
    { binary: SAMPLE_BF16, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: true, on: TWO_GPU },
    { binary: SAMPLE_BF16, VOCAB: 128_256, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: false, on: ONE_GPU_DECODE },
    { binary: SAMPLE_BF16, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: true, on: UNSERVED },
    { binary: SAMPLE_BF16, VOCAB: 262_208, SETTINGS: 7, TOP_P: 2, MIN_P: 3, ONE_BITS: 0x3F80_0000, REFUSALS: 2, PICKED: false, on: UNSERVED },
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
    ROWS_MOST: Of<binary>,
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
    requires![PICKS <= ROWS_MOST];
}
