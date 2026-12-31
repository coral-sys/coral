//! The rounding of a product's input to FP8.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::quant::block_quantize;

/// vLLM's quantizer, its scales group by group: each group fills its cells up to `ALIGN` rows, as
/// the FP8 products read them. A block takes `PER_BLOCK` numbers. `EPS` are the bits of the f32
/// 1e-10, the least that a group's largest number counts as; `LEAST` and `MOST` those of -448 and
/// 448, the ends of the codes. The build is right for every `K` that `GROUP` divides.
///
/// **Another kernel than vLLM's on a small step.** Below 32 rows vLLM takes FlashInfer's rounding,
/// from 32 rows on this one; here it runs at every row count. Both round `x / scale` to the nearest
/// code with the scale `largest / 448`. FlashInfer multiplies by `448 / largest`, this kernel by
/// `1 / (largest / 448)`, and the two differ in an f32's last bits: a number nearly halfway between
/// two codes can get either. The operator takes both, since it allows an input to be off by 1/256
/// of itself. In f32, for groups whose largest is 1.078125 or 1.09375 and inputs of either sign:
///
/// | largest | input | exactly | this kernel | FlashInfer's | refused beside them |
/// |---|---|---|---|---|---|
/// | 1.078125 | 0.80859375 | 336 | 0x7B, 352 | 0x7A, 320 | 0x79, 288; 0x7C, 384 |
/// | 1.078125 | 0.01263427734375 | 5.25 | 0x4B, 5.5 | 0x4A, 5 | 0x49, 4.5; 0x4C, 6 |
/// | 1.09375 | 1.0546875 | 432 | 0x7E, 448 | 0x7E, 448 | 0x7C, 384 |
///
/// The last is the tie next to the largest code, where 0x7D, 416, is right too. A negative input
/// has the same code with the top bit set.
#[kernel_contract(
    { binary: ACT8_MN_BF16_E4M3_G128, K: 2048, GROUP: 128, ALIGN: 4, EPS: 0x2EDB_E6FF, LEAST: 0xC3E0_0000, MOST: 0x43E0_0000, PER_BLOCK: 4096, on: UNSERVED },
    { binary: ACT8_MN_BF16_E4M3_G128, K: 4096, GROUP: 128, ALIGN: 4, EPS: 0x2EDB_E6FF, LEAST: 0xC3E0_0000, MOST: 0x43E0_0000, PER_BLOCK: 4096, on: UNSERVED },
)]
pub fn quantize_by_group<
    const K: usize,
    const GROUP: usize,
    const ALIGN: usize,
    const EPS: u32,
    const LEAST: u32,
    const MOST: u32,
    const PER_BLOCK: usize,
    rows: Live<ROWS>,
>(
    io: block_quantize::Buffers<bf16, fp8_e4m3, K, GROUP, { round_up(ROWS, ALIGN) }, rows>,
) {
    let l = launch(
        [div_ceil(ROWS * K, PER_BLOCK)],
        binary {
            input: &io.x,
            output_q: &mut by_group(io.codes, io.scales, ROWS, GROUP),
            output_s: io.scales,
            num_groups: ROWS * K / GROUP,
            eps: bits(EPS),
            min_8bit: bits(LEAST),
            max_8bit: bits(MOST),
            scale_num_rows: K / GROUP,
            scale_stride: round_up(ROWS, ALIGN),
        },
    );
    block_quantize(l, io);
    in_ranges![];
}
