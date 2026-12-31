//! The rounding of a product's input to FP8 with powers of two as scales, for DeepSeek-V4-Flash.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::quant_mx::block_quantize_mx;

/// vLLM's quantizer as it runs for DeepSeek models on this GPU: the build of
/// [`quantize_by_group`](super::quantize::quantize_by_group) whose scales are rounded up to a power
/// of two. A block takes `PER_BLOCK` numbers. `EPS` are the bits of the f32 1e-10, the least that a
/// group's largest number counts as; `LOW` and `HIGH` those of -448 and 448.
///
/// The kernel also takes no scale below `1e-10`, so the least one is `2^-33`, that number rounded
/// up.
///
/// The rows are the inputs of the attention's first products and of the shared expert's (4,096), of
/// the queries' second (1,024), of the output's last (2,048), and of the shared expert's second
/// (512, a quarter of its width); and of the drafter's first (12,288, three layers' results).
#[kernel_contract(
    { binary: ACT8_MN_BF16_E4M3_G128_UE8M0, K: 4096, GROUP: 128, BITS: 8, FLOOR: 33, ALIGN: 4, EPS: 0x2EDB_E6FF, LOW: 0xC3E0_0000, HIGH: 0x43E0_0000, PER_BLOCK: 4096, on: UNSERVED },
    { binary: ACT8_MN_BF16_E4M3_G128_UE8M0, K: 1024, GROUP: 128, BITS: 8, FLOOR: 33, ALIGN: 4, EPS: 0x2EDB_E6FF, LOW: 0xC3E0_0000, HIGH: 0x43E0_0000, PER_BLOCK: 4096, on: UNSERVED },
    { binary: ACT8_MN_BF16_E4M3_G128_UE8M0, K: 2048, GROUP: 128, BITS: 8, FLOOR: 33, ALIGN: 4, EPS: 0x2EDB_E6FF, LOW: 0xC3E0_0000, HIGH: 0x43E0_0000, PER_BLOCK: 4096, on: UNSERVED },
    { binary: ACT8_MN_BF16_E4M3_G128_UE8M0, K: 512, GROUP: 128, BITS: 8, FLOOR: 33, ALIGN: 4, EPS: 0x2EDB_E6FF, LOW: 0xC3E0_0000, HIGH: 0x43E0_0000, PER_BLOCK: 4096, on: UNSERVED },
    { binary: ACT8_MN_BF16_E4M3_G128_UE8M0, K: 12288, GROUP: 128, BITS: 8, FLOOR: 33, ALIGN: 4, EPS: 0x2EDB_E6FF, LOW: 0xC3E0_0000, HIGH: 0x43E0_0000, PER_BLOCK: 4096, on: UNSERVED },
)]
pub fn quantize_mx_by_group<
    const K: usize,
    const GROUP: usize,
    const BITS: usize,
    const FLOOR: usize,
    const ALIGN: usize,
    const EPS: u32,
    const LOW: u32,
    const HIGH: u32,
    const PER_BLOCK: usize,
    rows: Live<ROWS>,
>(
    io: block_quantize_mx::Buffers<
        bf16,
        fp8_e4m3,
        K,
        GROUP,
        BITS,
        FLOOR,
        { round_up(ROWS, ALIGN) },
        rows,
    >,
) {
    // A block that is counted for more numbers than it takes leaves the others as they were.
    built(binary { PER_BLOCK });
    let l = launch(
        [div_ceil(ROWS * K, PER_BLOCK)],
        binary {
            input: &io.x,
            output_q: &mut by_group(io.codes, io.scales, ROWS, GROUP),
            output_s: io.scales,
            num_groups: ROWS * K / GROUP,
            eps: bits(EPS),
            min_8bit: bits(LOW),
            max_8bit: bits(HIGH),
            scale_num_rows: K / GROUP,
            scale_stride: round_up(ROWS, ALIGN),
        },
    );
    block_quantize_mx(l, io);
    in_ranges![];
}
