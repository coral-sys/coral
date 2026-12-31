//! The rotary turn of q and k.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::row::rotary;

/// vLLM's Inductor kernels of two parts, k first, the MI210's sources built for sm_90; the second
/// is one of two GPUs' half. Its programs are counted part by part, from the two numbers of values;
/// it never reads `ks0`, the number of rows.
#[kernel_contract(
    { binary: IND_E15BCAED_SM90, HEADS: 32, KV_HEADS: 8, HEAD: 128, on: ONE_GPU },
    { binary: IND_E0025047_SM90, HEADS: 16, KV_HEADS: 4, HEAD: 128, on: TWO_GPU_HALF },
)]
pub fn rotary_qk<
    const HEADS: usize,
    const KV_HEADS: usize,
    const HEAD: usize,
    tokens: Live<ROWS>,
    XBLOCK: Of<binary>,
>(
    io: rotary::Buffers<bf16, HEADS, KV_HEADS, HEAD, tokens>,
) {
    let l = launch(
        [div_ceil(ROWS * KV_HEADS * HEAD, XBLOCK) + div_ceil(ROWS * HEADS * HEAD, XBLOCK)],
        binary {
            in_ptr0: io.qkv,
            in_ptr1: &io.cos,
            in_ptr2: &io.sin,
            out_ptr1: &mut io.k_out,
            out_ptr3: &mut io.q_out,
            ks0: ROWS,
            xnumel_0: ROWS * KV_HEADS * HEAD,
            xnumel_1: ROWS * HEADS * HEAD,
        },
    );
    rotary(l, io);
    in_ranges![];
}
