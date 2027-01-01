//! **DeepSeek-V4-Flash's products by a weight in codes, over all eight ranks** ([`super`]). Every
//! value and every weight is a rank's own.
use crate::binaries::ranks::coded::{
    CODED_1024_4096, CODED_4096_1024, CODED_4096_512, CODED_4096_256, CODED_1024_8192,
};
use super::parts::coded::products_in_codes;
use coral_kernel_contract_forms::kernel_contract;

/// A rank's rows times its weight in FP8, with a 32-bit scale for each block of 128 by 128.
#[kernel_contract(
    { build: each CODED_1024_4096, K: 1024, N0: 4096, BLOCK: 128, RANKS: 8, on: MESH },
    { build: each CODED_4096_1024, K: 4096, N0: 1024, BLOCK: 128, RANKS: 8, on: MESH },
    { build: each CODED_4096_512, K: 4096, N0: 512, BLOCK: 128, RANKS: 8, on: MESH },
    { build: each CODED_4096_256, K: 4096, N0: 256, BLOCK: 128, RANKS: 8, on: MESH },
    { build: each CODED_1024_8192, K: 1024, N0: 8192, BLOCK: 128, RANKS: 8, on: MESH },
)]
pub fn all_products_in_codes<
    const K: usize,
    const N0: usize,
    const BLOCK: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: products_in_codes::Buffers<bf16, fp8_e4m3, f32, K, N0, BLOCK, RANKS, rows>,
) {
    built(build { K, N: N0, BLOCK });
    let l = launch(
        [1],
        build {
            x0: io.x0,
            x1: io.x1,
            x2: io.x2,
            x3: io.x3,
            x4: io.x4,
            x5: io.x5,
            x6: io.x6,
            x7: io.x7,
            w0: io.w0,
            w1: io.w1,
            w2: io.w2,
            w3: io.w3,
            w4: io.w4,
            w5: io.w5,
            w6: io.w6,
            w7: io.w7,
            scale0: io.scale0,
            scale1: io.scale1,
            scale2: io.scale2,
            scale3: io.scale3,
            scale4: io.scale4,
            scale5: io.scale5,
            scale6: io.scale6,
            scale7: io.scale7,
            y0: io.y0,
            y1: io.y1,
            y2: io.y2,
            y3: io.y3,
            y4: io.y4,
            y5: io.y5,
            y6: io.y6,
            y7: io.y7,
        },
    );
    products_in_codes(l, io);
}

#[cfg(test)]
#[path = "coded_tests.rs"]
mod tests;
