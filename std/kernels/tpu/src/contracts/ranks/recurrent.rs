//! **A recurrent layer over all eight ranks** ([`super`]), between its products. A rank has the
//! value heads of its own key heads.
use crate::binaries::width_2048::HEAD_NORMS_4_128;
use super::parts::recurrent::gated_norms;
use coral_kernel_contract_forms::kernel_contract;

/// The norm of each value head behind the memory's read, and its gate `silu(z)`.
#[kernel_contract(
    { build: each HEAD_NORMS_4_128, HEADS: 4, HEAD: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
)]
pub fn all_head_norms<
    const HEADS: usize,
    const HEAD: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: gated_norms::Buffers<bf16, HEADS, HEAD, EPS_NUM, EPS_DEN, rows>,
) {
    built(build {
        HEADS,
        HEAD,
        EPS_NUM,
        EPS_DEN,
    });
    launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            w0: &flat(io.w0, ROWS),
            w1: &flat(io.w1, ROWS),
            w2: &flat(io.w2, ROWS),
            w3: &flat(io.w3, ROWS),
            w4: &flat(io.w4, ROWS),
            w5: &flat(io.w5, ROWS),
            w6: &flat(io.w6, ROWS),
            w7: &flat(io.w7, ROWS),
            gate0: &io.gate0,
            gate1: &io.gate1,
            gate2: &io.gate2,
            gate3: &io.gate3,
            gate4: &io.gate4,
            gate5: &io.gate5,
            gate6: &io.gate6,
            gate7: &io.gate7,
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    gated_norms(io);
    in_ranges![];
}
