//! **The mixture of experts over all eight ranks** ([`super`]): the router with its one choice, and
//! the experts with the shared one. A rank has an eighth of the router's outputs and an eighth of
//! each expert's inner numbers.
use crate::binaries::ranks::latent::{EXPERTS_SHARED_64_6, ROUTES_64_6};
use crate::binaries::width_2048::{EXPERTS_SUMMED_256_8, ROUTES_256_8};
use super::parts::experts::{folded_sums, routes};
use super::parts::shared_block::routed_and_shared;
use coral_kernel_contract_forms::kernel_contract;

/// The router's scores and the choice of each row's experts, made once and given to each rank.
/// `SCORES` is the word of the scores' format in the products: 0 is bf16, 1 is f32.
#[kernel_contract(
    { build: each ROUTES_256_8, K: 2048, N0: 32, EXPERTS: 256, TOP_K: 8, SCORES: 0, NORMALIZED: 1, RANKS: 8, on: MESH },
    { build: each ROUTES_64_6, K: 2048, N0: 8, EXPERTS: 64, TOP_K: 6, SCORES: 1, NORMALIZED: 0, RANKS: 8, on: MESH },
)]
pub fn all_routes<
    const K: usize,
    const N0: usize,
    const EXPERTS: usize,
    const TOP_K: usize,
    const SCORES: usize,
    const NORMALIZED: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: routes::Buffers<bf16, K, N0, EXPERTS, TOP_K, SCORES, NORMALIZED, RANKS, rows>,
) {
    built(build { K, N: N0, TOP_K });
    let l = launch(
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
            weights0: &mut io.weights0,
            weights1: &mut io.weights1,
            weights2: &mut io.weights2,
            weights3: &mut io.weights3,
            weights4: &mut io.weights4,
            weights5: &mut io.weights5,
            weights6: &mut io.weights6,
            weights7: &mut io.weights7,
            ids0: &mut io.ids0,
            ids1: &mut io.ids1,
            ids2: &mut io.ids2,
            ids3: &mut io.ids3,
            ids4: &mut io.ids4,
            ids5: &mut io.ids5,
            ids6: &mut io.ids6,
            ids7: &mut io.ids7,
        },
    );
    in_ranges![];
    routes(l, io);
}

/// A row's experts, the shared one behind its gate, and the sum of all, which each rank gets: the
/// row's weights and that gate are rank 0's, for all. The matrices are in the checkpoint's
/// order, with a rank's inner numbers: `gate_up [257, 128, 2048]`, `down [257, 2048, 64]`, the
/// shared expert last.
#[kernel_contract(
    { build: each EXPERTS_SUMMED_256_8, EXPERTS: 256, TOP_K: 8, HIDDEN: 2048, INNER: 64, TERMS: 2, RANKS: 8, on: MESH },
)]
pub fn all_experts<
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const TERMS: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: folded_sums::Buffers<bf16, EXPERTS, TOP_K, HIDDEN, INNER, TERMS, RANKS, rows>,
) {
    built(build {
        EXPERTS,
        TOP_K,
        HIDDEN,
        INNER,
    });
    let l = launch(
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
            ids0: &io.ids0,
            ids1: &io.ids1,
            ids2: &io.ids2,
            ids3: &io.ids3,
            ids4: &io.ids4,
            ids5: &io.ids5,
            ids6: &io.ids6,
            ids7: &io.ids7,
            weights0: &io.weights0,
            gate_up0: io.gate_up0,
            gate_up1: io.gate_up1,
            gate_up2: io.gate_up2,
            gate_up3: io.gate_up3,
            gate_up4: io.gate_up4,
            gate_up5: io.gate_up5,
            gate_up6: io.gate_up6,
            gate_up7: io.gate_up7,
            down0: io.down0,
            down1: io.down1,
            down2: io.down2,
            down3: io.down3,
            down4: io.down4,
            down5: io.down5,
            down6: io.down6,
            down7: io.down7,
            share0: &flat(io.share0, ROWS),
            share1: &flat(io.share1, ROWS),
            share2: &flat(io.share2, ROWS),
            share3: &flat(io.share3, ROWS),
            share4: &flat(io.share4, ROWS),
            share5: &flat(io.share5, ROWS),
            share6: &flat(io.share6, ROWS),
            share7: &flat(io.share7, ROWS),
            out0: &mut io.out0,
            out1: &mut io.out1,
            out2: &mut io.out2,
            out3: &mut io.out3,
            out4: &mut io.out4,
            out5: &mut io.out5,
            out6: &mut io.out6,
            out7: &mut io.out7,
        },
    );
    in_ranges![];
    folded_sums(l, io);
}

/// A row's experts and the shared block, which has no gate, and the sum of all, which each rank
/// gets. The weights are in the checkpoint's order, with a rank's inner numbers.
#[kernel_contract(
    { build: each EXPERTS_SHARED_64_6, EXPERTS: 64, TOP_K: 6, HIDDEN: 2048, INNER: 176, SHARED: 352, TERMS: 2, RANKS: 8, on: MESH },
)]
pub fn all_experts_shared<
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const SHARED: usize,
    const TERMS: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: routed_and_shared::Buffers<bf16, EXPERTS, TOP_K, HIDDEN, INNER, SHARED, TERMS, RANKS, rows>,
) {
    built(build {
        EXPERTS,
        TOP_K,
        HIDDEN,
        INNER,
        SHARED,
    });
    let l = launch(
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
            ids0: &io.ids0,
            ids1: &io.ids1,
            ids2: &io.ids2,
            ids3: &io.ids3,
            ids4: &io.ids4,
            ids5: &io.ids5,
            ids6: &io.ids6,
            ids7: &io.ids7,
            weights0: &io.weights0,
            weights1: &io.weights1,
            weights2: &io.weights2,
            weights3: &io.weights3,
            weights4: &io.weights4,
            weights5: &io.weights5,
            weights6: &io.weights6,
            weights7: &io.weights7,
            gate_up0: &flat(io.gate_up0, ROWS),
            gate_up1: &flat(io.gate_up1, ROWS),
            gate_up2: &flat(io.gate_up2, ROWS),
            gate_up3: &flat(io.gate_up3, ROWS),
            gate_up4: &flat(io.gate_up4, ROWS),
            gate_up5: &flat(io.gate_up5, ROWS),
            gate_up6: &flat(io.gate_up6, ROWS),
            gate_up7: &flat(io.gate_up7, ROWS),
            down0: &flat(io.down0, ROWS),
            down1: &flat(io.down1, ROWS),
            down2: &flat(io.down2, ROWS),
            down3: &flat(io.down3, ROWS),
            down4: &flat(io.down4, ROWS),
            down5: &flat(io.down5, ROWS),
            down6: &flat(io.down6, ROWS),
            down7: &flat(io.down7, ROWS),
            shared_gate0: &flat(io.shared_gate0, ROWS),
            shared_gate1: &flat(io.shared_gate1, ROWS),
            shared_gate2: &flat(io.shared_gate2, ROWS),
            shared_gate3: &flat(io.shared_gate3, ROWS),
            shared_gate4: &flat(io.shared_gate4, ROWS),
            shared_gate5: &flat(io.shared_gate5, ROWS),
            shared_gate6: &flat(io.shared_gate6, ROWS),
            shared_gate7: &flat(io.shared_gate7, ROWS),
            shared_up0: &flat(io.shared_up0, ROWS),
            shared_up1: &flat(io.shared_up1, ROWS),
            shared_up2: &flat(io.shared_up2, ROWS),
            shared_up3: &flat(io.shared_up3, ROWS),
            shared_up4: &flat(io.shared_up4, ROWS),
            shared_up5: &flat(io.shared_up5, ROWS),
            shared_up6: &flat(io.shared_up6, ROWS),
            shared_up7: &flat(io.shared_up7, ROWS),
            shared_down0: &flat(io.shared_down0, ROWS),
            shared_down1: &flat(io.shared_down1, ROWS),
            shared_down2: &flat(io.shared_down2, ROWS),
            shared_down3: &flat(io.shared_down3, ROWS),
            shared_down4: &flat(io.shared_down4, ROWS),
            shared_down5: &flat(io.shared_down5, ROWS),
            shared_down6: &flat(io.shared_down6, ROWS),
            shared_down7: &flat(io.shared_down7, ROWS),
            out0: &mut io.out0,
            out1: &mut io.out1,
            out2: &mut io.out2,
            out3: &mut io.out3,
            out4: &mut io.out4,
            out5: &mut io.out5,
            out6: &mut io.out6,
            out7: &mut io.out7,
        },
    );
    in_ranges![];
    routed_and_shared(l, io);
}
