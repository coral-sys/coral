//! The gates of Qwen3.6-35B-A3B on one H100. Every kernel here computes each launched row from that
//! row alone, and none reads an index word: a row past the live ones is computed from whatever
//! stands there, and nobody reads it.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::gate::{add_gated_sigmoid, gated_group_norm, gated_sigmoid};

/// vLLM's gate on the output of attention. `scale_ptr` is for an FP8 output; this build never reads
/// it.
#[kernel_contract(
    { binary: SIGMOID_GATE_MUL_BF16_H4096, WIDTH: 4096, on: UNSERVED },
)]
pub fn attention_gate<const WIDTH: usize, rows: Live<ROWS>, BLOCK: Of<binary>>(
    io: gated_sigmoid::Buffers<bf16, WIDTH, rows>,
) {
    built(binary { QUANT_FP8: 0 });
    launch(
        [ROWS, div_ceil(WIDTH, BLOCK)],
        binary {
            x_ptr: &io.x,
            gate_ptr: &io.gate,
            out_ptr: &mut io.y,
            scale_ptr: NULL,
            hidden: WIDTH,
            x_stride_t: WIDTH,
            gate_stride_t: WIDTH,
            out_stride_t: WIDTH,
        },
    );
    gated_sigmoid(io);
    in_ranges![];
}

/// This project's sum of the routed experts and the gated shared expert. The product that gives the
/// gate stores it as f32; the kernel rounds it to bf16 before the sigmoid, as vLLM does and as the
/// part allows (`moe_shared_gate_add.cu:32`). The sum goes to a buffer of its own: `out` is
/// `__restrict__`.
#[kernel_contract({ binary: MOE_SHARED_GATE_ADD_BF16_H2048, WIDTH: 2048, TERMS: 2, on: UNSERVED })]
pub fn shared_expert_add<const WIDTH: usize, const TERMS: usize, rows: Live<ROWS>>(
    io: add_gated_sigmoid::Buffers<bf16, f32, WIDTH, TERMS, rows>,
) {
    built(binary {
        CORAL_HIDDEN: WIDTH,
    });
    launch(
        [ROWS],
        binary {
            routed: &io.plain,
            shared: &io.x,
            logits: &io.gate,
            out: &mut io.y,
            rows: ROWS,
        },
    );
    add_gated_sigmoid(io);
    in_ranges![];
}

/// The end of a recurrent layer: vLLM's norm of each value head, times the gate `z`, the end of the
/// projected row `q | k | v | z`. The kernel wants its gate rows dense, so this project's copy cuts
/// them out first, 16 bytes at a time. A block norms `binary.ROWS_PER_BLOCK` heads. `roots` are the
/// inverse roots, which nobody reads.
#[kernel_contract(
    { cut: GDN_ROW_COMPACT_BF16_W4096_S12288, binary: FLA_GNORM_ROWS_BF16_V128_RPB1, V_HEADS: 32, V: 128, FUSED: 12_288, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(1, 1_000_000), on: UNSERVED },
)]
pub fn recurrent_norm<
    const V_HEADS: usize,
    const V: usize,
    const FUSED: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    tokens: Live<ROWS>,
    ROWS_PER_BLOCK: Of<binary>,
>(
    io: gated_group_norm::Buffers<bf16, V_HEADS, V, FUSED, EPS_NUM, EPS_DEN, tokens>,
    dense: Scratch![bf16; ROWS, V_HEADS * V],
    roots: Unread![f32; ROWS, V_HEADS],
) {
    built(cut {
        CORAL_W: V_HEADS * V,
        stride_src_row: FUSED,
    });
    built(binary {
        N: V,
        stride_x_row: V,
        stride_y_row: V,
        stride_z_row: V,
        IS_RMS_NORM: 1,
        HAS_BIAS: 0,
        HAS_Z: 1,
        NORM_BEFORE_GATE: 1,
        ACTIVATION: "\"silu\"",
    });
    let copied = launch(
        [ROWS],
        cut {
            src: &io.gate,
            dst: &mut dense,
            rows: ROWS,
        },
    );
    launch(
        [div_ceil(ROWS * V_HEADS, ROWS_PER_BLOCK)],
        binary {
            X: &io.x,
            Y: &mut io.y,
            W: &flat(io.w, ROWS),
            Z: &dense,
            Rstd: &mut roots,
            M: ROWS * V_HEADS,
            eps: bits(EPS_BITS),
        },
    )
    .after(copied);
    gated_group_norm(io);
    in_ranges![];
}

/// [`recurrent_norm`] in one launch: vLLM's norm of each value head, times the gate `z`, the end of
/// the projected row `q | k | v | z`, which the kernel reads where it stands, `FUSED` values from
/// row to row. A block norms one head of `binary.ROWS_PER_BLOCK` rows and leaves out those past `M`
/// (`fused_gdn_gated_norm.py:37`), so each build is right at every size.
/// `std/kernels/h100/src/places.rs` says which one a step takes. `scale_ptr` is for an FP8 output
/// with one scale; this build never reads it.
#[kernel_contract(
    { binary: GDN_GATED_NORM_V034_BF16_HV32_V128_Z12288_RPB1, V_HEADS: 32, V: 128, FUSED: 12_288, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(1, 1_000_000), on: UNSERVED },
    { binary: GDN_GATED_NORM_V034_BF16_HV32_V128_Z12288_RPB2, V_HEADS: 32, V: 128, FUSED: 12_288, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(1, 1_000_000), on: UNSERVED },
    { binary: GDN_GATED_NORM_V034_BF16_HV32_V128_Z12288_RPB4, V_HEADS: 32, V: 128, FUSED: 12_288, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(1, 1_000_000), on: UNSERVED },
)]
pub fn gated_norm<
    const V_HEADS: usize,
    const V: usize,
    const FUSED: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    rows: Live<ROWS>,
    ROWS_PER_BLOCK: Of<binary>,
>(
    io: gated_group_norm::Buffers<bf16, V_HEADS, V, FUSED, EPS_NUM, EPS_DEN, rows>,
) {
    built(binary {
        N: V,
        BLOCK_N: V,
        stride_x_tok: V_HEADS * V,
        stride_z_tok: FUSED,
        stride_out_tok: V_HEADS * V,
        NORM_BEFORE_GATE: 1,
        ACTIVATION: "\"silu\"",
        QUANT_FP8: 0,
    });
    launch(
        [div_ceil(ROWS, ROWS_PER_BLOCK), V_HEADS],
        binary {
            x_ptr: &io.x,
            z_ptr: &io.gate,
            w_ptr: &flat(io.w, ROWS),
            out_ptr: &mut io.y,
            scale_ptr: NULL,
            M: ROWS,
            eps: bits(EPS_BITS),
        },
    );
    gated_group_norm(io);
    in_ranges![];
}
