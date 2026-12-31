//! The word step of Qwen3.6's recurrent layers for running requests alone: each has a state and
//! leaves the new one where the old one stood. vLLM's two kernels work on one row of the store, so
//! here they run by themselves. [`super::recurrent_step`] is the same step for any request, with a
//! launch before each kernel that brings the state to the written row. A record with a request that
//! has no state, or that starts from a kept one, does not fulfil the facts: a plan that takes
//! prompts has it.
use crate::binaries::code::*;
use crate::pools::STATES_113;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::recurrent::{gated_delta_in_place, shift_conv_in_place};

/// The convolution's step for running requests alone, each of which has a state and works in place
/// ([`rows_in_place`](coral_kernel_contract_parts::recurrent::rows_in_place)): vLLM's kernel by
/// itself, as vLLM launches it. `state_unit_init` would do nothing in such a step.
#[kernel_contract(
    { binary: GDN_CONV_UPD_V034_BF16_CD8192_W4_S3_T1_X12288, DIM: 8192, TAPS: 3, ROW: 12_288, STORE: STATES_113, on: UNSERVED },
)]
pub fn conv_step_in_place<
    const DIM: usize,
    const TAPS: usize,
    const ROW: usize,
    const STORE: usize,
    BLOCK_N: Of<binary>,
    requests: Live<REQS>,
>(
    io: shift_conv_in_place::Buffers<bf16, DIM, TAPS, ROW, STORE, requests>,
) {
    built(binary {
        dim: DIM,
        KERNEL_WIDTH: TAPS + 1,
        seqlen: 1,
        state_len: TAPS,
        null_block_id: 0,
        stride_conv_state_seq: DIM * TAPS,
        stride_conv_state_dim: 1,
        stride_conv_state_tok: DIM,
        stride_state_indices: 1,
        stride_w_dim: TAPS + 1,
        stride_x_seq: ROW,
        stride_o_seq: ROW,
        HAS_BIAS: 0,
        HAS_NULL_BLOCK: 1,
        IS_SPEC_DECODING: 0,
        IS_VARLEN: 0,
        SILU_ACTIVATION: 1,
        launch_pdl: 1,
    });
    let step = launch(
        [REQS, div_ceil(DIM, BLOCK_N)],
        binary {
            x_ptr: &io.x,
            w_ptr: reads(io.w, flat(io.w, REQS)),
            conv_state_ptr: io.state,
            conv_state_indices_ptr: &io.to,
            o_ptr: &mut io.out,
            batch: REQS,
            num_cache_lines: STORE,
            stride_x_token: DIM,
            stride_o_token: DIM,
        },
    );
    in_ranges![];
    shift_conv_in_place(step, io);
}

/// The gated delta rule's step for running requests alone, as [`conv_step_in_place`]: vLLM's kernel
/// by itself. A request past the live ones names row 0: its state stays, and its output row is
/// zeros.
#[kernel_contract(
    { binary: GDN_PACKED_V034_BF16_H16_HV32_K128_X12288, HEADS: 16, V_HEADS: 32, K: 128, V: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, ROW: 12_288, FUSED: 64, STORE: STATES_113, SCALE_BITS: 0x3DB5_04F3, on: UNSERVED },
)]
pub fn gated_delta_step_in_place<
    const HEADS: usize,
    const V_HEADS: usize,
    const K: usize,
    const V: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const ROW: usize,
    const FUSED: usize,
    const STORE: usize,
    const SCALE_BITS: u32,
    BV: Of<binary>,
    requests: Live<REQS>,
>(
    io: gated_delta_in_place::Buffers<
        bf16,
        bf16,
        HEADS,
        V_HEADS,
        K,
        V,
        EPS_NUM,
        EPS_DEN,
        ROW,
        FUSED,
        STORE,
        requests,
    >,
) {
    built(binary {
        H: HEADS,
        HV: V_HEADS,
        K,
        V,
        BK: K,
        stride_a_tok: FUSED,
        stride_b_tok: FUSED,
        stride_mixed_qkv_tok: ROW,
        stride_init_state_token: V_HEADS * V * K,
        stride_final_state_token: V_HEADS * V * K,
        SPLIT_BATCH_HEAD_GRID: 0,
        USE_QK_L2NORM_IN_KERNEL: 1,
        SOFTPLUS_THRESHOLD: "20.0",
    });
    let step = launch(
        [div_ceil(V, BV), REQS * V_HEADS],
        binary {
            mixed_qkv: &io.qkv,
            a: &io.alpha,
            b: &io.beta,
            A_log: reads(io.a_log, flat(io.a_log, REQS)),
            dt_bias: reads(io.dt_bias, flat(io.dt_bias, REQS)),
            o: &mut io.out,
            h0: io.state,
            ht: io.state,
            ssm_state_indices: &io.to,
            scale: bits(SCALE_BITS),
        },
    );
    in_ranges![];
    gated_delta_in_place(step, io);
}
