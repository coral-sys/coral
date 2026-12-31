//! The step of Qwen3.6's recurrent layers, one row a request: the short convolution and the gated
//! delta step. A request's old state stands in row `from[r]` of the store, and the step leaves the
//! new one in row `to[r]`. `state_unit_init` runs first and brings the old state to the written
//! row: zeros for a request without one, whatever stood there; a copy, which leaves row `from[r]`
//! as it is; and nothing where the two are one row, a request that works in place. The step's
//! kernel then works on the written row.
//!
//! A store has 113 rows: row 0, which belongs to nobody, and 112 more, one for each request that
//! was let in, the others for states after prompts. For one recurrent layer that is 226 MiB of the
//! gated delta step's states and 5 MiB of the convolution's. The last row of each list below is for
//! the server with speculative decoding. Its store has 241 rows, since a step there writes states
//! beside the old ones ([`super::recurrent_drafts`]).
use crate::binaries::code::*;
use crate::pools::{STATES_113, STATES_241};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::recurrent::{gated_delta, shift_conv};

/// vLLM's one-step causal convolution, in the layout it has for drafts: the state row holds 3 rows
/// of `DIM` channels, the oldest input first. The kernel reads and writes one row. Input and result
/// stand in rows of the fused projection, `ROW` elements apart. Both kernels skip row 0.
#[kernel_contract(
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_UPD_V034_BF16_CD8192_W4_S3_T1_X12288, DIM: 8192, TAPS: 3, ROW: 12_288, STORE: STATES_113, SPLIT: 12, on: UNSERVED },
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_UPD_V034_BF16_CD8192_W4_S3_T1_X12288, DIM: 8192, TAPS: 3, ROW: 12_288, STORE: STATES_241, SPLIT: 12, on: UNSERVED },
)]
pub fn conv_step<
    const DIM: usize,
    const TAPS: usize,
    const ROW: usize,
    const STORE: usize,
    const SPLIT: usize,
    BLOCK_N: Of<binary>,
    requests: Live<REQS>,
>(
    io: shift_conv::Buffers<bf16, DIM, TAPS, ROW, STORE, requests>,
) {
    built(init {
        CORAL_UNIT: DIM * TAPS * size(bf16) / size(f32),
        CORAL_SPLIT: SPLIT,
    });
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
    let ready = launch(
        [REQS, SPLIT],
        init {
            pool: io.state,
            write: &io.to,
            read: &io.from,
            has_state: &io.has,
            n: REQS,
        },
    );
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
    )
    .after(ready);
    in_ranges![];
    shift_conv(ready, step, io);
}

/// vLLM's packed decode step of the gated delta rule, one row a request, in place on the written
/// row, after `state_unit_init`, as above. A request past the live ones names row 0: its state
/// stays, and its output row is zeros. `SCALE_BITS` are the bits of the f32 `1 / sqrt(K)`.
#[kernel_contract(
    { init: STATE_UNIT_INIT_U524288_S32, binary: GDN_PACKED_V034_BF16_H16_HV32_K128_X12288, HEADS: 16, V_HEADS: 32, K: 128, V: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, ROW: 12_288, FUSED: 64, STORE: STATES_113, SPLIT: 32, SCALE_BITS: 0x3DB5_04F3, on: UNSERVED },
    { init: STATE_UNIT_INIT_U524288_S32, binary: GDN_PACKED_V034_BF16_H16_HV32_K128_X12288, HEADS: 16, V_HEADS: 32, K: 128, V: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, ROW: 12_288, FUSED: 64, STORE: STATES_241, SPLIT: 32, SCALE_BITS: 0x3DB5_04F3, on: UNSERVED },
)]
pub fn gated_delta_step<
    const HEADS: usize,
    const V_HEADS: usize,
    const K: usize,
    const V: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const ROW: usize,
    const FUSED: usize,
    const STORE: usize,
    const SPLIT: usize,
    const SCALE_BITS: u32,
    BV: Of<binary>,
    requests: Live<REQS>,
>(
    io: gated_delta::Buffers<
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
    built(init {
        CORAL_UNIT: V_HEADS * V * K,
        CORAL_SPLIT: SPLIT,
    });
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
    let ready = launch(
        [REQS, SPLIT],
        init {
            pool: io.state,
            write: &io.to,
            read: &io.from,
            has_state: &io.has,
            n: REQS,
        },
    );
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
    )
    .after(ready);
    in_ranges![];
    gated_delta(ready, step, io);
}
