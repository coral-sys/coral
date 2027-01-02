//! Qwen3.6's recurrent layers in a step over draft tokens: each request runs its last emitted token
//! and up to eight draft tokens, and keeps its state after every token, since any of them may be
//! the last that counts. A request has up to ten rows of the store: a fresh one for each of its
//! rows, and the one that it starts from, which stays as it is. **That vLLM's kernel leaves that
//! row alone was seen on a card in 16 cases**, by a program beside the tester.
//!
//! A store has 241 rows ([`STATES_241`]): row 0, which belongs to nobody, one for each of 32
//! requests that are let in, 128 for a step over draft tokens of all of them, and 80 for the states
//! behind prompts. A request gives back all but the one that counts. A prompt before the draft
//! tokens lies in the same store.
use crate::binaries::code::*;
use crate::pools::STATES_241;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::recurrent::{conv_drafts, gated_delta_drafts, rows_of_drafts};

/// vLLM's causal convolution for a step over draft tokens, over 4 inputs a channel. Its kernel
/// keeps the states after the tokens in one row of the store, where they overlap. Here it runs on a
/// window of its own, and this project's copy goes first: it lays each token's state apart, which
/// it knows before the convolution, as a state is inputs alone, and it brings the old state into
/// the window. `conv_state_index` and `front` are the numbers by which vLLM's kernel finds a
/// request's part of the window, `r + 1`, and the input at which its state begins there.
#[kernel_contract({ lay: CONV_GUESS_STATES_BF16_CD8192_W4_T9_X12288, binary: GDN_CONV_UPD_V034_BF16_CD8192_W4_S11_T9_X12288, DIM: 8192, TAPS: 3, ROW: 12_288, STORE: STATES_241, LAST: 8, STEP: 9, NP2: 16, on: UNSERVED })]
pub fn conv_drafts_step<
    const DIM: usize,
    const TAPS: usize,
    const ROW: usize,
    const STORE: usize,
    const LAST: usize,
    const STEP: usize,
    const NP2: usize,
    BLOCK_N: Of<binary>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
>(
    io: conv_drafts::Buffers<bf16, DIM, TAPS, ROW, STORE, LAST, STEP, tokens, requests>,
    window: Scratch![bf16; REQS + 1, (TAPS + STEP - 1) * DIM],
    conv_state_index: Scratch![i32; REQS, STEP],
    front: Scratch![i32; REQS],
) {
    built(lay {
        CORAL_DIM: DIM,
        CORAL_TAPS: TAPS,
        CORAL_STEP: STEP,
        CORAL_ROW: ROW,
    });
    built(binary {
        dim: DIM,
        KERNEL_WIDTH: TAPS + 1,
        seqlen: STEP,
        state_len: TAPS + STEP - 1,
        NP2_STATELEN: NP2,
        null_block_id: 0,
        stride_conv_state_seq: DIM * (TAPS + STEP - 1),
        stride_conv_state_tok: DIM,
        stride_state_indices: STEP,
        stride_w_dim: TAPS + 1,
        stride_x_seq: 0,
        stride_o_seq: 0,
        HAS_BIAS: 0,
        HAS_NULL_BLOCK: 1,
        IS_SPEC_DECODING: 1,
        IS_VARLEN: 1,
        SILU_ACTIVATION: 1,
        launch_pdl: 1,
    });
    let laid = launch(
        [REQS, STEP + 1, TAPS],
        lay {
            pool: io.state,
            from: &io.from,
            to: &io.to,
            starts: &io.starts,
            x: &io.x,
            window: both(window),
            seat: both(conv_state_index),
            front: both(front),
            n: REQS,
        },
    );
    let step = launch(
        [REQS, div_ceil(DIM, BLOCK_N)],
        binary {
            x_ptr: &io.x,
            w_ptr: reads(io.w, flat(io.w, ROWS)),
            conv_state_ptr: both(window),
            conv_state_indices_ptr: &conv_state_index,
            num_accepted_tokens_ptr: &front,
            query_start_loc_ptr: &io.starts,
            o_ptr: &mut io.out,
            batch: REQS,
            num_cache_lines: REQS + 1,
            stride_x_token: ROW,
            stride_o_token: ROW,
        },
    )
    .after(laid);
    // `conv_guess_states.hip` stores through these three (lines 40, 41 and 61) and loads through
    // none of them.
    changes_nothing![at laid: all_of(window), all_of(conv_state_index), all_of(front)];
    in_ranges![];
    conv_drafts(laid, step, io);
}

/// vLLM's fused gated delta rule for a step over draft tokens: in one launch the queries' and keys'
/// norms, the rates, the rule token after token from the old state, the state after each token into
/// its own row of the store, and the layer's norm and gate behind it. It takes a request's rows of
/// the store from one table, the new ones and then the old one, which it finds at place
/// `asked[r] - 1`. This project's small launch before it writes that table, `places`, out of `from`
/// and `to`, the count, and the heads' log rates as f32, exactly, from the checkpoint's bf16.
/// **That `places` then holds the words of `from` and `to` is an exit fact of that launch**, which
/// the tester asks after it and nobody proves: the contract names the rows by the two tables, and a
/// plan's check judges those. `SCALE_BITS` are the bits of the f32 `1 / sqrt(K)`, `EPS_BITS` those
/// of the norm's epsilon; that of the queries and keys stands in the source, and is the same
/// number. `BF16_BIAS` is the source's number for a bias in bf16.
///
/// A block takes a head of a request, or a cluster of `SPLIT` blocks does, each a part of its V
/// rows. vLLM takes the most parts that twice the GPU's cores hold: 4 for up to two requests, 2 for
/// up to four, and one for more.
#[kernel_contract(
    { tables: GDN_GUESS_TABLES_H32_T9, binary: GDN_MTP_POST_CONV_F32_VH2_SILU_SPLIT1, HEADS: 16, V_HEADS: 32, K: 128, V: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, ROW: 12_288, FUSED: 64, STORE: STATES_241, LAST: 8, STEP: 9, SPLIT: 1, PLACES: 10, BF16_BIAS: 1, SCALE_BITS: 0x3DB5_04F3, EPS_BITS: bits_of(1, 1_000_000), on: UNSERVED },
    { tables: GDN_GUESS_TABLES_H32_T9, binary: GDN_MTP_POST_CONV_F32_VH2_SILU_SPLIT4, HEADS: 16, V_HEADS: 32, K: 128, V: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, ROW: 12_288, FUSED: 64, STORE: STATES_241, LAST: 8, STEP: 9, SPLIT: 4, PLACES: 10, BF16_BIAS: 1, SCALE_BITS: 0x3DB5_04F3, EPS_BITS: bits_of(1, 1_000_000), on: UNSERVED },
    { tables: GDN_GUESS_TABLES_H32_T9, binary: GDN_MTP_POST_CONV_F32_VH2_SILU_SPLIT2, HEADS: 16, V_HEADS: 32, K: 128, V: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, ROW: 12_288, FUSED: 64, STORE: STATES_241, LAST: 8, STEP: 9, SPLIT: 2, PLACES: 10, BF16_BIAS: 1, SCALE_BITS: 0x3DB5_04F3, EPS_BITS: bits_of(1, 1_000_000), on: UNSERVED },
)]
pub fn gated_delta_drafts_step<
    const HEADS: usize,
    const V_HEADS: usize,
    const K: usize,
    const V: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const ROW: usize,
    const FUSED: usize,
    const STORE: usize,
    const LAST: usize,
    const STEP: usize,
    const SPLIT: usize,
    const PLACES: usize,
    const BF16_BIAS: usize,
    const SCALE_BITS: u32,
    const EPS_BITS: u32,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
>(
    io: gated_delta_drafts::Buffers<
        bf16,
        bf16,
        HEADS,
        V_HEADS,
        K,
        V,
        EPS_NUM,
        EPS_DEN,
        EPS_NUM,
        EPS_DEN,
        ROW,
        FUSED,
        ROW,
        STORE,
        LAST,
        STEP,
        tokens,
        requests,
    >,
    wide: Scratch![f32; V_HEADS],
    places: Scratch![i32; REQS * PLACES],
    asked: Scratch![i32; REQS],
) {
    built(tables {
        CORAL_HEADS: V_HEADS,
        CORAL_STEP: STEP,
    });
    let ready = launch(
        [1],
        tables {
            a_log: reads(io.a_log, flat(io.a_log, ROWS)),
            from: &io.from,
            to: &io.to,
            wide: both(wide),
            places: both(places),
            asked: both(asked),
            n: REQS,
        },
    );
    let step = launch(
        [REQS, V_HEADS, SPLIT],
        binary {
            mixed_qkv: &io.qkv,
            a: &io.alpha,
            b: &io.beta,
            a_log: &wide,
            dt_bias: reads(io.dt_bias, flat(io.dt_bias, ROWS)),
            state_indices: &places,
            cu_seqlens: &io.starts,
            num_accepted_tokens: &asked,
            state: io.state,
            output_gate: &io.gate,
            norm_weight: reads(io.w, flat(io.w, ROWS)),
            out: &mut io.out,
            H: HEADS,
            HV: V_HEADS,
            state_indices_width: PLACES,
            dt_bias_type: BF16_BIAS,
            norm_weight_is_bf16: true,
            scale: bits(SCALE_BITS),
            norm_eps: bits(EPS_BITS),
            strides: fields {
                mixed_row: ROW,
                a_row: FUSED,
                b_row: FUSED,
                gate_row: ROW,
                state_slot: V_HEADS * V * K,
            },
        },
    )
    .after(ready)
    .rows_by(places, io.from, io.to);
    // `gdn_guess_tables.hip` stores through these (lines 23, 27, 29 and 30) and loads through none
    // of them. The facts below are of the words that it stored.
    changes_nothing![at ready: all_of(wide)];
    written_inside![at ready: all_of(places), all_of(asked)];
    // It finds these words in a list: no slot has them.
    reads![at step: all_rows(io.from), all_rows(io.to)];
    checks![PLACES == STEP + 1,];
    requires![
        at ready:
        rows_of_drafts::<STORE, LAST, STEP, tokens, requests>(io.from, io.to, io.starts),
    ];
    ensures![
        at ready:
        forall |r < REQS, j < STEP| places[r * PLACES + j] == io.to[r * STEP + j],
        forall |r < REQS| places[r * PLACES + STEP] == io.from[r],
        forall |r < REQS| asked[r] == PLACES,
    ];
    in_ranges![];
    gated_delta_drafts(ready, step, io);
}
