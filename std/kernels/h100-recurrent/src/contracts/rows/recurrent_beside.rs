//! Qwen3.6's recurrent layers in a step that takes prompts beside requests with a told word and up
//! to eight draft tokens. A request with at most nine tokens and a state before them is **short**
//! and keeps its state after each token; any other is a **piece** of a prompt and keeps the last
//! one ([`rows_beside_runs`]). vLLM's kernel for a step over draft tokens takes the short ones, the
//! prompts' kernels take the pieces. **Every launch runs over all requests, and lists that the host
//! makes of the step's own tables say which of them it leaves out.** What a list holds is an entry
//! fact: a record whose list says something else is refused. No program of our own makes one.
//!
//! The short requests stand first. A short one behind a piece would lie between two runs of the
//! prompts' rule, which reads a run up to where the next begins.
use crate::binaries::code::*;
use crate::pools::STATES_241;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::recurrent::{
    conv_beside_runs, gated_delta_beside_runs, rows_beside_runs,
};

/// vLLM's causal convolution over all tokens, as a prompt's step has it
/// ([`super::recurrent_runs::conv_runs_step`]), and then this project's copy, which lays the state
/// after each token of a short request apart: a state is inputs alone, so it is known without the
/// convolution.
///
/// `last_units` holds the unit of each request's last state, `word_to` the units of the short
/// requests alone, 0 for any other. The convolution leaves the last state of a short request too,
/// and the copy writes the same bytes there.
#[kernel_contract(
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_FWD_V034_BF16_CD8192_W4_S3_HS32, lay: CONV_GUESS_STATES_BF16_CD8192_W4_T9_X12288, DIM: 8192, TAPS: 3, C_STEP: 1, TAP_STEP: 8192, ROW: 12_288, STORE: STATES_241, SPLIT: 12, BLOCKS: 288, LAST: 8, STEP: 9, on: UNSERVED },
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_FWD_V034_BF16_CD8192_W4_S3_HS32, lay: CONV_GUESS_STATES_BF16_CD8192_W4_T9_X12288, DIM: 8192, TAPS: 3, C_STEP: 1, TAP_STEP: 8192, ROW: 12_288, STORE: STATES_241, SPLIT: 12, BLOCKS: 544, LAST: 8, STEP: 9, on: UNSERVED },
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_FWD_V034_BF16_CD8192_W4_S3_HS32, lay: CONV_GUESS_STATES_BF16_CD8192_W4_T9_X12288, DIM: 8192, TAPS: 3, C_STEP: 1, TAP_STEP: 8192, ROW: 12_288, STORE: STATES_241, SPLIT: 12, BLOCKS: 800, LAST: 8, STEP: 9, on: UNSERVED },
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_FWD_V034_BF16_CD8192_W4_S3_HS32, lay: CONV_GUESS_STATES_BF16_CD8192_W4_T9_X12288, DIM: 8192, TAPS: 3, C_STEP: 1, TAP_STEP: 8192, ROW: 12_288, STORE: STATES_241, SPLIT: 12, BLOCKS: 1056, LAST: 8, STEP: 9, on: UNSERVED },
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_FWD_V034_BF16_CD8192_W4_S3_HS32, lay: CONV_GUESS_STATES_BF16_CD8192_W4_T9_X12288, DIM: 8192, TAPS: 3, C_STEP: 1, TAP_STEP: 8192, ROW: 12_288, STORE: STATES_241, SPLIT: 12, BLOCKS: 1568, LAST: 8, STEP: 9, on: UNSERVED },
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_FWD_V034_BF16_CD8192_W4_S3_HS32, lay: CONV_GUESS_STATES_BF16_CD8192_W4_T9_X12288, DIM: 8192, TAPS: 3, C_STEP: 1, TAP_STEP: 8192, ROW: 12_288, STORE: STATES_241, SPLIT: 12, BLOCKS: 2080, LAST: 8, STEP: 9, on: UNSERVED },
)]
pub fn conv_words_and_runs<
    const DIM: usize,
    const TAPS: usize,
    const C_STEP: usize,
    const TAP_STEP: usize,
    const ROW: usize,
    const STORE: usize,
    const SPLIT: usize,
    const BLOCKS: usize,
    const LAST: usize,
    const STEP: usize,
    BLOCK_M: Of<binary>,
    BLOCK_N: Of<binary>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
>(
    io: conv_beside_runs::Buffers<bf16, DIM, TAPS, ROW, STORE, LAST, STEP, tokens, requests>,
    batch: In![i32; BLOCKS],
    chunk: In![i32; BLOCKS],
    blocks_from: Facts![i32; REQS + 1],
    window: Unread![bf16; REQS + 1, (TAPS + STEP - 1) * DIM],
    conv_state_index: Unread![i32; REQS, STEP],
    front: Unread![i32; REQS],
    last_units: In![i32; REQS],
    word_to: In![i32; REQS * STEP],
) {
    built(init {
        CORAL_UNIT: DIM * TAPS * size(bf16) / size(f32),
        CORAL_SPLIT: SPLIT,
    });
    built(binary {
        dim: DIM,
        KERNEL_WIDTH: TAPS + 1,
        null_block_id: 0,
        HAS_BIAS: 0,
        HAS_NULL_BLOCK: 1,
        SILU_ACTIVATION: 1,
        launch_pdl: 1,
        pad_slot_id: "-1",
        stride_istate_seq: DIM * TAPS,
        stride_istate_dim: C_STEP,
        stride_istate_token: TAP_STEP,
        NP2_STATELEN: TAPS + 1,
        stride_w_dim: TAPS + 1,
    });
    built(lay {
        CORAL_DIM: DIM,
        CORAL_TAPS: TAPS,
        CORAL_STEP: STEP,
        CORAL_ROW: ROW,
    });
    let ready = launch(
        [REQS, SPLIT],
        init {
            pool: io.state,
            write: &last_units,
            read: &io.from,
            has_state: &io.has,
            n: REQS,
        },
    )
    .rows_by(last_units, io.to, io.starts);
    // It finds these words in a list: no slot has them.
    reads![at ready: all_rows(io.starts), all_rows(io.to)];
    let convolved = launch(
        [BLOCKS, div_ceil(DIM, BLOCK_N)],
        binary {
            x_ptr: &io.x,
            w_ptr: reads(io.w, flat(io.w, ROWS)),
            initial_states_ptr: io.state,
            cache_indices_ptr: &last_units,
            // Never 0 for a live request: row 0 is nobody's.
            has_initial_states_ptr: last_units,
            query_start_loc_ptr: &io.starts,
            batch_ptr: &batch,
            token_chunk_offset_ptr: &chunk,
            o_ptr: &mut io.out,
            num_cache_lines: STORE,
            stride_x_token: ROW,
            stride_o_token: ROW,
        },
    )
    .after(ready)
    .rows_by(last_units, io.to, io.has);
    // It finds these words in a list: no slot has them.
    reads![at convolved: all_rows(io.has), all_rows(io.to)];
    let laid = launch(
        [REQS, STEP + 1, TAPS],
        lay {
            pool: io.state,
            from: &io.from,
            to: &word_to,
            starts: &io.starts,
            x: &io.x,
            window: &mut window,
            seat: &mut conv_state_index,
            front: &mut front,
            n: REQS,
        },
    )
    .after(convolved)
    .rows_by(word_to, io.to, io.has);
    // It finds these words in a list: no slot has them.
    reads![at laid: all_rows(io.has), all_rows(io.to)];
    requires![
        at [ready, convolved, laid]:
        blocks_from[0] == 0,
        blocks_from[REQS] <= BLOCKS,
        forall |r < REQS| io.starts[r + 1] - io.starts[r] <= BLOCK_M * blocks_from[r + 1] - BLOCK_M * blocks_from[r]
            && BLOCK_M * blocks_from[r + 1] - BLOCK_M * blocks_from[r] < io.starts[r + 1] - io.starts[r] + BLOCK_M,
    ];
    requires![
        at ready:
        // What the contract rests on is asked at its first launch, and `init` is not given the
        // runs' starts.
        rows_beside_runs::<STORE, LAST, STEP, tokens, requests>(io.from, io.to, io.has, io.starts),
        // The unit of the last state: a piece's at the last place, a short request's at the place
        // of its last token.
        forall |r < requests| io.starts[r] + LAST * io.has[r] + 1 <= io.starts[r + 1]
            ==> last_units[r] == io.to[r * STEP + LAST],
        forall |r < requests, j < LAST| io.starts[r + 1] == io.starts[r] + j + 1 && 1 <= io.has[r]
            ==> last_units[r] == io.to[r * STEP + j],
        forall |r < REQS - requests| 0 <= last_units[r + requests] && last_units[r + requests] <= 0,
        // The units of the short requests, and none for any other.
        forall |r < requests, j < STEP| io.starts[r + 1] <= io.starts[r] + STEP * io.has[r]
            ==> word_to[r * STEP + j] == io.to[r * STEP + j],
        forall |r < requests, j < STEP| io.starts[r] + STEP * io.has[r] + 1 <= io.starts[r + 1]
            ==> word_to[r * STEP + j] == 0,
        forall |x < REQS * STEP - requests * STEP| 0 <= word_to[x + requests * STEP] && word_to[x + requests * STEP] <= 0,
        // The ranges of whole lists.
        forall |r < REQS| 0 <= last_units[r] && last_units[r] < STORE,
        forall |x < REQS * STEP| 0 <= word_to[x] && word_to[x] < STORE,
    ];
    requires![
        at convolved:
        forall |b < BLOCKS| -1 <= batch[b] && -1 <= chunk[b],
        // The run first and the place last: the check then walks the places of one run and no
        // others.
        forall |r < REQS, b < BLOCKS| blocks_from[r] <= b && b < blocks_from[r + 1]
            ==> batch[b] == r && chunk[b] == b - blocks_from[r],
        forall |b < BLOCKS| blocks_from[REQS] <= b ==> batch[b] <= -1,
    ];
    in_ranges![];
    conv_beside_runs(ready, convolved, laid, io);
}

/// FlashInfer's rule for the pieces and vLLM's norm and gate behind it, over all tokens
/// ([`super::recurrent_runs::gated_delta_prompt`], `rows::gate::gated_norm`); then vLLM's fused
/// kernel for the short requests ([`super::recurrent_drafts::gated_delta_drafts_step`]), which has
/// rule, norm and gate in one launch and writes their rows of `out` over what the norm made of rows
/// that the rule had left out.
///
/// `raw` holds what the tokens of the pieces read, before the norm. It is scratch of the part: no
/// plan reads it. Of a piece only the last state is stored, so a judge of the norm's rows takes
/// what the norm was given from `raw`, in the same run; without it nobody could tell the error of
/// the norm from that of the rule.
///
/// `run_units` holds the unit of a piece's last state and 0 for any other request, and in
/// `run_starts` a piece has its tokens and any other none. In `word_starts` it is the other way
/// round, and `word_places` has a short request's new units and then the one that it starts from,
/// all 0 for any other. `made` is that table as `gdn_guess_tables` lays it for every request:
/// nobody reads it here, that launch is there for the heads' log rates as f32 and for the count.
#[kernel_contract(
    {
        init: STATE_UNIT_INIT_U524288_S32,
        tables: GDN_GUESS_TABLES_H32_T9,
        split: GDN_POST_CONV_GEXP_BF16_H16_HV32_K128,
        rule: FI_GDN_PREFILL_ROWS_BF16,
        norm: GDN_GATED_NORM_V034_BF16_HV32_V128_Z12288_RPB1,
        word: GDN_MTP_POST_CONV_F32_VH2_SILU_SPLIT1,
        HEADS: 16, V_HEADS: 32, K: 128, V: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, ROW: 12_288, FUSED: 64, STORE: STATES_241, MAPPED: true, LAST: 8, STEP: 9, PLACES: 10,
        SPLIT: 32, PROCESSORS: 1024, MAP: 32, LOADS: 2, SHARED: 185_728, PROCESSOR_SHARED: 262_144, SPARE: 1, MOST_ROWS: 8192, BF16_BIAS: 1, SCALE_BITS: 0x3DB5_04F3,
        EPS_BITS: bits_of(1, 1_000_000), on: UNSERVED
    },
    {
        init: STATE_UNIT_INIT_U524288_S32,
        tables: GDN_GUESS_TABLES_H32_T9,
        split: GDN_POST_CONV_GEXP_BF16_H16_HV32_K128,
        rule: FI_GDN_PREFILL_ROWS_BF16,
        norm: GDN_GATED_NORM_V034_BF16_HV32_V128_Z12288_RPB2,
        word: GDN_MTP_POST_CONV_F32_VH2_SILU_SPLIT1,
        HEADS: 16, V_HEADS: 32, K: 128, V: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, ROW: 12_288, FUSED: 64, STORE: STATES_241, MAPPED: true, LAST: 8, STEP: 9, PLACES: 10,
        SPLIT: 32, PROCESSORS: 1024, MAP: 32, LOADS: 2, SHARED: 185_728, PROCESSOR_SHARED: 262_144, SPARE: 1, MOST_ROWS: 8192, BF16_BIAS: 1, SCALE_BITS: 0x3DB5_04F3,
        EPS_BITS: bits_of(1, 1_000_000), on: UNSERVED
    },
    {
        init: STATE_UNIT_INIT_U524288_S32,
        tables: GDN_GUESS_TABLES_H32_T9,
        split: GDN_POST_CONV_GEXP_BF16_H16_HV32_K128,
        rule: FI_GDN_PREFILL_ROWS_BF16,
        norm: GDN_GATED_NORM_V034_BF16_HV32_V128_Z12288_RPB4,
        word: GDN_MTP_POST_CONV_F32_VH2_SILU_SPLIT1,
        HEADS: 16, V_HEADS: 32, K: 128, V: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, ROW: 12_288, FUSED: 64, STORE: STATES_241, MAPPED: true, LAST: 8, STEP: 9, PLACES: 10,
        SPLIT: 32, PROCESSORS: 1024, MAP: 32, LOADS: 2, SHARED: 185_728, PROCESSOR_SHARED: 262_144, SPARE: 1, MOST_ROWS: 16_384, BF16_BIAS: 1, SCALE_BITS: 0x3DB5_04F3,
        EPS_BITS: bits_of(1, 1_000_000), on: UNSERVED
    },
)]
pub fn gated_delta_drafts_and_runs<
    const HEADS: usize,
    const V_HEADS: usize,
    const K: usize,
    const V: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const ROW: usize,
    const FUSED: usize,
    const STORE: usize,
    const MAPPED: bool,
    const LAST: usize,
    const STEP: usize,
    const PLACES: usize,
    const SPLIT: usize,
    const PROCESSORS: usize,
    const MAP: usize,
    const LOADS: usize,
    const SHARED: usize,
    const PROCESSOR_SHARED: usize,
    const SPARE: usize,
    const MOST_ROWS: usize,
    const BF16_BIAS: usize,
    const SCALE_BITS: u32,
    const EPS_BITS: u32,
    ROWS_PER_BLOCK: Of<norm>,
    BLOCK_T: Of<split>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
>(
    io: gated_delta_beside_runs::Buffers<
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
        MAPPED,
        LAST,
        STEP,
        tokens,
        requests,
    >,
    q: Scratch![bf16; ROWS, HEADS * K],
    k: Scratch![bf16; ROWS, HEADS * K],
    v: Scratch![bf16; ROWS, V_HEADS * V],
    keep: Scratch![f32; ROWS, V_HEADS],
    move_by: Scratch![f32; ROWS, V_HEADS],
    maps: Scratch![i32; PROCESSORS, MAP],
    load_maps: Scratch![i32; PROCESSORS, LOADS * MAP],
    wide: Scratch![f32; V_HEADS],
    made: Unread![i32; REQS * PLACES],
    asked: Scratch![i32; REQS],
    run_units: In![i32; REQS],
    run_starts: In![i32; REQS + 1],
    word_starts: In![i32; REQS + 1],
    word_places: In![i32; REQS * PLACES],
) {
    built(init {
        CORAL_UNIT: V_HEADS * K * V,
        CORAL_SPLIT: SPLIT,
    });
    built(tables {
        CORAL_HEADS: V_HEADS,
        CORAL_STEP: STEP,
    });
    built(split {
        H: HEADS,
        HV: V_HEADS,
        K,
        V,
        BV: V,
        APPLY_L2NORM: 1,
        OUTPUT_G_EXP: 1,
        L2NORM_EPS: "1e-06",
        SOFTPLUS_THRESHOLD: "20.0",
    });
    built(rule {
        D: K,
        state_indices: 1,
        SHARED,
    });
    built(norm {
        N: V,
        BLOCK_N: V,
        stride_x_tok: V_HEADS * V,
        stride_z_tok: ROW,
        stride_out_tok: V_HEADS * V,
        NORM_BEFORE_GATE: 1,
        ACTIVATION: "\"silu\"",
        QUANT_FP8: 0,
    });
    let begun = launch(
        [REQS, SPLIT],
        init {
            pool: io.state,
            write: &run_units,
            read: &io.from,
            has_state: &io.has,
            n: REQS,
        },
    )
    .rows_by(run_units, io.to, io.starts);
    // It finds these words in a list: no slot has them.
    reads![at begun: all_rows(io.starts), all_rows(io.to)];
    let split_up = launch(
        [div_ceil(ROWS, BLOCK_T), HEADS + V_HEADS],
        split {
            mixed_qkv_ptr: &io.qkv,
            a_ptr: &io.alpha,
            b_ptr: &io.beta,
            A_log_ptr: reads(io.a_log, flat(io.a_log, ROWS)),
            dt_bias_ptr: reads(io.dt_bias, flat(io.dt_bias, ROWS)),
            q_ptr: both(q),
            k_ptr: both(k),
            v_ptr: both(v),
            g_ptr: both(keep),
            beta_ptr: both(move_by),
            stride_x_tok: ROW,
            stride_a_tok: FUSED,
            stride_b_tok: FUSED,
            stride_q_tok: HEADS * K,
            stride_k_tok: HEADS * K,
            stride_v_tok: V_HEADS * V,
            L: ROWS,
        },
    )
    .after(begun);
    // All of `raw`, in the blocks that the rule stores: a head of a row each.
    let stored = view![
        io.raw[size(bf16) * (V_HEADS * V) * t + size(bf16) * V * h + size(bf16) * e][t < ROWS, h < V_HEADS, e < V]
    ];
    let ruled = launch(
        [REQS * V_HEADS],
        rule {
            g_alpha: fields { ptr: &keep },
            g_beta: fields { ptr: &move_by },
            tma_atom_q: tmap(&q, [K, 0, HEADS]),
            // The rows of all four maps; the kernel does not read them here.
            tma_tensor_q: fields { rows: ROWS },
            tma_atom_k: tmap(&k, [K, 0, HEADS]),
            tma_atom_v: tmap(&v, [V, 0, V_HEADS]),
            tma_atom_o: tmap(reads(io.raw, stored), [V, 0, V_HEADS]),
            g_state: fields {
                ptr: io.state,
                stride0: V_HEADS * K * V,
                stride1: K * V,
                stride2: K,
            },
            g_init_state: fields {
                ptr: io.state,
                stride0: V_HEADS * K * V,
                stride1: K * V,
                stride2: K,
            },
            g_state_indices: fields { ptr: &run_units },
            g_tensormaps: fields { ptr: both(maps) },
            g_load_tensormaps: fields {
                ptr: both(load_maps),
            },
            cu_seqlens: fields { ptr: &run_starts },
            scale: bits(SCALE_BITS),
            num_q_heads: HEADS,
            num_k_heads: HEADS,
            num_v_heads: V_HEADS,
            num_sab_heads: V_HEADS,
            num_seqs: REQS + SPARE,
            total_checkpoints: 1,
            checkpoint_every_n_tokens: 0,
        },
    )
    .after(split_up)
    .rows_by(run_units, io.to, io.starts, io.has);
    // `fused_gdn_prefill_post_conv.py` stores through these five (lines 108, 116, 137, 160 and 161)
    // and loads through none of them.
    changes_nothing![at split_up: all_of(q), all_of(k), all_of(v), all_of(keep), all_of(move_by)];
    // A block copies its maps into its processor's place and reads them from there:
    // `collective_store_tma.py`, line 60, and `delta_rule_sm90.py`, lines 546, 547, 572 and 573.
    written_inside![at ruled: all_of(maps), all_of(load_maps)];
    // `collective_store_tma.py` stores through the map of the output (lines 115 and 137), and
    // nothing loads through it.
    changes_nothing![at ruled: stored];
    // It finds these words in a list: no slot has them.
    reads![at ruled: all_rows(io.has), all_rows(io.starts), all_rows(io.to)];
    let normed = launch(
        [div_ceil(ROWS, ROWS_PER_BLOCK), V_HEADS],
        norm {
            x_ptr: &io.raw,
            z_ptr: &io.gate,
            w_ptr: reads(io.w, flat(io.w, ROWS)),
            out_ptr: &mut io.out,
            scale_ptr: NULL,
            M: ROWS,
            eps: bits(EPS_BITS),
        },
    )
    .after(ruled);
    let ready = launch(
        [1],
        tables {
            a_log: reads(io.a_log, flat(io.a_log, ROWS)),
            from: &io.from,
            to: &io.to,
            wide: both(wide),
            places: &mut made,
            asked: both(asked),
            n: REQS,
        },
    )
    .after(normed);
    let words = launch(
        [REQS, V_HEADS],
        word {
            mixed_qkv: &io.qkv,
            a: &io.alpha,
            b: &io.beta,
            a_log: &wide,
            dt_bias: reads(io.dt_bias, flat(io.dt_bias, ROWS)),
            state_indices: &word_places,
            cu_seqlens: &word_starts,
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
    .rows_by(word_places, io.from, io.to, io.starts, io.has);
    // `gdn_guess_tables.hip` stores through these (lines 23 and 30) and loads through neither. The
    // fact below is of the words that it stored.
    changes_nothing![at ready: all_of(wide)];
    written_inside![at ready: all_of(asked)];
    // It finds these words in a list: no slot has them.
    reads![at words: all_rows(io.from), all_rows(io.has), all_rows(io.starts), all_rows(io.to)];
    checks![PROCESSOR_SHARED < SHARED + SHARED, PLACES == STEP + 1,];
    requires![
        at [begun, split_up, ruled, normed, ready, words]:
        // As in the last variant of `gated_delta_prompt`: what a run gives out was measured to
        // 4,096 tokens, and that the same launch is right for more is trusted. And two blocks of
        // the rule never fit on one processor.
        ROWS <= MOST_ROWS,
    ];
    requires![
        at begun:
        // What the contract rests on is asked at its first launch, and `init` is not given the
        // runs' starts.
        rows_beside_runs::<STORE, LAST, STEP, tokens, requests>(io.from, io.to, io.has, io.starts),
        // The short requests stand first.
        forall |r < requests - 1| io.starts[r] + STEP * io.has[r] + 1 <= io.starts[r + 1]
            ==> io.starts[r + 1] + STEP * io.has[r + 1] + 1 <= io.starts[r + 1 + 1],
        // The units of the pieces, and none for any other request.
        forall |r < requests| io.starts[r] + STEP * io.has[r] + 1 <= io.starts[r + 1]
            ==> run_units[r] == io.to[r * STEP + LAST],
        forall |r < requests| io.starts[r + 1] <= io.starts[r] + STEP * io.has[r] ==> run_units[r] == 0,
        forall |r < REQS - requests| 0 <= run_units[r + requests] && run_units[r + requests] <= 0,
        // The tokens of the pieces, and none for any other request.
        forall |r < requests| io.starts[r] + STEP * io.has[r] + 1 <= io.starts[r + 1]
            ==> run_starts[r] == io.starts[r] && run_starts[r + 1] == io.starts[r + 1],
        forall |r < requests| io.starts[r + 1] <= io.starts[r] + STEP * io.has[r] ==> run_starts[r] == run_starts[r + 1],
        forall |r < REQS - requests| run_starts[r + requests] == run_starts[r + requests + 1],
        // No more than that says the line of the whole list.
        tokens <= run_starts[REQS],
        // The tokens of the short requests, and none for any other.
        word_starts[0] == 0,
        forall |r < requests| io.starts[r + 1] <= io.starts[r] + STEP * io.has[r]
            ==> word_starts[r] == io.starts[r] && word_starts[r + 1] == io.starts[r + 1],
        forall |r < requests| io.starts[r] + STEP * io.has[r] + 1 <= io.starts[r + 1]
            ==> word_starts[r] == word_starts[r + 1],
        forall |r < REQS - requests| word_starts[r + requests] == word_starts[r + requests + 1],
        // The units of the short requests, each its new ones and the old one, and none for any
        // other.
        forall |r < requests, j < STEP| io.starts[r + 1] <= io.starts[r] + STEP * io.has[r]
            ==> word_places[r * PLACES + j] == io.to[r * STEP + j],
        forall |r < requests| io.starts[r + 1] <= io.starts[r] + STEP * io.has[r]
            ==> word_places[r * PLACES + STEP] == io.from[r],
        forall |r < requests, j < PLACES| io.starts[r] + STEP * io.has[r] + 1 <= io.starts[r + 1]
            ==> word_places[r * PLACES + j] == 0,
        forall |x < REQS * PLACES - requests * PLACES| 0 <= word_places[x + requests * PLACES] && word_places[x + requests * PLACES] <= 0,
        // The ranges of whole lists.
        forall |r < REQS| 0 <= run_units[r] && run_units[r] < STORE,
        forall |r < REQS + 1| 0 <= run_starts[r] && run_starts[r] <= tokens,
        // Up to each request there are no more tokens of short ones than tokens. So the list ends
        // within the step, by the line of the step's own starts.
        forall |r < REQS + 1| 0 <= word_starts[r] && word_starts[r] <= io.starts[r],
        forall |x < REQS * PLACES| 0 <= word_places[x] && word_places[x] < STORE,
    ];
    ensures![
        at ready:
        forall |r < REQS| asked[r] == PLACES,
    ];
    in_ranges![];
    gated_delta_beside_runs(begun, ruled, ready, words, io);
}
