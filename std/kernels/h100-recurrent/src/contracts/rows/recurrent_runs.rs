//! A prompt of Qwen3.6's recurrent layers, taken in chunks: request `r` has tokens
//! `starts[r] .. starts[r + 1]` of a step, and the run's last token leaves its state. The launches
//! are vLLM's for a prompt, at the sizes of one GPU and of one of two. The two parts say what they
//! compute: each token the operators of a step, on the state that the token before it left. The
//! plans of `h100-qwen36` take a prompt with them.
use crate::binaries::code::*;
use crate::pools::{STATES_113, STATES_241};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::recurrent::{conv_runs, gated_delta_runs, run_starts};

/// vLLM's causal convolution over 4 inputs a channel for runs of tokens. The host lists blocks of
/// `binary.BLOCK_M` tokens, `batch[b]` the run and `chunk[b]` the block within it, `-1` for a place
/// that is not used. The blocks stand run by run, those of run `r` from place `blocks_from[r]` on,
/// so every token is in one block. The state row holds 3 rows of `DIM` channels, the oldest input
/// first. The kernel changes it in place, so `state_unit_init` first makes the written row right:
/// zeros for a request without a state, else the state of row `from[r]`. Rows of `x` and `out`
/// stand `ROW` apart, as the fused projection's do. vLLM hands a flag in `has_initial_states_ptr`,
/// 0 or 1 for a request; here it is the number of the request's row, which the kernel asks for "not
/// 0" in the same way. `init` has made that row right already, the old state or zeros, so the
/// kernel always takes it. The kernel's text and build are vLLM's. Variant 0 is for steps of up to
/// 2,048 tokens, variant 1 for those of 4,096: the list has a block for each 8 tokens, and one more
/// for each of 32 requests. Variant 2 is variant 0 for a server with speculative decoding, which
/// keeps more states. The last four are variant 1 for steps of 6,144, 8,192, 12,288 and 16,384
/// tokens.
#[kernel_contract(
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_FWD_V034_BF16_CD8192_W4_S3_HS32, DIM: 8192, TAPS: 3, C_STEP: 1, TAP_STEP: 8192, ROW: 12_288, STORE: STATES_113, SPLIT: 12, BLOCKS: 288, on: UNSERVED },
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_FWD_V034_BF16_CD8192_W4_S3_HS32, DIM: 8192, TAPS: 3, C_STEP: 1, TAP_STEP: 8192, ROW: 12_288, STORE: STATES_113, SPLIT: 12, BLOCKS: 544, on: UNSERVED },
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_FWD_V034_BF16_CD8192_W4_S3_HS32, DIM: 8192, TAPS: 3, C_STEP: 1, TAP_STEP: 8192, ROW: 12_288, STORE: STATES_241, SPLIT: 12, BLOCKS: 288, on: UNSERVED },
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_FWD_V034_BF16_CD8192_W4_S3_HS32, DIM: 8192, TAPS: 3, C_STEP: 1, TAP_STEP: 8192, ROW: 12_288, STORE: STATES_113, SPLIT: 12, BLOCKS: 800, on: UNSERVED },
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_FWD_V034_BF16_CD8192_W4_S3_HS32, DIM: 8192, TAPS: 3, C_STEP: 1, TAP_STEP: 8192, ROW: 12_288, STORE: STATES_113, SPLIT: 12, BLOCKS: 1056, on: UNSERVED },
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_FWD_V034_BF16_CD8192_W4_S3_HS32, DIM: 8192, TAPS: 3, C_STEP: 1, TAP_STEP: 8192, ROW: 12_288, STORE: STATES_113, SPLIT: 12, BLOCKS: 1568, on: UNSERVED },
    { init: STATE_UNIT_INIT_U12288_S12, binary: GDN_CONV_FWD_V034_BF16_CD8192_W4_S3_HS32, DIM: 8192, TAPS: 3, C_STEP: 1, TAP_STEP: 8192, ROW: 12_288, STORE: STATES_113, SPLIT: 12, BLOCKS: 2080, on: UNSERVED },
)]
pub fn conv_runs_step<
    const DIM: usize,
    const TAPS: usize,
    const C_STEP: usize,
    const TAP_STEP: usize,
    const ROW: usize,
    const STORE: usize,
    const SPLIT: usize,
    const BLOCKS: usize,
    BLOCK_M: Of<binary>,
    BLOCK_N: Of<binary>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
>(
    io: conv_runs::Buffers<bf16, DIM, TAPS, ROW, STORE, tokens, requests>,
    batch: In![i32; BLOCKS],
    chunk: In![i32; BLOCKS],
    blocks_from: Facts![i32; REQS + 1],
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
    let runs = launch(
        [BLOCKS, div_ceil(DIM, BLOCK_N)],
        binary {
            x_ptr: &io.x,
            w_ptr: reads(io.w, flat(io.w, ROWS)),
            initial_states_ptr: io.state,
            cache_indices_ptr: &io.to,
            // Never 0 for a live request: row 0 is nobody's.
            has_initial_states_ptr: io.to,
            query_start_loc_ptr: &io.starts,
            batch_ptr: &batch,
            token_chunk_offset_ptr: &chunk,
            o_ptr: &mut io.out,
            num_cache_lines: STORE,
            stride_x_token: ROW,
            stride_o_token: ROW,
        },
    )
    .after(ready);
    requires![
        at [ready, runs]:
        // The list has room for every step of these sizes: a run takes its tokens in blocks, and
        // each run but one may leave all but one token of its last block unused.
        ROWS + (REQS - 1) * (BLOCK_M - 1) <= BLOCKS * BLOCK_M,
        blocks_from[0] == 0,
        blocks_from[REQS] <= BLOCKS,
    ];
    checks![1 <= REQS];
    requires![
        at ready:
        run_starts::<tokens, requests>(io.starts),
    ];
    requires![
        at runs:
        forall |b < BLOCKS| -1 <= batch[b] && -1 <= chunk[b],
        forall |r < REQS| io.starts[r + 1] - io.starts[r] <= BLOCK_M * blocks_from[r + 1] - BLOCK_M * blocks_from[r]
            && BLOCK_M * blocks_from[r + 1] - BLOCK_M * blocks_from[r] < io.starts[r + 1] - io.starts[r] + BLOCK_M,
        // The run first and the place last: the check then walks the places of one run and no
        // others.
        forall |r < REQS, b < BLOCKS| blocks_from[r] <= b && b < blocks_from[r + 1]
            ==> batch[b] == r && chunk[b] == b - blocks_from[r],
        forall |b < BLOCKS| blocks_from[REQS] <= b ==> batch[b] <= -1,
    ];
    in_ranges![];
    conv_runs(ready, runs, io);
}

/// FlashInfer's gated delta rule over whole runs, for a prompt: the kernel that vLLM launches on
/// this GPU for three requests and more. One launch takes the runs in blocks of 64 tokens, each
/// head of each run by itself, from the state in its row of the store to the one that it leaves
/// there. Before it `state_unit_init` makes the written row right, as for one row, and vLLM's split
/// gives queries and keys of length 1, the values, the forget gate as a factor and the write gate.
///
/// **Its forget factor is the operator's plus `1e-10`.** The kernel adds that to each factor before
/// it takes the logarithm (`delta_rule_dsl/alpha.py`), and the parts of this contract do not say
/// so. In f32 it changes no factor from `2^-9` up; under it at most some `1e-10` of the state
/// before the token stays beyond what the operator leaves. vLLM's two kernels for a prompt on this
/// GPU have the same line.
///
/// The kernel's text is that of FlashInfer's pull request 10900, which no release has: a run's last
/// block loads its keys and values up to the run's end, and zeros behind it. The release that vLLM
/// pins loads the block whole and masks what lies behind by a product with 0, so a number there
/// that is not finite spoils the run. The build names each state by its row in the store
/// (`state_indices`), which vLLM's call does not, and `num_seqs` says one run more than there are:
/// for the last one it would store a whole block of outputs, behind the live tokens too. The
/// launch's declared writes do not show such a store, since the map of the outputs covers every
/// captured token; the card's test of the neighbours asks for it.
///
/// `maps` and `load_maps` hold tensor maps for each processor, one of the outputs, and one of the
/// keys beside one of the values. The kernel writes those of the processor that it runs on, with
/// the run's end as their length, stores the run's last outputs by the first and loads its last
/// keys and values by the others. Two blocks do not run on one processor at once, by the shared
/// memory that each takes (trust assumption `h100-processor-slots`).
///
/// The build of the release was faster than the seven kernels of FLA that calculate, without the
/// four copies and fills around them, in every step that was timed: at 512 tokens 0.86 ms against
/// 6.92 over the 30 layers with one prompt and 2.33 against 7.89 with 32, at 2,048 tokens 2.88
/// against 10.69 and 2.78 against 11.45. These times are not of this build.
///
/// Variant 1 is variant 0 for a server with speculative decoding, which keeps more states. Variants
/// 2 and 3 are variant 0 for steps of up to 8,192 and of up to 16,384 tokens. **What a run gives
/// out was not measured there**: what is said of it below ends at 4,096 tokens, and that the same
/// launch is right for more is trusted. The state that it leaves was measured up to 8,192. The
/// words of whole steps of 6,144 and 8,192 tokens were scored on an H100 against the exact model:
/// 1.003 and 1.011 of vLLM's distance, where 1.05 is the limit.
#[kernel_contract(
    {
        init: STATE_UNIT_INIT_U524288_S32,
        split: GDN_POST_CONV_GEXP_BF16_H16_HV32_K128,
        rule: FI_GDN_PREFILL_ROWS_BF16,
        HEADS: 16, V_HEADS: 32, K: 128, V: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, ROW: 12_288, FUSED: 64, STORE: STATES_113, MAPPED: true, SPLIT: 32, PROCESSORS: 1024,
        MAP: 32, LOADS: 2, SHARED: 185_728, PROCESSOR_SHARED: 262_144, SPARE: 1, MOST_ROWS: 4096, SCALE_BITS: 0x3DB5_04F3, on: UNSERVED
    },
    {
        init: STATE_UNIT_INIT_U524288_S32,
        split: GDN_POST_CONV_GEXP_BF16_H16_HV32_K128,
        rule: FI_GDN_PREFILL_ROWS_BF16,
        HEADS: 16, V_HEADS: 32, K: 128, V: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, ROW: 12_288, FUSED: 64, STORE: STATES_241, MAPPED: true, SPLIT: 32, PROCESSORS: 1024,
        MAP: 32, LOADS: 2, SHARED: 185_728, PROCESSOR_SHARED: 262_144, SPARE: 1, MOST_ROWS: 4096, SCALE_BITS: 0x3DB5_04F3, on: UNSERVED
    },
    {
        init: STATE_UNIT_INIT_U524288_S32,
        split: GDN_POST_CONV_GEXP_BF16_H16_HV32_K128,
        rule: FI_GDN_PREFILL_ROWS_BF16,
        HEADS: 16, V_HEADS: 32, K: 128, V: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, ROW: 12_288, FUSED: 64, STORE: STATES_113, MAPPED: true, SPLIT: 32, PROCESSORS: 1024,
        MAP: 32, LOADS: 2, SHARED: 185_728, PROCESSOR_SHARED: 262_144, SPARE: 1, MOST_ROWS: 8192, SCALE_BITS: 0x3DB5_04F3, on: UNSERVED
    },
    {
        init: STATE_UNIT_INIT_U524288_S32,
        split: GDN_POST_CONV_GEXP_BF16_H16_HV32_K128,
        rule: FI_GDN_PREFILL_ROWS_BF16,
        HEADS: 16, V_HEADS: 32, K: 128, V: 128, EPS_NUM: 1, EPS_DEN: 1_000_000, ROW: 12_288, FUSED: 64, STORE: STATES_113, MAPPED: true, SPLIT: 32, PROCESSORS: 1024,
        MAP: 32, LOADS: 2, SHARED: 185_728, PROCESSOR_SHARED: 262_144, SPARE: 1, MOST_ROWS: 16_384, SCALE_BITS: 0x3DB5_04F3, on: UNSERVED
    },
)]
pub fn gated_delta_prompt<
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
    const SPLIT: usize,
    const PROCESSORS: usize,
    const MAP: usize,
    const LOADS: usize,
    const SHARED: usize,
    const PROCESSOR_SHARED: usize,
    const SPARE: usize,
    const MOST_ROWS: usize,
    const SCALE_BITS: u32,
    BLOCK_T: Of<split>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
>(
    io: gated_delta_runs::Buffers<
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
        MAPPED,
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
) {
    built(init {
        CORAL_UNIT: V_HEADS * K * V,
        CORAL_SPLIT: SPLIT,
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
    let begun = launch(
        [REQS, SPLIT],
        init {
            pool: io.state,
            write: &io.to,
            read: &io.from,
            has_state: &io.has,
            n: REQS,
        },
    );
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
            tma_atom_o: tmap(io.out, [V, 0, V_HEADS]),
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
            g_state_indices: fields { ptr: &io.to },
            g_tensormaps: fields { ptr: both(maps) },
            g_load_tensormaps: fields {
                ptr: both(load_maps),
            },
            cu_seqlens: fields { ptr: &io.starts },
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
    .after(split_up);
    // `fused_gdn_prefill_post_conv.py` stores through these five (lines 108, 116, 137, 160 and 161)
    // and loads through none of them.
    changes_nothing![at split_up: all_of(q), all_of(k), all_of(v), all_of(keep), all_of(move_by)];
    // A block copies its maps into its processor's place and reads them from there:
    // `collective_store_tma.py`, line 60, and `delta_rule_sm90.py`, lines 546, 547, 572 and 573.
    written_inside![at ruled: all_of(maps), all_of(load_maps)];
    checks![
        // Two blocks of this launch never fit on one processor, so none finds another's maps in its
        // place there. `PROCESSOR_SHARED` is all that a processor of an H100 has, by NVIDIA; a GPU
        // that says it gives more is not opened.
        PROCESSOR_SHARED < SHARED + SHARED,
    ];
    requires![
        at [begun, split_up, ruled]:
        // The launch is declared for so many tokens. What its roundings add up to was measured on
        // runs of up to 4,096 tokens, and for the state up to 8,192, on an H100 in all 30 layers on
        // their own inputs from six texts, against f64, with the build of FlashInfer 0.7.3: on
        // clean steps this build gives the same bits, in 360 of 360 steps of 64 to 4,096 tokens of
        // one text on an H100. The state: none of 3,870 runs of 1 to 8,192 tokens was over the
        // bound, 60 needed more than three quarters of it, the most 0.98. A run's last output,
        // which this kernel works out of its block's 16-bit factors and not of the state that it
        // stores: none of 76,260 runs was over the read's bound, the most was 0.59, as with FLA's
        // kernels, and 0.52 in 59,624 runs that went on from a state that this launch had stored.
        // **Where the tokens of a prompt are much alike a right launch is off by more**: its 16-bit
        // square rounds one way. The tests' rule counts that, from the run's own tokens
        // (`square_room`, 05i). Not measured: the FP8 checkpoint.
        ROWS <= MOST_ROWS,
    ];
    requires![
        at begun:
        // What the contract rests on is asked at its first launch, and `init` is not given the
        // runs' starts.
        run_starts::<tokens, requests>(io.starts),
    ];
    in_ranges![];
    gated_delta_runs(begun, ruled, io);
}
