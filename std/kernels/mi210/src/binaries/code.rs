//! Code objects. Generated, never edited by hand.
use super::{by, f, p, r, s};
use coral_plan_schema::binary::formats::{bf16, f32, i32, i64, u32, u8};
use coral_plan_schema::binary::{all_laid_out, Binary, BinaryCall::*, BinaryParamKind::*};

/// `add_rms_bf16_h_n2048`.
#[rustfmt::skip]
pub const ADD_RMS_BF16_H_N2048: Binary = Binary { entry: "add_rms_bf16_h_n2048", call: Code, block: [256, 1, 1], consts: &[("BLOCK", 2048), ("HAS_H", 1), ("N", 2048)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("x_ptr", PtrTo(bf16))), by(16, p("h_ptr", PtrTo(bf16))), by(16, p("w_ptr", PtrTo(bf16))), by(16, p("sum_ptr", PtrTo(bf16))), by(16, p("out_ptr", PtrTo(bf16))), p("eps", F32Bits), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `argmax_pack_bf16`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const ARGMAX_PACK_BF16: Binary = Binary { entry: "argmax_pack_bf16", call: Code, block: [1024, 1, 1], consts: &[("CORAL_ENTRY", 1), ("CORAL_PACK_THREADS", 1024), ("LOGIT_BYTES", 2)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(2, p("logits", Ptr)), by(8, p("key", Ptr)), p("rows", I64), p("v", I64), p("stride", I64), p("offset", I64)], structs: &[] };
/// `argmax_pick_u64`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const ARGMAX_PICK_U64: Binary = Binary { entry: "argmax_pick_u64", call: Code, block: [256, 1, 1], consts: &[("CORAL_ENTRY", 2)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(8, p("a", Ptr)), by(8, p("b", Ptr)), by(8, p("out", Ptr)), p("rows", I64)], structs: &[] };
/// `attn_prep_bf16_qh8_kvh1_d256_h32_p64`.
#[rustfmt::skip]
pub const ATTN_PREP_BF16_QH8_KVH1_D256_H32_P64: Binary = Binary { entry: "attn_prep_bf16_qh8_kvh1_d256_h32_p64", call: Code, block: [256, 1, 1], consts: &[("D", 256), ("HALF", 32), ("KVH", 1), ("PAGE", 64), ("QH", 8)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("qkv", PtrTo(bf16))), by(16, p("q", PtrTo(bf16))), by(16, p("k_pool", PtrTo(bf16))), by(16, p("v_pool", PtrTo(bf16))), by(16, p("table", PtrTo(i64))), by(16, p("slots", PtrTo(i64))), by(16, p("pos_ptr", PtrTo(i64))), by(16, p("cos_sin", PtrTo(bf16))), by(16, p("qn", PtrTo(bf16))), by(16, p("kn", PtrTo(bf16))), p("q_eps", F32Bits), p("k_eps", F32Bits), p("stride_in", I64), p("stride_table", I64), p("stride_page", I64), p("stride_head", I64), p("stride_tok", I64), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `car_1stage_bf16_w2`.
// Not asked: sg is taken for a multiple of 16, what its pointers are to.
#[rustfmt::skip]
pub const CAR_1STAGE_BF16_W2: Binary = Binary { entry: "car_1stage_bf16_w2", call: Code, block: [512, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("_dp", Ptr)), f("sg.signals.0", Ptr, 1, 0, 8), f("sg.signals.1", Ptr, 1, 8, 8), f("sg.signals.2", Ptr, 1, 16, 8), f("sg.signals.3", Ptr, 1, 24, 8), f("sg.signals.4", Ptr, 1, 32, 8), f("sg.signals.5", Ptr, 1, 40, 8), f("sg.signals.6", Ptr, 1, 48, 8), f("sg.signals.7", Ptr, 1, 56, 8), f("sg.signals.8", Ptr, 1, 64, 8), f("sg.signals.9", Ptr, 1, 72, 8), f("sg.signals.10", Ptr, 1, 80, 8), f("sg.signals.11", Ptr, 1, 88, 8), f("sg.signals.12", Ptr, 1, 96, 8), f("sg.signals.13", Ptr, 1, 104, 8), f("sg.signals.14", Ptr, 1, 112, 8), f("sg.signals.15", Ptr, 1, 120, 8), by(128, p("self_sg", Ptr)), by(16, p("result", PtrTo(bf16))), p("rank", I32), p("size", I32)],
    structs: &[s(1, "sg", 128, &[])] };
/// `ck_paged_bf16_h128_p16_m128`.
#[rustfmt::skip]
pub const CK_PAGED_BF16_H128_P16_M128: Binary = Binary { entry: "ck_paged_bf16_h128_p16_m128", call: Code, block: [256, 1, 1], consts: &[("CK_TILE_FMHA_FWD_FAST_EXP2", 1), ("CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT", 3)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("q", PtrTo(bf16))), by(16, p("k", PtrTo(bf16))), by(16, p("v", PtrTo(bf16))), by(16, p("o", PtrTo(bf16))), by(4, p("table", PtrTo(i32))), by(4, p("told", PtrTo(i32))), by(4, p("lens", PtrTo(i32))), by(4, p("starts", PtrTo(i32))), p("heads", I32), p("ratio", I32), p("pages", I32), p("table_row", I32), p("stride_q", I32), p("stride_kv", I32), p("page_stride", I32), p("scale", F32Bits)], structs: &[] };
/// `conv_rows_fwd_bf16_cd4096_w4`.
// Not asked: bias_ptr null.
#[rustfmt::skip]
pub const CONV_ROWS_FWD_BF16_CD4096_W4: Binary = Binary { entry: "conv_rows_fwd_bf16_cd4096_w4", call: Code, block: [256, 1, 1], consts: &[("BLOCK_M", 8), ("BLOCK_N", 256), ("HAS_BIAS", 0), ("HAS_NULL_BLOCK", 1), ("KERNEL_WIDTH", 4), ("SILU_ACTIVATION", 1), ("dim", 4096), ("launch_pdl", 0), ("null_block_id", 0), ("stride_cache_indices", 1), ("stride_istate_dim", 3), ("stride_istate_seq", 12288), ("stride_istate_token", 1), ("stride_o_dim", 1), ("stride_w_dim", 4), ("stride_w_width", 1), ("stride_x_dim", 1)], tune: &[("NP2_STATELEN", 4)], texts: &[("pad_slot_id", "-1")], picks: &[], masks: &[],
    params: &[by(16, r("x_ptr", PtrTo(bf16))), by(16, r("w_ptr", PtrTo(bf16))), by(16, p("initial_states_ptr", PtrTo(bf16))), by(16, r("cache_indices_ptr", PtrTo(i32))), by(16, r("has_initial_states_ptr", PtrTo(u8))), by(16, r("query_start_loc_ptr", PtrTo(i32))), by(16, r("batch_ptr", PtrTo(i32))), by(16, r("token_chunk_offset_ptr", PtrTo(i32))), by(16, r("o_ptr", PtrTo(bf16))), p("num_cache_lines", I32), by(16, p("stride_x_token", I64)), by(16, p("stride_o_token", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `conv_rows_fwd_bf16_cd4096_w4_hs32`.
// Not asked: bias_ptr null.
#[rustfmt::skip]
pub const CONV_ROWS_FWD_BF16_CD4096_W4_HS32: Binary = Binary { entry: "conv_rows_fwd_bf16_cd4096_w4_hs32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_M", 8), ("BLOCK_N", 256), ("HAS_BIAS", 0), ("HAS_NULL_BLOCK", 1), ("KERNEL_WIDTH", 4), ("SILU_ACTIVATION", 1), ("dim", 4096), ("launch_pdl", 0), ("null_block_id", 0), ("stride_cache_indices", 1), ("stride_istate_dim", 3), ("stride_istate_seq", 12288), ("stride_istate_token", 1), ("stride_o_dim", 1), ("stride_w_dim", 4), ("stride_w_width", 1), ("stride_x_dim", 1)], tune: &[("NP2_STATELEN", 4)], texts: &[("pad_slot_id", "-1")], picks: &[], masks: &[],
    params: &[by(16, r("x_ptr", PtrTo(bf16))), by(16, r("w_ptr", PtrTo(bf16))), by(16, p("initial_states_ptr", PtrTo(bf16))), by(16, r("cache_indices_ptr", PtrTo(i32))), by(16, r("has_initial_states_ptr", PtrTo(i32))), by(16, r("query_start_loc_ptr", PtrTo(i32))), by(16, r("batch_ptr", PtrTo(i32))), by(16, r("token_chunk_offset_ptr", PtrTo(i32))), by(16, r("o_ptr", PtrTo(bf16))), p("num_cache_lines", I32), by(16, p("stride_x_token", I64)), by(16, p("stride_o_token", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `conv_rows_update_bf16_cd4096_w4`.
// Not asked: bias_ptr null, num_accepted_tokens_ptr null, query_start_loc_ptr null.
#[rustfmt::skip]
pub const CONV_ROWS_UPDATE_BF16_CD4096_W4: Binary = Binary { entry: "conv_rows_update_bf16_cd4096_w4", call: Code, block: [256, 1, 1], consts: &[("BLOCK_N", 256), ("HAS_BIAS", 0), ("HAS_NULL_BLOCK", 1), ("IS_SPEC_DECODING", 0), ("IS_VARLEN", 0), ("KERNEL_WIDTH", 4), ("SILU_ACTIVATION", 1), ("dim", 4096), ("launch_pdl", 0), ("null_block_id", 0), ("seqlen", 1), ("state_len", 3), ("stride_conv_state_dim", 3), ("stride_conv_state_seq", 12288), ("stride_conv_state_tok", 1), ("stride_o_dim", 1), ("stride_o_seq", 4096), ("stride_state_indices", 1), ("stride_w_dim", 4), ("stride_w_width", 1), ("stride_x_dim", 1), ("stride_x_seq", 4096)], tune: &[("NP2_STATELEN", 4)], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("x_ptr", PtrTo(bf16))), by(16, p("w_ptr", PtrTo(bf16))), by(16, p("conv_state_ptr", PtrTo(bf16))), by(16, p("conv_state_indices_ptr", PtrTo(i32))), by(16, p("o_ptr", PtrTo(bf16))), p("batch", I32), p("num_cache_lines", I32), p("stride_x_token", I64), p("stride_o_token", I64), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `conv_taps_gather_bf16_cd4096_w4`.
#[rustfmt::skip]
pub const CONV_TAPS_GATHER_BF16_CD4096_W4: Binary = Binary { entry: "conv_taps_gather_bf16_cd4096_w4", call: Code, block: [256, 1, 1], consts: &[("CORAL_STATE", 6144), ("CORAL_SCATTER", 0)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("pool", PtrTo(bf16))), by(16, p("buf", PtrTo(bf16))), by(8, p("entries", PtrTo(i64))), p("seqs", I64)], structs: &[] };
/// `conv_taps_scatter_bf16_cd4096_w4`.
#[rustfmt::skip]
pub const CONV_TAPS_SCATTER_BF16_CD4096_W4: Binary = Binary { entry: "conv_taps_scatter_bf16_cd4096_w4", call: Code, block: [256, 1, 1], consts: &[("CORAL_STATE", 6144), ("CORAL_SCATTER", 1)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("pool", PtrTo(bf16))), by(16, p("buf", PtrTo(bf16))), by(8, p("entries", PtrTo(i64))), p("seqs", I64)], structs: &[] };
/// `embed_gather_bf16`.
#[rustfmt::skip]
pub const EMBED_GATHER_BF16: Binary = Binary { entry: "embed_gather_bf16", call: Code, block: [256, 1, 1], consts: &[("ROWS_MOST", 16777215)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(4, p("tok", PtrTo(i32))), by(16, p("table", PtrTo(bf16))), by(16, p("out", PtrTo(bf16))), by(4, p("err", PtrTo(u32))), p("rows", I64), p("n", I64), p("vocab", I64)], structs: &[] };
/// `embed_gather_scaled_bf16_g3`.
#[rustfmt::skip]
pub const EMBED_GATHER_SCALED_BF16_G3: Binary = Binary { entry: "embed_gather_scaled_bf16_g3", call: Code, block: [256, 1, 1], consts: &[("SCALE_Q16", 4816896), ("ROWS_MOST", 16777215)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(4, p("tok", PtrTo(i32))), by(16, p("table", PtrTo(bf16))), by(16, p("out", PtrTo(bf16))), by(4, p("err", PtrTo(u32))), p("rows", I64), p("n", I64), p("vocab", I64)], structs: &[] };
/// `embed_rows_bf16`.
#[rustfmt::skip]
pub const EMBED_ROWS_BF16: Binary = Binary { entry: "embed_rows_bf16", call: Code, block: [256, 1, 1], consts: &[("ROWS_MOST", 16777215)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(4, p("tok", PtrTo(i32))), by(16, p("held", PtrTo(bf16))), by(16, p("out", PtrTo(bf16))), p("rows", I64), p("n", I64), p("first", I64), p("rows_held", I64)], structs: &[] };
/// `fed_store_i64`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const FED_STORE_I64: Binary = Binary { entry: "fed_store_i64", call: Code, block: [256, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(8, p("pick", Ptr)), by(8, p("pool", Ptr)), by(8, p("words", Ptr)), p("rows", I64), by(8, p("starts", Ptr)), p("nstarts", I64)], structs: &[] };
/// `few_rows_by_input_n12`.
#[rustfmt::skip]
pub const FEW_ROWS_BY_INPUT_N12: Binary = Binary { entry: "few_rows_by_input_n12", call: Code, block: [64, 16, 1], consts: &[("ROWS_LO", 8), ("ROWS_HI", 12), ("OUTPUTS", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[],
    params: &[by(4, p("w", PtrTo(bf16))), by(8, p("x", PtrTo(bf16))), by(4, p("shares", PtrTo(f32))), p("rows", I32), p("K", I32), p("M", I32), p("parts", I32)], structs: &[] };
/// `few_rows_by_input_n16`.
#[rustfmt::skip]
pub const FEW_ROWS_BY_INPUT_N16: Binary = Binary { entry: "few_rows_by_input_n16", call: Code, block: [64, 16, 1], consts: &[("ROWS_LO", 12), ("ROWS_HI", 16), ("OUTPUTS", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[],
    params: &[by(4, p("w", PtrTo(bf16))), by(8, p("x", PtrTo(bf16))), by(4, p("shares", PtrTo(f32))), p("rows", I32), p("K", I32), p("M", I32), p("parts", I32)], structs: &[] };
/// `few_rows_by_input_n4`.
#[rustfmt::skip]
pub const FEW_ROWS_BY_INPUT_N4: Binary = Binary { entry: "few_rows_by_input_n4", call: Code, block: [64, 16, 1], consts: &[("ROWS_LO", 0), ("ROWS_HI", 4), ("OUTPUTS", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[],
    params: &[by(4, p("w", PtrTo(bf16))), by(8, p("x", PtrTo(bf16))), by(4, p("shares", PtrTo(f32))), p("rows", I32), p("K", I32), p("M", I32), p("parts", I32)], structs: &[] };
/// `few_rows_by_input_n8`.
#[rustfmt::skip]
pub const FEW_ROWS_BY_INPUT_N8: Binary = Binary { entry: "few_rows_by_input_n8", call: Code, block: [64, 16, 1], consts: &[("ROWS_LO", 4), ("ROWS_HI", 8), ("OUTPUTS", 128)], tune: &[], texts: &[], picks: &["ROWS_LO", "ROWS_HI"], masks: &[],
    params: &[by(4, p("w", PtrTo(bf16))), by(8, p("x", PtrTo(bf16))), by(4, p("shares", PtrTo(f32))), p("rows", I32), p("K", I32), p("M", I32), p("parts", I32)], structs: &[] };
/// `fla_gdn_chain_bf16_h8_hv16_k128`.
#[rustfmt::skip]
pub const FLA_GDN_CHAIN_BF16_H8_HV16_K128: Binary = Binary { entry: "fla_gdn_chain_bf16_h8_hv16_k128", call: Code, block: [64, 1, 1], consts: &[("B", 1), ("BV", 32), ("H", 8), ("HV", 16), ("INPLACE_FINAL_STATE", 1), ("IS_BETA_HEADWISE", 0), ("IS_CONTINUOUS_BATCHING", 1), ("IS_KDA", 0), ("IS_SPEC_DECODING", 1), ("IS_VARLEN", 1), ("K", 128), ("USE_INITIAL_STATE", 1), ("USE_QK_L2NORM_IN_KERNEL", 0), ("V", 128), ("stride_final_state_token", 262144), ("stride_indices_seq", 17), ("stride_indices_tok", 1), ("stride_init_state_token", 262144)], tune: &[("BK", 128)], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("q", PtrTo(bf16))), by(16, p("k", PtrTo(bf16))), by(16, p("v", PtrTo(bf16))), by(16, p("g", PtrTo(f32))), by(16, p("beta", PtrTo(f32))), by(16, p("o", PtrTo(bf16))), by(16, p("h0", PtrTo(f32))), by(16, p("ht", PtrTo(f32))), by(16, p("cu_seqlens", PtrTo(i32))), by(16, p("ssm_state_indices", PtrTo(i32))), by(16, p("num_accepted_tokens", PtrTo(i32))), p("scale", F32Bits), p("N", I64), p("T", I64), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `fla_gdn_chain_fresh_bf16_h8_hv16_k128`.
// Not asked: h0 null, num_accepted_tokens null.
#[rustfmt::skip]
pub const FLA_GDN_CHAIN_FRESH_BF16_H8_HV16_K128: Binary = Binary { entry: "fla_gdn_chain_fresh_bf16_h8_hv16_k128", call: Code, block: [64, 1, 1], consts: &[("B", 1), ("BV", 32), ("H", 8), ("HV", 16), ("INPLACE_FINAL_STATE", 1), ("IS_BETA_HEADWISE", 0), ("IS_CONTINUOUS_BATCHING", 1), ("IS_KDA", 0), ("IS_SPEC_DECODING", 0), ("IS_VARLEN", 1), ("K", 128), ("USE_INITIAL_STATE", 0), ("USE_QK_L2NORM_IN_KERNEL", 0), ("V", 128), ("stride_final_state_token", 262144), ("stride_indices_seq", 17), ("stride_indices_tok", 1), ("stride_init_state_token", 262144)], tune: &[("BK", 128)], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("q", PtrTo(bf16))), by(16, p("k", PtrTo(bf16))), by(16, p("v", PtrTo(bf16))), by(16, p("g", PtrTo(f32))), by(16, p("beta", PtrTo(f32))), by(16, p("o", PtrTo(bf16))), by(16, p("ht", PtrTo(f32))), by(16, p("cu_seqlens", PtrTo(i32))), by(16, p("ssm_state_indices", PtrTo(i32))), p("scale", F32Bits), p("N", I64), p("T", I64), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `fla_gdn_decode_bf16_h8_hv16_k128`.
#[rustfmt::skip]
pub const FLA_GDN_DECODE_BF16_H8_HV16_K128: Binary = Binary { entry: "fla_gdn_decode_bf16_h8_hv16_k128", call: Code, block: [64, 1, 1], consts: &[("BV", 32), ("H", 8), ("HV", 16), ("K", 128), ("SPLIT_BATCH_HEAD_GRID", 0), ("USE_QK_L2NORM_IN_KERNEL", 1), ("V", 128), ("stride_a_tok", 6176), ("stride_b_tok", 6176), ("stride_final_state_token", 262144), ("stride_indices_seq", 1), ("stride_init_state_token", 262144), ("stride_mixed_qkv_tok", 4096)], tune: &[("BK", 128)], texts: &[("SOFTPLUS_THRESHOLD", "20.0")], picks: &[], masks: &[],
    params: &[by(16, p("mixed_qkv", PtrTo(bf16))), by(16, p("a", PtrTo(bf16))), by(16, p("b", PtrTo(bf16))), by(16, p("A_log", PtrTo(f32))), by(16, p("dt_bias", PtrTo(bf16))), by(16, p("o", PtrTo(bf16))), by(16, p("h0", PtrTo(f32))), by(16, p("ht", PtrTo(f32))), by(16, p("ssm_state_indices", PtrTo(i64))), p("scale", F32Bits), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `fla_gdn_decode_bf16_h8_hv16_k128_ab6176_i32`.
#[rustfmt::skip]
pub const FLA_GDN_DECODE_BF16_H8_HV16_K128_AB6176_I32: Binary = Binary { entry: "fla_gdn_decode_bf16_h8_hv16_k128_ab6176_i32", call: Code, block: [64, 1, 1], consts: &[("BV", 32), ("H", 8), ("HV", 16), ("K", 128), ("SPLIT_BATCH_HEAD_GRID", 0), ("USE_QK_L2NORM_IN_KERNEL", 1), ("V", 128), ("stride_a_tok", 6176), ("stride_b_tok", 6176), ("stride_final_state_token", 262144), ("stride_indices_seq", 1), ("stride_init_state_token", 262144), ("stride_mixed_qkv_tok", 4096)], tune: &[("BK", 128)], texts: &[("SOFTPLUS_THRESHOLD", "20.0")], picks: &[], masks: &[],
    params: &[by(16, p("mixed_qkv", PtrTo(bf16))), by(16, p("a", PtrTo(bf16))), by(16, p("b", PtrTo(bf16))), by(16, p("A_log", PtrTo(bf16))), by(16, p("dt_bias", PtrTo(bf16))), by(16, p("o", PtrTo(bf16))), by(16, p("h0", PtrTo(f32))), by(16, p("ht", PtrTo(f32))), by(16, p("ssm_state_indices", PtrTo(i32))), p("scale", F32Bits), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `fla_gnorm_decode_bf16_hv16_v128`.
// Not asked: B null, Mean null.
#[rustfmt::skip]
pub const FLA_GNORM_DECODE_BF16_HV16_V128: Binary = Binary { entry: "fla_gnorm_decode_bf16_hv16_v128", call: Code, block: [64, 1, 1], consts: &[("HAS_BIAS", 0), ("HAS_Z", 1), ("IS_RMS_NORM", 1), ("N", 128), ("NORM_BEFORE_GATE", 1), ("ROWS_PER_BLOCK", 1), ("stride_x_row", 2048), ("stride_y_row", 2048), ("stride_z_row", 6176)], tune: &[("BLOCK_N", 128)], texts: &[("ACTIVATION", "\"silu\"")], picks: &[], masks: &[],
    params: &[by(16, p("X", PtrTo(bf16))), by(16, p("Y", PtrTo(bf16))), by(16, p("W", PtrTo(f32))), by(16, p("Z", PtrTo(bf16))), by(16, p("Rstd", PtrTo(f32))), p("M", I32), p("eps", F32Bits), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `fla_gnorm_rows_bf16_v128_rpb1`.
// Not asked: B null, Mean null.
#[rustfmt::skip]
pub const FLA_GNORM_ROWS_BF16_V128_RPB1: Binary = Binary { entry: "fla_gnorm_rows_bf16_v128_rpb1", call: Code, block: [64, 1, 1], consts: &[("HAS_BIAS", 0), ("HAS_Z", 1), ("IS_RMS_NORM", 1), ("N", 128), ("NORM_BEFORE_GATE", 1), ("ROWS_PER_BLOCK", 1), ("stride_x_row", 128), ("stride_y_row", 128), ("stride_z_row", 128)], tune: &[("BLOCK_N", 128)], texts: &[("ACTIVATION", "\"silu\"")], picks: &[], masks: &[],
    params: &[by(16, p("X", PtrTo(bf16))), by(16, p("Y", PtrTo(bf16))), by(16, p("W", PtrTo(bf16))), by(16, p("Z", PtrTo(bf16))), by(16, p("Rstd", PtrTo(f32))), by(16, p("M", I32)), p("eps", F32Bits), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `fla_gnorm_rows_bf16_v128_rpb2`.
// Not asked: B null, Mean null.
#[rustfmt::skip]
pub const FLA_GNORM_ROWS_BF16_V128_RPB2: Binary = Binary { entry: "fla_gnorm_rows_bf16_v128_rpb2", call: Code, block: [64, 1, 1], consts: &[("HAS_BIAS", 0), ("HAS_Z", 1), ("IS_RMS_NORM", 1), ("N", 128), ("NORM_BEFORE_GATE", 1), ("ROWS_PER_BLOCK", 2), ("stride_x_row", 128), ("stride_y_row", 128), ("stride_z_row", 128)], tune: &[("BLOCK_N", 128)], texts: &[("ACTIVATION", "\"silu\"")], picks: &[], masks: &[],
    params: &[by(16, p("X", PtrTo(bf16))), by(16, p("Y", PtrTo(bf16))), by(16, p("W", PtrTo(bf16))), by(16, p("Z", PtrTo(bf16))), by(16, p("Rstd", PtrTo(f32))), by(16, p("M", I32)), p("eps", F32Bits), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `fla_gnorm_rows_bf16_v128_rpb4`.
// Not asked: B null, Mean null.
#[rustfmt::skip]
pub const FLA_GNORM_ROWS_BF16_V128_RPB4: Binary = Binary { entry: "fla_gnorm_rows_bf16_v128_rpb4", call: Code, block: [64, 1, 1], consts: &[("HAS_BIAS", 0), ("HAS_Z", 1), ("IS_RMS_NORM", 1), ("N", 128), ("NORM_BEFORE_GATE", 1), ("ROWS_PER_BLOCK", 4), ("stride_x_row", 128), ("stride_y_row", 128), ("stride_z_row", 128)], tune: &[("BLOCK_N", 128)], texts: &[("ACTIVATION", "\"silu\"")], picks: &[], masks: &[],
    params: &[by(16, p("X", PtrTo(bf16))), by(16, p("Y", PtrTo(bf16))), by(16, p("W", PtrTo(bf16))), by(16, p("Z", PtrTo(bf16))), by(16, p("Rstd", PtrTo(f32))), by(16, p("M", I32)), p("eps", F32Bits), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `gate_mul_bf16_qh8_d256`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const GATE_MUL_BF16_QH8_D256: Binary = Binary { entry: "gate_mul_bf16_qh8_d256", call: Code, block: [256, 1, 1], consts: &[("CORAL_QH", 8), ("CORAL_D", 256), ("CORAL_ROW", 4608)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(2, p("attn", Ptr)), by(2, p("qkv", Ptr)), by(2, p("out", Ptr)), p("rows", I64)], structs: &[] };
/// `gather_rows_i64_b256`.
#[rustfmt::skip]
pub const GATHER_ROWS_I64_B256: Binary = Binary { entry: "gather_rows_i64_b256", call: Code, block: [256, 1, 1], consts: &[("BLOCK", 256)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("table", PtrTo(i64))), by(16, p("ids", PtrTo(i32))), by(16, p("out", PtrTo(i64))), p("rows", I64), p("W", I64), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `gdn_chunk_o_bf16_hv16_k128_bt64`.
#[rustfmt::skip]
pub const GDN_CHUNK_O_BF16_HV16_K128_BT64: Binary = Binary { entry: "gdn_chunk_o_bf16_hv16_k128_bt64", call: Code, block: [128, 1, 1], consts: &[("BT", 64), ("BV", 32), ("H", 16), ("Hg", 8), ("IS_VARLEN", 1), ("K", 128), ("USE_G", 1), ("V", 128)], tune: &[("BK", 64)], texts: &[], picks: &[], masks: &[],
    params: &[by(16, r("q", PtrTo(bf16))), by(16, r("k", PtrTo(bf16))), by(16, r("v", PtrTo(bf16))), by(16, r("h", PtrTo(bf16))), by(16, r("g", PtrTo(f32))), by(16, r("o", PtrTo(bf16))), by(16, r("cu_seqlens", PtrTo(i32))), by(16, r("chunk_indices", PtrTo(i32))), p("scale", F32Bits), p("T", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `gdn_cumsum_f32_hv16_bt64`.
#[rustfmt::skip]
pub const GDN_CUMSUM_F32_HV16_BT64: Binary = Binary { entry: "gdn_cumsum_f32_hv16_bt64", call: Code, block: [64, 1, 1], consts: &[("B", 1), ("BT", 64), ("H", 16), ("HEAD_FIRST", 0), ("IS_VARLEN", 1), ("REVERSE", 0)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, r("s", PtrTo(f32))), by(16, r("o", PtrTo(f32))), by(16, r("cu_seqlens", PtrTo(i32))), by(16, r("chunk_indices", PtrTo(i32))), p("T", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `gdn_delta_h_bf16_hv16_k128_bt64`.
// Not asked: gk null.
#[rustfmt::skip]
pub const GDN_DELTA_H_BF16_HV16_K128_BT64: Binary = Binary { entry: "gdn_delta_h_bf16_hv16_k128_bt64", call: Code, block: [128, 1, 1], consts: &[("BT", 64), ("BV", 32), ("H", 16), ("Hg", 8), ("IS_VARLEN", 1), ("K", 128), ("SAVE_NEW_VALUE", 1), ("STORE_FINAL_STATE", 1), ("USE_EXP2", 0), ("USE_G", 1), ("USE_GK", 0), ("USE_INITIAL_STATE", 1), ("V", 128)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, r("k", PtrTo(bf16))), by(16, r("v", PtrTo(bf16))), by(16, r("w", PtrTo(bf16))), by(16, r("v_new", PtrTo(bf16))), by(16, r("g", PtrTo(f32))), by(16, r("h", PtrTo(bf16))), by(16, r("h0", PtrTo(f32))), by(16, r("ht", PtrTo(f32))), by(16, r("cu_seqlens", PtrTo(i32))), by(16, r("chunk_offsets", PtrTo(i64))), p("T", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `gdn_entry_zero_f32_hv16_k128`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const GDN_ENTRY_ZERO_F32_HV16_K128: Binary = Binary { entry: "gdn_entry_zero_f32_hv16_k128", call: Code, block: [256, 1, 1], consts: &[("CORAL_STATE", 262144), ("CORAL_HV", 16)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("state", Ptr)), by(8, p("entries", Ptr)), by(8, p("masked", Ptr)), by(4, p("cu", Ptr)), p("n", I64)], structs: &[] };
/// `gdn_kkt_bf16_hv16_k128_bt64`.
#[rustfmt::skip]
pub const GDN_KKT_BF16_HV16_K128_BT64: Binary = Binary { entry: "gdn_kkt_bf16_hv16_k128_bt64", call: Code, block: [256, 1, 1], consts: &[("BT", 64), ("CAST_DOT_TO_K_DTYPE", 0), ("H", 16), ("Hg", 8), ("IS_VARLEN", 1), ("K", 128), ("USE_G", 1)], tune: &[("BK", 32)], texts: &[], picks: &[], masks: &[],
    params: &[by(16, r("k", PtrTo(bf16))), by(16, r("beta", PtrTo(f32))), by(16, r("g", PtrTo(f32))), by(16, r("A", PtrTo(f32))), by(16, r("cu_seqlens", PtrTo(i32))), by(16, r("chunk_indices", PtrTo(i32))), p("T", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `gdn_post_conv_bf16_h8_hv16_k128`.
#[rustfmt::skip]
pub const GDN_POST_CONV_BF16_H8_HV16_K128: Binary = Binary { entry: "gdn_post_conv_bf16_h8_hv16_k128", call: Code, block: [256, 1, 1], consts: &[("APPLY_L2NORM", 1), ("BLOCK_T", 16), ("BV", 128), ("H", 8), ("HV", 16), ("K", 128), ("OUTPUT_G_EXP", 0), ("V", 128)], tune: &[("BK", 128)], texts: &[("L2NORM_EPS", "1e-06"), ("SOFTPLUS_THRESHOLD", "20.0")], picks: &[], masks: &[],
    params: &[by(16, r("mixed_qkv_ptr", PtrTo(bf16))), by(16, r("a_ptr", PtrTo(bf16))), by(16, r("b_ptr", PtrTo(bf16))), by(16, r("A_log_ptr", PtrTo(f32))), by(16, r("dt_bias_ptr", PtrTo(bf16))), by(16, r("q_ptr", PtrTo(bf16))), by(16, r("k_ptr", PtrTo(bf16))), by(16, r("v_ptr", PtrTo(bf16))), by(16, r("g_ptr", PtrTo(f32))), by(16, r("beta_ptr", PtrTo(f32))), by(16, p("stride_x_tok", I32)), by(16, p("stride_a_tok", I32)), by(16, p("stride_b_tok", I32)), by(16, p("stride_q_tok", I32)), by(16, p("stride_k_tok", I32)), by(16, p("stride_v_tok", I32)), p("L", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `gdn_post_conv_bf16_h8_hv16_k128_abf16`.
#[rustfmt::skip]
pub const GDN_POST_CONV_BF16_H8_HV16_K128_ABF16: Binary = Binary { entry: "gdn_post_conv_bf16_h8_hv16_k128_abf16", call: Code, block: [256, 1, 1], consts: &[("APPLY_L2NORM", 1), ("BLOCK_T", 16), ("BV", 128), ("H", 8), ("HV", 16), ("K", 128), ("OUTPUT_G_EXP", 0), ("V", 128)], tune: &[("BK", 128)], texts: &[("L2NORM_EPS", "1e-06"), ("SOFTPLUS_THRESHOLD", "20.0")], picks: &[], masks: &[],
    params: &[by(16, r("mixed_qkv_ptr", PtrTo(bf16))), by(16, r("a_ptr", PtrTo(bf16))), by(16, r("b_ptr", PtrTo(bf16))), by(16, r("A_log_ptr", PtrTo(bf16))), by(16, r("dt_bias_ptr", PtrTo(bf16))), by(16, r("q_ptr", PtrTo(bf16))), by(16, r("k_ptr", PtrTo(bf16))), by(16, r("v_ptr", PtrTo(bf16))), by(16, r("g_ptr", PtrTo(f32))), by(16, r("beta_ptr", PtrTo(f32))), by(16, p("stride_x_tok", I32)), by(16, p("stride_a_tok", I32)), by(16, p("stride_b_tok", I32)), by(16, p("stride_q_tok", I32)), by(16, p("stride_k_tok", I32)), by(16, p("stride_v_tok", I32)), p("L", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `gdn_solve_tril_hv16_bt64`.
#[rustfmt::skip]
pub const GDN_SOLVE_TRIL_HV16_BT64: Binary = Binary { entry: "gdn_solve_tril_hv16_bt64", call: Code, block: [128, 1, 1], consts: &[("BT", 64), ("H", 16), ("IS_VARLEN", 1), ("USE_TMA", 0)], tune: &[], texts: &[("DOT_PRECISION", "\"ieee\"")], picks: &[], masks: &[],
    params: &[by(16, r("A", PtrTo(f32))), by(16, r("Ai", PtrTo(bf16))), by(16, r("cu_seqlens", PtrTo(i32))), by(16, r("chunk_indices", PtrTo(i32))), p("T", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `gdn_state_gather_f32_hv16_k128`.
#[rustfmt::skip]
pub const GDN_STATE_GATHER_F32_HV16_K128: Binary = Binary { entry: "gdn_state_gather_f32_hv16_k128", call: Code, block: [256, 1, 1], consts: &[("CORAL_STATE", 262144), ("CORAL_SCATTER", 0)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("pool", PtrTo(f32))), by(16, p("buf", PtrTo(f32))), by(8, p("entries", PtrTo(i64))), p("seqs", I64)], structs: &[] };
/// `gdn_state_gather_f32_hv16_k128_i32`.
#[rustfmt::skip]
pub const GDN_STATE_GATHER_F32_HV16_K128_I32: Binary = Binary { entry: "gdn_state_gather_f32_hv16_k128_i32", call: Code, block: [256, 1, 1], consts: &[("CORAL_STATE", 262144), ("CORAL_SCATTER", 0)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("pool", PtrTo(f32))), by(16, p("buf", PtrTo(f32))), by(4, p("entries", PtrTo(i32))), p("seqs", I64)], structs: &[] };
/// `gdn_state_scatter_f32_hv16_k128`.
#[rustfmt::skip]
pub const GDN_STATE_SCATTER_F32_HV16_K128: Binary = Binary { entry: "gdn_state_scatter_f32_hv16_k128", call: Code, block: [256, 1, 1], consts: &[("CORAL_STATE", 262144), ("CORAL_SCATTER", 1)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("pool", PtrTo(f32))), by(16, p("buf", PtrTo(f32))), by(8, p("entries", PtrTo(i64))), p("seqs", I64)], structs: &[] };
/// `gdn_state_scatter_f32_hv16_k128_i32`.
#[rustfmt::skip]
pub const GDN_STATE_SCATTER_F32_HV16_K128_I32: Binary = Binary { entry: "gdn_state_scatter_f32_hv16_k128_i32", call: Code, block: [256, 1, 1], consts: &[("CORAL_STATE", 262144), ("CORAL_SCATTER", 1)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("pool", PtrTo(f32))), by(16, p("buf", PtrTo(f32))), by(4, p("entries", PtrTo(i32))), p("seqs", I64)], structs: &[] };
/// `gdn_wy_bf16_hv16_k128_bt64`.
#[rustfmt::skip]
pub const GDN_WY_BF16_HV16_K128_BT64: Binary = Binary { entry: "gdn_wy_bf16_hv16_k128_bt64", call: Code, block: [256, 1, 1], consts: &[("BT", 64), ("BV", 64), ("H", 16), ("Hg", 8), ("IS_VARLEN", 1), ("K", 128), ("V", 128)], tune: &[("BK", 64)], texts: &[], picks: &[], masks: &[],
    params: &[by(16, r("k", PtrTo(bf16))), by(16, r("v", PtrTo(bf16))), by(16, r("beta", PtrTo(f32))), by(16, r("w", PtrTo(bf16))), by(16, r("u", PtrTo(bf16))), by(16, r("A", PtrTo(bf16))), by(16, r("g", PtrTo(f32))), by(16, r("cu_seqlens", PtrTo(i32))), by(16, r("chunk_indices", PtrTo(i32))), p("T", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `gdn_z_compact_bf16_hv16_v128`.
#[rustfmt::skip]
pub const GDN_Z_COMPACT_BF16_HV16_V128: Binary = Binary { entry: "gdn_z_compact_bf16_hv16_v128", call: Code, block: [256, 1, 1], consts: &[("CORAL_W", 2048), ("stride_src_row", 6176)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(2, p("src", PtrTo(bf16))), by(2, p("dst", PtrTo(bf16))), p("rows", I64)], structs: &[] };
/// `guard_argmax`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const GUARD_ARGMAX: Binary = Binary { entry: "guard_argmax", call: Code, block: [1024, 1, 1], consts: &[("CORAL_V", 248320)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(2, p("logits", Ptr)), by(8, p("picks", Ptr)), by(4, p("err", Ptr)), p("rows", I64)], structs: &[] };
/// `guard_topk`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const GUARD_TOPK: Binary = Binary { entry: "guard_topk", call: Code, block: [64, 1, 1], consts: &[("CORAL_E", 256), ("CORAL_K", 8), ("CORAL_STRIDE", 769)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(2, p("r", Ptr)), by(4, p("idx", Ptr)), by(4, p("err", Ptr)), p("rows", I64)], structs: &[] };
/// `head_rows_bf16`.
#[rustfmt::skip]
pub const HEAD_ROWS_BF16: Binary = Binary { entry: "head_rows_bf16", call: Code, block: [256, 1, 1], consts: &[("ROWS_MOST", 16777215)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(4, p("tok", PtrTo(i32))), by(16, p("table", PtrTo(bf16))), by(16, p("out", PtrTo(bf16))), by(4, p("err", PtrTo(u32))), p("rows", I64), p("n", I64), p("vocab", I64)], structs: &[] };
/// `ids_compare`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const IDS_COMPARE: Binary = Binary { entry: "ids_compare", call: Code, block: [64, 1, 1], consts: &[("CORAL_PER", 320), ("CORAL_WORLD", 2)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(2, p("ids", Ptr)), by(4, p("err", Ptr)), p("rows", I64)], structs: &[] };
/// `ids_compare_per32`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const IDS_COMPARE_PER32: Binary = Binary { entry: "ids_compare_per32", call: Code, block: [64, 1, 1], consts: &[("CORAL_PER", 32), ("CORAL_WORLD", 2)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(2, p("ids", Ptr)), by(4, p("err", Ptr)), p("rows", I64)], structs: &[] };
/// `ids_pack_bf16`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const IDS_PACK_BF16: Binary = Binary { entry: "ids_pack_bf16", call: Code, block: [320, 1, 1], consts: &[("CORAL_K", 8), ("CORAL_PER", 320), ("CORAL_WORLD", 2)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(4, p("ids", Ptr)), by(2, p("out", Ptr)), p("rows", I64), p("rank", I32)], structs: &[] };
/// `ids_pack_bf16_per32`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const IDS_PACK_BF16_PER32: Binary = Binary { entry: "ids_pack_bf16_per32", call: Code, block: [32, 1, 1], consts: &[("CORAL_K", 8), ("CORAL_PER", 32), ("CORAL_WORLD", 2)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(4, p("ids", Ptr)), by(2, p("out", Ptr)), p("rows", I64), p("rank", I32)], structs: &[] };
/// `ind_02bb28e7`.
#[rustfmt::skip]
pub const IND_02BB28E7: Binary = Binary { entry: "ind_02bb28e7", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 4096), ("KV_HEADS", 8), ("HEAD", 128), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, p("in_ptr2", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_07bf9ff7`.
#[rustfmt::skip]
pub const IND_07BF9FF7: Binary = Binary { entry: "ind_07bf9ff7", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 2048), ("XBLOCK", 2)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, r("in_ptr2", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), by(16, p("out_ptr2", PtrTo(bf16))), by(16, p("out_ptr3", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_172c63c5`.
#[rustfmt::skip]
pub const IND_172C63C5: Binary = Binary { entry: "ind_172c63c5", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 2048), ("XBLOCK", 1)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_out_ptr0", PtrTo(bf16))), by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, r("in_ptr2", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), p("err_ptr", PtrTo(i32)), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_18337a41`.
#[rustfmt::skip]
pub const IND_18337A41: Binary = Binary { entry: "ind_18337a41", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 4096), ("XBLOCK", 1), ("WIDTH", 4096), ("EPS_NUM", 1), ("EPS_DEN", 100000), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_1a0fd7a7`.
#[rustfmt::skip]
pub const IND_1A0FD7A7: Binary = Binary { entry: "ind_1a0fd7a7", call: Code, block: [256, 1, 1], consts: &[("R0_BLOCK", 1024), ("XBLOCK", 1)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("in_ptr2", PtrTo(bf16))), by(16, r("in_ptr3", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(f32))), by(16, p("out_ptr2", PtrTo(bf16))), p("err_ptr", PtrTo(i32)), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_1b2c1180`.
#[rustfmt::skip]
pub const IND_1B2C1180: Binary = Binary { entry: "ind_1b2c1180", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 4096)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(i32))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_1cf6d850`.
#[rustfmt::skip]
pub const IND_1CF6D850: Binary = Binary { entry: "ind_1cf6d850", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 1024)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(f32))), by(16, r("in_ptr2", PtrTo(bf16))), by(16, r("in_ptr3", PtrTo(bf16))), by(16, r("in_ptr4", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_1fbd4e9c`.
#[rustfmt::skip]
pub const IND_1FBD4E9C: Binary = Binary { entry: "ind_1fbd4e9c", call: Code, block: [256, 1, 1], consts: &[("R0_BLOCK", 1024), ("XBLOCK", 1), ("WIDTH", 5376), ("EPS_NUM", 1), ("EPS_DEN", 1000000), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, r("in_ptr2", PtrTo(bf16))), by(16, p("in_ptr3", PtrTo(bf16))), by(16, r("in_ptr4", PtrTo(bf16))), by(16, r("in_ptr5", PtrTo(bf16))), by(16, p("out_ptr2", PtrTo(f32))), by(16, p("out_ptr3", PtrTo(bf16))), by(16, p("out_ptr5", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_267af156`.
#[rustfmt::skip]
pub const IND_267AF156: Binary = Binary { entry: "ind_267af156", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 4096), ("WIDTH", 14336), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_26fedc48`.
#[rustfmt::skip]
pub const IND_26FEDC48: Binary = Binary { entry: "ind_26fedc48", call: Code, block: [256, 1, 1], consts: &[("R0_BLOCK", 1024), ("XBLOCK", 1)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("in_ptr2", PtrTo(bf16))), by(16, p("in_ptr3", PtrTo(f32))), by(16, r("in_ptr4", PtrTo(bf16))), by(16, p("in_ptr5", PtrTo(bf16))), by(16, r("in_ptr6", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(f32))), by(16, p("out_ptr2", PtrTo(bf16))), by(16, p("out_ptr4", PtrTo(bf16))), p("err_ptr", PtrTo(i32)), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_2e2abe9d`.
#[rustfmt::skip]
pub const IND_2E2ABE9D: Binary = Binary { entry: "ind_2e2abe9d", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 4096), ("WIDTH", 4304), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_2e3ec014`.
#[rustfmt::skip]
pub const IND_2E3EC014: Binary = Binary { entry: "ind_2e3ec014", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 2048), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(i32))), by(16, p("in_ptr1", PtrTo(i32))), by(16, p("in_ptr2", PtrTo(i64))), by(16, p("in_ptr3", PtrTo(i32))), by(16, p("out_ptr0", PtrTo(i32))), p("ks0", I64), p("ks1", I64), p("xnumel", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_3856dfad`.
#[rustfmt::skip]
pub const IND_3856DFAD: Binary = Binary { entry: "ind_3856dfad", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 512)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(f32))), by(16, r("in_ptr2", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_3c1397af`.
#[rustfmt::skip]
pub const IND_3C1397AF: Binary = Binary { entry: "ind_3c1397af", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 2048), ("XBLOCK", 2)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), by(16, p("out_ptr2", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_3ecb872d`.
#[rustfmt::skip]
pub const IND_3ECB872D: Binary = Binary { entry: "ind_3ecb872d", call: Code, block: [512, 1, 1], consts: &[("XBLOCK", 256)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("out_ptr0", PtrTo(bf16))), p("ks0", I64), p("xnumel", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_4aa7c4f3`.
#[rustfmt::skip]
pub const IND_4AA7C4F3: Binary = Binary { entry: "ind_4aa7c4f3", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 1024)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_out_ptr0", PtrTo(bf16))), by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_56b0e755`.
#[rustfmt::skip]
pub const IND_56B0E755: Binary = Binary { entry: "ind_56b0e755", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 512)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_5727e995`.
#[rustfmt::skip]
pub const IND_5727E995: Binary = Binary { entry: "ind_5727e995", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 4096), ("XBLOCK", 1), ("WIDTH", 4096), ("EPS_NUM", 1), ("EPS_DEN", 100000), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, r("in_ptr2", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), by(16, p("out_ptr2", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_5e0a4a05`.
#[rustfmt::skip]
pub const IND_5E0A4A05: Binary = Binary { entry: "ind_5e0a4a05", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 256), ("SIDE", 16), ("BLOCK", 4), ("WIDTH", 1152)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, r("in_ptr0", PtrTo(bf16))), by(16, r("out_ptr1", PtrTo(bf16))), by(16, p("xnumel", I32)), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_60f5c213`.
#[rustfmt::skip]
pub const IND_60F5C213: Binary = Binary { entry: "ind_60f5c213", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 2048), ("XBLOCK", 2)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_out_ptr0", PtrTo(bf16))), by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, r("in_ptr2", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_6d55453e`.
#[rustfmt::skip]
pub const IND_6D55453E: Binary = Binary { entry: "ind_6d55453e", call: Code, block: [256, 1, 1], consts: &[("R0_BLOCK", 128), ("XBLOCK", 4), ("WIDTH", 1152), ("EPS_NUM", 1), ("EPS_DEN", 1000000), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, r("in_ptr2", PtrTo(bf16))), by(16, r("in_ptr3", PtrTo(bf16))), by(16, r("in_ptr4", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("out_ptr3", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_700acef5`.
#[rustfmt::skip]
pub const IND_700ACEF5: Binary = Binary { entry: "ind_700acef5", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 1024)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), p("ks0", I64), p("ks1", I64), p("xnumel", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_73e39e03`.
#[rustfmt::skip]
pub const IND_73E39E03: Binary = Binary { entry: "ind_73e39e03", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 2048), ("XBLOCK", 2)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, r("in_ptr2", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), by(16, p("out_ptr2", PtrTo(bf16))), by(16, p("out_ptr3", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_8111ec2b`.
#[rustfmt::skip]
pub const IND_8111EC2B: Binary = Binary { entry: "ind_8111ec2b", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 1024)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_835fd1eb`.
#[rustfmt::skip]
pub const IND_835FD1EB: Binary = Binary { entry: "ind_835fd1eb", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 8192), ("KV_HEADS", 4), ("HEAD", 128), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, p("in_ptr2", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_86034d73`.
#[rustfmt::skip]
pub const IND_86034D73: Binary = Binary { entry: "ind_86034d73", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 4096), ("XBLOCK", 1), ("WIDTH", 4096), ("EPS_NUM", 1), ("EPS_DEN", 100000), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_8694c5e8`.
#[rustfmt::skip]
pub const IND_8694C5E8: Binary = Binary { entry: "ind_8694c5e8", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 64), ("XBLOCK", 64), ("HEADS", 16), ("KV_HEADS", 8), ("HEAD", 128), ("TABLE_ROWS", 131072), ("EPS_NUM", 1), ("EPS_DEN", 1000000), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("in_ptr2", PtrTo(i64))), by(16, r("in_ptr3", PtrTo(bf16))), by(16, r("in_ptr4", PtrTo(bf16))), by(16, r("out_ptr1", PtrTo(bf16))), by(16, r("out_ptr3", PtrTo(bf16))), by(16, p("xnumel_0", I32)), p("xnumel_1", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_8936fe52`.
#[rustfmt::skip]
pub const IND_8936FE52: Binary = Binary { entry: "ind_8936fe52", call: Code, block: [1024, 1, 1], consts: &[("R0_BLOCK", 16384), ("XBLOCK", 1), ("ROWS_OF_HEAD", 32000), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_out_ptr0", PtrTo(i64))), by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(i32))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_8f5b9a4e`.
#[rustfmt::skip]
pub const IND_8F5B9A4E: Binary = Binary { entry: "ind_8f5b9a4e", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 2048), ("XBLOCK", 2)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, p("in_ptr2", PtrTo(bf16))), by(16, r("in_ptr3", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), by(16, p("out_ptr2", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_90e4a098`.
#[rustfmt::skip]
pub const IND_90E4A098: Binary = Binary { entry: "ind_90e4a098", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 2048), ("XBLOCK", 2)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, p("in_ptr2", PtrTo(bf16))), by(16, r("in_ptr3", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), by(16, p("out_ptr2", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_94397b21`.
#[rustfmt::skip]
pub const IND_94397B21: Binary = Binary { entry: "ind_94397b21", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 4096), ("XBLOCK", 1), ("WIDTH", 4096), ("VOCAB", 128256), ("EPS_NUM", 1), ("EPS_DEN", 100000), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(i32))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, r("in_ptr2", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_9d66af79`.
#[rustfmt::skip]
pub const IND_9D66AF79: Binary = Binary { entry: "ind_9d66af79", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 2048), ("XBLOCK", 2)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, p("in_ptr2", PtrTo(bf16))), by(16, r("in_ptr3", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), by(16, p("out_ptr2", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_9d6d4e4b`.
#[rustfmt::skip]
pub const IND_9D6D4E4B: Binary = Binary { entry: "ind_9d6d4e4b", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 8192)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(i32))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_a100ecff`.
#[rustfmt::skip]
pub const IND_A100ECFF: Binary = Binary { entry: "ind_a100ecff", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 256), ("XBLOCK", 8)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(f32))), by(16, p("out_ptr1", PtrTo(f32))), p("xnumel_0", I32), p("xnumel_1", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_a35afd45`.
#[rustfmt::skip]
pub const IND_A35AFD45: Binary = Binary { entry: "ind_a35afd45", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 4096), ("WIDTH", 5376), ("SCALE_Q16", 4816896), ("INDEX_MOST", 2147483647), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(i32))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, p("in_ptr2", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), p("ks0", I64), p("ks1", I64), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_b344cc49`.
#[rustfmt::skip]
pub const IND_B344CC49: Binary = Binary { entry: "ind_b344cc49", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 4096), ("WIDTH", 1152), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_b7dc15ae`.
#[rustfmt::skip]
pub const IND_B7DC15AE: Binary = Binary { entry: "ind_b7dc15ae", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 2048), ("XBLOCK", 1)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_out_ptr0", PtrTo(bf16))), by(16, r("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), p("err_ptr", PtrTo(i32)), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_c66c7414`.
#[rustfmt::skip]
pub const IND_C66C7414: Binary = Binary { entry: "ind_c66c7414", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 8192)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(f32))), by(16, r("in_ptr2", PtrTo(bf16))), by(16, r("in_ptr3", PtrTo(bf16))), by(16, r("in_ptr4", PtrTo(bf16))), by(16, r("in_ptr5", PtrTo(f32))), by(16, r("in_ptr6", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), by(16, p("out_ptr2", PtrTo(bf16))), by(16, p("out_ptr3", PtrTo(bf16))), by(16, p("xnumel_0", I32)), by(16, p("xnumel_1", I32)), by(16, p("xnumel_2", I32)), by(16, p("xnumel_3", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_d4728f66`.
#[rustfmt::skip]
pub const IND_D4728F66: Binary = Binary { entry: "ind_d4728f66", call: Code, block: [256, 1, 1], consts: &[("R0_BLOCK", 1024), ("XBLOCK", 1)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("in_ptr2", PtrTo(bf16))), by(16, p("in_ptr3", PtrTo(f32))), by(16, r("in_ptr4", PtrTo(bf16))), by(16, p("in_ptr5", PtrTo(bf16))), by(16, r("in_ptr6", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(f32))), by(16, p("out_ptr3", PtrTo(bf16))), p("err_ptr", PtrTo(i32)), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_d4ae164f`.
#[rustfmt::skip]
pub const IND_D4AE164F: Binary = Binary { entry: "ind_d4ae164f", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 4096)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(f32))), by(16, r("in_ptr2", PtrTo(bf16))), by(16, r("in_ptr3", PtrTo(bf16))), by(16, r("in_ptr4", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_d950b47b`.
#[rustfmt::skip]
pub const IND_D950B47B: Binary = Binary { entry: "ind_d950b47b", call: Code, block: [512, 1, 1], consts: &[("XBLOCK", 2048), ("CHANNELS", 3), ("GRID", 64), ("PATCH", 14)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, r("in_ptr0", PtrTo(u8))), by(16, r("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_d9b32a69`.
#[rustfmt::skip]
pub const IND_D9B32A69: Binary = Binary { entry: "ind_d9b32a69", call: Code, block: [64, 1, 1], consts: &[("XBLOCK", 256)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("out_ptr0", PtrTo(bf16))), p("ks0", I64), p("xnumel", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_da55bf16`.
#[rustfmt::skip]
pub const IND_DA55BF16: Binary = Binary { entry: "ind_da55bf16", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 1024), ("WIDTH", 7168), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_e0025047`.
#[rustfmt::skip]
pub const IND_E0025047: Binary = Binary { entry: "ind_e0025047", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 1024)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, p("in_ptr2", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), by(16, r("out_ptr3", PtrTo(bf16))), p("ks0", I64), by(16, p("xnumel_0", I32)), by(16, p("xnumel_1", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_e15bcaed`.
#[rustfmt::skip]
pub const IND_E15BCAED: Binary = Binary { entry: "ind_e15bcaed", call: Code, block: [512, 1, 1], consts: &[("XBLOCK", 2048)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("in_ptr1", PtrTo(bf16))), by(16, p("in_ptr2", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), by(16, p("out_ptr3", PtrTo(bf16))), p("ks0", I64), by(16, p("xnumel_0", I32)), by(16, p("xnumel_1", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_e8dd7a8e`.
#[rustfmt::skip]
pub const IND_E8DD7A8E: Binary = Binary { entry: "ind_e8dd7a8e", call: Code, block: [256, 1, 1], consts: &[("R0_BLOCK", 1024), ("XBLOCK", 1), ("WIDTH", 5376), ("EPS_NUM", 1), ("EPS_DEN", 1000000), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("in_ptr2", PtrTo(bf16))), by(16, r("in_ptr3", PtrTo(bf16))), by(16, p("out_ptr2", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_efc71619`.
#[rustfmt::skip]
pub const IND_EFC71619: Binary = Binary { entry: "ind_efc71619", call: Code, block: [512, 1, 1], consts: &[("XBLOCK", 2048)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_out_ptr0", PtrTo(bf16))), by(16, p("in_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_f0484978`.
#[rustfmt::skip]
pub const IND_F0484978: Binary = Binary { entry: "ind_f0484978", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 512)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(f32))), by(16, r("in_ptr2", PtrTo(bf16))), by(16, p("out_ptr0", PtrTo(bf16))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_f6acc0c1`.
#[rustfmt::skip]
pub const IND_F6ACC0C1: Binary = Binary { entry: "ind_f6acc0c1", call: Code, block: [512, 1, 1], consts: &[("R0_BLOCK", 2048), ("XBLOCK", 2), ("WIDTH", 1152), ("EPS_NUM", 1), ("EPS_DEN", 1000000), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(bf16))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, p("out_ptr1", PtrTo(bf16))), p("xnumel", I32), by(16, p("r0_numel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_f6b4122a`.
#[rustfmt::skip]
pub const IND_F6B4122A: Binary = Binary { entry: "ind_f6b4122a", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 8192), ("WORDS", 2048), ("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(i32))), by(16, p("in_ptr1", PtrTo(i32))), by(16, p("in_ptr2", PtrTo(i32))), by(16, p("out_ptr0", PtrTo(i32))), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `ind_fb6390eb`.
#[rustfmt::skip]
pub const IND_FB6390EB: Binary = Binary { entry: "ind_fb6390eb", call: Code, block: [256, 1, 1], consts: &[("XBLOCK", 1024)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in_ptr0", PtrTo(i64))), by(16, r("in_ptr1", PtrTo(bf16))), by(16, r("out_ptr0", PtrTo(bf16))), by(16, r("out_ptr1", PtrTo(bf16))), p("ks0", I64), by(16, p("xnumel", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `kv_write_bf16_kvh1_d256_p64`.
// Not asked: k_scale null, v_scale null.
#[rustfmt::skip]
pub const KV_WRITE_BF16_KVH1_D256_P64: Binary = Binary { entry: "kv_write_bf16_kvh1_d256_p64", call: Code, block: [512, 1, 1], consts: &[("FP8_KV_CACHE", 0), ("INTERLEAVED_V_PACK_FACTOR", 0), ("TILE_SIZE", 256), ("USE_HEAD_MAJOR_LAYOUT", 0), ("block_size", 64), ("head_size", 256), ("num_heads", 1)], tune: &[("x", 1)], texts: &[], picks: &[], masks: &[],
    params: &[by(16, r("key_ptr", PtrTo(bf16))), by(16, r("value_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("slot_mapping_ptr", PtrTo(i64))), by(16, p("key_stride", I64)), by(16, p("value_stride", I64)), by(16, p("block_stride", I64)), by(16, p("head_stride", I64)), by(16, p("dim_stride_k", I64)), by(16, p("dim_stride_v", I64)), by(16, p("page_stride", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `kv_write_bf16_kvh4_d128_p16`.
// Not asked: k_scale null, v_scale null.
#[rustfmt::skip]
pub const KV_WRITE_BF16_KVH4_D128_P16: Binary = Binary { entry: "kv_write_bf16_kvh4_d128_p16", call: Code, block: [512, 1, 1], consts: &[("FP8_KV_CACHE", 0), ("INTERLEAVED_V_PACK_FACTOR", 0), ("TILE_SIZE", 512), ("USE_HEAD_MAJOR_LAYOUT", 0), ("block_size", 16), ("head_size", 128), ("num_heads", 4), ("ROWS_MOST", 16384)], tune: &[("x", 1)], texts: &[], picks: &[], masks: &[],
    params: &[by(16, r("key_ptr", PtrTo(bf16))), by(16, r("value_ptr", PtrTo(bf16))), by(16, p("key_cache_ptr", PtrTo(bf16))), by(16, p("value_cache_ptr", PtrTo(bf16))), by(16, p("slot_mapping_ptr", PtrTo(i64))), by(16, p("key_stride", I64)), by(16, p("value_stride", I64)), by(16, p("block_stride", I64)), by(16, p("head_stride", I64)), by(16, p("dim_stride_k", I64)), by(16, p("dim_stride_v", I64)), by(16, p("page_stride", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `kv_write_bf16_kvh8_d128_p16`.
// Not asked: k_scale null, v_scale null.
#[rustfmt::skip]
pub const KV_WRITE_BF16_KVH8_D128_P16: Binary = Binary { entry: "kv_write_bf16_kvh8_d128_p16", call: Code, block: [512, 1, 1], consts: &[("FP8_KV_CACHE", 0), ("INTERLEAVED_V_PACK_FACTOR", 0), ("TILE_SIZE", 1024), ("USE_HEAD_MAJOR_LAYOUT", 0), ("block_size", 16), ("head_size", 128), ("num_heads", 8), ("ROWS_MOST", 16384)], tune: &[("x", 1)], texts: &[], picks: &[], masks: &[],
    params: &[by(16, r("key_ptr", PtrTo(bf16))), by(16, r("value_ptr", PtrTo(bf16))), by(16, p("key_cache_ptr", PtrTo(bf16))), by(16, p("value_cache_ptr", PtrTo(bf16))), by(16, p("slot_mapping_ptr", PtrTo(i64))), by(16, p("key_stride", I64)), by(16, p("value_stride", I64)), by(16, p("block_stride", I64)), by(16, p("head_stride", I64)), by(16, p("dim_stride_k", I64)), by(16, p("dim_stride_v", I64)), by(16, p("page_stride", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `last_pages`.
#[rustfmt::skip]
pub const LAST_PAGES: Binary = Binary { entry: "last_pages", call: Code, block: [128, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(4, p("table", PtrTo(i32))), by(4, p("lens", PtrTo(i32))), by(4, p("first", PtrTo(i32))), by(4, p("starts", PtrTo(i32))), by(4, p("view", PtrTo(i32))), by(4, p("seen", PtrTo(i32))), by(2, p("out", PtrTo(bf16))), p("requests", I32), p("table_row", I32), p("row", I32), p("page", I32), p("width", I32)], structs: &[] };
/// `logits_permute_bf16_w2_vh124160`.
#[rustfmt::skip]
pub const LOGITS_PERMUTE_BF16_W2_VH124160: Binary = Binary { entry: "logits_permute_bf16_w2_vh124160", call: Code, block: [256, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in", PtrTo(bf16))), by(16, p("out", PtrTo(bf16))), p("rows", I64), p("vh", I64), p("world", I64)], structs: &[] };
/// `logits_permute_bf16_w2_vh131104`.
#[rustfmt::skip]
pub const LOGITS_PERMUTE_BF16_W2_VH131104: Binary = Binary { entry: "logits_permute_bf16_w2_vh131104", call: Code, block: [256, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in", PtrTo(bf16))), by(16, p("out", PtrTo(bf16))), p("rows", I64), p("vh", I64), p("world", I64)], structs: &[] };
/// `logits_permute_bf16_w2_vh64128`.
#[rustfmt::skip]
pub const LOGITS_PERMUTE_BF16_W2_VH64128: Binary = Binary { entry: "logits_permute_bf16_w2_vh64128", call: Code, block: [256, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("in", PtrTo(bf16))), by(16, p("out", PtrTo(bf16))), p("rows", I64), p("vh", I64), p("world", I64)], structs: &[] };
/// `mfma_probe_bf16_16x16x16`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const MFMA_PROBE_BF16_16X16X16: Binary = Binary { entry: "mfma_probe_bf16_16x16x16", call: Code, block: [64, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(8, p("a", Ptr)), by(8, p("b", Ptr)), by(16, p("c", Ptr)), p("steps", I32)], structs: &[] };
/// `mfma_probe_bf16_32x32x8`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const MFMA_PROBE_BF16_32X32X8: Binary = Binary { entry: "mfma_probe_bf16_32x32x8", call: Code, block: [64, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(8, p("a", Ptr)), by(8, p("b", Ptr)), by(64, p("c", Ptr)), p("steps", I32)], structs: &[] };
/// `moe_topk_bf16_e256_k8`.
#[rustfmt::skip]
pub const MOE_TOPK_BF16_E256_K8: Binary = Binary { entry: "moe_topk_bf16_e256_k8", call: Code, block: [64, 1, 1], consts: &[("CHECK", 1), ("E", 256), ("R_BYTES", 2), ("TOPK", 8)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("r", PtrTo(bf16))), by(16, p("idx", PtrTo(i32))), by(16, p("wt", PtrTo(f32))), by(16, p("err", PtrTo(i32))), p("stride_r", I64), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `pfx_fwd_bf16_qh16_kvh4_d128_p16`.
// Not asked: IN_PRECISION null, sink_ptr null.
#[rustfmt::skip]
pub const PFX_FWD_BF16_QH16_KVH4_D128_P16: Binary = Binary { entry: "pfx_fwd_bf16_qh16_kvh4_d128_p16", call: Code, block: [256, 1, 1], consts: &[("BLOCK_DMODEL", 128), ("BLOCK_M", 128), ("CAUSAL", 1), ("INTERLEAVED_V_PACK_FACTOR", 0), ("KV_FROM_CACHE", 1), ("MAX_CTX_LEN", 0), ("MAX_Q_LEN", 0), ("PHYSICAL_BLOCK_SIZE", 16), ("SKIP_DECODE", 0), ("SLIDING_WINDOW", 0), ("USE_FP8", 0), ("USE_SINKS", 0), ("num_queries_per_kv", 4), ("stride_b_loc_s", 1), ("stride_k_cache_bl", 512), ("stride_k_cache_x", 1), ("stride_kd", 1), ("stride_od", 1), ("stride_qd", 1), ("stride_v_cache_d", 1), ("stride_vd", 1), ("x", 8)], tune: &[("BLOCK_DMODEL_PADDED", 128), ("BLOCK_N", 64), ("BLOCK_SIZE", 32), ("CTX_SKIP_ALIGN", 32), ("num_unroll_cache", 4), ("num_unroll_request", 1)], texts: &[("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &[],
    params: &[by(16, r("Q", PtrTo(bf16))), by(16, r("K", PtrTo(bf16))), by(16, r("V", PtrTo(bf16))), by(16, p("K_cache", PtrTo(bf16))), by(16, p("V_cache", PtrTo(bf16))), by(16, r("B_Loc", PtrTo(i32))), p("sm_scale", F32Bits), by(16, r("k_scale", PtrTo(f32))), by(16, r("v_scale", PtrTo(f32))), p("out_scale_inv", F32Bits), by(16, r("B_Start_Loc", PtrTo(i32))), by(16, r("B_Seqlen", PtrTo(i32))), by(16, r("Out", PtrTo(bf16))), p("stride_b_loc_b", I32), by(16, p("stride_qbs", I32)), by(16, p("stride_qh", I32)), by(16, p("stride_kbs", I32)), by(16, p("stride_kh", I32)), by(16, p("stride_vbs", I32)), by(16, p("stride_vh", I32)), by(16, p("stride_obs", I32)), by(16, p("stride_oh", I32)), by(16, p("stride_k_cache_bs", I32)), by(16, p("stride_k_cache_h", I32)), p("stride_k_cache_d", I32), by(16, p("stride_v_cache_bs", I32)), by(16, p("stride_v_cache_h", I32)), by(16, p("stride_v_cache_bl", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `pfx_fwd_bf16_qh16_kvh8_d128_p16`.
// Not asked: IN_PRECISION null, sink_ptr null.
#[rustfmt::skip]
pub const PFX_FWD_BF16_QH16_KVH8_D128_P16: Binary = Binary { entry: "pfx_fwd_bf16_qh16_kvh8_d128_p16", call: Code, block: [256, 1, 1], consts: &[("BLOCK_DMODEL", 128), ("BLOCK_M", 128), ("CAUSAL", 1), ("INTERLEAVED_V_PACK_FACTOR", 0), ("KV_FROM_CACHE", 1), ("MAX_CTX_LEN", 0), ("MAX_Q_LEN", 0), ("PHYSICAL_BLOCK_SIZE", 16), ("SKIP_DECODE", 0), ("SLIDING_WINDOW", 0), ("USE_FP8", 0), ("USE_SINKS", 0), ("num_queries_per_kv", 2), ("stride_b_loc_s", 1), ("stride_k_cache_bl", 1024), ("stride_k_cache_x", 1), ("stride_kd", 1), ("stride_od", 1), ("stride_qd", 1), ("stride_v_cache_d", 1), ("stride_vd", 1), ("x", 8)], tune: &[("BLOCK_DMODEL_PADDED", 128), ("BLOCK_N", 64), ("BLOCK_SIZE", 32), ("CTX_SKIP_ALIGN", 32), ("num_unroll_cache", 4), ("num_unroll_request", 1)], texts: &[("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &[],
    params: &[by(16, r("Q", PtrTo(bf16))), by(16, r("K", PtrTo(bf16))), by(16, r("V", PtrTo(bf16))), by(16, p("K_cache", PtrTo(bf16))), by(16, p("V_cache", PtrTo(bf16))), by(16, r("B_Loc", PtrTo(i32))), p("sm_scale", F32Bits), by(16, r("k_scale", PtrTo(f32))), by(16, r("v_scale", PtrTo(f32))), p("out_scale_inv", F32Bits), by(16, r("B_Start_Loc", PtrTo(i32))), by(16, r("B_Seqlen", PtrTo(i32))), by(16, r("Out", PtrTo(bf16))), p("stride_b_loc_b", I32), by(16, p("stride_qbs", I32)), by(16, p("stride_qh", I32)), by(16, p("stride_kbs", I32)), by(16, p("stride_kh", I32)), by(16, p("stride_vbs", I32)), by(16, p("stride_vh", I32)), by(16, p("stride_obs", I32)), by(16, p("stride_oh", I32)), by(16, p("stride_k_cache_bs", I32)), by(16, p("stride_k_cache_h", I32)), p("stride_k_cache_d", I32), by(16, p("stride_v_cache_bs", I32)), by(16, p("stride_v_cache_h", I32)), by(16, p("stride_v_cache_bl", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `pfx_fwd_bf16_qh16_kvh8_d128_p16_w1024`.
// Not asked: IN_PRECISION null, sink_ptr null.
#[rustfmt::skip]
pub const PFX_FWD_BF16_QH16_KVH8_D128_P16_W1024: Binary = Binary { entry: "pfx_fwd_bf16_qh16_kvh8_d128_p16_w1024", call: Code, block: [256, 1, 1], consts: &[("BLOCK_DMODEL", 128), ("BLOCK_M", 128), ("CAUSAL", 1), ("INTERLEAVED_V_PACK_FACTOR", 0), ("KV_FROM_CACHE", 1), ("MAX_CTX_LEN", 0), ("MAX_Q_LEN", 0), ("PHYSICAL_BLOCK_SIZE", 16), ("SKIP_DECODE", 0), ("SLIDING_WINDOW", 1024), ("USE_FP8", 0), ("USE_SINKS", 0), ("num_queries_per_kv", 2), ("stride_b_loc_s", 1), ("stride_k_cache_bl", 1024), ("stride_k_cache_x", 1), ("stride_kd", 1), ("stride_od", 1), ("stride_qd", 1), ("stride_v_cache_d", 1), ("stride_vd", 1), ("x", 8)], tune: &[("BLOCK_DMODEL_PADDED", 128), ("BLOCK_N", 64), ("BLOCK_SIZE", 32), ("CTX_SKIP_ALIGN", 32), ("num_unroll_cache", 4), ("num_unroll_request", 1)], texts: &[("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &[],
    params: &[by(16, r("Q", PtrTo(bf16))), by(16, r("K", PtrTo(bf16))), by(16, r("V", PtrTo(bf16))), by(16, p("K_cache", PtrTo(bf16))), by(16, p("V_cache", PtrTo(bf16))), by(16, r("B_Loc", PtrTo(i32))), p("sm_scale", F32Bits), by(16, r("k_scale", PtrTo(f32))), by(16, r("v_scale", PtrTo(f32))), p("out_scale_inv", F32Bits), by(16, r("B_Start_Loc", PtrTo(i32))), by(16, r("B_Seqlen", PtrTo(i32))), by(16, r("Out", PtrTo(bf16))), p("stride_b_loc_b", I32), by(16, p("stride_qbs", I32)), by(16, p("stride_qh", I32)), by(16, p("stride_kbs", I32)), by(16, p("stride_kh", I32)), by(16, p("stride_vbs", I32)), by(16, p("stride_vh", I32)), by(16, p("stride_obs", I32)), by(16, p("stride_oh", I32)), by(16, p("stride_k_cache_bs", I32)), by(16, p("stride_k_cache_h", I32)), p("stride_k_cache_d", I32), by(16, p("stride_v_cache_bs", I32)), by(16, p("stride_v_cache_h", I32)), by(16, p("stride_v_cache_bl", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `pfx_fwd_bf16_qh32_kvh8_d128_p16`.
// Not asked: IN_PRECISION null, sink_ptr null.
#[rustfmt::skip]
pub const PFX_FWD_BF16_QH32_KVH8_D128_P16: Binary = Binary { entry: "pfx_fwd_bf16_qh32_kvh8_d128_p16", call: Code, block: [256, 1, 1], consts: &[("BLOCK_DMODEL", 128), ("BLOCK_M", 128), ("CAUSAL", 1), ("INTERLEAVED_V_PACK_FACTOR", 0), ("KV_FROM_CACHE", 1), ("MAX_CTX_LEN", 0), ("MAX_Q_LEN", 0), ("PHYSICAL_BLOCK_SIZE", 16), ("SKIP_DECODE", 0), ("SLIDING_WINDOW", 0), ("USE_FP8", 0), ("USE_SINKS", 0), ("num_queries_per_kv", 4), ("stride_b_loc_s", 1), ("stride_k_cache_bl", 1024), ("stride_k_cache_x", 1), ("stride_kd", 1), ("stride_od", 1), ("stride_qd", 1), ("stride_v_cache_d", 1), ("stride_vd", 1), ("x", 8)], tune: &[("BLOCK_DMODEL_PADDED", 128), ("BLOCK_N", 64), ("BLOCK_SIZE", 32), ("CTX_SKIP_ALIGN", 32), ("num_unroll_cache", 4), ("num_unroll_request", 1)], texts: &[("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &[],
    params: &[by(16, r("Q", PtrTo(bf16))), by(16, r("K", PtrTo(bf16))), by(16, r("V", PtrTo(bf16))), by(16, p("K_cache", PtrTo(bf16))), by(16, p("V_cache", PtrTo(bf16))), by(16, r("B_Loc", PtrTo(i32))), p("sm_scale", F32Bits), by(16, r("k_scale", PtrTo(f32))), by(16, r("v_scale", PtrTo(f32))), p("out_scale_inv", F32Bits), by(16, r("B_Start_Loc", PtrTo(i32))), by(16, r("B_Seqlen", PtrTo(i32))), by(16, r("Out", PtrTo(bf16))), p("stride_b_loc_b", I32), by(16, p("stride_qbs", I32)), by(16, p("stride_qh", I32)), by(16, p("stride_kbs", I32)), by(16, p("stride_kh", I32)), by(16, p("stride_vbs", I32)), by(16, p("stride_vh", I32)), by(16, p("stride_obs", I32)), by(16, p("stride_oh", I32)), by(16, p("stride_k_cache_bs", I32)), by(16, p("stride_k_cache_h", I32)), p("stride_k_cache_d", I32), by(16, p("stride_v_cache_bs", I32)), by(16, p("stride_v_cache_h", I32)), by(16, p("stride_v_cache_bl", I32)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `prompts_parted`.
#[rustfmt::skip]
pub const PROMPTS_PARTED: Binary = Binary { entry: "prompts_parted", call: Code, block: [256, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(4, p("starts", PtrTo(i32))), by(4, p("lens", PtrTo(i32))), by(4, p("few", PtrTo(i32))), by(4, p("fast", PtrTo(i32))), by(4, p("full", PtrTo(i32))), by(4, p("places", PtrTo(i32))), p("requests", I32), p("rows", I32), p("most", I32), p("page", I32), p("room", I32)], structs: &[] };
/// `ranges_added`.
#[rustfmt::skip]
pub const RANGES_ADDED: Binary = Binary { entry: "ranges_added", call: Code, block: [256, 1, 1], consts: &[("BLOCK", 256)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(4, p("shares", PtrTo(f32))), by(2, p("y", PtrTo(bf16))), p("rows", I32), p("held", I32), p("M", I32), p("parts", I32)], structs: &[] };
/// `rmsnorm_bf16`.
#[rustfmt::skip]
pub const RMSNORM_BF16: Binary = Binary { entry: "rmsnorm_bf16", call: Code, block: [256, 1, 1], consts: &[("CORAL_ADD", 0), ("CORAL_RESID_F32", 0), ("ROWS_MOST", 16777215)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("x", PtrTo(bf16))), by(16, p("w", PtrTo(bf16))), by(16, p("out", PtrTo(bf16))), p("rows", I64), p("n", I64), p("eps", F32Bits)], structs: &[] };
/// `rope_rows_gather_bf16`.
#[rustfmt::skip]
pub const ROPE_ROWS_GATHER_BF16: Binary = Binary { entry: "rope_rows_gather_bf16", call: Code, block: [128, 1, 1], consts: &[("ROWS_MOST", 33554431)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(8, p("positions", PtrTo(i64))), by(2, p("table", PtrTo(bf16))), by(4, p("err", PtrTo(u32))), by(2, p("cos_out", PtrTo(bf16))), by(2, p("sin_out", PtrTo(bf16))), p("rows", I64), p("half", I64), p("table_rows", I64)], structs: &[] };
/// `rope_table_bf16`.
// Not asked: what its pointers are to.
#[rustfmt::skip]
pub const ROPE_TABLE_BF16: Binary = Binary { entry: "rope_table_bf16", call: Code, block: [256, 1, 1], consts: &[("CORAL_HALF", 32)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(2, p("table", Ptr)), p("positions", I64), p("theta", F32Bits)], structs: &[] };
/// `rows_laid`.
#[rustfmt::skip]
pub const ROWS_LAID: Binary = Binary { entry: "rows_laid", call: Code, block: [256, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("from", PtrTo(bf16))), by(16, p("to", PtrTo(bf16))), by(4, p("places", PtrTo(i32))), p("rows", I64), p("width", I64), p("back", I32)], structs: &[] };
/// `sample_bf16`.
#[rustfmt::skip]
pub const SAMPLE_BF16: Binary = Binary { entry: "sample_bf16", call: Code, block: [1024, 1, 1], consts: &[("ROWS_MOST", 4194303)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(2, p("logits", PtrTo(bf16))), by(4, p("words", PtrTo(u32))), by(8, p("pos", PtrTo(i64))), by(8, p("out", PtrTo(i64))), p("rows", I64), p("vocab", I64)], structs: &[] };
/// `scale_rows_bf16_g3`.
#[rustfmt::skip]
pub const SCALE_ROWS_BF16_G3: Binary = Binary { entry: "scale_rows_bf16_g3", call: Code, block: [256, 1, 1], consts: &[("SCALE_Q16", 4816896), ("ROWS_MOST", 16777215)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(2, p("x", PtrTo(bf16))), p("rows", I64), p("n", I64)], structs: &[] };
/// `sgl_conv1d_chain_verify_bf16_cd4096_w4_t2`.
// Not asked: bias_ptr null, cache_seqlens_ptr null, num_accept_tokens_ptr null,
// retrieve_next_sibling_ptr null, retrieve_next_token_ptr null, retrieve_parent_token_ptr null.
#[rustfmt::skip]
pub const SGL_CONV1D_CHAIN_VERIFY_BF16_CD4096_W4_T2: Binary = Binary { entry: "sgl_conv1d_chain_verify_bf16_cd4096_w4_t2", call: Code, block: [256, 1, 1], consts: &[("BLOCK_N", 256), ("DEDUP_CONV_WINDOW", 0), ("HAS_BIAS", 0), ("HAS_EAGLE_TREE_CUSTOM_ATTN_MASK", 0), ("IS_CONTINUOUS_BATCHING", 1), ("IS_SPEC_DECODING", 0), ("KERNEL_WIDTH", 4), ("NP2_WINDOW_COLS", 1), ("SAVE_INTERMEDIATE", 1), ("SILU_ACTIVATION", 1), ("USE_GDC", 0), ("USE_PAD_SLOT", 1), ("dim", 4096), ("num_cache_lines", 65536), ("seqlen", 2), ("state_len", 3), ("stride_conv_state_dim", 3), ("stride_conv_state_seq", 12288), ("stride_conv_state_tok", 1), ("stride_inter_dim", 3), ("stride_inter_seq", 24576), ("stride_inter_step", 12288), ("stride_inter_win", 1), ("stride_intermediate_state_indices", 1), ("stride_o_dim", 1), ("stride_o_seq", 8192), ("stride_o_token", 4096), ("stride_retrieve_next_sibling_seq", 0), ("stride_retrieve_next_sibling_token", 0), ("stride_retrieve_next_token_seq", 0), ("stride_retrieve_next_token_token", 0), ("stride_retrieve_parent_token_seq", 0), ("stride_retrieve_parent_token_token", 0), ("stride_state_indices", 1), ("stride_w_dim", 4), ("stride_w_width", 1), ("stride_x_dim", 1), ("stride_x_seq", 8192), ("stride_x_token", 4096)], tune: &[("NP2_SEQLEN", 2), ("NP2_STATELEN", 4)], texts: &[("pad_slot_id", "-1")], picks: &[], masks: &[],
    params: &[by(16, p("x_ptr", PtrTo(bf16))), by(16, p("w_ptr", PtrTo(bf16))), by(16, p("conv_state_ptr", PtrTo(bf16))), by(16, p("conv_state_indices_ptr", PtrTo(i32))), by(16, p("intermediate_conv_window_ptr", PtrTo(bf16))), by(16, p("intermediate_state_indices_ptr", PtrTo(i32))), by(16, p("o_ptr", PtrTo(bf16))), p("batch", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `sgl_conv1d_chain_verify_bf16_cd4096_w4_t3`.
// Not asked: bias_ptr null, cache_seqlens_ptr null, num_accept_tokens_ptr null,
// retrieve_next_sibling_ptr null, retrieve_next_token_ptr null, retrieve_parent_token_ptr null.
#[rustfmt::skip]
pub const SGL_CONV1D_CHAIN_VERIFY_BF16_CD4096_W4_T3: Binary = Binary { entry: "sgl_conv1d_chain_verify_bf16_cd4096_w4_t3", call: Code, block: [256, 1, 1], consts: &[("BLOCK_N", 256), ("DEDUP_CONV_WINDOW", 0), ("HAS_BIAS", 0), ("HAS_EAGLE_TREE_CUSTOM_ATTN_MASK", 0), ("IS_CONTINUOUS_BATCHING", 1), ("IS_SPEC_DECODING", 0), ("KERNEL_WIDTH", 4), ("NP2_WINDOW_COLS", 1), ("SAVE_INTERMEDIATE", 1), ("SILU_ACTIVATION", 1), ("USE_GDC", 0), ("USE_PAD_SLOT", 1), ("dim", 4096), ("num_cache_lines", 65536), ("seqlen", 3), ("state_len", 3), ("stride_conv_state_dim", 3), ("stride_conv_state_seq", 12288), ("stride_conv_state_tok", 1), ("stride_inter_dim", 3), ("stride_inter_seq", 36864), ("stride_inter_step", 12288), ("stride_inter_win", 1), ("stride_intermediate_state_indices", 1), ("stride_o_dim", 1), ("stride_o_seq", 12288), ("stride_o_token", 4096), ("stride_retrieve_next_sibling_seq", 0), ("stride_retrieve_next_sibling_token", 0), ("stride_retrieve_next_token_seq", 0), ("stride_retrieve_next_token_token", 0), ("stride_retrieve_parent_token_seq", 0), ("stride_retrieve_parent_token_token", 0), ("stride_state_indices", 1), ("stride_w_dim", 4), ("stride_w_width", 1), ("stride_x_dim", 1), ("stride_x_seq", 12288), ("stride_x_token", 4096)], tune: &[("NP2_SEQLEN", 4), ("NP2_STATELEN", 4)], texts: &[("pad_slot_id", "-1")], picks: &[], masks: &[],
    params: &[by(16, p("x_ptr", PtrTo(bf16))), by(16, p("w_ptr", PtrTo(bf16))), by(16, p("conv_state_ptr", PtrTo(bf16))), by(16, p("conv_state_indices_ptr", PtrTo(i32))), by(16, p("intermediate_conv_window_ptr", PtrTo(bf16))), by(16, p("intermediate_state_indices_ptr", PtrTo(i32))), by(16, p("o_ptr", PtrTo(bf16))), p("batch", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `sgl_conv1d_chain_verify_bf16_cd4096_w4_t4`.
// Not asked: bias_ptr null, cache_seqlens_ptr null, num_accept_tokens_ptr null,
// retrieve_next_sibling_ptr null, retrieve_next_token_ptr null, retrieve_parent_token_ptr null.
#[rustfmt::skip]
pub const SGL_CONV1D_CHAIN_VERIFY_BF16_CD4096_W4_T4: Binary = Binary { entry: "sgl_conv1d_chain_verify_bf16_cd4096_w4_t4", call: Code, block: [256, 1, 1], consts: &[("BLOCK_N", 256), ("DEDUP_CONV_WINDOW", 0), ("HAS_BIAS", 0), ("HAS_EAGLE_TREE_CUSTOM_ATTN_MASK", 0), ("IS_CONTINUOUS_BATCHING", 1), ("IS_SPEC_DECODING", 0), ("KERNEL_WIDTH", 4), ("NP2_WINDOW_COLS", 1), ("SAVE_INTERMEDIATE", 1), ("SILU_ACTIVATION", 1), ("USE_GDC", 0), ("USE_PAD_SLOT", 1), ("dim", 4096), ("num_cache_lines", 65536), ("seqlen", 4), ("state_len", 3), ("stride_conv_state_dim", 3), ("stride_conv_state_seq", 12288), ("stride_conv_state_tok", 1), ("stride_inter_dim", 3), ("stride_inter_seq", 49152), ("stride_inter_step", 12288), ("stride_inter_win", 1), ("stride_intermediate_state_indices", 1), ("stride_o_dim", 1), ("stride_o_seq", 16384), ("stride_o_token", 4096), ("stride_retrieve_next_sibling_seq", 0), ("stride_retrieve_next_sibling_token", 0), ("stride_retrieve_next_token_seq", 0), ("stride_retrieve_next_token_token", 0), ("stride_retrieve_parent_token_seq", 0), ("stride_retrieve_parent_token_token", 0), ("stride_state_indices", 1), ("stride_w_dim", 4), ("stride_w_width", 1), ("stride_x_dim", 1), ("stride_x_seq", 16384), ("stride_x_token", 4096)], tune: &[("NP2_SEQLEN", 4), ("NP2_STATELEN", 4)], texts: &[("pad_slot_id", "-1")], picks: &[], masks: &[],
    params: &[by(16, p("x_ptr", PtrTo(bf16))), by(16, p("w_ptr", PtrTo(bf16))), by(16, p("conv_state_ptr", PtrTo(bf16))), by(16, p("conv_state_indices_ptr", PtrTo(i32))), by(16, p("intermediate_conv_window_ptr", PtrTo(bf16))), by(16, p("intermediate_state_indices_ptr", PtrTo(i32))), by(16, p("o_ptr", PtrTo(bf16))), p("batch", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `sgl_conv1d_tree_verify_bf16_cd4096_w4_t16`.
// Not asked: bias_ptr null, cache_seqlens_ptr null, num_accept_tokens_ptr null.
#[rustfmt::skip]
pub const SGL_CONV1D_TREE_VERIFY_BF16_CD4096_W4_T16: Binary = Binary { entry: "sgl_conv1d_tree_verify_bf16_cd4096_w4_t16", call: Code, block: [256, 1, 1], consts: &[("BLOCK_N", 256), ("DEDUP_CONV_WINDOW", 0), ("HAS_BIAS", 0), ("HAS_EAGLE_TREE_CUSTOM_ATTN_MASK", 1), ("IS_CONTINUOUS_BATCHING", 1), ("IS_SPEC_DECODING", 0), ("KERNEL_WIDTH", 4), ("NP2_WINDOW_COLS", 1), ("SAVE_INTERMEDIATE", 1), ("SILU_ACTIVATION", 1), ("USE_GDC", 0), ("USE_PAD_SLOT", 1), ("dim", 4096), ("num_cache_lines", 65536), ("seqlen", 16), ("state_len", 3), ("stride_conv_state_dim", 3), ("stride_conv_state_seq", 12288), ("stride_conv_state_tok", 1), ("stride_inter_dim", 3), ("stride_inter_seq", 196608), ("stride_inter_step", 12288), ("stride_inter_win", 1), ("stride_intermediate_state_indices", 1), ("stride_o_dim", 1), ("stride_o_seq", 65536), ("stride_o_token", 4096), ("stride_retrieve_next_sibling_seq", 16), ("stride_retrieve_next_sibling_token", 1), ("stride_retrieve_next_token_seq", 16), ("stride_retrieve_next_token_token", 1), ("stride_retrieve_parent_token_seq", 16), ("stride_retrieve_parent_token_token", 1), ("stride_state_indices", 1), ("stride_w_dim", 4), ("stride_w_width", 1), ("stride_x_dim", 1), ("stride_x_seq", 65536), ("stride_x_token", 4096)], tune: &[("NP2_SEQLEN", 16), ("NP2_STATELEN", 4)], texts: &[("pad_slot_id", "-1")], picks: &[], masks: &[],
    params: &[by(16, p("x_ptr", PtrTo(bf16))), by(16, p("w_ptr", PtrTo(bf16))), by(16, p("conv_state_ptr", PtrTo(bf16))), by(16, p("conv_state_indices_ptr", PtrTo(i32))), by(16, p("intermediate_conv_window_ptr", PtrTo(bf16))), by(16, p("intermediate_state_indices_ptr", PtrTo(i32))), by(16, p("retrieve_next_token_ptr", PtrTo(i64))), by(16, p("retrieve_next_sibling_ptr", PtrTo(i64))), by(16, p("retrieve_parent_token_ptr", PtrTo(i64))), by(16, p("o_ptr", PtrTo(bf16))), p("batch", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `sgl_conv1d_tree_verify_bf16_cd4096_w4_t8`.
// Not asked: bias_ptr null, cache_seqlens_ptr null, num_accept_tokens_ptr null.
#[rustfmt::skip]
pub const SGL_CONV1D_TREE_VERIFY_BF16_CD4096_W4_T8: Binary = Binary { entry: "sgl_conv1d_tree_verify_bf16_cd4096_w4_t8", call: Code, block: [256, 1, 1], consts: &[("BLOCK_N", 256), ("DEDUP_CONV_WINDOW", 0), ("HAS_BIAS", 0), ("HAS_EAGLE_TREE_CUSTOM_ATTN_MASK", 1), ("IS_CONTINUOUS_BATCHING", 1), ("IS_SPEC_DECODING", 0), ("KERNEL_WIDTH", 4), ("NP2_WINDOW_COLS", 1), ("SAVE_INTERMEDIATE", 1), ("SILU_ACTIVATION", 1), ("USE_GDC", 0), ("USE_PAD_SLOT", 1), ("dim", 4096), ("num_cache_lines", 65536), ("seqlen", 8), ("state_len", 3), ("stride_conv_state_dim", 3), ("stride_conv_state_seq", 12288), ("stride_conv_state_tok", 1), ("stride_inter_dim", 3), ("stride_inter_seq", 196608), ("stride_inter_step", 12288), ("stride_inter_win", 1), ("stride_intermediate_state_indices", 1), ("stride_o_dim", 1), ("stride_o_seq", 32768), ("stride_o_token", 4096), ("stride_retrieve_next_sibling_seq", 16), ("stride_retrieve_next_sibling_token", 1), ("stride_retrieve_next_token_seq", 16), ("stride_retrieve_next_token_token", 1), ("stride_retrieve_parent_token_seq", 16), ("stride_retrieve_parent_token_token", 1), ("stride_state_indices", 1), ("stride_w_dim", 4), ("stride_w_width", 1), ("stride_x_dim", 1), ("stride_x_seq", 32768), ("stride_x_token", 4096)], tune: &[("NP2_SEQLEN", 8), ("NP2_STATELEN", 4)], texts: &[("pad_slot_id", "-1")], picks: &[], masks: &[],
    params: &[by(16, p("x_ptr", PtrTo(bf16))), by(16, p("w_ptr", PtrTo(bf16))), by(16, p("conv_state_ptr", PtrTo(bf16))), by(16, p("conv_state_indices_ptr", PtrTo(i32))), by(16, p("intermediate_conv_window_ptr", PtrTo(bf16))), by(16, p("intermediate_state_indices_ptr", PtrTo(i32))), by(16, p("retrieve_next_token_ptr", PtrTo(i64))), by(16, p("retrieve_next_sibling_ptr", PtrTo(i64))), by(16, p("retrieve_parent_token_ptr", PtrTo(i64))), by(16, p("o_ptr", PtrTo(bf16))), p("batch", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `sgl_gdn_rows_bf16_h8_hv16_k128`.
// Not asked: g_states_buffer null, k_states_buffer null, replayssm_beta null, replayssm_g null,
// replayssm_rawk null, replayssm_rawv null, u_states_buffer null.
#[rustfmt::skip]
pub const SGL_GDN_ROWS_BF16_H8_HV16_K128: Binary = Binary { entry: "sgl_gdn_rows_bf16_h8_hv16_k128", call: Code, block: [64, 1, 1], consts: &[("B", 1), ("BV", 32), ("CACHE_INTERMEDIATE_STATES", 1), ("CACHE_RING", 0), ("CACHE_U_TUPLES", 0), ("DISABLE_STATE_UPDATE", 1), ("H", 8), ("HAS_EAGLE_TREE_CUSTOM_ATTN_MASK", 1), ("HV", 16), ("IS_KDA", 0), ("IS_VARLEN", 1), ("K", 128), ("MATCH_CUTEDSL_DECODE", 0), ("MAX_CACHE_LEN", 0), ("NP2_T", 16), ("ROUND_BETA_TO_INPUT_DTYPE", 0), ("ROUND_STATE_TO_BF16", 0), ("SEPARATE_RING_INDEX", 0), ("SPLIT_N_HV_GRID", 1), ("USE_GDC", 0), ("USE_INITIAL_STATE", 1), ("USE_LOWER_BOUND", 0), ("USE_QK_L2NORM_IN_KERNEL", 1), ("V", 128), ("stride_beta_slot", 0), ("stride_g_slot", 0), ("stride_rawk_slot", 0), ("stride_rawv_slot", 0), ("stride_retrieve_parent_token_seq", 16), ("stride_retrieve_parent_token_token", 1)], tune: &[("BK", 128)], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("A_log", PtrTo(f32))), by(16, p("a", PtrTo(bf16))), by(16, p("dt_bias", PtrTo(bf16))), p("softplus_beta", F32Bits), p("softplus_threshold", F32Bits), p("lower_bound", F32Bits), by(16, p("q", PtrTo(bf16))), by(16, p("k", PtrTo(bf16))), by(16, p("v", PtrTo(bf16))), by(16, p("b", PtrTo(bf16))), by(16, p("o", PtrTo(bf16))), by(16, p("h0_source", PtrTo(f32))), by(16, p("h0_indices", PtrTo(i32))), by(16, p("stride_h0_source", I32)), by(16, p("cu_seqlens", PtrTo(i32))), by(16, p("intermediate_states_buffer", PtrTo(f32))), by(16, p("intermediate_state_indices", PtrTo(i32))), p("cache_steps", I32), by(16, p("retrieve_parent_token_ptr", PtrTo(i64))), p("scale", F32Bits), p("T", I32), by(16, p("stride_a", I32)), by(16, p("stride_q", I32)), by(16, p("stride_k", I32)), by(16, p("stride_v", I32)), by(16, p("stride_b", I32)), by(16, p("ring_indices", PtrTo(i32))), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `starts_parted`.
#[rustfmt::skip]
pub const STARTS_PARTED: Binary = Binary { entry: "starts_parted", call: Code, block: [64, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(4, p("starts", PtrTo(i32))), by(4, p("few", PtrTo(i32))), by(4, p("rest", PtrTo(i32))), p("requests", I32), p("most", I32), p("room", I32)], structs: &[] };
/// `state_slots_copy_w262144`.
#[rustfmt::skip]
pub const STATE_SLOTS_COPY_W262144: Binary = Binary { entry: "state_slots_copy_w262144", call: Code, block: [256, 1, 1], consts: &[("CORAL_STATE", 262144)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(4, p("src", PtrTo(i32))), by(4, p("dst", PtrTo(i32))), by(16, p("state", PtrTo(f32))), p("rows", I64)], structs: &[] };
/// `state_slots_copy_w6144`.
#[rustfmt::skip]
pub const STATE_SLOTS_COPY_W6144: Binary = Binary { entry: "state_slots_copy_w6144", call: Code, block: [256, 1, 1], consts: &[("CORAL_STATE", 6144)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(4, p("src", PtrTo(i32))), by(4, p("dst", PtrTo(i32))), by(16, p("state", PtrTo(bf16))), p("rows", I64)], structs: &[] };
/// `state_unit_init_u262144_s16`.
#[rustfmt::skip]
pub const STATE_UNIT_INIT_U262144_S16: Binary = Binary { entry: "state_unit_init_u262144_s16", call: Code, block: [256, 1, 1], consts: &[("CORAL_UNIT", 262144), ("CORAL_SPLIT", 16)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("pool", PtrTo(f32))), by(4, p("write", PtrTo(i32))), by(4, p("read", PtrTo(i32))), by(4, p("has_state", PtrTo(i32))), p("n", I64)], structs: &[] };
/// `state_unit_init_u6144_s6`.
#[rustfmt::skip]
pub const STATE_UNIT_INIT_U6144_S6: Binary = Binary { entry: "state_unit_init_u6144_s6", call: Code, block: [256, 1, 1], consts: &[("CORAL_UNIT", 6144), ("CORAL_SPLIT", 6)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("pool", PtrTo(bf16))), by(4, p("write", PtrTo(i32))), by(4, p("read", PtrTo(i32))), by(4, p("has_state", PtrTo(i32))), p("n", I64)], structs: &[] };
/// `store_by_input_bf16`.
#[rustfmt::skip]
pub const STORE_BY_INPUT_BF16: Binary = Binary { entry: "store_by_input_bf16", call: Code, block: [256, 1, 1], consts: &[("BLOCK", 256)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("from", PtrTo(bf16))), by(16, p("to", PtrTo(bf16))), p("outputs", I64), p("inputs", I64)], structs: &[] };
/// `uattn_bf16_qh16_kvh4_d128_p16_r32`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, segm_expsum_ptr null, segm_max_ptr null,
// segm_output_ptr null, sink_ptr null, stride_ks_blk null, stride_ks_head null, stride_ks_slot
// null, stride_vs_blk null, stride_vs_head null, stride_vs_slot null, v_scale null,
// v_scale_cache_ptr null.
#[rustfmt::skip]
pub const UATTN_BF16_QH16_KVH4_D128_P16_R32: Binary = Binary { entry: "uattn_bf16_qh16_kvh4_d128_p16_r32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 4), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 0), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 1), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 4), ("num_query_heads", 16), ("softcap", 0), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("TILE_SIZE", 32), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0"), ("out_scale", "1.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("block_table_stride", I64), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `uattn_bf16_qh16_kvh4_d128_p16_r32_m128`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, segm_expsum_ptr null, segm_max_ptr null,
// segm_output_ptr null, sink_ptr null, stride_ks_blk null, stride_ks_head null, stride_ks_slot
// null, stride_vs_blk null, stride_vs_head null, stride_vs_slot null, v_scale null,
// v_scale_cache_ptr null.
#[rustfmt::skip]
pub const UATTN_BF16_QH16_KVH4_D128_P16_R32_M128: Binary = Binary { entry: "uattn_bf16_qh16_kvh4_d128_p16_r32_m128", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 32), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 0), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 1), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 4), ("num_query_heads", 16), ("softcap", 0), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 128), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("TILE_SIZE", 32), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0"), ("out_scale", "1.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("block_table_stride", I64), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `uattn_bf16_qh16_kvh8_d128_p16`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, segm_expsum_ptr null, segm_max_ptr null,
// segm_output_ptr null, sink_ptr null, stride_ks_blk null, stride_ks_head null, stride_ks_slot
// null, stride_vs_blk null, stride_vs_head null, stride_vs_slot null, v_scale null,
// v_scale_cache_ptr null.
#[rustfmt::skip]
pub const UATTN_BF16_QH16_KVH8_D128_P16: Binary = Binary { entry: "uattn_bf16_qh16_kvh8_d128_p16", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 8), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 0), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 1), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 2), ("num_query_heads", 16), ("softcap", 0), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("TILE_SIZE", 32), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0"), ("out_scale", "1.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, p("key_cache_ptr", PtrTo(bf16))), by(16, p("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("block_table_stride", I64), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `uattn_bf16_qh16_kvh8_d128_p16_m128`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, segm_expsum_ptr null, segm_max_ptr null,
// segm_output_ptr null, sink_ptr null, stride_ks_blk null, stride_ks_head null, stride_ks_slot
// null, stride_vs_blk null, stride_vs_head null, stride_vs_slot null, v_scale null,
// v_scale_cache_ptr null.
#[rustfmt::skip]
pub const UATTN_BF16_QH16_KVH8_D128_P16_M128: Binary = Binary { entry: "uattn_bf16_qh16_kvh8_d128_p16_m128", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 64), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 0), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 1), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 2), ("num_query_heads", 16), ("softcap", 0), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 128), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("TILE_SIZE", 32), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0"), ("out_scale", "1.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, p("key_cache_ptr", PtrTo(bf16))), by(16, p("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("block_table_stride", I64), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `uattn_bf16_qh16_kvh8_d128_p16_mm8`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, per_seq_causal_ptr null,
// q_scale null, qq_bias_ptr null, segm_expsum_ptr null, segm_max_ptr null, segm_output_ptr null,
// sink_ptr null, stride_ks_blk null, stride_ks_head null, stride_ks_slot null, stride_vs_blk null,
// stride_vs_head null, stride_vs_slot null, v_scale null, v_scale_cache_ptr null.
#[rustfmt::skip]
pub const UATTN_BF16_QH16_KVH8_D128_P16_MM8: Binary = Binary { entry: "uattn_bf16_qh16_kvh8_d128_p16_mm8", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 8), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 0), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 8), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 1), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 1), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 2), ("num_query_heads", 16), ("softcap", 0), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("TILE_SIZE", 32), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0"), ("out_scale", "1.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, p("key_cache_ptr", PtrTo(bf16))), by(16, p("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("block_table_stride", I64), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("mm_prefix_range_ptr", PtrTo(i32))), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `uattn_bf16_qh16_kvh8_d128_p16_w1024`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, segm_expsum_ptr null, segm_max_ptr null,
// segm_output_ptr null, sink_ptr null, stride_ks_blk null, stride_ks_head null, stride_ks_slot
// null, stride_vs_blk null, stride_vs_head null, stride_vs_slot null, v_scale null,
// v_scale_cache_ptr null.
#[rustfmt::skip]
pub const UATTN_BF16_QH16_KVH8_D128_P16_W1024: Binary = Binary { entry: "uattn_bf16_qh16_kvh8_d128_p16_w1024", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 8), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 0), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 1), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 1024), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 2), ("num_query_heads", 16), ("softcap", 0), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("TILE_SIZE", 32), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0"), ("out_scale", "1.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, p("key_cache_ptr", PtrTo(bf16))), by(16, p("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("block_table_stride", I64), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `uattn_bf16_qh16_kvh8_d128_p16_w1024_mm8`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, per_seq_causal_ptr null,
// q_scale null, qq_bias_ptr null, segm_expsum_ptr null, segm_max_ptr null, segm_output_ptr null,
// sink_ptr null, stride_ks_blk null, stride_ks_head null, stride_ks_slot null, stride_vs_blk null,
// stride_vs_head null, stride_vs_slot null, v_scale null, v_scale_cache_ptr null.
#[rustfmt::skip]
pub const UATTN_BF16_QH16_KVH8_D128_P16_W1024_MM8: Binary = Binary { entry: "uattn_bf16_qh16_kvh8_d128_p16_w1024_mm8", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 8), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 0), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 8), ("MM_PREFIX_CLAMP_SW", 1), ("NUM_SEGMENTS_PER_SEQ", 1), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 1024), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 1), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 2), ("num_query_heads", 16), ("softcap", 0), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("TILE_SIZE", 32), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0"), ("out_scale", "1.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, p("key_cache_ptr", PtrTo(bf16))), by(16, p("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("block_table_stride", I64), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("mm_prefix_range_ptr", PtrTo(i32))), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `uattn_bf16_qh16_kvh8_d128_p16_w1024_r32`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, segm_expsum_ptr null, segm_max_ptr null,
// segm_output_ptr null, sink_ptr null, stride_ks_blk null, stride_ks_head null, stride_ks_slot
// null, stride_vs_blk null, stride_vs_head null, stride_vs_slot null, v_scale null,
// v_scale_cache_ptr null.
#[rustfmt::skip]
pub const UATTN_BF16_QH16_KVH8_D128_P16_W1024_R32: Binary = Binary { entry: "uattn_bf16_qh16_kvh8_d128_p16_w1024_r32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 8), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 0), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 1), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 1024), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 2), ("num_query_heads", 16), ("softcap", 0), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("TILE_SIZE", 32), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0"), ("out_scale", "1.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("block_table_stride", I64), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `uattn_bf16_qh16_kvh8_d128_p16_w1024_r32_m128`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, segm_expsum_ptr null, segm_max_ptr null,
// segm_output_ptr null, sink_ptr null, stride_ks_blk null, stride_ks_head null, stride_ks_slot
// null, stride_vs_blk null, stride_vs_head null, stride_vs_slot null, v_scale null,
// v_scale_cache_ptr null.
#[rustfmt::skip]
pub const UATTN_BF16_QH16_KVH8_D128_P16_W1024_R32_M128: Binary = Binary { entry: "uattn_bf16_qh16_kvh8_d128_p16_w1024_r32_m128", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 64), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 0), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 1), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 1024), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 2), ("num_query_heads", 16), ("softcap", 0), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 128), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("TILE_SIZE", 32), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0"), ("out_scale", "1.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("block_table_stride", I64), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `uattn_bf16_qh32_kvh8_d128_p16_r32`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, segm_expsum_ptr null, segm_max_ptr null,
// segm_output_ptr null, sink_ptr null, stride_ks_blk null, stride_ks_head null, stride_ks_slot
// null, stride_vs_blk null, stride_vs_head null, stride_vs_slot null, v_scale null,
// v_scale_cache_ptr null.
#[rustfmt::skip]
pub const UATTN_BF16_QH32_KVH8_D128_P16_R32: Binary = Binary { entry: "uattn_bf16_qh32_kvh8_d128_p16_r32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 4), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 0), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 1), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 4), ("num_query_heads", 32), ("softcap", 0), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("TILE_SIZE", 32), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0"), ("out_scale", "1.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("block_table_stride", I64), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `uattn_bf16_qh32_kvh8_d128_p16_r32_m128`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, segm_expsum_ptr null, segm_max_ptr null,
// segm_output_ptr null, sink_ptr null, stride_ks_blk null, stride_ks_head null, stride_ks_slot
// null, stride_vs_blk null, stride_vs_head null, stride_vs_slot null, v_scale null,
// v_scale_cache_ptr null.
#[rustfmt::skip]
pub const UATTN_BF16_QH32_KVH8_D128_P16_R32_M128: Binary = Binary { entry: "uattn_bf16_qh32_kvh8_d128_p16_r32_m128", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 32), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 0), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 1), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 4), ("num_query_heads", 32), ("softcap", 0), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 128), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("TILE_SIZE", 32), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0"), ("out_scale", "1.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("block_table_stride", I64), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `uattn_bf16_qh8_kvh1_d256_p64`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, segm_expsum_ptr null, segm_max_ptr null,
// segm_output_ptr null, sink_ptr null, stride_ks_blk null, stride_ks_head null, stride_ks_slot
// null, stride_vs_blk null, stride_vs_head null, stride_vs_slot null, v_scale null,
// v_scale_cache_ptr null.
#[rustfmt::skip]
pub const UATTN_BF16_QH8_KVH1_D256_P64: Binary = Binary { entry: "uattn_bf16_qh8_kvh1_d256_p64", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 2), ("BLOCK_SIZE", 64), ("HEAD_SIZE", 256), ("IS_3D", 0), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 1), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("num_queries_per_kv", 8), ("num_query_heads", 8), ("softcap", 0), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 256), ("TILE_SIZE", 32)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0"), ("out_scale", "1.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i64))), by(16, r("seq_lens_ptr", PtrTo(i64))), p("scale", F32Bits), p("block_table_stride", I64), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i64))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i64))), p("num_seqs", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vit_fwd_bf16_d72_m128_n32`.
#[rustfmt::skip]
pub const VIT_FWD_BF16_D72_M128_N32: Binary = Binary { entry: "vit_fwd_bf16_d72_m128_n32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_DMODEL", 64), ("BLOCK_DMODEL_TAIL", 16), ("BLOCK_M", 128), ("BLOCK_N", 32), ("HEAD_STRIDE_ALIGNED_8", 1), ("IS_CAUSAL", 0), ("Lk", 72), ("SINKS_BIAS_KEY0", 0), ("SLIDING_WINDOW_K", 0), ("SLIDING_WINDOW_Q", 0), ("USE_SINKS", 0), ("kv_group_num", 1)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, r("Q", PtrTo(bf16))), by(16, r("K", PtrTo(bf16))), by(16, r("V", PtrTo(bf16))), by(16, r("Sinks", PtrTo(bf16))), p("sm_scale", F32Bits), by(16, r("B_Start_Loc", PtrTo(i32))), by(16, r("B_Seqlen", PtrTo(i32))), by(16, r("Out", PtrTo(bf16))), by(16, p("stride_qbs", I32)), p("stride_qh", I32), by(16, p("stride_kbs", I32)), p("stride_kh", I32), by(16, p("stride_vbs", I32)), p("stride_vh", I32), by(16, p("stride_obs", I32)), p("stride_oh", I32), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vllm_gelu_tanh_mul_bf16_v8`.
#[rustfmt::skip]
pub const VLLM_GELU_TANH_MUL_BF16_V8: Binary = Binary { entry: "vllm_gelu_tanh_mul_bf16_v8", call: Code, block: [1024, 1, 1], consts: &[("ROWS_MOST", 65536)], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("out", PtrTo(bf16))), by(16, p("input", PtrTo(bf16))), p("d", I32), p("limit", F32Bits), p("alpha", F32Bits), p("beta", F32Bits)], structs: &[] };
/// `vua_decode_bf16_qh16_g2_d128_p16_s16`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, sink_ptr null, stride_ks_blk null,
// stride_ks_head null, stride_ks_slot null, stride_vs_blk null, stride_vs_head null, stride_vs_slot
// null, v_scale null, v_scale_cache_ptr null.
#[rustfmt::skip]
pub const VUA_DECODE_BF16_QH16_G2_D128_P16_S16: Binary = Binary { entry: "vua_decode_bf16_qh16_g2_d128_p16_s16", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 8), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 1), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 16), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 2), ("num_query_heads", 16), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, p("key_cache_ptr", PtrTo(bf16))), by(16, p("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("out_scale", F32Bits), p("softcap", I32), by(16, p("block_table_stride", I64)), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_decode_bf16_qh16_g2_d128_p16_s16_w1024`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, sink_ptr null, stride_ks_blk null,
// stride_ks_head null, stride_ks_slot null, stride_vs_blk null, stride_vs_head null, stride_vs_slot
// null, v_scale null, v_scale_cache_ptr null.
#[rustfmt::skip]
pub const VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024: Binary = Binary { entry: "vua_decode_bf16_qh16_g2_d128_p16_s16_w1024", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 8), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 1), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 16), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 1024), ("TILE_SIZE", 32), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 1), ("num_queries_per_kv", 2), ("num_query_heads", 16), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, p("key_cache_ptr", PtrTo(bf16))), by(16, p("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("out_scale", F32Bits), p("softcap", I32), by(16, p("block_table_stride", I64)), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_r32`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, sink_ptr null, stride_ks_blk null,
// stride_ks_head null, stride_ks_slot null, stride_vs_blk null, stride_vs_head null, stride_vs_slot
// null, v_scale null, v_scale_cache_ptr null.
#[rustfmt::skip]
pub const VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024_R32: Binary = Binary { entry: "vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_r32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 8), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 1), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 16), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 1024), ("TILE_SIZE", 32), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 1), ("num_queries_per_kv", 2), ("num_query_heads", 16), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("out_scale", F32Bits), p("softcap", I32), by(16, p("block_table_stride", I64)), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_rows_r32`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, sink_ptr null, stride_ks_blk null,
// stride_ks_head null, stride_ks_slot null, stride_vs_blk null, stride_vs_head null, stride_vs_slot
// null, v_scale null, v_scale_cache_ptr null.
#[rustfmt::skip]
pub const VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024_ROWS_R32: Binary = Binary { entry: "vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_rows_r32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 8), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 1), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 16), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 1024), ("TILE_SIZE", 16), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 2), ("num_query_heads", 16), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("out_scale", F32Bits), p("softcap", I32), by(16, p("block_table_stride", I64)), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_decode_bf16_qh16_g2_d128_p16_s64`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, sink_ptr null, stride_ks_blk null,
// stride_ks_head null, stride_ks_slot null, stride_vs_blk null, stride_vs_head null, stride_vs_slot
// null, v_scale null, v_scale_cache_ptr null.
#[rustfmt::skip]
pub const VUA_DECODE_BF16_QH16_G2_D128_P16_S64: Binary = Binary { entry: "vua_decode_bf16_qh16_g2_d128_p16_s64", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 8), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 1), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 64), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 2), ("num_query_heads", 16), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, p("key_cache_ptr", PtrTo(bf16))), by(16, p("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("out_scale", F32Bits), p("softcap", I32), by(16, p("block_table_stride", I64)), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_decode_bf16_qh16_g4_d128_p16_s16_r32`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, sink_ptr null, stride_ks_blk null,
// stride_ks_head null, stride_ks_slot null, stride_vs_blk null, stride_vs_head null, stride_vs_slot
// null, v_scale null, v_scale_cache_ptr null.
#[rustfmt::skip]
pub const VUA_DECODE_BF16_QH16_G4_D128_P16_S16_R32: Binary = Binary { entry: "vua_decode_bf16_qh16_g4_d128_p16_s16_r32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 4), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 1), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 16), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 4), ("num_query_heads", 16), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("out_scale", F32Bits), p("softcap", I32), by(16, p("block_table_stride", I64)), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_decode_bf16_qh16_g4_d128_p16_s32_r32`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, sink_ptr null, stride_ks_blk null,
// stride_ks_head null, stride_ks_slot null, stride_vs_blk null, stride_vs_head null, stride_vs_slot
// null, v_scale null, v_scale_cache_ptr null.
#[rustfmt::skip]
pub const VUA_DECODE_BF16_QH16_G4_D128_P16_S32_R32: Binary = Binary { entry: "vua_decode_bf16_qh16_g4_d128_p16_s32_r32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 4), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 1), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 32), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 4), ("num_query_heads", 16), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("out_scale", F32Bits), p("softcap", I32), by(16, p("block_table_stride", I64)), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_decode_bf16_qh16_g4_d128_p16_s64_r32`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, sink_ptr null, stride_ks_blk null,
// stride_ks_head null, stride_ks_slot null, stride_vs_blk null, stride_vs_head null, stride_vs_slot
// null, v_scale null, v_scale_cache_ptr null.
#[rustfmt::skip]
pub const VUA_DECODE_BF16_QH16_G4_D128_P16_S64_R32: Binary = Binary { entry: "vua_decode_bf16_qh16_g4_d128_p16_s64_r32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 4), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 1), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 64), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 4), ("num_query_heads", 16), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("out_scale", F32Bits), p("softcap", I32), by(16, p("block_table_stride", I64)), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_decode_bf16_qh32_g4_d128_p16_s16_r32`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, sink_ptr null, stride_ks_blk null,
// stride_ks_head null, stride_ks_slot null, stride_vs_blk null, stride_vs_head null, stride_vs_slot
// null, v_scale null, v_scale_cache_ptr null.
#[rustfmt::skip]
pub const VUA_DECODE_BF16_QH32_G4_D128_P16_S16_R32: Binary = Binary { entry: "vua_decode_bf16_qh32_g4_d128_p16_s16_r32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 4), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 1), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 16), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 4), ("num_query_heads", 32), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("out_scale", F32Bits), p("softcap", I32), by(16, p("block_table_stride", I64)), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_decode_bf16_qh32_g4_d128_p16_s32_r32`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, sink_ptr null, stride_ks_blk null,
// stride_ks_head null, stride_ks_slot null, stride_vs_blk null, stride_vs_head null, stride_vs_slot
// null, v_scale null, v_scale_cache_ptr null.
#[rustfmt::skip]
pub const VUA_DECODE_BF16_QH32_G4_D128_P16_S32_R32: Binary = Binary { entry: "vua_decode_bf16_qh32_g4_d128_p16_s32_r32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 4), ("BLOCK_SIZE", 16), ("HEAD_SIZE", 128), ("IS_3D", 1), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 32), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("WINDOW_SEGMENTS", 0), ("num_queries_per_kv", 4), ("num_query_heads", 32), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 128), ("K_ALIGN", 1), ("V_ALIGN", 1)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("out_scale", F32Bits), p("softcap", I32), by(16, p("block_table_stride", I64)), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, p("v_cache_delta", I64)), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_decode_bf16_qh8_g8_d256_p64_s16`.
// Not asked: alibi_slopes_ptr null, k_scale null, k_scale_cache_ptr null, mm_prefix_range_ptr null,
// per_seq_causal_ptr null, q_scale null, qq_bias_ptr null, sink_ptr null, stride_ks_blk null,
// stride_ks_head null, stride_ks_slot null, stride_vs_blk null, stride_vs_head null, stride_vs_slot
// null, v_scale null, v_scale_cache_ptr null.
#[rustfmt::skip]
pub const VUA_DECODE_BF16_QH8_G8_D256_P64_S16: Binary = Binary { entry: "vua_decode_bf16_qh8_g8_d256_p64_s16", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 2), ("BLOCK_SIZE", 64), ("HEAD_SIZE", 256), ("IS_3D", 1), ("KV_QUANT_MODE", 0), ("MAX_MM_RANGES", 0), ("MM_PREFIX_CLAMP_SW", 0), ("NUM_SEGMENTS_PER_SEQ", 16), ("Q_IS_FP8", 0), ("R_SWA_WINDOW", 0), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_ALIBI_SLOPES", 0), ("USE_ALIBI_SQRT", 0), ("USE_CAUSAL", 1), ("USE_FP8", 0), ("USE_MM_PREFIX", 0), ("USE_PER_SEQ_CAUSAL", 0), ("USE_QQ_BIAS", 0), ("USE_R_SWA", 0), ("USE_SINKS", 0), ("USE_SOFTCAP", 0), ("USE_TD", 0), ("USE_TD_QO", 0), ("num_queries_per_kv", 8), ("num_query_heads", 8), ("stride_k_cache_3", 1), ("stride_v_cache_3", 1)], tune: &[("BLOCK_M", 16), ("HEAD_SIZE_PADDED", 256)], texts: &[("CHUNK_LOOKBACK", "-1"), ("CHUNK_SIZE", "-1"), ("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("query_ptr", PtrTo(bf16))), by(16, r("key_cache_ptr", PtrTo(bf16))), by(16, r("value_cache_ptr", PtrTo(bf16))), by(16, r("block_tables_ptr", PtrTo(i64))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("scale", F32Bits), p("out_scale", F32Bits), p("softcap", I32), by(16, p("block_table_stride", I64)), by(16, p("query_stride_0", I64)), by(16, p("query_stride_1", I64)), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("qq_bias_stride_0", I64)), by(16, r("rswa_prefix_lens_ptr", PtrTo(i32))), by(16, p("stride_k_cache_0", I64)), by(16, p("stride_k_cache_1", I64)), by(16, p("stride_k_cache_2", I64)), by(16, p("stride_v_cache_0", I64)), by(16, p("stride_v_cache_1", I64)), by(16, p("stride_v_cache_2", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("num_seqs", I32), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_reduce_bf16_qh16_g2_d128_s16`.
#[rustfmt::skip]
pub const VUA_REDUCE_BF16_QH16_G2_D128_S16: Binary = Binary { entry: "vua_reduce_bf16_qh16_g2_d128_s16", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 8), ("HEAD_SIZE", 128), ("NUM_SEGMENTS_PER_SEQ", 16), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_FP8", 0), ("WINDOW_SEGMENTS", 0), ("num_query_heads", 16)], tune: &[("HEAD_SIZE_PADDED", 128)], texts: &[("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("num_seqs", I32), p("out_scale_inv", F32Bits), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("block_table_stride", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_reduce_bf16_qh16_g2_d128_s16_w1024`.
#[rustfmt::skip]
pub const VUA_REDUCE_BF16_QH16_G2_D128_S16_W1024: Binary = Binary { entry: "vua_reduce_bf16_qh16_g2_d128_s16_w1024", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 8), ("HEAD_SIZE", 128), ("NUM_SEGMENTS_PER_SEQ", 16), ("SLIDING_WINDOW", 1024), ("TILE_SIZE", 32), ("USE_FP8", 0), ("WINDOW_SEGMENTS", 1), ("num_query_heads", 16)], tune: &[("HEAD_SIZE_PADDED", 128)], texts: &[("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("num_seqs", I32), p("out_scale_inv", F32Bits), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("block_table_stride", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_reduce_bf16_qh16_g2_d128_s64`.
#[rustfmt::skip]
pub const VUA_REDUCE_BF16_QH16_G2_D128_S64: Binary = Binary { entry: "vua_reduce_bf16_qh16_g2_d128_s64", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 8), ("HEAD_SIZE", 128), ("NUM_SEGMENTS_PER_SEQ", 64), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_FP8", 0), ("WINDOW_SEGMENTS", 0), ("num_query_heads", 16)], tune: &[("HEAD_SIZE_PADDED", 128)], texts: &[("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("num_seqs", I32), p("out_scale_inv", F32Bits), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("block_table_stride", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_reduce_bf16_qh16_g4_d128_s16`.
#[rustfmt::skip]
pub const VUA_REDUCE_BF16_QH16_G4_D128_S16: Binary = Binary { entry: "vua_reduce_bf16_qh16_g4_d128_s16", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 4), ("HEAD_SIZE", 128), ("NUM_SEGMENTS_PER_SEQ", 16), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_FP8", 0), ("WINDOW_SEGMENTS", 0), ("num_query_heads", 16)], tune: &[("HEAD_SIZE_PADDED", 128)], texts: &[("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("num_seqs", I32), p("out_scale_inv", F32Bits), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("block_table_stride", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_reduce_bf16_qh16_g4_d128_s32`.
#[rustfmt::skip]
pub const VUA_REDUCE_BF16_QH16_G4_D128_S32: Binary = Binary { entry: "vua_reduce_bf16_qh16_g4_d128_s32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 4), ("HEAD_SIZE", 128), ("NUM_SEGMENTS_PER_SEQ", 32), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_FP8", 0), ("WINDOW_SEGMENTS", 0), ("num_query_heads", 16)], tune: &[("HEAD_SIZE_PADDED", 128)], texts: &[("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("num_seqs", I32), p("out_scale_inv", F32Bits), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("block_table_stride", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_reduce_bf16_qh16_g4_d128_s64`.
#[rustfmt::skip]
pub const VUA_REDUCE_BF16_QH16_G4_D128_S64: Binary = Binary { entry: "vua_reduce_bf16_qh16_g4_d128_s64", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 4), ("HEAD_SIZE", 128), ("NUM_SEGMENTS_PER_SEQ", 64), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_FP8", 0), ("WINDOW_SEGMENTS", 0), ("num_query_heads", 16)], tune: &[("HEAD_SIZE_PADDED", 128)], texts: &[("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("num_seqs", I32), p("out_scale_inv", F32Bits), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("block_table_stride", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_reduce_bf16_qh32_g4_d128_s16`.
#[rustfmt::skip]
pub const VUA_REDUCE_BF16_QH32_G4_D128_S16: Binary = Binary { entry: "vua_reduce_bf16_qh32_g4_d128_s16", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 4), ("HEAD_SIZE", 128), ("NUM_SEGMENTS_PER_SEQ", 16), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_FP8", 0), ("WINDOW_SEGMENTS", 0), ("num_query_heads", 32)], tune: &[("HEAD_SIZE_PADDED", 128)], texts: &[("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("num_seqs", I32), p("out_scale_inv", F32Bits), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("block_table_stride", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_reduce_bf16_qh32_g4_d128_s32`.
#[rustfmt::skip]
pub const VUA_REDUCE_BF16_QH32_G4_D128_S32: Binary = Binary { entry: "vua_reduce_bf16_qh32_g4_d128_s32", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 4), ("HEAD_SIZE", 128), ("NUM_SEGMENTS_PER_SEQ", 32), ("SLIDING_WINDOW", 0), ("TILE_SIZE", 16), ("USE_FP8", 0), ("WINDOW_SEGMENTS", 0), ("num_query_heads", 32)], tune: &[("HEAD_SIZE_PADDED", 128)], texts: &[("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("num_seqs", I32), p("out_scale_inv", F32Bits), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("block_table_stride", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `vua_reduce_bf16_qh8_d256_s16`.
#[rustfmt::skip]
pub const VUA_REDUCE_BF16_QH8_D256_S16: Binary = Binary { entry: "vua_reduce_bf16_qh8_d256_s16", call: Code, block: [256, 1, 1], consts: &[("BLOCK_Q", 2), ("HEAD_SIZE", 256), ("NUM_SEGMENTS_PER_SEQ", 16), ("TILE_SIZE", 16), ("USE_FP8", 0), ("num_query_heads", 8)], tune: &[("HEAD_SIZE_PADDED", 256)], texts: &[("FP8_MAX", "448.0"), ("FP8_MIN", "-448.0")], picks: &[], masks: &["BLOCK_Q"],
    params: &[by(16, r("output_ptr", PtrTo(bf16))), by(16, r("segm_output_ptr", PtrTo(f32))), by(16, r("segm_max_ptr", PtrTo(f32))), by(16, r("segm_expsum_ptr", PtrTo(f32))), by(16, r("seq_lens_ptr", PtrTo(i32))), p("num_seqs", I32), p("out_scale_inv", F32Bits), by(16, p("output_stride_0", I64)), by(16, p("output_stride_1", I64)), by(16, p("block_table_stride", I64)), by(16, r("query_start_len_ptr", PtrTo(i32))), p("global_scratch", NullPtr), p("profile_scratch", NullPtr)], structs: &[] };
/// `wvsplitk_bf16_k2048_y2_u2_n1`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_K2048_Y2_U2_N1: Binary = Binary { entry: "wvsplitk_bf16_k2048_y2_u2_n1", call: Code, block: [64, 16, 1], consts: &[("WV_N", 1), ("WV_YTILE", 2), ("LOADED", 8), ("NUMBERS_MOST", 1073741824)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_k2048_y2_u2_n2`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_K2048_Y2_U2_N2: Binary = Binary { entry: "wvsplitk_bf16_k2048_y2_u2_n2", call: Code, block: [64, 16, 1], consts: &[("WV_N", 2), ("WV_YTILE", 2)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_k2048_y2_u2_n3`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_K2048_Y2_U2_N3: Binary = Binary { entry: "wvsplitk_bf16_k2048_y2_u2_n3", call: Code, block: [64, 16, 1], consts: &[("WV_N", 3), ("WV_YTILE", 2)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_k2048_y2_u2_n4`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_K2048_Y2_U2_N4: Binary = Binary { entry: "wvsplitk_bf16_k2048_y2_u2_n4", call: Code, block: [64, 16, 1], consts: &[("WV_N", 4), ("WV_YTILE", 2)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_k2048_y2_u2_n5`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_K2048_Y2_U2_N5: Binary = Binary { entry: "wvsplitk_bf16_k2048_y2_u2_n5", call: Code, block: [64, 16, 1], consts: &[("WV_N", 5), ("WV_YTILE", 2)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_k2048_y3_u2_n2`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_K2048_Y3_U2_N2: Binary = Binary { entry: "wvsplitk_bf16_k2048_y3_u2_n2", call: Code, block: [64, 16, 1], consts: &[("WV_N", 2), ("WV_YTILE", 3)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_k2048_y3_u2_n3`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_K2048_Y3_U2_N3: Binary = Binary { entry: "wvsplitk_bf16_k2048_y3_u2_n3", call: Code, block: [64, 16, 1], consts: &[("WV_N", 3), ("WV_YTILE", 3)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_k2048_y3_u2_n4`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_K2048_Y3_U2_N4: Binary = Binary { entry: "wvsplitk_bf16_k2048_y3_u2_n4", call: Code, block: [64, 16, 1], consts: &[("WV_N", 4), ("WV_YTILE", 3)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_k2048_y3_u2_n5`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_K2048_Y3_U2_N5: Binary = Binary { entry: "wvsplitk_bf16_k2048_y3_u2_n5", call: Code, block: [64, 16, 1], consts: &[("WV_N", 5), ("WV_YTILE", 3)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_k2048_y4_u1_n4`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_K2048_Y4_U1_N4: Binary = Binary { entry: "wvsplitk_bf16_k2048_y4_u1_n4", call: Code, block: [64, 16, 1], consts: &[("WV_N", 4), ("WV_YTILE", 4), ("LOADED", 8), ("NUMBERS_MOST", 1073741824)], tune: &[("WV_UNRL", 1)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_k2048_y4_u2_n2`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_K2048_Y4_U2_N2: Binary = Binary { entry: "wvsplitk_bf16_k2048_y4_u2_n2", call: Code, block: [64, 16, 1], consts: &[("WV_N", 2), ("WV_YTILE", 4)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_k2048_y4_u2_n3`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_K2048_Y4_U2_N3: Binary = Binary { entry: "wvsplitk_bf16_k2048_y4_u2_n3", call: Code, block: [64, 16, 1], consts: &[("WV_N", 3), ("WV_YTILE", 4)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_k2048_y4_u2_n5`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_K2048_Y4_U2_N5: Binary = Binary { entry: "wvsplitk_bf16_k2048_y4_u2_n5", call: Code, block: [64, 16, 1], consts: &[("WV_N", 5), ("WV_YTILE", 4)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_mf_y2_u1_n3`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_MF_Y2_U1_N3: Binary = Binary { entry: "wvsplitk_bf16_mf_y2_u1_n3", call: Code, block: [64, 16, 1], consts: &[("WV_N", 3), ("WV_YTILE", 2), ("LOADED", 8), ("NUMBERS_MOST", 1073741824)], tune: &[("WV_UNRL", 1), ("__HIP__MI3XX__", 1)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_mf_y2_u1_n4`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_MF_Y2_U1_N4: Binary = Binary { entry: "wvsplitk_bf16_mf_y2_u1_n4", call: Code, block: [64, 16, 1], consts: &[("WV_N", 4), ("WV_YTILE", 2), ("LOADED", 8), ("NUMBERS_MOST", 1073741824)], tune: &[("WV_UNRL", 1), ("__HIP__MI3XX__", 1)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_y2_u1_n1`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_Y2_U1_N1: Binary = Binary { entry: "wvsplitk_bf16_y2_u1_n1", call: Code, block: [64, 16, 1], consts: &[("WV_N", 1), ("WV_YTILE", 2), ("LOADED", 8), ("NUMBERS_MOST", 1073741824)], tune: &[("WV_UNRL", 1)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_y2_u1_n2`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_Y2_U1_N2: Binary = Binary { entry: "wvsplitk_bf16_y2_u1_n2", call: Code, block: [64, 16, 1], consts: &[("WV_N", 2), ("WV_YTILE", 2), ("LOADED", 8), ("NUMBERS_MOST", 1073741824)], tune: &[("WV_UNRL", 1)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_y2_u1_n3`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_Y2_U1_N3: Binary = Binary { entry: "wvsplitk_bf16_y2_u1_n3", call: Code, block: [64, 16, 1], consts: &[("WV_N", 3), ("WV_YTILE", 2), ("LOADED", 8), ("NUMBERS_MOST", 1073741824)], tune: &[("WV_UNRL", 1)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_y2_u1_n4`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_Y2_U1_N4: Binary = Binary { entry: "wvsplitk_bf16_y2_u1_n4", call: Code, block: [64, 16, 1], consts: &[("WV_N", 4), ("WV_YTILE", 2), ("LOADED", 8), ("NUMBERS_MOST", 1073741824)], tune: &[("WV_UNRL", 1)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_bf16_y4_u1_n2`.
#[rustfmt::skip]
pub const WVSPLITK_BF16_Y4_U1_N2: Binary = Binary { entry: "wvsplitk_bf16_y4_u1_n2", call: Code, block: [64, 16, 1], consts: &[("WV_N", 2), ("WV_YTILE", 4)], tune: &[("WV_UNRL", 1)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_hf_bf16_k2048_y2_u2_n1`.
#[rustfmt::skip]
pub const WVSPLITK_HF_BF16_K2048_Y2_U2_N1: Binary = Binary { entry: "wvsplitk_hf_bf16_k2048_y2_u2_n1", call: Code, block: [64, 16, 1], consts: &[("WV_N", 1), ("WV_YTILE", 2)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_hf_bf16_k2048_y2_u2_n2`.
#[rustfmt::skip]
pub const WVSPLITK_HF_BF16_K2048_Y2_U2_N2: Binary = Binary { entry: "wvsplitk_hf_bf16_k2048_y2_u2_n2", call: Code, block: [64, 16, 1], consts: &[("WV_N", 2), ("WV_YTILE", 2)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_hf_bf16_k2048_y2_u2_n3`.
#[rustfmt::skip]
pub const WVSPLITK_HF_BF16_K2048_Y2_U2_N3: Binary = Binary { entry: "wvsplitk_hf_bf16_k2048_y2_u2_n3", call: Code, block: [64, 16, 1], consts: &[("WV_N", 3), ("WV_YTILE", 2)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_hf_bf16_k2048_y2_u2_n4`.
#[rustfmt::skip]
pub const WVSPLITK_HF_BF16_K2048_Y2_U2_N4: Binary = Binary { entry: "wvsplitk_hf_bf16_k2048_y2_u2_n4", call: Code, block: [64, 16, 1], consts: &[("WV_N", 4), ("WV_YTILE", 2)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `wvsplitk_hf_bf16_k2048_y2_u2_n5`.
#[rustfmt::skip]
pub const WVSPLITK_HF_BF16_K2048_Y2_U2_N5: Binary = Binary { entry: "wvsplitk_hf_bf16_k2048_y2_u2_n5", call: Code, block: [64, 16, 1], consts: &[("WV_N", 5), ("WV_YTILE", 2)], tune: &[("WV_UNRL", 2)], texts: &[], picks: &["WV_N"], masks: &[],
    params: &[p("K", I32), p("Kbp", I32), p("Kap", I32), p("M", I32), p("Bx", I32), p("By", I32), by(16, p("B", PtrTo(bf16))), by(16, p("A", PtrTo(bf16))), p("BIAS", PtrTo(bf16)), by(2, p("C", PtrTo(bf16))), p("_WvPrGrp", I32), p("CuCount", I32)], structs: &[] };
/// `zero_fill_16b`.
#[rustfmt::skip]
pub const ZERO_FILL_16B: Binary = Binary { entry: "zero_fill_16b", call: Code, block: [256, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[],
    params: &[by(16, p("dst", PtrTo(bf16))), p("n", I64)], structs: &[] };

/// Every binary of this file, sorted by entry.
#[rustfmt::skip]
pub const ALL: &[&Binary] = &[
    &ADD_RMS_BF16_H_N2048,
    &ARGMAX_PACK_BF16,
    &ARGMAX_PICK_U64,
    &ATTN_PREP_BF16_QH8_KVH1_D256_H32_P64,
    &CAR_1STAGE_BF16_W2,
    &CK_PAGED_BF16_H128_P16_M128,
    &CONV_ROWS_FWD_BF16_CD4096_W4,
    &CONV_ROWS_FWD_BF16_CD4096_W4_HS32,
    &CONV_ROWS_UPDATE_BF16_CD4096_W4,
    &CONV_TAPS_GATHER_BF16_CD4096_W4,
    &CONV_TAPS_SCATTER_BF16_CD4096_W4,
    &EMBED_GATHER_BF16,
    &EMBED_GATHER_SCALED_BF16_G3,
    &EMBED_ROWS_BF16,
    &FED_STORE_I64,
    &FEW_ROWS_BY_INPUT_N12,
    &FEW_ROWS_BY_INPUT_N16,
    &FEW_ROWS_BY_INPUT_N4,
    &FEW_ROWS_BY_INPUT_N8,
    &FLA_GDN_CHAIN_BF16_H8_HV16_K128,
    &FLA_GDN_CHAIN_FRESH_BF16_H8_HV16_K128,
    &FLA_GDN_DECODE_BF16_H8_HV16_K128,
    &FLA_GDN_DECODE_BF16_H8_HV16_K128_AB6176_I32,
    &FLA_GNORM_DECODE_BF16_HV16_V128,
    &FLA_GNORM_ROWS_BF16_V128_RPB1,
    &FLA_GNORM_ROWS_BF16_V128_RPB2,
    &FLA_GNORM_ROWS_BF16_V128_RPB4,
    &GATE_MUL_BF16_QH8_D256,
    &GATHER_ROWS_I64_B256,
    &GDN_CHUNK_O_BF16_HV16_K128_BT64,
    &GDN_CUMSUM_F32_HV16_BT64,
    &GDN_DELTA_H_BF16_HV16_K128_BT64,
    &GDN_ENTRY_ZERO_F32_HV16_K128,
    &GDN_KKT_BF16_HV16_K128_BT64,
    &GDN_POST_CONV_BF16_H8_HV16_K128,
    &GDN_POST_CONV_BF16_H8_HV16_K128_ABF16,
    &GDN_SOLVE_TRIL_HV16_BT64,
    &GDN_STATE_GATHER_F32_HV16_K128,
    &GDN_STATE_GATHER_F32_HV16_K128_I32,
    &GDN_STATE_SCATTER_F32_HV16_K128,
    &GDN_STATE_SCATTER_F32_HV16_K128_I32,
    &GDN_WY_BF16_HV16_K128_BT64,
    &GDN_Z_COMPACT_BF16_HV16_V128,
    &GUARD_ARGMAX,
    &GUARD_TOPK,
    &HEAD_ROWS_BF16,
    &IDS_COMPARE,
    &IDS_COMPARE_PER32,
    &IDS_PACK_BF16,
    &IDS_PACK_BF16_PER32,
    &IND_02BB28E7,
    &IND_07BF9FF7,
    &IND_172C63C5,
    &IND_18337A41,
    &IND_1A0FD7A7,
    &IND_1B2C1180,
    &IND_1CF6D850,
    &IND_1FBD4E9C,
    &IND_267AF156,
    &IND_26FEDC48,
    &IND_2E2ABE9D,
    &IND_2E3EC014,
    &IND_3856DFAD,
    &IND_3C1397AF,
    &IND_3ECB872D,
    &IND_4AA7C4F3,
    &IND_56B0E755,
    &IND_5727E995,
    &IND_5E0A4A05,
    &IND_60F5C213,
    &IND_6D55453E,
    &IND_700ACEF5,
    &IND_73E39E03,
    &IND_8111EC2B,
    &IND_835FD1EB,
    &IND_86034D73,
    &IND_8694C5E8,
    &IND_8936FE52,
    &IND_8F5B9A4E,
    &IND_90E4A098,
    &IND_94397B21,
    &IND_9D66AF79,
    &IND_9D6D4E4B,
    &IND_A100ECFF,
    &IND_A35AFD45,
    &IND_B344CC49,
    &IND_B7DC15AE,
    &IND_C66C7414,
    &IND_D4728F66,
    &IND_D4AE164F,
    &IND_D950B47B,
    &IND_D9B32A69,
    &IND_DA55BF16,
    &IND_E0025047,
    &IND_E15BCAED,
    &IND_E8DD7A8E,
    &IND_EFC71619,
    &IND_F0484978,
    &IND_F6ACC0C1,
    &IND_F6B4122A,
    &IND_FB6390EB,
    &KV_WRITE_BF16_KVH1_D256_P64,
    &KV_WRITE_BF16_KVH4_D128_P16,
    &KV_WRITE_BF16_KVH8_D128_P16,
    &LAST_PAGES,
    &LOGITS_PERMUTE_BF16_W2_VH124160,
    &LOGITS_PERMUTE_BF16_W2_VH131104,
    &LOGITS_PERMUTE_BF16_W2_VH64128,
    &MFMA_PROBE_BF16_16X16X16,
    &MFMA_PROBE_BF16_32X32X8,
    &MOE_TOPK_BF16_E256_K8,
    &PFX_FWD_BF16_QH16_KVH4_D128_P16,
    &PFX_FWD_BF16_QH16_KVH8_D128_P16,
    &PFX_FWD_BF16_QH16_KVH8_D128_P16_W1024,
    &PFX_FWD_BF16_QH32_KVH8_D128_P16,
    &PROMPTS_PARTED,
    &RANGES_ADDED,
    &RMSNORM_BF16,
    &ROPE_ROWS_GATHER_BF16,
    &ROPE_TABLE_BF16,
    &ROWS_LAID,
    &SAMPLE_BF16,
    &SCALE_ROWS_BF16_G3,
    &SGL_CONV1D_CHAIN_VERIFY_BF16_CD4096_W4_T2,
    &SGL_CONV1D_CHAIN_VERIFY_BF16_CD4096_W4_T3,
    &SGL_CONV1D_CHAIN_VERIFY_BF16_CD4096_W4_T4,
    &SGL_CONV1D_TREE_VERIFY_BF16_CD4096_W4_T16,
    &SGL_CONV1D_TREE_VERIFY_BF16_CD4096_W4_T8,
    &SGL_GDN_ROWS_BF16_H8_HV16_K128,
    &STARTS_PARTED,
    &STATE_SLOTS_COPY_W262144,
    &STATE_SLOTS_COPY_W6144,
    &STATE_UNIT_INIT_U262144_S16,
    &STATE_UNIT_INIT_U6144_S6,
    &STORE_BY_INPUT_BF16,
    &UATTN_BF16_QH16_KVH4_D128_P16_R32,
    &UATTN_BF16_QH16_KVH4_D128_P16_R32_M128,
    &UATTN_BF16_QH16_KVH8_D128_P16,
    &UATTN_BF16_QH16_KVH8_D128_P16_M128,
    &UATTN_BF16_QH16_KVH8_D128_P16_MM8,
    &UATTN_BF16_QH16_KVH8_D128_P16_W1024,
    &UATTN_BF16_QH16_KVH8_D128_P16_W1024_MM8,
    &UATTN_BF16_QH16_KVH8_D128_P16_W1024_R32,
    &UATTN_BF16_QH16_KVH8_D128_P16_W1024_R32_M128,
    &UATTN_BF16_QH32_KVH8_D128_P16_R32,
    &UATTN_BF16_QH32_KVH8_D128_P16_R32_M128,
    &UATTN_BF16_QH8_KVH1_D256_P64,
    &VIT_FWD_BF16_D72_M128_N32,
    &VLLM_GELU_TANH_MUL_BF16_V8,
    &VUA_DECODE_BF16_QH16_G2_D128_P16_S16,
    &VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024,
    &VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024_R32,
    &VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024_ROWS_R32,
    &VUA_DECODE_BF16_QH16_G2_D128_P16_S64,
    &VUA_DECODE_BF16_QH16_G4_D128_P16_S16_R32,
    &VUA_DECODE_BF16_QH16_G4_D128_P16_S32_R32,
    &VUA_DECODE_BF16_QH16_G4_D128_P16_S64_R32,
    &VUA_DECODE_BF16_QH32_G4_D128_P16_S16_R32,
    &VUA_DECODE_BF16_QH32_G4_D128_P16_S32_R32,
    &VUA_DECODE_BF16_QH8_G8_D256_P64_S16,
    &VUA_REDUCE_BF16_QH16_G2_D128_S16,
    &VUA_REDUCE_BF16_QH16_G2_D128_S16_W1024,
    &VUA_REDUCE_BF16_QH16_G2_D128_S64,
    &VUA_REDUCE_BF16_QH16_G4_D128_S16,
    &VUA_REDUCE_BF16_QH16_G4_D128_S32,
    &VUA_REDUCE_BF16_QH16_G4_D128_S64,
    &VUA_REDUCE_BF16_QH32_G4_D128_S16,
    &VUA_REDUCE_BF16_QH32_G4_D128_S32,
    &VUA_REDUCE_BF16_QH8_D256_S16,
    &WVSPLITK_BF16_K2048_Y2_U2_N1,
    &WVSPLITK_BF16_K2048_Y2_U2_N2,
    &WVSPLITK_BF16_K2048_Y2_U2_N3,
    &WVSPLITK_BF16_K2048_Y2_U2_N4,
    &WVSPLITK_BF16_K2048_Y2_U2_N5,
    &WVSPLITK_BF16_K2048_Y3_U2_N2,
    &WVSPLITK_BF16_K2048_Y3_U2_N3,
    &WVSPLITK_BF16_K2048_Y3_U2_N4,
    &WVSPLITK_BF16_K2048_Y3_U2_N5,
    &WVSPLITK_BF16_K2048_Y4_U1_N4,
    &WVSPLITK_BF16_K2048_Y4_U2_N2,
    &WVSPLITK_BF16_K2048_Y4_U2_N3,
    &WVSPLITK_BF16_K2048_Y4_U2_N5,
    &WVSPLITK_BF16_MF_Y2_U1_N3,
    &WVSPLITK_BF16_MF_Y2_U1_N4,
    &WVSPLITK_BF16_Y2_U1_N1,
    &WVSPLITK_BF16_Y2_U1_N2,
    &WVSPLITK_BF16_Y2_U1_N3,
    &WVSPLITK_BF16_Y2_U1_N4,
    &WVSPLITK_BF16_Y4_U1_N2,
    &WVSPLITK_HF_BF16_K2048_Y2_U2_N1,
    &WVSPLITK_HF_BF16_K2048_Y2_U2_N2,
    &WVSPLITK_HF_BF16_K2048_Y2_U2_N3,
    &WVSPLITK_HF_BF16_K2048_Y2_U2_N4,
    &WVSPLITK_HF_BF16_K2048_Y2_U2_N5,
    &ZERO_FILL_16B,
];

const _: () = all_laid_out(ALL);

/// The builds with a pointer of which no witness says what it is to: no contract is asked what its
/// buffer holds there. One that
/// joins them is one check less.
#[rustfmt::skip]
const _: () = coral_plan_schema::binary::untyped(ALL, &[
    "argmax_pack_bf16",
    "argmax_pick_u64",
    "car_1stage_bf16_w2",
    "fed_store_i64",
    "gate_mul_bf16_qh8_d256",
    "gdn_entry_zero_f32_hv16_k128",
    "guard_argmax",
    "guard_topk",
    "ids_compare",
    "ids_compare_per32",
    "ids_pack_bf16",
    "ids_pack_bf16_per32",
    "mfma_probe_bf16_16x16x16",
    "mfma_probe_bf16_32x32x8",
    "rope_table_bf16",
]);
