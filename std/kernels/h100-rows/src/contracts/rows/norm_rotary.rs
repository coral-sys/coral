//! What makes the queries and keys ready for attention.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::row::norm_rotary_gate;

/// vLLM's norm, rotation and gate in one launch, Qwen3.6's sizes: a block a head, the query heads
/// first. It reads the table at every captured row's position and tests none, so a row past the
/// live ones needs a position inside the table too, any one. The three rows of positions that the
/// model gives a token are equal in text, and this build (`HAS_MROPE` off) takes one. The build
/// spells its epsilon `1e-06`; the row has it as a fraction, and nothing but the reader compares
/// the two.
#[kernel_contract(
    { binary: QKNR_ROPE_GATE_BF16_QH16_KVH2_D256_R64, HEADS: 16, KV_HEADS: 2, HEAD: 256, TURNED: 64, HALF: 32, TABLE_ROWS: 262_144, EPS_NUM: 1, EPS_DEN: 1_000_000, on: UNSERVED },
)]
pub fn norm_rotary<
    const HEADS: usize,
    const KV_HEADS: usize,
    const HEAD: usize,
    const TURNED: usize,
    const HALF: usize,
    const TABLE_ROWS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    rows: Live<ROWS>,
>(
    io: norm_rotary_gate::Buffers<
        bf16,
        HEADS,
        KV_HEADS,
        HEAD,
        TURNED,
        HALF,
        TABLE_ROWS,
        EPS_NUM,
        EPS_DEN,
        rows,
    >,
) {
    built(binary {
        num_q_heads: HEADS,
        num_kv_heads: KV_HEADS,
        head_dim: HEAD,
        HEAD_BLOCK: HEAD,
        rotary_dim: TURNED,
        half_rotary: HALF,
        ROT_HALF_BLOCK: HALF,
        HAS_PASS: 1,
        norm_beta: "1.0",
        eps: "1e-06",
        INPUT_DTYPE: "bf16",
        HAS_MROPE: 0,
        MROPE_SECTION_H: 0,
        MROPE_SECTION_W: 0,
        positions_stride_t: 1,
    });
    let l = launch(
        [ROWS, HEADS + KV_HEADS],
        binary {
            q_gate_ptr: io.qkv,
            k_ptr: io.qkv + size(bf16) * HEADS * (HEAD + HEAD),
            q_out_ptr: &mut io.q_out,
            k_out_ptr: &mut io.k_out,
            gate_out_ptr: &mut io.gate,
            q_weight_ptr: &flat(io.w_q, ROWS),
            k_weight_ptr: &flat(io.w_k, ROWS),
            cos_sin_cache_ptr: &io.rope_table,
            positions_ptr: &io.pos,
            q_gate_stride_t: (HEADS + KV_HEADS) * (HEAD + HEAD),
            k_stride_t: (HEADS + KV_HEADS) * (HEAD + HEAD),
            q_out_stride_t: HEADS * HEAD,
            k_out_stride_t: KV_HEADS * HEAD,
            gate_out_stride_t: HEADS * HEAD,
            cache_stride_p: TURNED,
            positions_stride_m: 0,
        },
    );
    norm_rotary_gate(l, io);
    in_ranges![];
}
