//! The attention of Gemma 3's vision tower.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::picture::picture_attention_rows;

/// vLLM's kernel for vision encoders, one program for each block of `BLOCK_M` rows of a head, for
/// the rows of a picture that one of two cards computes, each over all keys: as many blocks as they
/// fill. The queries stand in the place of the sinks too, which this build never reads. A head's
/// numbers are multiplied in two parts, `MAIN` and `TAIL` wide, and `KEYS` keys are loaded at a
/// time. `SCALE_BITS` is `1 / (root(72) * ln 2)`.
///
/// It counts the queries from `first`, as the keys, so the build takes one picture.
/// It masks a block's rows by the number of the places and not by that of the rows, so the rows
/// have to fill whole blocks: in one that they do not fill it would read and write behind them.
#[kernel_contract(
    { binary: VIT_FWD_BF16_D72_M128_N32, OWN: 2048, PLACES: 4096, HEADS: 16, HEAD: 72, MAIN: 64, TAIL: 16, KEYS: 32, SCALE_BITS: 0x3E2E_1A92, on: UNSERVED },
)]
pub fn attend_picture_rows<
    const OWN: usize,
    const PLACES: usize,
    const HEADS: usize,
    const HEAD: usize,
    const MAIN: usize,
    const TAIL: usize,
    const KEYS: usize,
    const SCALE_BITS: u32,
    BLOCK_M: Of<binary>,
    rows: Live<ROWS>,
>(
    io: picture_attention_rows::Buffers<bf16, OWN, PLACES, HEADS, HEAD, rows>,
) {
    built(binary {
        Lk: HEAD,
        BLOCK_DMODEL: MAIN,
        BLOCK_DMODEL_TAIL: TAIL,
        BLOCK_N: KEYS,
        kv_group_num: 1,
        IS_CAUSAL: 0,
        SLIDING_WINDOW_Q: 0,
        SLIDING_WINDOW_K: 0,
        USE_SINKS: 0,
        SINKS_BIAS_KEY0: 0,
        HEAD_STRIDE_ALIGNED_8: 1,
    });
    let l = launch(
        [ROWS, HEADS, div_ceil(OWN, BLOCK_M)],
        binary {
            Q: &io.q,
            K: &io.k,
            V: &io.v,
            Sinks: io.q,
            sm_scale: bits(SCALE_BITS),
            B_Start_Loc: &io.first,
            B_Seqlen: &io.many,
            Out: &mut io.out,
            stride_qbs: HEADS * HEAD,
            stride_qh: HEAD,
            stride_kbs: HEADS * HEAD,
            stride_kh: HEAD,
            stride_vbs: HEADS * HEAD,
            stride_vh: HEAD,
            stride_obs: HEADS * HEAD,
            stride_oh: HEAD,
        },
    );
    requires![ROWS == 1];
    checks![HEAD <= MAIN + TAIL, OWN <= PLACES, OWN % BLOCK_M == 0];
    in_ranges![];
    picture_attention_rows(l, io);
}
