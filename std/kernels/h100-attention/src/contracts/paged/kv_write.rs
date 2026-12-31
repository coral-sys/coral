//! The store of a step's keys and values into the pool.
use crate::binaries::code::*;
use crate::pools::{HEADS_16_16, HEADS_16_2, HEADS_16_4, HEADS_32_8};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::paged::{kv_store, PagedKv};

/// vLLM's KV write, one block a token; a token whose slot is below 0 stores nothing. `FUSED` is the
/// stride of the values' rows: they are read out of the fused row of q, k and v. The heads lie one
/// after the other (`head_stride` is the head's size), so the kernel copies a row whole. This build
/// scales nothing: it never reads the two scales, whose stride has to be 0 for that copy. In the
/// second variant the model turns 64 of a head's 256 values, and the fused row holds q with a gate
/// as wide, k and v. The last is DeepSeek-V2-Lite's drafter, whose keys and values are each a
/// product of their own.
#[kernel_contract(
    { binary: VLLM_KV_WRITE_FLASH_BF16_B512, S: HEADS_32_8, HIDDEN: 4096, FUSED: 6144, TURNED: 128, JOINED: false, on: ONE_GPU },
    { binary: VLLM_KV_WRITE_FLASH_BF16_B512, S: HEADS_16_2, HIDDEN: 2048, FUSED: 9216, TURNED: 64, JOINED: true, on: UNSERVED },
    { binary: VLLM_KV_WRITE_FLASH_BF16_B512, S: HEADS_16_4, HIDDEN: 4096, FUSED: 3072, TURNED: 128, JOINED: false, on: TWO_GPU_HALF },
    { binary: VLLM_KV_WRITE_FLASH_BF16_B512, S: HEADS_16_16, HIDDEN: 2048, FUSED: 2048, TURNED: 128, JOINED: false, on: UNSERVED },
)]
pub fn kv_write<
    const S: PagedKv,
    const HIDDEN: usize,
    const FUSED: usize,
    const TURNED: usize,
    const JOINED: bool,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: kv_store::Buffers<bf16, S, HIDDEN, FUSED, TURNED, JOINED, tokens, requests, pages, slots>,
) {
    let l = launch(
        [ROWS],
        binary {
            key: &io.k,
            value: &io.v,
            key_cache: io.kv + S.K_AT,
            value_cache: io.kv + S.V_AT,
            slot_mapping: &io.slots,
            block_stride: S.PAGE_BYTES / size(bf16),
            page_stride: S.KV,
            head_stride: S.HEAD,
            key_stride: S.KV,
            value_stride: FUSED,
            num_heads: S.KV_HEADS,
            head_size: S.HEAD,
            block_size: S.PAGE,
            k_scale: NULL,
            v_scale: NULL,
            kv_scale_stride: 0,
        },
    );
    kv_store(l, io);
    in_ranges![];
    requires![PAGES <= S.MAX_PAGES];
}
