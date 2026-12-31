//! The store of a step's keys and values into the pool.
use crate::binaries::code::*;
use crate::pools::{HEADS_16_4, HEADS_16_8, HEADS_32_8};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::paged::{kv_store, write_build, write_strides, PagedKv};

/// vLLM's KV write, one block a token, so a block has to take the whole row: `TILE_SIZE`. `HIDDEN`
/// are the inputs of the product that made the values, `FUSED` the numbers from one row of it to
/// the next: the last two rows are a draft head's, whose products read two rows of the model's
/// width, and make q, k and v, or k and v alone.
#[kernel_contract(
    { binary: KV_WRITE_BF16_KVH8_D128_P16, S: HEADS_32_8, HIDDEN: 4096, FUSED: 6144, on: ONE_GPU },
    { binary: KV_WRITE_BF16_KVH4_D128_P16, S: HEADS_16_4, HIDDEN: 4096, FUSED: 3072, on: TWO_GPU_HALF },
    { binary: KV_WRITE_BF16_KVH8_D128_P16, S: HEADS_16_8, HIDDEN: 5376, FUSED: 4096, on: UNSERVED },
    { binary: KV_WRITE_BF16_KVH4_D128_P16, S: HEADS_16_4, HIDDEN: 8192, FUSED: 3072, on: UNSERVED },
    { binary: KV_WRITE_BF16_KVH4_D128_P16, S: HEADS_16_4, HIDDEN: 8192, FUSED: 1024, on: UNSERVED },
)]
pub fn kv_write<
    const S: PagedKv,
    const HIDDEN: usize,
    const FUSED: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    ROWS_MOST: Of<binary>,
>(
    io: kv_store::Buffers<bf16, S, HIDDEN, FUSED, 0, false, tokens, requests, pages, slots>,
) {
    built(binary {
        ..write_build::<S>()
    });
    let l = launch(
        [ROWS],
        binary {
            key_ptr: &io.k,
            value_ptr: &io.v,
            key_cache_ptr: io.kv + S.K_AT,
            value_cache_ptr: io.kv + S.V_AT,
            slot_mapping_ptr: &io.slots,
            ..write_strides::<bf16, S, FUSED>()
        },
    );
    kv_store(l, io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}
