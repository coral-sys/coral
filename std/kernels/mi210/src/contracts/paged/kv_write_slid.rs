//! The store of a step's keys and values for a layer whose old pages leave.
use crate::binaries::code::*;
use crate::pools::HEADS_16_8;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::paged::{kv_store_slid, write_build, write_strides, PagedKv};

/// The kernel of [`super::kv_write`], launched the same way: it is given no table, so only what the
/// plan has to show differs.
#[kernel_contract(
    { binary: KV_WRITE_BF16_KVH8_D128_P16, S: HEADS_16_8, HIDDEN: 5376, FUSED: 4096, on: UNSERVED },
)]
pub fn kv_write_slid<
    const S: PagedKv,
    const HIDDEN: usize,
    const FUSED: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    ROWS_MOST: Of<binary>,
>(
    io: kv_store_slid::Buffers<bf16, S, HIDDEN, FUSED, tokens, requests, pages, slots>,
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
    kv_store_slid(l, io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}
