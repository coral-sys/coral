//! What a text names comes from the root: the builders, and the builds and pools.
//! kv_write, kv_store and the parts of facts below it, each launch said, and a small text for the
//! signs.
use crate::*;
use coral_kernel_contract_forms::{kernel_contract, part};

/// What every store of a step's rows asks of their pool rows, whatever the table lists: each is a
/// row of the pool, no two are one, and those past the live ones store nothing.
#[part]
pub fn kv_rows<const PAGE: usize, n: Live<ROWS>, pages: Live<PAGES, 1>>(slots: In![i64; n]) {
    facts![
        forall |t < n| 0 <= slots[t] ==> slots[t] < PAGE * pages,
        distinct |t < n| 0 <= slots[t] ==> slots[t],
        forall |t < ROWS - n| slots[t + n] < 0,
    ];
}

/// [`kv_rows`] where the table lists every page of a request: `slots[t]` is the pool row of row
/// `t`'s position, and no row in use is written. `held` are the table's rows. The sizes are the
/// pool's: positions a page, pages a request, the longest request and the most requests.
#[part]
pub fn slots_of<
    const PAGE: usize,
    const TABLE_ROW: usize,
    const MAX_LEN: usize,
    const MAX_SLOTS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    slots: In![i64; n],
    table: Table![i32; REQS of held <= MAX_SLOTS, TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    let last = |t, r| lens[r] - starts[r + 1] + t;
    facts![
        kv_rows::<PAGE, n, pages>(slots),
        apart(
            |t < n| 0 <= slots[t] ==> slots[t],
            |r < s, p < TABLE_ROW, i < PAGE| PAGE * p + i < lens[r] - starts[r + 1] + starts[r]
                ==> PAGE * table[r * TABLE_ROW + p] + i,
        ),
        forall |t < n, r < s, p < TABLE_ROW, i < PAGE|
            starts[r] <= t && t < starts[r + 1] && last(t, r) <= PAGE * p + i && PAGE * p + i <= last(t, r)
            ==> PAGE * table[r * TABLE_ROW + p] + i <= slots[t] && slots[t] <= PAGE * table[r * TABLE_ROW + p] + i,
        forall |r < REQS| 0 <= lens[r] && lens[r] <= MAX_LEN,
        forall |r < s| starts[r + 1] <= n,
    ];
}

/// Row `t`'s key and value stored at pool row `slots[t]`; a negative one stores nothing. `held` are
/// the table's rows. No launch is given `table`, `lens` or `starts`: they say which pool row a
/// position has, and that no row in use is written. Of a key that is `JOINED`, the first `TURNED`
/// values of each head were turned and the rest left alone: two nodes, joined head by head.
#[part]
pub fn kv_store<
    F: Format,
    const S: PagedKv,
    const HIDDEN: usize,
    const FUSED: usize,
    const TURNED: usize,
    const JOINED: bool,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    k: In![F; n, S.KV],
    v: In![F; n, S.KV; stride FUSED],
    kv: Pool![F; pages],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
) {
    let k_cell = view![
        kv[S.PAGE_BYTES * p + S.K_AT + size(F) * (S.KV * i + el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let v_cell = view![
        kv[S.PAGE_BYTES * p + S.V_AT + size(F) * (S.KV * i + el)][t < n, _ < 1, el < S.KV, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    requires![
        at l: slots_of::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(slots, table, lens, starts),
    ];
    writes![at l: k_cell, v_cell];
    items![n];
    let [key, value] = ports![k, v];
    if JOINED {
        output![k_cell] = store("coral/concat", [S.KV_HEADS, TURNED, S.HEAD - TURNED], key);
    } else {
        output![k_cell] = store("coral/rotate", [1, S.KV_HEADS, S.HEAD, code(F)], key);
    }
    output![v_cell] = store("coral/matmul", [1, S.KV, HIDDEN, code(F)], value);
}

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
