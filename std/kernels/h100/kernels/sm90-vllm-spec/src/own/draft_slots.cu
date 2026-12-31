// draft_slots: each draft row's KV slot for one draft copy of an unrolled MTP drafter (copy j >= 2 of k), written to
// that copy's own SlotMapping field. Own source, the arithmetic of vLLM 0.34's _compute_slot_mappings_kernel
// (vllm/v1/worker/gpu/block_table.py:402-413, CP 1): slot = table[r][pos / B] * B + pos % B. Deviation from vLLM's
// launch: vLLM's kernel loads each KV group's table base from block_table_ptrs, a device array of pointers, and no
// launch source builds such an array; this kernel reads the drafter's block table directly (one group, the drafter's
// attention layer, whose table rows are the runs: idx_mapping is the identity). vLLM pads a draft position past the
// context to PADDING_SLOT_ID (-1) in its proposer; here a position at or past max_model_len, whose page is past
// the row's table width, or whose table entry names no page (0, the pool's null page, or NULL_PAGE), gets -1 (the KV
// write skips it). A chain copy runs over
// the step's token rows, so every row past the runs gets -1 too: no stale slot routes a KV write into another
// request's pages. A run whose verify-step query interval is empty (query_starts[r + 1] == query_starts[r]: an absent
// request in a class with spare rows, which the host pads with the token count and the first row's table) gets -1 as
// well: two such rows would otherwise share one position and table row, so one nonnegative slot, and race on one KV
// cell. One block a row, its first thread: grid (tokens, 1, 1), block 32. Writes slots[0, tokens).
typedef long long i64;
typedef unsigned long long u64;
#define TAG u64 tag_id, u64 tag_decl, u64 tag_launch, u64 tag_parts

extern "C" __global__ void __launch_bounds__(32) draft_slots(TAG, const i64* positions, const int* block_table,
                                                              const int* query_starts, i64* slots, i64 runs,
                                                              i64 tokens, i64 table_width, i64 block_size,
                                                              i64 max_model_len) {
    const i64 r = blockIdx.x;
    if (threadIdx.x != 0 || r >= tokens) return;
    if (r >= runs || query_starts[r + 1] == query_starts[r]) {
        slots[r] = -1;
        return;
    }
    const i64 pos = positions[r];
    const i64 page = pos / block_size;
    if (pos < 0 || pos >= max_model_len || page >= table_width) {
        slots[r] = -1;
        return;
    }
    // A table entry that names no page gets -1: 0 is the drafter pool's null page (the paged store never lends
    // it), and a negative entry is NULL_PAGE (0xffffffff, a page a sliding window has passed). The host
    // pads a row's table past its pages with 0, so a draft position past the run's pages lands here.
    const int entry = block_table[r * table_width + page];
    if (entry <= 0) {
        slots[r] = -1;
        return;
    }
    slots[r] = (i64)entry * block_size + pos % block_size;
}
