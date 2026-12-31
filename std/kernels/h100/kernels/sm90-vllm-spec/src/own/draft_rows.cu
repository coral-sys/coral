// draft_rows: the drafter's row-major inputs for its first single-token step, after the first draft pass's pick.
// Own source: vLLM does these two writes with torch copies (input_buffers.positions[:num_reqs] = positions and
// draft_tokens[:, 0] = the first draft) before _prepare_decode_inputs_kernel, which reads positions[req] as the run's
// last accepted position and draft_tokens[req * k] as its first draft.
// For run r < runs: positions[r] = last_positions[r] (draft_accept's), draft_out[r * k] = draft1[r] (the first draft
// pass's greedy pick). The first draft pass has read the host's token-major positions before this launch; the chain
// steps after it read these row-major words. Run 0's block also writes steps[s] = s for s < k (the draft step each
// chain pass's update reads: vLLM keeps current_draft_step on the host between passes; one submit runs every pass)
// and max_len[0] = max_model_len (the update's context bound, which it reads through a pointer).
// One block a run, its first thread: grid (runs, 1, 1), block 32. Writes nothing past runs and past k steps.
typedef long long i64;
typedef unsigned long long u64;
#define TAG u64 tag_id, u64 tag_decl, u64 tag_launch, u64 tag_parts

extern "C" __global__ void __launch_bounds__(32) draft_rows(TAG, const i64* last_positions, const i64* draft1,
                                                             i64* positions, i64* draft_out, i64* steps,
                                                             int* max_len, i64 runs, i64 k, i64 max_model_len) {
    const i64 r = blockIdx.x;
    if (threadIdx.x != 0 || r >= runs) return;
    if (r == 0) {
        for (i64 s = 0; s < k; s++) steps[s] = s;
        max_len[0] = (int)max_model_len;
    }
    positions[r] = last_positions[r];
    draft_out[r * k] = draft1[r];
}
