// draft_accept: the drafter's view of a verify step's acceptance, from the target step's greedy picks.
// Own source (vLLM's rejection sampler writes these words for its drafter). It feeds only the drafter's inputs
// (_prepare_prefill_inputs_kernel's num_rejected and last_sampled): the served tokens are the host's, computed from
// the same picks it reads back, so a wrong value here costs draft quality, never output.
// The picks are packed by run: run r computed n = pick_starts[r + 1] - pick_starts[r] of them (its length on a verify
// run, 1 on a decode run or a final prompt chunk, 0 on a middle prompt chunk), its j-th at picks[pick_starts[r] + j].
// For run r < runs, rows q0 = query_start_loc[r] .. q1 = query_start_loc[r + 1], p0 = pick_starts[r], d = n - 1
// clamped to [0, q1 - q0 - 1] (the run's drafts: rows q0 + 1 .. q0 + d of ids hold them):
//   a = the longest prefix j < d with picks[p0 + j] == ids[q0 + j + 1] (the drafts the target agrees with);
//   num_rejected[r] = d - a (in [0, d]);
//   last_sampled[r] = picks[p0 + a] (the target's token after the accepted drafts: the correction, or the bonus when
//                     a == d; a decode run's or a final chunk's single pick); a pick outside [0, vocab) becomes the
//                     pad id 0;
//   last_positions[r] = positions[q0 + a] for a verify run, positions[q1 - 1] otherwise: the position of the run's
//                     last accepted row, where the first single-token draft step continues (vLLM gathers it with
//                     torch).
//   idx_mapping[r] = r: the drafter's request-state row of run r (vLLM's idx_mapping; the drafter's per-run words
//                     are indexed by run, so it is the identity).
//   last_rows[r] = q0 + a for a verify run, q1 - 1 otherwise: the run's last accepted row, as an i32 row index for
//                     the draft head's row gather (prepare_prefill's last_token_indices is the same row, as i64).
// A run with q1 <= q0 or no pick writes 0, 0 and 0, last row max(q1 - 1, 0) (and its idx_mapping). One block a run, its first thread: grid (runs, 1, 1), block 32.
// Writes nothing past runs.
typedef long long i64;
typedef unsigned long long u64;
#define TAG u64 tag_id, u64 tag_decl, u64 tag_launch, u64 tag_parts

extern "C" __global__ void __launch_bounds__(32) draft_accept(TAG, const i64* picks, const int* ids,
                                                               const i64* positions, const int* query_start_loc,
                                                               const int* pick_starts, int* num_rejected,
                                                               i64* last_sampled, i64* last_positions,
                                                               i64* idx_mapping, int* last_rows, i64 runs,
                                                               i64 vocab) {
    const i64 r = blockIdx.x;
    if (threadIdx.x != 0 || r >= runs) return;
    idx_mapping[r] = r;
    const int q0 = query_start_loc[r], q1 = query_start_loc[r + 1];
    const int p0 = pick_starts[r], n = pick_starts[r + 1] - p0;
    if (q1 <= q0 || n <= 0) {
        num_rejected[r] = 0;
        last_sampled[r] = 0;
        last_positions[r] = 0;
        last_rows[r] = q1 > q0 ? q1 - 1 : 0;
        return;
    }
    int d = n - 1;
    if (d > q1 - q0 - 1) d = q1 - q0 - 1;
    int a = 0;
    while (a < d && picks[p0 + a] == (i64)ids[q0 + a + 1]) a++;
    num_rejected[r] = d - a;
    const i64 p = picks[p0 + a];
    last_sampled[r] = (p < 0 || p >= vocab) ? 0 : p;
    const int row = d > 0 ? q0 + a : q1 - 1;
    last_positions[r] = positions[row];
    last_rows[r] = row;
}
