// Fed-token store (gfx90a, own): each request's sampled token, written into its fed-token unit from the request's last
// row of the step. vLLM keeps the sampled ids per request and feeds them to the next step (its input batch's token
// buffer written from the sampler output by request index); there is no kernel to adopt, so this is that copy.
//
// Layouts: pick is [rows] i64, one sampled id per step row (argmax_row's output); pool is the fed-token pool,
// [entries] i64, entry 0 the null entry; words is each row's fed-token entry word (its request's unit + 1,
// 0 for a row with no unit: the null entry, never written); starts is the query starts (starts[s] the
// first row of request slot s, nondecreasing, nstarts words), so row i ends its slot's rows when i + 1 is a query start
// that rises (some s with starts[s + 1] == i + 1 > starts[s]).
//
// Row i stores pick[i] into pool[words[i]] when words[i] != 0 and row i ends its slot's rows; no other entry is written.
// A request has one slot, and the caller gives distinct requests distinct units, so each written entry has
// exactly one writer, the request's last row this step, also when a request has several rows in the step (a prompt
// chunk). One thread per row, 256 per block, grid = (ceil(rows / 256)); the slot end is found by a binary search of
// starts (the first word at or above i + 1). Bytes are copied unchanged.
#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ __launch_bounds__(256) void coral_fed_store(
    const int64_t* __restrict__ pick, int64_t* __restrict__ pool, const int64_t* __restrict__ words, int64_t rows,
    const int64_t* __restrict__ starts, int64_t nstarts) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= rows) return;
  const int64_t w = words[i];
  if (w == 0) return;
  int64_t lo = 0, hi = nstarts;
  while (lo < hi) {
    const int64_t mid = lo + (hi - lo) / 2;
    if (starts[mid] < i + 1) lo = mid + 1; else hi = mid;
  }
  // the first start at or above i + 1 is i + 1 and rises from the one before it (lo >= 1: a slot s = lo - 1 ends at i)
  if (lo < 1 || lo >= nstarts || starts[lo] != i + 1) return;
  pool[w] = pick[i];
}
