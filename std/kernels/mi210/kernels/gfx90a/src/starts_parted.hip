// Which of two kernels takes a request's rows (gfx90a, own): from the table of the requests' first rows, two tables of the same form. The requests from the first on, as long as each has at most `most` rows and
// their rows end by `room`, keep their rows in `few` and have none in `rest`; from the next one on it is the other way round. So a kernel that is given `few` and one that is given `rest` write each row once, in
// whatever order the requests stand.
//
// starts[0 .. requests]: where each request's rows begin, and behind the last one where they end; it never falls. few[r] = min(starts[r], cut), rest[r] = max(starts[r], cut), where cut is the end of the rows
// that `few` keeps, so cut <= room. vLLM's unified attention finds a block's request by `starts[r] / BLOCK_Q + r` and takes the first one for a block before all, whose place in it is then negative: it needs a
// table whose first number is below BLOCK_Q, and `room` gives that. One thread; reads and writes requests + 1 numbers each.
#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ __launch_bounds__(64) void coral_starts_parted(const int32_t* __restrict__ starts, int32_t* __restrict__ few, int32_t* __restrict__ rest, int32_t requests, int32_t most, int32_t room) {
  if (threadIdx.x != 0) return;
  int32_t first = 0;
  while (first < requests && starts[first + 1] - starts[first] <= most && starts[first + 1] <= room) ++first;
  const int32_t cut = starts[first];
  for (int32_t r = 0; r <= requests; ++r) {
    const int32_t at = starts[r];
    few[r] = at < cut ? at : cut;
    rest[r] = at > cut ? at : cut;
  }
}
