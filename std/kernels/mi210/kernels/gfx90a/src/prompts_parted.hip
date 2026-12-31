// Which of two attention kernels takes a row of a step, and where the row is laid for it (gfx90a, own). A request's last rows, those behind the end of its last full page, go to the first kernel, and so does a
// request of at most `most` rows; the others, whose text ends with a page, go to the second. So the second kernel, which reads a text's last page to its end, reads no place that the text has not written.
//
// Request r has the rows starts[r] .. starts[r + 1] of the step, its last ones, and lens[r] positions with them; a page has `page`. For the first kernel it has few[r + 1] - few[r] rows, fewer than a page, and its own length;
// for the second fast[r + 1] - fast[r] rows and the length full[r], a multiple of `page` if there is such a row. Both tables begin at 0 and have no gap, as the kernels want it, so the rows are laid together anew: row t of the
// step is row places[t] of the store that both read, the first kernel's from 0 on and the second's from `room` on. places[t] = -1 for the rows .. `rows` behind the last request. requests * page <= room, and most < page: the first
// kernel's rows end before `room`.
//
// Nothing but the two tables of the step is read. One block of 256 threads.
#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ __launch_bounds__(256) void coral_prompts_parted(const int32_t* __restrict__ starts, const int32_t* __restrict__ lens, int32_t* __restrict__ few, int32_t* __restrict__ fast,
                                                                       int32_t* __restrict__ full, int32_t* __restrict__ places, int32_t requests, int32_t rows, int32_t most, int32_t page, int32_t room) {
  const int32_t t = threadIdx.x;
  int32_t first = 0, second = 0;
  for (int32_t r = 0; r < requests; ++r) {
    const int32_t from = starts[r], n = starts[r + 1] - from, over = lens[r] % page;
    const int32_t last = n <= most ? n : (over < n ? over : n), head = n - last;
    if (t == 0) few[r] = first, fast[r] = second, full[r] = lens[r] - last;
    for (int32_t i = t; i < n; i += 256) places[from + i] = i < head ? room + second + i : first + i - head;
    first += last, second += head;
  }
  if (t == 0) few[requests] = first, fast[requests] = second;
  for (int32_t i = starts[requests] + t; i < rows; i += 256) places[i] = -1;
}
