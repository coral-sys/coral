// The last pages of each request, from a given position on, as a table and a length of their own (gfx90a, own): in front of an attention that takes a table and lengths and no first position, so that it reads
// those positions alone, as it would a short text. A step has one row a request at the most.
//
// first[r]: the first position that may be read, any number from 0 to 2^31 - page. What is kept begins at a page: the first one that begins at first[r] or behind it, and that has at most `row` pages to the end of
// the request. seen[r] = the positions from there to lens[r], 0 where no page is left. view[r * row + j] = table[r * table_row + that page + j] for each page that holds one of them, and 0, a page of every pool,
// behind them. It reads no place of the table behind the page of the last position.
//
// vLLM's split attention writes no result for a request of length 0: what stood there stays. So where nothing is left the result of the request's row, `width` numbers of 16 bits at out[starts[r] * width], is set to
// 0 here, the sum over no position. One block a request and 128 places of its row, one thread a place; the threads of the first block write the zeros.
#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ __launch_bounds__(128) void coral_last_pages(const int32_t* __restrict__ table, const int32_t* __restrict__ lens, const int32_t* __restrict__ first, const int32_t* __restrict__ starts,
                                                                   int32_t* __restrict__ view, int32_t* __restrict__ seen, uint16_t* __restrict__ out, int32_t requests, int32_t table_row, int32_t row,
                                                                   int32_t page, int32_t width) {
  const int32_t r = blockIdx.x, j = blockIdx.y * 128 + threadIdx.x;
  if (r >= requests) return;
  const int32_t len = lens[r];
  const int32_t given = (first[r] + page - 1) / page;
  const int32_t room = len > row * page ? (len - row * page + page - 1) / page : 0;
  const int32_t from = given > room ? given : room;
  const int32_t left = len > from * page ? len - from * page : 0;
  if (j == 0) seen[r] = left;
  if (j < row) view[(int64_t)r * row + j] = j * page < left ? table[(int64_t)r * table_row + from + j] : 0;
  if (left == 0 && starts[r] < starts[r + 1]) {
    for (int32_t e = j; e < width && j < 128; e += 128) out[(int64_t)starts[r] * width + e] = 0;
  }
}
