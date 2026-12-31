// AMD's paged attention for prompts, FmhaBatchPrefillWithPagedKVCacheKernel of Composable Kernel (MIT, github.com/ROCm/composable_kernel at f8d3f0dae030d2eb8ca0b61df5ec4e1f46beed90), as it stands: this file
// names the instantiation and gives it an entry with plain arguments. 16-bit numbers (bf16), heads of 128, pages of 16 rows, a table of 32-bit page numbers a request, each request's rows from a table of first rows (its "group mode"), a mask from the
// bottom right. A block takes 128 rows of one head and reads the keys 128 at a time, by four warps. Rounding to the nearest is a word of the build (CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT, 3); without it the numbers are cut.
// The library's own entry (kentry) takes the kernel's struct of arguments by value; ours fills that struct from its own arguments and calls the kernel as that entry does, with the same bounds of a block.
//
// Strides count numbers. Row t of request r, starts[r] <= t < starts[r + 1], is q[t * stride_q ..] and o[t * stride_q ..], `heads` heads of 128 behind one another; it sees the first told[r] - starts[r + 1] + t + 1
// positions of its request. Position j is row j % 16 of page table[r * table_row + j / 16]: k[page * page_stride + (j % 16) * stride_kv ..], and v alike, `heads / ratio` heads of 128. `pages`: the most pages that
// k and v have. scale: log2(e) times the factor of the scores, for the exponential is of base 2.
//
// The kernel reads a text's last page to its end and multiplies by 0 what no row there sees. lens[r] is the length of the text as it is written, so a block that is told another end than one of a full page of that text ends at
// once: it reads no place of k or v that the text has not written.
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/ops/fmha.hpp"
#include "ck_tile/ops/fmha/block/variants.hpp"

namespace coral_ck {
using namespace ck_tile;
using Shape = TileFmhaShape<sequence<128, 128, 32, 128, 32, 128>, sequence<4, 1, 1>, sequence<32, 32, 16>, sequence<4, 1, 1>, sequence<32, 32, 16>, true>;
using Traits = TileFmhaBatchPrefillTraits<true, true, true, true, false, BlockAttentionBiasEnum::NO_BIAS, false, false, false, BlockAttentionQuantScaleEnum::NO_SCALE, -1, false, false, 16,
                                          BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT, BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D, BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;
using Problem = BlockFmhaBatchPrefillPipelineProblem<bf16_t, bf16_t, bf16_t, float, float, bf16_t, uint8_t, float, bf16_t, float, bf16_t, Shape, true, ComposedAttention<0, CK_TILE_FMHA_FWD_FAST_EXP2>,
                                                     GenericAttentionMask<true, true>, false, 16, Traits>;
using Kernel = FmhaBatchPrefillWithPagedKVCacheKernel<BlockFmhaBatchPrefillPipelineQRKSVSAsync<Problem>, Default2DEpilogue<Default2DEpilogueProblem<float, bf16_t, true, true>>>;
static_assert(Kernel::kBlockSize == 256 && Kernel::kBlockPerCu == 2);
}  // namespace coral_ck

__global__ __launch_bounds__(256, 2) void coral_ck_paged(const __hip_bfloat16* q, const __hip_bfloat16* k, const __hip_bfloat16* v, __hip_bfloat16* o, const int* table, const int* told, const int* lens, const int* starts,
                                                         int heads, int ratio, int pages, int table_row, int stride_q, int stride_kv, int page_stride, float scale) {
#if defined(__HIP_DEVICE_COMPILE__)
  const int request = blockIdx.y;
  if (told[request] % 16 != 0 || told[request] > lens[request]) return;
  coral_ck::Kernel::Kargs a{};
  a.q_ptr = q, a.k_ptr = k, a.v_ptr = v, a.o_ptr = o, a.sink_ptr = nullptr;
  a.seqlen_q = -1, a.seqlen_k = -1;  // the kernel puts each request's own in their place
  a.hdim_q = 128, a.hdim_v = 128, a.num_head_q = heads, a.nhead_ratio_qk = ratio, a.num_total_pages = pages, a.page_block_size = 16;
  a.page_table.block_table_ptr = table, a.page_table.batch_stride_block_table = table_row, a.page_table.seqlen_k_ptr = told;
  a.scale_s = scale;
  a.stride_q = stride_q, a.stride_k = stride_kv, a.stride_v = stride_kv, a.stride_o = stride_q;
  a.nhead_stride_q = 128, a.nhead_stride_k = 128, a.nhead_stride_v = 128, a.nhead_stride_o = 128;
  a.window_size_left = -1, a.window_size_right = 0, a.sink_size = 0, a.mask_type = ck_tile::GenericAttentionMaskEnum::MASK_FROM_BOTTOM_RIGHT;
  a.seqstart_q_ptr = starts, a.batch_stride_k = page_stride, a.batch_stride_v = page_stride;
  coral_ck::Kernel{}(a);
#endif
}
