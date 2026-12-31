// What pairs.py needs of a card beside the kernels that it asks about: numbers made up on the card, a comparison of bytes, a sum that no order changes, and a launch that does nothing.
// Build: nvcc -cubin -arch=sm_90 -O3 -o helper.cubin helper.cu
typedef unsigned long long u64;
typedef unsigned int u32;

__device__ u64 mix(u64 x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Every 16 bits become a number of size 0.03 to 2, of either sign, as bfloat16; two of them such a float; and no byte is an 8-bit float that is no number. `keep` has a bit for each page of 4,096 bytes that stays.
extern "C" __global__ void h_fill(u64* p, u64 words, u64 seed, const u32* keep) {
  u64 n = (u64)gridDim.x * blockDim.x;
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += n) {
    if (keep) {
      u64 page = i >> 9;
      if (keep[page >> 5] >> (page & 31) & 1) continue;
    }
    u64 r = mix(seed ^ mix(i));
    // The high byte of each: a sign, 0111101 to 0111111 is 0x3d to 0x3f.
    u64 low = r & 0x006f006f006f006full, sign = r & 0x8000800080008000ull;
    u64 two = (r >> 9) & 0x0001000100010001ull;
    p[i] = low | sign | 0x3d003d003d003d00ull | (two << 9);
  }
}

// A table of `width` choices of `of` for each row, no two of a row the same, as 8-byte whole numbers. `of` is a power of two.
extern "C" __global__ void h_table(long long* p, u64 rows, u64 seed, u64 width, u64 of) {
  u64 n = (u64)gridDim.x * blockDim.x;
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < rows; i += n) {
    u64 r = mix(seed ^ mix(i));
    for (u64 k = 0; k < width; k++) p[i * width + k] = (r + k * (2 * ((r >> 32) % 16) + 1)) % of;
  }
}

// The FP4 codes of a layer's experts, `inputs` numbers wide and 4,096 outputs, half a byte each, as the experts' products have them stored: a plane for 64 inputs, in it 512 cells of 256 bytes, each of 8 outputs. An output has
// codes for the 128 inputs of one block of the kernel alone, the others are 0: cell c has the window c mod (inputs / 128). So at most one part of a sum is not 0, and the order in which the parts are added changes no bit.
extern "C" __global__ void h_codes(u64* p, u64 words, u64 seed, u64 inputs) {
  u64 n = (u64)gridDim.x * blockDim.x;
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += n) {
    u64 cell = i / 32 % 512, plane = i / (32 * 512) % (inputs / 64);
    p[i] = cell % (inputs / 128) == plane / 2 ? mix(seed ^ mix(i)) : 0;
  }
}

// Their scales, a byte of 1 to 12 each.
extern "C" __global__ void h_scales(unsigned char* p, u64 bytes, u64 seed) {
  u64 n = (u64)gridDim.x * blockDim.x;
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < bytes; i += n) p[i] = mix(seed ^ mix(i)) % 12 + 1;
}

// out[0] += the bytes that differ, out[1] = the least place of one (out[1] starts at the largest number).
extern "C" __global__ void h_diff(const unsigned char* a, const unsigned char* b, u64 bytes, u64* out) {
  u64 n = (u64)gridDim.x * blockDim.x, found = 0, least = ~0ull;
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i * 16 < bytes; i += n) {
    u64 at = i * 16;
    if (at + 16 <= bytes && ((u64)a & 7) == 0 && ((u64)b & 7) == 0) {
      const u64 *x = (const u64*)(a + at), *y = (const u64*)(b + at);
      if (x[0] == y[0] && x[1] == y[1]) continue;
    }
    for (u64 k = at; k < at + 16 && k < bytes; k++) {
      if (a[k] != b[k]) {
        found++;
        if (k < least) least = k;
      }
    }
  }
  if (found) {
    atomicAdd(out, found);
    atomicMin(out + 1, least);
  }
}

// out[0] += a sum over the 4-byte words that no order changes.
extern "C" __global__ void h_bag(const u32* p, u64 words, u64* out) {
  u64 n = (u64)gridDim.x * blockDim.x, s = 0;
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += n) s += mix(p[i]);
  atomicAdd(out, s);
}

// Of the 512 picks of each row: out[0] += a sum over the scores that they name, which no order changes and no choice among equal scores. A pick that names no score counts as itself.
extern "C" __global__ void h_top(const int* picks, u64 rows, const u32* scores, u64 stride, u64* out) {
  u64 n = (u64)gridDim.x * blockDim.x, s = 0;
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < rows * 512; i += n) {
    u64 row = i / 512;
    int at = picks[i];
    s += mix(at >= 0 && (u64)at < stride ? mix(row) ^ scores[row * stride + at] : ~(mix(row) ^ (u32)at));
  }
  atomicAdd(out, s);
}

extern "C" __global__ void h_nothing() {}
