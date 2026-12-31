// Shared memory is what a block's threads share on an H100, as a work group's local memory on an MI210. `fill_local` of card.rs launches `shared_fill` before a unit, so that a kernel
// that reads shared memory before it writes it follows the word, and `shared_left` once, to see whether the word is there at the next launch: NVIDIA promises neither that it is nor
// that it is not. No kernel of a plan, and no server loads them.
// Build: nvcc -arch=sm_90 -cubin -O3 -o local_fill.cubin local_fill.cu
extern __shared__ unsigned local[];

// Volatile, so the compiler drops no store that nothing reads, and keeps a load of what nobody here wrote.
extern "C" __global__ void shared_fill(unsigned x, unsigned words) {
  volatile unsigned* at = local;
  for (unsigned i = threadIdx.x; i < words; i += blockDim.x) at[i] = x;
}

// Adds to `found` how many of the words of each block hold `x` when it starts.
extern "C" __global__ void shared_left(unsigned x, unsigned words, unsigned* found) {
  const volatile unsigned* at = local;
  unsigned n = 0;
  for (unsigned i = threadIdx.x; i < words; i += blockDim.x) n += at[i] == x;
  atomicAdd(found, n);
}
