// The one wait of our sums for another card: until its flag stands at `turn` or at a later one. In C, for the kernels here and for fake_cuda.c, which gives its own three words below.
// A partner that never comes (its process was killed, or its card is gone) cannot hold this card for ever: after WAIT_SECONDS by the card's own clock the launch ends by a trap, which the driver reports as an error of the
// launch, so no number of such a sum can be taken for right. 75 s: a server that lives ends a step that stands after 60 s and 10 more, and lets its waiters through by the flags; this bound is for one that does not live.
// The clock is read once in 1,024 looks, so a partner that is there costs nothing by it.
#ifndef WAIT_SECONDS
#define WAIT_SECONDS 75
#endif
#ifdef __CUDACC__
#define ON_CARD static __device__ __forceinline__
ON_CARD uint32_t look(const char* flag) { uint32_t seen; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(flag) : "memory"); return seen; }
ON_CARD int64_t card_ns() { int64_t now; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) : : "memory"); return now; }
ON_CARD int never_came() { asm volatile("trap;"); return 1; }
#else
#define ON_CARD static
#endif
ON_CARD int await(const char* flag, uint32_t turn) {
  int64_t from = 0;
  for (uint32_t looks = 1; (int32_t)(look(flag) - turn) < 0; looks++) {
    if (looks % 1024) continue;
    const int64_t now = card_ns();
    if (!from) from = now;
    else if (now - from > WAIT_SECONDS * 1000000000ll) return never_came();
  }
  return 0;
}
