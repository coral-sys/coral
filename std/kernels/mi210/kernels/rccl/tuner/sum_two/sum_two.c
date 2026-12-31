// Sums of two MI210s by vLLM's one-shot kernel in place of RCCL's: bf16, in a captured graph, up to 128 rows of 5,376 numbers. Everything else goes to RCCL, and all of it where the
// group's band table has no word `own:<bytes>`.
// It is part of the tuner's file, which the driver pins and opens. The calls of the HIP runtime are looked up in the one that is loaded, and never load a file.
//
// A sum is two launches: this card's part goes into its stage (copy16.hip), and the kernel adds both stages into the place of the result (cross_device_reduce_1stage<bf16, 2>, unedited). The kernel waits twice for the
// other card: before it reads, until the other's part is there, and behind it, until the other has read. So one stage a card serves all sums, which stand one behind the other on one stream.
//
// Each captured sum has flags of its own. Number k takes place k on each card: a captured plan asks the same order of calls of both ranks. A flag goes up by two a replay and is compared by its size, so it comes
// round after 2^31 replays of one plan, some two years at 35 steps a second.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define W 2
#define KERNEL "_ZN4vllm26cross_device_reduce_1stageI14__hip_bfloat16Li2EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii"
#define KERNEL_COPY "coral_sum_copy"
#define OUT __attribute__((visibility("default")))
enum { BF16 = 9, SUM = 0, INTERNAL = 3 };
typedef struct { char internal[128]; } Id;
typedef int (*Join)(void**, int, Id, int);
typedef int (*Abort)(void*);
typedef int (*Reduce)(const void*, void*, size_t, int, int, void*, void*);

// The most bytes of a sum, 128 rows of 5,376 numbers: what was measured.
#define STAGE 1376256
// vLLM's `Signal`: two flags of 4 bytes for each of 36 blocks and 16 ranks, and behind them each block's own count (custom_collective_common_hip.cuh).
#define SIGNAL 4864
#define FLAGS 4608
// How many captured sums have flags. One more is RCCL's, on both cards alike.
#define PLACES 8192
// The device memory of all this on each card, which the target takes off a card's limit (`SUMS_OF_TWO_BYTES`, server/devices/mi210).
#define BYTES (STAGE + PLACES * SIGNAL + 128)
// `hipDeviceMallocFinegrained`: a card's kernel sees what the other's wrote while both run.
#define SHARED 1u

// The HIP runtime's calls, with the C types of hip_runtime_api.h (ROCm 7.2.0).
typedef void *Stream, *Module, *Function;
#define CALLS(X) X(hipGetDevice, (int*)) X(hipSetDevice, (int)) X(hipDeviceCanAccessPeer, (int*, int, int)) X(hipDeviceEnablePeerAccess, (int, unsigned)) X(hipExtMallocWithFlags, (void**, size_t, unsigned)) \
  X(hipMalloc, (void**, size_t)) X(hipHostMalloc, (void**, size_t, unsigned)) X(hipMemset, (void*, int, size_t)) X(hipDeviceSynchronize, (void)) X(hipMemcpy, (void*, const void*, size_t, int)) \
  X(hipMemcpyAsync, (void*, const void*, size_t, int, Stream)) X(hipStreamCreateWithFlags, (Stream*, unsigned)) X(hipStreamSynchronize, (Stream)) X(hipStreamIsCapturing, (Stream, int*)) \
  X(hipModuleLoadData, (Module*, const void*)) X(hipModuleGetFunction, (Function*, Module, const char*)) \
  X(hipModuleLaunchKernel, (Function, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, Stream, void**, void**))
#define FIELD(f, args) int (*f##_) args;
static struct { CALLS(FIELD) } hip;
enum { TO_DEVICE = 1, NON_BLOCKING = 1, OPEN_ALREADY = 704 };

typedef struct { void* ptrs[16]; } __attribute__((aligned(16))) Sixteen;
_Static_assert(sizeof(Sixteen) == 128, "the kernel takes 128 bytes of signals by value");

typedef struct {
  Id id;
  int came, failed, ending, apart;
  size_t most;
  unsigned turn;
  int dev[W];
  char *stage[W], *marks[W];
  void *table[W], *ones[W];
  Function sum[W], copy[W];
  Stream aside[W];
  void* stream[W];
  int streams[W], next[W];
  size_t asked[PLACES];
  long here[W], there[W];
} Group;
typedef struct { void* comm; Group* group; int rank; } Member;

static Join join_real;
static Abort abort_real;
static Reduce reduce_real;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t moved = PTHREAD_COND_INITIALIZER;
// Four groups a process, one behind the other or at once: a place is not used again, and a fifth is refused.
static Group groups[4];
static int ngroups;
static Member members[4 * W];
static int nmembers;

// The bytes that the group's band table gives our own sums (coral_tuner.c).
extern long coral_own_bytes(size_t ranks);
extern const unsigned char coral_sum_two_object[] __attribute__((visibility("hidden")));
extern const unsigned char coral_sum_copy_object[] __attribute__((visibility("hidden")));

static int no(const char* what, int rc) { fprintf(stderr, "coral sum of two: %s: %d\n", what, rc); fflush(stderr); return INTERNAL; }
#define DO(call) do { int rc_ = (call); if (rc_) return no(#call, rc_); } while (0)

// Waits until both came here. A rank that failed, or stays away for two minutes, ends the opening for both.
static int meet(Group* g, int failed) {
  struct timespec end; clock_gettime(CLOCK_REALTIME, &end); end.tv_sec += 120;
  pthread_mutex_lock(&lock);
  if (failed) g->failed = failed;
  unsigned turn = g->turn;
  if (g->failed) pthread_cond_broadcast(&moved);
  else if (++g->came == W) { g->came = 0; g->turn++; pthread_cond_broadcast(&moved); }
  else while (g->turn == turn && !g->failed) if (pthread_cond_timedwait(&moved, &lock, &end)) { g->failed = INTERNAL; g->turn++; g->came = 0; pthread_cond_broadcast(&moved); break; }
  int rc = g->failed;
  pthread_mutex_unlock(&lock);
  return rc;
}

// Once for the process: a later group must not write what an open one reads. Under the lock.
static int look_up(void) {
  static int found;
  if (found) return 0;
  void* lib = dlopen("libamdhip64.so.7", RTLD_NOW | RTLD_NOLOAD);
  if (!lib) return no("the HIP runtime libamdhip64.so.7 is not loaded", 0);
#define FIND(f, args) if (!(hip.f##_ = (int (*) args)dlsym(lib, #f))) return no("no " #f, 0);
  CALLS(FIND)
  found = 1;
  return 0;
}

// Each rank on its card: whether it may read the other's memory.
static int may_read(Group* g, int r) {
  int other = g->dev[1 - r], can = 0;
  if (other == g->dev[r]) return no("two ranks on card", other);
  DO(hip.hipDeviceCanAccessPeer_(&can, g->dev[r], other));
  if (!can) { pthread_mutex_lock(&lock); g->apart = 1; pthread_mutex_unlock(&lock); return 0; }
  int rc = hip.hipDeviceEnablePeerAccess_(other, 0);
  return rc && rc != OPEN_ALREADY ? no("the other card's memory does not open", rc) : 0;
}

// Its stage, the flags and counts of every place, all 0, and the two kernels.
static int own_memory(Group* g, int r) {
  Module module;
  void* p;
  DO(hip.hipModuleLoadData_(&module, coral_sum_two_object));
  DO(hip.hipModuleGetFunction_(&g->sum[r], module, KERNEL));
  DO(hip.hipModuleLoadData_(&module, coral_sum_copy_object));
  DO(hip.hipModuleGetFunction_(&g->copy[r], module, KERNEL_COPY));
  DO(hip.hipExtMallocWithFlags_(&p, STAGE, SHARED));
  g->stage[r] = p;
  DO(hip.hipExtMallocWithFlags_(&p, (size_t)PLACES * SIGNAL, SHARED));
  g->marks[r] = p;
  DO(hip.hipMalloc_(&g->table[r], sizeof(Sixteen)));
  DO(hip.hipMemset_(g->stage[r], 0, STAGE));
  DO(hip.hipMemset_(g->marks[r], 0, (size_t)PLACES * SIGNAL));
  // The two calls above may return before the card is done, and the other card writes flags here from its first sum on.
  DO(hip.hipDeviceSynchronize_());
  DO(hip.hipStreamCreateWithFlags_(&g->aside[r], NON_BLOCKING));
  DO(hip.hipHostMalloc_(&g->ones[r], FLAGS, 0));
  memset(g->ones[r], 0xFF, FLAGS);
  return 0;
}

static int both_stages(Group* g, int r) {
  Sixteen t = {{g->stage[0], g->stage[1]}};
#ifdef PLANT_TABLE
  // Planted: rank 1 adds its own part twice.
  if (r == 1) t.ptrs[0] = g->stage[1];
#endif
  DO(hip.hipMemcpy_(g->table[r], &t, sizeof t, TO_DEVICE));
  return 0;
}

static int open_two(Group* g, int r) {
  int rc = 0;
  // Two groups may open at once.
  if (r == 0) { pthread_mutex_lock(&lock); rc = look_up(); pthread_mutex_unlock(&lock); }
  if ((rc = meet(g, rc))) return rc;
  rc = hip.hipGetDevice_(&g->dev[r]);
  if ((rc = meet(g, rc ? no("the rank's card", rc) : 0))) return rc;
  if ((rc = meet(g, may_read(g, r)))) return rc;
  if (g->apart) {
    if (r == 0) { fprintf(stderr, "coral sum of two: the cards cannot read each other's memory, so RCCL makes every sum\n"); fflush(stderr); }
    return 0;
  }
  if ((rc = meet(g, own_memory(g, r)))) return rc;
  if ((rc = meet(g, both_stages(g, r)))) return rc;
  if (r == 0) { fprintf(stderr, "coral sum of two: open, %d bytes a card, flags for %d sums of up to %zu bytes\n", BYTES, PLACES, g->most); fflush(stderr); }
  return 0;
}

// The member that `comm` names, if it is one of ours; `last`: it is one no more, for RCCL may give a later group the same address.
static Member member_of(void* comm, int last) {
  Member m = {0};
  pthread_mutex_lock(&lock);
  for (int i = 0; i < nmembers; i++) if (comm && members[i].comm == comm) {
    m = members[i];
#ifndef PLANT_STALE
    if (last) members[i].comm = 0;
#else
    (void)last;
#endif
  }
  pthread_mutex_unlock(&lock);
  return m;
}

// The driver gives RCCL's own three calls, before it uses the three below in their place.
OUT void coral_sum_take(Join join, Abort abort_, Reduce reduce) { join_real = join; abort_real = abort_; reduce_real = reduce; }

OUT int coral_sum_join(void** comm, int ranks, Id id, int rank) {
  int rc = join_real(comm, ranks, id, rank);
  if (rc) return rc;
  long most = coral_own_bytes((size_t)ranks);
  // More than the stage has, or for a group of another size: no server may think that they are made here.
  if (most < 0 || most > STAGE || (most && ranks != W)) return no("the band table gives our own sums so many bytes", (int)most);
  if (!most) return 0;
  pthread_mutex_lock(&lock);
  Group* g = 0;
  for (int i = 0; i < ngroups; i++) if (!memcmp(&groups[i].id, &id, sizeof id)) g = &groups[i];
  if (!g && ngroups < 4) { g = &groups[ngroups++]; g->id = id; g->most = (size_t)most; }
  if (g && nmembers < 4 * W) members[nmembers++] = (Member){*comm, g, rank};
  else g = 0;
  pthread_mutex_unlock(&lock);
  if (!g) return no("more groups than", 4);
  rc = open_two(g, rank);
  if (rc) (void)member_of(*comm, 1);
  return rc;
}

// The sums of a card share their stage: they have to stand one behind the other. A sum on a second stream is refused.
static int one_stream(Group* g, int r, void* stream) {
  if (!g->streams[r]) { g->streams[r] = 1; g->stream[r] = stream; }
#ifdef PLANT_STREAMS
  return 0;
#endif
  return g->stream[r] == stream ? 0 : no("a sum on a second stream, rank", r);
}

static int launch_copy(Group* g, int r, const void* in, int sixteens, void* stream) {
  void* to = g->stage[r];
  void* args[3] = {&in, &to, &sixteens};
  // 256 threads a block, 416 blocks at the most: what was measured.
  unsigned blocks = ((unsigned)sixteens + 255) / 256;
  DO(hip.hipModuleLaunchKernel_(g->copy[r], blocks < 416 ? blocks : 416, 1, 1, 256, 1, 1, 0, stream, args, 0));
  return 0;
}

static int launch_sum(Group* g, int r, int k, void* out, int sixteens, void* stream) {
  Sixteen flags = {{g->marks[0] + (size_t)k * SIGNAL, g->marks[1] + (size_t)k * SIGNAL}};
  void *table = g->table[r], *own = flags.ptrs[r];
  void* args[6] = {&table, &flags, &own, &out, &r, &sixteens};
  // vLLM's own shape: 512 threads a block, 16 blocks at the most.
  unsigned blocks = ((unsigned)sixteens + 511) / 512;
  DO(hip.hipModuleLaunchKernel_(g->sum[r], blocks < 16 ? blocks : 16, 1, 1, 512, 1, 1, 0, stream, args, 0));
  return 0;
}

// Whether this thread's last sum went to RCCL: the driver looks for files that RCCL loads late behind the first call that RCCL itself made.
static _Thread_local int by_library = 1;
OUT int coral_sum_by_library(void) { return by_library; }

OUT int coral_sum_reduce(const void* in, void* out, size_t count, int type, int op, void* comm, void* stream) {
  Member m = member_of(comm, 0);
  by_library = 1;
  if (!m.group) return reduce_real(in, out, count, type, op, comm, stream);
  Group* g = m.group;
  int r = m.rank, k = -1;
  // What both ranks see alike, so that never one card waits here while the other is in RCCL.
  if (!g->apart && type == BF16 && op == SUM && count && count % 8 == 0 && count * 2 <= g->most) {
    int recorded = 0;
    DO(hip.hipStreamIsCapturing_(stream, &recorded));
#ifdef PLANT_LOOSE
    recorded = 1;
#endif
    // A sum outside a graph would take a place at each call.
    if (recorded) {
      // The kernels read and write 16 bytes at once. Never RCCL here: one card alone there would wait for ever. No place is taken.
      if (((uintptr_t)in | (uintptr_t)out) & 15) {
#ifdef PLANT_ONE_RANK_ON
        return reduce_real(in, out, count, type, op, comm, stream);
#endif
        return no("a sum's memory does not begin at a multiple of 16 bytes, rank", r);
      }
      int rc = one_stream(g, r, stream);
      if (rc) return rc;
      if (g->next[r] < PLACES) k = g->next[r]++;
      else if (!g->there[r]) { fprintf(stderr, "coral sum of two: rank %d: no flags left, RCCL from here on\n", r); fflush(stderr); }
    }
  }
  if (k < 0) { g->there[r]++; return reduce_real(in, out, count, type, op, comm, stream); }
  by_library = 0;
  // Both have to bring the same size to a place.
  pthread_mutex_lock(&lock);
  size_t asked = g->asked[k];
  if (!asked) g->asked[k] = count;
  pthread_mutex_unlock(&lock);
#ifndef PLANT_SIZES
  if (asked && asked != count) return no("the ranks bring other sizes to sum", k);
#endif
  int sixteens = (int)(count / 8);
  g->here[r]++;
#ifdef PLANT_ORDER
  // Planted: a card adds before its part is in the stage.
  int rc = launch_sum(g, r, k, out, sixteens, stream);
  return rc ? rc : launch_copy(g, r, in, sixteens, stream);
#else
  int rc = launch_copy(g, r, in, sixteens, stream);
  return rc ? rc : launch_sum(g, r, k, out, sixteens, stream);
#endif
}

// Waits until both ranks end the group, for 2 seconds at the most: a card whose end has not begun may still store a flag of an earlier replay over what `let_through` writes.
static void all_end(Group* g) {
  struct timespec end;
  clock_gettime(CLOCK_REALTIME, &end);
  end.tv_sec += 2;
  pthread_mutex_lock(&lock);
  g->ending++;
  pthread_cond_broadcast(&moved);
#ifndef PLANT_NO_MEET
  while (g->ending < W) if (pthread_cond_timedwait(&moved, &lock, &end)) break;
#endif
  pthread_mutex_unlock(&lock);
}

// Lets every sum of this card through that waits or begins later: its flags say the largest number there is. The counts behind them stay: a card that took a count from here would store it over the other's flags. Three
// times, 50 ms apart, for a card that is let through ends its step and may write over them. A card that takes longer for that can leave another waiting; then the process has to be ended from outside.
static int let_through(Group* g, int r) {
#ifdef PLANT_NO_END
  return 0;
#endif
  int places = g->next[0] > g->next[1] ? g->next[0] : g->next[1];
  for (int pass = 0; pass < 3; pass++) {
    if (pass) usleep(50000);
    for (int k = 0; k < places; k++) DO(hip.hipMemcpyAsync_(g->marks[r] + (size_t)k * SIGNAL, g->ones[r], FLAGS, TO_DEVICE, g->aside[r]));
    DO(hip.hipStreamSynchronize_(g->aside[r]));
  }
  return 0;
}

// A kernel whose peer never comes waits for ever. The flags written over end it, so RCCL's abort is not the only way out. Once one rank ends the group, no sum of it counts on either card.
OUT int coral_sum_abort(void* comm) {
  Member m = member_of(comm, 1);
  int rc = 0;
  if (m.group && !m.group->apart) {
    Group* g = m.group;
    int r = m.rank, was = -1;
    fprintf(stderr, "coral sum of two: rank %d ends: %ld sums here, %ld by RCCL\n", r, g->here[r], g->there[r]);
    fflush(stderr);
    all_end(g);
    rc = hip.hipGetDevice_(&was);
    if (!rc) rc = hip.hipSetDevice_(g->dev[r]);
    if (rc) rc = no("the end finds no card", rc);
    else {
      rc = let_through(g, r);
      int back = hip.hipSetDevice_(was);
      if (back && !rc) rc = no("the end leaves another card current", back);
    }
  }
#ifdef PLANT_QUIET_END
  rc = 0;
#endif
  int ended = abort_real(comm);
  return ended ? ended : rc;
}
