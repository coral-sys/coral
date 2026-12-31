// Sums of four cards by our own multicast kernels in place of NCCL's, for bf16 rows of 4,096: up to 32 rows by sum_own.cu, 33 to 4,096 by sum_large.cu in two stages.
// sum_large.cu has the two halves of that sum too, by rows: they stand in for NCCL's reduce-scatter and all-gather of such rows. Everything else goes to NCCL.
// It is part of coral_tuner.so, the one other file that the driver seals and opens for a group. That file is opened before CUDA, so nothing here needs a CUDA library at load:
// the calls are looked up in the driver's libcuda.so.1 once that one is loaded, and never load a file.
//
// Each small sum has a workspace, a table and counts of its own, made when the group joins; all large sums share one workspace. Number k of a size takes place k on each card: NCCL asks the same order of calls of all
// ranks. A workspace is two slots of numbers, which the launches of a sum take in turns, and behind them each row's four flags.
// No early start: it puts an edge between two calls into the captured graph, which our capture check refuses.
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define W 4
#define ROW 4096
#define KERNEL "coral_sum_four_own"
#define KERNEL_LARGE "coral_sum_two_stage"
#define KERNEL_SCATTER "coral_rows_scatter"
#define KERNEL_GATHER "coral_rows_gather"
// What a call of the large sums' workspace is.
enum { WHOLE = 1, SCATTER = 2, GATHER = 3 };
#define OUT __attribute__((visibility("default")))
enum { BF16 = 9, SUM = 0, INTERNAL = 3 };
typedef struct { char internal[128]; } Id;
typedef int (*Join)(void**, int, Id, int);
typedef int (*Abort)(void*);
typedef int (*Reduce)(const void*, void*, size_t, int, int, void*, void*);
typedef int (*Gather)(const void*, void*, size_t, int, void*, void*);

// The sizes of a small sum and how many sums of each there is a place for: 1, 8 and 32 rows. Their bytes a card with the one workspace of all large sums, 368 MiB, are BYTES, which the target takes off a card's
// limit (`BYTES`, server/devices/h100/src/sums.rs).
static const struct { size_t rows; int places; } SIZE[3] = {{1, 192}, {8, 192}, {32, 96}};
#define PLACES (192 + 192 + 96)
#define BYTES 385875968
// A large sum: up to 512 blocks of 128 threads, each with a piece of the workspace for 8 rows: the parts, the sums behind them, and eight flags a block, 64 bytes apart (sum_large.cu).
#define LARGE_ROWS 4096
#define LARGE_BLOCKS 512
#define LARGE_PART ((size_t)LARGE_ROWS * ROW * 2)
#define LARGE_FLAGS (2 * LARGE_PART)
#define LARGE_MARKS 512
#define LARGE_SPACE (LARGE_FLAGS + LARGE_BLOCKS * LARGE_MARKS)
// The large sums of a rank that are held against the other ranks' by their number.
#define LARGE_CALLS 16384

// Between the begin and the end of a capture only cuLaunchKernelEx is called: the driver refuses others there (cuStreamGetId: 900, MEASURED).
#ifdef PLANT_STREAM_ID
#define ASKED(X) X(cuStreamGetId)
#else
#define ASKED(X)
#endif
#define CALLS(X) ASKED(X) X(cuCtxGetCurrent) X(cuCtxPushCurrent) X(cuCtxPopCurrent) X(cuCtxGetDevice) X(cuCtxSynchronize) X(cuDeviceGetAttribute) X(cuMulticastGetGranularity) X(cuMulticastCreate) \
  X(cuMulticastAddDevice) X(cuMulticastBindMem) X(cuMemCreate) X(cuMemAddressReserve) X(cuMemMap) X(cuMemSetAccess) X(cuMemAlloc) X(cuMemHostAlloc) X(cuMemcpyHtoD) X(cuMemcpyHtoDAsync) X(cuMemcpyDtoHAsync) X(cuMemsetD32) \
  X(cuModuleLoadData) X(cuModuleGetFunction) X(cuStreamCreate) X(cuStreamSynchronize) X(cuOccupancyMaxActiveBlocksPerMultiprocessor) X(cuLaunchKernelEx)
#define FIELD(f) __typeof__(&f) f##_;
static struct { CALLS(FIELD) } cu;
#define TEXT2(f) #f
#define TEXT(f) TEXT2(f)

// What sum_own.cu takes, by value.
typedef struct { uint64_t out, prenorm, shard, residual, gamma, table, every, own; int ranks, rank, tokens, width; float epsilon, bias; uint64_t scale, quant, factor; int layout; uint64_t flags; } Params;
_Static_assert(sizeof(Params) == 128, "sum_own.cu takes 128 bytes");
// What sum_large.cu takes, by value.
typedef struct { uint64_t send, recv, place[W], every, count, sums, flags; int rank, rows, most, lone; } Large;
_Static_assert(sizeof(Large) == 96, "sum_large.cu takes 96 bytes");

typedef struct {
  Id id;
  int came, failed, ending;
  unsigned turn;
  CUcontext ctx[W];
  CUdevice dev[W];
  CUdeviceptr own[W], every, small[W];
  CUfunction kernel[W], large[W], scatter[W], gather[W];
  CUdeviceptr counts[W];
  void* stream[W];
  int streams[W], larges[W];
  int open[W];  // the rows of a scatter whose gather has not come yet
  uint32_t asked_large[LARGE_CALLS];
  CUstream aside[W];
  void* ahead[W];
  size_t bytes;
  int next[W][3];
  size_t asked[PLACES];
  long here[W], there[W];
} Group;
typedef struct { void* comm; Group* group; int rank; } Member;

static Join join_real;
static Abort abort_real;
static Reduce reduce_real, scatter_real;
static Gather gather_real;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t moved = PTHREAD_COND_INITIALIZER;
// Four groups a process, one behind the other or at once: a place is not used again, and a fifth is refused.
static Group groups[4];
static int ngroups;
static Member members[4 * W];
static int nmembers;

extern const unsigned char coral_sum_own_object[] __attribute__((visibility("hidden")));
extern const unsigned char coral_sum_large_object[] __attribute__((visibility("hidden")));

static int no(const char* what, int rc) { fprintf(stderr, "coral sum of four: %s: %d\n", what, rc); fflush(stderr); return INTERNAL; }
#define DO(call) do { int rc_ = (int)(call); if (rc_) return no(#call, rc_); } while (0)

static size_t slot_of(int size) { return SIZE[size].rows * ROW * 2 * W; }
// The flags of a row in a workspace (sum_own.cu, `marks`), and a workspace: two slots and the flags, in whole pieces of 4,096.
#define MARKS (64 * (W + 1))
static size_t space_of(int size) { return 2 * slot_of(size) + (SIZE[size].rows * MARKS + 4095) / 4096 * 4096; }
// Where the workspace of the large sums begins, behind all places.
static size_t start_of(int size, int k);
static size_t start_of_large(void) { return start_of(2, SIZE[2].places); }
// The first place of `size` in the tables, and where its workspace begins.
static int place_of(int size) { int p = 0; for (int s = 0; s < size; s++) p += SIZE[s].places; return p; }
static size_t start_of(int size, int k) { size_t at = 0; for (int s = 0; s < size; s++) at += SIZE[s].places * space_of(s); return at + (size_t)k * space_of(size); }
// A place in a card's own memory: 64 bytes of flags, the four cards' addresses, and the counts of launches, one a row and block, up to 256.
#define FLAGS 64
#define TABLE 64
#define COUNTS 1024
#define PLACE (FLAGS + TABLE + COUNTS)
// What the end of a group needs of host memory: the counts as they stand on the card, and one place's flags for each place.
#define MOST (32 * MARKS)
#define AHEAD (PLACES * (size_t)(PLACE + MOST) + LARGE_BLOCKS * (size_t)(32 + LARGE_MARKS))

// Waits until all four came here. A rank that failed, or stays away for two minutes, ends the opening for all: nobody waits in it any more, for another may have seen the failure one meeting earlier and not come.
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
#ifdef PLANT_LOOK_AGAIN
  found = 0;
#endif
  if (found) return 0;
  void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
  if (!lib) return no("the driver's libcuda.so.1 is not loaded", 0);
#define FIND(f) if (!(cu.f##_ = (__typeof__(&f))dlsym(lib, TEXT(f)))) return no("no " TEXT(f), 0);
  CALLS(FIND)
  found = 1;
  return 0;
}

// One rank for all: the multicast object, a buffer a card bound to it, and an address that reaches all four.
static int shared_memory(Group* g) {
  for (int r = 0; r < W; r++) {
    int can = 0;
    DO(cu.cuDeviceGetAttribute_(&can, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, g->dev[r]));
    if (!can) return no("no multicast on card", r);
    for (int q = 0; q < r; q++) if (g->dev[q] == g->dev[r]) return no("two ranks on card", (int)g->dev[r]);
  }
  CUmulticastObjectProp o = {0};
  o.numDevices = W;
  size_t grain = 0;
  DO(cu.cuMulticastGetGranularity_(&grain, &o, CU_MULTICAST_GRANULARITY_RECOMMENDED));
  g->bytes = (start_of_large() + LARGE_SPACE + grain - 1) / grain * grain;
  if (g->bytes != BYTES) return no("the workspaces do not come to the bytes that the target counts, but to MiB", (int)(g->bytes >> 20));
  o.size = g->bytes;
  CUmemGenericAllocationHandle all;
  CUmemAccessDesc may[W] = {0};
  DO(cu.cuMulticastCreate_(&all, &o));
  for (int r = 0; r < W; r++) {
    DO(cu.cuMulticastAddDevice_(all, g->dev[r]));
    may[r].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    may[r].location.id = g->dev[r];
    may[r].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  }
  for (int r = 0; r < W; r++) {
    CUmemAllocationProp p = {0};
    CUmemGenericAllocationHandle mem;
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location = may[r].location;
    DO(cu.cuMemCreate_(&mem, g->bytes, &p, 0));
    DO(cu.cuMemAddressReserve_(&g->own[r], g->bytes, grain, 0, 0));
    DO(cu.cuMemMap_(g->own[r], g->bytes, 0, mem, 0));
    DO(cu.cuMemSetAccess_(g->own[r], g->bytes, may, W));
    DO(cu.cuMulticastBindMem_(all, 0, mem, 0, g->bytes, 0));
  }
  DO(cu.cuMemAddressReserve_(&g->every, g->bytes, grain, 0, 0));
  DO(cu.cuMemMap_(g->every, g->bytes, 0, all, 0));
  DO(cu.cuMemSetAccess_(g->every, g->bytes, may, W));
  return 0;
}

// Each rank on its card: the kernel, the flags and tables of every place, and the workspace marked empty.
static int own_memory(Group* g, int r) {
  static _Thread_local _Alignas(8) unsigned char image[PLACES * PLACE];
  CUmodule module;
  DO(cu.cuModuleLoadData_(&module, coral_sum_own_object));
  DO(cu.cuModuleGetFunction_(&g->kernel[r], module, KERNEL));
  DO(cu.cuModuleLoadData_(&module, coral_sum_large_object));
  DO(cu.cuModuleGetFunction_(&g->large[r], module, KERNEL_LARGE));
  // All blocks of a large sum have to run at once; a card that cannot is refused here and not in its first sum, where the others would wait.
  int each = 0, sm = 0;
  DO(cu.cuOccupancyMaxActiveBlocksPerMultiprocessor_(&each, g->large[r], 128, 0));
  DO(cu.cuDeviceGetAttribute_(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, g->dev[r]));
  if (each * sm < LARGE_BLOCKS) return no("a card cannot run 512 blocks of a large sum at once, only", each * sm);
  DO(cu.cuModuleGetFunction_(&g->scatter[r], module, KERNEL_SCATTER));
  DO(cu.cuModuleGetFunction_(&g->gather[r], module, KERNEL_GATHER));
  DO(cu.cuOccupancyMaxActiveBlocksPerMultiprocessor_(&each, g->scatter[r], 128, 0));
  if (each * sm < LARGE_BLOCKS) return no("a card cannot run 512 blocks of a scatter at once, only", each * sm);
  DO(cu.cuOccupancyMaxActiveBlocksPerMultiprocessor_(&each, g->gather[r], 128, 0));
  if (each * sm < LARGE_BLOCKS) return no("a card cannot run 512 blocks of a gather at once, only", each * sm);
  memset(image, 0, sizeof image);
  for (int s = 0; s < 3; s++) for (int k = 0; k < SIZE[s].places; k++) {
    unsigned char* at = image + (size_t)(place_of(s) + k) * PLACE;
    uint32_t flags[3] = {0, 0, (uint32_t)slot_of(s)};
    uint64_t table[W];
    for (int q = 0; q < W; q++) table[q] = g->own[q] + start_of(s, k);
#ifdef PLANT_TABLE
    // Planted: rank 3 looks into the workspace behind its own.
    if (r == 3) table[3] += space_of(s);
#endif
    memcpy(at, flags, sizeof flags);
    memcpy(at + FLAGS, table, sizeof table);
    for (int i = 0; i < COUNTS / 4; i++) ((uint32_t*)(at + FLAGS + TABLE))[i] = 0x80000000u;
  }
  DO(cu.cuMemAlloc_(&g->small[r], sizeof image));
  DO(cu.cuMemcpyHtoD_(g->small[r], image, sizeof image));
  DO(cu.cuMemAlloc_(&g->counts[r], LARGE_BLOCKS * 32));
  DO(cu.cuMemsetD32_(g->counts[r], 0x80000000u, LARGE_BLOCKS * 8));
  DO(cu.cuMemsetD32_(g->own[r], 0x80000000u, g->bytes / 4));
  // The two calls above may return before the card is done, and the other cards write here from their first sum on.
  DO(cu.cuCtxSynchronize_());
  DO(cu.cuStreamCreate_(&g->aside[r], CU_STREAM_NON_BLOCKING));
  DO(cu.cuMemHostAlloc_(&g->ahead[r], AHEAD, 0));
  return 0;
}

static int open_four(Group* g, int r) {
  int rc = 0;
  // Two groups may open at once.
  if (r == 0) { pthread_mutex_lock(&lock); rc = look_up(); pthread_mutex_unlock(&lock); }
  if ((rc = meet(g, rc))) return rc;
  rc = (int)cu.cuCtxGetCurrent_(&g->ctx[r]);
  if (!rc) rc = (int)cu.cuCtxGetDevice_(&g->dev[r]);
  if (rc) rc = no("the rank's card", rc);
  if ((rc = meet(g, rc))) return rc;
  if (r == 0) rc = shared_memory(g);
  if ((rc = meet(g, rc))) return rc;
  if ((rc = meet(g, own_memory(g, r)))) return rc;
  if (r == 0) { fprintf(stderr, "coral sum of four: open, %zu MiB a card, places for %d, %d and %d sums of 1, 8 and 32 rows, one for all up to 4096\n", g->bytes >> 20, SIZE[0].places, SIZE[1].places, SIZE[2].places); fflush(stderr); }
  return 0;
}

// The member that `comm` names, if it is one of ours; `last`: it is one no more, for NCCL may give a later group the same address.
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

// The driver gives NCCL's own five calls, before it uses the five below in their place.
OUT void coral_sum_take(Join join, Abort abort_, Reduce reduce, Reduce scatter, Gather gather) { join_real = join; abort_real = abort_; reduce_real = reduce; scatter_real = scatter; gather_real = gather; }

OUT int coral_sum_join(void** comm, int ranks, Id id, int rank) {
  int rc = join_real(comm, ranks, id, rank);
  if (rc || ranks != W) return rc;
  pthread_mutex_lock(&lock);
  Group* g = 0;
  for (int i = 0; i < ngroups; i++) if (!memcmp(&groups[i].id, &id, sizeof id)) g = &groups[i];
  if (!g && ngroups < 4) { g = &groups[ngroups++]; g->id = id; }
  if (g && nmembers < 4 * W) members[nmembers++] = (Member){*comm, g, rank};
  else g = 0;
  pthread_mutex_unlock(&lock);
  if (!g) return no("more groups than", 4);
  rc = open_four(g, rank);
#ifndef PLANT_FAILED_STAYS
  if (rc) (void)member_of(*comm, 1);
#endif
  return rc;
}

// The sums of a card share their memory, or wait for the same sum of the others: they have to stand one behind the other. A sum on a second stream is refused.
static int one_stream(Group* g, int r, void* stream) {
  // By the handle, for a stream that records a graph may not be asked for its number. A handle names two streams only where the first was destroyed before the second was made; the one of the calling thread, which
  // names one for each thread, is refused.
#ifdef PLANT_STREAM_ID
  unsigned long long id = 0;
  DO(cu.cuStreamGetId_((CUstream)stream, &id));
#endif
#ifndef PLANT_STREAMS
  if (stream == (void*)CU_STREAM_PER_THREAD) return no("a sum on the calling thread's own stream, rank", r);
#endif
  if (!g->streams[r]) { g->streams[r] = 1; g->stream[r] = stream; }
#ifdef PLANT_STREAMS
  return 0;
#endif
  return g->stream[r] == stream ? 0 : no("a sum on a second stream, rank", r);
}

// The whole sum of `rows`, or one half of it. All share one workspace, so what may follow what is said here (sum_large.cu has why): behind a scatter comes its gather and nothing else, and a gather with no scatter in front of it
// is told so.
static int large(Group* g, int r, int kind, const void* in, void* out, int rows, void* stream) {
  int open = g->open[r];
#ifndef PLANT_TWO_SCATTERS
  if (open && (kind != GATHER || open != rows)) return no("behind a scatter comes the gather of its rows, rank", r);
#endif
  int n = g->larges[r];
  if (n == LARGE_CALLS) return no("more large sums than", LARGE_CALLS);
  g->larges[r]++;
  // All four have to bring the same size and the same kind to their call of the same number.
#ifdef PLANT_KINDS
  const uint32_t mine = (uint32_t)rows * 4;
#else
  const uint32_t mine = (uint32_t)rows * 4 + (uint32_t)kind;
#endif
  pthread_mutex_lock(&lock);
  uint32_t asked = g->asked_large[n];
  if (!asked) g->asked_large[n] = mine;
  pthread_mutex_unlock(&lock);
#ifndef PLANT_SIZES
  if (asked && asked != mine) return no("the ranks bring other sizes or kinds to large sum", n);
#endif
  Large p = {0};
  p.send = (uint64_t)(uintptr_t)in;
  p.recv = (uint64_t)(uintptr_t)out;
  for (int q = 0; q < W; q++) p.place[q] = g->own[q] + start_of_large();
  p.every = g->every + start_of_large();
  p.count = g->counts[r];
  p.sums = LARGE_PART;
  p.flags = LARGE_FLAGS;
  p.rank = r;
  p.rows = rows;
  p.most = LARGE_ROWS / LARGE_BLOCKS;
#ifndef PLANT_LONE
  p.lone = kind == GATHER && !open;
#endif
  // A half has a block for a row of each owner, or for two.
  int blocks = kind == WHOLE ? rows : rows / W;
  CUlaunchAttribute how = {.id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE};
  how.value.cooperative = 1;
  CUlaunchConfig c = {0};
  c.gridDimX = blocks < LARGE_BLOCKS ? (unsigned)blocks : LARGE_BLOCKS;
  c.gridDimY = c.gridDimZ = 1;
  c.blockDimX = 128;
  c.blockDimY = c.blockDimZ = 1;
  c.hStream = (CUstream)stream;
  c.attrs = &how;
  c.numAttrs = 1;
  void* args[1] = {&p};
  g->here[r]++;
  DO(cu.cuLaunchKernelEx_(&c, kind == WHOLE ? g->large[r] : kind == SCATTER ? g->scatter[r] : g->gather[r], args, 0));
  g->open[r] = kind == SCATTER ? rows : 0;
  return 0;
}

// A half for `count` numbers of one owner, if it is one of ours: whole rows of bf16. Any size that the kernels do not take is refused and never NCCL's: one card alone there would wait for ever.
static int half(Group* g, int r, int kind, const void* in, void* out, size_t count, void* stream) {
  size_t n = count / ROW;
  if (n > LARGE_ROWS / W || (n > LARGE_BLOCKS && n % LARGE_BLOCKS)) return no("a half of a sum has rows that 512 blocks do not take, of one owner", (int)n);
  if (((uintptr_t)in | (uintptr_t)out) & 15) return no("a half's memory does not begin at a multiple of 16 bytes, rank", r);
  int rc = one_stream(g, r, stream);
  return rc ? rc : large(g, r, kind, in, out, (int)n * W, stream);
}

OUT int coral_sum_scatter(const void* in, void* out, size_t count, int type, int op, void* comm, void* stream) {
  Member m = member_of(comm, 0);
  if (m.group && type == BF16 && op == SUM && count && count % ROW == 0) return half(m.group, m.rank, SCATTER, in, out, count, stream);
  if (m.group) m.group->there[m.rank]++;
  return scatter_real(in, out, count, type, op, comm, stream);
}

// Whether a gather of `count` bf16 a rank is a half's: behind a scatter each one is (another size is refused there); with none in front, whole rows of an owner, a power of two of them up to 1,024. A gather of anything else is NCCL's,
// also one that comes to whole rows by its number alone: the head's scores of 192 picks, 32,320 words each, are 1,515 of them, and those of 64 picks 505. 32,320 is 64 * 505, so no number of picks comes to a power of two. All ranks
// bring the same calls in the same order, so all go the same way.
static int by_rows(const Group* g, int r, size_t count) {
  size_t n = count / ROW;
#ifdef PLANT_ANY_GATHER
  return n && count % ROW == 0;
#endif
  return n && count % ROW == 0 && (g->open[r] || (n <= LARGE_ROWS / W && !(n & (n - 1))));
}

OUT int coral_sum_gather(const void* in, void* out, size_t count, int type, void* comm, void* stream) {
  Member m = member_of(comm, 0);
  if (m.group && type == BF16 && by_rows(m.group, m.rank, count)) return half(m.group, m.rank, GATHER, in, out, count, stream);
  if (m.group) m.group->there[m.rank]++;
  return gather_real(in, out, count, type, comm, stream);
}

OUT int coral_sum_reduce(const void* in, void* out, size_t count, int type, int op, void* comm, void* stream) {
  Member m = member_of(comm, 0);
  if (!m.group) return reduce_real(in, out, count, type, op, comm, stream);
  Group* g = m.group;
  int r = m.rank, s = 0;
  size_t rows = count / ROW;
  while (s < 3 && rows > SIZE[s].rows) s++;
  int k = -1;
  if (type == BF16 && op == SUM && rows && rows * ROW == count && rows <= LARGE_ROWS) {
    // The kernel reads and writes 16 bytes at once. Never NCCL here: one card alone there would wait for ever. No place is taken.
    int off = (((uintptr_t)in | (uintptr_t)out) & 15) != 0;
#ifdef PLANT_COUNT_FIRST
    g->next[r][s] += off;
#endif
    if (off) return no("a sum's memory does not begin at a multiple of 16 bytes, rank", r);
    int rc = one_stream(g, r, stream);
    if (rc) return rc;
    if (s == 3) return large(g, r, WHOLE, in, out, (int)rows, stream);
    k = g->next[r][s];
    if (k == SIZE[s].places) k = -1;
    else g->next[r][s]++;
    if (k < 0 && !g->there[r]) { fprintf(stderr, "coral sum of four: rank %d: no place left for %zu rows, NCCL from here on\n", r, SIZE[s].rows); fflush(stderr); }
  }
  if (k < 0) { g->there[r]++; return reduce_real(in, out, count, type, op, comm, stream); }
  int place = place_of(s) + k;
  // All four have to bring the same size to a place.
  pthread_mutex_lock(&lock);
  size_t asked = g->asked[place];
  if (!asked) g->asked[place] = count;
  pthread_mutex_unlock(&lock);
  if (asked && asked != count) return no("the ranks bring other sizes to place", place);
  CUdeviceptr at = g->small[r] + (size_t)place * PLACE;
  Params p = {0};
  p.out = (uint64_t)(uintptr_t)out;
  p.shard = (uint64_t)(uintptr_t)in;
  p.table = at + FLAGS;
  p.every = g->every + start_of(s, k);
  p.own = g->own[r] + start_of(s, k);
  p.ranks = W;
  p.rank = r;
  p.tokens = (int)rows;
  p.width = ROW;
  p.epsilon = 1e-5f;
  p.flags = at;
  // 8 blocks of 64 threads a row up to 16 rows, 4 of 128 above: what was measured.
  unsigned blocks = rows <= 16 ? 8 : 4;
  // Each row waits for the same row of the other cards, so a card has to run all its rows at once: a cooperative launch that does not fit whole is refused and not begun in part.
  CUlaunchAttribute how[2] = {{.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION}, {.id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE}};
  how[0].value.clusterDim.x = 1;
  how[0].value.clusterDim.y = blocks;
  how[0].value.clusterDim.z = 1;
  how[1].value.cooperative = 1;
  CUlaunchConfig c = {0};
  c.gridDimX = (unsigned)rows;
  c.gridDimY = blocks;
  c.gridDimZ = 1;
  c.blockDimX = 512 / blocks;
  c.blockDimY = c.blockDimZ = 1;
  c.hStream = (CUstream)stream;
  c.attrs = how;
#ifdef PLAIN_LAUNCH
  // For the test on cards alone, which times the two ways.
  c.numAttrs = 1;
#else
  c.numAttrs = 2;
#endif
  void* args[1] = {&p};
  g->here[r]++;
  DO(cu.cuLaunchKernelEx_(&c, g->kernel[r], args, 0));
  return 0;
}

// Waits until all four ranks end the group, for 2 seconds at the most: a card whose end has not begun may still store a flag of an earlier turn over what `let_through` writes.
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

// Lets every sum of this card through that waits or begins later: each row's flags say a turn 2^30 ahead of the row's own count, which is read off the card, for a group may live for more turns than any fixed
// word would let through (sum_own.cu's first comment names the word of a young group). Three times, 50 ms apart, for a card that is let through ends its step and may write over them. A card that takes longer
// for that can leave another waiting; then the process has to be ended from outside.
static int let_through(Group* g, int r) {
  unsigned char* counts = g->ahead[r];
  uint32_t* flags = (uint32_t*)(counts + PLACES * PLACE);
  DO(cu.cuMemcpyDtoHAsync_(counts, g->small[r], PLACES * PLACE, g->aside[r]));
  DO(cu.cuStreamSynchronize_(g->aside[r]));
  for (int p = 0; p < PLACES; p++) for (int row = 0; row < 32; row++) for (int i = 0; i < MARKS / 4; i++)
#ifdef PLANT_FIXED_WORD
    flags[(p * 32 + row) * (MARKS / 4) + i] = 0xC0000000u;
#else
    flags[(p * 32 + row) * (MARKS / 4) + i] = *(uint32_t*)(counts + p * PLACE + FLAGS + TABLE + row * 32) + (1u << 30);
#endif
  // The large sums' flags the same way, a block's eight by its own count.
  uint32_t* count = flags + PLACES * (MOST / 4);
  uint32_t* marks = count + LARGE_BLOCKS * 8;
  DO(cu.cuMemcpyDtoHAsync_(count, g->counts[r], LARGE_BLOCKS * 32, g->aside[r]));
  DO(cu.cuStreamSynchronize_(g->aside[r]));
  for (int b = 0; b < LARGE_BLOCKS; b++) for (int i = 0; i < LARGE_MARKS / 4; i++) marks[b * (LARGE_MARKS / 4) + i] = count[b * 8] + (1u << 30);
#ifndef PLANT_NO_END
  for (int pass = 0; pass < 3; pass++) {
    if (pass) usleep(50000);
    for (int s = 0; s < 3; s++) for (int k = 0; k < SIZE[s].places; k++)
      DO(cu.cuMemcpyHtoDAsync_(g->own[r] + start_of(s, k) + 2 * slot_of(s), flags + (place_of(s) + k) * (MOST / 4), SIZE[s].rows * MARKS, g->aside[r]));
#ifndef PLANT_LARGE_END
    DO(cu.cuMemcpyHtoDAsync_(g->own[r] + start_of_large() + LARGE_FLAGS, marks, LARGE_BLOCKS * LARGE_MARKS, g->aside[r]));
#endif
    DO(cu.cuStreamSynchronize_(g->aside[r]));
  }
#endif
  return 0;
}

// A kernel whose peer never comes waits for ever. The flags written over end it, so NCCL's abort is not the only way out. Once one rank ends the group, no sum of it counts on any card.
OUT int coral_sum_abort(void* comm) {
  Member m = member_of(comm, 1);
  int rc = 0;
  if (m.group && m.group->ahead[m.rank]) {
    Group* g = m.group;
    int r = m.rank;
    fprintf(stderr, "coral sum of four: rank %d ends: %ld sums here, %ld by NCCL\n", r, g->here[r], g->there[r]);
    fflush(stderr);
    all_end(g);
    rc = (int)cu.cuCtxPushCurrent_(g->ctx[r]);
    if (rc) rc = no("the end finds no card", rc);
    else {
      CUcontext was;
      rc = let_through(g, r);
      int back = (int)cu.cuCtxPopCurrent_(&was);
      if (back && !rc) rc = no("the end leaves the card's context", back);
    }
  }
  int ended = abort_real(comm);
#ifdef PLANT_QUIET_END
  rc = 0;
#endif
  return ended ? ended : rc;
}
