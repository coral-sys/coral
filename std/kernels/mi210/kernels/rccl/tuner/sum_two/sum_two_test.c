// sum_two_test SO: the built tuner's file on two pretend cards (fake_hip.c as libamdhip64.so.7) beside a pretend RCCL that counts its calls. Graphs of 60 sums of 1, 8 and 13 rows and of 6 of 128 rows, replayed five times with ranks that start at
// other moments; every number of every sum is checked. Then what RCCL keeps: larger sums, other types, parts of 16 bytes, sums outside a graph, a sum past the last flags, a group of another size; what is refused:
// memory off 16 bytes, a second stream, unlike sizes; and a group that ends while one card stays away. Exit 0 only when all is right.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define W 2
#define ROW 5376
#define PLACES 8192
typedef struct { char internal[128]; } Id;
typedef int (*Join)(void**, int, Id, int);
typedef int (*Abort)(void*);
typedef int (*Reduce)(const void*, void*, size_t, int, int, void*, void*);
extern void fake_card(int), fake_capture(int), fake_first(int), fake_slow(unsigned);
extern int fake_replay(void);
extern _Atomic int fake_launches, fake_hung, fake_bad;
static Join join_;
static Abort abort_;
static Reduce reduce;
static int (*by_library)(void);
static _Atomic int wrong, by_rccl, aborted, refused, other_sizes, replaying;
// The band table of the group: 128 rows of 5,376 numbers are ours.
#define OWN "world=2;own:1376256;ar:0:344064:tree:ll;ar:344065:max:tree:simple;ag:0:max:ring:simple;bc:0:max:ring:ll"
#define REST "ar:0:max:tree:simple"
static pthread_barrier_t bar;
static uint16_t from(float f) { uint32_t w; memcpy(&w, &f, 4); return (uint16_t)(w >> 16); }
static int rccl_join(void** comm, int ranks, Id id, int rank) { (void)ranks; *comm = (void*)(uintptr_t)(0x1000 * (id.internal[0] + 1) + rank + 1); return 0; }
// RCCL's abort waits for the graphs of both ranks, so nothing that they wait for may come behind it.
static int rccl_abort(void* comm) {
  (void)comm;
  aborted++;
  for (int i = 0; replaying && i < 3000; i++) usleep(1000);
  if (replaying && !getenv("FAKE_COPY_FAILS")) { printf("WRONG: RCCL's abort waits for a graph that does not end\n"); wrong++; }
  return 0;
}
static int rccl_reduce(const void* i, void* o, size_t c, int t, int op, void* comm, void* s) { (void)i; (void)o; (void)c; (void)t; (void)op; (void)comm; (void)s; by_rccl++; return 0; }
static const size_t rows_of[4] = {1, 8, 13, 128};
// Fewer of the largest: 60 of them are 40 million numbers a card and replay, more than a busy machine has time for.
static const int sums_of[4] = {60, 60, 60, 6};
#define CHECK(x) do { if (!(x)) { printf("WRONG line %d rank %d: %s\n", __LINE__, r, #x); wrong++; } } while (0)
#define ALL pthread_barrier_wait(&bar)
static void* const LANE = (void*)16;

static void* end_of(void* comm) { int r = -1; CHECK(abort_(comm) == (getenv("FAKE_COPY_FAILS") ? 3 : 0)); return 0; }

static void* card(void* a) {
  int r = (int)(intptr_t)a, turns = getenv("SHORT") ? 1 : 5;
  fake_card(r);
  Id id = {{0}};
  void* comm;
  if (join_(&comm, W, id, r)) { refused++; return 0; }
  if (getenv("FAKE_APART")) {
    // One card cannot read the other: RCCL makes every sum, on both.
    fake_capture(1);
    CHECK(!reduce(0, 0, ROW, 9, 0, comm, LANE) && !abort_(comm));
    return 0;
  }
  // The larger sizes stand first, so what a smaller sum reads is left from another one. Every sum has a buffer of its own, and the last third stands in place, as our plans have it.
  int taken = 0;
  for (int s = 3; s >= 0; s--) {
    size_t n = rows_of[s] * ROW, sums = (size_t)sums_of[s];
    uint16_t *in = aligned_alloc(16, n * sums * 2), *out = aligned_alloc(16, n * sums * 2);
    fake_capture(1);
    for (size_t k = 0; k < sums; k++) CHECK(!reduce(in + k * n, k % 3 == 2 ? in + k * n : out + k * n, n, 9, 0, comm, LANE));
    fake_capture(0);
    CHECK(by_library() == 0);
    taken += sums_of[s];
    ALL;
    for (int turn = 0; turn < turns && !wrong; turn++) {
      for (size_t k = 0; k < sums; k++) for (size_t i = 0; i < n; i++) in[k * n + i] = from((float)((int)(i * 7 + k * 3 + (size_t)turn * 5) % 23 - 11) * (float)(r + 1));
      ALL;
      usleep((unsigned)((r * 7 + turn * 3) % 5) * 300);
      CHECK(!fake_replay());
      ALL;
      long bad = 0;
      for (size_t k = 0; k < sums; k++) for (size_t i = 0; i < n; i++) {
        uint16_t want = from((float)((int)(i * 7 + k * 3 + (size_t)turn * 5) % 23 - 11) * 3.0f), got = (k % 3 == 2 ? in : out)[k * n + i];
        // -0.0 and 0.0 are one number.
        bad += got != want && ((got | want) & 0x7fff);
      }
      if (bad) { printf("WRONG at %zu rows, replay %d, rank %d: %ld numbers\n", rows_of[s], turn, r, bad); wrong++; }
      ALL;
    }
    free(in); free(out);
    if (wrong || fake_hung) return 0;
  }
  ALL;
  if (r == 0) CHECK(!by_rccl && fake_launches == 2 * taken * turns * W);
  ALL;
  // What RCCL keeps, a rank: 129 rows, numbers of 32 bits, another operation, a count that 16 bytes do not divide; and a sum of ours outside a graph, which takes no place.
  uint16_t* one = aligned_alloc(16, 128 * ROW * 2);
  fake_capture(1);
  CHECK(!reduce(one, one, 129 * ROW, 9, 0, comm, LANE) && !reduce(one, one, ROW, 7, 0, comm, LANE) && !reduce(one, one, ROW, 9, 1, comm, LANE) && !reduce(one, one, ROW + 4, 9, 0, comm, LANE));
  fake_capture(0);
  CHECK(by_library() == 1);
  CHECK(!reduce(one, one, ROW, 9, 0, comm, LANE) && by_library() == 1);
  ALL;
  if (r == 0) CHECK(by_rccl == 5 * W);
  // Refused, without a place: memory off 16 bytes, and a second stream.
  fake_capture(1);
  CHECK(reduce(one + 1, one, ROW, 9, 0, comm, LANE) == 3 && reduce(one, one + 4, ROW, 9, 0, comm, LANE) == 3 && reduce(one, one, ROW, 9, 0, comm, (void*)32) == 3);
  fake_capture(0);
  ALL;
  // Unlike sizes at one place: the second to come is refused.
  fake_capture(1);
  other_sizes += reduce(one, one, (size_t)(r ? 8 : 5) * ROW, 9, 0, comm, LANE) == 3;
  fake_capture(0);
  taken++;
  ALL;
  if (r == 0) CHECK(other_sizes == 1);
  ALL;
  // Every place that is left, and one sum more, which is RCCL's on both.
  fake_capture(1);
  for (; taken < PLACES; taken++) CHECK(!reduce(one, one, ROW, 9, 0, comm, LANE));
  ALL;
  if (r == 0) CHECK(by_rccl == 5 * W);
  ALL;
  CHECK(!reduce(one, one, ROW, 9, 0, comm, LANE));
  fake_capture(0);
  ALL;
  if (r == 0) CHECK(by_rccl == 6 * W);
  static void* all[W];
  all[r] = comm;
  ALL;
  if (wrong) return 0;
  // The end while a card is away. Rank 0 makes two steps of the first eleven of those sums. Rank 1 begins one, and tells rank 0 of its first sum only when rank 0's end has begun; rank 0 comes to its second step after that. So what the end
  // writes has to stand over rank 1's flag of the first.
  pthread_t e[W];
  fake_first(22);
  ALL;
  if (r == 1) {
    fake_slow(600000);
    CHECK(!fake_replay());
    return 0;
  }
  pthread_create(&e[0], 0, end_of, all[0]);
  usleep(1000);
  CHECK(!fake_replay());
  usleep(700000);
  replaying = 1;
  pthread_create(&e[1], 0, end_of, all[1]);
  CHECK(!fake_replay());
  replaying = 0;
  for (int q = 0; q < W; q++) pthread_join(e[q], 0);
  return 0;
}

int main(int argc, char** argv) {
  void* so = argc == 2 ? dlopen(argv[1], RTLD_NOW) : 0;
  if (!so) { printf("%s\n", argc == 2 ? dlerror() : "sum_two_test SO"); return 2; }
  void (*take)(Join, Abort, Reduce) = (void (*)(Join, Abort, Reduce))dlsym(so, "coral_sum_take");
  join_ = (Join)dlsym(so, "coral_sum_join"); abort_ = (Abort)dlsym(so, "coral_sum_abort"); reduce = (Reduce)dlsym(so, "coral_sum_reduce");
  by_library = (int (*)(void))dlsym(so, "coral_sum_by_library");
  if (!take || !by_library || !join_ || !abort_ || !reduce || !dlsym(so, "coral_tuner_live") || !dlsym(so, "ncclTunerPlugin_v4")) { printf("a name is missing\n"); return 2; }
  take(rccl_join, rccl_abort, rccl_reduce);
  setenv("CORAL_COLL_BANDS", OWN, 1);
  pthread_barrier_init(&bar, 0, W);
  pthread_t t[W];
  for (intptr_t r = 0; r < W; r++) pthread_create(&t[r], 0, card, (void*)r);
  for (int r = 0; r < W; r++) pthread_join(t[r], 0);
  if (refused) { printf("REFUSED by %d ranks\n", refused); return 3; }
  int r = 0;
  if (getenv("FAKE_APART")) CHECK(by_rccl == W && !fake_launches);
  if (!wrong) CHECK(aborted == W);
  // A group whose table has no word for our own sums is RCCL's alone, also at the address of a rank of the group that ended.
  setenv("CORAL_COLL_BANDS", "world=2;" REST, 1);
  Id again = {{0}};
  void* comm;
  int before = by_rccl;
  fake_capture(1);
  if (!wrong) CHECK(!join_(&comm, 2, again, 0) && !reduce((void*)2, (void*)2, ROW, 9, 0, comm, LANE) && by_rccl == before + 1);
  // Refused: more bytes than a stage has, a group of another size, a table that does not read, and one of another size.
  static const char* no[] = {"world=2;own:1376257;" REST, "world=3;own:8;" REST, "world=2;own:8", "world=3;" REST};
  for (int i = 0; i < 4 && !wrong; i++) { setenv("CORAL_COLL_BANDS", no[i], 1); CHECK(join_(&comm, i == 1 ? 3 : 2, again, 0) == 3); }
  printf("sum of two: %d launches, %d by RCCL, %d hung, %d with a wrong shape, %d wrong\n", fake_launches, by_rccl, fake_hung, fake_bad, wrong);
  // Where no copy reaches a card, its waits do not end, and the end says so.
  if (getenv("FAKE_COPY_FAILS")) return wrong || !fake_hung || fake_bad;
  return wrong || fake_hung || fake_bad;
}
