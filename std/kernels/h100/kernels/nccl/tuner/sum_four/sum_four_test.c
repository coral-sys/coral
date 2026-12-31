// sum_four_test SO: the built coral_tuner.so on four pretend cards (fake_cuda.c as libcuda.so.1) beside a pretend NCCL that counts its calls. A capture of 86 sums at 1, 8 and 32 rows, replayed
// nine times with ranks that start at other moments, so each slot of each workspace is used four times and more; every number of every sum is checked. Then what NCCL keeps: larger sums, other types, a
// group of two, the sums past the last place, and a group that ends while one card stays away; memory off 16 bytes, which is refused; and a later group of two that NCCL gives the address of the one that
// ended. Exit 0 only when all is right.
// CALLS=FILE: every collective call of a server's plans, step after step in one group, as the server's own: `CALL, plan, number, unit, ENTRY, COUNT, apart or in place`, with tabs, as the plans' own test counts them. Rows of 4,096
// bf16 by the entry's name are ours. Or by hand, `KIND TYPE COUNT WHO`, KIND reduce, scatter or gather, WHO ours or nccl. A call of
// ours has to be right in its numbers and leave NCCL alone; any other has to reach NCCL on all four ranks. All numbers are looked at when a kind and size comes for the first time, one of 97 after that.
// PARTNER=ROWS[s|g],SECONDS: another case alone, a sum, or with s a scatter, with g a gather that no scatter stands in front of. Card 3 comes to a sum of ROWS rows SECONDS later by the cards' clock, and then all four have the sum; or never (0), and then each of the other three launches ends by itself after its
// 75 seconds and has written nothing. At 120 seconds the others are gone. Of a small sum card 3 has all parts then, for a launch sends before it waits, and has the right sum, in a step that has failed on three cards, and so of a scatter; of a large
// one and of a gather it waits for the others' quarters or rows and ends as they did.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#define W 4
#define ROW 4096
#define SUMS 86
typedef struct { char internal[128]; } Id;
typedef int (*Join)(void**, int, Id, int);
typedef int (*Abort)(void*);
typedef int (*Reduce)(const void*, void*, size_t, int, int, void*, void*);
typedef int (*Gather)(const void*, void*, size_t, int, void*, void*);
extern void fake_card(int), fake_capture(int), fake_late(int), fake_slow(unsigned);
extern int fake_replay(void);
extern _Atomic int fake_launches, fake_hung, fake_bad;
extern int64_t fake_ns(void);
static Join join_;
static Abort abort_;
static Reduce reduce, scatter;
static Gather gather;
static _Atomic int wrong, by_nccl, aborted, refused, opened_cuda;
// The tuner's own look for the driver's library, counted: once a process, however many groups open.
void* dlopen(const char* name, int how) {
  static void* (*real)(const char*, int);
  if (!real) real = (void* (*)(const char*, int))dlsym(RTLD_NEXT, "dlopen");
  opened_cuda += name && !strcmp(name, "libcuda.so.1");
  return real(name, how);
}
static pthread_barrier_t bar;
static uint16_t from(float f) { uint32_t w; memcpy(&w, &f, 4); return (uint16_t)(w >> 16); }
static int nccl_join(void** comm, int ranks, Id id, int rank) { (void)ranks; *comm = (void*)(uintptr_t)(0x1000 * (id.internal[0] + 1) + rank + 1); return 0; }
static int nccl_abort(void* comm) { (void)comm; aborted++; return 0; }
static int nccl_reduce(const void* i, void* o, size_t c, int t, int op, void* comm, void* s) { (void)i; (void)o; (void)c; (void)t; (void)op; (void)comm; (void)s; by_nccl++; return 0; }
static int nccl_gather(const void* i, void* o, size_t c, int t, void* comm, void* s) { return nccl_reduce(i, o, c, t, 0, comm, s); }
static const size_t rows_of[3] = {1, 8, 32};
// The two halves by rows: a row or two of each owner a block, and few blocks. The widest is left out by SHORT.
static const int halves_of[4] = {32, 1024, 2048, 4096};
// The scores of 192 picks from a rank's quarter of the words, 1,515 * ROW: what the head of DeepSeek-V4-Flash gathers with draft tokens for 32 requests.
#define HEAD ((size_t)192 * 32320)
#define LARGE_FILE 20000
static int halves = 4;
static _Atomic int other_kinds;
// Large sums: sizes that 512 blocks divide, and others.
// The widest stand last and are left out by SHORT.
static const int large_of[7] = {48, 193, 512, 1000, 2047, 3000, 4096};
static int larges = 7;
static _Atomic int other_sizes;
static int turns = 9;  // SHORT: one, for a planted fault that the later cases show
#define CHECK(x) do { if (!(x)) { printf("WRONG line %d rank %d: %s\n", __LINE__, r, #x); wrong++; } } while (0)

static void* end_of(void* comm) { int r = -1; CHECK(abort_(comm) == (getenv("FAKE_COPY_FAILS") ? 3 : 0)); return 0; }

// Every call of a server's plans.
static struct { char kind; int type, ours, first, there; size_t count; } calls[LARGE_FILE];
static int ncalls, nccl_before;
static int read_calls(const char* file) {
  FILE* f = fopen(file, "r");
  if (!f) { printf("no file %s\n", file); return 1; }
  char line[400], kind[16], who[16], entry[120], place[16];
  while (fgets(line, sizeof line, f)) {
    if (line[0] == '#' || line[0] == '\n' || !strncmp(line, "STEP\t", 5)) continue;
    int type = 0, there = 0, ok = ncalls < LARGE_FILE;
    size_t count = 0;
    if (!strncmp(line, "CALL\t", 5)) {
      const char* last = strrchr(line, '\t');
      ok = ok && sscanf(line, "CALL\t%*[^\t]\t%*[^\t]\t%*[^\t]\t%119[^\t]\t%zu", entry, &count) == 2 && last && sscanf(last + 1, "%15[a-z ]", place) == 1 && (!strncmp(place, "apart", 5) || !strncmp(place, "in place", 8));
      const char* name = ok ? entry : "";
      strcpy(kind, strstr(name, "reduce_scatter") ? "scatter" : strstr(name, "all_reduce") ? "reduce" : strstr(name, "all_gather") ? "gather" : "?");
      size_t end = strlen(name);
      int bf16 = end > 5 && !strcmp(name + end - 5, "_bf16");
      strcpy(who, bf16 && strstr(name, "_h4096_") ? "ours" : "nccl");
      type = bf16 ? 9 : 2;  // NCCL's numbers: 9 for bf16; what is no bf16 is a stranger to the library, and one other number stands for all of them
      there = !strncmp(place, "in", 2);
    } else ok = ok && sscanf(line, "%15s %d %zu %15s", kind, &type, &count, who) == 4;
    ok = ok && strchr("rsg", kind[0]) && (!strcmp(who, "ours") || !strcmp(who, "nccl")) && count;
    if (!ok) { printf("not a call: %s", line); fclose(f); return 1; }
    int first = 1;
    for (int k = 0; k < ncalls && first; k++) first = calls[k].kind != kind[0] || calls[k].type != type || calls[k].count != count || calls[k].there != there;
    calls[ncalls].kind = kind[0]; calls[ncalls].type = type; calls[ncalls].count = count; calls[ncalls].there = there; calls[ncalls].ours = who[0] == 'o'; calls[ncalls++].first = first;
  }
  fclose(f);
  if (!ncalls) printf("the file has no call\n");
  return !ncalls;
}
static void* server(void* a) {
  int r = (int)(intptr_t)a;
  fake_card(r);
  Id id = {{0}};
  void* comm;
  if (join_(&comm, W, id, r)) { refused++; return 0; }
  size_t most = ROW;
  for (int k = 0; k < ncalls; k++) { size_t n = calls[k].count * (calls[k].kind == 'r' ? 1 : W); if (calls[k].ours && n > most) most = n; }
  uint16_t *one = calloc(most, 2), *two = calloc(most, 2);
  time_t begun = time(0);
  for (int k = 0; k < ncalls && !wrong; k++) {
    char kind = calls[k].kind;
    size_t count = calls[k].count, n = kind == 'r' ? count : count * W, given = kind == 'g' ? count : n, gives = kind == 's' ? count : n, step = calls[k].first ? 1 : 97, base = kind == 's' ? count * (size_t)r : 0;
    // A call seen before is looked at in every 97th number, by its place among the numbers of one owner.
    size_t owners = kind == 'g' ? W : 1, each = gives / owners, from_ = (step - base % step) % step;
    // In place: a gather's rows lie at their place among all, a scatter leaves them there.
    uint16_t *in = one + (calls[k].there && kind == 'g' ? count * (size_t)r : 0), *out = calls[k].there ? one + (kind == 's' ? count * (size_t)r : 0) : two;
    if (!calls[k].ours) in = one, out = two;
    if (calls[k].ours) {
      if (!calls[k].there || kind == 'g') for (size_t q = 0; q < owners; q++) for (size_t i = from_; i < each; i += step) out[q * each + i] = 0x7fc1;
      for (size_t i = 0; i < given; i += step) in[i] = kind == 'g' ? from((float)(r * 50 + (int)((i + (size_t)k) % 17))) : from((float)((int)(i * 7 + (size_t)k * 5) % 23 - 11) * (float)(r + 1));
    }
    pthread_barrier_wait(&bar);
    if (r == 0) nccl_before = by_nccl;
    pthread_barrier_wait(&bar);
    int rc = kind == 'r' ? reduce(in, out, count, calls[k].type, 0, comm, 0) : kind == 's' ? scatter(in, out, count, calls[k].type, 0, comm, 0) : gather(in, out, count, calls[k].type, comm, 0);
    if (rc) { printf("WRONG: call %d, %c of %zu, type %d, is refused: %d\n", k + 1, kind, count, calls[k].type, rc); wrong++; }
    pthread_barrier_wait(&bar);
    if (r == 0 && !wrong && by_nccl - nccl_before != (calls[k].ours ? 0 : W)) { printf("WRONG: call %d, %c of %zu, type %d: %d ranks went to NCCL, it is %s\n", k + 1, kind, count, calls[k].type, by_nccl - nccl_before, calls[k].ours ? "ours" : "NCCL's"); wrong++; }
    long bad = 0;
    // Where nothing new was laid, what lay there before was summed or brought: only the places of this call are looked at.
    if (calls[k].ours && !wrong) for (size_t q = 0; q < owners; q++) for (size_t at = from_; at < each; at += step) {
      size_t i = q * each + at, j = at + base;
      uint16_t want = kind == 'g' ? from((float)((int)q * 50 + (int)((j + (size_t)k) % 17))) : from((float)((int)(j * 7 + (size_t)k * 5) % 23 - 11) * 10.0f);
      bad += out[i] != want && ((out[i] | want) & 0x7fff);
    }
    if (bad) { printf("WRONG: call %d, %c of %zu: %ld numbers on rank %d\n", k + 1, kind, count, bad, r); wrong++; }
    pthread_barrier_wait(&bar);
    if (r == 0 && (k + 1) % 100 == 0) { printf("%d of %d calls after %ld s\n", k + 1, ncalls, (long)(time(0) - begun)); fflush(stdout); }  // a run that is cut off says where
  }
  pthread_barrier_wait(&bar);
  CHECK(!abort_(comm));
  free(one); free(two);
  return 0;
}

static int partner_rows, partner_late;
static char partner_kind;
static void* partner(void* a) {
  int r = (int)(intptr_t)a;
  fake_card(r);
  Id id = {{0}};
  void* comm;
  if (join_(&comm, W, id, r)) { refused++; return 0; }
  size_t n = (size_t)partner_rows * ROW;
  uint16_t *in = malloc(n * 2), *out = calloc(n, 2);
  for (size_t i = 0; i < n; i++) in[i] = from((float)(r + 1));
  fake_capture(1);
  size_t own = n / W, some = partner_kind == 's' ? own : n;
  CHECK(!(partner_kind == 's' ? scatter(in, out, own, 9, 0, comm, 0) : partner_kind == 'g' ? gather(in, out, own, 9, comm, 0) : reduce(in, out, n, 9, 0, comm, 0)));
  fake_capture(0);
  pthread_barrier_wait(&bar);
  if (r == 3 && !partner_late) return 0;
  if (r == 3) usleep((unsigned)partner_late * 1000000u / 15);
  int64_t begun = fake_ns();
  CHECK(!fake_replay());
  int64_t waited = fake_ns() - begun;
  int alone = partner_late > 75, asks_again = partner_kind == 'g' || (!partner_kind && partner_rows > 32), ended = r == 3 ? alone && asks_again : alone || !partner_late;
  for (size_t i = 0; i < some; i++) { uint16_t want = from(ended ? 0.0f : partner_kind == 'g' ? (float)(i / own + 1) : 10.0f); if (out[i] != want) { CHECK(out[i] == want); break; } }
  if (ended) CHECK(waited > 75000000000ll && waited < 140000000000ll);
  printf("rank %d waited %.1f s of the cards' clock\n", r, (double)waited / 1e9);
  return 0;
}

static void* card(void* a) {
  int r = (int)(intptr_t)a;
  fake_card(r);
  Id id = {{0}};
  void* comm;
  int rc = join_(&comm, W, id, r);
  if (rc) { refused++; return 0; }
  // Every sum has a buffer of its own, and the last third stands in place, as our plans have it.
  for (int s = 0; s < 3; s++) {
    size_t n = rows_of[s] * ROW;
    uint16_t *in = malloc(n * SUMS * 2), *out = malloc(n * SUMS * 2);
    fake_capture(1);
    for (int k = 0; k < SUMS; k++) CHECK(!reduce(in + k * n, k % 3 == 2 ? in + k * n : out + k * n, n, 9, 0, comm, 0));
    fake_capture(0);
    pthread_barrier_wait(&bar);
    for (int turn = 0; turn < turns && !wrong; turn++) {
      for (size_t k = 0; k < SUMS; k++) for (size_t i = 0; i < n; i++) in[k * n + i] = from((float)((int)(i * 7 + k * 3 + (size_t)turn * 5) % 23 - 11) * (float)(r + 1));
      pthread_barrier_wait(&bar);
      usleep((unsigned)((r * 7 + turn * 3) % 5) * 300);
      CHECK(!fake_replay());
      pthread_barrier_wait(&bar);
      long bad = 0;
      for (size_t k = 0; k < SUMS; k++) for (size_t i = 0; i < n; i++) {
        uint16_t want = from((float)((int)(i * 7 + k * 3 + (size_t)turn * 5) % 23 - 11) * 10.0f), got = (k % 3 == 2 ? in : out)[k * n + i];
        // -0.0 and 0.0 are one number: the sum of four zeros keeps the first one's sign.
        bad += got != want && ((got | want) & 0x7fff);
      }
      if (bad) { printf("WRONG at %zu rows, replay %d, rank %d: %ld numbers\n", rows_of[s], turn, r, bad); wrong++; }
      pthread_barrier_wait(&bar);
    }
    free(in); free(out);
  }
  // The large sums, which share one workspace, five times one behind the other.
  {
    size_t all = 0; for (int k = 0; k < larges; k++) all += (size_t)large_of[k] * ROW;
    uint16_t *in = malloc(all * 2), *out = malloc(all * 2);
    fake_capture(1);
    size_t at = 0; for (int k = 0; k < larges; k++) { CHECK(!reduce(in + at, k & 1 ? in + at : out + at, (size_t)large_of[k] * ROW, 9, 0, comm, 0)); at += (size_t)large_of[k] * ROW; }
    fake_capture(0);
    for (int turn = 0; turn < 5 && !wrong; turn++) {
      for (size_t i = 0; i < all; i++) in[i] = from((float)((int)(i * 7 + (size_t)turn * 5) % 23 - 11) * (float)(r + 1));
      pthread_barrier_wait(&bar);
      usleep((unsigned)((r * 7 + turn * 3) % 5) * 300);
      CHECK(!fake_replay());
      pthread_barrier_wait(&bar);
      long bad = 0; at = 0;
      for (int k = 0; k < larges; k++) for (size_t i = 0; i < (size_t)large_of[k] * ROW; i++, at++) {
        uint16_t want = from((float)((int)(at * 7 + (size_t)turn * 5) % 23 - 11) * 10.0f), got = (k & 1 ? in : out)[at];
        bad += got != want && ((got | want) & 0x7fff);
      }
      if (bad) { printf("WRONG in large sums, replay %d, rank %d: %ld numbers\n", turn, r, bad); wrong++; }
      pthread_barrier_wait(&bar);
    }
    free(in); free(out);
  }
  // The halves: a scatter and its gather; two gathers behind each other that no scatter stands in front of; a whole sum; and a scatter into its place among all rows, gathered there. Rank 3 is late to read what it gathered: who goes
  // on without asking writes over it.
  for (int k = 0; k < halves && !wrong; k++) {
    size_t n = (size_t)halves_of[k] * ROW, own = n / W;
    uint16_t *in = malloc(n * 2), *mid = malloc(own * 2), *out = malloc(n * 2), *put = malloc(n * 2), *all = malloc(n * 2), *own_of[2] = {malloc(own * 2), malloc(own * 2)}, *got[2] = {malloc(n * 2), malloc(n * 2)};
    fake_capture(1);
    CHECK(!scatter(in, mid, own, 9, 0, comm, 0) && !gather(mid, out, own, 9, comm, 0));
    for (int x = 0; x < 2; x++) CHECK(!gather(own_of[x], got[x], own, 9, comm, 0));
    if (n > 32 * ROW) CHECK(!reduce(in, all, n, 9, 0, comm, 0));
    CHECK(!scatter(in, put + (size_t)r * own, own, 9, 0, comm, 0) && !gather(put + (size_t)r * own, put, own, 9, comm, 0));
    fake_capture(0);
    fake_late(r == 3);
    for (int turn = 0; turn < 3 && !wrong; turn++) {
      for (size_t i = 0; i < n; i++) in[i] = from((float)((int)(i * 7 + (size_t)turn * 5) % 23 - 11) * (float)(r + 1));
      for (size_t i = 0; i < own; i++) { own_of[0][i] = from((float)(r * 50 + (int)(i % 17) + turn)); own_of[1][i] = from(-(float)(r * 50 + (int)(i % 13) + turn)); }
      pthread_barrier_wait(&bar);
      CHECK(!fake_replay());
      pthread_barrier_wait(&bar);
      long bad = 0, lost = 0;
      for (size_t i = 0; i < n; i++) {
        uint16_t want = from((float)((int)(i * 7 + (size_t)turn * 5) % 23 - 11) * 10.0f);
        bad += (out[i] != want && ((out[i] | want) & 0x7fff)) || (put[i] != want && ((put[i] | want) & 0x7fff)) || (n > 32 * ROW && all[i] != want && ((all[i] | want) & 0x7fff));
        int q = (int)(i / own); size_t j = i % own;
        lost += got[0][i] != from((float)(q * 50 + (int)(j % 17) + turn)) || got[1][i] != from(-(float)(q * 50 + (int)(j % 13) + turn));
      }
      if (bad || lost) { printf("WRONG in halves of %d rows, replay %d, rank %d: %ld numbers of sums, %ld of gathers alone\n", halves_of[k], turn, r, bad, lost); wrong++; }
      pthread_barrier_wait(&bar);
    }
    fake_late(0);
    free(in); free(mid); free(out); free(put); free(all); for (int x = 0; x < 2; x++) { free(own_of[x]); free(got[x]); }
  }
  // One sum alone in a graph, six times without a stop, rank 3 late to look each time: a quick card is a whole turn further on and has stored the next flag over the one that rank 3 waits for.
  uint16_t* alone = malloc(8 * ROW * 2);
  for (int i = 0; i < 8 * ROW; i++) alone[i] = from((float)(r + 1));
  fake_capture(1);
  uint16_t* sum = malloc(8 * ROW * 2);
  CHECK(!reduce(alone, sum, 8 * ROW, 9, 0, comm, 0));
  fake_capture(0);
  pthread_barrier_wait(&bar);
  fake_late(r == 3);
  for (int k = 0; k < 6; k++) CHECK(!fake_replay());
  fake_late(0);
  if (!fake_hung) for (int i = 0; i < 8 * ROW; i++) if (sum[i] != from(10.0f)) { CHECK(sum[i] == from(10.0f)); break; }
  pthread_barrier_wait(&bar);
  if (wrong || fake_hung) return 0;
  // What NCCL keeps, a rank: 4,097 rows; numbers of 32 bits; part of a row.
  CHECK(!reduce(0, 0, 4097 * ROW, 9, 0, comm, 0) && !reduce(0, 0, ROW, 7, 0, comm, 0) && !reduce(0, 0, ROW / 2, 9, 0, comm, 0));
  pthread_barrier_wait(&bar);
  if (r == 0) CHECK(by_nccl == 3 * W);
  pthread_barrier_wait(&bar);
  // Memory off 16 bytes is refused, and takes no place: of 192 places of 8 rows 87 are taken, 105 more are kernels, the next is NCCL's.
  CHECK(reduce(sum + 1, sum, 8 * ROW, 9, 0, comm, 0) == 3 && reduce(sum, sum + 4, 8 * ROW, 9, 0, comm, 0) == 3);
  fake_capture(1);
  for (int k = 0; k < 106; k++) CHECK(!reduce(sum, sum, 8 * ROW, 9, 0, comm, 0));
  fake_capture(0);
  pthread_barrier_wait(&bar);
  if (r == 0) CHECK(by_nccl == 4 * W);
  pthread_barrier_wait(&bar);
  // A sum on a second stream is refused, small or large, and one on the calling thread's own; and a large sum of another size than the other ranks' of the same number.
  fake_capture(1);
  CHECK(reduce(sum, sum, 8 * ROW, 9, 0, comm, (void*)8) == 3 && reduce(sum, sum, 48 * ROW, 9, 0, comm, (void*)8) == 3 && reduce(sum, sum, 8 * ROW, 9, 0, comm, (void*)2) == 3);
  other_sizes += reduce(sum, sum, (size_t)(r ? 40 : 33) * ROW, 9, 0, comm, 0) == 3;
  fake_capture(0);
  pthread_barrier_wait(&bar);
  if (r == 0) CHECK(other_sizes >= 1);
  pthread_barrier_wait(&bar);
  // Behind a scatter comes its own gather alone. A half of 600 rows an owner, off 16 bytes, or on a second stream is refused; other types and parts of a row are NCCL's, and so are gathers of the head's scores, whole rows by their number alone, but behind a scatter. And a gather where the others scatter is refused.
  int kept_by_nccl = by_nccl;
  pthread_barrier_wait(&bar);
  uint16_t* room = malloc(48 * ROW * 2);
  fake_capture(1);
  CHECK(!scatter(room, room, 8 * ROW, 9, 0, comm, 0) && scatter(room, room, 8 * ROW, 9, 0, comm, 0) == 3 && gather(room, room, 4 * ROW, 9, comm, 0) == 3 && gather(room, room, HEAD, 9, comm, 0) == 3 && reduce(room, room, 48 * ROW, 9, 0, comm, 0) == 3);
  CHECK(!gather(room, room, 8 * ROW, 9, comm, 0) && scatter(room, room, 600 * ROW, 9, 0, comm, 0) == 3 && gather(room + 1, room, 8 * ROW, 9, comm, 0) == 3);
  CHECK(scatter(room, room, 8 * ROW, 9, 0, comm, (void*)8) == 3);
  other_kinds += (r ? scatter(room, room, 8 * ROW, 9, 0, comm, 0) : gather(room, room, 8 * ROW, 9, comm, 0)) == 3;
  pthread_barrier_wait(&bar);
  CHECK(!gather(room, room, 8 * ROW, 9, comm, 0));
  fake_capture(0);
  pthread_barrier_wait(&bar);
  if (r == 0) CHECK(other_kinds >= 1 && by_nccl == kept_by_nccl);
  pthread_barrier_wait(&bar);
  CHECK(!gather(room, room, HEAD, 9, comm, 0) && !gather(room, room, HEAD / 3, 9, comm, 0) && !gather(room, room, 1536 * ROW, 9, comm, 0) && !gather(room, room, 2048 * ROW, 9, comm, 0));
  CHECK(!scatter(room, room, ROW, 7, 0, comm, 0) && !scatter(room, room, ROW / 2, 9, 0, comm, 0) && !gather(room, room, 6, 2, comm, 0) && !gather(room, room, ROW / 2, 9, comm, 0));
  pthread_barrier_wait(&bar);
  if (r == 0) { CHECK(by_nccl == kept_by_nccl + 8 * W); by_nccl = kept_by_nccl; }
  pthread_barrier_wait(&bar);
  // 96 places of 32 rows, 86 taken: ten more are kernels, the next is NCCL's on every rank. A large sum stands among them.
  fake_capture(1);
  uint16_t* one = malloc(1000 * ROW * 2);
  for (int k = 0; k < 11; k++) { CHECK(!reduce(one, one, 32 * ROW, 9, 0, comm, 0)); if (k == 4) CHECK(!reduce(one, one, 1000 * ROW, 9, 0, comm, 0)); }
  fake_capture(0);
  pthread_barrier_wait(&bar);
  if (r == 0) CHECK(by_nccl == 5 * W);
  if (r == 0) CHECK(fake_launches == (3 * turns * SUMS + 6 + 5 * larges + 3 * (7 * halves - 1)) * W);
  static void* all[W];
  all[r] = comm;
  pthread_barrier_wait(&bar);
  // Rank 3 stays away: the others wait in the first of eleven sums, and the end of the group lets them through all of them, two steps of them. Rank 1 makes the first step alone, and sends its part of it only when the ends of the others have
  // begun. Rank 0 comes to its second step after that: what the end writes has to stand over rank 1's flag of the first.
  if (r == 3) {
    pthread_t e[W];
    usleep(300000);
    for (int q = 0; q < W; q++) if (q != 1) pthread_create(&e[q], 0, end_of, all[q]);
    usleep(900000);
    pthread_create(&e[1], 0, end_of, all[1]);
    for (int q = 0; q < W; q++) pthread_join(e[q], 0);
    return 0;
  }
  if (r == 1) fake_slow(600000);
  CHECK(!fake_replay());
  if (r == 0) usleep(700000);
  if (r != 1) CHECK(!fake_replay());
  return 0;
}

// A second group of four, for which the pretend driver has no memory: it is refused, and its address is NCCL's.
static void* second(void* a) {
  int r = (int)(intptr_t)a;
  fake_card(r);
  Id id = {{7}};
  void* comm;
  CHECK(join_(&comm, W, id, r));
  pthread_barrier_wait(&bar);
  // An address off 16 bytes, which only a member of ours refuses.
  CHECK(!reduce((void*)2, (void*)2, ROW, 9, 0, comm, 0));
  return 0;
}

int main(int argc, char** argv) {
  void* so = argc == 2 ? dlopen(argv[1], RTLD_NOW) : 0;
  if (!so) { printf("%s\n", argc == 2 ? dlerror() : "sum_four_test SO"); return 2; }
  void (*take)(Join, Abort, Reduce, Reduce, Gather) = (void (*)(Join, Abort, Reduce, Reduce, Gather))dlsym(so, "coral_sum_take");
  scatter = (Reduce)dlsym(so, "coral_sum_scatter"); gather = (Gather)dlsym(so, "coral_sum_gather");
  join_ = (Join)dlsym(so, "coral_sum_join"); abort_ = (Abort)dlsym(so, "coral_sum_abort"); reduce = (Reduce)dlsym(so, "coral_sum_reduce");
  if (!take || !join_ || !abort_ || !reduce || !scatter || !gather || !dlsym(so, "coral_tuner_live") || !dlsym(so, "ncclTunerPlugin_v4")) { printf("a name is missing\n"); return 2; }
  take(nccl_join, nccl_abort, nccl_reduce, nccl_reduce, nccl_gather);
  if (getenv("SHORT")) { turns = 1; larges = 5; halves = 3; }
  pthread_barrier_init(&bar, 0, W);
  pthread_t t[W];
  if (getenv("CALLS")) {
    if (read_calls(getenv("CALLS"))) return 2;
    for (intptr_t q = 0; q < W; q++) pthread_create(&t[q], 0, server, (void*)q);
    for (int q = 0; q < W; q++) pthread_join(t[q], 0);
    int own = 0;
    for (int k = 0; k < ncalls; k++) own += calls[k].ours;
    printf("a server's calls: %d, %d of them ours, %d wrong, %d hung, %d with a wrong shape\n", ncalls, own, wrong, fake_hung, fake_bad);
    return wrong || refused || fake_hung || fake_bad;
  }
  if (getenv("PARTNER")) {
    int r = -1;
    const char* p = getenv("PARTNER");
    CHECK((sscanf(p, "%d,%d", &partner_rows, &partner_late) == 2) || (sscanf(p, "%d%c,%d", &partner_rows, &partner_kind, &partner_late) == 3 && (partner_kind == 's' || partner_kind == 'g')));
    for (intptr_t q = 0; q < W; q++) pthread_create(&t[q], 0, partner, (void*)q);
    for (int q = 0; q < W; q++) pthread_join(t[q], 0);
    CHECK(fake_hung == (!partner_late ? 3 : partner_late < 75 ? 0 : partner_kind == 'g' || (!partner_kind && partner_rows > 32) ? 4 : 3));
    printf("a partner %s: %d launches ended by themselves, %d wrong\n", partner_late ? "that is late" : "that never comes", fake_hung, wrong);
    return wrong || refused || fake_bad;
  }
  for (intptr_t r = 0; r < W; r++) pthread_create(&t[r], 0, card, (void*)r);
  for (int r = 0; r < W; r++) pthread_join(t[r], 0);
  if (refused) { printf("REFUSED by %d ranks\n", refused); return 3; }
  // A group of two is NCCL's alone.
  Id two = {{5}};
  void* comm;
  int before = by_nccl, r = 0;
  CHECK(!join_(&comm, 2, two, 0) && !reduce(0, 0, ROW, 9, 0, comm, 0) && by_nccl == before + 1);
  if (!wrong) CHECK(aborted == W);
  // The group of four is gone: its first rank's address is now one of a group of two, and NCCL's.
  Id again = {{0}};
  before = by_nccl;
  if (!wrong) CHECK(!join_(&comm, 2, again, 0) && !reduce(0, 0, ROW, 9, 0, comm, 0) && by_nccl == before + 1);
  if (!wrong) {
    for (intptr_t q = 0; q < W; q++) pthread_create(&t[q], 0, second, (void*)q);
    for (int q = 0; q < W; q++) pthread_join(t[q], 0);
    CHECK(opened_cuda == 1);
  }
  printf("sum of four: %d launches, %d by NCCL, %d hung, %d with a wrong shape, %d wrong\n", fake_launches, by_nccl, fake_hung, fake_bad, wrong);
  // Where no copy reaches a card, its waits do not end, and the end says so.
  if (getenv("FAKE_COPY_FAILS")) return wrong || !fake_hung || fake_bad;
  return wrong || fake_hung || fake_bad;
}
