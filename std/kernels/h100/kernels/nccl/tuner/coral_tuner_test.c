// coral_tuner_test: the plugin's checks on the CPU, through its exported interface exactly as NCCL calls it (dlopen,
// `ncclTunerPlugin_v4`, `coral_tuner_live`, `coral_tuner_calls`). Run by `test.sh`, which builds the plugin and this
// driver twice: plain, and with ThreadSanitizer for the concurrent-communicator case. Exit 0 only when every case
// holds; each failing case prints its name.
//
// Usage: coral_tuner_test <plugin.so> [race]
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*InitF)(size_t, size_t, void*, void**);
typedef int (*GetF)(void*, int, size_t, int, float**, int, int, int, int*);
typedef int (*DestroyF)(void*);
typedef struct { const char* name; InitF init; GetF get; DestroyF destroy; } Tuner;
typedef unsigned long (*CountF)(void);

#define NA 7
#define NP 3
enum { AR = 4, AG = 2, BC = 0, RS = 3 };
// The served tables (std/devices/h100/src/collectives.rs, `BANDS` and `BANDS_FOUR`, whose test looks for them here).
static const char* GOOD = "world=2;ar:0:2097152:ring:ll;ar:2097153:6291456:ring:ll128;ar:6291457:max:ring:simple;ag:0:2097152:ring:ll;ag:2097153:25165824:ring:ll128;ag:25165825:max:ring:simple;bc:0:2097152:ring:ll;bc:2097153:33554432:ring:ll128;bc:33554433:max:ring:simple";
static const char* FOUR = "world=4;ar:0:1048575:tree:ll;ar:1048576:max:tree:ll128;ag:0:2097152:ring:ll;ag:2097153:33554432:ring:ll128;ag:33554433:max:ring:simple";

static const Tuner* T;
static CountF live, calls;
// Atomic: both race workers may count a failure at once.
static atomic_int failures;

#define CHECK(cond, what)                                   \
  do {                                                      \
    if (!(cond)) { printf("FAIL %s\n", what); failures++; } \
  } while (0)

static void table(float t[NA][NP]) {
  for (int a = 0; a < NA; a++)
    for (int p = 0; p < NP; p++) t[a][p] = 10.0f + a + p;
}

// What the plugin logged last: NCCL's logger takes the level first.
static int logged_level, logged_calls;
static void logger(int level, unsigned long flags, const char* file, int line, const char* fmt, ...) {
  (void)flags; (void)file; (void)line; (void)fmt;
  logged_level = level;
  logged_calls++;
}

// The pair a call of `op` at `bytes` gets under table `text` (one node of `ranks`): 0 and (algo, proto), or the error.
static int pick_of(size_t ranks, const char* text, int op, size_t bytes, int* algo, int* proto) {
  setenv("CORAL_COLL_BANDS", text, 1);
  void* ctx = NULL;
  int r = T->init(ranks, 1, NULL, &ctx);
  if (r) return 1000 + r;
  float t[NA][NP];
  table(t);
  int nch = -7;
  r = T->get(ctx, op, bytes, 1, (float**)t, NA, NP, 0, &nch);
  int set = 0;
  for (int a = 0; a < NA; a++)
    for (int p = 0; p < NP; p++)
      if (t[a][p] == 0.0f) { *algo = a; *proto = p; set++; }
  T->destroy(ctx);
  if (nch != -7) return 2000;  // the plugin never sets a channel count
  if (r) return r;
  return set == 1 ? 0 : 3000;
}

static int pick(const char* text, int op, size_t bytes, int* algo, int* proto) { return pick_of(2, text, op, bytes, algo, proto); }

static int init_refused(const char* text, size_t ranks, size_t nodes) {
  setenv("CORAL_COLL_BANDS", text, 1);
  void* ctx = NULL;
  int r = T->init(ranks, nodes, NULL, &ctx);
  if (!r) T->destroy(ctx);
  return r != 0 && ctx == NULL;
}

// One communicator after another, each of a group of `*arg` ranks.
static void* rank(void* arg) {
  size_t ranks = *(const size_t*)arg;
  for (int i = 0; i < 2000; i++) {
    void* ctx = NULL;
    if (T->init(ranks, 1, NULL, &ctx)) { failures++; return NULL; }
    float t[NA][NP];
    table(t);
    int nch = 0;
    if (T->get(ctx, AR, (size_t)(i * 97) % 300000, 1, (float**)t, NA, NP, 0, &nch)) failures++;
    T->destroy(ctx);
  }
  return NULL;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s plugin.so [race]\n", argv[0]); return 2; }
  void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
  T = dlsym(lib, "ncclTunerPlugin_v4");
  live = (CountF)dlsym(lib, "coral_tuner_live");
  calls = (CountF)dlsym(lib, "coral_tuner_calls");
  if (!T || !live || !calls) { fprintf(stderr, "missing symbol\n"); return 2; }

  if (argc > 2 && !strcmp(argv[2], "race")) {
    // Two communicators initialized, used and destroyed at once, many times (ThreadSanitizer judges the build).
    // First of two ranks, then of four: the table is the process's.
    const struct { size_t ranks; const char* table; } GROUPS[] = {{2, GOOD}, {4, FOUR}};
    for (size_t i = 0; i < sizeof GROUPS / sizeof GROUPS[0]; i++) {
      setenv("CORAL_COLL_BANDS", GROUPS[i].table, 1);
      pthread_t a, b;
      pthread_create(&a, NULL, rank, (void*)&GROUPS[i].ranks);
      pthread_create(&b, NULL, rank, (void*)&GROUPS[i].ranks);
      pthread_join(a, NULL);
      pthread_join(b, NULL);
    }
    CHECK(live() == 0, "race: every context freed");
    printf("%s: race %d failure(s)\n", argv[0], atomic_load(&failures));
    return failures ? 1 : 0;
  }

  int al = -1, pr = -1;
  // The canonical table: each band's pair, at both all-reduce edges.
  static const struct { int op; size_t bytes; int proto; const char* what; } EDGES[] = {
      {AR, 4096, 0, "ar 4 KiB: ring/ll"},          {AR, 2097152, 0, "ar 2 MiB (edge): ring/ll"},
      {AR, 2097153, 1, "ar 2 MiB + 1: ring/ll128"}, {AR, 6291456, 1, "ar 6 MiB (edge): ring/ll128"},
      {AR, 6291457, 2, "ar 6 MiB + 1: ring/simple"}, {AG, 2097152, 0, "ag 2 MiB (edge): ring/ll"},
      {AG, 2097153, 1, "ag 2 MiB + 1: ring/ll128"}, {AG, 25165824, 1, "ag 24 MiB (edge): ring/ll128"},
      {AG, 25165825, 2, "ag 24 MiB + 1: ring/simple"}, {BC, 4, 0, "bc 4 B: ring/ll"},
      {BC, 2097152, 0, "bc 2 MiB (edge): ring/ll"},
      {BC, 2097153, 1, "bc 2 MiB + 1: ring/ll128"}, {BC, 33554432, 1, "bc 32 MiB (edge): ring/ll128"},
      {BC, 33554433, 2, "bc 32 MiB + 1: ring/simple"},
  };
  for (size_t i = 0; i < sizeof EDGES / sizeof EDGES[0]; i++)
    CHECK(!pick(GOOD, EDGES[i].op, EDGES[i].bytes, &al, &pr) && al == 1 && pr == EDGES[i].proto, EDGES[i].what);
  // Four ranks: sums by the tree (0) at every size, gathers by the ring (1), and no broadcast.
  static const struct { int op; size_t bytes; int algo, proto; const char* what; } OF_FOUR[] = {
      {AR, 8192, 0, 0, "four, ar 8 KiB: tree/ll"},          {AR, 1048575, 0, 0, "four, ar 1 MiB - 1 (edge): tree/ll"},
      {AR, 1048576, 0, 1, "four, ar 1 MiB: tree/ll128"},    {AR, 134217728, 0, 1, "four, ar 128 MiB: tree/ll128"},
      {AG, 96, 1, 0, "four, ag 96 B: ring/ll"},             {AG, 2097152, 1, 0, "four, ag 2 MiB (edge): ring/ll"},
      {AG, 2097153, 1, 1, "four, ag 2 MiB + 1: ring/ll128"}, {AG, 33554432, 1, 1, "four, ag 32 MiB (edge): ring/ll128"},
      {AG, 33554433, 1, 2, "four, ag 32 MiB + 1: ring/simple"},
  };
  for (size_t i = 0; i < sizeof OF_FOUR / sizeof OF_FOUR[0]; i++)
    CHECK(!pick_of(4, FOUR, OF_FOUR[i].op, OF_FOUR[i].bytes, &al, &pr) && al == OF_FOUR[i].algo && pr == OF_FOUR[i].proto, OF_FOUR[i].what);
  CHECK(pick_of(4, FOUR, BC, 4, &al, &pr) == 3, "four, a broadcast has no band: error 3");
  CHECK(init_refused(FOUR, 2, 1) && init_refused(GOOD, 4, 1), "a table of the other size: init refused");
  // A miss fails the call (no band for the operation), and so does a pair NCCL ignores for the call.
  CHECK(pick(GOOD, RS, 4096, &al, &pr) == 3, "miss: reduce-scatter has no band: error 3");
  CHECK(pick("world=2;ar:0:max:tree:simple", AR, 4096, &al, &pr) == 0, "tree/simple runnable");
  {
    setenv("CORAL_COLL_BANDS", GOOD, 1);
    void* ctx = NULL;
    CHECK(T->init(2, 1, NULL, &ctx) == 0, "init");
    float t[NA][NP];
    table(t);
    t[1][0] = -1.0f;  // ring/LL ignored for this call
    float before = t[1][2];
    int nch = 0;
    CHECK(T->get(ctx, AR, 8192, 1, (float**)t, NA, NP, 0, &nch) == 3, "ignored pair: error 3");
    CHECK(t[1][2] == before, "ignored pair: the cost table is left as it was");
    CHECK(T->get(ctx, AR, 8192, 1, (float**)t, NA + 1, NP, 0, &nch) == 3, "abi: 8 algorithms refused");
    CHECK(T->get(ctx, AR, 8192, 1, (float**)t, NA, NP + 1, 0, &nch) == 3, "abi: 4 protocols refused");
    T->destroy(ctx);
  }
  // Every malformed table refuses the communicator at init.
  const char* bad[][2] = {
      {"no world", "ar:0:max:ring:ll"},
      {"world other than the ranks", "world=4;ar:0:max:ring:ll"},
      {"world out of range", "world=99999999999999999999999;ar:0:max:ring:ll"},
      {"overflowing bound", "world=2;ar:0:18446744073709551616:ring:ll;ar:163841:max:ring:simple"},
      {"trailing input in a number", "world=2;ar:0:163840x:ring:ll;ar:163841:max:ring:simple"},
      {"trailing input in a word", "world=2;ar:0:max:ring:llx"},
      {"a channel field", "world=2;ar:0:max:ring:ll:0"},
      {"a channel override", "world=2;ar:0:max:ring:ll:2"},
      {"a gap", "world=2;ar:0:8192:ring:ll;ar:16385:max:ring:simple"},
      {"an overlap", "world=2;ar:0:16384:ring:ll;ar:8192:max:ring:simple"},
      {"not from zero", "world=2;ar:1:max:ring:ll"},
      {"no unbounded end", "world=2;ar:0:8192:ring:ll"},
      {"an operation repeated", "world=2;ar:0:max:ring:ll;ar:0:max:ring:simple"},
      {"an operation unfinished before another", "world=2;ar:0:8192:ring:ll;ag:0:max:ring:simple"},
      {"a protocol NCCL does not have", "world=2;ar:0:max:ring:ll12"},
      {"an unknown operation", "world=2;rs:0:max:ring:simple"},
      {"a trailing separator", "world=2;ar:0:max:ring:ll;"},
      {"a negative bound", "world=2;ar:-1:max:ring:ll"},
      {"empty", ""},
  };
  for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) CHECK(init_refused(bad[i][1], 2, 1), bad[i][0]);
  unsetenv("CORAL_COLL_BANDS");
  {
    void* ctx = (void*)1;
    CHECK(T->init(2, 1, NULL, &ctx) != 0 && ctx == NULL, "no table: init refused");
  }
  CHECK(init_refused(GOOD, 2, 2), "two nodes: init refused");
  {
    // A refusal is logged at NCCL's WARN level.
    void* ctx = NULL;
    CHECK(T->init(2, 2, (void*)logger, &ctx) != 0 && logged_calls == 1 && logged_level == 2, "a refusal logs at level 2");
  }
  // The counters: live contexts and chosen calls.
  setenv("CORAL_COLL_BANDS", GOOD, 1);
  unsigned long l0 = live(), c0 = calls();
  void *x = NULL, *y = NULL;
  T->init(2, 1, NULL, &x);
  T->init(2, 1, NULL, &y);
  CHECK(live() == l0 + 2, "live counts both communicators");
  float t[NA][NP];
  table(t);
  int nch = 0;
  T->get(x, AR, 4096, 1, (float**)t, NA, NP, 0, &nch);
  CHECK(calls() == c0 + 1, "calls counts a chosen call");
  T->destroy(x);
  T->destroy(y);
  CHECK(live() == l0, "destroy releases the contexts");
  printf("%s: %d failure(s)\n", argv[0], atomic_load(&failures));
  return failures ? 1 : 0;
}
