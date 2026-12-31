// coral_tuner_test: the plugin's checks on the CPU, through its exported interface exactly as RCCL calls it (dlopen,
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
static const char* GOOD = "world=2;ar:0:163840:ring:ll;ar:163841:max:ring:simple;ag:0:max:ring:simple;bc:0:max:ring:ll";
static const char* TREE = "world=2;own:1376256;ar:0:344064:tree:ll;ar:344065:max:tree:simple;ag:0:max:ring:simple;bc:0:max:ring:ll";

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
    for (int p = 0; p < NP; p++) t[a][p] = (p == 1) ? -1.0f : 10.0f + a + p;  // LL128 ignored, as on gfx90a
}

// The pair a call of `op` at `bytes` gets under table `text` (world 2, one node): 0 and (algo, proto), or the error.
static int pick(const char* text, int op, size_t bytes, int* algo, int* proto) {
  setenv("CORAL_COLL_BANDS", text, 1);
  void* ctx = NULL;
  int r = T->init(2, 1, NULL, &ctx);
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

static int init_refused(const char* text, size_t ranks, size_t nodes) {
  setenv("CORAL_COLL_BANDS", text, 1);
  void* ctx = NULL;
  int r = T->init(ranks, nodes, NULL, &ctx);
  if (!r) T->destroy(ctx);
  return r != 0 && ctx == NULL;
}

static void* rank(void* arg) {
  (void)arg;
  for (int i = 0; i < 2000; i++) {
    void* ctx = NULL;
    if (T->init(2, 1, NULL, &ctx)) { failures++; return NULL; }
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
    setenv("CORAL_COLL_BANDS", GOOD, 1);
    pthread_t a, b;
    pthread_create(&a, NULL, rank, NULL);
    pthread_create(&b, NULL, rank, NULL);
    pthread_join(a, NULL);
    pthread_join(b, NULL);
    CHECK(live() == 0, "race: every context freed");
    printf("%s: race %d failure(s)\n", argv[0], atomic_load(&failures));
    return failures ? 1 : 0;
  }

  int al = -1, pr = -1;
  // The canonical table: each band's pair, at both all-reduce edges.
  CHECK(!pick(GOOD, AR, 8192, &al, &pr) && al == 1 && pr == 0, "ar 8192: ring/ll");
  CHECK(!pick(GOOD, AR, 163840, &al, &pr) && al == 1 && pr == 0, "ar 163840 (edge): ring/ll");
  CHECK(!pick(GOOD, AR, 163841, &al, &pr) && al == 1 && pr == 2, "ar 163841: ring/simple");
  CHECK(!pick(GOOD, AR, 16777216, &al, &pr) && al == 1 && pr == 2, "ar 16 MiB: ring/simple");
  CHECK(!pick(GOOD, AG, 128256, &al, &pr) && al == 1 && pr == 2, "ag: ring/simple");
  CHECK(!pick(GOOD, BC, 4, &al, &pr) && al == 1 && pr == 0, "bc: ring/ll");
  // The other reviewed table: the tree for the all-reduce alone, at both its edges.
  CHECK(!pick(TREE, AR, 10752, &al, &pr) && al == 0 && pr == 0, "tree table, ar 10752: tree/ll");
  CHECK(!pick(TREE, AR, 344064, &al, &pr) && al == 0 && pr == 0, "tree table, ar 344064 (edge): tree/ll");
  CHECK(!pick(TREE, AR, 344065, &al, &pr) && al == 0 && pr == 2, "tree table, ar 344065: tree/simple");
  CHECK(!pick(TREE, AR, 22020096, &al, &pr) && al == 0 && pr == 2, "tree table, ar 21 MiB: tree/simple");
  CHECK(!pick(TREE, AG, 262208, &al, &pr) && al == 1 && pr == 2, "tree table, ag: ring/simple");
  CHECK(!pick(TREE, BC, 4, &al, &pr) && al == 1 && pr == 0, "tree table, bc: ring/ll");
  // A miss fails the call (no band for the operation), and so does a pair RCCL ignores for the call.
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
      {"ll128", "world=2;ar:0:max:ring:ll128"},
      {"an unknown operation", "world=2;rs:0:max:ring:simple"},
      {"a trailing separator", "world=2;ar:0:max:ring:ll;"},
      {"our own sums of no bytes", "world=2;own:0;ar:0:max:ring:ll"},
      {"our own sums of a word", "world=2;own:all;ar:0:max:ring:ll"},
      {"our own sums alone", "world=2;own:8"},
      {"our own sums twice", "world=2;own:8;own:8;ar:0:max:ring:ll"},
      {"our own sums behind a band", "world=2;ar:0:max:ring:ll;own:8"},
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
