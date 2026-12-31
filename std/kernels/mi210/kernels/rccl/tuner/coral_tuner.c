// coral_tuner: the RCCL tuner plugin (ncclTuner_v4) that forces, per collective call, the algorithm and protocol the
// deployment's band table names for the call's (operation, bytes). It never sets a channel count. Trusted (row
// std/drivers/hip, premise rccl-tuner): RCCL loads it from a sealed memory file at the
// digest that driver pins (`RcclTuner`).
//
// Table (`CORAL_COLL_BANDS`, read once per communicator, at its init): `world=<ranks>` then, joined by ';', one entry
// `op:lo:hi:algo:proto` per band. op: ar | ag | bc ; lo, hi: decimal bytes as RCCL counts them (the largest of the
// call's send and receive bytes: an all-gather's total), inclusive, hi `max` = no bound ; algo: ring | tree ; proto:
// ll | simple. Each operation's bands start at 0, follow each other with no gap or overlap and end at `max`.
// Right behind the world may stand `own:<bytes>`: captured sums of up to so many bytes are made by our own file and never reach RCCL (sum_two/sum_two.c, which asks `coral_own_bytes`); the bands hold for all others.
//
// Fail closed, never a fallback to RCCL's own pick:
// - init refuses (so the communicator does not form) an unreadable table, a world other than the communicator's ranks,
//   more than one node, or no memory;
// - a call no band covers, a band naming a pair RCCL cannot run for the call, or a cost table of other dimensions than
//   RCCL 2.27's 7 x 3 returns an error from getCollInfo, which RCCL returns from the collective.
// State: each communicator's parsed table is its own (`Ctx`, made at init, freed at destroy, never written after init),
// so concurrent communicators share nothing but `live`, an atomic count of contexts, which `coral_tuner_live` reports
// (the host's proof that RCCL initialized the plugin for each communicator), and `calls`, the calls it chose a pair
// for (`coral_tuner_calls`).
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef enum { ncclSuccess = 0, ncclInternalError = 3, ncclInvalidArgument = 4 } ncclResult_t;
typedef enum { ncclFuncBroadcast = 0, ncclFuncReduce = 1, ncclFuncAllGather = 2, ncclFuncReduceScatter = 3,
               ncclFuncAllReduce = 4 } ncclFunc_t;
typedef void (*ncclDebugLogger_t)(int level, unsigned long flags, const char* file, int line, const char* fmt, ...);
// RCCL 2.27's cost table: NCCL_NUM_ALGORITHMS x NCCL_NUM_PROTOCOLS, protocols LL, LL128, Simple.
// Refusals log at RCCL 2.27's WARN level (3: its enum puts ERROR at 1 and VERSION at 2, unlike NCCL's) under INIT and
// TUNING, so the default `NCCL_DEBUG=WARN` (subsystems INIT, BOOTSTRAP, ENV) shows them.
#define LOG_WARN 3
#define LOG_FLAGS 0x41
#define NUM_ALGO 7
#define NUM_PROTO 3
#define ALGO_TREE 0
#define ALGO_RING 1
#define PROTO_LL 0
#define PROTO_SIMPLE 2
#define IGNORE (-1.0f)

typedef struct {
  const char* name;
  ncclResult_t (*init)(size_t nRanks, size_t nNodes, ncclDebugLogger_t log, void** context);
  ncclResult_t (*getCollInfo)(void* context, ncclFunc_t coll, size_t nBytes, int numPipeOps, float** table,
                              int numAlgo, int numProto, int regBuff, int* nChannels);
  ncclResult_t (*destroy)(void* context);
} ncclTuner_v4_t;

#define MAX_BANDS 12
#define TABLE_MAX 1024
typedef struct { int op; size_t lo, hi; int algo, proto; } Band;
typedef struct { int nbands; long own; Band bands[MAX_BANDS]; ncclDebugLogger_t log; } Ctx;

static atomic_ulong live;
static atomic_ulong calls;

static int op_of(const char* s, size_t n) {
  if (n == 2 && !memcmp(s, "ar", 2)) return ncclFuncAllReduce;
  if (n == 2 && !memcmp(s, "ag", 2)) return ncclFuncAllGather;
  if (n == 2 && !memcmp(s, "bc", 2)) return ncclFuncBroadcast;
  return -1;
}
static int algo_of(const char* s, size_t n) {
  if (n == 4 && !memcmp(s, "ring", 4)) return ALGO_RING;
  if (n == 4 && !memcmp(s, "tree", 4)) return ALGO_TREE;
  return -1;
}
static int proto_of(const char* s, size_t n) {
  if (n == 2 && !memcmp(s, "ll", 2)) return PROTO_LL;
  if (n == 6 && !memcmp(s, "simple", 6)) return PROTO_SIMPLE;
  return -1;
}

// A decimal count of `n` characters, digits only, no overflow; `max` (when allowed) is SIZE_MAX.
static int count_of(const char* s, size_t n, int allow_max, size_t* out) {
  if (allow_max && n == 3 && !memcmp(s, "max", 3)) { *out = SIZE_MAX; return 0; }
  if (n == 0 || n > 20) return -1;
  size_t v = 0;
  for (size_t i = 0; i < n; i++) {
    if (s[i] < '0' || s[i] > '9') return -1;
    size_t d = (size_t)(s[i] - '0');
    if (v > (SIZE_MAX - d) / 10) return -1;
    v = v * 10 + d;
  }
  *out = v;
  return 0;
}

// The `k`-th ':'-separated field of entry [s, s+n): its start and length; -1 when there is no such field.
static int field(const char* s, size_t n, int k, const char** f, size_t* fn) {
  size_t at = 0;
  for (int i = 0; i < k; i++) {
    const char* c = memchr(s + at, ':', n - at);
    if (!c) return -1;
    at = (size_t)(c - s) + 1;
  }
  const char* e = memchr(s + at, ':', n - at);
  *f = s + at;
  *fn = (e ? (size_t)(e - s) : n) - at;
  return 0;
}

// The bytes of an entry `own:<bytes>` at `p`, before `end`, with where the next entry begins in `next`: 0 where another entry stands there, and -1 for a number that is none or 0, or nothing behind it.
static long own_of(const char* p, const char* end, const char** next) {
  *next = p;
  if (end - p < 4 || memcmp(p, "own:", 4)) return 0;
  const char* semi = memchr(p, ';', (size_t)(end - p));
  size_t bytes;
  if (!semi || count_of(p + 4, (size_t)(semi - p - 4), 0, &bytes) || bytes == 0 || bytes > INT32_MAX) return -1;
  *next = semi + 1;
  return (long)bytes;
}

// Parse `text` into `c` for a communicator of `ranks` ranks: 0, or -1 for any defect.
static int parse(const char* text, size_t ranks, Ctx* c) {
  if (!text) return -1;
  size_t len = strnlen(text, TABLE_MAX + 1);
  if (len == 0 || len > TABLE_MAX) return -1;
  const char* p = text;
  const char* end = text + len;
  // world=<ranks>
  const char* semi = memchr(p, ';', (size_t)(end - p));
  if (!semi || (size_t)(semi - p) < 7 || memcmp(p, "world=", 6)) return -1;
  size_t world;
  if (count_of(p + 6, (size_t)(semi - p - 6), 0, &world) || world != ranks) return -1;
  p = semi + 1;
  c->own = own_of(p, end, &p);
  if (c->own < 0) return -1;
  c->nbands = 0;
  int seen[5] = {0};
  int open_op = -1;  // the operation whose bands are being read (each must end at max before another starts)
  while (p < end) {
    semi = memchr(p, ';', (size_t)(end - p));
    size_t n = (size_t)((semi ? semi : end) - p);
    const char* f[5];
    size_t fn[5];
    for (int k = 0; k < 5; k++)
      if (field(p, n, k, &f[k], &fn[k])) return -1;
    if (f[4] + fn[4] != p + n) return -1;  // a sixth field (a channel count included)
    Band b;
    b.op = op_of(f[0], fn[0]);
    b.algo = algo_of(f[3], fn[3]);
    b.proto = proto_of(f[4], fn[4]);
    if (b.op < 0 || b.algo < 0 || b.proto < 0) return -1;
    if (count_of(f[1], fn[1], 0, &b.lo) || count_of(f[2], fn[2], 1, &b.hi) || b.lo > b.hi) return -1;
    if (b.op != open_op) {
      if (open_op >= 0 || seen[b.op] || b.lo != 0) return -1;  // the previous op unfinished, a repeat, or not from 0
      seen[b.op] = 1;
      open_op = b.op;
    } else {
      const Band* prev = &c->bands[c->nbands - 1];
      if (prev->hi == SIZE_MAX || b.lo != prev->hi + 1) return -1;  // a gap or an overlap
    }
    if (c->nbands == MAX_BANDS) return -1;
    c->bands[c->nbands++] = b;
    if (b.hi == SIZE_MAX) open_op = -1;
    if (!semi) break;
    p = semi + 1;
    if (p == end) return -1;  // a trailing ';'
  }
  return (c->nbands > 0 && open_op < 0) ? 0 : -1;
}

static ncclResult_t init(size_t nRanks, size_t nNodes, ncclDebugLogger_t log, void** context) {
  *context = NULL;
  if (nNodes != 1) {
    if (log) log(LOG_WARN, LOG_FLAGS, "coral_tuner.c", __LINE__, "coral_tuner: %zu nodes: one node only", nNodes);
    return ncclInvalidArgument;
  }
  Ctx* c = malloc(sizeof *c);
  if (!c) return ncclInternalError;
  if (parse(getenv("CORAL_COLL_BANDS"), nRanks, c)) {
    free(c);
    if (log) log(LOG_WARN, LOG_FLAGS, "coral_tuner.c", __LINE__, "coral_tuner: CORAL_COLL_BANDS refused for %zu ranks", nRanks);
    return ncclInvalidArgument;
  }
  c->log = log;
  *context = c;
  atomic_fetch_add(&live, 1);
  return ncclSuccess;
}

static ncclResult_t get(void* context, ncclFunc_t coll, size_t nBytes, int numPipeOps, float** collCostTable,
                        int numAlgo, int numProto, int regBuff, int* nChannels) {
  (void)numPipeOps; (void)regBuff; (void)nChannels;
  const Ctx* c = context;
  if (!c || numAlgo != NUM_ALGO || numProto != NUM_PROTO) return ncclInternalError;
  float (*t)[NUM_PROTO] = (float (*)[NUM_PROTO])collCostTable;
  const Band* hit = NULL;
  for (int i = 0; i < c->nbands && !hit; i++)
    if (c->bands[i].op == (int)coll && nBytes >= c->bands[i].lo && nBytes <= c->bands[i].hi) hit = &c->bands[i];
  if (!hit || t[hit->algo][hit->proto] == IGNORE) {
    if (c->log) c->log(LOG_WARN, LOG_FLAGS, "coral_tuner.c", __LINE__, "coral_tuner: coll %d %zu bytes: no runnable band", (int)coll, nBytes);
    return ncclInternalError;
  }
  for (int a = 0; a < NUM_ALGO; a++)
    for (int p = 0; p < NUM_PROTO; p++) t[a][p] = IGNORE;
  t[hit->algo][hit->proto] = 0.0f;
  atomic_fetch_add(&calls, 1);
  return ncclSuccess;
}

static ncclResult_t destroy(void* context) {
  if (context) {
    free(context);
    atomic_fetch_sub(&live, 1);
  }
  return ncclSuccess;
}

// The bytes behind `own:` in the table of a group of `ranks`, for sum_two.c: 0 for a table without the word, -1 for one that is refused.
long coral_own_bytes(size_t ranks) {
  Ctx c;
  return parse(getenv("CORAL_COLL_BANDS"), ranks, &c) ? -1 : c.own;
}

// The number of communicators the plugin is initialized for and not yet destroyed.
__attribute__((visibility("default"))) unsigned long coral_tuner_live(void) { return atomic_load(&live); }

// The number of calls the plugin has chosen a pair for (the witness's evidence of the per-call path).
__attribute__((visibility("default"))) unsigned long coral_tuner_calls(void) { return atomic_load(&calls); }

__attribute__((visibility("default"))) const ncclTuner_v4_t ncclTunerPlugin_v4 = {
  .name = "coral", .init = init, .getCollInfo = get, .destroy = destroy };
