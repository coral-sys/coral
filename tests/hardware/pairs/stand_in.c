/* A stand-in for libcuda.so.1 and libcublasLt.so, for a rehearsal of pairs.py without a card. Memory is the host's. The helper's kernels do what they say, over the first and last bytes of a range alone, and a copy of over 8 MiB is of its ends. Every other launch reads
 * the bytes that pairs.py says it reads (st_touches) and writes numbers made from them. Nodes of a graph that no path orders all read before any of them writes, so a wait that is left out is seen.
 * A range that is not whole in one allocation is refused, as an H100's driver refused such a copy, and so is a range of no bytes. This is checked for every copy and memset (refused with 1), for a helper's launch (719) and for what a launch is said
 * to touch (1). No two
 * allocations lie beside each other, as they do on the pretend card that the steps were recorded on.
 * A capture follows cuda.h: a stream comes in by an event of the capture, and a line that is not joined before the end is refused with 904.
 * Build: gcc -O2 -shared -fPIC -o stand_in.so stand_in.c */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
typedef uint64_t u64;
typedef uint32_t u32;
#define EDGE 4096u
#define NODES 64
#define STREAMS 64

static u64 mix(u64 x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
static u64 word(u64 r) {
  return (r & 0x006f006f006f006full) | (r & 0x8000800080008000ull) | 0x3d003d003d003d00ull | (((r >> 9) & 0x0001000100010001ull) << 9);
}

static struct { u64 at, n; } held[4096]; static int nheld;
static int inside(const char* who, u64 p, u64 n) {
  for (int i = 0; n && i < nheld; i++) if (held[i].at <= p && p + n <= held[i].at + held[i].n) return 1;
  fprintf(stderr, "stand-in: %s: %llu bytes at %#llx are not whole in one allocation\n", who, (unsigned long long)n, (unsigned long long)p);
  return 0;
}

/* What the launch with this key reads and writes. */
typedef struct { u64 key; int n; const u64* t; } Touch;  /* t: address, bytes, write, .. */
static Touch* touches; static int ntouch, captouch;
/* Where the bytes begin that some launch looks at or changes: the first and the last EDGE of each range, each place once, in order. A range may end inside a longer one, so a copy of the longer one takes them too. */
static u64* edges; static int nedge, capedge;
static int edge_from(u64 at) { int lo = 0, hi = nedge; while (lo < hi) { int m = (lo + hi) / 2; if (edges[m] < at) lo = m + 1; else hi = m; } return lo; }
static void edge(u64 at) {
  int i = edge_from(at);
  if (i < nedge && edges[i] == at) return;
  if (nedge == capedge) edges = realloc(edges, (capedge = capedge * 2 + 1024) * sizeof *edges);
  memmove(edges + i + 1, edges + i, (nedge++ - i) * sizeof *edges); edges[i] = at;
}
static void copy_edges(u64 d, u64 s, u64 n, u64 of) {  /* `of`: the side of the copy, `s` or `d`, whose noted ranges are copied */
  for (int i = edge_from(of > EDGE ? of - EDGE + 1 : 0); i < nedge && edges[i] < of + n; i++) {
    u64 lo = edges[i] < of ? 0 : edges[i] - of, hi = edges[i] + EDGE - of; if (hi > n) hi = n;
    memcpy((void*)(d + lo), (void*)(s + lo), hi - lo);
  }
}
int st_touches(u64 key, int n, const u64* t) {
  for (int i = 0; i < n; i++) if (!inside("a launch's touch", t[3 * i], t[3 * i + 1])) return 1;
  if (ntouch == captouch) touches = realloc(touches, (captouch = captouch * 2 + 1024) * sizeof *touches);
  touches[ntouch++] = (Touch){key, n, t};
  for (int i = 0; i < n; i++) if (t[3 * i + 1]) { edge(t[3 * i]); if (t[3 * i + 1] > EDGE) { edge(t[3 * i] + t[3 * i + 1] - EDGE); } }
  return 0;
}
static const Touch* find(u64 key) { for (int i = ntouch - 1; i >= 0; i--) if (touches[i].key == key) return &touches[i]; return 0; }

/* A launch, eager or a node. */
typedef struct { char name[24]; u64 key; u64 a[5]; u64 pred; } Node;
static u64 reads(const Node* n) {
  const Touch* t = find(n->key); u64 h = 1;
  if (t) for (int i = 0; i < t->n; i++) if (!t->t[3 * i + 2]) {
    const unsigned char* p = (const void*)t->t[3 * i]; u64 len = t->t[3 * i + 1], e = len < EDGE ? len : EDGE;
    for (u64 k = 0; k + 8 <= e; k += 8) { u64 w; memcpy(&w, p + k, 8); h = mix(h ^ w); memcpy(&w, p + len - e + k, 8); h = mix(h ^ w); }
    if (len < 8) { u64 w = 0; memcpy(&w, p, len); h = mix(h ^ w); }
  }
  return h;
}
static void writes(const Node* n, u64 h) {
  const Touch* t = find(n->key);
  if (t) for (int i = 0; i < t->n; i++) if (t->t[3 * i + 2]) {
    unsigned char* p = (void*)t->t[3 * i]; u64 len = t->t[3 * i + 1], e = len < EDGE ? len : EDGE;
    for (u64 k = 0; k + 8 <= e; k += 8) { u64 w = word(mix(h ^ (k + 7 * i))); memcpy(p + k, &w, 8); if (len > 2 * e) { memcpy(p + (len - e) / 8 * 8 + k, &w, 8); } }
    if (len < 8) { u64 w = word(mix(h ^ (7 * i))); memcpy(p, &w, len); }
  }
}
static void out_add(u64* out, u64 x) { out[0] += x; }
static void helper(const Node* n) {
  const u64* a = n->a;
  if (!strcmp(n->name, "h_fill")) {
    const u32* keep = (const void*)a[3]; u64* p = (void*)a[0];
    for (u64 page = 0; page < (a[1] + 511) / 512; page++) {
      if (page > 8 && page % 1024 && page + 8 < (a[1] + 511) / 512) continue;
      if (keep && keep[page >> 5] >> (page & 31) & 1) continue;
      for (u64 i = page * 512; i < (page + 1) * 512 && i < a[1]; i++) p[i] = word(mix(a[2] ^ mix(i)));
    }
  } else if (!strcmp(n->name, "h_table")) {
    int64_t* p = (void*)a[0];
    for (u64 i = 0; i < a[1]; i++) { u64 x = mix(a[2] ^ mix(i)); for (u64 k = 0; k < a[3]; k++) p[i * a[3] + k] = (x + k * (2 * ((x >> 32) % 16) + 1)) % a[4]; }
  } else if (!strcmp(n->name, "h_codes")) {
    u64* p = (void*)a[0];
    /* The first expert whole, which pairs.py reads back, and the ends of the rest. */
    for (u64 i = 0; i < a[1]; i++) {
      if (i == a[1] / 64) i = a[1] - EDGE / 8;
      u64 cell = i / 32 % 512, plane = i / (32 * 512) % (a[3] / 64);
      p[i] = cell % (a[3] / 128) == plane / 2 ? mix(a[2] ^ mix(i)) : 0;
    }
  } else if (!strcmp(n->name, "h_scales")) {
    unsigned char* p = (void*)a[0];
    for (u64 i = 0; i < a[1]; i++) { if (i == EDGE) i = a[1] - EDGE; p[i] = mix(a[2] ^ mix(i)) % 12 + 1; }
  } else if (!strcmp(n->name, "h_diff")) {
    const unsigned char *x = (const void*)a[0], *y = (const void*)a[1]; u64* out = (void*)a[3]; u64 len = a[2];
    for (u64 k = 0; k < len; k++) { if (k == EDGE && len > 2 * EDGE + 8) k = len - EDGE - 8; if (x[k] != y[k]) { out[0]++; if (k < out[1]) out[1] = k; } }
  } else if (!strcmp(n->name, "h_top")) {
    const int32_t* p = (const void*)a[0]; const u32* q = (const void*)a[2];
    for (u64 k = 0; k < a[1] * 512; k++) out_add((u64*)a[4], mix(p[k] >= 0 && (u64)p[k] < a[3] ? mix(k / 512) ^ q[k / 512 * a[3] + p[k]] : ~(mix(k / 512) ^ (u32)p[k])));
  } else if (!strcmp(n->name, "h_bag")) {
    const u32* p = (const void*)a[0]; u64* out = (void*)a[2];
    for (u64 k = 0; k < a[1]; k++) { if (k == EDGE / 4 && a[1] > EDGE) k = a[1] - EDGE / 4; out[0] += mix(p[k]); }
  }
}
static void run(Node* n) { if (n->name[0]) helper(n); else writes(n, reads(n)); }

typedef struct { int live, n; Node node[NODES]; } Graph;
typedef struct { int graph; u64 deps; } Stream;   /* graph: the capture's number, 0 for none */
typedef struct { int graph; u64 deps; } Event;
static Graph* graphs; static int ngraph = 1, capgraph;
static Stream streams[STREAMS]; static int nstream = 1;
static Event* events; static int nevent = 1, capevent;

static Stream* st(u64 s) { return &streams[s < STREAMS ? s : 0]; }
static int put(u64 s, const Node* n) {
  Stream* x = st(s);
  if (!x->graph) { Node m = *n; run(&m); return 0; }
  Graph* g = &graphs[x->graph];
  if (!g->live) return 901;
  if (g->n >= NODES) return 1;
  g->node[g->n] = *n; g->node[g->n].pred = x->deps; x->deps = 1ull << g->n++;
  return 0;
}
static u64 before(const Graph* g, u64 deps) { for (int i = g->n - 1; i >= 0; i--) if (deps >> i & 1) deps |= g->node[i].pred; return deps; }

int cuInit(u32 f) { (void)f; return 0; }
int cuDriverGetVersion(int* v) { *v = 13010; return 0; }
int cuDeviceGet(int* d, int i) { *d = i; return 0; }
int cuDeviceGetName(char* s, int n, int d) { (void)d; snprintf(s, n, "a stand-in, no card"); return 0; }
int cuDevicePrimaryCtxRetain(u64* c, int d) { *c = 1 + d; return 0; }
int cuCtxSetCurrent(u64 c) { (void)c; return 0; }
int cuCtxSynchronize(void) { return 0; }
int cuMemGetInfo_v2(size_t* f, size_t* t) { *t = 85ull << 30; *f = *t - (100 << 20); return 0; }
int cuMemAlloc_v2(u64* p, size_t n) {
  if (!n || nheld == 4096) return n ? 2 : 1;
  /* 2 MiB that nobody may touch behind each. */
  size_t whole = (n + 4095) / 4096 * 4096;
  void* m = mmap(0, whole + (2 << 20), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (m == MAP_FAILED || mprotect(m, whole, PROT_READ | PROT_WRITE)) return 2;
  held[nheld].at = (u64)m; held[nheld++].n = n;
  *p = (u64)m; return 0;
}
int cuMemcpyHtoD_v2(u64 d, const void* s, size_t n) { if (!inside("cuMemcpyHtoD", d, n)) return 1; memcpy((void*)d, s, n); return 0; }
int cuMemcpyDtoH_v2(void* d, u64 s, size_t n) { if (!inside("cuMemcpyDtoH", s, n)) return 1; memcpy(d, (void*)s, n); return 0; }
int cuMemcpyDtoDAsync_v2(u64 d, u64 s, size_t n, u64 q) {
  if (st(q)->graph || !inside("cuMemcpyDtoDAsync, to", d, n) || !inside("cuMemcpyDtoDAsync, from", s, n)) return 1;
  if (n <= 8 << 20) memcpy((void*)d, (void*)s, n);
  else { memcpy((void*)d, (void*)s, 2 * EDGE); memcpy((void*)(d + n - 2 * EDGE), (void*)(s + n - 2 * EDGE), 2 * EDGE); copy_edges(d, s, n, s); copy_edges(d, s, n, d); }
  return 0;
}
int cuMemsetD8Async(u64 d, unsigned char v, size_t n, u64 q) { (void)q; if (!inside("cuMemsetD8Async", d, n)) return 1; if (n > 1 << 20) { memset((void*)d, v, 1 << 19); memset((void*)(d + n - (1 << 19)), v, 1 << 19); } else memset((void*)d, v, n); return 0; }
int cuTensorMapEncodeTiled(unsigned char* map, u32 dtype, u32 rank, u64 addr, const u64* dims, const u64* strides, const u32* box, const u32* steps, u32 il, u32 sw, u32 l2, u32 oob) {
  (void)dtype; (void)strides; (void)box; (void)steps; (void)il; (void)sw; (void)l2; (void)oob; (void)dims;
  if (rank < 1 || rank > 5 || ((u64)map & 63)) return 1;
  memset(map, 0, 128); memcpy(map, &addr, 8); return 0;
}
int cuModuleLoadData(u64* m, const void* img) { static u64 n = 1; if (memcmp(img, "\177ELF", 4)) return 200; *m = n++; return 0; }
static char names[4096][24]; static int nname = 1;
int cuModuleGetFunction(u64* f, u64 m, const char* s) { (void)m; if (nname >= 4096) return 2; if (!strncmp(s, "h_", 2)) snprintf(names[nname], 24, "%s", s); *f = nname++; return 0; }
int cuFuncSetAttribute(u64 f, int a, int v) { (void)f; (void)a; (void)v; return 0; }
int cuLaunchKernel(u64 f, u32 gx, u32 gy, u32 gz, u32 bx, u32 by, u32 bz, u32 sh, u64 s, void** p, void** e) {
  (void)sh; (void)e;
  if (!gx || !gy || !gz || !bx || !by || !bz || f >= (u64)nname) return 1;
  Node n = {.key = (u64)p}; memcpy(n.name, names[f], 24);
  int k = !strcmp(n.name, "h_fill") || !strcmp(n.name, "h_diff") || !strcmp(n.name, "h_codes") ? 4 : !strcmp(n.name, "h_bag") || !strcmp(n.name, "h_scales") ? 3 : !strcmp(n.name, "h_table") || !strcmp(n.name, "h_top") ? 5 : 0;
  for (int i = 0; i < k; i++) memcpy(&n.a[i], p[i], 8);
  if (!strcmp(n.name, "h_fill") && n.a[1] && !inside("h_fill", n.a[0], n.a[1] * 8)) return 719;
  if (!strcmp(n.name, "h_top") && (!inside("h_top", n.a[0], n.a[1] * 2048) || !inside("h_top", n.a[2], n.a[1] * n.a[3] * 4))) return 719;
  if (!strcmp(n.name, "h_codes") && !inside("h_codes", n.a[0], n.a[1] * 8)) return 719;
  if (!strcmp(n.name, "h_scales") && !inside("h_scales", n.a[0], n.a[1])) return 719;
  if (!strcmp(n.name, "h_table") && !inside("h_table", n.a[0], n.a[1] * n.a[3] * 8)) return 719;
  if (!strcmp(n.name, "h_bag") && n.a[1] && (!inside("h_bag", n.a[0], n.a[1] * 4) || n.a[0] % 4)) return 719;
  if (!strcmp(n.name, "h_diff") && n.a[2] && (!inside("h_diff", n.a[0], n.a[2]) || !inside("h_diff", n.a[1], n.a[2]))) return 719;
  return put(s, &n);
}
struct config { u32 g[3], b[3], sh; u64 s; void* at; u32 n; };
int cuLaunchKernelEx(const struct config* c, u64 f, void** p, void** e) { return cuLaunchKernel(f, c->g[0], c->g[1], c->g[2], c->b[0], c->b[1], c->b[2], c->sh, c->s, p, e); }
int cuStreamCreate(u64* s, u32 f) { (void)f; if (nstream >= STREAMS) return 2; *s = nstream++; return 0; }
int cuStreamSynchronize(u64 s) { (void)s; return 0; }
int cuStreamBeginCapture_v2(u64 s, int mode) {
  (void)mode; if (st(s)->graph) return 900;
  if (ngraph == capgraph || !graphs) graphs = realloc(graphs, (capgraph = capgraph * 2 + 256) * sizeof *graphs);
  graphs[ngraph] = (Graph){.live = 1}; *st(s) = (Stream){ngraph++, 0}; return 0;
}
int cuStreamEndCapture(u64 s, u64* out) {
  int g = st(s)->graph; if (!g) return 903;
  u64 mine = before(&graphs[g], st(s)->deps); int r = 0;
  for (int i = 0; i < STREAMS; i++) if (streams[i].graph == g) { if (streams[i].deps & ~mine) r = 904; }
  /* cuda.h does not say that a line which was not joined leaves the capture: here it stays in the dead one, and nothing can be launched on it. */
  graphs[g].live = !r;
  for (int i = 0; i < STREAMS; i++) if (streams[i].graph == g && (!r || i == (int)s)) streams[i] = (Stream){0, 0};
  *out = r ? 0 : g; return r;
}
int cuEventCreate(u64* e, u32 f) { (void)f; if (nevent >= capevent) events = realloc(events, (capevent = capevent * 2 + 256) * sizeof *events); events[nevent] = (Event){0, 0}; *e = nevent++; return 0; }
int cuEventRecord(u64 e, u64 s) { events[e] = (Event){st(s)->graph, st(s)->deps}; return 0; }
int cuEventElapsedTime_v2(float* ms, u64 a, u64 b) { (void)a; (void)b; *ms = 1; return 0; }
int cuStreamWaitEvent(u64 s, u64 e, u32 f) {
  (void)f; Event x = events[e]; if (!x.graph) return 0;
  if (!st(s)->graph) *st(s) = (Stream){x.graph, 0};
  if (st(s)->graph != x.graph) return 902;
  st(s)->deps |= x.deps; return 0;
}
int cuGraphInstantiateWithFlags(u64* x, u64 g, u64 f) { (void)f; if (!g) return 1; *x = g; return 0; }
int cuGraphDestroy(u64 g) { (void)g; return 0; }
int cuGraphExecDestroy(u64 g) { (void)g; return 0; }
int cuGraphGetNodes(u64 g, u64* out, size_t* n) { for (int i = 0; out && i < graphs[g].n && i < (int)*n; i++) out[i] = i; *n = graphs[g].n; return 0; }
int cuGraphGetEdges_v2(u64 g, u64* from, u64* to, void* data, size_t* n) {
  size_t k = 0; const Graph* q = &graphs[g]; (void)data;
  for (int i = 0; i < q->n; i++) for (int j = 0; j < i; j++) if (q->node[i].pred >> j & 1) { if (from && k < *n) { from[k] = j; to[k] = i; } k++; }
  *n = k; return 0;
}
int cuGraphLaunch(u64 x, u64 s) {
  (void)s; Graph* g = &graphs[x]; u64 done = 0, all = g->n == 64 ? ~0ull : (1ull << g->n) - 1;
  while (done != all) {
    u64 now = 0, h[NODES];
    for (int i = 0; i < g->n; i++) if (!(done >> i & 1) && !(g->node[i].pred & ~done)) { now |= 1ull << i; if (!g->node[i].name[0]) h[i] = reads(&g->node[i]); }
    for (int i = 0; i < g->n; i++) if (now >> i & 1) { if (g->node[i].name[0]) helper(&g->node[i]); else writes(&g->node[i], h[i]); }
    done |= now;
  }
  return 0;
}

/* cuBLASLt. A product's launch is a node, known to st_touches by the address of its alpha, which pairs.py makes for each product. */
int cublasLtCreate(u64* h) { *h = 1; return 0; }
int cublasLtMatmulDescCreate(u64* d, int a, int b) { (void)a; (void)b; *d = 1; return 0; }
int cublasLtMatmulDescSetAttribute(u64 d, int a, const void* v, size_t n) { (void)d; (void)a; (void)v; (void)n; return 0; }
int cublasLtMatrixLayoutCreate(u64* l, int t, u64 r, u64 c, int64_t ld) { (void)t; (void)r; (void)c; (void)ld; *l = 1; return 0; }
int cublasLtMatmul(u64 h, u64 d, const void* al, u64 A, u64 la, u64 B, u64 lb, const void* be, u64 C, u64 lc, u64 D, u64 ld, const void* algo, u64 w, size_t wn, u64 s) {
  (void)h; (void)d; (void)D; (void)A; (void)la; (void)B; (void)lb; (void)be; (void)C; (void)lc; (void)ld; (void)algo; (void)w; (void)wn;
  /* Keyed by alpha, not by D: two products may write to one place, one after the other. */
  Node n = {.key = (u64)al}; return put(s, &n);
}
