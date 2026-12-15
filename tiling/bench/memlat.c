/* Pointer-chase memory-latency microbenchmarks (Apple M4 Pro P-core).
 *   --mode size   latency vs working-set size (one node per 128 B line, random cyclic permutation)
 *   --mode assoc  K nodes at stride S (random cyclic order over the K nodes); sweep S and K
 *   --mode tlb    one node per page: "paged" (P pages, 16 KB apart) vs "packed" (same number
 *                 of lines, contiguous) control; the difference isolates dTLB cost
 *   --selftest    tiny sizes, verifies every chain is a single full cycle; prints no timings
 * Every load depends on the previous one (p = *(void**)p), so no MLP / prefetch-by-stride.
 * CSV (stdout, or appended to --out): mode,ws_bytes,stride_bytes,k,pages,variant,rep,loads,ns_per_load
 * Timer: clock_gettime_nsec_np(CLOCK_UPTIME_RAW). Median over reps is computed by the analysis script.
 */
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define LINE 128
static size_t PAGE = 16384;
static uint64_t rs = 0x1234567887654321ULL;
static uint64_t rnd(void) { /* splitmix64, fixed seed => deterministic permutations */
  uint64_t z = (rs += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
static volatile void *sink;
static int reps = 7;
static FILE *outf;

static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

/* Link addrs[0..m) into one random cycle (Sattolo), storing next pointer at each address. */
static void link_cycle(void **addrs, size_t m) {
  size_t *perm = malloc(m * sizeof *perm);
  for (size_t i = 0; i < m; i++) perm[i] = i;
  for (size_t i = m - 1; i > 0; i--) { size_t j = rnd() % i; size_t t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
  for (size_t i = 0; i < m; i++) *(void **)addrs[perm[i]] = addrs[perm[(i + 1) % m]];
  free(perm);
}
/* Number of distinct nodes reached from start before returning to it (== m iff single full cycle). */
static size_t cycle_len(void *start, size_t cap) {
  size_t c = 1; void *p = *(void **)start;
  while (p != start && c <= cap) { p = *(void **)p; c++; }
  return c;
}
static int selftest_mode = 0;
static void check_cycle(void *start, size_t m, const char *what) {
  size_t c = cycle_len(start, m + 1);
  if (c != m) { fprintf(stderr, "SELFTEST FAIL: %s cycle length %zu != %zu\n", what, c, m); exit(1); }
}

static void *chase(void *p, size_t loads) { /* loads multiple of 8 */
  for (size_t i = 0; i < loads; i += 8) {
    p = *(void **)p; p = *(void **)p; p = *(void **)p; p = *(void **)p;
    p = *(void **)p; p = *(void **)p; p = *(void **)p; p = *(void **)p;
  }
  return p;
}
static void measure(const char *mode, size_t ws, size_t stride, int k, size_t pages, const char *variant,
                    void *start, size_t nodes) {
  size_t loads = (size_t)1 << 21; if (loads < 4 * nodes) loads = 4 * nodes;
  loads = (loads + 7) & ~(size_t)7;
  void *p = start;
  size_t warm = (nodes + 7) & ~(size_t)7; if (warm < 8) warm = 8;
  p = chase(p, warm);                       /* warm-up: touch every node once */
  for (int r = 0; r < reps; r++) {
    uint64_t t0 = now(); p = chase(p, loads); uint64_t t1 = now();
    fprintf(outf, "%s,%zu,%zu,%d,%zu,%s,%d,%zu,%.4f\n", mode, ws, stride, k, pages, variant, r, loads,
            (double)(t1 - t0) / (double)loads);
  }
  sink = p; fflush(outf);
}
static void *alloc_al(size_t bytes) {
  void *b = NULL; if (posix_memalign(&b, PAGE, bytes) != 0) { fprintf(stderr, "alloc %zu failed\n", bytes); exit(2); }
  memset(b, 0, bytes); /* fault in all pages up front */
  return b;
}

static void do_size(size_t lo, size_t hi) {
  for (size_t base = lo; base <= hi; base *= 2)
    for (int half = 0; half < 2; half++) {
      size_t ws = half ? base + base / 2 : base;
      if (ws > hi) continue;
      size_t m = ws / LINE; char *buf = alloc_al(ws);
      void **a = malloc(m * sizeof *a); for (size_t i = 0; i < m; i++) a[i] = buf + i * LINE;
      link_cycle(a, m); check_cycle(a[0], m, "size");
      if (!selftest_mode) measure("size", ws, LINE, 0, 0, "chain", a[0], m);
      free(a); free(buf);
    }
}
static void do_assoc(size_t smin, size_t smax, int kmax, size_t maxbytes) {
  for (size_t S = smin; S <= smax; S *= 2) {
    size_t kk = kmax; if (kk * S > maxbytes) kk = maxbytes / S;
    char *buf = alloc_al(kk * S + S);
    for (int K = 1; K <= (int)kk; K++) {
      void *a[256]; for (int i = 0; i < K; i++) a[i] = buf + (size_t)i * S;
      link_cycle(a, K); check_cycle(a[0], K, "assoc");
      if (!selftest_mode) measure("assoc", (size_t)K * S, S, K, 0, "chain", a[0], K);
    }
    free(buf);
  }
}
static void do_tlb(size_t pmin, size_t pmax) {
  for (size_t base = pmin; base <= pmax; base *= 2)
    for (int half = 0; half < 2; half++) {
      size_t P = half ? base + base / 2 : base; if (P > pmax) continue;
      size_t lpp = PAGE / LINE;             /* lines per page */
      char *buf = alloc_al(P * PAGE);
      void **a = malloc(P * sizeof *a);
      /* line-in-page offset (i*37)%lpp: spreads L1 sets evenly; 37 is odd => coprime to lpp */
      for (size_t i = 0; i < P; i++) a[i] = buf + i * PAGE + ((i * 37) % lpp) * LINE;
      link_cycle(a, P); check_cycle(a[0], P, "tlb paged");
      if (!selftest_mode) measure("tlb", P * PAGE, PAGE, 0, P, "paged", a[0], P);
      /* control: same number of lines, contiguous (same count of L1 sets touched is not guaranteed
         identical, but footprint is P lines in both) */
      char *pk = alloc_al(P * LINE);
      for (size_t i = 0; i < P; i++) a[i] = pk + i * LINE;
      link_cycle(a, P); check_cycle(a[0], P, "tlb packed");
      if (!selftest_mode) measure("tlb", P * LINE, LINE, 0, P, "packed", a[0], P);
      free(a); free(buf); free(pk);
    }
}

int main(int argc, char **argv) {
  const char *mode = "size", *out = NULL; int l2 = 0, kmax = 32;
  size_t lo = 4096, hi = (size_t)64 << 20, pmin = 8, pmax = 8192; int qos = 1;
  PAGE = (size_t)sysconf(_SC_PAGESIZE);
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
    else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
    else if (!strcmp(argv[i], "--l2")) l2 = 1;
    else if (!strcmp(argv[i], "--kmax") && i + 1 < argc) kmax = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--qos") && i + 1 < argc) { const char *q = argv[++i]; qos = !strcmp(q, "none") ? 0 : !strcmp(q, "e") ? 2 : 1; }
    else if (!strcmp(argv[i], "--selftest")) selftest_mode = 1;
    else { fprintf(stderr, "bad arg %s\n", argv[i]); return 2; }
  }
  if (kmax > 256) kmax = 256;
  if (selftest_mode) { hi = 1 << 20; pmax = 64; kmax = 8; }
  outf = out ? fopen(out, "a") : stdout;
  if (!outf) { perror("open out"); return 2; }
  if (qos == 1) pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  else if (qos == 2) pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);   /* steers to E-cores; no pinning */
  if (!selftest_mode && ftell(outf) <= 0)
    fprintf(outf, "mode,ws_bytes,stride_bytes,k,pages,variant,rep,loads,ns_per_load\n");
  if (selftest_mode) {
    do_size(lo, hi); do_assoc(4096, 65536, kmax, (size_t)16 << 20); do_tlb(pmin, pmax);
    printf("SELFTEST OK: all chains are single full cycles (page=%zu)\n", PAGE); return 0;
  }
  if (!strcmp(mode, "size")) do_size(lo, hi);
  else if (!strcmp(mode, "assoc")) {
    if (l2) do_assoc((size_t)128 << 10, (size_t)2 << 20, kmax, (size_t)64 << 20);
    else do_assoc(4096, 65536, kmax, (size_t)16 << 20);
  } else if (!strcmp(mode, "tlb")) do_tlb(pmin, pmax);
  else { fprintf(stderr, "bad mode %s\n", mode); return 2; }
  return 0;
}
