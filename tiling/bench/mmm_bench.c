/* MMM benchmark harness. See tiling/README.md for the CLI, CSV schema and the
 * correctness criterion. Timing region contains only back-to-back kernel calls
 * (`inner` of them, calibrated so one rep >= --min-ms); C is zeroed (untimed)
 * once before each batch. Correctness uses a separate, freshly zeroed single call. */
#include <math.h>
#include <float.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "kernels.h"

#ifndef BUILD_VARIANT
#define BUILD_VARIANT "unknown"
#endif

#define CHECK_THRESHOLD 10.0 /* see README: normalised error must be <= this */

typedef void (*plain_d)(int, const double *restrict, const double *restrict, double *restrict);
typedef void (*plain_f)(int, const float *restrict, const float *restrict, float *restrict);
typedef void (*tiled_d)(int, int, const double *restrict, const double *restrict, double *restrict);
typedef void (*tiled_f)(int, int, const float *restrict, const float *restrict, float *restrict);
typedef struct { const char *name; int tiled; void *fd, *ff; } kentry;

#define P(nm) { #nm, 0, (void *)mmm_##nm##_d, (void *)mmm_##nm##_f }
static const kentry KTAB[] = {
  P(ijk), P(ikj), P(jik), P(jki), P(kij), P(kji),
  { "tiled", 1, (void *)mmm_tiled_d, (void *)mmm_tiled_f },
  { "neon", 0, (void *)mmm_neon_d, (void *)mmm_neon_f },
  { "accel", 0, (void *)mmm_accel_d, (void *)mmm_accel_f },
  { "broken_skipk", 0, (void *)mmm_broken_skipk_d, (void *)mmm_broken_skipk_f }, /* test-only */
};
#define NK (sizeof KTAB / sizeof KTAB[0])

static uint64_t rng_state;
static double rng_next(void) { /* splitmix64 -> uniform [-1,1] */
  uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z ^= z >> 31;
  return ((double)(z >> 11) / 9007199254740992.0) * 2.0 - 1.0;
}

static int cmp_u64(const void *a, const void *b) {
  uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
  return (x > y) - (x < y);
}
/* Quantile q in [0,1] of a sorted array, linear interpolation (numpy default). */
static double quantile(const uint64_t *s, int m, double q) {
  double pos = q * (m - 1); int lo = (int)pos; double fr = pos - lo;
  return lo + 1 < m ? s[lo] * (1 - fr) + s[lo + 1] * fr : (double)s[lo];
}

#define BUF_ALIGN 16384 /* 16 KiB page: A, B, C bases are then identical mod page (known relative cache-set offsets) */
static void *alloc128(size_t bytes) {
  size_t sz = (bytes + 127) & ~(size_t)127; if (!sz) sz = 128;
  void *p = NULL;
  if (posix_memalign(&p, BUF_ALIGN, sz) != 0) { fprintf(stderr, "alloc of %zu bytes failed\n", sz); exit(2); }
  return p;
}

/* Returns 1 if the file is new/empty (caller writes the header). If it exists with a different first line
 * (e.g. an older schema without mc,kc,nc) refuse to append: mixing schemas would corrupt the CSV. */
static int is_header_needed(const char *path, const char *hdr) {
  FILE *f = fopen(path, "r"); if (!f) return 1;
  char line[1024]; int have = fgets(line, sizeof line, f) != NULL; fclose(f);
  if (!have) return 1;
  line[strcspn(line, "\r\n")] = 0;
  if (strcmp(line, hdr)) { fprintf(stderr, "%s: existing header differs from this binary's CSV schema; refusing to append\n", path); exit(2); }
  return 0;
}

typedef struct { double err; int pass; uintptr_t aA, aB, aC; } chk_t;

#define CALLK(S) do { if (ke->tiled) ((tiled_##S)ke->f##S)(n, T, A, B, C); \
                      else ((plain_##S)ke->f##S)(n, A, B, C); } while (0)
#define DEFINE_RUN(TY, S, EPS, FABS)                                                         \
static int run_##S(const kentry *ke, int n, int T, int reps, int warmup, int check, double min_ms, \
                   uint64_t *ns, chk_t *chk, long *inner_out) {                                               \
  size_t nn = (size_t)n * n;                                                                 \
  TY *A = alloc128(nn * sizeof(TY)), *B = alloc128(nn * sizeof(TY)), *C = alloc128(nn * sizeof(TY)); \
  chk->aA = (uintptr_t)A; chk->aB = (uintptr_t)B; chk->aC = (uintptr_t)C;                   \
  rng_state = 0x1234ABCD5678EF01ULL; for (size_t i = 0; i < nn; i++) A[i] = (TY)rng_next();  \
  rng_state = 0x0FEDCBA987654321ULL; for (size_t i = 0; i < nn; i++) B[i] = (TY)rng_next();  \
  /* Calibrate `inner` (back-to-back kernel calls per timed rep) so one rep takes >= min_ms. The calibration  \
     batches double as warm-up. C is zeroed (untimed) before every batch; C += A*B repeated is fine for timing. */ \
  long inner = 1;                                                                            \
  for (;;) {                                                                                 \
    memset(C, 0, nn * sizeof(TY));                                                           \
    uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);                                   \
    for (long q = 0; q < inner; q++) CALLK(S);                                                   \
    uint64_t t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);                                   \
    double ms = (double)(t1 - t0) / 1e6;                                                     \
    if (min_ms <= 0 || ms >= min_ms || inner >= (1L << 28)) break;                           \
    double sc = 1.1 * min_ms / (ms > 1e-6 ? ms : 1e-6); /* 10% margin */                    \
    long ni = (long)((double)inner * sc) + 1; if (ni > (1L << 28)) ni = 1L << 28;            \
    inner = ni > inner ? ni : inner + 1;                                                     \
  }                                                                                          \
  *inner_out = inner;                                                                        \
  for (int r = -warmup; r < reps; r++) {                                                     \
    memset(C, 0, nn * sizeof(TY)); /* untimed, once per batch */                             \
    uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);                                   \
    for (long q = 0; q < inner; q++) CALLK(S);                                                   \
    uint64_t t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);                                   \
    if (r >= 0) ns[r] = (uint64_t)(((double)(t1 - t0)) / (double)inner + 0.5); /* per call */ \
  }                                                                                          \
  chk->err = -1; chk->pass = 1;                                                              \
  if (check) { /* separate, freshly zeroed single call */                                    \
    memset(C, 0, nn * sizeof(TY)); CALLK(S);                                                     \
    TY *R = alloc128(nn * sizeof(TY)); accel_ref_##S(n, A, B, R);                            \
    double ma = 0, mb = 0, md = 0;                                                           \
    for (size_t i = 0; i < nn; i++) { double a = FABS(A[i]), b = FABS(B[i]);                 \
      if (a > ma) ma = a; if (b > mb) mb = b; }                                              \
    for (size_t i = 0; i < nn; i++) { double d = fabs((double)C[i] - (double)R[i]);          \
      if (!(d <= md)) md = d; /* also propagates NaN */ }                                    \
    chk->err = md / ((double)n * (double)(EPS) * ma * mb);                                   \
    chk->pass = (chk->err <= CHECK_THRESHOLD);                                               \
    free(R);                                                                                 \
  }                                                                                          \
  free(A); free(B); free(C); return 0;                                                       \
}
DEFINE_RUN(double, d, DBL_EPSILON, fabs)
DEFINE_RUN(float, f, FLT_EPSILON, fabsf)

static void usage(void) {
  fprintf(stderr, "usage: mmm_bench --kernel K --n N [--T T] [--dtype d|f] [--reps R] [--warmup W]\n"
                  "                 [--qos p|e|none] [--out file.csv] [--check 0|1] [--min-ms M]\n"
                  "                 [--mc MC --kc KC --nc NC]   (neon only; 0 = default; --T is ignored by neon)\n"
                  "kernels: ijk ikj jik jki kij kji tiled neon accel (broken_skipk is test-only)\n");
}

int main(int argc, char **argv) {
  const char *kname = NULL, *out = NULL, *qos = "none";
  int n = 0, T = 0, reps = 5, warmup = 1, check = 0, mc = 0, kc = 0, nc = 0; char dtype = 'd'; double min_ms = 100.0; long inner = 1;
  for (int i = 1; i < argc; i++) {
    if (i + 1 >= argc) { usage(); return 2; }
    const char *k = argv[i], *v = argv[++i];
    if (!strcmp(k, "--kernel")) kname = v; else if (!strcmp(k, "--n")) n = atoi(v);
    else if (!strcmp(k, "--T")) T = atoi(v); else if (!strcmp(k, "--dtype")) dtype = v[0];
    else if (!strcmp(k, "--reps")) reps = atoi(v); else if (!strcmp(k, "--warmup")) warmup = atoi(v);
    else if (!strcmp(k, "--qos")) qos = v; else if (!strcmp(k, "--out")) out = v;
    else if (!strcmp(k, "--mc")) mc = atoi(v); else if (!strcmp(k, "--kc")) kc = atoi(v);
    else if (!strcmp(k, "--nc")) nc = atoi(v);
    else if (!strcmp(k, "--check")) check = atoi(v); else if (!strcmp(k, "--min-ms")) min_ms = atof(v);
    else { fprintf(stderr, "unknown option %s\n", k); usage(); return 2; }
  }
  if (!kname || n < 1 || reps < 1 || warmup < 0 || (dtype != 'd' && dtype != 'f')) { usage(); return 2; }
  const kentry *ke = NULL;
  for (size_t i = 0; i < NK; i++) if (!strcmp(KTAB[i].name, kname)) ke = &KTAB[i];
  if (!ke) { fprintf(stderr, "unknown kernel %s\n", kname); usage(); return 2; }
  if (ke->tiled && T < 1) { fprintf(stderr, "kernel tiled requires --T >= 1\n"); return 2; }
  if (!ke->tiled) T = 0;
  int is_neon = !strcmp(kname, "neon");
  if (is_neon) { mmm_neon_set_params(mc, kc, nc); mmm_neon_resolved(dtype, &mc, &kc, &nc); }
  else if (mc || kc || nc) { fprintf(stderr, "--mc/--kc/--nc apply only to kernel neon\n"); return 2; }

  accel_init_single_thread(); /* before first Accelerate call */
  if (!strcmp(qos, "p")) pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  else if (!strcmp(qos, "e")) pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
  else if (strcmp(qos, "none")) { fprintf(stderr, "bad --qos %s\n", qos); return 2; }

  uint64_t *ns = malloc(sizeof(uint64_t) * reps); chk_t chk;
  if (dtype == 'd') run_d(ke, n, T, reps, warmup, check, min_ms, ns, &chk, &inner);
  else run_f(ke, n, T, reps, warmup, check, min_ms, ns, &chk, &inner);

  double flops = 2.0 * (double)n * n * n;
  uint64_t *sorted = malloc(sizeof(uint64_t) * reps); memcpy(sorted, ns, sizeof(uint64_t) * reps);
  qsort(sorted, reps, sizeof(uint64_t), cmp_u64);
  double med = quantile(sorted, reps, 0.5), q1 = quantile(sorted, reps, 0.25), q3 = quantile(sorted, reps, 0.75);

  if (out) {
    static const char H1[] = "kernel,dtype,n,T,rep,ns,gflops,qos,build,inner,mc,kc,nc", H2[] = "kernel,dtype,n,T,reps,warmup,qos,build,median_ns,min_ns,q1_ns,q3_ns,iqr_ns,median_gflops,max_gflops,check_err,check_pass,addr_A,addr_B,addr_C,inner,min_ms,mc,kc,nc";
    int hdr = is_header_needed(out, H1); FILE *f = fopen(out, "a");
    if (!f) { perror(out); return 2; }
    if (hdr) fprintf(f, "%s\n", H1);
    for (int r = 0; r < reps; r++)
      fprintf(f, "%s,%c,%d,%d,%d,%llu,%.6f,%s,%s,%ld,%d,%d,%d\n", kname, dtype, n, T, r,
              (unsigned long long)ns[r], flops / (double)ns[r], qos, BUILD_VARIANT, inner, mc, kc, nc);
    fclose(f);
    char sp[4096]; size_t L = strlen(out);
    if (L > 4 && !strcmp(out + L - 4, ".csv")) snprintf(sp, sizeof sp, "%.*s_summary.csv", (int)(L - 4), out);
    else snprintf(sp, sizeof sp, "%s_summary.csv", out);
    hdr = is_header_needed(sp, H2); f = fopen(sp, "a");
    if (!f) { perror(sp); return 2; }
    if (hdr) fprintf(f, "%s\n", H2);
    char errs[64]; if (check) snprintf(errs, sizeof errs, "%.6g", chk.err); else strcpy(errs, "NA");
    fprintf(f, "%s,%c,%d,%d,%d,%d,%s,%s,%.1f,%llu,%.1f,%.1f,%.1f,%.6f,%.6f,%s,%s,0x%llx,0x%llx,0x%llx,%ld,%g,%d,%d,%d\n", kname, dtype, n, T, reps, warmup, qos,
            BUILD_VARIANT, med, (unsigned long long)sorted[0], q1, q3, q3 - q1, flops / med, flops / (double)sorted[0],
            errs, check ? (chk.pass ? "PASS" : "FAIL") : "NA",
            (unsigned long long)chk.aA, (unsigned long long)chk.aB, (unsigned long long)chk.aC, inner, min_ms, mc, kc, nc);
    fclose(f);
  }
  printf("inner=%ld min_ms=%g kernel=%s dtype=%c n=%d T=%d mc=%d kc=%d nc=%d reps=%d qos=%s build=%s median_ns=%.0f min_ns=%llu iqr_ns=%.0f median_gflops=%.4f addr_A=0x%llx addr_B=0x%llx addr_C=0x%llx\n",
         inner, min_ms, kname, dtype, n, T, mc, kc, nc, reps, qos, BUILD_VARIANT, med, (unsigned long long)sorted[0], q3 - q1, flops / med,
         (unsigned long long)chk.aA, (unsigned long long)chk.aB, (unsigned long long)chk.aC);
  mmm_neon_release();
  if (check) {
    printf("check: err=%.6g threshold=%.1f %s\n", chk.err, CHECK_THRESHOLD, chk.pass ? "PASS" : "FAIL");
    if (!chk.pass) return 1;
  }
  return 0;
}
