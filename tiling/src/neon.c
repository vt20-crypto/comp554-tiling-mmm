/* Goto/BLIS-style two-level cache-blocked GEMM with packing and a register-blocked
 * NEON micro-kernel. Row-major n x n, C += A*B (C is NOT zeroed), double and float.
 *
 * ---- Loop structure (the five BLIS loops) -------------------------------------------------
 *   jc: NC-wide column panels of B and C
 *     pc: KC-deep slices of the k dimension           -> pack B(pc:pc+KC, jc:jc+NC) into Bp
 *       ic: MC-tall row blocks of A and C              -> pack A(ic:ic+MC, pc:pc+KC) into Ap
 *         jr: NR-wide micro-panels of Bp
 *           ir: MR-tall micro-panels of Ap
 *             micro-kernel: C(MR x NR) += Ap_panel(MR x KC) * Bp_panel(KC x NR)
 *
 * ---- Packing -------------------------------------------------------------------------------
 *   Ap: MC x KC block stored as MR-tall micro-panels; inside a panel the layout is k-major,
 *       Ap[panel*MR*KC + p*MR + i] = A[ic+panel*MR+i][pc+p]   (MR consecutive values per k).
 *   Bp: KC x NC panel stored as NR-wide micro-panels,
 *       Bp[panel*NR*KC + p*NR + j] = B[pc+p][jc+panel*NR+j]   (NR consecutive values per k).
 *   Rows/columns beyond the matrix edge are zero-padded, so the micro-kernel always runs full
 *   MR x NR x KC; only the write-back is edge-aware. Buffers are 16 KiB (page) aligned and are
 *   allocated outside all loops, cached across calls (grown on demand) and freed by
 *   mmm_neon_release(). Not thread-safe (single-threaded project stage).
 *
 * ---- Register blocking (M4 P-core: 32 x 128-bit V registers) --------------------------------
 *   double: MR=8, NR=4. 8x4 doubles = 16 accumulator registers (2 doubles each), laid out so that
 *           each accumulator holds 2 consecutive C columns (C rows are contiguous).
 *           Per k: 2 loads of B (4 doubles) + 4 loads of A (8 doubles) = 6 loads, 16 fmla via
 *           vfmaq_laneq_f64 (A element selected by lane). Registers: 16 acc + 2 B + 4 A = 22 of 32.
 *   float:  MR=8, NR=8. 8x8 floats = 16 accumulator registers (4 floats each).
 *           Per k: 2 loads of B (8 floats) + 2 loads of A (8 floats) = 4 loads, 16 fmla via
 *           vfmaq_laneq_f32. Registers: 16 acc + 2 B + 2 A = 20 of 32.
 *   Both shapes use 16 accumulators with 16 fmla per k-step, leaving headroom so the compiler can
 *   software-pipeline loads. Larger shapes (float 12x8 = 24 acc, double 8x6) would raise the
 *   flop:load ratio but are not tried here; they are candidates if a sweep shows the kernel is
 *   load-bound. MR/NR are compile-time constants (MR_D/NR_D/MR_F/NR_F below).
 *
 * ---- Edges ---------------------------------------------------------------------------------
 *   Partial MR x NR tiles: the micro-kernel accumulates into a zeroed local MR x NR buffer
 *   (ldc = NR) and the valid mr x nr corner is added to C with scalar code.
 *
 * ---- Blocking parameters (runtime; mmm_neon_set_params, bench flags --mc --kc --nc) -----------
 *   INITIAL CHOICES, NOT TUNED: to be replaced by sweep results. Derived from the M4 Pro caches
 *   (P-core L1D 128 KB; L2 16 MB shared by a 5-core cluster, so ~3 MB/core if all are busy):
 *     KC: one A micro-panel (MR*KC*s) + one B micro-panel (NR*KC*s) must sit in L1 together with
 *         the C tile; KC=256 gives 16 KB + 8 KB (double) = 24 KB of the 128 KB L1.
 *     MC: the MC x KC A block lives in L2 and is re-read for every jr step; double MC=256 ->
 *         512 KB, float MC=512 -> 512 KB.
 *     NC: the KC x NC B panel lives in L2; NC=2048 -> 4 MB (double), 2 MB (float).
 *   A parameter of 0 selects the default. MC is rounded up to a multiple of MR and NC to a
 *   multiple of NR, then all three are clamped to the (rounded) problem size; KC is clamped to n.
 *   The values recorded by the harness are the requested ones after defaults (before clamping).
 *
 * ---- Build notes -----------------------------------------------------------------------------
 *   Uses arm_neon.h intrinsics, so it is vectorized regardless of -fno-vectorize/-fno-slp-vectorize:
 *   the NOVEC build flag does NOT apply to this kernel.
 */
#include <arm_neon.h>
#include <stdlib.h>
#include <string.h>
#include "kernels.h"

#define MR_D 8
#define NR_D 4
#define MR_F 8
#define NR_F 8

#define NEON_ALIGN 16384

static int g_mc, g_kc, g_nc; /* 0 = default */

void mmm_neon_set_params(int mc, int kc, int nc) { g_mc = mc; g_kc = kc; g_nc = nc; }

void mmm_neon_resolved(char dtype, int *mc, int *kc, int *nc) {
  int dm = dtype == 'f' ? NEON_DEF_MC_F : NEON_DEF_MC_D;
  *mc = g_mc > 0 ? g_mc : dm;
  *kc = g_kc > 0 ? g_kc : NEON_DEF_KC;
  *nc = g_nc > 0 ? g_nc : NEON_DEF_NC;
}

static void *abuf, *bbuf;
static size_t abuf_sz, bbuf_sz;

static void *ensure(void **p, size_t *cur, size_t need) {
  need = (need + 127) & ~(size_t)127;
  if (need < 128) need = 128;
  if (*cur < need) {
    free(*p); *p = NULL; *cur = 0;
    if (posix_memalign(p, NEON_ALIGN, need) != 0) { *p = NULL; abort(); }
    *cur = need;
  }
  return *p;
}

void mmm_neon_release(void) {
  free(abuf); free(bbuf); abuf = bbuf = NULL; abuf_sz = bbuf_sz = 0;
}

static inline int imin(int a, int b) { return a < b ? a : b; }
static inline int roundup(int x, int m) { return (x + m - 1) / m * m; }

/* ---------------------------- micro-kernels ---------------------------- */

/* C(8x4) += Ap(8 x kc) * Bp(kc x 4), double. c has row stride ldc. */
static void ukr_d(long kc, const double *restrict a, const double *restrict b, double *restrict c, long ldc) {
  float64x2_t acc[MR_D][2];
  for (int i = 0; i < MR_D; i++) { acc[i][0] = vdupq_n_f64(0); acc[i][1] = vdupq_n_f64(0); }
  for (long p = 0; p < kc; p++) {
    float64x2_t b0 = vld1q_f64(b), b1 = vld1q_f64(b + 2);
    float64x2_t a0 = vld1q_f64(a), a1 = vld1q_f64(a + 2), a2 = vld1q_f64(a + 4), a3 = vld1q_f64(a + 6);
#define FMA_D(i, av, l) acc[i][0] = vfmaq_laneq_f64(acc[i][0], b0, av, l); \
                        acc[i][1] = vfmaq_laneq_f64(acc[i][1], b1, av, l)
    FMA_D(0, a0, 0); FMA_D(1, a0, 1); FMA_D(2, a1, 0); FMA_D(3, a1, 1);
    FMA_D(4, a2, 0); FMA_D(5, a2, 1); FMA_D(6, a3, 0); FMA_D(7, a3, 1);
#undef FMA_D
    a += MR_D; b += NR_D;
  }
  for (int i = 0; i < MR_D; i++) {
    double *ci = c + i * ldc;
    vst1q_f64(ci, vaddq_f64(vld1q_f64(ci), acc[i][0]));
    vst1q_f64(ci + 2, vaddq_f64(vld1q_f64(ci + 2), acc[i][1]));
  }
}

/* C(8x8) += Ap(8 x kc) * Bp(kc x 8), float. */
static void ukr_f(long kc, const float *restrict a, const float *restrict b, float *restrict c, long ldc) {
  float32x4_t acc[MR_F][2];
  for (int i = 0; i < MR_F; i++) { acc[i][0] = vdupq_n_f32(0); acc[i][1] = vdupq_n_f32(0); }
  for (long p = 0; p < kc; p++) {
    float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4);
    float32x4_t a0 = vld1q_f32(a), a1 = vld1q_f32(a + 4);
#define FMA_F(i, av, l) acc[i][0] = vfmaq_laneq_f32(acc[i][0], b0, av, l); \
                        acc[i][1] = vfmaq_laneq_f32(acc[i][1], b1, av, l)
    FMA_F(0, a0, 0); FMA_F(1, a0, 1); FMA_F(2, a0, 2); FMA_F(3, a0, 3);
    FMA_F(4, a1, 0); FMA_F(5, a1, 1); FMA_F(6, a1, 2); FMA_F(7, a1, 3);
#undef FMA_F
    a += MR_F; b += NR_F;
  }
  for (int i = 0; i < MR_F; i++) {
    float *ci = c + i * ldc;
    vst1q_f32(ci, vaddq_f32(vld1q_f32(ci), acc[i][0]));
    vst1q_f32(ci + 4, vaddq_f32(vld1q_f32(ci + 4), acc[i][1]));
  }
}

/* ------------------------------ driver ------------------------------ */

#define DEFINE_NEON(TY, S, MR, NR, DT)                                                         \
/* Pack A(i0:i0+mcb, p0:p0+kcb) into MR-tall k-major micro-panels, zero-padded. */           \
static void packA_##S(int n, const TY *A, int mcb, int kcb, TY *Ap) {                          \
  for (int ir = 0; ir < mcb; ir += MR) {                                                       \
    int mr = imin(MR, mcb - ir);                                                               \
    TY *dst = Ap + (size_t)ir * kcb; /* panel offset = (ir/MR)*MR*kcb */                      \
    for (int i = 0; i < MR; i++) {                                                             \
      if (i < mr) { const TY *src = A + (size_t)(ir + i) * n;                                  \
        for (int p = 0; p < kcb; p++) dst[(size_t)p * MR + i] = src[p]; }                      \
      else for (int p = 0; p < kcb; p++) dst[(size_t)p * MR + i] = 0;                          \
    }                                                                                          \
  }                                                                                            \
}                                                                                              \
/* Pack B(p0:p0+kcb, j0:j0+ncb) into NR-wide k-major micro-panels, zero-padded. */           \
static void packB_##S(int n, const TY *B, int kcb, int ncb, TY *Bp) {                          \
  for (int jr = 0; jr < ncb; jr += NR) {                                                       \
    int nr = imin(NR, ncb - jr);                                                               \
    TY *dst = Bp + (size_t)jr * kcb;                                                           \
    for (int p = 0; p < kcb; p++) {                                                            \
      const TY *src = B + (size_t)p * n + jr;                                                  \
      for (int j = 0; j < NR; j++) dst[(size_t)p * NR + j] = j < nr ? src[j] : 0;              \
    }                                                                                          \
  }                                                                                            \
}                                                                                              \
void mmm_neon_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C) {         \
  int mc, kc, nc; mmm_neon_resolved(DT, &mc, &kc, &nc);                                        \
  mc = imin(roundup(mc, MR), roundup(n, MR));                                                  \
  nc = imin(roundup(nc, NR), roundup(n, NR));                                                  \
  kc = imin(kc, n);                                                                            \
  TY *Ap = ensure(&abuf, &abuf_sz, (size_t)mc * kc * sizeof(TY));                              \
  TY *Bp = ensure(&bbuf, &bbuf_sz, (size_t)kc * nc * sizeof(TY));                              \
  TY tmp[MR * NR];                                                                             \
  for (int jc = 0; jc < n; jc += nc) {                                                         \
    int ncb = imin(nc, n - jc);                                                                \
    for (int pc = 0; pc < n; pc += kc) {                                                       \
      int kcb = imin(kc, n - pc);                                                              \
      packB_##S(n, B + (size_t)pc * n + jc, kcb, ncb, Bp);                                     \
      for (int ic = 0; ic < n; ic += mc) {                                                     \
        int mcb = imin(mc, n - ic);                                                            \
        packA_##S(n, A + (size_t)ic * n + pc, mcb, kcb, Ap);                                   \
        for (int jr = 0; jr < ncb; jr += NR) {                                                 \
          int nr = imin(NR, ncb - jr);                                                         \
          const TY *bp = Bp + (size_t)jr * kcb;                                                \
          for (int ir = 0; ir < mcb; ir += MR) {                                               \
            int mr = imin(MR, mcb - ir);                                                       \
            const TY *ap = Ap + (size_t)ir * kcb;                                              \
            TY *cp = C + (size_t)(ic + ir) * n + jc + jr;                                      \
            if (mr == MR && nr == NR) ukr_##S(kcb, ap, bp, cp, n);                             \
            else {                                                                             \
              memset(tmp, 0, sizeof tmp);                                                      \
              ukr_##S(kcb, ap, bp, tmp, NR);                                                   \
              for (int i = 0; i < mr; i++)                                                     \
                for (int j = 0; j < nr; j++) cp[(size_t)i * n + j] += tmp[i * NR + j];         \
            }                                                                                  \
          }                                                                                    \
        }                                                                                      \
      }                                                                                        \
    }                                                                                          \
  }                                                                                            \
}
DEFINE_NEON(double, d, MR_D, NR_D, 'd')
DEFINE_NEON(float, f, MR_F, NR_F, 'f')
