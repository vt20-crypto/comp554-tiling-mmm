/* Kernel declarations. All kernels compute C += A*B for row-major n x n
 * matrices (C is NOT zeroed by the kernel). Tiled kernels take tile size T;
 * the others ignore it (signature kept uniform for the harness table). */
#ifndef KERNELS_H
#define KERNELS_H
#include <stddef.h>

#define DECL_ORDERS(TY, S)                                                   \
  void mmm_ijk_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C); \
  void mmm_ikj_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C); \
  void mmm_jik_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C); \
  void mmm_jki_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C); \
  void mmm_kij_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C); \
  void mmm_kji_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C); \
  void mmm_tiled_##S(int n, int T, const TY *restrict A, const TY *restrict B, TY *restrict C); \
  void mmm_accel_##S(int n, const TY *A, const TY *B, TY *C);                 \
  void mmm_neon_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C); \
  void mmm_broken_skipk_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C);

DECL_ORDERS(double, d)
DECL_ORDERS(float, f)

/* NEON Goto/BLIS kernel (src/neon.c): blocking parameters are runtime, 0 = default.
 * Defaults are INITIAL CHOICES to be tuned by a sweep (see neon.c header). */
#define NEON_DEF_MC_D 256
#define NEON_DEF_MC_F 512
#define NEON_DEF_KC   256
#define NEON_DEF_NC   2048
void mmm_neon_set_params(int mc, int kc, int nc);
void mmm_neon_resolved(char dtype, int *mc, int *kc, int *nc); /* params after defaults, before clamping */
void mmm_neon_release(void); /* frees the cached packing buffers */

/* Sets VECLIB_MAXIMUM_THREADS=1; must run before the first Accelerate call. */
void accel_init_single_thread(void);
/* C = A*B via Accelerate (beta = 0), used as the correctness reference. */
void accel_ref_d(int n, const double *A, const double *B, double *C);
void accel_ref_f(int n, const float *A, const float *B, float *C);

#endif
