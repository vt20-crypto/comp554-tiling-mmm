/* Apple Accelerate reference (cblas_dgemm / cblas_sgemm). Accelerate uses
 * AMX/SME hardware, so it is a correctness reference and an upper-bound
 * comparison only, not same-hardware as the NEON kernels.
 * Threading: VECLIB_MAXIMUM_THREADS=1 is set before the first call (the run
 * scripts also export it; see README). */
#include <stdlib.h>
#include <Accelerate/Accelerate.h>
#include "kernels.h"

void accel_init_single_thread(void) { setenv("VECLIB_MAXIMUM_THREADS", "1", 1); }

void accel_ref_d(int n, const double *A, const double *B, double *C) {
  cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, A, n, B, n, 0.0, C, n);
}
void accel_ref_f(int n, const float *A, const float *B, float *C) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0f, A, n, B, n, 0.0f, C, n);
}
/* Kernel form: C += A*B (beta = 1) so it matches the other kernels. */
void mmm_accel_d(int n, const double *A, const double *B, double *C) {
  cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, A, n, B, n, 1.0, C, n);
}
void mmm_accel_f(int n, const float *A, const float *B, float *C) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0f, A, n, B, n, 1.0f, C, n);
}
