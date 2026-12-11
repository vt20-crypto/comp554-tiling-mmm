/* TEST-ONLY deliberately wrong kernel: ikj that skips the last k (k < n-1).
 * Exists so the test suite can assert that the correctness check FAILS on a
 * wrong kernel. Never benchmark this. For n == 1 it computes nothing. */
#include "kernels.h"

#define DEFINE_BROKEN(TY, S)                                                  \
void mmm_broken_skipk_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C) { \
  for (int i = 0; i < n; i++)                                                 \
    for (int k = 0; k < n - 1; k++) {                                         \
      TY r = A[(size_t)i*n+k];                                                \
      for (int j = 0; j < n; j++) C[(size_t)i*n+j] += r * B[(size_t)k*n+j];   \
    }                                                                         \
}
DEFINE_BROKEN(double, d)
DEFINE_BROKEN(float, f)
