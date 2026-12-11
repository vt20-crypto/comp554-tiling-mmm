/* Corrected 1-level tiled MMM, C += A*B, row-major, runtime tile size T.
 * Tile loops ii/jj/kk; inside each tile the i-k-j order is used (unit-stride
 * on B and C rows). Edges (n % T != 0, or T > n) handled with min() bounds.
 *
 * Bugs in the course slide-13 tiled code (Tiling Matrix Multiply.pdf) that
 * this version fixes:
 *   1. i1, j1, k1 are used but never declared.
 *   2. T is used but never defined (not a parameter, macro or constant).
 *   3. No handling of n % T != 0 (tile loops overrun the matrix edge).
 *   4. A stray calloc appears outside the function body.
 *   5. C is assumed to be zero-initialised (it is only accumulated into).
 * Additionally, the two sources disagree about the inner loops: the PDF text
 * layer shows the inner loops incrementing i++/j++/k++ (which would reuse the
 * tile-loop variables), whereas the rendered slide image shows i1++/j1++/k1++.
 * We report both claims attributed to their source and do not assert which
 * is what the instructor intended.
 */
#include "kernels.h"

static inline int imin(int a, int b) { return a < b ? a : b; }

#define DEFINE_TILED(TY, S)                                                   \
void mmm_tiled_##S(int n, int T, const TY *restrict A, const TY *restrict B, TY *restrict C) { \
  if (T < 1) T = 1;                                                           \
  for (int ii = 0; ii < n; ii += T) {                                         \
    int iend = imin(ii + T, n);                                               \
    for (int jj = 0; jj < n; jj += T) {                                       \
      int jend = imin(jj + T, n);                                             \
      for (int kk = 0; kk < n; kk += T) {                                     \
        int kend = imin(kk + T, n);                                           \
        for (int i = ii; i < iend; i++)                                       \
          for (int k = kk; k < kend; k++) {                                   \
            TY r = A[(size_t)i*n+k];                                          \
            for (int j = jj; j < jend; j++)                                   \
              C[(size_t)i*n+j] += r * B[(size_t)k*n+j];                       \
          }                                                                   \
      }                                                                       \
    }                                                                         \
  }                                                                           \
}
DEFINE_TILED(double, d)
DEFINE_TILED(float, f)
