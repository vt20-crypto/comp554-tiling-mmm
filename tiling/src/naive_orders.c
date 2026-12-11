/* The six CS:APP loop orders for C += A*B, row-major, n x n.
 * ijk/jik use the per-element-sum form (scalar accumulator, then C += sum);
 * the other four update C elements directly with one operand hoisted. */
#include "kernels.h"

#define DEFINE_ORDERS(TY, S)                                                  \
void mmm_ijk_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C) { \
  for (int i = 0; i < n; i++)                                                 \
    for (int j = 0; j < n; j++) {                                             \
      TY sum = 0;                                                             \
      for (int k = 0; k < n; k++) sum += A[(size_t)i*n+k] * B[(size_t)k*n+j]; \
      C[(size_t)i*n+j] += sum;                                                \
    }                                                                         \
}                                                                             \
void mmm_jik_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C) { \
  for (int j = 0; j < n; j++)                                                 \
    for (int i = 0; i < n; i++) {                                             \
      TY sum = 0;                                                             \
      for (int k = 0; k < n; k++) sum += A[(size_t)i*n+k] * B[(size_t)k*n+j]; \
      C[(size_t)i*n+j] += sum;                                                \
    }                                                                         \
}                                                                             \
void mmm_ikj_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C) { \
  for (int i = 0; i < n; i++)                                                 \
    for (int k = 0; k < n; k++) {                                             \
      TY r = A[(size_t)i*n+k];                                                \
      for (int j = 0; j < n; j++) C[(size_t)i*n+j] += r * B[(size_t)k*n+j];   \
    }                                                                         \
}                                                                             \
void mmm_kij_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C) { \
  for (int k = 0; k < n; k++)                                                 \
    for (int i = 0; i < n; i++) {                                             \
      TY r = A[(size_t)i*n+k];                                                \
      for (int j = 0; j < n; j++) C[(size_t)i*n+j] += r * B[(size_t)k*n+j];   \
    }                                                                         \
}                                                                             \
void mmm_jki_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C) { \
  for (int j = 0; j < n; j++)                                                 \
    for (int k = 0; k < n; k++) {                                             \
      TY r = B[(size_t)k*n+j];                                                \
      for (int i = 0; i < n; i++) C[(size_t)i*n+j] += A[(size_t)i*n+k] * r;   \
    }                                                                         \
}                                                                             \
void mmm_kji_##S(int n, const TY *restrict A, const TY *restrict B, TY *restrict C) { \
  for (int k = 0; k < n; k++)                                                 \
    for (int j = 0; j < n; j++) {                                             \
      TY r = B[(size_t)k*n+j];                                                \
      for (int i = 0; i < n; i++) C[(size_t)i*n+j] += A[(size_t)i*n+k] * r;   \
    }                                                                         \
}

DEFINE_ORDERS(double, d)
DEFINE_ORDERS(float, f)
