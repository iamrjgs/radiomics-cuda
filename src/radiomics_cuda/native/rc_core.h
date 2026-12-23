// Feature math shared by the CPU and GPU builds.
//
// Everything marked RC_HD is compiled twice: by the C++ compiler for cpu.cpp and by nvcc for
// cuda.cu. Both backends therefore run the same source, and testing one exercises the other.
//
// Conventions
//   level index   position in the sorted list of distinct gray levels being considered
//   cell          one non-zero element of a texture matrix, stored as (row, column, probability)
// Matrices are never stored densely for maps: a kernel of N voxels has at most N pairs per
// direction, however many gray levels the image has.
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include <algorithm>

#include "feature_index.h"

#ifdef __CUDACC__
#define RC_HD __host__ __device__ inline
#else
#define RC_HD inline
#endif

// Stops the kernel (or process) when a debug check fails
#ifdef __CUDA_ARCH__
#define RC_TRAP() __trap()
#else
#define RC_TRAP() __builtin_trap()
#endif

namespace rc {

constexpr double EPS = 2.220446049250313e-16;  // numpy.spacing(1), used by PyRadiomics
constexpr double RC_NAN = __builtin_nan("");

enum Classes { FIRSTORDER = 1, GLCM = 2, GLDM = 4, GLRLM = 8, GLSZM = 16, NGTDM = 32 };

struct Vec3 { int z, y, x; };

// ------------------------------------------------------------------ arrays
// Array whose consecutive elements are `stride` apart. On the GPU, stride = number of voxels in
// the batch, so element k of all threads is contiguous and one memory transaction serves a whole
// warp. On the CPU the stride is compiled away.
// With RC_DEBUG every access is bounds-checked.
template <class T>
struct Arr {
  T* p;
#ifdef RC_STRIDED
  size_t stride;
#endif
#ifdef RC_DEBUG
  size_t len;
#endif
  RC_HD T& operator[](size_t i) const {
#ifdef RC_DEBUG
    if (i >= len) RC_TRAP();
#endif
#ifdef RC_STRIDED
    return p[i * stride];
#else
    return p[i];
#endif
  }
};
template <class T>
RC_HD Arr<T> make_arr(T* p, size_t stride = 1, size_t len = (size_t)-1) {
  Arr<T> a;
  a.p = p;
#ifdef RC_STRIDED
  a.stride = stride;
#endif
#ifdef RC_DEBUG
  a.len = len;
#endif
  (void)stride; (void)len;
  return a;
}

// Hands out interleaved arrays from one block of memory.
struct Arena {
  char* base;
  size_t batch, slot, used;  // bytes per voxel used so far
  template <class T>
  RC_HD Arr<T> take(size_t n) {
    T* p = reinterpret_cast<T*>(base + used * batch) + slot;
    used += n * sizeof(T);
    return make_arr(p, batch, n);
  }
};

// ------------------------------------------------------------------ small helpers
RC_HD double xlogx(double p) { return p * log2(p + EPS); }
RC_HD double sq(double x) { return x * x; }

template <class T>
RC_HD void sort_asc(Arr<T> a, int n) {
#ifndef RC_STRIDED
  if (n > 32) { std::sort(a.p, a.p + n); return; }
#endif
  // Shell sort: in place, no recursion, and plain insertion sort for small n
  const int gaps[] = {301, 132, 57, 23, 10, 4, 1};
  for (int g = 0; g < 7; g++) {
    const int h = gaps[g];
    if (h > 1 && n <= 32) continue;
    for (int i = h; i < n; i++) {
      T v = a[i];
      int j = i;
      for (; j >= h && a[j - h] > v; j -= h) a[j] = a[j - h];
      a[j] = v;
    }
  }
}

// ------------------------------------------------------------------ first order
// numpy.percentile(..., method="linear") on sorted values, including numpy's choice of formula
RC_HD double percentile(Arr<double> v, int n, double q) {
  const double pos = (n - 1) * q;
  const int lo = (int)floor(pos);
  const int hi = lo + 1 < n ? lo + 1 : n - 1;
  const double t = pos - lo, a = v[lo], b = v[hi], d = b - a;
  return t >= 0.5 ? b - d * (1 - t) : a + d * t;
}

// `v`: ROI values, sorted ascending. `count`: voxels per level.
RC_HD void firstorder(Arr<double> v, int n, Arr<double> count, int L, double shift,
                      double voxel_volume, Arr<double> out) {
  double sum = 0, energy = 0;
  for (int i = 0; i < n; i++) {
    sum += v[i];
    energy += sq(v[i] + shift);
  }
  const double mean = sum / n;
  double m2 = 0, m3 = 0, m4 = 0, mad = 0;
  for (int i = 0; i < n; i++) {
    const double d = v[i] - mean, d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
    mad += fabs(d);
  }
  m2 /= n; m3 /= n; m4 /= n;
  const double p10 = percentile(v, n, 0.1), p90 = percentile(v, n, 0.9);
  double rsum = 0, rmad = 0;
  int rn = 0;
  for (int i = 0; i < n; i++)
    if (v[i] - p10 >= 0 && v[i] - p90 <= 0) { rsum += v[i]; rn++; }
  const double rmean = rsum / rn;
  for (int i = 0; i < n; i++)
    if (v[i] - p10 >= 0 && v[i] - p90 <= 0) rmad += fabs(v[i] - rmean);
  double entropy = 0, uniformity = 0;
  for (int i = 0; i < L; i++) {
    const double p = count[i] / n;
    entropy -= xlogx(p);
    uniformity += p * p;
  }
  const bool flat = m2 == 0;
  out[F_firstorder_10Percentile] = p10;
  out[F_firstorder_90Percentile] = p90;
  out[F_firstorder_Energy] = energy;
  out[F_firstorder_Entropy] = entropy;
  out[F_firstorder_InterquartileRange] = percentile(v, n, 0.75) - percentile(v, n, 0.25);
  out[F_firstorder_Kurtosis] = flat ? 0 : m4 / (m2 * m2);
  out[F_firstorder_Maximum] = v[n - 1];
  out[F_firstorder_Mean] = mean;
  out[F_firstorder_MeanAbsoluteDeviation] = mad / n;
  out[F_firstorder_Median] = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  out[F_firstorder_Minimum] = v[0];
  out[F_firstorder_Range] = v[n - 1] - v[0];
  out[F_firstorder_RobustMeanAbsoluteDeviation] = rn ? rmad / rn : RC_NAN;
  out[F_firstorder_RootMeanSquared] = sqrt(energy / n);
  out[F_firstorder_Skewness] = flat ? 0 : m3 / (m2 * sqrt(m2));
  out[F_firstorder_TotalEnergy] = energy * voxel_volume;
  out[F_firstorder_Uniformity] = uniformity;
  out[F_firstorder_Variance] = m2;
}

// ------------------------------------------------------------------ GLCM
struct Cells {
  Arr<int> i, j;
  Arr<double> p;
  int n;
};

// Scratch for the GLCM functions. px, py, u, v, w, t: one entry per level;
// key: one per cell; al, be: `steps` entries.
struct GlcmWork {
  Arr<double> px, py, u, v, w, t, al, be;
  Arr<uint64_t> key;
  int steps;
};

// Entropy of the distribution of |i-j| or i+j. Cells with the same value are brought together
// by sorting (value, cell index) packed into one integer.
RC_HD double grouped_entropy(const Cells& c, Arr<double> gl, bool symmetric, bool sum,
                             Arr<uint64_t> key) {
  for (int k = 0; k < c.n; k++) {
    const double a = gl[c.i[k]], b = gl[c.j[k]];
    key[k] = ((uint64_t)(sum ? a + b : fabs(a - b)) << 32) | (uint32_t)k;
  }
  sort_asc(key, c.n);
  double h = 0, acc = 0;
  for (int k = 0; k < c.n; k++) {
    const int q = (int)(uint32_t)key[k];
    acc += c.p[q] * (symmetric && c.i[q] != c.j[q] ? 2 : 1);
    if (k + 1 == c.n || (key[k + 1] >> 32) != (key[k] >> 32)) {
      h -= xlogx(acc);
      acc = 0;
    }
  }
  return h;
}

// Largest eigenvalue of a symmetric tridiagonal matrix, by bisection on the Sturm count.
RC_HD double tridiagonal_max(Arr<double> al, Arr<double> be, int m) {
  double lo = al[0], hi = al[0];
  for (int k = 0; k < m; k++) {
    const double r = (k ? fabs(be[k - 1]) : 0) + (k + 1 < m ? fabs(be[k]) : 0);
    if (al[k] + r > hi) hi = al[k] + r;
    if (al[k] > lo) lo = al[k];
  }
  for (int it = 0; it < 60 && hi - lo > 1e-15; it++) {
    const double x = 0.5 * (lo + hi);
    double d = al[0] - x;
    bool above = d > 0;  // is some eigenvalue > x?
    for (int k = 1; k < m && !above; k++) {
      if (d == 0) d = -1e-300;
      d = al[k] - x - sq(be[k - 1]) / d;
      above = d > 0;
    }
    if (above) lo = x; else hi = x;
  }
  return 0.5 * (lo + hi);
}

// Maximal Correlation Coefficient: sqrt of the second largest eigenvalue of
//   Q(i,j) = sum_k P(i,k) P(j,k) / (px(i) py(k)).
// Q is similar to A A^T with A(i,k) = P(i,k) / sqrt(px(i) py(k)), whose largest eigenvalue is
// exactly 1 with known eigenvector sqrt(px). Removing it leaves the wanted value as the largest
// one, which Lanczos finds using only products with the (sparse) cells. No L x L matrix is
// formed and no general eigenvalue solver is needed.
RC_HD double glcm_mcc(const Cells& c, int L, bool symmetric, const GlcmWork& w) {
  if (L < 2) return 0;
  // Fixed start vector, orthogonal to sqrt(px), zero on absent rows
  double dot = 0, nrm = 0;
  int rows = 0;
  uint32_t r = 2463534242u;
  for (int i = 0; i < L; i++) {
    r ^= r << 13; r ^= r >> 17; r ^= r << 5;
    w.v[i] = w.px[i] > 0 ? 0.5 + r / 4294967296.0 : 0;
    if (i & 1) w.v[i] = -w.v[i];
    w.u[i] = 0;
    rows += w.px[i] > 0;
    dot += w.v[i] * sqrt(w.px[i]);
  }
  if (rows < 2) return 0;
  for (int i = 0; i < L; i++) {
    w.v[i] -= dot * sqrt(w.px[i]);
    nrm += sq(w.v[i]);
  }
  nrm = sqrt(nrm);
  if (nrm < 1e-12) return 0;
  for (int i = 0; i < L; i++) w.v[i] /= nrm;

  double beta = 0, best = 0;
  int m = 0;
  while (m < w.steps) {
    // t = A^T v, w = A t
    for (int i = 0; i < L; i++) w.t[i] = 0;
    for (int k = 0; k < c.n; k++) {
      const int i = c.i[k], j = c.j[k];
      const double a = c.p[k] / sqrt(w.px[i] * w.py[j]);
      w.t[j] += a * w.v[i];
      if (symmetric && i != j) w.t[i] += a * w.v[j];
    }
    for (int i = 0; i < L; i++) w.w[i] = 0;
    for (int k = 0; k < c.n; k++) {
      const int i = c.i[k], j = c.j[k];
      const double a = c.p[k] / sqrt(w.px[i] * w.py[j]);
      w.w[i] += a * w.t[j];
      if (symmetric && i != j) w.w[j] += a * w.t[i];
    }
    double alpha = 0;
    for (int i = 0; i < L; i++) alpha += w.v[i] * w.w[i];
    dot = 0;
    for (int i = 0; i < L; i++) {
      w.w[i] -= alpha * w.v[i] + beta * w.u[i];
      dot += w.w[i] * sqrt(w.px[i]);
    }
    nrm = 0;
    for (int i = 0; i < L; i++) {
      w.w[i] -= dot * sqrt(w.px[i]);
      nrm += sq(w.w[i]);
    }
    w.al[m] = alpha;
    beta = sqrt(nrm);
    w.be[m] = beta;
    m++;
    if (beta < 1e-10) break;
    if (m % 16 == 0) {
      const double now = tridiagonal_max(w.al, w.be, m);
      if (fabs(now - best) < 1e-13) break;
      best = now;
    }
    for (int i = 0; i < L; i++) {
      w.u[i] = w.v[i];
      w.v[i] = w.w[i] / beta;
    }
  }
  const double l = tridiagonal_max(w.al, w.be, m);
  return l > 0 ? sqrt(l) : 0;
}

// Adds one direction's GLCM features to `out`. With `symmetric`, cells hold i <= j and the
// mirrored cell is implied. `gl`: gray values. `Ng`: highest gray level of the whole ROI.
RC_HD void glcm_direction(const Cells& c, Arr<double> gl, int L, double Ng, bool symmetric,
                          const GlcmWork& w, Arr<double> out) {
  for (int i = 0; i < L; i++) w.px[i] = w.py[i] = 0;
  for (int k = 0; k < c.n; k++) {
    const int i = c.i[k], j = c.j[k];
    w.px[i] += c.p[k];
    w.py[j] += c.p[k];
    if (symmetric && i != j) { w.px[j] += c.p[k]; w.py[i] += c.p[k]; }
  }
  double ux = 0, uy = 0, HX = 0, HY = 0;
  for (int i = 0; i < L; i++) {
    ux += gl[i] * w.px[i];
    uy += gl[i] * w.py[i];
    HX -= xlogx(w.px[i]);
    HY -= xlogx(w.py[i]);
  }
  double ac = 0, cp = 0, cs = 0, ct = 0, contrast = 0, vx = 0, vy = 0, cov = 0, energy = 0,
         HXY = 0, HXY1 = 0, pmax = 0, davg = 0, id = 0, idn = 0, idm = 0, idmn = 0, inv = 0;
  for (int k = 0; k < c.n; k++) {
    const double p = c.p[k], a = gl[c.i[k]], b = gl[c.j[k]], d = fabs(a - b);
    const double m = symmetric && c.i[k] != c.j[k] ? 2 : 1, mp = m * p;  // cells represented
    const double s = a + b - ux - uy, s2 = s * s;
    ac += mp * a * b;
    ct += mp * s2;
    cs += mp * s2 * s;
    cp += mp * s2 * s2;
    contrast += mp * d * d;
    davg += mp * d;
    vx += m == 2 ? p * (sq(a - ux) + sq(b - ux)) : p * sq(a - ux);
    vy += m == 2 ? p * (sq(a - uy) + sq(b - uy)) : p * sq(b - uy);
    cov += mp * (a - ux) * (b - uy);
    energy += mp * p;
    HXY -= m * xlogx(p);
    HXY1 -= mp * log2(w.px[c.i[k]] * w.py[c.j[k]] + EPS);
    if (p > pmax) pmax = p;
    id += mp / (1 + d);
    idn += mp / (1 + d / Ng);
    idm += mp / (1 + d * d);
    idmn += mp / (1 + d * d / (Ng * Ng));
    if (d > 0) inv += mp / (d * d);
  }
  double dvar = 0;
  for (int k = 0; k < c.n; k++) {
    const double d = fabs(gl[c.i[k]] - gl[c.j[k]]);
    dvar += c.p[k] * (symmetric && c.i[k] != c.j[k] ? 2 : 1) * sq(d - davg);
  }
  const double sx = vx > 1e-10 ? sqrt(vx) : 0, sy = vy > 1e-10 ? sqrt(vy) : 0;
  const double div = fmax(HX, HY);
  // sum_ij px py log2(px py) = -(HX + HY), since px and py each sum to 1
  const double gain = HX + HY - HXY;
  out[F_glcm_Autocorrelation] += ac;
  out[F_glcm_ClusterProminence] += cp;
  out[F_glcm_ClusterShade] += cs;
  out[F_glcm_ClusterTendency] += ct;
  out[F_glcm_Contrast] += contrast;
  out[F_glcm_Correlation] += sx * sy == 0 ? 1 : cov / (sx * sy + EPS);
  out[F_glcm_DifferenceAverage] += davg;
  out[F_glcm_DifferenceEntropy] += grouped_entropy(c, gl, symmetric, false, w.key);
  out[F_glcm_DifferenceVariance] += dvar;
  out[F_glcm_Id] += id;
  out[F_glcm_Idm] += idm;
  out[F_glcm_Idmn] += idmn;
  out[F_glcm_Idn] += idn;
  out[F_glcm_Imc1] += div > 1e-12 ? (HXY - HXY1) / div : 0;
  out[F_glcm_Imc2] += gain > 1e-12 ? sqrt(1 - exp(-2 * gain)) : 0;
  out[F_glcm_InverseVariance] += inv;
  out[F_glcm_JointAverage] += ux;
  out[F_glcm_JointEnergy] += energy;
  out[F_glcm_JointEntropy] += HXY;
  out[F_glcm_MCC] += glcm_mcc(c, L, symmetric, w);
  out[F_glcm_MaximumProbability] += pmax;
  out[F_glcm_SumAverage] += ux + uy;
  out[F_glcm_SumEntropy] += grouped_entropy(c, gl, symmetric, true, w.key);
  out[F_glcm_SumSquares] += vx;
}
constexpr int GLCM_FIRST = F_glcm_Autocorrelation, GLCM_LAST = F_glcm_SumSquares;

// ------------------------------------------------------------------ GLRLM, GLSZM, GLDM
// These three are the same 16 statistics of a (gray level, size) matrix. A direction or kernel
// is given as cells (level, size, count).
struct SizeFeatures {
  double small, large, gln, glnn, szn, sznn, percentage, glv, szv, entropy, low, high, small_low,
      small_high, large_low, large_high;
};

// pg: one entry per level. ps: one entry per size (index = size), length `max_size` + 1.
RC_HD SizeFeatures size_features(const Cells& c, Arr<double> gl, int L, int max_size,
                                 Arr<double> pg, Arr<double> ps) {
  SizeFeatures f = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < L; i++) pg[i] = 0;
  for (int i = 0; i <= max_size; i++) ps[i] = 0;
  double N = 0, np = 0;
  for (int k = 0; k < c.n; k++) {
    const double n = c.p[k], g2 = sq(gl[c.i[k]]), s2 = sq((double)c.j[k]);
    pg[c.i[k]] += n;
    ps[c.j[k]] += n;
    N += n;
    np += n * c.j[k];
    f.small_low += n / (g2 * s2);
    f.small_high += n * g2 / s2;
    f.large_low += n * s2 / g2;
    f.large_high += n * s2 * g2;
  }
  double ug = 0, us = 0;
  for (int k = 0; k < c.n; k++) f.entropy -= xlogx(c.p[k] / N);
  for (int i = 0; i < L; i++) {
    const double g = gl[i], n = pg[i];
    f.gln += n * n;
    f.low += n / (g * g);
    f.high += n * g * g;
    ug += n / N * g;
  }
  for (int i = 0; i < L; i++) f.glv += pg[i] / N * sq(gl[i] - ug);
  for (int s = 1; s <= max_size; s++) {
    const double n = ps[s];
    if (n == 0) continue;
    f.szn += n * n;
    f.small += n / sq((double)s);
    f.large += n * sq((double)s);
    us += n / N * s;
  }
  for (int s = 1; s <= max_size; s++) f.szv += ps[s] / N * sq(s - us);
  f.glnn = f.gln / (N * N); f.sznn = f.szn / (N * N);
  f.gln /= N; f.szn /= N; f.small /= N; f.large /= N; f.low /= N; f.high /= N;
  f.small_low /= N; f.small_high /= N; f.large_low /= N; f.large_high /= N;
  f.percentage = N / np;
  return f;
}

RC_HD void glrlm_add(const SizeFeatures& f, Arr<double> out) {
  out[F_glrlm_GrayLevelNonUniformity] += f.gln;
  out[F_glrlm_GrayLevelNonUniformityNormalized] += f.glnn;
  out[F_glrlm_GrayLevelVariance] += f.glv;
  out[F_glrlm_HighGrayLevelRunEmphasis] += f.high;
  out[F_glrlm_LongRunEmphasis] += f.large;
  out[F_glrlm_LongRunHighGrayLevelEmphasis] += f.large_high;
  out[F_glrlm_LongRunLowGrayLevelEmphasis] += f.large_low;
  out[F_glrlm_LowGrayLevelRunEmphasis] += f.low;
  out[F_glrlm_RunEntropy] += f.entropy;
  out[F_glrlm_RunLengthNonUniformity] += f.szn;
  out[F_glrlm_RunLengthNonUniformityNormalized] += f.sznn;
  out[F_glrlm_RunPercentage] += f.percentage;
  out[F_glrlm_RunVariance] += f.szv;
  out[F_glrlm_ShortRunEmphasis] += f.small;
  out[F_glrlm_ShortRunHighGrayLevelEmphasis] += f.small_high;
  out[F_glrlm_ShortRunLowGrayLevelEmphasis] += f.small_low;
}
constexpr int GLRLM_FIRST = F_glrlm_GrayLevelNonUniformity,
              GLRLM_LAST = F_glrlm_ShortRunLowGrayLevelEmphasis;

RC_HD void glszm_set(const SizeFeatures& f, Arr<double> out) {
  out[F_glszm_GrayLevelNonUniformity] = f.gln;
  out[F_glszm_GrayLevelNonUniformityNormalized] = f.glnn;
  out[F_glszm_GrayLevelVariance] = f.glv;
  out[F_glszm_HighGrayLevelZoneEmphasis] = f.high;
  out[F_glszm_LargeAreaEmphasis] = f.large;
  out[F_glszm_LargeAreaHighGrayLevelEmphasis] = f.large_high;
  out[F_glszm_LargeAreaLowGrayLevelEmphasis] = f.large_low;
  out[F_glszm_LowGrayLevelZoneEmphasis] = f.low;
  out[F_glszm_SizeZoneNonUniformity] = f.szn;
  out[F_glszm_SizeZoneNonUniformityNormalized] = f.sznn;
  out[F_glszm_SmallAreaEmphasis] = f.small;
  out[F_glszm_SmallAreaHighGrayLevelEmphasis] = f.small_high;
  out[F_glszm_SmallAreaLowGrayLevelEmphasis] = f.small_low;
  out[F_glszm_ZoneEntropy] = f.entropy;
  out[F_glszm_ZonePercentage] = f.percentage;
  out[F_glszm_ZoneVariance] = f.szv;
}

RC_HD void gldm_set(const SizeFeatures& f, Arr<double> out) {
  out[F_gldm_DependenceEntropy] = f.entropy;
  out[F_gldm_DependenceNonUniformity] = f.szn;
  out[F_gldm_DependenceNonUniformityNormalized] = f.sznn;
  out[F_gldm_DependenceVariance] = f.szv;
  out[F_gldm_GrayLevelNonUniformity] = f.gln;
  out[F_gldm_GrayLevelVariance] = f.glv;
  out[F_gldm_HighGrayLevelEmphasis] = f.high;
  out[F_gldm_LargeDependenceEmphasis] = f.large;
  out[F_gldm_LargeDependenceHighGrayLevelEmphasis] = f.large_high;
  out[F_gldm_LargeDependenceLowGrayLevelEmphasis] = f.large_low;
  out[F_gldm_LowGrayLevelEmphasis] = f.low;
  out[F_gldm_SmallDependenceEmphasis] = f.small;
  out[F_gldm_SmallDependenceHighGrayLevelEmphasis] = f.small_high;
  out[F_gldm_SmallDependenceLowGrayLevelEmphasis] = f.small_low;
}

// ------------------------------------------------------------------ NGTDM
// n: voxels per level; s: summed |level - mean of neighbours| per level.
RC_HD void ngtdm(Arr<double> gl, Arr<double> n, Arr<double> s, int L, Arr<double> out) {
  double N = 0, ss = 0, ps = 0;
  int present = 0;
  for (int i = 0; i < L; i++) {
    N += n[i];
    ss += s[i];
    present += n[i] > 0;
  }
  for (int i = 0; i < L; i++) ps += n[i] / N * s[i];
  double contrast = 0, absdiff = 0, complexity = 0, strength = 0;
  for (int i = 0; i < L; i++) {
    if (n[i] == 0) continue;
    const double pi = n[i] / N, ipi = gl[i] * pi;
    for (int j = 0; j < i; j++) {  // every term is symmetric: count each pair twice
      if (n[j] == 0) continue;
      const double pj = n[j] / N, jpj = gl[j] * pj, d = fabs(gl[i] - gl[j]);
      contrast += 2 * pi * pj * d * d;
      absdiff += 2 * fabs(ipi - jpj);
      complexity += 2 * d * (pi * s[i] + pj * s[j]) / (pi + pj);
      strength += 2 * (pi + pj) * d * d;
    }
  }
  const double div = (double)present * (present - 1);
  out[F_ngtdm_Busyness] = absdiff != 0 ? ps / absdiff : 0;
  out[F_ngtdm_Coarseness] = ps != 0 ? 1 / ps : 1e6;
  out[F_ngtdm_Complexity] = complexity / N;
  out[F_ngtdm_Contrast] = div != 0 ? contrast * ss / N / div : 0;
  out[F_ngtdm_Strength] = ss != 0 ? strength / ss : 0;
}

}  // namespace rc
