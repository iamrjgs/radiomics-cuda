// Whole-ROI features. Building the matrices visits every voxel and is done per backend; turning
// matrices into features is cheap and always runs on the host, here.
#pragma once
#include <vector>

#include "rc_core.h"

namespace rc {

struct SegmentParams {
  const int* lv;             // level index per voxel, -1 outside the ROI
  int nz, ny, nx;
  int L;                     // distinct gray levels
  const double* gl;          // their gray values, ascending
  double Ng;
  int classes, symmetric, gldm_a;
  const Vec3* pairs; int n_pairs;
  const Vec3* lines; int n_lines;
  const Vec3* around; int n_around;
  const Vec3* touch; int n_touch;    // both ways; the first half is one-way
  const double* w_glcm;      // per direction, or null: average over directions
  const double* w_glrlm;
};

struct SegmentMatrices {
  int max_run = 0;
  std::vector<uint32_t> glcm;                // [direction][i][j], one-way pairs
  std::vector<uint32_t> glrlm;               // [direction][level][length-1]
  std::vector<unsigned char> glrlm_used;     // [direction]
  std::vector<uint32_t> gldm;                // [level][dependence-1]
  std::vector<uint32_t> ngtdm_n;             // [level]
  std::vector<double> ngtdm_s;               // [level]
  std::vector<uint64_t> zones;               // (level << 32) | size, one per zone

  void allocate(const SegmentParams& P) {
    const size_t L = P.L;
    max_run = P.nz > P.ny ? P.nz : P.ny;
    if (P.nx > max_run) max_run = P.nx;
    if (P.classes & GLCM) glcm.assign(L * L * P.n_pairs, 0);
    if (P.classes & GLRLM) {
      glrlm.assign(L * max_run * P.n_lines, 0);
      glrlm_used.assign(P.n_lines, 0);
    }
    if (P.classes & GLDM) gldm.assign(L * (P.n_around + 1), 0);
    if (P.classes & NGTDM) { ngtdm_n.assign(L, 0); ngtdm_s.assign(L, 0.0); }
  }
};

namespace detail {

struct Buf {  // plain host arrays behind the Arr interface
  std::vector<double> d[13];
  std::vector<int> i, j;
  std::vector<uint64_t> key;
  Arr<double> arr(int k, size_t n) {
    if (d[k].size() < n) d[k].resize(n);
    return make_arr(d[k].data());
  }
};

// Dense matrix -> cells
template <class Get>
Cells to_cells(Buf& b, int rows, int cols, int col_offset, Get get) {
  b.i.clear(); b.j.clear(); b.d[0].clear();
  for (int i = 0; i < rows; i++)
    for (int j = 0; j < cols; j++) {
      const double v = get(i, j);
      if (v > 0) { b.i.push_back(i); b.j.push_back(j + col_offset); b.d[0].push_back(v); }
    }
  return Cells{make_arr(b.i.data()), make_arr(b.j.data()), make_arr(b.d[0].data()), (int)b.i.size()};
}

inline SizeFeatures sized(Buf& b, const Cells& c, Arr<double> gl, int L) {
  int top = 1;
  for (int k = 0; k < c.n; k++) if (c.j[k] > top) top = c.j[k];
  return size_features(c, gl, L, top, b.arr(1, L), b.arr(2, (size_t)top + 1),
                       Tables{nullptr, nullptr});
}

}  // namespace detail

inline void segment_features(const SegmentParams& P, SegmentMatrices& M, double* out_) {
  using namespace detail;
  Arr<double> out = make_arr(out_);
  Arr<double> gl = make_arr(const_cast<double*>(P.gl));
  const int L = P.L;

  if (P.classes & GLCM) {
    const int nd = P.w_glcm ? 1 : P.n_pairs;
    std::vector<std::vector<double>> part(nd, std::vector<double>(N_MAP_FEATURES, 0.0));
    std::vector<char> ok(nd, 0);
#pragma omp parallel for schedule(dynamic)
    for (int d = 0; d < nd; d++) {
      Buf b;
      auto count = [&](int i, int j) -> double {
        if (!P.w_glcm) return M.glcm[((size_t)d * L + i) * L + j];
        double s = 0;
        for (int a = 0; a < P.n_pairs; a++) s += P.w_glcm[a] * M.glcm[((size_t)a * L + i) * L + j];
        return s;
      };
      // Symmetric matrices keep i <= j only; see glcm_direction
      Cells c = to_cells(b, L, L, 0, [&](int i, int j) -> double {
        if (!P.symmetric) return count(i, j);
        return i > j ? 0 : i == j ? 2 * count(i, i) : count(i, j) + count(j, i);
      });
      if (c.n == 0) continue;
      double total = 0;
      for (int k = 0; k < c.n; k++) total += c.p[k] * (P.symmetric && c.i[k] != c.j[k] ? 2 : 1);
      for (int k = 0; k < c.n; k++) c.p[k] /= total;
      b.key.resize(c.n);
      const int steps = L < 300 ? L + 20 : 600;
      const double span = 2 * (P.gl[L - 1] - P.gl[0]) + 1;
      const int n_hist = span < 1e7 ? (int)span : 0;
      GlcmWork w = {b.arr(1, L), b.arr(2, L), b.arr(3, L), b.arr(4, L), b.arr(5, L), b.arr(6, L),
                    b.arr(7, L), b.arr(8, L), b.arr(3, L), b.arr(9, c.n), b.arr(10, steps),
                    b.arr(11, steps), b.arr(12, n_hist), make_arr(b.key.data()), steps, n_hist,
                    false};
      glcm_direction(c, gl, L, P.Ng, P.symmetric != 0, w, Tables{nullptr, nullptr}, 1,
                     make_arr(part[d].data()));
      ok[d] = 1;
    }
    int used = 0;
    for (int d = 0; d < nd; d++) used += ok[d];
    for (int f = GLCM_FIRST; f <= GLCM_LAST; f++) {
      double s = 0;
      for (int d = 0; d < nd; d++) if (ok[d]) s += part[d][f];
      out[f] = used ? s / used : RC_NAN;
    }
    if (used && L == 1) out[F_glcm_MCC] = 1;
  }

  Buf b;
  if (P.classes & GLRLM) {
    for (int f = GLRLM_FIRST; f <= GLRLM_LAST; f++) out[f] = 0;
    const int R = M.max_run, nd = P.w_glrlm ? 1 : P.n_lines;
    int used = 0;
    for (int d = 0; d < nd; d++) {
      Cells c = to_cells(b, L, R, 1, [&](int i, int j) -> double {
        if (!P.w_glrlm) return M.glrlm_used[d] ? M.glrlm[((size_t)d * L + i) * R + j] : 0;
        double s = 0;
        for (int a = 0; a < P.n_lines; a++)
          if (M.glrlm_used[a]) s += P.w_glrlm[a] * M.glrlm[((size_t)a * L + i) * R + j];
        return s;
      });
      if (c.n == 0) continue;
      glrlm_add(sized(b, c, gl, L), out);
      used++;
    }
    for (int f = GLRLM_FIRST; f <= GLRLM_LAST; f++) out[f] = used ? out[f] / used : RC_NAN;
  }
  if (P.classes & GLDM) {
    const int D = P.n_around + 1;
    Cells c = to_cells(b, L, D, 1, [&](int i, int j) -> double { return M.gldm[(size_t)i * D + j]; });
    gldm_set(sized(b, c, gl, L), out);
  }
  if (P.classes & GLSZM) {
    std::sort(M.zones.begin(), M.zones.end());
    b.i.clear(); b.j.clear(); b.d[0].clear();
    for (size_t k = 0; k < M.zones.size();) {
      size_t e = k + 1;
      while (e < M.zones.size() && M.zones[e] == M.zones[k]) e++;
      b.i.push_back((int)(M.zones[k] >> 32));
      b.j.push_back((int)(uint32_t)M.zones[k]);
      b.d[0].push_back((double)(e - k));
      k = e;
    }
    Cells c = {make_arr(b.i.data()), make_arr(b.j.data()), make_arr(b.d[0].data()), (int)b.i.size()};
    glszm_set(sized(b, c, gl, L), out);
  }
  if (P.classes & NGTDM) {
    Arr<double> n = b.arr(3, L);
    for (int i = 0; i < L; i++) n[i] = M.ngtdm_n[i];
    ngtdm(gl, n, make_arr(M.ngtdm_s.data()), L, out);
  }
}

}  // namespace rc
