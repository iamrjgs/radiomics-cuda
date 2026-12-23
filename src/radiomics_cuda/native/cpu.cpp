// CPU backend: OpenMP over voxels (maps) or over directions and voxels (whole-ROI matrices).
#include "rc_api.h"
#include "rc_shape.h"

using namespace rc;

#include "rc_host.inl"

int rc_device_count() { return 1; }
const char* rc_error() { return ""; }
void rc_map_stats(double out[8]) { std::fill(out, out + 8, 0.0); }

int rc_maps(const MapParams* host, const int* coords, long n, const int* slot, double* out) {
  MapParams P = *host;
  const MapTables tab(P);
  P.tab = {tab.log2n.data(), tab.inv.empty() ? nullptr : tab.inv.data()};
  P.skip_mcc = 0;
  const size_t volume = (size_t)P.nz * P.ny * P.nx;
#pragma omp parallel
  {
    std::vector<double> scratch(map_scratch_bytes(P.radius, P.flat_axis) / 8 + 1);
    double f[N_MAP_FEATURES];
#pragma omp for schedule(dynamic, 64)
    for (long v = 0; v < n; v++) {
      const Vec3 c = {coords[3 * v], coords[3 * v + 1], coords[3 * v + 2]};
      voxel_features(P, c, Arena{(char*)scratch.data(), 1, 0, 0}, make_arr(f));
      const size_t at = ((size_t)c.z * P.ny + c.y) * P.nx + c.x;
      for (int k = 0; k < N_MAP_FEATURES; k++)
        if (slot[k] >= 0) out[slot[k] * volume + at] = f[k];
    }
  }
  return 0;
}

namespace {

struct Grid {
  const SegmentParams& P;
  // Level at (z,y,x), or -1 outside the image or ROI
  int at(int z, int y, int x) const {
    if (z < 0 || z >= P.nz || y < 0 || y >= P.ny || x < 0 || x >= P.nx) return -1;
    return P.lv[((size_t)z * P.ny + y) * P.nx + x];
  }
};

template <class F>
void each_voxel(const SegmentParams& P, int z, F f) {
  const int* lv = P.lv + (size_t)z * P.ny * P.nx;
  for (int y = 0; y < P.ny; y++)
    for (int x = 0; x < P.nx; x++, lv++)
      if (*lv >= 0) f(y, x, *lv);
}

}  // namespace

int rc_segment(const SegmentParams* p, double* out) {
  const SegmentParams& P = *p;
  const Grid G = {P};
  SegmentMatrices M;
  M.allocate(P);
  const size_t L = P.L, R = M.max_run;

  if (P.classes & GLCM)
#pragma omp parallel for schedule(dynamic)
    for (int d = 0; d < P.n_pairs; d++) {
      uint32_t* m = &M.glcm[d * L * L];
      const Vec3 o = P.pairs[d];
      for (int z = 0; z < P.nz; z++)
        each_voxel(P, z, [&](int y, int x, int i) {
          const int j = G.at(z + o.z, y + o.y, x + o.x);
          if (j >= 0) m[i * L + j]++;
        });
    }

  if (P.classes & GLRLM)
#pragma omp parallel for schedule(dynamic)
    for (int d = 0; d < P.n_lines; d++) {
      uint32_t* m = &M.glrlm[d * L * R];
      const Vec3 o = P.lines[d];
      bool line = false;
      for (int z = 0; z < P.nz; z++)
        each_voxel(P, z, [&](int y, int x, int i) {
          if (G.at(z - o.z, y - o.y, x - o.x) == i) return;
          int len = 1, a = z + o.z, b = y + o.y, c = x + o.x;
          while (G.at(a, b, c) == i) { len++; a += o.z; b += o.y; c += o.x; }
          m[i * R + len - 1]++;
          if (len > 1) line = true;
          while (!line && a >= 0 && a < P.nz && b >= 0 && b < P.ny && c >= 0 && c < P.nx) {
            if (G.at(a, b, c) >= 0) line = true;
            a += o.z; b += o.y; c += o.x;
          }
        });
      M.glrlm_used[d] = line;
    }

  if (P.classes & (GLDM | NGTDM)) {
    const size_t D = P.n_around + 1;
#pragma omp parallel
    {
      std::vector<uint32_t> dep(P.classes & GLDM ? L * D : 0), cnt(L);
      std::vector<double> dif(L);
#pragma omp for schedule(static)
      for (int z = 0; z < P.nz; z++)
        each_voxel(P, z, [&](int y, int x, int i) {
          int k = 0, near = 0;
          double sum = 0;
          for (int d = 0; d < P.n_around; d++) {
            const int j = G.at(z + P.around[d].z, y + P.around[d].y, x + P.around[d].x);
            if (j < 0) continue;
            near++;
            sum += P.gl[j];
            if (fabs(P.gl[i] - P.gl[j]) <= P.gldm_a) k++;
          }
          if (!dep.empty()) dep[i * D + k]++;
          cnt[i]++;
          if (near) dif[i] += fabs(P.gl[i] - sum / near);
        });
#pragma omp critical
      {
        for (size_t k = 0; k < dep.size(); k++) M.gldm[k] += dep[k];
        if (P.classes & NGTDM)
          for (size_t k = 0; k < L; k++) { M.ngtdm_n[k] += cnt[k]; M.ngtdm_s[k] += dif[k]; }
      }
    }
  }

  if (P.classes & GLSZM) {
    const size_t n = (size_t)P.nz * P.ny * P.nx;
    std::vector<int> lv(P.lv, P.lv + n);
    std::vector<size_t> stack;
    for (size_t s = 0; s < n; s++) {
      const int g = lv[s];
      if (g < 0) continue;
      uint32_t size = 0;
      stack.push_back(s);
      lv[s] = -1;
      while (!stack.empty()) {
        const size_t q = stack.back();
        stack.pop_back();
        size++;
        const int z = (int)(q / ((size_t)P.ny * P.nx)), y = (int)(q / P.nx % P.ny), x = (int)(q % P.nx);
        for (int d = 0; d < P.n_touch; d++) {
          const int a = z + P.touch[d].z, b = y + P.touch[d].y, c = x + P.touch[d].x;
          if (a < 0 || a >= P.nz || b < 0 || b >= P.ny || c < 0 || c >= P.nx) continue;
          const size_t t = ((size_t)a * P.ny + b) * P.nx + c;
          if (lv[t] == g) { lv[t] = -1; stack.push_back(t); }
        }
      }
      M.zones.push_back(((uint64_t)g << 32) | size);
    }
  }
  segment_features(P, M, out);
  return 0;
}
