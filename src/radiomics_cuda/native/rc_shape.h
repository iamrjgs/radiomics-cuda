// Shape features from the ROI surface mesh. Host only: they need one pass over the surface.
// Same mesh as PyRadiomics (marching cubes with vertices at edge midpoints).
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "shape_tables.h"

namespace rc {

namespace detail {
struct P2 { long a, b; };
inline long cross(P2 o, P2 p, P2 q) { return (p.a - o.a) * (q.b - o.b) - (p.b - o.b) * (q.a - o.a); }
// Only convex hull vertices can be an end of the longest distance. Integer coordinates: exact.
inline std::vector<P2> hull(std::vector<P2> v) {
  std::sort(v.begin(), v.end(), [](P2 x, P2 y) { return x.a != y.a ? x.a < y.a : x.b < y.b; });
  v.erase(std::unique(v.begin(), v.end(), [](P2 x, P2 y) { return x.a == y.a && x.b == y.b; }), v.end());
  if (v.size() < 3) return v;
  std::vector<P2> h(2 * v.size());
  size_t k = 0;
  for (size_t i = 0; i < v.size(); i++) {
    while (k >= 2 && cross(h[k - 2], h[k - 1], v[i]) <= 0) k--;
    h[k++] = v[i];
  }
  for (size_t i = v.size() - 1, t = k + 1; i-- > 0;) {
    while (k >= t && cross(h[k - 2], h[k - 1], v[i]) <= 0) k--;
    h[k++] = v[i];
  }
  h.resize(k - 1);
  return h;
}
inline double widest2(const std::vector<P2>& h, double sa, double sb) {
  double best = 0;
  for (size_t i = 0; i < h.size(); i++)
    for (size_t j = 0; j < i; j++) {
      const double x = (h[i].a - h[j].a) * 0.5 * sa, y = (h[i].b - h[j].b) * 0.5 * sb;
      best = std::max(best, x * x + y * y);
    }
  return best;
}
}  // namespace detail

// mask must have a border of zeros. out: volume, area, diameters (slice, column, row, 3D)
inline void shape3d(const unsigned char* mask, int nz, int ny, int nx, const double* sp, double* out) {
  using namespace detail;
  static const int C[8][3] = {{0,0,0},{0,0,1},{0,1,1},{0,1,0},{1,0,0},{1,0,1},{1,1,1},{1,1,0}};
  static const double E[12][3] = {{0,0,.5},{0,.5,1},{0,1,.5},{0,.5,0},{1,0,.5},{1,.5,1},{1,1,.5},
                                  {1,.5,0},{.5,0,0},{.5,0,1},{.5,1,1},{.5,1,0}};
  const long sy = nx, sz = (long)ny * nx;
  // Area and signed volume of each of the 128 cube types, relative to the cube
  double area[128] = {0};
  for (int t = 0; t < 128; t++)
    for (int k = 0; TRI_TABLE[t][k] >= 0; k += 3) {
      double u[3], v[3];
      for (int d = 0; d < 3; d++) {
        u[d] = (E[TRI_TABLE[t][k]][d] - E[TRI_TABLE[t][k + 2]][d]) * sp[d];
        v[d] = (E[TRI_TABLE[t][k + 1]][d] - E[TRI_TABLE[t][k + 2]][d]) * sp[d];
      }
      const double x = u[1]*v[2] - v[1]*u[2], y = u[2]*v[0] - v[2]*u[0], z = u[0]*v[1] - v[0]*u[1];
      area[t] += 0.5 * std::sqrt(x*x + y*y + z*z);
    }
  double S = 0, V = 0;
#pragma omp parallel for reduction(+ : S, V)
  for (int z = 0; z < nz - 1; z++)
    for (int y = 0; y < ny - 1; y++)
      for (int x = 0; x < nx - 1; x++) {
        const unsigned char* m = mask + z * sz + y * sy + x;
        int t = 0;
        for (int c = 0; c < 8; c++) if (m[C[c][0] * sz + C[c][1] * sy + C[c][2]]) t |= 1 << c;
        double sign = 1;
        if (t & 0x80) { t ^= 0xff; sign = -1; }
        if (t == 0) continue;
        S += area[t];
        for (int k = 0; TRI_TABLE[t][k] >= 0; k += 3) {
          double p[3][3];
          for (int q = 0; q < 3; q++) {
            const double* e = E[TRI_TABLE[t][k + q]];
            p[q][0] = (z + e[0]) * sp[0]; p[q][1] = (y + e[1]) * sp[1]; p[q][2] = (x + e[2]) * sp[2];
          }
          V += sign * ((p[0][1]*p[1][2] - p[1][1]*p[0][2]) * p[2][0] +
                       (p[0][2]*p[1][0] - p[1][2]*p[0][0]) * p[2][1] +
                       (p[0][0]*p[1][1] - p[1][0]*p[0][1]) * p[2][2]);
        }
      }
  out[0] = V / 6;
  out[1] = S;

  // Mesh vertices sit halfway between an inside and an outside voxel. In half-voxel units they
  // are integers. Group them by plane along each axis and keep only hull vertices.
  std::vector<std::vector<P2>> byz(2 * nz), byy(2 * ny), byx(2 * nx);
  auto add = [&](long z, long y, long x) {
    byz[z].push_back({y, x}); byy[y].push_back({z, x}); byx[x].push_back({z, y});
  };
  for (int z = 0; z < nz; z++)
    for (int y = 0; y < ny; y++)
      for (int x = 0; x < nx; x++) {
        const unsigned char* m = mask + z * sz + y * sy + x;
        if (z + 1 < nz && !m[0] != !m[sz]) add(2 * z + 1, 2 * y, 2 * x);
        if (y + 1 < ny && !m[0] != !m[sy]) add(2 * z, 2 * y + 1, 2 * x);
        if (x + 1 < nx && !m[0] != !m[1]) add(2 * z, 2 * y, 2 * x + 1);
      }
  double d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  for (auto& v : byz) { v = hull(v); d0 = std::max(d0, widest2(v, sp[1], sp[2])); }
  for (auto& v : byy) d1 = std::max(d1, widest2(hull(v), sp[0], sp[2]));
  for (auto& v : byx) d2 = std::max(d2, widest2(hull(v), sp[0], sp[1]));
#pragma omp parallel for schedule(dynamic) reduction(max : d3)
  for (int i = 0; i < 2 * nz; i++)
    for (int j = 0; j <= i; j++) {
      const double dz = (i - j) * 0.5 * sp[0];
      for (const P2& p : byz[i])
        for (const P2& q : byz[j]) {
          const double y = (p.a - q.a) * 0.5 * sp[1], x = (p.b - q.b) * 0.5 * sp[2];
          const double s = dz * dz + y * y + x * x;
          if (s > d3) d3 = s;
        }
    }
  out[2] = std::sqrt(d0); out[3] = std::sqrt(d1); out[4] = std::sqrt(d2); out[5] = std::sqrt(d3);
}

// out: perimeter, surface, diameter
inline void shape2d(const unsigned char* mask, int ny, int nx, const double* sp, double* out) {
  using namespace detail;
  static const signed char T[16][5] = {{-1,-1,-1,-1,-1},{3,0,-1,-1,-1},{0,1,-1,-1,-1},{3,1,-1,-1,-1},
    {1,2,-1,-1,-1},{1,2,3,0,-1},{0,2,-1,-1,-1},{3,2,-1,-1,-1},{2,3,-1,-1,-1},{2,0,-1,-1,-1},
    {0,1,2,3,-1},{2,1,-1,-1,-1},{1,3,-1,-1,-1},{1,0,-1,-1,-1},{0,3,-1,-1,-1},{-1,-1,-1,-1,-1}};
  static const double E[4][2] = {{0,.5},{.5,1},{1,.5},{.5,0}};
  double per = 0, sur = 0;
  std::vector<P2> pts;
  for (int y = 0; y < ny - 1; y++)
    for (int x = 0; x < nx - 1; x++) {
      const unsigned char* m = mask + (long)y * nx + x;
      const int t = (m[0] ? 1 : 0) | (m[1] ? 2 : 0) | (m[nx + 1] ? 4 : 0) | (m[nx] ? 8 : 0);
      for (int k = 0; T[t][k] >= 0; k += 2) {
        const double *e = E[T[t][k]], *f = E[T[t][k + 1]];
        const double ay = (y + e[0]) * sp[0], ax = (x + e[1]) * sp[1];
        const double by = (y + f[0]) * sp[0], bx = (x + f[1]) * sp[1];
        sur += ay * bx - by * ax;
        per += std::sqrt((ay - by) * (ay - by) + (ax - bx) * (ax - bx));
        for (int q = 0; q < 2; q++) {
          const double* g = q ? f : e;
          pts.push_back({2 * y + (long)(2 * g[0]), 2 * x + (long)(2 * g[1])});
        }
      }
    }
  out[0] = per;
  out[1] = sur / 2;
  out[2] = std::sqrt(widest2(hull(pts), sp[0], sp[1]));
}

}  // namespace rc
