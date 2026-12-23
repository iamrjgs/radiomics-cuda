// All 93 map features of ONE voxel. The CPU calls this in an OpenMP loop, the GPU runs it as one
// thread per voxel. It reads the image, writes only its own slot of `out`, and shares nothing
// with other voxels, so voxels can be computed in any order or all at once.
#pragma once
#include "rc_core.h"

namespace rc {

struct MapParams {
  const double* image;       // (z, y, x)
  const int* levels;         // gray level per voxel, >= 1 where usable
  const unsigned char* use;  // voxels that count inside a kernel
  int nz, ny, nx;
  int radius;
  int flat_axis;             // force2D: this axis is not extended; -1 for 3D
  int classes;
  int symmetric;
  int gldm_a;
  int n_levels;              // distinct gray levels in the whole ROI
  double Ng;                 // highest gray level in the whole ROI
  double shift, voxel_volume;
  const Vec3* pairs; int n_pairs;    // GLCM offsets, one per direction
  const Vec3* lines; int n_lines;    // GLRLM unit steps, one per direction
  const Vec3* around; int n_around;  // GLDM and NGTDM neighbours, both ways
  const Vec3* touch; int n_touch;    // GLSZM neighbours, both ways, distance 1
};

RC_HD int lanczos_steps(int n) { return n < 40 ? n + 8 : (n < 160 ? n : 160); }

// Bytes of scratch per voxel. Must follow the take() calls below.
RC_HD size_t map_scratch_bytes(int radius, int flat_axis) {
  const size_t w = 2 * radius + 1, n = flat_axis < 0 ? w * w * w : w * w, m = lanczos_steps((int)n);
  return (12 * n + 2 + 2 * m) * 8 + (4 * n) * 4;
}

RC_HD void voxel_features(const MapParams& P, Vec3 c, Arena mem, Arr<double> out) {
  const int r = P.radius;
  const int rz = P.flat_axis == 0 ? 0 : r, ry = P.flat_axis == 1 ? 0 : r,
            rx = P.flat_axis == 2 ? 0 : r;
  // Kernel window, clipped to the image
  const int z0 = c.z - rz > 0 ? c.z - rz : 0, z1 = c.z + rz < P.nz ? c.z + rz : P.nz - 1;
  const int y0 = c.y - ry > 0 ? c.y - ry : 0, y1 = c.y + ry < P.ny ? c.y + ry : P.ny - 1;
  const int x0 = c.x - rx > 0 ? c.x - rx : 0, x1 = c.x + rx < P.nx ? c.x + rx : P.nx - 1;
  const int wz = z1 - z0 + 1, wy = y1 - y0 + 1, wx = x1 - x0 + 1, W = wz * wy * wx;
  const int full = (2 * rz + 1) * (2 * ry + 1) * (2 * rx + 1), steps = lanczos_steps(full);

  // 8-byte arrays first, so everything stays aligned
  Arr<uint64_t> key = mem.take<uint64_t>(full);
  Arr<double> val = mem.take<double>(full), gl = mem.take<double>(full);
  Arr<double> cp = mem.take<double>(full), a1 = mem.take<double>(full),
              a2 = mem.take<double>(full + 1), a3 = mem.take<double>(full),
              a4 = mem.take<double>(full), a5 = mem.take<double>(full),
              a6 = mem.take<double>(full), a7 = mem.take<double>(full + 1),
              a8 = mem.take<double>(full);
  Arr<double> al = mem.take<double>(steps), be = mem.take<double>(steps);
  Arr<int> lv = mem.take<int>(full), ci = mem.take<int>(full), cj = mem.take<int>(full),
           stack = mem.take<int>(full);

#ifdef RC_DEBUG
  if (mem.used != map_scratch_bytes(P.radius, P.flat_axis)) __builtin_trap();
#endif

  // ---- 1. Load the window once; everything below works on this local copy
  int n = 0;
  for (int z = 0, q = 0; z < wz; z++)
    for (int y = 0; y < wy; y++)
      for (int x = 0; x < wx; x++, q++) {
        const size_t i = ((size_t)(z + z0) * P.ny + (y + y0)) * P.nx + (x + x0);
        if (P.use[i]) {
          key[n] = ((uint64_t)(uint32_t)P.levels[i] << 32) | (uint32_t)q;
          val[n] = P.image[i];
          n++;
        } else {
          lv[q] = -1;
        }
      }
  for (int f = 0; f < N_MAP_FEATURES; f++) out[f] = 0;
  if (n == 0) {
    for (int f = 0; f < N_MAP_FEATURES; f++) out[f] = RC_NAN;
    return;
  }

  // ---- 2. Renumber the gray levels that occur here as 0..L-1 (a5 = voxels per level)
  sort_asc(key, n);
  int L = 0;
  for (int k = 0; k < n; k++) {
    const uint32_t g = (uint32_t)(key[k] >> 32);
    if (k == 0 || g != (uint32_t)(key[k - 1] >> 32)) {
      gl[L] = g;
      a5[L] = 0;
      L++;
    }
    a5[L - 1] += 1;
    lv[(int)(uint32_t)key[k]] = L - 1;
  }

  if (P.classes & FIRSTORDER) {
    sort_asc(val, n);
    firstorder(val, n, a5, L, P.shift, P.voxel_volume, out);
  }

  // Index of the window voxel at (z,y,x)+d, or -1 when outside the window or not usable
#define RC_AT(Z, Y, X)                                                                       \
  (((Z) < 0 || (Z) >= wz || (Y) < 0 || (Y) >= wy || (X) < 0 || (X) >= wx) ? -1               \
       : (lv[((Z)*wy + (Y)) * wx + (X)] < 0 ? -1 : ((Z)*wy + (Y)) * wx + (X)))

  // ---- 3. GLCM: per direction, list the pairs, sort, merge equal ones into cells
  if (P.classes & GLCM) {
    const GlcmWork work = {a1, a2, a3, a4, a6, a8, al, be, key, steps};
    int used = 0;
    for (int d = 0; d < P.n_pairs; d++) {
      const Vec3 o = P.pairs[d];
      int m = 0;
      for (int q = 0; q < W; q++) {
        if (lv[q] < 0) continue;
        const int z = q / (wy * wx), y = q / wx % wy, x = q % wx;
        const int t = RC_AT(z + o.z, y + o.y, x + o.x);
        if (t < 0) continue;
        int i = lv[q], j = lv[t];
        if (P.symmetric && i > j) { const int s = i; i = j; j = s; }
        key[m++] = (uint64_t)i * L + j;
      }
      if (m == 0) continue;  // direction without pairs: left out of the average
      sort_asc(key, m);
      Cells cells = {ci, cj, cp, 0};
      for (int k = 0; k < m;) {
        int e = k + 1;
        while (e < m && key[e] == key[k]) e++;
        const int i = (int)(key[k] / L), j = (int)(key[k] % L);
        ci[cells.n] = i;
        cj[cells.n] = j;
        cp[cells.n] = (P.symmetric && i != j ? 0.5 : 1.0) * (e - k) / m;
        cells.n++;
        k = e;
      }
      glcm_direction(cells, gl, L, P.Ng, P.symmetric != 0, work, out);
      used++;
    }
    for (int f = GLCM_FIRST; f <= GLCM_LAST; f++) out[f] = used ? out[f] / used : RC_NAN;
    if (used && P.n_levels == 1) out[F_glcm_MCC] = 1;  // PyRadiomics' value for a flat ROI
  }

  // ---- 4. GLRLM: a run starts where the previous voxel on the line has another level
  if (P.classes & GLRLM) {
    int used = 0;
    for (int d = 0; d < P.n_lines; d++) {
      const Vec3 o = P.lines[d];
      int m = 0;
      bool line = false;  // does any line hold two or more ROI voxels?
      for (int q = 0; q < W; q++) {
        if (lv[q] < 0) continue;
        int z = q / (wy * wx), y = q / wx % wy, x = q % wx;
        const int before = RC_AT(z - o.z, y - o.y, x - o.x);
        if (before >= 0 && lv[before] == lv[q]) continue;
        int len = 1, t;
        for (;;) {
          z += o.z; y += o.y; x += o.x;
          t = RC_AT(z, y, x);
          if (t < 0 || lv[t] != lv[q]) break;
          len++;
        }
        if (len > 1 || t >= 0) line = true;
        while (!line && z >= 0 && z < wz && y >= 0 && y < wy && x >= 0 && x < wx) {
          if (RC_AT(z, y, x) >= 0) line = true;
          z += o.z; y += o.y; x += o.x;
        }
        key[m++] = ((uint64_t)lv[q] << 32) | (uint32_t)len;
      }
      if (!line) continue;  // PyRadiomics drops such directions
      sort_asc(key, m);
      Cells cells = {ci, cj, cp, 0};
      int longest = 1;
      for (int k = 0; k < m;) {
        int e = k + 1;
        while (e < m && key[e] == key[k]) e++;
        ci[cells.n] = (int)(key[k] >> 32);
        cj[cells.n] = (int)(uint32_t)key[k];
        if (cj[cells.n] > longest) longest = cj[cells.n];
        cp[cells.n] = e - k;
        cells.n++;
        k = e;
      }
      glrlm_add(size_features(cells, gl, L, longest, a1, a2), out);
      used++;
    }
    for (int f = GLRLM_FIRST; f <= GLRLM_LAST; f++) out[f] = used ? out[f] / used : RC_NAN;
  }

  // ---- 5. GLDM and NGTDM: one pass over each voxel's neighbours
  if (P.classes & (GLDM | NGTDM)) {
    Arr<double> cnt = a3, dif = a4;
    for (int i = 0; i < L; i++) cnt[i] = dif[i] = 0;
    int m = 0;
    for (int q = 0; q < W; q++) {
      if (lv[q] < 0) continue;
      const int z = q / (wy * wx), y = q / wx % wy, x = q % wx;
      const double g = gl[lv[q]];
      int dep = 1, near = 0;
      double sum = 0;
      for (int d = 0; d < P.n_around; d++) {
        const Vec3 o = P.around[d];
        const int t = RC_AT(z + o.z, y + o.y, x + o.x);
        if (t < 0) continue;
        const double h = gl[lv[t]];
        near++;
        sum += h;
        if (fabs(g - h) <= P.gldm_a) dep++;
      }
      cnt[lv[q]] += 1;
      if (near) dif[lv[q]] += fabs(g - sum / near);
      key[m++] = ((uint64_t)lv[q] << 32) | (uint32_t)dep;
    }
    if (P.classes & NGTDM) ngtdm(gl, cnt, dif, L, out);
    if (P.classes & GLDM) {
      sort_asc(key, m);
      Cells cells = {ci, cj, cp, 0};
      int top = 1;
      for (int k = 0; k < m;) {
        int e = k + 1;
        while (e < m && key[e] == key[k]) e++;
        ci[cells.n] = (int)(key[k] >> 32);
        cj[cells.n] = (int)(uint32_t)key[k];
        if (cj[cells.n] > top) top = cj[cells.n];
        cp[cells.n] = e - k;
        cells.n++;
        k = e;
      }
      gldm_set(size_features(cells, gl, L, top, a1, a2), out);
    }
  }

  // ---- 6. GLSZM: flood fill. Destroys lv, so it comes last
  if (P.classes & GLSZM) {
    int m = 0;
    for (int q = 0; q < W; q++) {
      const int g = lv[q];
      if (g < 0) continue;
      int top = 0, size = 0;
      stack[top++] = q;
      lv[q] = -1;
      while (top) {
        const int s = stack[--top];
        const int z = s / (wy * wx), y = s / wx % wy, x = s % wx;
        size++;
        for (int d = 0; d < P.n_touch; d++) {
          const Vec3 o = P.touch[d];
          const int t = RC_AT(z + o.z, y + o.y, x + o.x);
          if (t >= 0 && lv[t] == g) {
            lv[t] = -1;
            stack[top++] = t;
          }
        }
      }
      key[m++] = ((uint64_t)g << 32) | (uint32_t)size;
    }
    sort_asc(key, m);
    Cells cells = {ci, cj, cp, 0};
    int top = 1;
    for (int k = 0; k < m;) {
      int e = k + 1;
      while (e < m && key[e] == key[k]) e++;
      ci[cells.n] = (int)(key[k] >> 32);
      cj[cells.n] = (int)(uint32_t)key[k];
      if (cj[cells.n] > top) top = cj[cells.n];
      cp[cells.n] = e - k;
      cells.n++;
      k = e;
    }
    glszm_set(size_features(cells, gl, L, top, a1, a7), out);
  }
#undef RC_AT
}

}  // namespace rc
