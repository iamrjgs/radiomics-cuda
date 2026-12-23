// All 93 map features of ONE voxel. The CPU calls this in an OpenMP loop, the GPU runs it as one
// thread per voxel. It reads the image, writes only its own slot of `out`, and shares nothing
// with other voxels, so voxels can be computed in any order or all at once.
#pragma once
#include <vector>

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
  Tables tab;                        // filled in by the backend, see map_tables
  int skip_mcc;                      // profiling only
};

// Lookup tables for one call. Gray levels above MAX_INV do without the second one.
struct MapTables {
  static constexpr int MAX_INV = 1 << 20;
  std::vector<double> log2n, inv;
  explicit MapTables(const MapParams& P) {
    const int w = 2 * P.radius + 1, n = w * w * w;  // most voxels, runs or pairs in a kernel
    log2n.resize(2 * n + 1);
    for (int k = 1; k <= 2 * n; k++) log2n[k] = log2((double)k);
    const int top = P.Ng > n ? (P.Ng < MAX_INV ? (int)P.Ng : 0) : n;
    if (top) inv.resize((size_t)(top + 1) * INV_COLS);
    for (int d = 0; d <= top && top; d++) inverse_row(d, P.Ng, &inv[(size_t)d * INV_COLS]);
  }
};

RC_HD int lanczos_steps(int n) { return n < 40 ? n + 8 : (n < 160 ? n : 160); }

RC_HD int hist_size(int n) { return n < 64 ? 64 : n; }

// Bytes of scratch per voxel. Must follow the take() calls below.
RC_HD size_t map_scratch_bytes(int radius, int flat_axis) {
  const size_t w = 2 * radius + 1, n = flat_axis < 0 ? w * w * w : w * w,
               m = lanczos_steps((int)n), h = hist_size((int)n);
  return (12 * n + 2 + 2 * m + h) * 8 + (3 * n + h) * 4 + n * 2;
}

// Counts how often each (row, column) occurs, then lists the non-zero ones in order. Small tables
// are counted directly; larger ones, which are nearly empty, by sorting the occurrences.
struct Tally {
  Arr<int> mem;
  int cols, m;
  bool dense;
  RC_HD Tally(Arr<int> mem_, int capacity, int rows, int cols_)
      : mem(mem_), cols(cols_), m(0), dense((long)rows * cols_ <= capacity) {
    if (dense) for (int k = 0; k < rows * cols; k++) mem[k] = 0;
    size = rows * cols;
  }
  int size;
  RC_HD void add(int row, int col) {
    const int k = row * cols + col;
    if (dense) mem[k]++; else mem[m] = k;
    m++;
  }
  template <class F>  // f(row, column, count)
  RC_HD void each(F f) {
    if (dense) {
      for (int k = 0; k < size; k++) {
        const int n = mem[k];
        if (n) f(k / cols, k % cols, n);
      }
      return;
    }
    sort_asc(mem, m);
    for (int k = 0; k < m;) {
      const int v = mem[k];
      int e = k + 1;
      while (e < m && mem[e] == v) e++;
      f(v / cols, v % cols, e - k);
      k = e;
    }
  }
};

// Appends a tally to a cell list. A struct, not a lambda: host-device lambdas need extra flags.
struct CountCells {
  Cells* c;
  int* largest;
  RC_HD void operator()(int i, int j, int n) const {
    c->i[c->n] = i;
    c->j[c->n] = j;
    c->p[c->n] = n;
    if (j > *largest) *largest = j;
    c->n++;
  }
};
struct PairCells {
  Cells* c;
  double half;  // 1 / (2 * pairs)
  bool symmetric;
  RC_HD void operator()(int i, int j, int n) const {
    c->i[c->n] = i;
    c->j[c->n] = j;
    c->p[c->n] = (symmetric && i != j ? n : 2 * n) * half;
    c->n++;
  }
};

RC_HD void voxel_features(const MapParams& P, Vec3 c, Arena mem, Arr<double> out) {
  const int r = P.radius;
  const int rz = P.flat_axis == 0 ? 0 : r, ry = P.flat_axis == 1 ? 0 : r,
            rx = P.flat_axis == 2 ? 0 : r;
  // Kernel window, clipped to the image
  const int z0 = c.z - rz > 0 ? c.z - rz : 0, z1 = c.z + rz < P.nz ? c.z + rz : P.nz - 1;
  const int y0 = c.y - ry > 0 ? c.y - ry : 0, y1 = c.y + ry < P.ny ? c.y + ry : P.ny - 1;
  const int x0 = c.x - rx > 0 ? c.x - rx : 0, x1 = c.x + rx < P.nx ? c.x + rx : P.nx - 1;
  const int wz = z1 - z0 + 1, wy = y1 - y0 + 1, wx = x1 - x0 + 1, W = wz * wy * wx;
  const int full = (2 * rz + 1) * (2 * ry + 1) * (2 * rx + 1), steps = lanczos_steps(full),
            cap = hist_size(full);

  // Largest elements first, so everything stays aligned
  Arr<uint64_t> key = mem.take<uint64_t>(full);
  Arr<double> val = mem.take<double>(full), gl = mem.take<double>(full);
  Arr<double> cp = mem.take<double>(full), a1 = mem.take<double>(full),
              a2 = mem.take<double>(full + 1), a3 = mem.take<double>(full),
              a4 = mem.take<double>(full), a5 = mem.take<double>(full),
              a6 = mem.take<double>(full), a7 = mem.take<double>(full + 1),
              a8 = mem.take<double>(full), a9 = mem.take<double>(cap);
  Arr<double> al = mem.take<double>(steps), be = mem.take<double>(steps);
  Arr<int> ci = mem.take<int>(full), cj = mem.take<int>(full), stack = mem.take<int>(full),
           cnt = mem.take<int>(cap);
  Arr<short> lv = mem.take<short>(full);
#ifdef RC_DEBUG
  if (mem.used != map_scratch_bytes(P.radius, P.flat_axis)) RC_TRAP();
#endif

  // ---- 1. Load the window once; everything below works on this local copy
  int n = 0, gmin = 0x7fffffff, gmax = 0;
  for (int z = 0, q = 0; z < wz; z++)
    for (int y = 0; y < wy; y++) {
      const size_t row = ((size_t)(z + z0) * P.ny + (y + y0)) * P.nx + x0;
      for (int x = 0; x < wx; x++, q++) {
        if (P.use[row + x]) {
          const int g = P.levels[row + x];
          stack[q] = g;
          val[n++] = P.image[row + x];
          if (g < gmin) gmin = g;
          if (g > gmax) gmax = g;
        } else {
          stack[q] = 0;
        }
      }
    }
  for (int f = 0; f < N_MAP_FEATURES; f++) out[f] = 0;
  if (n == 0) {
    for (int f = 0; f < N_MAP_FEATURES; f++) out[f] = RC_NAN;
    return;
  }

  // ---- 2. Renumber the gray levels that occur here as 0..L-1 (a5 = voxels per level)
  int L = 0;
  if (gmax - gmin < cap) {  // count, then turn each count into the level's new number
    for (int k = 0; k <= gmax - gmin; k++) cnt[k] = 0;
    for (int q = 0; q < W; q++) if (stack[q]) cnt[stack[q] - gmin]++;
    for (int k = 0; k <= gmax - gmin; k++) {
      const int m = cnt[k];
      if (!m) continue;
      gl[L] = k + gmin;
      a5[L] = m;
      cnt[k] = L++;
    }
    for (int q = 0; q < W; q++) lv[q] = stack[q] ? (short)cnt[stack[q] - gmin] : (short)-1;
  } else {
    int m = 0;
    for (int q = 0; q < W; q++) {
      lv[q] = -1;
      if (stack[q]) key[m++] = ((uint64_t)(uint32_t)stack[q] << 32) | (uint32_t)q;
    }
    sort_asc(key, n);
    uint32_t last = 0;  // levels are >= 1
    for (int k = 0; k < n; k++) {
      const uint32_t g = (uint32_t)(key[k] >> 32);
      if (g != last) {
        gl[L] = g;
        a5[L++] = 0;
        last = g;
      }
      a5[L - 1] += 1;
      lv[(int)(uint32_t)key[k]] = (short)(L - 1);
    }
  }

  if (P.classes & FIRSTORDER) {
    sort_asc(val, n);
    firstorder(val, n, a5, L, P.shift, P.voxel_volume, P.tab.log2n, out);
  }

  // ---- 3. GLCM: per direction, count the pairs and compute the features from the cells
  if (P.classes & GLCM) {
    const GlcmWork work = {a1, a2, a3, a4, a5, a6, a7, a8, a3, a4, al, be, a9, key,
                           steps, cap, P.skip_mcc != 0};
    int used = 0;
    for (int d = 0; d < P.n_pairs; d++) {
      const Vec3 o = P.pairs[d];
      const int step = (o.z * wy + o.y) * wx + o.x;
      // Start voxels whose partner is inside the window
      const int za = o.z < 0 ? -o.z : 0, zb = o.z > 0 ? wz - o.z : wz;
      const int ya = o.y < 0 ? -o.y : 0, yb = o.y > 0 ? wy - o.y : wy;
      const int xa = o.x < 0 ? -o.x : 0, xb = o.x > 0 ? wx - o.x : wx;
      Tally tally(cnt, cap, L, L);
      for (int z = za; z < zb; z++)
        for (int y = ya; y < yb; y++)
          for (int x = xa, q = (z * wy + y) * wx + xa; x < xb; x++, q++) {
            const int i = lv[q];
            if (i < 0) continue;
            const int j = lv[q + step];
            if (j < 0) continue;
            if (P.symmetric && i > j) tally.add(j, i); else tally.add(i, j);
          }
      const int m = tally.m;
      if (m == 0) continue;  // direction without pairs: left out of the average
      Cells cells = {ci, cj, cp, 0};
      tally.each(PairCells{&cells, 0.5 / m, P.symmetric != 0});
      glcm_direction(cells, gl, L, P.Ng, P.symmetric != 0, work, P.tab, 2 * m, out);
      used++;
    }
    const double w = 1.0 / used;
    for (int f = GLCM_FIRST; f <= GLCM_LAST; f++) out[f] = used ? out[f] * w : RC_NAN;
    if (used && P.n_levels == 1) out[F_glcm_MCC] = 1;  // PyRadiomics' value for a flat ROI
  }

  // ---- 4. GLRLM: a run starts where the previous voxel on the line has another level
  const int widest = wz > wy ? (wz > wx ? wz : wx) : (wy > wx ? wy : wx);
  if (P.classes & GLRLM) {
    int used = 0;
    for (int d = 0; d < P.n_lines; d++) {
      const Vec3 o = P.lines[d];
      const int step = (o.z * wy + o.y) * wx + o.x;
      bool line = false;  // does any line hold two or more ROI voxels?
      Tally tally(cnt, cap, L, widest + 1);
      for (int z = 0, q = 0; z < wz; z++)
        for (int y = 0; y < wy; y++)
          for (int x = 0; x < wx; x++, q++) {
            const int g = lv[q];
            if (g < 0) continue;
            const int pz = z - o.z, py = y - o.y, px = x - o.x;
            if (pz >= 0 && pz < wz && py >= 0 && py < wy && px >= 0 && px < wx && lv[q - step] == g)
              continue;
            // Voxels left on this line, including this one
            int room = widest;
            if (o.z) { const int k = o.z > 0 ? wz - z : z + 1; if (k < room) room = k; }
            if (o.y) { const int k = o.y > 0 ? wy - y : y + 1; if (k < room) room = k; }
            if (o.x) { const int k = o.x > 0 ? wx - x : x + 1; if (k < room) room = k; }
            int len = 1;
            while (len < room && lv[q + len * step] == g) len++;
            for (int k = len; !line && k < room; k++) line = lv[q + k * step] >= 0;
            if (len > 1) line = true;
            tally.add(g, len);
          }
      if (!line) continue;  // PyRadiomics drops such directions
      Cells cells = {ci, cj, cp, 0};
      int longest = 1;
      tally.each(CountCells{&cells, &longest});
      glrlm_add(size_features(cells, gl, L, longest, a1, a2, P.tab), out);
      used++;
    }
    const double w = 1.0 / used;
    for (int f = GLRLM_FIRST; f <= GLRLM_LAST; f++) out[f] = used ? out[f] * w : RC_NAN;
  }

  // ---- 5. GLDM and NGTDM: one pass over each voxel's neighbours
  if (P.classes & (GLDM | NGTDM)) {
    for (int i = 0; i < L; i++) a3[i] = a4[i] = 0;
    Tally tally(cnt, cap, L, P.n_around + 2);
    for (int z = 0, q = 0; z < wz; z++)
      for (int y = 0; y < wy; y++)
        for (int x = 0; x < wx; x++, q++) {
          const int i = lv[q];
          if (i < 0) continue;
          const double g = gl[i];
          int dep = 1, near = 0;
          double sum = 0;
          for (int d = 0; d < P.n_around; d++) {
            const Vec3 o = P.around[d];
            const int a = z + o.z, b = y + o.y, e = x + o.x;
            if (a < 0 || a >= wz || b < 0 || b >= wy || e < 0 || e >= wx) continue;
            const int j = lv[(a * wy + b) * wx + e];
            if (j < 0) continue;
            const double h = gl[j];
            near++;
            sum += h;
            if (fabs(g - h) <= P.gldm_a) dep++;
          }
          a3[i] += 1;
          if (near) a4[i] += fabs(g - sum / near);
          tally.add(i, dep);
        }
    if (P.classes & NGTDM) ngtdm(gl, a3, a4, L, out);
    if (P.classes & GLDM) {
      Cells cells = {ci, cj, cp, 0};
      int top = 1;
      tally.each(CountCells{&cells, &top});
      gldm_set(size_features(cells, gl, L, top, a1, a2, P.tab), out);
    }
  }

  // ---- 6. GLSZM: flood fill. Destroys lv, so it comes last
  if (P.classes & GLSZM) {
    Tally tally(cnt, cap, L, n + 1);
    for (int z0_ = 0, q = 0; z0_ < wz; z0_++)
      for (int y0_ = 0; y0_ < wy; y0_++)
        for (int x0_ = 0; x0_ < wx; x0_++, q++) {
          const short g = lv[q];
          if (g < 0) continue;
          int top = 0, size = 0;
          stack[top++] = z0_ << 20 | y0_ << 10 | x0_;  // coordinates packed: no divisions
          lv[q] = -1;
          while (top) {
            const int s = stack[--top];
            const int z = s >> 20, y = s >> 10 & 1023, x = s & 1023;
            size++;
            for (int d = 0; d < P.n_touch; d++) {
              const Vec3 o = P.touch[d];
              const int a = z + o.z, b = y + o.y, e = x + o.x;
              if (a < 0 || a >= wz || b < 0 || b >= wy || e < 0 || e >= wx) continue;
              const int t = (a * wy + b) * wx + e;
              if (lv[t] == g) {
                lv[t] = -1;
                stack[top++] = a << 20 | b << 10 | e;
              }
            }
          }
          tally.add(g, size);
        }
    Cells cells = {ci, cj, cp, 0};
    int top = 1;
    tally.each(CountCells{&cells, &top});
    glszm_set(size_features(cells, gl, L, top, a1, a7, P.tab), out);
  }
}

}  // namespace rc
