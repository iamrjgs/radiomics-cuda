// GPU backend.
//
// Maps: one thread per voxel, each running voxel_features() from rc_voxel.h, the same function
// the CPU backend uses. Threads share only read-only input, so there are no locks or atomics.
// Whole-ROI matrices: one thread per voxel, adding to shared histograms with atomics. Feature
// formulas on those matrices, first order and shape run on the host.
#ifdef RC_EMULATE_CUDA
#include "cuda_emulator.h"
#else
#include <cuda_runtime.h>
#define RC_LAUNCH(kernel, n, ...) \
  kernel<<<(int)(((n) + block_size() - 1) / block_size()), block_size()>>>(__VA_ARGS__)
#endif

#define RC_STRIDED  // interleave per-voxel arrays; see Arr in rc_core.h
#include "rc_api.h"
#include "rc_shape.h"

#include <stdlib.h>

#include <chrono>
#include <string>

using namespace rc;

#include "rc_host.inl"

// ------------------------------------------------------------------ host helpers
namespace {

std::string g_error;
double g_stats[8];

// Tuning knobs for experiments; results must not depend on them
long env_or(const char* name, long fallback) {
  const char* e = getenv(name);
  const long v = e ? atol(e) : 0;
  return v > 0 ? v : fallback;
}
int block_size() { return (int)env_or("RC_BLOCK_SIZE", 64); }  // GPU threads per block

struct Clock {
  std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
  double lap() {
    const auto now = std::chrono::steady_clock::now();
    const double s = std::chrono::duration<double>(now - t).count();
    t = now;
    return s;
  }
};

struct Failure { std::string what; };

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw Failure{std::string(what) + ": " + cudaGetErrorString(e)};
}

// Device memory, freed automatically
template <class T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t count) : n(count) {
    check(cudaMalloc((void**)&p, (n ? n : 1) * sizeof(T)), "allocating device memory");
  }
  Dev(const T* host, size_t count) : Dev(count) {
    if (n) check(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice), "copying to device");
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  ~Dev() { cudaFree(p); }
  void zero() { check(cudaMemset(p, 0, n * sizeof(T)), "clearing device memory"); }
  void get(T* host, size_t count) const {
    if (count) check(cudaMemcpy(host, p, count * sizeof(T), cudaMemcpyDeviceToHost), "copying from device");
  }
};

void finish(const char* what) {
  check(cudaGetLastError(), what);
  check(cudaDeviceSynchronize(), what);
}

template <class F>
int guarded(F f) {
  try {
    g_error.clear();
    f();
    return 0;
  } catch (const Failure& e) {
    g_error = e.what;
  } catch (const std::exception& e) {
    g_error = e.what();
  }
  return 1;
}

}  // namespace

const char* rc_error() { return g_error.c_str(); }

void rc_map_stats(double out[8]) { std::copy(g_stats, g_stats + 8, out); }

int rc_device_count() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}

// ------------------------------------------------------------------ feature maps
// Thread v handles voxel v of the batch. `stride` is the allocated batch size.
__global__ void map_kernel(MapParams P, const int* coords, long n, long stride, char* scratch,
                           double* out) {
  const long v = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  const Vec3 c = {coords[3 * v], coords[3 * v + 1], coords[3 * v + 2]};
  const Arena mem = {scratch, (size_t)stride, (size_t)v, 0};
  voxel_features(P, c, mem, make_arr(out + v, (size_t)stride));
}

int rc_maps(const MapParams* host, const int* coords, long n, const int* slot, double* out) {
  return guarded([&] {
    std::fill(g_stats, g_stats + 8, 0.0);
    Clock clock;
    MapParams P = *host;
    const size_t N = (size_t)P.nz * P.ny * P.nx;
    Dev<double> image(P.image, N);
    Dev<int> levels(P.levels, N);
    Dev<unsigned char> use(P.use, N);
    Dev<Vec3> pairs(P.pairs, P.n_pairs), lines(P.lines, P.n_lines), around(P.around, P.n_around),
        touch(P.touch, P.n_touch);
    P.image = image.p; P.levels = levels.p; P.use = use.p;
    P.pairs = pairs.p; P.lines = lines.p; P.around = around.p; P.touch = touch.p;
    const MapTables tab(P);
    Dev<double> log2n(tab.log2n.data(), tab.log2n.size()), inv(tab.inv.data(), tab.inv.size());
    P.tab = {log2n.p, tab.inv.empty() ? nullptr : inv.p};
    P.skip_mcc = (int)env_or("RC_PROFILE_SKIP_MCC", 0);

    // As many voxels at once as fit in 80% of the free memory
    const size_t per_voxel = map_scratch_bytes(P.radius, P.flat_axis) +
                             N_MAP_FEATURES * sizeof(double) + 3 * sizeof(int);
    size_t free_bytes = 0, total_bytes = 0;
    check(cudaMemGetInfo(&free_bytes, &total_bytes), "querying memory");
    long batch = (long)(free_bytes / 10 * 8 / per_voxel);
    batch = std::min(batch, env_or("RC_MAX_BATCH", 1 << 20));  // keeps single launches short
    if (batch > n) batch = n;
    if (batch < 1) throw Failure{"not enough device memory for one voxel"};

    Dev<char> scratch((size_t)batch * map_scratch_bytes(P.radius, P.flat_axis));
    Dev<double> result((size_t)batch * N_MAP_FEATURES);
    Dev<int> where((size_t)batch * 3);
    std::vector<double> host_result((size_t)batch * N_MAP_FEATURES);
    g_stats[0] = clock.lap();
    g_stats[4] = (double)batch; g_stats[6] = block_size(); g_stats[7] = (double)free_bytes;
    for (long at = 0; at < n; at += batch) {
      const long m = n - at < batch ? n - at : batch;
      check(cudaMemcpy(where.p, coords + 3 * at, m * 3 * sizeof(int), cudaMemcpyHostToDevice),
            "copying coordinates");
      RC_LAUNCH(map_kernel, m, P, where.p, m, batch, scratch.p, result.p);
      finish("map kernel");
      g_stats[1] += clock.lap();
      result.get(host_result.data(), host_result.size());
      g_stats[2] += clock.lap();
      const int* c = coords + 3 * at;
#pragma omp parallel for schedule(dynamic)
      for (int f = 0; f < N_MAP_FEATURES; f++) {
        if (slot[f] < 0) continue;
        double* to = out + slot[f] * N;
        const double* from = &host_result[(size_t)f * batch];
        for (long v = 0; v < m; v++)
          to[((size_t)c[3 * v] * P.ny + c[3 * v + 1]) * P.nx + c[3 * v + 2]] = from[v];
      }
      g_stats[3] += clock.lap();
      g_stats[5]++;
    }
  });
}

// ------------------------------------------------------------------ whole-ROI matrices
// Every kernel below runs one thread per image voxel.
#define RC_THIS_VOXEL                                                       \
  const long q = (long)blockIdx.x * blockDim.x + threadIdx.x;               \
  if (q >= (long)P.nz * P.ny * P.nx) return;                                \
  const int i = P.lv[q];                                                    \
  if (i < 0) return;                                                        \
  const int z = (int)(q / ((long)P.ny * P.nx)), y = (int)(q / P.nx % P.ny), \
            x = (int)(q % P.nx);

RC_HD int level_at(const SegmentParams& P, int z, int y, int x) {
  if (z < 0 || z >= P.nz || y < 0 || y >= P.ny || x < 0 || x >= P.nx) return -1;
  return P.lv[((size_t)z * P.ny + y) * P.nx + x];
}

__global__ void glcm_kernel(SegmentParams P, unsigned* m) {
  RC_THIS_VOXEL
  for (int d = 0; d < P.n_pairs; d++) {
    const int j = level_at(P, z + P.pairs[d].z, y + P.pairs[d].y, x + P.pairs[d].x);
    if (j >= 0) atomicAdd(&m[((size_t)d * P.L + i) * P.L + j], 1u);
  }
}

__global__ void glrlm_kernel(SegmentParams P, int max_run, unsigned* m, unsigned* used) {
  RC_THIS_VOXEL
  for (int d = 0; d < P.n_lines; d++) {
    const Vec3 o = P.lines[d];
    if (level_at(P, z - o.z, y - o.y, x - o.x) == i) continue;  // not the start of a run
    int len = 1, a = z + o.z, b = y + o.y, c = x + o.x;
    while (level_at(P, a, b, c) == i) { len++; a += o.z; b += o.y; c += o.x; }
    atomicAdd(&m[((size_t)d * P.L + i) * max_run + len - 1], 1u);
    bool line = len > 1;
    while (!line && a >= 0 && a < P.nz && b >= 0 && b < P.ny && c >= 0 && c < P.nx) {
      if (level_at(P, a, b, c) >= 0) line = true;
      a += o.z; b += o.y; c += o.x;
    }
    if (line) atomicAdd(&used[d], 1u);
  }
}

__global__ void neighbour_kernel(SegmentParams P, unsigned* dep, unsigned* count, double* diff) {
  RC_THIS_VOXEL
  int k = 0, near = 0;
  double sum = 0;
  for (int d = 0; d < P.n_around; d++) {
    const int j = level_at(P, z + P.around[d].z, y + P.around[d].y, x + P.around[d].x);
    if (j < 0) continue;
    near++;
    sum += P.gl[j];
    if (fabs(P.gl[i] - P.gl[j]) <= P.gldm_a) k++;
  }
  if (P.classes & GLDM) atomicAdd(&dep[(size_t)i * (P.n_around + 1) + k], 1u);
  if (P.classes & NGTDM) {
    atomicAdd(&count[i], 1u);
    if (near) atomicAdd(&diff[i], fabs(P.gl[i] - sum / near));
  }
}

// Zones (GLSZM) are connected components of equal level, found with a lock-free union-find:
// every voxel starts as its own root; each pair of touching equal voxels links the higher root
// to the lower one; afterwards voxels are counted at their root.
// find_root reads without an atomic while others write. That is intended: an aligned int is
// read whole, parents only ever decrease, and a stale value is still an ancestor, so a late
// read costs an extra step but never gives a wrong link (atomicMin decides).
RC_HD int find_root(const int* parent, int v) {
  for (;;) {
    const int p = ((const volatile int*)parent)[v];
    if (p == v) return v;
    v = p;
  }
}

__global__ void zone_init(int* parent, long n) {
  const long q = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (q < n) parent[q] = (int)q;
}

__global__ void zone_link(SegmentParams P, int* parent) {
  RC_THIS_VOXEL
  for (int d = 0; d < P.n_touch / 2; d++) {  // one-way half: each pair once
    const int a = z + P.touch[d].z, b = y + P.touch[d].y, c = x + P.touch[d].x;
    if (level_at(P, a, b, c) != i) continue;
    int u = (int)q, w = (int)(((size_t)a * P.ny + b) * P.nx + c);
    for (;;) {
      u = find_root(parent, u);
      w = find_root(parent, w);
      if (u == w) break;
      if (u < w) { const int t = u; u = w; w = t; }
      const int old = atomicMin(&parent[u], w);
      if (old == u) break;  // u was still a root: linked
      u = old;              // another thread linked u first: carry on from there
    }
  }
}

__global__ void zone_count(SegmentParams P, const int* parent, unsigned* size) {
  RC_THIS_VOXEL
  (void)z; (void)y; (void)x;
  atomicAdd(&size[find_root(parent, (int)q)], 1u);
}

int rc_segment(const SegmentParams* host, double* out) {
  return guarded([&] {
    const SegmentParams& H = *host;
    const size_t N = (size_t)H.nz * H.ny * H.nx;
    if (N > 0x7fffffff) throw Failure{"image too large: more than 2^31 voxels"};
    SegmentMatrices M;
    M.allocate(H);
    SegmentParams P = H;
    Dev<int> lv(H.lv, N);
    Dev<double> gl(H.gl, H.L);
    Dev<Vec3> pairs(H.pairs, H.n_pairs), lines(H.lines, H.n_lines), around(H.around, H.n_around),
        touch(H.touch, H.n_touch);
    P.lv = lv.p; P.gl = gl.p;
    P.pairs = pairs.p; P.lines = lines.p; P.around = around.p; P.touch = touch.p;
    P.w_glcm = P.w_glrlm = nullptr;  // applied on the host

    if (H.classes & GLCM) {
      Dev<unsigned> m(M.glcm.size());
      m.zero();
      RC_LAUNCH(glcm_kernel, (long)N, P, m.p);
      finish("GLCM kernel");
      m.get(M.glcm.data(), M.glcm.size());
    }
    if (H.classes & GLRLM) {
      Dev<unsigned> m(M.glrlm.size()), used(H.n_lines);
      m.zero();
      used.zero();
      RC_LAUNCH(glrlm_kernel, (long)N, P, M.max_run, m.p, used.p);
      finish("GLRLM kernel");
      m.get(M.glrlm.data(), M.glrlm.size());
      std::vector<unsigned> u(H.n_lines);
      used.get(u.data(), u.size());
      for (int d = 0; d < H.n_lines; d++) M.glrlm_used[d] = u[d] != 0;
    }
    if (H.classes & (GLDM | NGTDM)) {
      Dev<unsigned> dep((size_t)H.L * (H.n_around + 1)), count(H.L);
      Dev<double> diff(H.L);
      dep.zero();
      count.zero();
      diff.zero();
      RC_LAUNCH(neighbour_kernel, (long)N, P, dep.p, count.p, diff.p);
      finish("GLDM/NGTDM kernel");
      dep.get(M.gldm.data(), M.gldm.size());
      count.get(M.ngtdm_n.data(), M.ngtdm_n.size());
      diff.get(M.ngtdm_s.data(), M.ngtdm_s.size());
    }
    if (H.classes & GLSZM) {
      Dev<int> parent(N);
      Dev<unsigned> size(N);
      size.zero();
      RC_LAUNCH(zone_init, (long)N, parent.p, (long)N);
      finish("GLSZM init kernel");
      RC_LAUNCH(zone_link, (long)N, P, parent.p);
      finish("GLSZM link kernel");
      RC_LAUNCH(zone_count, (long)N, P, parent.p, size.p);
      finish("GLSZM count kernel");
      std::vector<unsigned> s(N);
      size.get(s.data(), N);
      for (size_t q = 0; q < N; q++)
        if (s[q]) M.zones.push_back(((uint64_t)H.lv[q] << 32) | s[q]);
    }
    segment_features(H, M, out);
  });
}
