// Lets cuda.cu be compiled by an ordinary C++ compiler and run on the CPU, for testing only.
//
// Each kernel launch becomes a loop over the GPU threads, shared by several CPU threads. Atomics are real atomics. This checks the kernels'
// logic, indexing, scratch layout and independence from thread order. It cannot check anything
// about the hardware: speed, stack and memory limits, drivers, or the device math library.
#pragma once
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <atomic>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__

struct EmuDim { int x; };
static thread_local EmuDim threadIdx, blockIdx;
static EmuDim blockDim = {64};

typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
inline const char* cudaGetErrorString(cudaError_t e) { return e ? "emulated error" : "no error"; }
inline cudaError_t cudaGetLastError() { return 0; }
inline cudaError_t cudaDeviceSynchronize() { return 0; }
inline cudaError_t cudaGetDeviceCount(int* n) { *n = 1; return 0; }
// Fresh device memory is not zeroed on a GPU either: make forgotten initialisation visible
inline cudaError_t cudaMalloc(void** p, size_t n) {
  *p = malloc(n ? n : 1);
  if (*p) memset(*p, 0xA5, n);
  return *p ? 0 : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFree(void* p) { free(p); return 0; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { memcpy(d, s, n); return 0; }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { memset(p, v, n); return 0; }
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) {
  // Small on purpose, so that maps are split into many batches
  const char* e = getenv("RC_EMULATED_MEMORY");
  *f = *t = e ? strtoull(e, 0, 10) : (size_t)64 << 20;
  return 0;
}

inline unsigned atomicAdd(unsigned* p, unsigned v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
inline double atomicAdd(double* p, double v) {
  double o, s;
  __atomic_load(p, &o, __ATOMIC_RELAXED);
  do s = o + v;
  while (!__atomic_compare_exchange(p, &o, &s, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
  return o;
}
inline int atomicMin(int* p, int v) {
  int o = __atomic_load_n(p, __ATOMIC_RELAXED);
  while (v < o && !__atomic_compare_exchange_n(p, &o, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
  return o;
}

// std::thread rather than OpenMP so that ThreadSanitizer understands it. Workers take single GPU
// threads, highest first, so neighbours run at the same time on different CPU threads, and
// anything they wrongly share gets corrupted here as it would on a GPU.
template <class F> void emu_launch(long n, int block, F f) {
  blockDim.x = block;
  const long total = (n + block - 1) / block * block;
  std::atomic<long> next{total};
  auto worker = [&] {
    for (long k; (k = next.fetch_sub(1, std::memory_order_relaxed)) > 0;) {
      blockIdx.x = (int)((k - 1) / block);
      threadIdx.x = (int)((k - 1) % block);
      f();
    }
  };
  std::vector<std::thread> pool;
  for (long w = 0; w < (total < 8 ? total : 8); w++) pool.emplace_back(worker);
  for (auto& w : pool) w.join();
}
#define RC_LAUNCH(kernel, n, ...) emu_launch((n), block_size(), [&] { kernel(__VA_ARGS__); })
