// Declarations only: enough for clang to type-check and generate device code.
#pragma once
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#include <stddef.h>
extern "C"{ __device__ void* malloc(size_t); __device__ void free(void*); }
struct uint3{unsigned x,y,z;}; struct dim3{unsigned x,y,z; __host__ __device__ dim3(unsigned a,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
typedef struct CUstream_st* cudaStream_t;
enum cudaError_t{cudaSuccess=0}; enum cudaMemcpyKind{cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2};
extern "C"{ int cudaConfigureCall(dim3,dim3,size_t=0,cudaStream_t=0); int __cudaPushCallConfiguration(dim3,dim3,size_t=0,cudaStream_t=0);
cudaError_t cudaLaunchKernel(const void*,dim3,dim3,void**,size_t,cudaStream_t);
cudaError_t cudaMalloc(void**,size_t);cudaError_t cudaFree(void*);cudaError_t cudaMemcpy(void*,const void*,size_t,cudaMemcpyKind);cudaError_t cudaMemset(void*,int,size_t);
cudaError_t cudaMemGetInfo(size_t*,size_t*);cudaError_t cudaGetLastError();cudaError_t cudaDeviceSynchronize();cudaError_t cudaGetDeviceCount(int*);const char* cudaGetErrorString(cudaError_t);}
struct RcTid{ __device__ operator int()const; };
struct __threadIdx{ __declspec(property(get=gx)) int x; static __device__ int gx(){return __nvvm_read_ptx_sreg_tid_x();}};
struct __blockIdx{ __declspec(property(get=gx)) int x; static __device__ int gx(){return __nvvm_read_ptx_sreg_ctaid_x();}};
struct __blockDim{ __declspec(property(get=gx)) int x; static __device__ int gx(){return __nvvm_read_ptx_sreg_ntid_x();}};
extern const __device__ __threadIdx threadIdx; extern const __device__ __blockIdx blockIdx; extern const __device__ __blockDim blockDim;
__device__ void __trap();
__device__ inline unsigned atomicAdd(unsigned*p,unsigned v){return __nvvm_atom_add_gen_i(( int*)p,v);}
__device__ inline double atomicAdd(double*p,double v){return __atomic_fetch_add(p,v,__ATOMIC_RELAXED);}
__device__ inline int atomicMin(int*p,int v){return __nvvm_atom_min_gen_i(p,v);}
extern "C"{__device__ double log2(double);__device__ double exp(double);__device__ double sqrt(double);__device__ double fabs(double);__device__ double floor(double);__device__ double fmax(double,double);}
