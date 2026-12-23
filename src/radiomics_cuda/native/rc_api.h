// C interface. Both shared libraries export exactly these functions; _native.py loads one.
#pragma once
#include "rc_segment.h"
#include "rc_voxel.h"

extern "C" {
// Number of usable devices: 1 for the CPU library, GPUs for the CUDA one. 0 = cannot run here.
int rc_device_count();
// Last error message, or "".
const char* rc_error();
// How the last rc_maps call went: seconds for setup, kernels, copying back and reordering, then
// voxels per launch, launches, threads per block, free device memory in bytes. Zeros on the CPU.
void rc_map_stats(double out[8]);
// Maps at `n` voxels (z, y, x triples). Feature f goes to volume slot[f] of `out`, an array of
// volumes shaped like the image; slot -1 = not wanted. Other voxels are not touched.
int rc_maps(const rc::MapParams* P, const int* coords, long n, const int* slot, double* out);
// Texture features of the whole ROI. out: [N_MAP_FEATURES]; first order is not touched.
int rc_segment(const rc::SegmentParams* P, double* out);
// First-order features of the whole ROI. `values` is sorted in place.
int rc_firstorder(double* values, long n, double* level_counts, int L, double shift,
                  double voxel_volume, double* out);
int rc_shape3d(const unsigned char* mask, int nz, int ny, int nx, const double* spacing, double* out);
int rc_shape2d(const unsigned char* mask, int ny, int nx, const double* spacing, double* out);
}
