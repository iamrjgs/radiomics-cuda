# How feature maps are computed

A feature map holds, for every ROI voxel, 93 features of the small window (kernel) centred on it.
Radius 1, 2, 3 means at most 27, 125, 343 voxels per window.

## The per-voxel function

`voxel_features()` in `src/radiomics_cuda/native/rc_voxel.h` computes all 93 features of one voxel.
The CPU and GPU builds compile this same function.

Before it runs, gray levels are binned once over the whole ROI (or the whole image when unmasked),
exactly as PyRadiomics does. Then, per voxel:

1. **Load** the window once into a local copy, clipped at the image border.
2. **Renumber** the gray levels present as 0..L-1, by sorting. L is at most the window size, even
   if the ROI has hundreds of levels.
3. **First order**: from the sorted values.
4. **GLCM**, per direction (13 in 3D): list the level pairs, sort the list, merge equal pairs into
   cells, and compute all 24 features from the cells. Directions without pairs are left out of the
   average.
5. **GLRLM**, per direction: find run starts and walk each run.
6. **GLDM and NGTDM**: one shared pass over every window voxel's neighbours.
7. **GLSZM**: flood fill inside the window.

Two ideas replace the dense matrices:

- **Sparse cells.** A dense GLCM needs Ng x Ng x 13 numbers per voxel: 8 MB for 280 levels. The cells
  need at most one entry per window voxel. GLRLM, GLSZM and GLDM are handled the same way and
  share one function, because they are the same 16 statistics of a (level, size) table.
- **MCC without an eigenvalue solver.** MCC is the square root of the second largest eigenvalue of
  an L x L matrix Q. Q is similar to A Aᵀ, with A = P / sqrt(px py), whose largest eigenvalue is
  always 1 and has a known eigenvector. Removing it turns the second largest into the largest, which
  Lanczos iteration finds using only products with the cells.

## CPU

`cpu.cpp` loops over voxels with OpenMP. Each CPU thread has one scratch block and reuses it.

## GPU

`cuda.cu` starts one GPU thread per voxel.

1. Image, levels and mask are copied to the GPU once.
2. The number of voxels per launch is what fits in 80% of free memory, at most 1,048,576.
   Scratch and results per voxel: about 4.4 KB (radius 1), 16.8 KB (radius 2), 41.7 KB (radius 3).
3. `map_kernel` runs `voxel_features()` on each thread and writes that voxel's 93 results.
4. Results are copied back, and the next batch starts.

Threads never write to shared memory, so there are no locks, atomics or ordering effects.

Scratch arrays are **interleaved**: element k of every voxel is adjacent in memory. The 32 threads
of a warp usually read element k together, so one wide memory access serves them all. On the CPU the
same code has stride 1.

`--fmad=false` disables fused multiply-add: PyRadiomics has special cases for values that are
exactly 0, and fusing makes equal products differ in the last digit.

### Expected limits (not measured)

- All feature math is float64. Consumer GeForce cards are much slower at it than data centre cards.
- Threads in a warp wait for the slowest one. Sorting, flood fill and Lanczos take a different number
  of steps per voxel.
- Radius 3 needs about 10 times the scratch memory of radius 1, and becomes limited by memory speed.

Next steps once real profiles exist: precomputed logarithms, float32 where the tolerance allows,
grouping voxels by L, and several threads per voxel for large radii.

## Whole-ROI features on the GPU

One thread per image voxel adds to shared matrices with atomics. GLSZM zones use a lock-free
union-find. Formulas, first-order and shape features run on the host.
