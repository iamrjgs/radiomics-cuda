# How feature maps are computed

A feature map holds, for every ROI voxel, 93 features of the small window (kernel) centred on it.
Radius 1, 2, 3 means at most 27, 125, 343 voxels per window.

## The per-voxel function

`voxel_features()` in `src/radiomics_cuda/native/rc_voxel.h` computes all 93 features of one voxel.
The CPU and GPU builds compile this same function.

Before it runs, gray levels are binned once over the whole ROI (or the whole image when unmasked),
exactly as PyRadiomics does. Then, per voxel:

1. **Load** the window once into a local copy, clipped at the image border.
2. **Renumber** the gray levels present as 0..L-1. L is at most the window size, even if the ROI has
   hundreds of levels.
3. **First order**: from the sorted values.
4. **GLCM**, per direction (13 in 3D): count the level pairs, list the non-zero counts as cells, and
   compute all 24 features from the cells. Directions without pairs are left out of the average.
5. **GLRLM**, per direction: find run starts and walk each run.
6. **GLDM and NGTDM**: one shared pass over every window voxel's neighbours.
7. **GLSZM**: flood fill inside the window.

What makes it fast:

- **Sparse cells.** A dense GLCM needs Ng x Ng x 13 numbers per voxel: 8 MB for 280 levels. The cells
  need at most one entry per window voxel. GLRLM, GLSZM and GLDM are handled the same way and
  share one function, because they are the same 16 statistics of a (level, size) table.
- **Counting instead of sorting.** `Tally` counts into a small L x L table when that fits the scratch
  space, and sorts only otherwise. Difference and sum entropies work the same way.
- **Lookup tables.** Probabilities are small counts over a small total, so log2 comes from a table, as
  do factors such as 1 / (1 + d²). Logarithms and divisions are the slowest operations here.
- **MCC without an eigenvalue solver.** MCC is the square root of the second largest eigenvalue of
  an L x L matrix Q. Q is similar to A Aᵀ, with A = P / sqrt(px py), whose largest eigenvalue is
  always 1 and has a known eigenvector. Removing it turns the second largest into the largest, which
  Lanczos iteration finds using only products with the cells. For symmetric GLCMs it iterates on A
  itself, which halves the work.

## CPU

`cpu.cpp` loops over voxels with OpenMP. Each CPU thread has one scratch block and reuses it.

## GPU

`cuda.cu` starts one GPU thread per voxel.

1. Image, levels and mask are copied to the GPU once.
2. The number of voxels per launch is what fits in 80% of free memory, at most 1,048,576.
   Scratch and results per voxel: about 5 KB (radius 1), 18 KB (radius 2), 45 KB (radius 3).
3. `map_kernel` runs `voxel_features()` on each thread and writes that voxel's 93 results.
4. Results are copied back and written into the maps by several CPU threads, and the next batch
   starts.

Threads never write to shared memory, so there are no locks, atomics or ordering effects.

Scratch arrays are **interleaved**: element k of every voxel is adjacent in memory. The 32 threads
of a warp usually read element k together, so one wide memory access serves them all. On the CPU the
same code has stride 1.

`--fmad=false` disables fused multiply-add: PyRadiomics has special cases for values that are
exactly 0, and fusing makes equal products differ in the last digit.

### Measured speed

Full maps of STS_030/CT (108,144 voxels, 93 features) on an A100 80 GB PCIe, commit `e300d4e`, before
the counting, table and output changes above. The CPU is this library on 40 cores of a Xeon 6448Y.

| Radius | GPU total | GPU kernel only | CPU, 40 cores |
|---|---|---|---|
| 1 | 0.19 s | 0.04 s | 0.32 s |
| 2 | 0.38 s | 0.22 s | 0.78 s |
| 3 | 0.94 s | 0.76 s | 1.80 s |

(Unmasked.) Block size made no difference. Fewer than about 65,000 voxels per launch is slower.

### Limits

- All feature math is float64. Consumer GeForce cards are much slower at it than data centre cards.
- Threads in a warp wait for the slowest one. Flood fill and Lanczos take a different number of steps
  per voxel.

## Whole-ROI features on the GPU

One thread per image voxel adds to shared matrices with atomics. GLSZM zones use a lock-free
union-find. Formulas, first-order and shape features run on the host.
