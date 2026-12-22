# Performance Tuning & HPC Deployment Guide

RELION-5 Neon automatically adapts to GPU architecture, L2 cache size, free VRAM, and host RAM at runtime. Following the guidelines below ensures peak GPU utilization and zero OOMs across workstations and SLURM clusters.

---

## 1. Recommended Job Sizing by Hardware Tier

| Workstation / GPU Tier | `Refine3D` / `Class3D` (MPI) | `Class2D` / `InitialModel` (VDAM, No MPI) | Bayesian Polishing (`relion_motion_refine`) |
|---|---|---|---|
| **High-VRAM 2-GPU** (e.g. 2x RTX 4090 / RTX PRO 4000, 20-24 GiB, 24-48T, 256-512 GiB RAM) | `mpirun -np 3 ... --gpu 0:1 --j 8 --pool 64` (or `100`-`128`, persistent `RELION_LOCAL_CACHE_DIR` or `--scratch_dir`, **no `--preread_images`**) | `relion_refine --grad --gpu 0,1 --j 12 --pool 100` (2-GPU fastest for 2D VDAM & 3D `InitialModel` in `v5.0.4`) | **CPU default**: `--j 24`; **2-GPU MPI**: `-np 2 --gpu 0:1 --j 8` (ties 24C Zen 4, beats 12C Zen 4) |
| **Mid/Tight-VRAM 1-GPU / Heterogeneous 2-GPU** (e.g. RTX 3080 Ti 12 GiB + RTX 2080 Ti 11 GiB / RTX 5000 16 GiB, 14-28T, 128 GiB RAM) | `mpirun -np 3 ... --gpu 0:1 --j 6 --pool 64` (or `--gpu 0:0` on 1-GPU; `-np 2 --gpu 0` for `Class3D`, **no `--preread_images`**) | `relion_refine --grad --gpu 0,1 --j 12 --pool 100` (2-GPU beats 1-GPU even on heterogeneous `3080 Ti + 2080 Ti`) | **2-GPU MPI**: `-np 2 --gpu 0:1 --j 6` (`27.2 s` on 14C host); **1-GPU host**: CPU `--j 14`-`24` |
| **Low-RAM Workstation** (64 GiB RAM, 4C/8T CPU, 11-16 GiB GPU) | `mpirun -np 3 ... --gpu 0:0 --j 4 --pool 64` for `Refine3D` (`-np 2 --gpu 0` for `Class3D`, NVMe `--scratch_dir`) | `relion_refine --grad --gpu 0 --j 4 --pool 64` | **2-GPU MPI**: `-np 2 --gpu 0:1 --j 4` (`52.8 s`); **CPU low-RAM**: `--sbs --j 8` (`~4.6 GiB` peak RSS) |

---

## 2. Streaming vs `--preread_images`

- **Prefer NVMe `--scratch_dir` streaming over `--preread_images`** on large datasets (`> 50k` particles or box `>= 360px`).
- Empirical 88-case sweep results on EMPIAR-10028 (`360^3`, 105k particles, 2x RTX 4090):
  - **Streaming (`--j 8 --pool 64..128`)**: `77.2 s` per 3 global iterations, `59 GiB` host RAM, `98-99%` p95 GPU utilization.
  - **`--preread_images`**: `111.5 s` (`44%` slower) and `150 GiB` host RAM (`2.6x` more RAM).
- **High-`--j` thread scaling (`v5.0.3` adaptive GPU scorer cap)**: In `v5.0.0`, setting `--j 12` to `--j 24` per MPI follower on `360^3` slowed iterations by `5-21%` due to OpenMP/CUDA stream contention. Starting in `v5.0.3`, `RELION_REFINE_THR_OPT=1` automatically caps concurrent 3D GPU E-step scorer threads (`RELION_MAX_GPU_SCORERS`) while keeping full `--j` threads for CPU/FFTW/M-step/I/O, so `--j 12` (`33.6 s` on 4090, `42.8 s` on Blackwell) and `--j 24` (`33.7 s` on 4090) now run within `~4%` of `--j 8` (`32.3 s` / `41.6 s`). Still avoid running 2 MPI ranks per GPU (`-np 5 -j 4`), which adds `21-33%` overhead vs `-np 3 -j 8`.
- **Network storage (`RELION_LOCAL_CACHE_DIR` / `--scratch_dir` / `--auto_scratch`)**: Whenever raw stacks live on shared NFS/NAS, configure `RELION_LOCAL_CACHE_DIR=/local/nvme/relion_cache` (and `RELION_LOCAL_CACHE_GB`, see [`STORAGE_AND_SLURM_CACHE.md`](STORAGE_AND_SLURM_CACHE.md)). The source-mirrored persistent cache populates lazily on first pass for both non-MPI and MPI jobs, hits **100% local NVMe** from Iteration 2 onward, and survives every downstream `Select` / `Class2D` / `Class3D` subset with zero NFS reads. Legacy `--scratch_dir`, `--keep_scratch`, `--reuse_scratch`, `--preread_images`, and `--auto_scratch` remain 100% supported and take precedence whenever explicitly passed.

---

## 3. Multi-GPU MPI vs Single-Process VDAM & Opt-In Blush Precision

- **3D Auto-Refine & 3D Classification (`--pad 2`)**: Use `mpirun -np (N_gpus + 1)` (1 leader + 1 follower per GPU, e.g. `-np 3 --gpu 0:1`).
- **VDAM (`Class2D --grad` & `InitialModel --denovo_3dref --grad`)**: Always run **non-MPI `relion_refine`**. In `v5.0.4`, `RELION_VDAM_MGPU_OPT=1` (default ON) eliminates the multi-GPU VDAM host/allocator bottleneck so **2-GPU (`--gpu 0,1`) now beats 1-GPU (`--gpu 0`) on every 2-GPU workstation** (`108.0 s` vs `127.6 s` on RTX 4090; `116.0 s` vs `136.4 s` on Blackwell; `131.4 s` vs `165.5 s` on RTX 4000 Ada; `177.7 s` vs `195.1 s` on heterogeneous RTX 3080 Ti + RTX 2080 Ti). Multi-GPU `--gpu 0,1` also scales cleanly for 3D `InitialModel --denovo_3dref --grad` via GPU-resident FP64 VDAM M-step (`RELION_DIRECT_PPREF_MGPU=1`).
- **Opt-In `RELION_BLUSH_PRECISION=auto` (OFF by default)**: Leaves Blush at stock-identical `FP32` unless set. When opted in (`RELION_BLUSH_PRECISION=auto`), `v5.0.4`'s startup UNet microbenchmark (`RELION_BLUSH_AUTO_BENCH=1`) measures real `fp32` vs `bf16` latency on each GPU and automatically picks `bf16` only where it is strictly faster (`Blackwell sm_120`: `bf16` `1.27x-1.31x` faster) while staying on `fp32`/TF32 on GPUs where cuDNN 3D conv BF16 is slower (`Ada sm_89`, `Ampere sm_86`, `Turing sm_75`). So `RELION_BLUSH_PRECISION=auto` is now safe to enable on heterogeneous clusters without risking Ada regressions.

---

## 4. Bayesian Polishing: CPU vs `--gpu` Guidance

- **2-GPU MPI GPU Polishing (`v5.0.3+` async pipelining)**: With `RELION_POLISH_GPU_ASYNC=1` (default ON), exact-FP64 **2-GPU MPI (`mpirun -np 2 ... --gpu 0:1`)** beats matched-core CPU polishing across all **5 workstations** in `v5.0.7`: `24C Zen 4` (`13.7 s` vs `15.4 s` CPU), `12C Blackwell` (`14.0 s` vs `23.8 s` CPU), `12C Ada` (`16.5 s` vs `24.7 s` CPU), `14C Skylake-X` (`23.7 s` vs `34.3 s` CPU), and `4C Kaby Lake` (`46.1 s` vs `74.5 s` CPU).
- **Default CPU engine (`RELION_POLISH_CPU_ENGINE=1`)** remains fastest on single-GPU workstations with >= 12 CPU cores (`15.4 s` on 24C Zen 4, `18.4-18.7 s` with HT on 12C Zen 4, `28.8 s` with HT on 14C Skylake-X, `0.999994` mean CC vs Stock) because compressed TIFF movie decoding is split across all host cores.
- **Use `--sbs`** on 64 GiB RAM hosts when running CPU polishing to cap host RSS to `~4.6 GiB` while retaining strong speedups (`6.2x-11x`).

---

## 4A. CPU-Only `Class3D --skip_align` (SPA & STA, `v5.0.7`)

- When running **CPU-only** `Class3D --skip_align` (omitting `--gpu`, e.g., on high-core CPU nodes or very large multi-class runs), `v5.0.7` automatically dispatches across **3 runtime SIMD tiers** (**AVX-512** -> graceful **AVX2+FMA** -> portable scalar/OpenMP) with `min voxel CC = 1.000000000000` vs Stock RELION 5.1.1.
- A single compiled binary runs safely on both AVX-512 CPUs (Zen 4, Skylake-X, Sapphire Rapids) and AVX2-only CPUs (e.g., i7-7700K) with zero illegal-instruction traps; override with `RELION_CPU_SIMD=avx512|avx2|scalar` for testing.
- For large `K` (`K >= 6`), `RELION_CPU_3D_CLASS_PAR=1` automatically parallelizes per-class 3D M-step/setup within available host RAM while keeping small `K <= 4` on full multi-threaded `fftw3_omp`.

---

## 5. SLURM & Shared-Workstation Best Practices

- **Cgroup & CPU Affinity**: RELION-5 Neon's MPI affinity widener (`RELION_BB6_AFFINITY`) and Bayesian Polishing worker pool (`m11_affinity.cpp`) inspect `sched_getaffinity` and live `/proc/meminfo` `MemAvailable`, ensuring co-scheduled SLURM jobs never oversubscribe CPU cores or exhaust system RAM.
- **Shared GPUs**: Because the 3-tier dynamic VRAM allocator coordinates live VRAM usage via PCI-bus shared memory (`GpuPressureShm`), multiple jobs can safely share GPUs without manual `--free_gpu_memory` flags.
- **Shared `/dev/shm` IPC**: Persistent `Blush` and `spIsoNet` daemons use `/dev/shm` for zero-disk-bloat tensor exchange; ensure SLURM jobs leave sufficient `/dev/shm` headroom (`>= 4-8 GiB` per concurrent Blush refinement).
- **Locale Safety**: Export `LC_NUMERIC=C` in SLURM job scripts (and pass `mpirun -x LC_NUMERIC=C`) on non-English systems so STAR floating-point values are never corrupted by comma decimal separators.
- **Mixed-GPU PCI Ordering**: On heterogeneous multi-GPU workstations (e.g. pairing a Quadro RTX 5000 with an RTX 2080 Ti), export `CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA device indices (`--gpu 0`, `--gpu 1`) match `nvidia-smi` rather than CUDA's default `FASTEST_FIRST` order.
- **SLURM Shared NVMe Cache & `RELION_QUEUE_USE=Yes`**: See [`STORAGE_AND_SLURM_CACHE.md`](STORAGE_AND_SLURM_CACHE.md) for the recommended persistent `/local/nvme/relion_cache` + ephemeral `$SLURM_TMPDIR` layout so SLURM epilog does not wipe warm particle caches between jobs, and always use `RELION_QUEUE_USE=Yes` (not `1`) for Stock RELION 5.1.1 GUI compatibility.
- **OpenMP Wait Policy on Many-Core MPI Hosts**: On high-core-count multi-rank MPI hosts (e.g. 24-64+ logical CPUs running `mpirun -np 3` or concurrent jobs), export `OMP_WAIT_POLICY=PASSIVE` (and pass `mpirun -x OMP_WAIT_POLICY=PASSIVE`) so GNU `libgomp` puts idle OpenMP worker threads to sleep between barriers rather than busy-spinning, reducing cross-rank contention on non-smooth prime-factor 3D FFT boxes.
