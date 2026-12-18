# Experiment 8 — Evaluation Report: Parallel Sorting on the GPU

This document maps every requirement from the **Theme 8 of 10: Parallel Sorting on the GPU** rubric ([`assignment_brief.png`](assignment_brief.png)) and the 5 checkpoint slides ([`Experiment8_Parallel_Sorting_Presentation.pptx`](Experiment8_Parallel_Sorting_Presentation.pptx)) directly to the source code, datasets, charts, and execution screenshots in this repository.

---

## 1. Environment & Tools

| Component | Observed Configuration | Evidence |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti (16 GB VRAM) | [`01_gpu_check_nvidia_smi.jpeg`](../assets/screenshots/01_gpu_check_nvidia_smi.jpeg) |
| Driver / CUDA UMD | Driver 617.14 / CUDA 13.4 | [`01_gpu_check_nvidia_smi.jpeg`](../assets/screenshots/01_gpu_check_nvidia_smi.jpeg) |
| CUDA Compiler | `nvcc` (CUDA Toolkit 13.4) | [`03_preprocessor_fix_and_first_run_start.jpeg`](../assets/screenshots/03_preprocessor_fix_and_first_run_start.jpeg) |
| Host Compiler | MSVC `cl.exe` 14.52.36725 (`x64`, VS 2026 v18.10.2) with `CL=/Zc:preprocessor` | [`01_gpu_check_nvidia_smi.jpeg`](../assets/screenshots/01_gpu_check_nvidia_smi.jpeg), [`03_preprocessor_fix_and_first_run_start.jpeg`](../assets/screenshots/03_preprocessor_fix_and_first_run_start.jpeg) |
| GPU Timing | `cudaEvent_t` (`cudaEventRecord`, `cudaEventSynchronize`, `cudaEventElapsedTime`) | [`src/bitonic_benchmark.cu`](../src/bitonic_benchmark.cu#L168-L190) |
| CPU Timing | `std::chrono::high_resolution_clock` around `std::sort` (C++17) | [`src/bitonic_benchmark.cu`](../src/bitonic_benchmark.cu#L73-L89) |
| Input Range | $2^{16}$ (65,536) to $2^{24}$ (16,777,216) random `int` keys (`mt19937(42)`, range `[0, 1000000]`) | [`src/bitonic_benchmark.cu`](../src/bitonic_benchmark.cu#L115-L139) |

---

## 2. Checkpoint-by-Checkpoint Walkthrough

### Checkpoint 1 — Sorting Concept
- **Why sorting is hard to parallelise:** Naive comparison-based sorts introduce data-dependent branches and dynamic swap locations across passes.
- **Compare-exchange & bitonic network:** A bitonic sorting network fixes the comparison topology in advance so every pair at a given step is disjoint and can execute independently in parallel.
- **8-element walkthrough (Slide 1):** 8 keys require $\log_2(8) = 3$ stages and $\frac{3 \times 4}{2} = 6$ steps (`k=2,j=1` → `k=4,j=2` → `k=4,j=1` → `k=8,j=4` → `k=8,j=2` → `k=8,j=1`), with 4 independent compare-exchange pairs per step.

### Checkpoint 2 — Bitonic Sort Kernel
- **Implementation:** `bitonicSortKernel` and `runBitonic` in [`src/bitonic_benchmark.cu`](../src/bitonic_benchmark.cu#L25-L64).
- **Thread mapping:** One thread per index `i = blockIdx.x * blockDim.x + threadIdx.x` (256 threads/block). Each thread computes `ixj = i ^ j`, and only the lower-index thread (`if (ixj > i && ixj < n)`) performs the compare-swap to prevent duplicate/racy writes.
- **Direction rule:** `bool ascending = ((i & k) == 0);` swaps when `(data[i] > data[ixj]) == ascending`.
- **Stage/step complexity & power-of-two constraint:**
  - Stages: $\log_2(n)$ (`k = 2, 4, ..., n`)
  - Kernel launches (steps): $\frac{\log_2(n)(\log_2(n)+1)}{2}$ — **136 passes** at $2^{16}$, **210 passes** at $2^{20}$, **300 passes** at $2^{24}$.
  - Total work: $O(n \log^2 n)$.
  - Size constraint: Standard bitonic sort requires $n$ to be a power of 2 (hence $2^{16}$ through $2^{24}$).

### Checkpoint 3 — Library and CPU Runs & Timing Methodology
- **Identical input & correctness reference:** For each size $n$, one random `std::vector<int>` is generated (`mt19937(42)`), sorted once into `reference`, and passed identically to CPU `std::sort`, GPU Bitonic sort, and GPU `thrust::sort`.
- **Timing separation:**
  - **CPU time:** Host wall-clock duration around `std::sort` only.
  - **GPU kernel time:** Measured purely on-device using `cudaEvent_t` around `runBitonic` / `thrust::sort`.
  - **GPU total (end-to-end) time:** Host `high_resolution_clock` spanning `Host -> Device` `cudaMemcpy`, GPU sort + synchronization, and `Device -> Host` `cudaMemcpy`.
- **Benchmark hygiene (Run 1 → Run 2):**
  - **Run 1** ([`archive/bitonic_sort_backup.cu`](../archive/bitonic_sort_backup.cu), [`results/sorting_results.csv`](../results/sorting_results.csv)) performed a single un-warmed run, causing the first CUDA launch at $2^{16}$ to absorb ~267 ms of CUDA context initialization (`0.0136x`).
  - **Run 2** ([`src/bitonic_benchmark.cu`](../src/bitonic_benchmark.cu), [`results/improved_sorting_results.csv`](../results/improved_sorting_results.csv)) performs an explicit GPU warm-up (`1024` elements) plus a per-size warm-up, then averages **5 timed repetitions** per method and verifies `is_sorted(actual) && actual == reference` on every single repetition.

### Checkpoint 4 — Results Table & Verification

Primary benchmark results from [`results/improved_sorting_results.csv`](../results/improved_sorting_results.csv) (Run 2, 5-run averages, all outputs verified **PASSED**):

| Size | $n$ | CPU Avg (ms) | Bitonic Kernel (ms) | Bitonic Total (ms) | Thrust Kernel (ms) | Thrust Total (ms) | Bitonic Speedup | Thrust Speedup | Verification |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| $2^{16}$ | 65,536 | 3.3248 | 0.9776 | 1.1539 | 0.1088 | 0.2683 | 2.88× | 12.39× | PASSED |
| $2^{17}$ | 131,072 | 7.0965 | 1.0519 | 1.2788 | 0.1307 | 0.3864 | 5.55× | 18.37× | PASSED |
| $2^{18}$ | 262,144 | 14.8892 | 1.4790 | 1.9064 | 0.3685 | 0.7598 | 7.81× | 19.60× | PASSED |
| $2^{19}$ | 524,288 | 31.5023 | 1.9588 | 2.7077 | 0.4821 | 1.1410 | 11.63× | 27.61× | PASSED |
| $2^{20}$ | 1,048,576 | 67.2790 | 2.0616 | 3.4820 | 0.8058 | 2.3709 | 19.32× | 28.38× | PASSED |
| $2^{21}$ | 2,097,152 | 144.4260 | 3.8397 | 6.6361 | 0.9317 | 3.7065 | 21.76× | 38.97× | PASSED |
| $2^{22}$ | 4,194,304 | 295.4010 | 6.7629 | 12.1913 | 1.3294 | 8.0879 | **24.23×** | 36.52× | PASSED |
| $2^{23}$ | 8,388,608 | 619.3120 | 25.7167 | 37.6966 | 2.1546 | 13.7711 | 16.43× | 44.97× | PASSED |
| $2^{24}$ | 16,777,216 | 1201.6000 | 87.7471 | 109.6470 | 3.9168 | 25.1791 | 10.96× | **47.72×** | PASSED |

![Execution time and speedup chart](../assets/charts/speedup_chart.png)

### Checkpoint 5 — Analysis & Industry Relevance
1. **Why `thrust::sort` outperforms custom Bitonic sort:**
   - **Algorithmic complexity:** For 32-bit integer keys, Thrust dispatches a tuned **radix sort** ($O(n)$ digit passes) rather than $O(n \log^2 n)$ comparisons.
   - **Global-memory traffic:** Custom Bitonic sort performs 300 separate global-memory kernel passes at $2^{24}$, spilling out of GPU cache past $2^{22}$ (kernel time jumps from `6.76 ms` at $2^{22}$ to `87.75 ms` at $2^{24}$, reducing Bitonic speedup from `24.23x` to `10.96x`). Thrust keeps kernel time at `3.92 ms` at $2^{24}$ (~22.4× faster kernel).
2. **Transfer overhead & GPU payoff boundary:**
   - Once warmed up, **no crossover was observed in $2^{16}\text{–}2^{24}$** even when PCIe H2D + D2H copy time is included (Thrust achieves `12.39x` even at $2^{16}$).
   - However, at $2^{24}$, PCIe data transfer accounts for `25.18 - 3.92 = 21.26 ms` (**~84.4%** of Thrust's total execution time), showing that GPU sorting is most beneficial when data already resides on the device or feeds subsequent GPU stages.
3. **Industry relevance:** GPU-accelerated sorting is used in **database engines** (e.g., GPU query execution for `ORDER BY`, sort-merge joins, and index builds) and **recommendation systems** (ranking and sorting large candidate key/score sets).
