# Experiment 8 — Parallel Sorting on the GPU (CUDA Bitonic Sort vs. Thrust vs. CPU)

> **Assignment Theme:** Theme 8 of 10 — *Parallel Sorting on the GPU*  
> **Hardware / Toolchain:** NVIDIA GeForce RTX 5060 Ti (16 GB VRAM) · Driver 617.14 / CUDA 13.4 (`nvcc`) · MSVC `cl.exe` 14.52 (`C++17`, Visual Studio 2026 Community v18.10.2) · Windows x64

This project implements a custom **CUDA Bitonic Sort** kernel and evaluates its end-to-end performance and correctness against **NVIDIA Thrust (`thrust::sort`)** and single-threaded **CPU `std::sort`** across power-of-two array sizes from **$2^{16}$ (65,536) to $2^{24}$ (16,777,216)** integers.

---

## Table of Contents

1. [Evaluator Quick-Navigation Matrix](#1-evaluator-quick-navigation-matrix)
2. [Repository Structure](#2-repository-structure)
3. [Aim & Assignment Scope](#3-aim--assignment-scope)
4. [Tools, Hardware & Environment Proof](#4-tools-hardware--environment-proof)
5. [Concepts & Bitonic Sort Architecture](#5-concepts--bitonic-sort-architecture)
6. [Step-by-Step Build, Troubleshooting & Reproduction](#6-step-by-step-build-troubleshooting--reproduction)
7. [Timing & Correctness Verification Methodology](#7-timing--correctness-verification-methodology)
8. [Results — Run 1 (Initial Version, Cold-Start Observation)](#8-results--run-1-initial-version-cold-start-observation)
9. [Results — Run 2 (Improved Benchmark with Warm-Up & Averaging)](#9-results--run-2-improved-benchmark-with-warm-up--averaging)
10. [Performance Graphs](#10-performance-graphs)
11. [Analysis, Observations & Industry Relevance](#11-analysis-observations--industry-relevance)
12. [Conclusion](#12-conclusion)

---

## 1. Evaluator Quick-Navigation Matrix

| Evaluation Item | Details / What It Covers | Repository Location |
|---|---|---|
| **Assignment Brief & Rubric** | Aim, setup, 5 checkpoint slide requirements, expected outputs | [`docs/assignment_brief.png`](docs/assignment_brief.png) |
| **5-Checkpoint Presentation** | Checkpoint 01–05 slides (PDF/PPTX deck) | [`docs/Experiment8_Parallel_Sorting_Presentation.pptx`](docs/Experiment8_Parallel_Sorting_Presentation.pptx) |
| **Checkpoint Report** | Concise rubric-aligned evaluation mapping (CP1–CP5) | [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md) |
| **Primary Benchmark Code** | Bitonic kernel, Thrust, CPU baseline, GPU warm-up, 5-run average, CSV export | [`src/bitonic_benchmark.cu`](src/bitonic_benchmark.cu) |
| **Stream-Based Variant** | Alternative `cudaStream_t` implementation ($2^{16}, 2^{18}, 2^{20}, 2^{22}, 2^{24}$) | [`src/bitonic_sort.cu`](src/bitonic_sort.cu) |
| **Run 1 Baseline (Archived)** | Original Run 1 source that generated `sorting_results.csv` | [`archive/bitonic_sort_backup.cu`](archive/bitonic_sort_backup.cu) |
| **Primary Results CSV (Run 2)** | Averaged times, speedups, and verification baseline ($2^{16}\text{–}2^{24}$) | [`results/improved_sorting_results.csv`](results/improved_sorting_results.csv) |
| **Run 1 Raw CSV** | Single un-warmed run showing CUDA context startup latency | [`results/sorting_results.csv`](results/sorting_results.csv) |
| **Build & Plot Automation** | CMake config, Windows batch runner, and Matplotlib chart generator | [`CMakeLists.txt`](CMakeLists.txt) · [`scripts/build_and_run.bat`](scripts/build_and_run.bat) · [`scripts/plot_results.py`](scripts/plot_results.py) |
| **Charts & Screenshots** | Log-scale time/speedup figure and 11 terminal proof screenshots | [`assets/charts/speedup_chart.png`](assets/charts/speedup_chart.png) · [`assets/screenshots/`](assets/screenshots/) |

---

## 2. Repository Structure

```text
.
├── README.md                                  # Complete documentation, proofs, and evaluation guide
├── CMakeLists.txt                             # CMake configuration for bitonic_benchmark & bitonic_sort
├── .gitignore                                 # Excludes compiled binaries (*.exe, *.obj, build/, etc.)
├── src/
│   ├── bitonic_benchmark.cu                   # [PRIMARY] Improved benchmark (warm-up + 5-run average + CSV)
│   └── bitonic_sort.cu                        # CUDA stream-based variant (powers 16, 18, 20, 22, 24)
├── archive/
│   └── bitonic_sort_backup.cu                 # Run 1 source that produced results/sorting_results.csv
├── results/
│   ├── improved_sorting_results.csv           # [PRIMARY] Run 2 averaged benchmark metrics (2^16 to 2^24)
│   └── sorting_results.csv                    # Run 1 single-run metrics (preserved for cold-start comparison)
├── scripts/
│   ├── build_and_run.bat                      # One-step Windows x64 nvcc build & benchmark runner
│   └── plot_results.py                        # Reproduces speedup_chart.png from improved_sorting_results.csv
├── docs/
│   ├── EVALUATION_REPORT.md                   # Checkpoint-by-checkpoint evaluation report (CP1–CP5)
│   ├── Experiment8_Parallel_Sorting_Presentation.pptx
│   └── assignment_brief.png
└── assets/
    ├── charts/
    │   └── speedup_chart.png
    └── screenshots/                           # 11 chronological terminal & execution proof screenshots
```

---

## 3. Aim & Assignment Scope

Sort **large arrays** using a **custom GPU bitonic sort** written in CUDA and compare its performance and correctness against:
1. A **tuned GPU library sort** (`thrust::sort` from NVIDIA Thrust), and
2. A **single-threaded CPU baseline** (`std::sort` from the C++17 Standard Library).

**Array sizes evaluated:** **$2^{16}$ (65,536) to $2^{24}$ (16,777,216)** randomly generated 32-bit integers (`std::mt19937` seeded with `42`, uniform range `[0, 1,000,000]`).

<details>
<summary>View Assignment Brief & Checkpoint Rubric (Theme 8 of 10)</summary>

![Theme 8 Assignment Brief](docs/assignment_brief.png)

</details>

---

## 4. Tools, Hardware & Environment Proof

| Component | Configuration Details |
|---|---|
| **GPU** | NVIDIA GeForce RTX 5060 Ti (16 GB VRAM — 16,311 MiB reported) |
| **Driver / CUDA Runtime** | NVIDIA Driver 617.14 · CUDA UMD 13.4 (`nvidia-smi`) |
| **CUDA Compiler** | `nvcc` from NVIDIA CUDA Toolkit v13.4 |
| **Host Compiler** | MSVC `cl.exe` v14.52.36725 (Visual Studio 2026 Community v18.10.2) |
| **OS & Shell** | Windows (`x64 Native Tools Command Prompt for VS`) |
| **GPU Timing** | CUDA Events (`cudaEvent_t`) |
| **GPU Library Sort** | NVIDIA Thrust (`thrust::sort`) |
| **CPU Baseline** | `std::sort` (C++17) with `std::chrono::high_resolution_clock` |

### Proof: GPU Detection & MSVC Toolchain Verification
Running `nvidia-smi` and `where cl` inside the x64 Native Tools Command Prompt confirms the RTX 5060 Ti, CUDA 13.4 driver, and 64-bit MSVC `cl.exe` are available:

![GPU and MSVC compiler verification via nvidia-smi and where cl](assets/screenshots/01_gpu_check_nvidia_smi.jpeg)

---

## 5. Concepts & Bitonic Sort Architecture

### 5.1 Why Sorting Is Challenging to Parallelize
General comparison-based CPU sorts (such as quicksort/introsort) rely on data-dependent branches and dynamic pivot partitions, where later comparisons depend on earlier swaps. To execute efficiently across thousands of GPU threads without complex inter-thread coordination, a GPU sort needs predictable, conflict-free data access patterns.

### 5.2 Compare-Exchange & Bitonic Sorting Networks
A **bitonic sequence** first increases monotonically and then decreases monotonically (or vice versa, e.g., `1 4 7 9 8 5 2`). By repeatedly comparing elements separated by a fixed stride `j` and swapping them when out of order, a bitonic sequence is merged into a fully sorted sequence.

In a **bitonic sorting network**:
- The comparison pairs at every step are **fixed in advance** (independent of input data values).
- Within any single step, every element belongs to **exactly one disjoint pair**, so all `n / 2` compare-exchange operations execute simultaneously on the GPU without race conditions.

#### 8-Element Bitonic Network Trace (Checkpoint 1 Example)
For `n = 8` elements, there are $\log_2(8) = 3$ stages and $\frac{3 \times 4}{2} = 6$ steps (4 independent compare-exchange pairs per step):

| Step | Parameters | Array State (`Input = [8, 3, 7, 4, 2, 6, 1, 5]`) |
|---|---|---|
| Input | — | `8, 3, 7, 4, 2, 6, 1, 5` |
| Step 1 | `k=2, j=1` | `3, 8, 7, 4, 2, 6, 5, 1` |
| Step 2 | `k=4, j=2` | `3, 4, 7, 8, 5, 6, 2, 1` |
| Step 3 | `k=4, j=1` | `3, 4, 7, 8, 6, 5, 2, 1` |
| Step 4 | `k=8, j=4` | `3, 4, 2, 1, 6, 5, 7, 8` |
| Step 5 | `k=8, j=2` | `2, 1, 3, 4, 6, 5, 7, 8` |
| Step 6 (Sorted) | `k=8, j=1` | **`1, 2, 3, 4, 5, 6, 7, 8`** |

### 5.3 CUDA Kernel Design (`src/bitonic_benchmark.cu`)
Each kernel launch executes one compare-exchange step `(k, j)` across the array using `256` threads per block (`blocks = (n + 255) / 256`):

```cpp
__global__ void bitonicSortKernel(
    int* data, unsigned int j,
    unsigned int k, unsigned int n)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    unsigned int ixj = i ^ j;

    if (ixj > i && ixj < n)
    {
        bool ascending = ((i & k) == 0);
        if ((data[i] > data[ixj]) == ascending)
        {
            int temp = data[i];
            data[i] = data[ixj];
            data[ixj] = temp;
        }
    }
}
```

- **Partner pairing (`ixj = i ^ j`):** XOR pairs index `i` with its stride-`j` partner. Checking `ixj > i && ixj < n` ensures each pair is processed by only one thread.
- **Sort direction (`(i & k) == 0`):** Alternates ascending and descending sub-sequences of length `k` to form bitonic halves before merging.
- **Complexity & Power-of-Two Constraint:**
  - Number of stages = $\log_2(n)$ (`k = 2, 4, ..., n`).
  - Number of steps (kernel launches) = $\frac{\log_2(n)(\log_2(n) + 1)}{2}$:
    - $2^{16}$ → **136 kernel passes**
    - $2^{20}$ → **210 kernel passes**
    - $2^{24}$ → **300 kernel passes**
  - Total comparison work = **$O(n \log^2 n)$**.
  - **Limitation:** Standard bitonic sort requires the array length $n$ to be a **power of two**.

### 5.4 Tuned GPU Library (`thrust::sort`) vs. CPU (`std::sort`)
- **`thrust::sort`:** NVIDIA's C++ parallel algorithm library. For 32-bit integer keys, Thrust dispatches an optimized **radix sort** ($O(n)$ digit-based passes) that avoids comparison trees and leverages shared memory and coalesced global memory access.
- **CPU `std::sort`:** Single-threaded C++17 introsort ($O(n \log n)$) serving as the baseline.

### 5.5 Kernel Time vs. Total (End-to-End) Time
- **Kernel Time:** Pure GPU sorting duration inside device memory (measured via `cudaEvent_t`).
- **Total Time:** End-to-end GPU duration including **Host → Device** copy, sorting, synchronization, and **Device → Host** copy (`GPU total = H2D + sort + D2H`). Total time is used for fair speedup comparisons against the CPU, since the CPU already holds the array in host RAM.

---

## 6. Step-by-Step Build, Troubleshooting & Reproduction

### Step 1 — Workspace Setup & Compiler PATH Pitfall
Creating the working directory outside `C:\Program Files\...` (which triggers *Access is denied*, visible in Proof 01) and compiling from a plain Command Prompt fails with `nvcc fatal : Cannot find compiler 'cl.exe' in PATH`. You must use **x64 Native Tools Command Prompt for VS**:

![Workspace setup and cl.exe PATH error outside Developer Command Prompt](assets/screenshots/02_setup_and_cl_exe_error.jpeg)

### Step 2 — Fixing the MSVC Preprocessor Error & Building Run 1
With CUDA Toolkit 13.4 and MSVC 14.52, `nvcc` initially fails with `fatal error C1189: #error: MSVC\cl.exe with traditional preprocessor is used`. Setting `set CL=/Zc:preprocessor` enables the standard-conforming preprocessor, producing `bitonic_sort.exe` (493,056 bytes) and launching Run 1:

![Preprocessor fix CL=/Zc:preprocessor, compilation, and Run 1 start](assets/screenshots/03_preprocessor_fix_and_first_run_start.jpeg)

### Step 3 — Building the Improved Benchmark (Run 2)
Because Run 1 exposed a cold-start spike at $2^{16}$, the original Run 1 file was backed up (`bitonic_sort_backup.cu`, archived in [`archive/bitonic_sort_backup.cu`](archive/bitonic_sort_backup.cu)) and [`src/bitonic_benchmark.cu`](src/bitonic_benchmark.cu) was compiled with warm-up and 5-run averaging:

```bat
set CL=/Zc:preprocessor
nvcc -O3 -std=c++17 src\bitonic_benchmark.cu -o bitonic_benchmark.exe
bitonic_benchmark.exe
```

![Backing up Run 1 source and building improved benchmark bitonic_benchmark.exe](assets/screenshots/07_build_improved_benchmark.jpeg)

### Step 4 — Automated Build & Plot Commands (This Repository)
- **Windows Batch Script (from repo root in x64 Native Tools Command Prompt):**
  ```bat
  scripts\build_and_run.bat
  ```
- **CMake:**
  ```bat
  cmake -B build
  cmake --build build --config Release
  ```
- **Regenerate Performance Chart:**
  ```bash
  python scripts/plot_results.py
  ```

### Proof: Final Lab Workspace File Listing
After completing both benchmark runs, all executables, source files, and CSV outputs (`sorting_results.csv` and `improved_sorting_results.csv`) were verified in the working directory:

![Final directory listing showing source files, executables, and CSV outputs](assets/screenshots/11_final_directory_listing.jpeg)

---

## 7. Timing & Correctness Verification Methodology

Inside [`src/bitonic_benchmark.cu`](src/bitonic_benchmark.cu):
1. **Identical Seeded Input:** For each power $p \in [16, 24]$, one `std::vector<int>` of size $n = 2^p$ is populated with `mt19937(42)` and sorted once on CPU into `reference`.
2. **GPU Warm-Up:** A global warm-up (`runBitonic(warmup, 1024)`) runs before the benchmark loop, plus a dedicated per-size warm-up for both Bitonic sort and `thrust::sort` before timed repetitions.
3. **5-Run Averaging:** Each size runs **5 repetitions** for CPU `std::sort`, GPU Bitonic sort, and GPU `thrust::sort`.
4. **CUDA Event Kernel Timing:**
   ```cpp
   CUDA_CHECK(cudaEventRecord(start));
   runBitonic(d_data, n); // or thrust::sort(ptr, ptr + n)
   CUDA_CHECK(cudaEventRecord(stop));
   CUDA_CHECK(cudaEventSynchronize(stop));
   CUDA_CHECK(cudaEventElapsedTime(&kernelMs, start, stop));
   ```
5. **End-to-End Host Timing:** `std::chrono::high_resolution_clock` wraps `cudaMemcpy(HostToDevice)` + sort + `cudaMemcpy(DeviceToHost)`.
6. **Strict Output Verification:** Every single repetition of both GPU methods checks:
   ```cpp
   bool verify(const vector<int>& actual, const vector<int>& expected) {
       return is_sorted(actual.begin(), actual.end()) && actual == expected;
   }
   ```
   If any element differs from the CPU-sorted reference, the program immediately prints `FAILED` and exits with status `1`.

---

## 8. Results — Run 1 (Initial Version, Cold-Start Observation)

Source: [`results/sorting_results.csv`](results/sorting_results.csv) / [`archive/bitonic_sort_backup.cu`](archive/bitonic_sort_backup.cu) (single un-warmed run, all times in **ms**, all outputs reported **`Sorted: YES`**).

| Array Size | $n$ | CPU `std::sort` | Bitonic Kernel | Bitonic Total | Thrust Sort | Thrust Total | Bitonic Speedup | Thrust Speedup | Verification |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| $2^{16}$ | 65,536 | 3.6443 | **267.651** | **268.038** | 1.4495 | 1.5975 | **0.0136×** | 2.28× | YES |
| $2^{17}$ | 131,072 | 7.5214 | 1.1120 | 1.2937 | 0.2275 | 0.4552 | 5.81× | 16.52× | YES |
| $2^{18}$ | 262,144 | 15.4291 | 1.8979 | 2.2235 | 0.4265 | 0.7477 | 6.94× | 20.64× | YES |
| $2^{19}$ | 524,288 | 32.1494 | 2.2171 | 2.6853 | 0.5898 | 1.0588 | 11.97× | 30.36× | YES |
| $2^{20}$ | 1,048,576 | 67.5825 | 2.4601 | 3.2844 | 0.8707 | 1.6816 | 20.58× | 40.19× | YES |
| $2^{21}$ | 2,097,152 | 142.6060 | 4.0953 | 5.6196 | 1.7887 | 3.3304 | 25.38× | 42.82× | YES |
| $2^{22}$ | 4,194,304 | 289.9070 | 7.0558 | 9.6982 | 1.6145 | 4.2832 | 29.89× | 67.68× | YES |
| $2^{23}$ | 8,388,608 | 607.9600 | 16.0907 | 21.1004 | 2.1564 | 7.5695 | 28.81× | 80.32× | YES |
| $2^{24}$ | 16,777,216 | 1165.7000 | 86.0246 | 97.1913 | 3.7747 | 15.3652 | 11.99× | 75.87× | YES |

### Proof Screenshots — Run 1 Output ($2^{16}$ to $2^{24}$)

**Sizes $2^{16}$ – $2^{18}$** *(note the 267.651 ms cold-start spike at $2^{16}$, followed by 1.112 ms at $2^{17}$)*:
![Run 1 terminal output for 2^16 to 2^18](assets/screenshots/04_first_run_2e16_to_2e18.jpeg)

**Sizes $2^{18}$ – $2^{21}$:**
![Run 1 terminal output for 2^18 to 2^21](assets/screenshots/05_first_run_2e18_to_2e21.jpeg)

**Sizes $2^{22}$ – $2^{24}$ & Completion (`sorting_results.csv` saved):**
![Run 1 terminal output for 2^22 to 2^24 and completion](assets/screenshots/06_first_run_2e22_to_2e24.jpeg)

---

## 9. Results — Run 2 (Improved Benchmark with Warm-Up & Averaging)

Source: [`results/improved_sorting_results.csv`](results/improved_sorting_results.csv) / [`src/bitonic_benchmark.cu`](src/bitonic_benchmark.cu) (5-run average after GPU warm-up, times in **ms**, every output reported **`PASSED`**).

| Array Size | $n$ | CPU Avg (ms) | Bitonic Kernel Avg (ms) | Bitonic Total Avg (ms) | Thrust Kernel Avg (ms) | Thrust Total Avg (ms) | Bitonic Speedup | Thrust Speedup | Verification |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| $2^{16}$ | 65,536 | 3.3248 | 0.977645 | 1.15390 | 0.108794 | 0.26830 | 2.88× | 12.39× | PASSED |
| $2^{17}$ | 131,072 | 7.09654 | 1.051920 | 1.27884 | 0.130714 | 0.38640 | 5.55× | 18.37× | PASSED |
| $2^{18}$ | 262,144 | 14.8892 | 1.478970 | 1.90642 | 0.368499 | 0.75978 | 7.81× | 19.60× | PASSED |
| $2^{19}$ | 524,288 | 31.5023 | 1.958840 | 2.70768 | 0.482067 | 1.14102 | 11.63× | 27.61× | PASSED |
| $2^{20}$ | 1,048,576 | 67.2790 | 2.061610 | 3.48198 | 0.805811 | 2.37090 | 19.32× | 28.38× | PASSED |
| $2^{21}$ | 2,097,152 | 144.4260 | 3.839740 | 6.63608 | 0.931674 | 3.70650 | 21.76× | 38.97× | PASSED |
| $2^{22}$ | 4,194,304 | 295.4010 | 6.762910 | 12.19130 | 1.329380 | 8.08794 | **24.23×** | 36.52× | PASSED |
| $2^{23}$ | 8,388,608 | 619.3120 | 25.716700 | 37.69660 | 2.154550 | 13.77110 | 16.43× | 44.97× | PASSED |
| $2^{24}$ | 16,777,216 | 1201.6000 | 87.747100 | 109.64700 | 3.916830 | 25.17910 | 10.96× | **47.72×** | PASSED |

### Proof Screenshots — Run 2 Output ($2^{16}$ to $2^{24}$)

**Warm-up & Sizes $2^{16}$ – $2^{19}$** *(GPU warm-up eliminates the cold-start penalty; $2^{16}$ Bitonic kernel drops from 267.651 ms to 0.977645 ms)*:
![Run 2 terminal output for GPU warm-up and 2^16 to 2^19](assets/screenshots/08_improved_2e16_to_2e19.jpeg)

**Sizes $2^{19}$ – $2^{22}$** *(Bitonic reaches peak speedup of 24.2305× at $2^{22}$)*:
![Run 2 terminal output for 2^19 to 2^22](assets/screenshots/09_improved_2e19_to_2e22.jpeg)

**Sizes $2^{22}$ – $2^{24}$ & Completion** *(Thrust reaches 47.7222× at $2^{24}$; `improved_sorting_results.csv` saved)*:
![Run 2 terminal output for 2^22 to 2^24 and completion](assets/screenshots/10_improved_2e22_to_2e24.jpeg)

---

## 10. Performance Graphs

![Execution Time and Speedup Charts (Improved Benchmark)](assets/charts/speedup_chart.png)

- **Left (Execution Time, log scale):** Both GPU Bitonic (total) and GPU Thrust (total) remain below the CPU `std::sort` curve across every tested size ($2^{16}\text{–}2^{24}$).
- **Right (Speedup over CPU):** `thrust::sort` scales upward to **47.72×** at $2^{24}$, whereas the custom Bitonic sort climbs to **24.23×** at $2^{22}$ before declining at $2^{23}$ and $2^{24}$.

---

## 11. Analysis, Observations & Industry Relevance

### 11.1 Cold-Start Overhead in Run 1 vs. Warm-Up Fix in Run 2
In Run 1, the first timed CUDA operation (`bitonicSortKernel` at $2^{16}$) absorbed one-time CUDA context creation, driver initialization, and kernel module loading (**267.651 ms**, making GPU appear `0.0136×` as fast as CPU). By $2^{17}$, the GPU was warm and ran twice the elements in **1.112 ms**. Adding an explicit warm-up and 5-run averaging in Run 2 reduced the $2^{16}$ Bitonic kernel average to **0.9776 ms** (**2.88×** end-to-end speedup).

### 11.2 Why `thrust::sort` Beats Custom Bitonic Sort
At $2^{24}$ (16,777,216 elements), `thrust::sort` is **22.4× faster** in kernel-only time (`3.92 ms` vs. `87.75 ms`) and **4.35× faster** end-to-end (`25.18 ms` vs. `109.65 ms`):
1. **Algorithmic complexity:** Thrust selects a **radix sort** for 32-bit integers ($O(n)$ digit passes) instead of $O(n \log^2 n)$ comparisons.
2. **Global-memory passes:** Custom Bitonic sort launches **300 separate global-memory passes** at $2^{24}$; Thrust performs far fewer passes over global memory.
3. **Kernel tuning:** Thrust exploits shared memory, warp-level primitives, and coalesced memory transactions.

### 11.3 Why Bitonic Speedup Peaks at $2^{22}$ (`24.23×`) and Drops
| Size | Bitonic Kernel Avg (ms) | Bitonic Speedup (Run 2) |
|---|---:|---:|
| $2^{21}$ | 3.84 ms | 21.76× |
| **$2^{22}$** | **6.76 ms** | **24.23× (peak)** |
| $2^{23}$ | 25.72 ms | 16.43× |
| $2^{24}$ | 87.75 ms | 10.96× |

Between $2^{22}$ and $2^{24}$ (4× more elements), CPU time grows ~4.07× (`295.4 ms → 1201.6 ms`), but Bitonic kernel time jumps **~12.97×** (`6.76 ms → 87.75 ms`) because the working set spills beyond GPU cache and every extra stage forces repeated full trips to global VRAM.

### 11.4 PCIe Data-Transfer Overhead & GPU Payoff Boundary
Subtracting GPU kernel time from total end-to-end time isolates the Host↔Device PCIe copy overhead:

| Size | Bitonic Copy Overhead (`Total − Kernel`) | Thrust Copy Overhead (`Total − Kernel`) | Thrust Copy Share of Total Time |
|---|---:|---:|---:|
| $2^{16}$ | 0.18 ms | 0.16 ms | ~59.4% |
| $2^{20}$ | 1.42 ms | 1.57 ms | ~66.0% |
| $2^{22}$ | 5.43 ms | 6.76 ms | ~83.6% |
| $2^{24}$ | **21.90 ms** | **21.26 ms** | **~84.4%** |

- **Crossover point:** After warm-up, **no crossover was observed** between $2^{16}$ and $2^{24}$—both GPU methods outperform CPU `std::sort` at every tested size even with PCIe transfers included.
- **Bottleneck insight:** At $2^{24}$, Thrust spends `3.92 ms` sorting and `21.26 ms` (**~84.4%**) transferring data over PCIe. GPU sorting yields its largest real-world payoff when keys already reside on the GPU or feed downstream GPU kernels.

### 11.5 Industry Relevance
Large-scale GPU sorting is foundational in **GPU-accelerated database engines** (executing `ORDER BY`, sort-merge joins, and index builds over millions of keys) and **recommendation systems** (ranking and sorting large candidate item/score sets with minimal latency).

---

## 12. Conclusion

- Implemented a custom CUDA Bitonic sort (`bitonicSortKernel`) and benchmarked it against `thrust::sort` and CPU `std::sort` across **$2^{16}$ to $2^{24}$** elements, with **100% `PASSED` output verification**.
- Eliminated the Run 1 cold-start anomaly (`267.65 ms` at $2^{16}$) through GPU warm-up and 5-run averaging in [`src/bitonic_benchmark.cu`](src/bitonic_benchmark.cu).
- Both GPU implementations beat the CPU at all tested sizes: Bitonic sort peaked at **24.23×** ($2^{22}$), while `thrust::sort` achieved up to **47.72×** ($2^{24}$, `25.18 ms` vs. `1201.60 ms` on CPU).
- Demonstrated why tuned library algorithms (radix sort with shared memory and minimal global-memory passes) dramatically outperform simple global-memory comparison kernels, and quantified PCIe copy overhead (~84.4% of Thrust's total time at $2^{24}$).
