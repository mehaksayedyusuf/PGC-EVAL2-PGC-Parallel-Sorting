# Experiment 8 — Parallel Sorting on the GPU (CUDA Bitonic Sort vs. Thrust vs. CPU)

> **Evaluation Target:** Theme 8 of 10 — *Parallel Sorting on the GPU*  
> **Hardware / Toolchain:** NVIDIA GeForce RTX 5060 Ti (16 GB VRAM) · CUDA 13.4 (`nvcc`) · MSVC 14.52 (`C++17`) · Windows x64

This repository implements a custom **CUDA Bitonic Sort** kernel and benchmarks it end-to-end against **NVIDIA Thrust (`thrust::sort`)** and single-threaded **CPU `std::sort`** across array sizes **$2^{16}$ (65,536) to $2^{24}$ (16,777,216)** integers, with automated correctness verification, CUDA-event kernel timing, and PCIe transfer accounting.

---

## 1. Evaluator Quick-Navigation Matrix

| Rubric Item | What to Inspect | Repository Location |
|---|---|---|
| **Assignment Brief & Rubric** | Theme 8 aim, tools, 5 checkpoints, expected outputs | [`docs/assignment_brief.png`](docs/assignment_brief.png) |
| **5-Slide Presentation Deck** | Checkpoints 01–05 slides | [`docs/Experiment8_Parallel_Sorting_Presentation.pptx`](docs/Experiment8_Parallel_Sorting_Presentation.pptx) |
| **Full Checkpoint Report** | Detailed CP1–CP5 walkthrough, methodology, and analysis | [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md) |
| **Primary Deliverable Code** | Bitonic kernel, Thrust, CPU baseline, warm-up, 5-run average, verification | [`src/bitonic_benchmark.cu`](src/bitonic_benchmark.cu) |
| **Stream-Based Variant** | Alternative `cudaStream_t` implementation ($2^{16}, 2^{18}, 2^{20}, 2^{22}, 2^{24}$) | [`src/bitonic_sort.cu`](src/bitonic_sort.cu) |
| **Run 1 Baseline (Archived)** | Initial un-warmed single-run source (generated `sorting_results.csv`) | [`archive/bitonic_sort_backup.cu`](archive/bitonic_sort_backup.cu) |
| **Primary Results CSV** | Averaged timings & speedups ($2^{16}\text{–}2^{24}$) | [`results/improved_sorting_results.csv`](results/improved_sorting_results.csv) |
| **Run 1 Raw Results CSV** | Un-warmed run showing CUDA context cold-start cost at $2^{16}$ | [`results/sorting_results.csv`](results/sorting_results.csv) |
| **Performance Chart** | Log-scale execution time & speedup plot + generator script | [`assets/charts/speedup_chart.png`](assets/charts/speedup_chart.png) · [`scripts/plot_results.py`](scripts/plot_results.py) |
| **Terminal Verification Proof** | 11 chronological screenshots (GPU check, compile, Run 1, Run 2 `PASSED`) | [`assets/screenshots/`](assets/screenshots/) |

---

## 2. Repository Structure

```text
.
├── README.md                                  # Project overview, rubric matrix, build & results summary
├── CMakeLists.txt                             # CMake configuration for bitonic_benchmark & bitonic_sort
├── .gitignore                                 # Ignores compiled binaries (*.exe, *.obj, build/, etc.)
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
    └── screenshots/
        ├── 01_gpu_check_nvidia_smi.jpeg
        ├── 02_setup_and_cl_exe_error.jpeg
        ├── 03_preprocessor_fix_and_first_run_start.jpeg
        ├── 04_first_run_2e16_to_2e18.jpeg
        ├── 05_first_run_2e18_to_2e21.jpeg
        ├── 06_first_run_2e22_to_2e24.jpeg
        ├── 07_build_improved_benchmark.jpeg
        ├── 08_improved_2e16_to_2e19.jpeg
        ├── 09_improved_2e19_to_2e22.jpeg
        ├── 10_improved_2e22_to_2e24.jpeg
        └── 11_final_directory_listing.jpeg
```

---

## 3. Build & Reproduction Instructions

### Option A — Windows Batch Script (Recommended)
Open **x64 Native Tools Command Prompt for VS** at the repository root and run:

```bat
scripts\build_and_run.bat
```

### Option B — Direct `nvcc` Compilation
```bat
set CL=/Zc:preprocessor
nvcc -O3 -std=c++17 src\bitonic_benchmark.cu -o bitonic_benchmark.exe
bitonic_benchmark.exe
```

> **Note:** On CUDA 13.x with MSVC 14.5x, `set CL=/Zc:preprocessor` is required so MSVC uses the standard-conforming preprocessor expected by CUDA/CCCL headers. Running `bitonic_benchmark.exe` writes `improved_sorting_results.csv` to the current working directory; archived reference datasets live in [`results/`](results/).

### Option C — CMake
```bat
cmake -B build
cmake --build build --config Release
```

### Regenerate Charts
```bash
python scripts/plot_results.py
```

---

## 4. Benchmark Methodology & Verification

Implemented in [`src/bitonic_benchmark.cu`](src/bitonic_benchmark.cu):

1. **Identical Inputs:** Each size $n \in \{2^{16}, \dots, 2^{24}\}$ uses one seeded random `std::vector<int>` (`mt19937(42)`, values in `[0, 1,000,000]`).
2. **Warm-up & Averaging:** Performs a global GPU warm-up (`1024` elements) plus a per-size warm-up for both Bitonic sort and Thrust before timing **5 repetitions** per size.
3. **Timing Separation:**
   - **CPU time:** `std::chrono::high_resolution_clock` around `std::sort`.
   - **GPU kernel time:** `cudaEvent_t` (`cudaEventRecord` / `cudaEventSynchronize` / `cudaEventElapsedTime`) around the sort call only.
   - **GPU total time:** `high_resolution_clock` covering `Host -> Device` copy + kernel execution + `Device -> Host` copy.
4. **Correctness Verification:** Every GPU repetition is checked via `verify()` (`std::is_sorted` and exact equality `actual == reference`) against the CPU-sorted reference array. All runs reported **`PASSED`**.

---

## 5. Summary Results (Run 2 — Improved Benchmark)

Source: [`results/improved_sorting_results.csv`](results/improved_sorting_results.csv) (5-run averages, times in **ms**, speedups computed as `CPU_Avg_ms / GPU_Total_Avg_ms`).

| Array Size | $n$ | CPU Avg (ms) | Bitonic Kernel (ms) | Bitonic Total (ms) | Thrust Kernel (ms) | Thrust Total (ms) | Bitonic Speedup | Thrust Speedup | Verification |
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

![Sorting Time and Speedup Comparison](assets/charts/speedup_chart.png)

### Key Takeaways
- **Cold-start discovery (Run 1 vs. Run 2):** Without warm-up ([`results/sorting_results.csv`](results/sorting_results.csv)), the first CUDA call at $2^{16}$ absorbed ~267.65 ms of driver/context initialization (`0.0136×`). Warm-up in Run 2 reduced Bitonic kernel time at $2^{16}$ to `0.9776 ms` (`2.88×` speedup).
- **Thrust vs. Bitonic:** `thrust::sort` wins at every tested size (reaching **47.72×** at $2^{24}$) because it uses a tuned $O(n)$ radix sort rather than $O(n \log^2 n)$ compare-exchange passes (300 global-memory passes at $2^{24}$).
- **Bitonic cache cliff:** Bitonic speedup peaks at **$2^{22}$ (24.23×)** and drops to **10.96×** at $2^{24}$ as working set exceeds cache and global-memory traffic scales faster than CPU `std::sort`.
- **PCIe transfer share:** No CPU/GPU crossover occurs in $2^{16}\text{–}2^{24}$ after warm-up, but at $2^{24}$ data transfer accounts for **~84.4%** (`21.26 ms` of `25.18 ms`) of Thrust's total time.
- **Industry relevance:** GPU sorting accelerates **database query execution** (`ORDER BY`, sort-merge joins, index builds) and **recommendation systems** (ranking large candidate key sets).

---

## 6. Execution Evidence (Screenshot Index)

| # | Screenshot | What It Verifies |
|---:|---|---|
| 01 | [`01_gpu_check_nvidia_smi.jpeg`](assets/screenshots/01_gpu_check_nvidia_smi.jpeg) | RTX 5060 Ti detection, CUDA 13.4 driver, `cl.exe` x64 path |
| 02 | [`02_setup_and_cl_exe_error.jpeg`](assets/screenshots/02_setup_and_cl_exe_error.jpeg) | Desktop workspace setup & initial `nvcc`/`cl.exe` error |
| 03 | [`03_preprocessor_fix_and_first_run_start.jpeg`](assets/screenshots/03_preprocessor_fix_and_first_run_start.jpeg) | `CL=/Zc:preprocessor` fix, successful `nvcc` build, start of Run 1 |
| 04 | [`04_first_run_2e16_to_2e18.jpeg`](assets/screenshots/04_first_run_2e16_to_2e18.jpeg) | Run 1 output ($2^{16}\text{–}2^{18}$), showing 267.65 ms cold-start spike at $2^{16}$ |
| 05 | [`05_first_run_2e18_to_2e21.jpeg`](assets/screenshots/05_first_run_2e18_to_2e21.jpeg) | Run 1 output ($2^{18}\text{–}2^{21}$), `Sorted: YES` |
| 06 | [`06_first_run_2e22_to_2e24.jpeg`](assets/screenshots/06_first_run_2e22_to_2e24.jpeg) | Run 1 output ($2^{22}\text{–}2^{24}$) & `sorting_results.csv` completion |
| 07 | [`07_build_improved_benchmark.jpeg`](assets/screenshots/07_build_improved_benchmark.jpeg) | Compiling `bitonic_benchmark.cu` with `-O3 -std=c++17` |
| 08 | [`08_improved_2e16_to_2e19.jpeg`](assets/screenshots/08_improved_2e16_to_2e19.jpeg) | Run 2 GPU warm-up & verified results ($2^{16}\text{–}2^{19}$) |
| 09 | [`09_improved_2e19_to_2e22.jpeg`](assets/screenshots/09_improved_2e19_to_2e22.jpeg) | Run 2 verified results ($2^{19}\text{–}2^{22}$), Bitonic peak `24.2305x` |
| 10 | [`10_improved_2e22_to_2e24.jpeg`](assets/screenshots/10_improved_2e22_to_2e24.jpeg) | Run 2 verified results ($2^{22}\text{–}2^{24}$), Thrust peak `47.7222x` |
| 11 | [`11_final_directory_listing.jpeg`](assets/screenshots/11_final_directory_listing.jpeg) | Lab workspace artifact listing (`dir`) after both runs |
