@echo off
setlocal

REM Run from the repository root inside "x64 Native Tools Command Prompt for VS"
set CL=/Zc:preprocessor

if not exist build mkdir build

echo [1/3] Compiling primary benchmark (src\bitonic_benchmark.cu)...
nvcc -O3 -std=c++17 src\bitonic_benchmark.cu -o build\bitonic_benchmark.exe
if errorlevel 1 (
    echo Build failed. Make sure you are running inside an x64 Native Tools Command Prompt with nvcc on PATH.
    exit /b 1
)

echo [2/3] Running benchmark (GPU warm-up + 5 repetitions per size, 2^16 to 2^24)...
build\bitonic_benchmark.exe
if errorlevel 1 (
    echo Benchmark execution failed.
    exit /b 1
)

echo [3/3] Done. Output written to improved_sorting_results.csv in the current directory.
endlocal
