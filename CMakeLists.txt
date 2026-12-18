cmake_minimum_required(VERSION 3.18)
project(PGC_Parallel_Sorting LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()

add_executable(bitonic_benchmark src/bitonic_benchmark.cu)
set_target_properties(bitonic_benchmark PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

add_executable(bitonic_sort src/bitonic_sort.cu)
set_target_properties(bitonic_sort PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)
