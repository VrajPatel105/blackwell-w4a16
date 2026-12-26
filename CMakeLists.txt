cmake_minimum_required(VERSION 3.24)
project(blackwell_w4a16 LANGUAGES CXX CUDA)

set(TARGET w4a16)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

file(GLOB KERNEL_SRCS CONFIGURE_DEPENDS src/kernels/*.cu)

find_package(CUDAToolkit REQUIRED)

# 4-bit kernels (01, 05), checked against the oracle fixtures
add_executable(${TARGET}
  src/harness/main.cu
  src/harness/io.cu
  src/harness/compare.cu
  src/harness/timing.cu
  src/harness/ceiling.cu
  ${KERNEL_SRCS})

# plain FP16 GEMM kernels (02, 03, 04), checked against cuBLAS
add_executable(gemm_fp16
  src/harness/gemm_main.cu
  src/harness/compare.cu
  src/harness/timing.cu
  ${KERNEL_SRCS})

foreach(t ${TARGET} gemm_fp16)
  target_include_directories(${t} PRIVATE include)
  target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  target_link_libraries(${t} PRIVATE CUDA::cublas)
endforeach()