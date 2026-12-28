cmake_minimum_required(VERSION 3.24)
project(AnotherInferencetool VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(AIT_ENABLE_CUDA "Enable CUDA 13 sm_86 kernels & Dual-GPU runtime" ON)
option(AIT_ENABLE_IO_URING "Enable Linux liburing async NVMe O_DIRECT reader" ON)
option(AIT_ENABLE_NVML "Enable NVIDIA NVML GPU hardware telemetry" ON)
option(AIT_ENABLE_FFMPEG "Enable FFmpeg/libjpeg/libpng native multimodal preprocessing" ON)
option(AIT_BUILD_TESTS "Build C++20/CUDA unit tests and micro-benchmarks" ON)

set(AIT_CUDA_ARCH "86" CACHE STRING "Target CUDA SM architecture (RTX 3060 = 86)")

find_package(Threads REQUIRED)
find_package(PkgConfig QUIET)

# ---------------------------------------------------------------------------
# CUDA 13 (Ampere sm_86)
# ---------------------------------------------------------------------------
if(AIT_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_ARCHITECTURES ${AIT_CUDA_ARCH})
endif()

# ---------------------------------------------------------------------------
# Optional System Dependencies (liburing, NVML, FFmpeg, libjpeg, libpng)
# ---------------------------------------------------------------------------
set(AIT_URING_LIBS "")
set(AIT_HAS_IO_URING 0)
if(AIT_ENABLE_IO_URING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_library(LIBURING_LIB NAMES uring)
  find_path(LIBURING_INCLUDE NAMES liburing.h)
  if(LIBURING_LIB AND LIBURING_INCLUDE)
    set(AIT_HAS_IO_URING 1)
    list(APPEND AIT_URING_LIBS ${LIBURING_LIB})
    message(STATUS "Found liburing: ${LIBURING_LIB} (${LIBURING_INCLUDE})")
  else()
    message(WARNING "liburing not found; falling back to pread in IoUringReader")
  endif()
endif()

set(AIT_NVML_LIBS "")
set(AIT_NVML_INCLUDES "")
set(AIT_HAS_NVML 0)
if(AIT_ENABLE_NVML)
  find_library(NVML_LIB NAMES nvidia-ml PATHS /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64/stubs)
  find_path(NVML_INCLUDE NAMES nvml.h PATHS /usr/include /usr/local/cuda/include)
  if(NVML_LIB AND NVML_INCLUDE)
    set(AIT_HAS_NVML 1)
    list(APPEND AIT_NVML_LIBS ${NVML_LIB})
    list(APPEND AIT_NVML_INCLUDES ${NVML_INCLUDE})
    message(STATUS "Found NVML: ${NVML_LIB} (${NVML_INCLUDE})")
  else()
    message(WARNING "NVML not found; TelemetryCollector will omit NVML GPU counters")
  endif()
endif()

set(AIT_MEDIA_LIBS "")
set(AIT_MEDIA_INCLUDES "")
set(AIT_HAS_FFMPEG 0)
if(AIT_ENABLE_FFMPEG AND PkgConfig_FOUND)
  pkg_check_modules(FFMPEG QUIET libavformat libavcodec libswscale libavutil)
  if(FFMPEG_FOUND)
    set(AIT_HAS_FFMPEG 1)
    list(APPEND AIT_MEDIA_LIBS ${FFMPEG_LINK_LIBRARIES})
    list(APPEND AIT_MEDIA_INCLUDES ${FFMPEG_INCLUDE_DIRS})
    message(STATUS "Found FFmpeg: ${FFMPEG_LIBRARIES}")
  else()
    message(WARNING "FFmpeg dev packages not found; VisionPreprocessor video decode disabled")
  endif()
  find_package(JPEG QUIET)
  find_package(PNG QUIET)
  if(JPEG_FOUND)
    list(APPEND AIT_MEDIA_LIBS JPEG::JPEG)
  endif()
  if(PNG_FOUND)
    list(APPEND AIT_MEDIA_LIBS PNG::PNG)
  endif()
endif()

set(AIT_ZLIB_LIBS "")
set(AIT_HAS_ZLIB 0)
find_package(ZLIB QUIET)
if(ZLIB_FOUND)
  set(AIT_HAS_ZLIB 1)
  list(APPEND AIT_ZLIB_LIBS ZLIB::ZLIB)
  message(STATUS "Found ZLIB: ${ZLIB_LIBRARIES}")
else()
  message(WARNING "zlib not found; HTTP Content-Encoding gzip/deflate decompression disabled")
endif()

# Common interface target carrying headers, feature defines, and strict warnings.
add_library(ait_common INTERFACE)
target_include_directories(ait_common INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(ait_common INTERFACE
  AIT_ENABLE_CUDA=$<BOOL:${AIT_ENABLE_CUDA}>
  AIT_ENABLE_IO_URING=${AIT_HAS_IO_URING}
  AIT_ENABLE_NVML=${AIT_HAS_NVML}
  AIT_ENABLE_FFMPEG=${AIT_HAS_FFMPEG}
  AIT_ENABLE_ZLIB=${AIT_HAS_ZLIB}
)
target_compile_options(ait_common INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)

# ---------------------------------------------------------------------------
# Module 1: ait_core (owned by @repo-core)
# ---------------------------------------------------------------------------
add_library(ait_core STATIC
  src/core/json.cpp
  src/core/config.cpp
  src/core/cuda_utils.cpp
  src/core/arena.cpp
  src/core/io_uring_reader.cpp
  src/core/pack_loader.cpp
  src/core/telemetry_json.cpp
)
target_link_libraries(ait_core PUBLIC ait_common Threads::Threads ${AIT_URING_LIBS})
if(AIT_HAS_IO_URING)
  target_include_directories(ait_core PRIVATE ${LIBURING_INCLUDE})
endif()
if(AIT_ENABLE_CUDA)
  target_link_libraries(ait_core PUBLIC CUDA::cudart)
endif()

# ---------------------------------------------------------------------------
# Module 2: ait_comm (owned by @kernels)
# ---------------------------------------------------------------------------
if(AIT_ENABLE_CUDA)
  set(AIT_COMM_SRCS src/comm/phb_allreduce.cu)
else()
  set(AIT_COMM_SRCS src/comm/phb_allreduce_stub.cpp)
endif()
add_library(ait_comm STATIC ${AIT_COMM_SRCS})
target_link_libraries(ait_comm PUBLIC ait_core)

# ---------------------------------------------------------------------------
# Module 3: ait_kernels (owned by @kernels)
# ---------------------------------------------------------------------------
if(AIT_ENABLE_CUDA)
  set(AIT_KERNELS_SRCS
    src/kernels/ops_common.cu
    src/kernels/prefill_tc_gemm.cu
    src/kernels/marlin_w4a16_moe.cu
    src/kernels/gated_deltanet.cu
    src/kernels/qsa_sparse_attn.cu
    src/kernels/vit_kernels.cu
  )
else()
  set(AIT_KERNELS_SRCS src/kernels/kernels_host_stub.cpp)
endif()
add_library(ait_kernels STATIC ${AIT_KERNELS_SRCS})
target_link_libraries(ait_kernels PUBLIC ait_core)
if(AIT_ENABLE_CUDA)
  target_link_libraries(ait_kernels PUBLIC CUDA::cublas)
endif()

# ---------------------------------------------------------------------------
# Module 4: ait_host (owned by @runtime-host)
# ---------------------------------------------------------------------------
add_library(ait_host STATIC
  src/host/engram_table.cpp
  src/host/kv_tier_mgr.cpp
  src/host/prefix_cache.cpp
  src/host/vision_preproc.cpp
  src/host/tokenizer.cpp
  src/host/telemetry_collector.cpp
)
target_link_libraries(ait_host PUBLIC ait_core ${CMAKE_DL_LIBS} ${AIT_NVML_LIBS} ${AIT_MEDIA_LIBS} ${AIT_ZLIB_LIBS})
if(AIT_HAS_NVML)
  target_include_directories(ait_host PRIVATE ${AIT_NVML_INCLUDES})
endif()
if(AIT_HAS_FFMPEG)
  target_include_directories(ait_host PRIVATE ${AIT_MEDIA_INCLUDES})
endif()

# ---------------------------------------------------------------------------
# Module 5: ait_runtime (owned by @runtime-host)
# ---------------------------------------------------------------------------
add_library(ait_runtime STATIC
  src/runtime/vision_streamer.cpp
  src/runtime/mtp_scheduler.cpp
  src/runtime/suffix_drafter.cpp
  src/runtime/model_runner.cpp
)
target_link_libraries(ait_runtime PUBLIC ait_core ait_comm ait_kernels ait_host)

# ---------------------------------------------------------------------------
# Module 6: ait-server executable (owned by @runtime-host)
# ---------------------------------------------------------------------------
add_executable(ait-server
  src/server/web_search.cpp
  src/server/http_server.cpp
  src/server/main.cpp
)
target_link_libraries(ait-server PRIVATE ait_runtime)

# ---------------------------------------------------------------------------
# Tests & Benchmarks
# ---------------------------------------------------------------------------
if(AIT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
