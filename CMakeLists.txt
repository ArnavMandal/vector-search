cmake_minimum_required(VERSION 3.20)
project(vector_search LANGUAGES CXX)

# The Makefile remains the quickest CPU build. CMake adds the optional CUDA
# backend. Without VS_ENABLE_CUDA, nothing here needs the CUDA toolkit.
option(VS_ENABLE_CUDA "Build the CUDA exact-search backend" OFF)
option(VS_CUDA_EMULATOR "CPU-only build: emulate the CUDA candidate contract for tests" OFF)
option(VS_FORCE_SCALAR "Compile out the NEON/AVX2 kernels" OFF)
option(VS_BUILD_PYTHON "Build the pybind11 module when pybind11 is available" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
find_package(Threads REQUIRED)

# Same workaround as the Makefile: some Apple Command Line Tools installs keep
# the libc++ headers only inside the SDK.
if(APPLE)
  include(CheckIncludeFileCXX)
  check_include_file_cxx(cstddef VS_HAVE_CSTDDEF)
  if(NOT VS_HAVE_CSTDDEF)
    execute_process(COMMAND xcrun --show-sdk-path OUTPUT_VARIABLE VS_SDK OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(EXISTS "${VS_SDK}/usr/include/c++/v1/cstddef")
      include_directories(SYSTEM "${VS_SDK}/usr/include/c++/v1")
    endif()
  endif()
endif()

if(VS_ENABLE_CUDA AND VS_CUDA_EMULATOR)
  message(FATAL_ERROR "VS_ENABLE_CUDA and VS_CUDA_EMULATOR are mutually exclusive")
endif()

add_library(vector_search STATIC
  src/index.cpp src/storage.cpp src/distance.cpp src/hnsw.cpp src/gpu_search.cpp)
target_include_directories(vector_search PUBLIC include)
target_link_libraries(vector_search PUBLIC Threads::Threads)
if(MSVC)
  target_compile_options(vector_search PRIVATE /W4)
else()
  # Host-compiler warnings only: nvcc rejects -Wall and friends.
  target_compile_options(vector_search PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
endif()
if(VS_FORCE_SCALAR)
  target_compile_definitions(vector_search PRIVATE VS_FORCE_SCALAR)
endif()

if(VS_ENABLE_CUDA)
  # Kaggle offers T4 (sm_75) and P100 (sm_60). Override for other GPUs, e.g.
  # -DCMAKE_CUDA_ARCHITECTURES=native on a machine with a GPU.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 60 70 75 80 86 89 90)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  # Without this, CMake derives CUDA's dialect from CMAKE_CXX_STANDARD (20),
  # which older CMake releases cannot express for nvcc. CUDA sources use C++17.
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  target_sources(vector_search PRIVATE src/cuda/backend.cu)
  # -lineinfo maps profiler and sanitizer reports to source lines at no runtime cost.
  # Fast math stays off: the exactness certificate assumes IEEE float32 rounding.
  target_compile_options(vector_search PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--ptxas-options=-v>")
  set_target_properties(vector_search PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
                                                 CUDA_SEPARABLE_COMPILATION OFF)
  target_link_libraries(vector_search PUBLIC CUDA::cudart)
  add_executable(transfer-bench tools/transfer_bench.cu)
  target_link_libraries(transfer-bench PRIVATE CUDA::cudart)
else()
  target_sources(vector_search PRIVATE src/cuda/stub.cpp)
  if(VS_CUDA_EMULATOR)
    target_compile_definitions(vector_search PRIVATE VS_CUDA_EMULATOR)
  endif()
endif()

add_executable(vector-search src/cli.cpp)
target_link_libraries(vector-search PRIVATE vector_search)

enable_testing()
foreach(test engine accelerators gpu)
  add_executable(test-${test} tests/${test}.cpp)
  target_link_libraries(test-${test} PRIVATE vector_search)
  target_include_directories(test-${test} PRIVATE src)
  add_test(NAME ${test} COMMAND test-${test})
endforeach()
add_test(NAME cli COMMAND sh ${CMAKE_SOURCE_DIR}/tests/cli.sh $<TARGET_FILE:vector-search>
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

if(VS_BUILD_PYTHON)
  find_package(Python3 COMPONENTS Interpreter Development.Module)
  if(Python3_FOUND)
    execute_process(COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
                    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
  find_package(pybind11 CONFIG QUIET)
  if(pybind11_FOUND)
    pybind11_add_module(vector_search_python python/bindings.cpp)
    set_target_properties(vector_search_python PROPERTIES OUTPUT_NAME vector_search)
    target_link_libraries(vector_search_python PRIVATE vector_search)
    target_include_directories(vector_search_python PRIVATE src)
    add_test(NAME python COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_python.py)
    set_tests_properties(python PROPERTIES ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:vector_search_python>")
  else()
    message(STATUS "pybind11 not found; skipping the Python module")
  endif()
endif()
