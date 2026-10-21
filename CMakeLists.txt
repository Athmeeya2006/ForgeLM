cmake_minimum_required(VERSION 3.16)
project(forgelm CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# CLAUDE.md mandate: -O3 -march=native -fopenmp. NOT -ffast-math.
# FORGE_ARCH lets portable builds (Docker images, release binaries) target a
# baseline instead of the build host: x86-64-v3 = AVX2+FMA (Haswell, 2013+);
# armv8-a for arm64. Kernels without AVX2 fall back to scalar code.
set(FORGE_ARCH "native" CACHE STRING "value passed to -march")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=${FORGE_ARCH}")

find_package(OpenMP REQUIRED)

# Put bench / server / parity at build/ root so `./build/bench` works (CLAUDE.md §6).
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

enable_testing()
add_subdirectory(engine)
