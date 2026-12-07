cmake_minimum_required(VERSION 3.16)
project(SAD_Project LANGUAGES C CXX)

# Optional Fortran: the IGRF14 reference implementation
# (cpp/environment/IGRF14.f).  When a Fortran compiler is present it is
# compiled into sad_environment and exposed as sad_py.igrf14_*; otherwise the
# build is unchanged and the binding is omitted.
include(CheckLanguage)
check_language(Fortran)
if(CMAKE_Fortran_COMPILER)
    enable_language(Fortran)
    set(SAD_WITH_IGRF14 ON CACHE BOOL "Build the IGRF14 Fortran reference")
    message(STATUS "SAD_Project: IGRF14 Fortran reference enabled")
else()
    set(SAD_WITH_IGRF14 OFF CACHE BOOL "Build the IGRF14 Fortran reference")
    message(WARNING "SAD_Project: no Fortran compiler; IGRF14 reference disabled")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Default to an optimized build. Without this, CMake compiles with NO -O flag
# at all (-O0), which alone costs roughly 3-5x on this workload.
# Override with: cmake -DCMAKE_BUILD_TYPE=Debug ..
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING
        "Build type (Release=-O3, Debug=-g, RelWithDebInfo=-O2 -g)" FORCE)
    message(STATUS "SAD_Project: CMAKE_BUILD_TYPE not set, defaulting to Release (-O3)")
endif()

# Native code generation for the local (single-machine) build.  -ffp-contract=off
# keeps the arithmetic bit-identical to the portable build (no FMA contraction),
# so the goldens and the ABI parity checks stay valid; only the instruction
# selection changes.  Turn off for a redistributable binary:
#   cmake -DSAD_NATIVE=OFF ..
# Measured on the M-series host: -march=native was 2-4% SLOWER than the
# default arm64 target and shifts results by ~1e-8 deg (vectorised dot
# products reorder the summation), so it is off by default.
option(SAD_NATIVE "compile for the host CPU (-march=native, no FMA contraction)" OFF)
if(SAD_NATIVE AND (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU"))
    add_compile_options(-march=native -ffp-contract=off)
endif()

# Paths.  Everything is discovered relative to the source tree so the project
# builds after being moved or cloned elsewhere; override any of these with -D.
set(SAD_ROOT ${CMAKE_CURRENT_SOURCE_DIR})
set(SAD_ENV_ROOT "${SAD_ROOT}/../env" CACHE PATH "Python virtualenv root (development)")

file(GLOB _sad_site_packages "${SAD_ENV_ROOT}/lib/python*/site-packages")
if(_sad_site_packages)
    list(GET _sad_site_packages 0 SAD_SITE_PACKAGES)
endif()
list(APPEND CMAKE_PREFIX_PATH "${SAD_ENV_ROOT}" ${_sad_site_packages})

# Eigen 3: vendored copy first, then the Python env, then system locations.
set(EIGEN_INCLUDE "" CACHE PATH "Eigen 3 include directory")
if(NOT EIGEN_INCLUDE)
    set(_sad_eigen_candidates "${SAD_ROOT}/third_party/eigen")
    foreach(_sp ${_sad_site_packages})
        list(APPEND _sad_eigen_candidates "${_sp}/bsk_sdk/include/eigen3")
    endforeach()
    list(APPEND _sad_eigen_candidates
        "${SAD_ENV_ROOT}/include/eigen3"
        /opt/homebrew/include/eigen3
        /usr/local/include/eigen3
        /usr/include/eigen3)
    foreach(_c ${_sad_eigen_candidates})
        if(EXISTS "${_c}/Eigen/Dense")
            set(EIGEN_INCLUDE "${_c}")
            break()
        endif()
    endforeach()
endif()
if(NOT EIGEN_INCLUDE)
    message(FATAL_ERROR
        "Eigen 3 headers not found. Install Eigen3, vendor it at third_party/eigen, "
        "or configure with -DEIGEN_INCLUDE=/path/to/eigen3")
endif()
message(STATUS "SAD_Project: Eigen at ${EIGEN_INCLUDE}")

if(NOT PYTHON_EXECUTABLE)
    file(GLOB _sad_pythons "${SAD_ENV_ROOT}/bin/python3*")
    if(_sad_pythons)
        list(GET _sad_pythons 0 PYTHON_EXECUTABLE)
    endif()
endif()

include_directories(${SAD_ROOT}/cpp ${SAD_ROOT}/cpp/core ${EIGEN_INCLUDE})

# Core library
add_library(sad_core STATIC
    cpp/core/sad_core_dummy.cpp
    cpp/core/sad_timing.cpp
)
# sad_core is header-only; dummy keeps target. Add sources as needed.

# Optional Heyoka Taylor integrator backend.  The RK4 mission kernel remains
# the baseline and does not depend on Heyoka.
option(SAD_WITH_HEYOKA "Build the Heyoka Taylor integrator backend" ON)
set(SAD_HEYOKA_FOUND FALSE)
if(SAD_WITH_HEYOKA)
    find_package(heyoka CONFIG QUIET HINTS ${SAD_ROOT}/../env/lib/cmake/heyoka)
    if(heyoka_FOUND)
        set(SAD_HEYOKA_FOUND TRUE)
        message(STATUS "SAD_Project: Heyoka backend enabled (${heyoka_DIR})")
    else()
        message(WARNING "SAD_Project: Heyoka not found; building RK4-only backend")
    endif()
endif()

# Submodules
add_subdirectory(cpp/dynamics)
# Native NRLMSISE-00 + IGRF-13 environment models (public-domain C + C++ port).
add_subdirectory(cpp/external_environment)
add_subdirectory(cpp/actuators)
add_subdirectory(cpp/sensors)
add_subdirectory(cpp/environment)
add_subdirectory(cpp/estimation)
add_subdirectory(cpp/control)
add_subdirectory(cpp/guidance)
add_subdirectory(cpp/mission)
if(SAD_HEYOKA_FOUND)
    add_subdirectory(cpp/heyoka_dynamics)
endif()
add_subdirectory(cpp/simulation)
add_subdirectory(cpp/mission_batch)
add_subdirectory(cpp/est_kernel)

# Python bindings
find_package(pybind11 CONFIG QUIET
    HINTS ${SAD_ENV_ROOT}/lib/cmake/pybind11
    PATHS ${_sad_site_packages}
    PATH_SUFFIXES pybind11/share/cmake/pybind11)
if(pybind11_FOUND)
    add_subdirectory(cpp/python_bindings)
endif()

# Tests are Python-side (pytest) driving the pybind module.
