cmake_minimum_required(VERSION 3.16)
project(sad_embedded LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(SAD_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)

# Locate Eigen (same search as the main project)
set(EIGEN_INCLUDE "" CACHE PATH "Eigen 3 include directory")
if(NOT EIGEN_INCLUDE)
    file(GLOB _sad_eigen_candidates
        "${SAD_ROOT}/../env/lib/python*/site-packages/bsk_sdk/include/eigen3"
        "/opt/homebrew/include/eigen3" "/usr/local/include/eigen3")
    foreach(_c ${_sad_eigen_candidates})
        if(EXISTS "${_c}/Eigen/Dense")
            set(EIGEN_INCLUDE "${_c}")
            break()
        endif()
    endforeach()
endif()
if(NOT EIGEN_INCLUDE OR NOT EXISTS "${EIGEN_INCLUDE}/Eigen/Dense")
    message(FATAL_ERROR "Eigen 3 not found; set -DEIGEN_INCLUDE=/path/to/eigen3")
endif()

# Core
file(GLOB SAD_CORE_SRC "${SAD_ROOT}/cpp/core/*.cpp")
add_library(sad_core STATIC ${SAD_CORE_SRC})
target_include_directories(sad_core PUBLIC
    ${SAD_ROOT}/cpp ${SAD_ROOT}/cpp/core ${EIGEN_INCLUDE})

# Dynamics (control links it)
file(GLOB SAD_DYN_SRC "${SAD_ROOT}/cpp/dynamics/*.cpp")
add_library(sad_dynamics STATIC ${SAD_DYN_SRC})
target_include_directories(sad_dynamics PUBLIC
    ${SAD_ROOT}/cpp ${SAD_ROOT}/cpp/dynamics ${SAD_ROOT}/cpp/core ${EIGEN_INCLUDE})
target_link_libraries(sad_dynamics PUBLIC sad_core)

# Estimation (AttUkf + QRAUKF)
file(GLOB SAD_EST_SRC "${SAD_ROOT}/cpp/estimation/*.cpp")
add_library(sad_estimation STATIC ${SAD_EST_SRC})
target_include_directories(sad_estimation PUBLIC
    ${SAD_ROOT}/cpp ${SAD_ROOT}/cpp/estimation ${SAD_ROOT}/cpp/core ${EIGEN_INCLUDE})
target_link_libraries(sad_estimation PUBLIC sad_core)

# Control
file(GLOB SAD_CTRL_SRC "${SAD_ROOT}/cpp/control/*.cpp")
add_library(sad_control STATIC ${SAD_CTRL_SRC})
target_include_directories(sad_control PUBLIC
    ${SAD_ROOT}/cpp ${SAD_ROOT}/cpp/control ${SAD_ROOT}/cpp/core ${EIGEN_INCLUDE})
target_link_libraries(sad_control PUBLIC sad_core sad_dynamics)

# Single shared kernel: estimation + control only (no simulation)
add_library(sad_embedded SHARED
    ${SAD_ROOT}/cpp/estimation/sad_att_ukf.cpp
    ${SAD_ROOT}/cpp/estimation/sad_qraukf.cpp
    ${SAD_ROOT}/cpp/control/sad_controller_quat_pd.cpp)
target_include_directories(sad_embedded PUBLIC
    ${SAD_ROOT}/cpp ${SAD_ROOT}/cpp/estimation ${SAD_ROOT}/cpp/control
    ${SAD_ROOT}/cpp/core ${EIGEN_INCLUDE})
target_link_libraries(sad_embedded PUBLIC sad_core sad_dynamics sad_estimation sad_control)
set_target_properties(sad_embedded PROPERTIES
    OUTPUT_NAME "sad_embedded"
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
