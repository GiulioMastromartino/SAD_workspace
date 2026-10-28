add_library(sad_est_kernel STATIC
    sad_est_kernel.cpp
)
target_include_directories(sad_est_kernel PUBLIC
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/est_kernel
    ${CMAKE_SOURCE_DIR}/cpp/core
    ${CMAKE_SOURCE_DIR}/cpp/estimation
    ${CMAKE_SOURCE_DIR}/cpp/sensors
    ${CMAKE_SOURCE_DIR}/cpp/mission_batch
    ${CMAKE_SOURCE_DIR}/cpp/dynamics
    ${CMAKE_SOURCE_DIR}/cpp/actuators
    ${CMAKE_SOURCE_DIR}/cpp/environment
    ${CMAKE_SOURCE_DIR}/cpp/control
    ${CMAKE_SOURCE_DIR}/cpp/mission
    ${CMAKE_SOURCE_DIR}/cpp/simulation
    ${EIGEN_INCLUDE}
)
target_link_libraries(sad_est_kernel PUBLIC
    sad_core
    sad_estimation
    sad_sensors
)
