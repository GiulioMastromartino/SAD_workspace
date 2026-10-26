add_library(sad_simulation STATIC
    sad_single_run.cpp
    sad_dispersion.cpp
)
target_include_directories(sad_simulation PUBLIC
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/core
    ${CMAKE_SOURCE_DIR}/cpp/simulation
    ${CMAKE_SOURCE_DIR}/cpp/dynamics
    ${CMAKE_SOURCE_DIR}/cpp/actuators
    ${CMAKE_SOURCE_DIR}/cpp/sensors
    ${CMAKE_SOURCE_DIR}/cpp/environment
    ${CMAKE_SOURCE_DIR}/cpp/control
    ${CMAKE_SOURCE_DIR}/cpp/guidance
    ${CMAKE_SOURCE_DIR}/cpp/estimation
    ${CMAKE_SOURCE_DIR}/cpp/mission
    ${EIGEN_INCLUDE})
target_link_libraries(sad_simulation PUBLIC
    sad_core sad_dynamics sad_actuators sad_sensors sad_environment sad_control sad_guidance
    sad_estimation sad_mission)
