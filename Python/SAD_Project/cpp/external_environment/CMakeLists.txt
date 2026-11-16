add_library(sad_external_environment STATIC
    sad_external_environment.cpp
    nrlmsise00/nrlmsise-00.c
    nrlmsise00/nrlmsise-00_data.c
)
target_include_directories(sad_external_environment PUBLIC
    ${CMAKE_SOURCE_DIR}/cpp
    ${CMAKE_SOURCE_DIR}/cpp/external_environment
    ${CMAKE_SOURCE_DIR}/cpp/core
    ${CMAKE_SOURCE_DIR}/cpp/dynamics
    ${EIGEN_INCLUDE})
target_link_libraries(sad_external_environment PUBLIC sad_core sad_dynamics)

# The reference NRLMSISE-00 sources are C89; do not emit the C++-only warning
# set for them.
set_source_files_properties(
    nrlmsise00/nrlmsise-00.c
    nrlmsise00/nrlmsise-00_data.c
    PROPERTIES LANGUAGE C)
