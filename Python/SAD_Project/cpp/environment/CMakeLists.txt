add_library(sad_environment STATIC
    sad_env_sun.cpp
    mag_field.cpp
    atmosphere.cpp
    eclipse.cpp
    albedo.cpp
    planet_ephem.cpp
    sc_location.cpp
    ground.cpp
    space_weather.cpp
    solar_flux.cpp
)
target_include_directories(sad_environment PUBLIC ${CMAKE_SOURCE_DIR}/cpp ${CMAKE_SOURCE_DIR}/cpp/environment ${CMAKE_SOURCE_DIR}/cpp/core ${EIGEN_INCLUDE})
target_link_libraries(sad_environment PUBLIC sad_core)

# Optional IGRF-14 reference (Fortran).  The wrapper igrf14.cpp is only
# compiled when the Fortran compiler was found; SAD_WITH_IGRF14 is propagated
# to sad_py so the binding is omitted otherwise.
if(SAD_WITH_IGRF14)
    target_sources(sad_environment PRIVATE IGRF14.f igrf14.cpp)
    target_compile_definitions(sad_environment PUBLIC SAD_WITH_IGRF14)
    find_library(SAD_GFORTRAN_LIBRARY NAMES gfortran
        HINTS ${CMAKE_Fortran_IMPLICIT_LINK_DIRECTORIES})
    find_library(SAD_QUADMATH_LIBRARY NAMES quadmath
        HINTS ${CMAKE_Fortran_IMPLICIT_LINK_DIRECTORIES})
    if(SAD_GFORTRAN_LIBRARY)
        target_link_libraries(sad_environment PUBLIC ${SAD_GFORTRAN_LIBRARY})
    endif()
    if(SAD_QUADMATH_LIBRARY)
        target_link_libraries(sad_environment PUBLIC ${SAD_QUADMATH_LIBRARY})
    endif()
endif()
