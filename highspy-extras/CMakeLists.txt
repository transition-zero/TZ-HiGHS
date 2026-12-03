# CMakeLists.txt for highspy-extras wheel
# The wheel only wraps the standalone highs_extras shared library.
# Use the dedicated extras-library mode so the top-level build adds the
# highs_extras target and installs it into the highspy-extras package.

cmake_minimum_required(VERSION 3.15...3.27)

# Resolve parent repo from either current dir (sdist) or parent (standard build)
if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/extern/CMakeLists.txt")
    set(_PARENT_DIR "${CMAKE_CURRENT_LIST_DIR}")
else()
    set(_PARENT_DIR "${CMAKE_CURRENT_LIST_DIR}/..")
endif()

list(APPEND CMAKE_MODULE_PATH "${_PARENT_DIR}/cmake")
include(vcpkg)
project(highs_extras LANGUAGES C CXX)

add_subdirectory("${_PARENT_DIR}/extern" "${CMAKE_CURRENT_BINARY_DIR}/extern")

install(TARGETS highs_extras
    RUNTIME DESTINATION highspy_extras
    LIBRARY DESTINATION highspy_extras
)

# TZ-HiGHS: licence texts of everything linked into the library go in the
# wheel's .dist-info/licenses (OpenBLAS only where it is built in)
if(DEFINED SKBUILD_METADATA_DIR)
    include("${_PARENT_DIR}/cmake/highs-licenses.cmake")
    set(_highs_licenses_openblas)
    if(BUILD_OPENBLAS)
        set(_highs_licenses_openblas OPENBLAS)
    endif()
    highs_install_licenses("${_PARENT_DIR}" "${SKBUILD_METADATA_DIR}/licenses"
        ${_highs_licenses_openblas})
endif()
