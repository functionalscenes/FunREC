cmake_minimum_required(VERSION 3.20)
project(ceres_bindings LANGUAGES C CXX)

# --------------------------------------------------
# Build configuration
# --------------------------------------------------
set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --------------------------------------------------
# Dependencies
# --------------------------------------------------
find_package(pybind11 CONFIG REQUIRED)
find_package(Ceres REQUIRED)
find_package(Eigen3 REQUIRED)

# --------------------------------------------------
# part_pgo module
# --------------------------------------------------
# The Python extension funrec._ceres.part_pgo
pybind11_add_module(part_pgo
    funrec/_ceres/part_pgo/part_pgo.cpp
)

target_include_directories(part_pgo PRIVATE
    funrec/_ceres/part_pgo
)

target_link_libraries(part_pgo PRIVATE
    Ceres::ceres
    Eigen3::Eigen
)

if (MSVC)
  target_compile_options(part_pgo PRIVATE /EHsc /bigobj)
else()
  target_compile_options(part_pgo PRIVATE -O3 -fPIC -Wall -Wextra)
endif()

# --------------------------------------------------
# Output directory
# --------------------------------------------------
# The compiled extension goes into the package, funrec/_ceres/
set_target_properties(part_pgo PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/funrec/_ceres"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/funrec/_ceres"
)
