cmake_minimum_required(VERSION 3.18)
project(AnyTRT LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# CUDA
find_package(CUDAToolkit REQUIRED)

# Root path for third-party dependencies
set(ANYTRT_3RDPARTY_DIR ${CMAKE_SOURCE_DIR}/3rdparty)

# TensorRT
list(APPEND CMAKE_MODULE_PATH ${CMAKE_SOURCE_DIR}/cmake)
set(TensorRT_ROOT ${ANYTRT_3RDPARTY_DIR}/TensorRT-10.15.1.29)
find_package(TensorRT REQUIRED)

# OpenCV
set(OpenCV_DIR ${ANYTRT_3RDPARTY_DIR}/opencv-4.13.0/lib/cmake/opencv4)
find_package(OpenCV REQUIRED)

# Eigen3 (header-only, config file missing target configs)
set(Eigen3_INCLUDE_DIR ${ANYTRT_3RDPARTY_DIR}/engine-5.0.0/include/eigen3)
if(NOT TARGET Eigen3::Eigen)
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${Eigen3_INCLUDE_DIR}"
    )
endif()

# nlohmann/json (header-only)
set(nlohmann_json_INCLUDE_DIRS ${ANYTRT_3RDPARTY_DIR}/json-3.12.0/include)
find_package(nlohmann_json 3.12 QUIET)
if(NOT nlohmann_json_FOUND)
    add_library(nlohmann_json::nlohmann_json INTERFACE IMPORTED)
    set_target_properties(nlohmann_json::nlohmann_json PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${nlohmann_json_INCLUDE_DIRS}"
    )
endif()

# Project include directory
include_directories(${CMAKE_SOURCE_DIR}/include)

add_subdirectory(src)
add_subdirectory(tests)
