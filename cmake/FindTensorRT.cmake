# FindTensorRT.cmake
# Finds NVIDIA TensorRT headers and libraries
#
# Sets:
#   TensorRT_FOUND        - TRUE if TensorRT was found
#   TensorRT_INCLUDE_DIRS - TensorRT include directories
#   TensorRT_LIBRARIES    - TensorRT libraries to link
#
# Creates:
#   TensorRT::TensorRT imported target

find_path(TensorRT_INCLUDE_DIR
    NAMES NvInfer.h
    HINTS ${TensorRT_ROOT}/include
          $ENV{TensorRT_ROOT}/include
    PATH_SUFFIXES include
)

find_library(TensorRT_nvinfer_LIBRARY
    NAMES nvinfer
    HINTS ${TensorRT_ROOT}/lib
          $ENV{TensorRT_ROOT}/lib
    PATH_SUFFIXES lib lib64
)

find_library(TensorRT_nvonnxparser_LIBRARY
    NAMES nvonnxparser
    HINTS ${TensorRT_ROOT}/lib
          $ENV{TensorRT_ROOT}/lib
    PATH_SUFFIXES lib lib64
)

find_library(TensorRT_nvinfer_plugin_LIBRARY
    NAMES nvinfer_plugin
    HINTS ${TensorRT_ROOT}/lib
          $ENV{TensorRT_ROOT}/lib
    PATH_SUFFIXES lib lib64
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(TensorRT
    REQUIRED_VARS
        TensorRT_INCLUDE_DIR
        TensorRT_nvinfer_LIBRARY
)

if(TensorRT_FOUND)
    set(TensorRT_INCLUDE_DIRS ${TensorRT_INCLUDE_DIR})
    set(TensorRT_LIBRARIES
        ${TensorRT_nvinfer_library}
        ${TensorRT_nvonnxparser_LIBRARY}
        ${TensorRT_nvinfer_plugin_LIBRARY}
    )

    if(NOT TARGET TensorRT::TensorRT)
        add_library(TensorRT::TensorRT UNKNOWN IMPORTED)
        set_target_properties(TensorRT::TensorRT PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${TensorRT_INCLUDE_DIRS}"
            IMPORTED_LOCATION "${TensorRT_nvinfer_LIBRARY}"
            INTERFACE_LINK_LIBRARIES "${TensorRT_LIBRARIES}"
        )
    endif()
endif()

mark_as_advanced(TensorRT_INCLUDE_DIR TensorRT_nvinfer_LIBRARY TensorRT_nvonnxparser_LIBRARY TensorRT_nvinfer_plugin_LIBRARY)
