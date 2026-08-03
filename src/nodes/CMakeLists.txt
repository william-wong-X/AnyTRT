enable_language(CUDA)

add_library(anytrt_nodes STATIC
    kernels/cuda_kernels.cu
    preprocess/classifier_preprocess.cpp
    preprocess/detector_preprocess.cpp
    preprocess/segmenter_preprocess.cpp
    preprocess/generic_preprocess.cpp
    postprocess/classifier_postprocess.cpp
    postprocess/detector_postprocess.cpp
    postprocess/segmenter_postprocess.cpp
    postprocess/depth_postprocess.cpp
    postprocess/feature_extractor_postprocess.cpp
    postprocess/super_resolution_postprocess.cpp
    postprocess/ocr_postprocess.cpp
    postprocess/pose_postprocess.cpp
    processor_registration.cpp
)

target_include_directories(anytrt_nodes
    PUBLIC ${CMAKE_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/preprocess
            ${CMAKE_CURRENT_SOURCE_DIR}/postprocess
)

target_link_libraries(anytrt_nodes PUBLIC
    TensorRT::TensorRT
    CUDA::cudart
    ${OpenCV_LIBS}
)

set_target_properties(anytrt_nodes PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "89"
)
