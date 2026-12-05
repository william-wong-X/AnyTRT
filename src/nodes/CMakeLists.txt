enable_language(CUDA)

add_library(anytrt_nodes STATIC
    kernels/cuda_kernels.cu
    stage_registration.cpp
    preprocess/stages/upload.cpp
    preprocess/stages/bgr2rgb.cpp
    preprocess/stages/resize.cpp
    preprocess/stages/letterbox.cpp
    preprocess/stages/scale.cpp
    preprocess/stages/normalize.cpp
    preprocess/stages/hwc2chw.cpp
    preprocess/stages/prepare.cpp
    postprocess/stages/conf_filter.cpp
    postprocess/stages/nms.cpp
    postprocess/stages/topk.cpp
    postprocess/stages/argmax.cpp
    postprocess/stages/yolo_decode.cpp
    postprocess/stages/depth_colormap.cpp
    postprocess/stages/l2_normalize.cpp
    postprocess/stages/ctc_decode.cpp
    postprocess/stages/denorm_to_mat.cpp
    postprocess/stages/pose_heatmap_decode.cpp
    postprocess/stages/download.cpp
)

target_include_directories(anytrt_nodes
    PUBLIC ${CMAKE_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/kernels
            ${CMAKE_CURRENT_SOURCE_DIR}/preprocess/stages
            ${CMAKE_CURRENT_SOURCE_DIR}/postprocess/stages
            ${CMAKE_SOURCE_DIR}/3rdparty/json-3.12.0/include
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
