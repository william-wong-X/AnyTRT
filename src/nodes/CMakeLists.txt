add_library(anytrt_nodes STATIC
    preprocess/classifier_preprocess.cpp
    preprocess/detector_preprocess.cpp
    preprocess/segmenter_preprocess.cpp
    postprocess/classifier_postprocess.cpp
    postprocess/detector_postprocess.cpp
    postprocess/segmenter_postprocess.cpp
    processor_registration.cpp
)

target_include_directories(anytrt_nodes
    PUBLIC ${CMAKE_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/preprocess
            ${CMAKE_CURRENT_SOURCE_DIR}/postprocess
)

target_link_libraries(anytrt_nodes PUBLIC
    TensorRT::TensorRT
    CUDA::cudart
    ${OpenCV_LIBS}
)
