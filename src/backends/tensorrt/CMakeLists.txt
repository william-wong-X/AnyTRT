add_library(anytrt_backend STATIC
    model_loader.cpp
    tensorrt_engine.cpp
    int8_calibrator.cpp
)

target_include_directories(anytrt_backend PUBLIC ${CMAKE_SOURCE_DIR}/include)

target_link_libraries(anytrt_backend PUBLIC
    TensorRT::TensorRT
    CUDA::cudart
    ${OpenCV_LIBS}
)
