enable_language(CUDA)

add_executable(anytrt_kernel_smoke kernel_smoke.cpp)
target_include_directories(anytrt_kernel_smoke PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src/nodes
    ${CMAKE_SOURCE_DIR}/3rdparty/json-3.12.0/include
)
target_link_libraries(anytrt_kernel_smoke PRIVATE
    anytrt_backend
    anytrt_nodes
)
