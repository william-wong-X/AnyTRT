#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <cuda_runtime.h>

#include "anytrt/postprocessor.h"

namespace anytrt
{

class DepthPostprocessor : public IPostprocessor
{
public:
    DepthPostprocessor() = default;
    DepthPostprocessor(float min_val, float max_val);

    void configure(nvinfer1::ICudaEngine* engine) override;
    void process(
        const void* device_output,
        int batch_size,
        void* result) override;

private:
    int height_ = 0;
    int width_ = 0;
    float min_val_ = 0.0f;
    float max_val_ = 1.0f;
    std::vector<float> host_buffer_;
};

} // namespace anytrt
