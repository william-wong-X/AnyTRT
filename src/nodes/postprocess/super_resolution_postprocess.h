#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <cuda_runtime.h>

#include "anytrt/postprocessor.h"

namespace anytrt
{

class SuperResolutionPostprocessor : public IPostprocessor
{
public:
    SuperResolutionPostprocessor() = default;
    SuperResolutionPostprocessor(int scale_factor);

    void configure(nvinfer1::ICudaEngine* engine) override;
    void process(
        const void* device_output,
        int batch_size,
        void* result) override;

private:
    int height_ = 0;
    int width_ = 0;
    int channels_ = 3;
    int scale_factor_ = 4;
    std::vector<float> host_buffer_;
};

} // namespace anytrt
