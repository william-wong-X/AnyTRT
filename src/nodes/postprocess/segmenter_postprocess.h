#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <cuda_runtime.h>

#include "anytrt/postprocessor.h"
#include "anytrt/types.h"

namespace anytrt
{

class SegmenterPostprocessor : public IPostprocessor
{
public:
    SegmenterPostprocessor() = default;

    void configure(nvinfer1::ICudaEngine* engine) override;
    void process(
        const void* device_output,
        int batch_size,
        void* result) override;

private:
    int num_classes_ = 0;
    int height_ = 0;
    int width_ = 0;
    std::vector<int32_t> host_buffer_;
};

} // namespace anytrt
