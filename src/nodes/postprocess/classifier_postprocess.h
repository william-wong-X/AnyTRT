#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <cuda_runtime.h>

#include "anytrt/postprocessor.h"
#include "anytrt/types.h"

namespace anytrt
{

class ClassifierPostprocessor : public IPostprocessor
{
public:
    ClassifierPostprocessor() = default;
    ClassifierPostprocessor(int top_k);

    void configure(nvinfer1::ICudaEngine* engine) override;
    void process(
        const void* device_output,
        int batch_size,
        void* result) override;

private:
    int num_classes_ = 0;
    int top_k_ = 5;
    std::vector<float> host_buffer_;
};

} // namespace anytrt
