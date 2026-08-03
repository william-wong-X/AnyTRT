#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <cuda_runtime.h>

#include "anytrt/postprocessor.h"

namespace anytrt
{

class OCRPostprocessor : public IPostprocessor
{
public:
    OCRPostprocessor() = default;
    OCRPostprocessor(const std::vector<std::string>& char_set);

    void configure(nvinfer1::ICudaEngine* engine) override;
    void process(
        const void* device_output,
        int batch_size,
        void* result) override;

private:
    std::vector<std::string> char_set_;
    int seq_len_ = 0;
    int num_classes_ = 0;
    std::vector<int32_t> host_buffer_;
};

} // namespace anytrt
