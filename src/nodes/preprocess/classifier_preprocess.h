#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/cudawarping.hpp>
#include <cuda_runtime.h>

#include "anytrt/preprocessor.h"

namespace anytrt
{

class ClassifierPreprocessor : public IPreprocessor
{
public:
    ClassifierPreprocessor() = default;
    ClassifierPreprocessor(
        const std::vector<float>& mean,
        const std::vector<float>& std);

    void configure(nvinfer1::ICudaEngine* engine) override;
    void process(
        const void* input_data,
        void* device_output,
        int batch_size) override;

private:
    int input_h_ = 0;
    int input_w_ = 0;
    std::vector<float> mean_{0.485f, 0.456f, 0.406f};
    std::vector<float> std_{0.229f, 0.224f, 0.225f};
    std::vector<float> host_buffer_;
};

} // namespace anytrt
