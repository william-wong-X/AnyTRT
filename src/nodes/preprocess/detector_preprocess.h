#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/cudawarping.hpp>
#include <cuda_runtime.h>

#include "anytrt/preprocessor.h"

namespace anytrt
{

class DetectorPreprocessor : public IPreprocessor
{
public:
    DetectorPreprocessor() = default;
    DetectorPreprocessor(
        const std::vector<float>& mean,
        const std::vector<float>& std,
        bool use_letterbox = true);

    void configure(nvinfer1::ICudaEngine* engine) override;
    void process(
        const void* input_data,
        void* device_output,
        int batch_size) override;

private:
    int input_h_ = 0;
    int input_w_ = 0;
    bool use_letterbox_ = true;
    std::vector<float> mean_{0.0f, 0.0f, 0.0f};
    std::vector<float> std_{1.0f, 1.0f, 1.0f};
};

} // namespace anytrt
