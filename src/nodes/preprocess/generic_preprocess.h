#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/cudawarping.hpp>
#include <cuda_runtime.h>

#include "anytrt/preprocessor.h"
#include "anytrt/model_type.h"

namespace anytrt
{

class GenericPreprocessor : public IPreprocessor
{
public:
    GenericPreprocessor() = default;
    GenericPreprocessor(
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
    std::vector<float> mean_{0.0f, 0.0f, 0.0f};
    std::vector<float> std_{1.0f, 1.0f, 1.0f};
};

} // namespace anytrt
