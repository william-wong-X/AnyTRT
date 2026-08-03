#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <cuda_runtime.h>

#include "anytrt/postprocessor.h"

namespace anytrt
{

class FeatureExtractorPostprocessor : public IPostprocessor
{
public:
    FeatureExtractorPostprocessor() = default;
    FeatureExtractorPostprocessor(bool l2_normalize);

    void configure(nvinfer1::ICudaEngine* engine) override;
    void process(
        const void* device_output,
        int batch_size,
        void* result) override;

private:
    int feature_dim_ = 0;
    bool l2_normalize_ = true;
    std::vector<float> host_buffer_;
};

} // namespace anytrt
