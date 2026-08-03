#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <cuda_runtime.h>

#include "anytrt/postprocessor.h"
#include "anytrt/types.h"

namespace anytrt
{

class PosePostprocessor : public IPostprocessor
{
public:
    PosePostprocessor() = default;
    PosePostprocessor(float conf_thresh, int num_keypoints);

    void configure(nvinfer1::ICudaEngine* engine) override;
    void process(
        const void* device_output,
        int batch_size,
        void* result) override;

private:
    int num_keypoints_ = 17;
    int output_h_ = 0;
    int output_w_ = 0;
    float conf_thresh_ = 0.3f;
    std::vector<float> host_buffer_;
};

} // namespace anytrt
