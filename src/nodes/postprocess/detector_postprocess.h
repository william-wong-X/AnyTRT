#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <cuda_runtime.h>

#include "anytrt/postprocessor.h"
#include "anytrt/types.h"

namespace anytrt
{

class DetectorPostprocessor : public IPostprocessor
{
public:
    DetectorPostprocessor() = default;
    DetectorPostprocessor(float conf_thresh, float nms_thresh);

    void configure(nvinfer1::ICudaEngine* engine) override;
    void process(
        const void* device_output,
        int batch_size,
        void* result) override;

private:
    void nms(
        std::vector<DetectResult>& dets,
        float nms_thresh);

    int num_classes_ = 0;
    int num_boxes_ = 0;
    int attrs_per_box_ = 0;
    float conf_thresh_ = 0.25f;
    float nms_thresh_ = 0.45f;
    std::vector<float> host_buffer_;
};

} // namespace anytrt
