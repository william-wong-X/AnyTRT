#pragma once

#include <vector>

#include "anytrt/postprocessor.h"

namespace anytrt
{

struct Detection
{
    float x1, y1, x2, y2;
    float confidence;
    int class_id;
};

struct DetectionResult
{
    std::vector<Detection> detections;
};

class DetectorPostprocessor : public IPostprocessor
{
public:
    DetectorPostprocessor() = default;
    DetectorPostprocessor(float conf_threshold, float nms_threshold);

    void configure(nvinfer1::ICudaEngine* engine) override;
    void process(
        const void* device_output,
        void* result) override;

private:
    void nms(
        const std::vector<Detection>& dets,
        std::vector<Detection>& output);

    float conf_threshold_ = 0.25f;
    float nms_threshold_ = 0.45f;
    int num_classes_ = 0;
    std::vector<float> host_buffer_;
};

} // namespace anytrt
