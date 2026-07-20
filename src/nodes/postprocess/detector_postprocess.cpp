#include "detector_postprocess.h"

#include <algorithm>
#include <cstring>
#include <numeric>

#include <cuda_runtime.h>

namespace anytrt
{

DetectorPostprocessor::DetectorPostprocessor(
    float conf_threshold,
    float nms_threshold)
    : conf_threshold_(conf_threshold)
    , nms_threshold_(nms_threshold)
{
}

void DetectorPostprocessor::configure(nvinfer1::ICudaEngine* engine)
{
    int32_t nb = engine->getNbIOTensors();
    for (int32_t i = 0; i < nb; ++i)
    {
        const char* name = engine->getIOTensorName(i);
        if (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            nvinfer1::Dims dims = engine->getTensorShape(name);
            if (dims.nbDims == 3)
            {
                num_classes_ = dims.d[1] - 4;
                break;
            }
            else if (dims.nbDims == 2)
            {
                num_classes_ = (dims.d[1] - 5);
                break;
            }
        }
    }
}

void DetectorPostprocessor::nms(
    const std::vector<Detection>& dets,
    std::vector<Detection>& output)
{
    std::vector<int> indices(dets.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(),
        [&](int a, int b) { return dets[a].confidence > dets[b].confidence; });

    std::vector<bool> suppressed(dets.size(), false);

    for (size_t i = 0; i < indices.size(); ++i)
    {
        if (suppressed[indices[i]]) continue;
        output.push_back(dets[indices[i]]);

        for (size_t j = i + 1; j < indices.size(); ++j)
        {
            if (suppressed[indices[j]]) continue;

            const auto& a = dets[indices[i]];
            const auto& b = dets[indices[j]];

            if (a.class_id != b.class_id) continue;

            float inter_x1 = std::max(a.x1, b.x1);
            float inter_y1 = std::max(a.y1, b.y1);
            float inter_x2 = std::min(a.x2, b.x2);
            float inter_y2 = std::min(a.y2, b.y2);

            float inter_area = std::max(0.0f, inter_x2 - inter_x1) *
                               std::max(0.0f, inter_y2 - inter_y1);
            float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
            float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
            float iou = inter_area / (area_a + area_b - inter_area);

            if (iou > nms_threshold_)
            {
                suppressed[indices[j]] = true;
            }
        }
    }
}

void DetectorPostprocessor::process(
    const void* device_output,
    void* result)
{
    // Assume output shape is (1, num_detections, 6)
    // where each detection is [x1, y1, x2, y2, confidence, class_id]
    int32_t nb = 0;
    int cols = 6;

    // Get output dimensions from the first output tensor
    // We need to query the engine again to get the shape
    // For now, assume a fixed format

    // Copy from device
    // We'll allocate a reasonable buffer size
    const int max_detections = 1000;
    host_buffer_.resize(max_detections * cols);
    cudaMemcpy(
        host_buffer_.data(),
        device_output,
        max_detections * cols * sizeof(float),
        cudaMemcpyDeviceToHost);

    std::vector<Detection> raw_dets;
    for (int i = 0; i < max_detections; ++i)
    {
        float* det = host_buffer_.data() + i * cols;
        float conf = det[4];
        if (conf < conf_threshold_) continue;

        Detection d;
        d.x1 = det[0];
        d.y1 = det[1];
        d.x2 = det[2];
        d.y2 = det[3];
        d.confidence = conf;
        d.class_id = static_cast<int>(det[5]);
        raw_dets.push_back(d);
    }

    DetectionResult* out = static_cast<DetectionResult*>(result);
    nms(raw_dets, out->detections);
}

} // namespace anytrt
