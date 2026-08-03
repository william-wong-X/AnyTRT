#include "detector_postprocess.h"

#include <algorithm>
#include <cuda_runtime.h>

namespace anytrt
{

DetectorPostprocessor::DetectorPostprocessor(float conf_thresh, float nms_thresh)
    : conf_thresh_(conf_thresh)
    , nms_thresh_(nms_thresh)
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
                num_boxes_ = dims.d[1];
                attrs_per_box_ = dims.d[2];
                num_classes_ = attrs_per_box_ - 4;
                break;
            }
        }
    }
}

void DetectorPostprocessor::nms(
    std::vector<DetectResult>& dets,
    float nms_thresh)
{
    std::sort(
        dets.begin(),
        dets.end(),
        [](const DetectResult& a, const DetectResult& b)
        { return a.confidence > b.confidence; });

    std::vector<bool> suppressed(dets.size(), false);
    for (size_t i = 0; i < dets.size(); ++i)
    {
        if (suppressed[i]) continue;

        const auto& a = dets[i].bbox;
        float area_a = a.width * a.height;

        for (size_t j = i + 1; j < dets.size(); ++j)
        {
            if (suppressed[j]) continue;

            const auto& b = dets[j].bbox;
            float ix = std::max(a.x, b.x);
            float iy = std::max(a.y, b.y);
            float iw = std::min(a.x + a.width, b.x + b.width) - ix;
            float ih = std::min(a.y + a.height, b.y + b.height) - iy;

            if (iw > 0 && ih > 0)
            {
                float inter = iw * ih;
                float union_area = area_a + b.width * b.height - inter;
                if (inter / union_area > nms_thresh)
                {
                    suppressed[j] = true;
                }
            }
        }
    }

    std::vector<DetectResult> kept;
    for (size_t i = 0; i < dets.size(); ++i)
    {
        if (!suppressed[i]) kept.push_back(dets[i]);
    }
    dets = std::move(kept);
}

void DetectorPostprocessor::process(
    const void* device_output,
    int batch_size,
    void* result)
{
    auto& detections = *static_cast<std::vector<std::vector<DetectResult>>*>(result);
    detections.clear();
    detections.resize(batch_size);

    size_t total = batch_size * num_boxes_ * attrs_per_box_;
    host_buffer_.resize(total);
    cudaMemcpy(
        host_buffer_.data(),
        device_output,
        total * sizeof(float),
        cudaMemcpyDeviceToHost);

    for (int b = 0; b < batch_size; ++b)
    {
        const float* data = host_buffer_.data() + b * num_boxes_ * attrs_per_box_;

        std::vector<DetectResult> dets;
        for (int i = 0; i < num_boxes_; ++i)
        {
            const float* row = data + i * attrs_per_box_;
            float cx = row[0];
            float cy = row[1];
            float w = row[2];
            float h = row[3];

            float max_conf = 0.0f;
            int max_class = 0;
            for (int c = 0; c < num_classes_; ++c)
            {
                if (row[4 + c] > max_conf)
                {
                    max_conf = row[4 + c];
                    max_class = c;
                }
            }

            if (max_conf < conf_thresh_) continue;

            DetectResult det;
            det.bbox.x = cx - w / 2.0f;
            det.bbox.y = cy - h / 2.0f;
            det.bbox.width = w;
            det.bbox.height = h;
            det.class_id = max_class;
            det.confidence = max_conf;
            dets.push_back(det);
        }

        nms(dets, nms_thresh_);
        detections[b] = std::move(dets);
    }
}

} // namespace anytrt
