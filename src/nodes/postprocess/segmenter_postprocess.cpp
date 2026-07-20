#include "segmenter_postprocess.h"

#include <algorithm>
#include <cstring>

#include <cuda_runtime.h>

namespace anytrt
{

SegmenterPostprocessor::SegmenterPostprocessor(int num_classes)
    : num_classes_(num_classes)
{
}

void SegmenterPostprocessor::configure(nvinfer1::ICudaEngine* engine)
{
    int32_t nb = engine->getNbIOTensors();
    for (int32_t i = 0; i < nb; ++i)
    {
        const char* name = engine->getIOTensorName(i);
        if (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            nvinfer1::Dims dims = engine->getTensorShape(name);
            if (dims.nbDims == 4)
            {
                num_classes_ = dims.d[1];
                output_h_ = dims.d[2];
                output_w_ = dims.d[3];
                break;
            }
        }
    }
}

void SegmenterPostprocessor::process(
    const void* device_output,
    void* result)
{
    size_t total = num_classes_ * output_h_ * output_w_;
    host_buffer_.resize(total);
    cudaMemcpy(
        host_buffer_.data(),
        device_output,
        total * sizeof(float),
        cudaMemcpyDeviceToHost);

    SegmentationResult* out =
        static_cast<SegmentationResult*>(result);
    out->height = output_h_;
    out->width = output_w_;
    out->num_classes = num_classes_;
    out->class_map.resize(output_h_ * output_w_);

    // Argmax per pixel
    for (int h = 0; h < output_h_; ++h)
    {
        for (int w = 0; w < output_w_; ++w)
        {
            int best_class = 0;
            float best_val = host_buffer_[0 * output_h_ * output_w_ +
                                          h * output_w_ + w];
            for (int c = 1; c < num_classes_; ++c)
            {
                float val = host_buffer_[c * output_h_ * output_w_ +
                                         h * output_w_ + w];
                if (val > best_val)
                {
                    best_val = val;
                    best_class = c;
                }
            }
            out->class_map[h * output_w_ + w] = best_class;
        }
    }
}

} // namespace anytrt
