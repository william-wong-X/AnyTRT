#include "segmenter_postprocess.h"

#include <cuda_runtime.h>

#include "kernels/cuda_kernels.h"

namespace anytrt
{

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
                height_ = dims.d[2];
                width_ = dims.d[3];
                break;
            }
        }
    }
}

void SegmenterPostprocessor::process(
    const void* device_output,
    int batch_size,
    void* result)
{
    auto& seg_maps = *static_cast<std::vector<cv::Mat>*>(result);
    seg_maps.clear();

    size_t spatial = height_ * width_;
    host_buffer_.resize(batch_size * spatial);

    kernels::launchArgmax(
        static_cast<const float*>(device_output),
        host_buffer_.data(),
        batch_size,
        num_classes_,
        spatial,
        0);

    cudaDeviceSynchronize();

    for (int b = 0; b < batch_size; ++b)
    {
        cv::Mat seg(height_, width_, CV_32SC1,
            host_buffer_.data() + b * spatial);
        cv::Mat seg_u8;
        seg.convertTo(seg_u8, CV_8UC1);
        seg_maps.push_back(seg_u8);
    }
}

} // namespace anytrt
