#include "depth_postprocess.h"

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <cuda_runtime.h>

namespace anytrt
{

DepthPostprocessor::DepthPostprocessor(float min_val, float max_val)
    : min_val_(min_val)
    , max_val_(max_val)
{
}

void DepthPostprocessor::configure(nvinfer1::ICudaEngine* engine)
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
                height_ = dims.d[2];
                width_ = dims.d[3];
                break;
            }
        }
    }
}

void DepthPostprocessor::process(
    const void* device_output,
    int batch_size,
    void* result)
{
    auto& depth_maps = *static_cast<std::vector<cv::Mat>*>(result);
    depth_maps.clear();

    size_t spatial = height_ * width_;
    host_buffer_.resize(batch_size * spatial);
    cudaMemcpy(
        host_buffer_.data(),
        device_output,
        batch_size * spatial * sizeof(float),
        cudaMemcpyDeviceToHost);

    for (int b = 0; b < batch_size; ++b)
    {
        const float* depth = host_buffer_.data() + b * spatial;
        float min_d = *std::min_element(depth, depth + spatial);
        float max_d = *std::max_element(depth, depth + spatial);
        float range = max_d - min_d;
        if (range < 1e-6f) range = 1.0f;

        cv::Mat depth_f(height_, width_, CV_32FC1);
        float* out = depth_f.ptr<float>();
        for (int i = 0; i < spatial; ++i)
        {
            out[i] = (depth[i] - min_d) / range * 255.0f;
        }

        cv::Mat depth_u8;
        depth_f.convertTo(depth_u8, CV_8UC1);
        cv::applyColorMap(depth_u8, depth_u8, cv::COLORMAP_JET);
        depth_maps.push_back(depth_u8);
    }
}

} // namespace anytrt
