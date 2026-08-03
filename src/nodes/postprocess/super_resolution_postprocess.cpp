#include "super_resolution_postprocess.h"

#include <cuda_runtime.h>

namespace anytrt
{

SuperResolutionPostprocessor::SuperResolutionPostprocessor(int scale_factor)
    : scale_factor_(scale_factor)
{
}

void SuperResolutionPostprocessor::configure(nvinfer1::ICudaEngine* engine)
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
                channels_ = dims.d[1];
                height_ = dims.d[2];
                width_ = dims.d[3];
                break;
            }
        }
    }
}

void SuperResolutionPostprocessor::process(
    const void* device_output,
    int batch_size,
    void* result)
{
    auto& sr_images = *static_cast<std::vector<cv::Mat>*>(result);
    sr_images.clear();

    size_t total = batch_size * channels_ * height_ * width_;
    host_buffer_.resize(total);
    cudaMemcpy(
        host_buffer_.data(),
        device_output,
        total * sizeof(float),
        cudaMemcpyDeviceToHost);

    for (int b = 0; b < batch_size; ++b)
    {
        const float* data = host_buffer_.data() + b * channels_ * height_ * width_;
        cv::Mat sr(height_, width_, CV_32FC3);

        for (int h = 0; h < height_; ++h)
        {
            for (int w = 0; w < width_; ++w)
            {
                for (int c = 0; c < channels_; ++c)
                {
                    float val = data[c * height_ * width_ + h * width_ + w];
                    val = std::max(0.0f, std::min(1.0f, val));
                    sr.at<cv::Vec3f>(h, w)[c] = val;
                }
            }
        }

        cv::Mat sr_u8;
        sr.convertTo(sr_u8, CV_8UC3, 255.0);
        sr_images.push_back(sr_u8);
    }
}

} // namespace anytrt
