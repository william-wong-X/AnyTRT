#include "classifier_preprocess.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/cudaarithm.hpp>

#include "image_utils.h"
#include "kernels/cuda_kernels.h"

namespace anytrt
{

ClassifierPreprocessor::ClassifierPreprocessor(
    const std::vector<float>& mean,
    const std::vector<float>& std)
    : mean_(mean)
    , std_(std)
{
}

void ClassifierPreprocessor::configure(nvinfer1::ICudaEngine* engine)
{
    int32_t nb = engine->getNbIOTensors();
    for (int32_t i = 0; i < nb; ++i)
    {
        const char* name = engine->getIOTensorName(i);
        if (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        {
            nvinfer1::Dims dims = engine->getTensorShape(name);
            if (dims.nbDims == 4)
            {
                input_h_ = dims.d[2];
                input_w_ = dims.d[3];
                break;
            }
        }
    }
}

void ClassifierPreprocessor::process(
    const void* input_data,
    void* device_output,
    int batch_size)
{
    const cv::Mat* images = static_cast<const cv::Mat*>(input_data);

    // Upload to GPU
    std::vector<cv::cuda::GpuMat> gpu_images;
    uploadBatch(images, gpu_images, batch_size);

    // Resize on GPU
    std::vector<cv::cuda::GpuMat> resized;
    resizeBatchGPU(gpu_images, resized, input_h_, input_w_, false);

    // Concatenate batch: (N,H,W,3) -> flatten for kernel
    cv::cuda::GpuMat flat;
    for (int b = 0; b < batch_size; ++b)
    {
        cv::cuda::GpuMat chw_buf;
        resized[b].copyTo(chw_buf);
    }

    // Upload mean/std to GPU
    cv::cuda::GpuMat d_mean(1, 3, CV_32FC1, const_cast<float*>(mean_.data()));
    cv::cuda::GpuMat d_std(1, 3, CV_32FC1, const_cast<float*>(std_.data()));

    // Process each image: normalize + HWC2CHW via kernel
    for (int b = 0; b < batch_size; ++b)
    {
        // Convert to float and normalize on GPU
        cv::cuda::GpuMat img_f32;
        resized[b].convertTo(img_f32, CV_32FC3);

        // Subtract mean, divide std (per-channel)
        cv::cuda::GpuMat normalized;
        cv::cuda::subtract(img_f32, d_mean, normalized);
        cv::cuda::divide(normalized, d_std, normalized);

        // HWC2CHW via CUDA kernel
        float* src_ptr = reinterpret_cast<float*>(normalized.data);
        float* dst_ptr = reinterpret_cast<float*>(
            static_cast<char*>(device_output) +
            b * 3 * input_h_ * input_w_ * sizeof(float));

        cudaStream_t stream = 0;
        kernels::launchHWC2CHW(
            src_ptr, dst_ptr, 1, 3, input_h_, input_w_, stream);
    }
}

} // namespace anytrt
