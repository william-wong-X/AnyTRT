#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/cudaarithm.hpp>
#include <cuda_runtime.h>

namespace anytrt
{

inline void uploadBatch(
    const cv::Mat* images,
    std::vector<cv::cuda::GpuMat>& gpu_images,
    int batch_size)
{
    gpu_images.resize(batch_size);
    for (int i = 0; i < batch_size; ++i)
    {
        gpu_images[i].upload(images[i]);
    }
}

inline void resizeBatchGPU(
    const std::vector<cv::cuda::GpuMat>& src,
    std::vector<cv::cuda::GpuMat>& dst,
    int target_h,
    int target_w,
    bool letterbox)
{
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i)
    {
        if (letterbox)
        {
            float scale = std::min(
                static_cast<float>(target_w) / src[i].cols,
                static_cast<float>(target_h) / src[i].rows);
            int new_w = static_cast<int>(src[i].cols * scale);
            int new_h = static_cast<int>(src[i].rows * scale);

            cv::cuda::GpuMat resized;
            cv::cuda::resize(src[i], resized, cv::Size(new_w, new_h));

            cv::Mat zeros_cpu = cv::Mat::zeros(target_h, target_w, CV_32FC3);
            cv::cuda::GpuMat padded;
            padded.upload(zeros_cpu);

            cv::cuda::GpuMat roi(
                padded,
                cv::Rect((target_w - new_w) / 2, (target_h - new_h) / 2, new_w, new_h));
            resized.convertTo(roi, CV_32FC3);
            dst[i] = padded;
        }
        else
        {
            cv::cuda::resize(src[i], dst[i], cv::Size(target_w, target_h));
            dst[i].convertTo(dst[i], CV_32FC3, 1.0 / 255.0);
        }
    }
}

} // namespace anytrt
