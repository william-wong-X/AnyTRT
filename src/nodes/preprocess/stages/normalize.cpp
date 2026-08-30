#include "normalize.h"
#include <opencv2/cudaarithm.hpp>

namespace anytrt
{

void NormalizeStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("mean"))
        mean_ = params["mean"].get<std::vector<float>>();
    if (params.contains("std"))
        std_ = params["std"].get<std::vector<float>>();
}

void NormalizeStage::process(PreContext& ctx)
{
    cv::cuda::GpuMat d_mean(1, 3, CV_32FC1, mean_.data());
    cv::cuda::GpuMat d_std(1, 3, CV_32FC1, std_.data());

    for (auto& img : ctx.gpu_images)
    {
        cv::cuda::GpuMat f32;
        img.convertTo(f32, CV_32FC3);
        cv::cuda::subtract(f32, d_mean, f32);
        cv::cuda::divide(f32, d_std, f32);
        img = f32;
    }
}

} // namespace anytrt
