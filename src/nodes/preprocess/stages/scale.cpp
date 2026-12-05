#include "scale.h"

#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaarithm.hpp>

namespace anytrt
{

void ScaleStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("factor"))
        factor_ = params["factor"].get<double>();
}

void ScaleStage::process(PreContext& ctx)
{
    for (int i = 0; i < ctx.batch_size; ++i)
    {
        cv::cuda::GpuMat& img = ctx.gpu_images[i];
        ensureBatchF32For(ctx, i, img.rows, img.cols);
        cv::cuda::GpuMat& buf = ctx.batch_f32[i];
        img.convertTo(buf, CV_32FC3, factor_, 0.0, ctx.cv_stream);
        img = buf;
    }
}

void ScaleCpuStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("factor"))
        factor_ = params["factor"].get<double>();
}

void ScaleCpuStage::process(PreContext& ctx)
{
    for (auto& img : ctx.cpu_images)
    {
        cv::Mat f;
        img.convertTo(f, CV_32FC3, factor_);
        img = f;
    }
}

} // namespace anytrt
