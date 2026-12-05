#include "normalize.h"

#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/imgproc.hpp>

namespace anytrt
{

namespace
{

cv::Scalar toScalar3(const std::vector<float>& v)
{
    if (v.empty()) return cv::Scalar(0, 0, 0);
    if (v.size() == 1) return cv::Scalar(v[0], v[0], v[0]);
    float a = v[0], b = v.size() > 1 ? v[1] : v[0], c = v.size() > 2 ? v[2] : b;
    return cv::Scalar(a, b, c);
}

void fillChannelVector(std::vector<float>& v, const nlohmann::json& params, const char* key)
{
    if (!params.contains(key)) return;
    auto raw = params[key].get<std::vector<float>>();
    if (raw.empty()) return;
    if (raw.size() == 1) v = {raw[0], raw[0], raw[0]};
    else v = raw;
}

} // anonymous namespace

NormalizeStage::~NormalizeStage()
{
    if (d_mean_) cudaFree(d_mean_);
    if (d_std_) cudaFree(d_std_);
}

void NormalizeStage::configureParams(const nlohmann::json& params)
{
    fillChannelVector(mean_, params, "mean");
    fillChannelVector(std_, params, "std");
}

void NormalizeStage::ensureDeviceParams()
{
    if (d_mean_ && d_std_) return;
    CUDA_CHECK(cudaMalloc(&d_mean_, 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_std_, 3 * sizeof(float)));
}

void NormalizeStage::process(PreContext& ctx)
{
    ensureDeviceParams();
    if (!params_uploaded_)
    {
        // Pad to 3 channels in a small local array (mean_/std_ may hold 1 or 3).
        float m[3] = {mean_[0], mean_.size() > 1 ? mean_[1] : mean_[0],
                      mean_.size() > 2 ? mean_[2] : mean_[0]};
        float s[3] = {std_[0], std_.size() > 1 ? std_[1] : std_[0],
                      std_.size() > 2 ? std_[2] : std_[0]};
        CUDA_CHECK(cudaMemcpyAsync(d_mean_, m, 3 * sizeof(float),
            cudaMemcpyHostToDevice, ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_std_, s, 3 * sizeof(float),
            cudaMemcpyHostToDevice, ctx.stream));
        params_uploaded_ = true;
    }

    cv::cuda::GpuMat d_mean(1, 3, CV_32FC1, d_mean_);
    cv::cuda::GpuMat d_std(1, 3, CV_32FC1, d_std_);

    for (int i = 0; i < ctx.batch_size; ++i)
    {
        cv::cuda::GpuMat& img = ctx.gpu_images[i];
        ensureBatchF32For(ctx, i, img.rows, img.cols);
        cv::cuda::GpuMat& buf = ctx.batch_f32[i];

        img.convertTo(buf, CV_32FC3, 1.0, 0.0, ctx.cv_stream);
        cv::cuda::subtract(buf, d_mean, buf, cv::cuda::GpuMat(), -1, ctx.cv_stream);
        cv::cuda::divide(buf, d_std, buf, 1.0, -1, ctx.cv_stream);
        img = buf;
    }
}

void NormalizeCpuStage::configureParams(const nlohmann::json& params)
{
    fillChannelVector(mean_, params, "mean");
    fillChannelVector(std_, params, "std");
}

void NormalizeCpuStage::process(PreContext& ctx)
{
    cv::Scalar mean = toScalar3(mean_);
    cv::Scalar stdv = toScalar3(std_);

    for (auto& img : ctx.cpu_images)
    {
        cv::Mat f;
        img.convertTo(f, CV_32FC3);
        cv::subtract(f, mean, f);
        cv::divide(f, stdv, f);
        img = f;
    }
}

} // namespace anytrt
